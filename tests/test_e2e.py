"""Uji ujung-ke-ujung tanpa kamera: pengguna sintetis -> ControlEngine -> JSON -> salinan handler Unity."""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.dirname(__file__))
import config as C
C.HORIZ_AXIS = "yaw"   # uji ini memeriksa logika sumbu yaw; sumbu roll diuji di test_roll.py
from control import ControlEngine, encode
from features import FaceFrame
from test_logic import FakeUser, bs_neutral, run_calibration
from unity_mirror import Handler

DT = 1 / 30


def simulate(script, drop=0.0, seed=0, restart_python_at=None):
    """script: daftar (pose, aksi_atau_None, detik). Mengembalikan (handler, kebenaran-dasar jumlah aksi)."""
    rnd = random.Random(seed)
    user = FakeUser()
    cal, _ = run_calibration(user)
    eng = ControlEngine(cal)
    h = Handler()
    h.trace = []
    truth, t = {}, 0.0
    first = True
    for pose, act, dur in script:
        for _ in range(int(dur / DT)):
            if restart_python_at is not None and abs(t - restart_python_at) < DT / 2:
                eng = ControlEngine(cal)
            y, p = user.sample(pose)
            bs = user.action_bs(act) if act else bs_neutral()
            msg = eng.step(t * 1000.0, FaceFrame(y, p, 0, bs), t_capture_ms=t * 1000.0)
            pkt = json.loads(encode(msg).decode())
            if first or rnd.random() >= drop:       # paket pertama selalu sampai (acuan)
                h.update(t, pkt)
            else:
                h.update(t, None)
            first = False
            h.trace.append((h.x, any(h.held)))
            t += DT
    return h, t


def count(h, kind, name=None):
    return sum(1 for e in h.ev if e[0] == kind and (name is None or e[1] == name))


def test_scenario_clean():
    script = [("center", None, 1.0), ("left", None, 1.0), ("center", None, 0.4), ("up", None, 0.6),
              ("center", None, 0.5), ("down", None, 0.5), ("center", None, 0.5),
              ("center", "mouth_open", 0.5), ("center", None, 0.6),
              ("center", "blink", 0.7), ("center", None, 0.6),
              ("left", "mouth_open", 0.5), ("left", None, 0.5), ("center", None, 0.5)]
    h, _ = simulate(script)
    assert count(h, "JumpP") == 1 and count(h, "JumpR") == 1
    assert count(h, "AtkP") == 1 and count(h, "AtkR") == 1
    assert count(h, "ActP", "mouth_open") == 2 and count(h, "ActR", "mouth_open") == 2
    assert count(h, "ActP", "blink") == 1 and count(h, "ActR", "blink") == 1
    assert count(h, "ActP") == 3, h.ev                    # tidak ada aksi lain yang salah picu
    assert h.state == "N" and not any(h.held)


def test_head_and_action_are_independent():
    """Menoleh ke kiri sambil buka mulut: jalan terus DAN aksi terpicu."""
    h, _ = simulate([("center", None, 0.8), ("left", "mouth_open", 1.0), ("center", None, 0.5)])
    assert count(h, "ActP", "mouth_open") == 1
    assert any(x == -1 and held for x, held in h.trace), "harus ada frame jalan-kiri SEKALIGUS aksi aktif"
    assert h.state == "N" and h.x == 0


def test_packet_loss_does_not_miss_actions():
    script = [("center", None, 0.8)]
    for _ in range(5):
        script += [("center", "mouth_open", 0.5), ("center", None, 0.7)]
    for drop in (0.2, 0.4):
        misses = 0
        for seed in range(20):
            h, _ = simulate(script, drop=drop, seed=seed)
            misses += 5 - count(h, "ActP", "mouth_open")
            assert not any(h.held), "aksi tertahan setelah selesai"
        # 'n' naik monoton: dengan dropout, Pressed hanya terlewat jika SEMUA paket 'n' baru hilang; sangat jarang
        assert misses <= 6, (drop, misses)


def test_python_restart_resets_counter():
    script = [("center", None, 0.8), ("center", "mouth_open", 0.5), ("center", None, 0.8),
              ("center", "mouth_open", 0.5), ("center", None, 0.8)]
    h, t = simulate(script, restart_python_at=2.2)
    assert count(h, "ActP", "mouth_open") == 2, h.ev          # restart tidak memicu aksi palsu & tidak menghilangkan aksi sesudahnya


def test_stale_stream_releases_everything():
    user = FakeUser()
    cal, _ = run_calibration(user)
    eng = ControlEngine(cal)
    h = Handler()
    t = 0.0
    for _ in range(40):
        y, p = user.sample("center")
        h.update(t, json.loads(encode(eng.step(t * 1000, FaceFrame(y, p, 0, bs_neutral()))).decode())); t += DT
    for _ in range(30):
        y, p = user.sample("down")
        h.update(t, json.loads(encode(eng.step(t * 1000, FaceFrame(y, p, 0, user.action_bs("mouth_open")))).decode())); t += DT
    assert h.ah and h.held[0]
    for _ in range(15):          # Python mati: tidak ada paket sama sekali
        h.update(t, None); t += DT
    assert h.state == "N" and not h.ah and not any(h.held)
    assert count(h, "AtkR") == 1 and count(h, "ActR", "mouth_open") == 1


def test_first_packet_is_baseline():
    """Unity dijalankan belakangan: n sudah 5 -> tidak boleh memicu 5 aksi lama."""
    h = Handler()
    base = dict(frame_id=1, face=True, label="center", conf=1.0,
                actions=[dict(name=n, on=False, n=5) for n in C.ACTION_NAMES])
    h.update(0.0, base)
    assert count(h, "ActP") == 0
    base2 = dict(base, frame_id=2, actions=[dict(name=n, on=(n == "smile"), n=6 if n == "smile" else 5) for n in C.ACTION_NAMES])
    h.update(0.03, base2)
    assert count(h, "ActP", "smile") == 1


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    bad = 0
    for name, fn in tests:
        try:
            fn(); print("LULUS ", name)
        except Exception as e:
            bad += 1
            import traceback; print("GAGAL ", name, type(e).__name__, e); traceback.print_exc()
    print(f"\n{len(tests) - bad}/{len(tests)} tes lulus")
    sys.exit(1 if bad else 0)
