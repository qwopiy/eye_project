"""Uji logika dengan data sintetis (tanpa kamera). Jalankan dari folder proyek:  python tests/test_logic.py"""
import json
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import config as C
C.HORIZ_AXIS = "yaw"   # uji ini memeriksa logika sumbu yaw; sumbu roll diuji di test_roll.py
from calibration import Calibration, CalibrationError, Calibrator, HEAD_STEPS
from control import ActionDetector, ControlEngine, HeadClassifier, encode
from features import FaceFrame, compute_signals, head_angles_from_matrix

DT = 33.0   # ms per frame (~30 fps)
rng = np.random.default_rng(int(os.environ.get("TEST_SEED", "1")))


# ---------------------------------------------------------------- util sintetis
def rot_matrix(yaw_deg, pitch_deg, roll_deg=0.0, scale=1.0, flip_z=False):
    """Rotasi kanonik -> kamera (x kanan, y atas, z ke arah penonton). 'depan' wajah = kolom ke-3."""
    y, p, r = map(math.radians, (yaw_deg, pitch_deg, roll_deg))
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(-p), -math.sin(-p)], [0, math.sin(-p), math.cos(-p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    R = Ry @ Rx @ Rz * scale
    if flip_z:
        R = R @ np.diag([1, 1, -1])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = [1.5, -2.0, -40.0]
    return M


def bs_neutral(noise=0.01):
    d = {k: abs(rng.normal(0.03, noise)) for k in
         ["jawOpen", "eyeBlinkLeft", "eyeBlinkRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
          "mouthSmileLeft", "mouthSmileRight"]}
    return d


def bs_with(**kw):
    d = bs_neutral()
    d.update(kw)
    return d


class FakeUser:
    """Pengguna sintetis. yaw_sign_raw=-1 berarti sudut mentah YAW turun saat menoleh kiri (tanda terbalik)."""

    def __init__(self, yaw0=3.0, pitch0=-2.0, yaw_sign_raw=+1, pitch_sign_raw=+1, left=28, right=24, up=18, down=20,
                 eye_swap=False):
        self.y0, self.p0 = yaw0, pitch0
        self.ys, self.ps = yaw_sign_raw, pitch_sign_raw
        self.pose = dict(center=(0, 0), left=(left, 0), right=(-right, 0), up=(0, up), down=(0, -down))
        self.eye_swap = eye_swap

    def sample(self, pose, noise=0.8):
        dyaw, dpitch = self.pose[pose]    # dyaw>0 = kiri pengguna, dpitch>0 = atas
        return (self.y0 + self.ys * dyaw + rng.normal(0, noise), self.p0 + self.ps * dpitch + rng.normal(0, noise))

    def action_bs(self, name):
        bs = bs_neutral()
        L, R = "eyeBlinkLeft", "eyeBlinkRight"
        if self.eye_swap:
            L, R = R, L                    # L/R di sini = mata kiri/kanan PENGGUNA -> nama blendshape tertukar
        if name == "mouth_open":
            bs["jawOpen"] = 0.7
        elif name == "blink":
            bs[L] = bs[R] = 0.85
        elif name == "brow_raise":
            bs["browInnerUp"] = bs["browOuterUpLeft"] = bs["browOuterUpRight"] = 0.6
        elif name == "smile":
            bs["mouthSmileLeft"] = bs["mouthSmileRight"] = 0.65
        elif name == "wink_left":
            bs[L] = 0.8
        elif name == "wink_right":
            bs[R] = 0.8
        return bs


def run_calibration(user, skip=(), n=45, down_blink=0.0):
    cal = Calibrator()
    for s in HEAD_STEPS:
        for _ in range(n):
            y, p = user.sample(s)
            bs = bs_neutral()
            if s == "down" and down_blink:        # menunduk -> kelopak turun -> sinyal kedip naik
                bs["eyeBlinkLeft"] = bs["eyeBlinkRight"] = down_blink
            cal.add(s, y, p, bs)
    for a in C.ACTION_NAMES:
        if a in skip:
            continue
        for _ in range(n):
            y, p = user.sample("center")
            cal.add(a, y, p, user.action_bs(a))
    return cal.finish()


# ---------------------------------------------------------------- tes
def test_pose_from_matrix():
    for yaw, pitch in [(0, 0), (30, 0), (-25, 0), (0, 20), (0, -15), (20, 15), (-35, -10)]:
        for roll in (0, 12, -20):
            for scale in (1.0, 2.3):
                for flip in (False, True):
                    y, p, r = head_angles_from_matrix(rot_matrix(yaw, pitch, roll, scale, flip))
                    # jika sumbu z konvensi terbalik, vektor 'depan' terbalik: besar sudut sama, TANDA berlawanan
                    # (tanda itulah yang dikoreksi kalibrasi), dan tidak ada lompatan 180 derajat
                    ey, ep = (-yaw, -pitch) if flip else (yaw, pitch)
                    assert abs(y - ey) < 1.0 and abs(p - ep) < 1.5, (yaw, pitch, roll, scale, flip, y, p)
    # yaw positif = menoleh ke arah +x kamera, pitch positif = mendongak
    assert head_angles_from_matrix(rot_matrix(30, 0))[0] > 25
    assert head_angles_from_matrix(rot_matrix(0, 20))[1] > 15
    for bad in (np.eye(3), np.zeros((4, 4))):
        try:
            head_angles_from_matrix(bad)
            raise AssertionError("harus gagal")
        except ValueError:
            pass


def test_extract_from_result_object():
    from types import SimpleNamespace as NS
    from features import extract
    cats = [NS(category_name=n, score=v) for n, v in
            [("_neutral", 0.9), ("jawOpen", 0.4), ("eyeBlinkLeft", 0.1), ("eyeBlinkRight", 0.2), ("tongueOut", 0.5)]]
    res = NS(face_landmarks=[[NS(x=.5, y=.5)]], face_blendshapes=[cats],
             facial_transformation_matrixes=[rot_matrix(20, -10)])
    ff = extract(res)
    assert abs(ff.yaw - 20) < 1 and abs(ff.pitch + 10) < 1.5
    assert ff.bs == {"jawOpen": 0.4, "eyeBlinkLeft": 0.1, "eyeBlinkRight": 0.2}   # hanya yang dipakai
    assert extract(NS(face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])) is None
    assert extract(NS(face_landmarks=[[NS(x=0, y=0)]], face_blendshapes=[cats], facial_transformation_matrixes=[])) is None


def test_signals():
    s = compute_signals(dict(eyeBlinkLeft=0.9, eyeBlinkRight=0.1))
    assert s["wink_left"] > 0.7 and s["wink_right"] < -0.7 and s["blink"] < 0.2
    s = compute_signals(dict(eyeBlinkLeft=0.9, eyeBlinkRight=0.1), eye_swap=True)
    assert s["wink_right"] > 0.7 and s["wink_left"] < -0.7
    s = compute_signals(dict(eyeBlinkLeft=0.9, eyeBlinkRight=0.88))
    assert s["blink"] > 0.85 and abs(s["wink_left"]) < 0.05           # dua mata tertutup bukan wink
    assert compute_signals({})["mouth_open"] == 0.0                   # data kosong tidak error


def test_calibration_basic():
    u = FakeUser()
    cal, warns = run_calibration(u)
    assert abs(cal.yaw0 - 3.0) < 0.6 and abs(cal.pitch0 + 2.0) < 0.6
    assert cal.yaw_sign == 1 and cal.pitch_sign == 1
    assert abs(cal.extent["left"] - 28) < 1.5 and abs(cal.extent["right"] - 24) < 1.5
    assert abs(cal.extent["up"] - 18) < 1.5 and abs(cal.extent["down"] - 20) < 1.5
    for d in cal.on_deg:
        assert cal.off_deg[d] < cal.on_deg[d]
        assert cal.on_deg[d] >= C.HEAD_MIN_ON_DEG
    assert all(p["enabled"] for p in cal.actions.values()), cal.actions
    assert not cal.eye_swap


def test_calibration_flipped_signs_and_swap():
    u = FakeUser(yaw_sign_raw=-1, pitch_sign_raw=-1, eye_swap=True)
    cal, _ = run_calibration(u)
    assert cal.yaw_sign == -1 and cal.pitch_sign == -1
    assert cal.eye_swap is True
    assert abs(cal.extent["left"] - 28) < 1.5 and abs(cal.extent["up"] - 18) < 1.5
    assert cal.actions["wink_left"]["enabled"] and cal.actions["wink_right"]["enabled"]


def test_calibration_failures_and_skip():
    u = FakeUser(left=5)    # hampir tidak menoleh ke kiri
    try:
        run_calibration(u)
        raise AssertionError("harus gagal")
    except CalibrationError as e:
        assert "left" in str(e)
    cal, warns = run_calibration(FakeUser(), skip=("wink_left", "wink_right"))
    assert not cal.actions["wink_left"]["enabled"] and not cal.actions["wink_right"]["enabled"]
    assert cal.actions["mouth_open"]["enabled"]
    assert any("wink_left" in w for w in warns)
    # sedikit sampel (wajah sering hilang) -> ditolak
    c = Calibrator()
    for s in HEAD_STEPS:
        c.add(s, 0, 0, {})
    try:
        c.finish()
        raise AssertionError("harus gagal")
    except CalibrationError:
        pass
    # aksi lemah (selisih kecil) -> dinonaktifkan otomatis
    u = FakeUser()
    cal = Calibrator()
    for s in HEAD_STEPS:
        for _ in range(40):
            y, p = u.sample(s); cal.add(s, y, p, bs_neutral())
    for _ in range(40):
        y, p = u.sample("center"); cal.add("mouth_open", y, p, bs_with(jawOpen=0.12))
    c2, w2 = cal.finish()
    assert not c2.actions["mouth_open"]["enabled"] and any("mouth_open" in w for w in w2)


def test_baseline_covers_head_poses():
    """Menunduk menaikkan sinyal kedip; dasar harus ikut naik supaya menunduk (=serang) tidak memicu blink."""
    cal, _ = run_calibration(FakeUser(), down_blink=0.35)
    assert cal.actions["blink"]["base"] > 0.2
    eng = ControlEngine(cal)
    u = FakeUser()
    t = 0.0
    fired = False
    for _ in range(60):                    # menunduk 2 detik dengan kelopak turun 0.35
        y, p = u.sample("down")
        bs = bs_neutral(); bs["eyeBlinkLeft"] = bs["eyeBlinkRight"] = 0.35
        m = eng.step(t, FaceFrame(y, p, 0, bs))
        fired |= any(a["on"] and a["name"] == "blink" for a in m["actions"])
        t += DT
    assert not fired


def test_head_no_false_trigger_and_response():
    cal, _ = run_calibration(FakeUser())
    hc = HeadClassifier(cal)
    u = FakeUser()
    labels = [hc.update(*u.sample("center", noise=1.5))[0] for _ in range(600)]
    assert set(labels) == {"center"}, set(labels)
    # respons: berpindah ke left, harus terdeteksi dalam <= 4 frame
    hc = HeadClassifier(cal)
    for _ in range(10):
        hc.update(*u.sample("center"))
    lat = None
    for i in range(12):
        lab = hc.update(*u.sample("left"))[0]
        if lab == "left":
            lat = i + 1
            break
    assert lat is not None and lat <= 4, lat
    # kembali ke center dalam <= 4 frame
    lat = None
    for i in range(12):
        if hc.update(*u.sample("center"))[0] == "center":
            lat = i + 1
            break
    assert lat is not None and lat <= 4, lat


def test_head_all_directions_and_flipped_sign():
    for flip in (False, True):
        u = FakeUser(yaw_sign_raw=-1 if flip else 1, pitch_sign_raw=-1 if flip else 1)
        cal, _ = run_calibration(u)
        for pose in ("left", "right", "up", "down"):
            hc = HeadClassifier(cal)
            for _ in range(8):
                hc.update(*u.sample("center"))
            labs = [hc.update(*u.sample(pose))[0] for _ in range(15)]
            assert labs[-1] == pose, (flip, pose, labs)


def test_head_hysteresis_no_flicker():
    cal, _ = run_calibration(FakeUser())
    hc = HeadClassifier(cal)
    on, off = cal.on_deg["left"], cal.off_deg["left"]
    base_y, base_p = cal.yaw0, cal.pitch0
    for _ in range(10):
        hc.update(base_y + cal.yaw_sign * 0, base_p)
    # masuk melewati ambang, lalu bergetar di antara off dan on -> label tetap left
    seq = [on + 4] * 6 + [(on + off) / 2 + rng.normal(0, 0.3) for _ in range(40)]
    labs = [hc.update(base_y + cal.yaw_sign * d, base_p)[0] for d in seq]
    assert labs[-1] == "left" and set(labs[6:]) == {"left"}, labs
    # getaran sempit di sekitar ambang masuk dari keadaan center: sedikit perpindahan (bukan berkedip tiap frame)
    hc = HeadClassifier(cal)
    for _ in range(10):
        hc.update(base_y, base_p)
    labs = [hc.update(base_y + cal.yaw_sign * (on + rng.normal(0, 0.8)), base_p)[0] for _ in range(200)]
    changes = sum(1 for a, b in zip(labs, labs[1:]) if a != b)
    assert changes <= 8, changes


def test_head_direct_switch_and_unequal_range():
    u = FakeUser(left=40, right=14)      # kiri jauh, kanan pendek
    cal, _ = run_calibration(u)
    assert cal.on_deg["left"] > cal.on_deg["right"] + 3
    hc = HeadClassifier(cal)
    for _ in range(8):
        hc.update(*u.sample("center"))
    assert [hc.update(*u.sample("right"))[0] for _ in range(10)][-1] == "right"   # kanan pendek tetap terdeteksi
    for _ in range(8):
        hc.update(*u.sample("left"))
    assert hc.label == "left"
    labs = [hc.update(*u.sample("up"))[0] for _ in range(10)]      # left -> up langsung
    assert labs[-1] == "up", labs


def test_recenter():
    cal, _ = run_calibration(FakeUser())
    hc = HeadClassifier(cal)
    for _ in range(10):
        hc.update(cal.yaw0 + cal.yaw_sign * 12, cal.pitch0)       # pengguna bergeser duduk: 12 derajat
    hc.recenter()
    labs = [hc.update(cal.yaw0 + 0.0, cal.pitch0)[0] for _ in range(3)]
    for _ in range(10):
        lab = hc.update(hc.cal.yaw0, hc.cal.pitch0)[0]
    assert lab == "center"


def feed(det, signals_seq, t0=0.0):
    out, t = [], t0
    for s in signals_seq:
        out.append(det.update(t, s))
        t += DT
    return out, t


def sig(**kw):
    d = dict(mouth_open=0.03, blink=0.03, wink_left=0.0, wink_right=0.0, brow_raise=0.03, smile=0.03)
    d.update(kw)
    return d


def test_actions_timing_and_cooldown():
    cal, _ = run_calibration(FakeUser())
    det = ActionDetector(cal)
    # kedip alami 100 ms (3 frame) tidak boleh memicu 'blink' (min 300 ms)
    out, t = feed(det, [sig()] * 5 + [sig(blink=0.9)] * 3 + [sig()] * 10)
    assert all(not o["blink"][0] for o in out) and out[-1]["blink"][1] == 0
    # kedip sengaja 600 ms: memicu tepat sekali
    out, t = feed(det, [sig(blink=0.9)] * 18 + [sig()] * 10, t)
    assert out[-1]["blink"][1] == 1 and any(o["blink"][0] for o in out)
    # pemicu kedua langsung setelah lepas (< cooldown) diabaikan, setelah cooldown diterima
    out, t = feed(det, [sig(blink=0.9)] * 12 + [sig()] * 2, t)
    # 12 frame = 396 ms > min hold 300 ms tetapi sebelumnya cooldown 250 ms sudah lewat (10 frame idle) -> terhitung
    assert out[-1]["blink"][1] == 2
    # buka mulut cepat 120 ms: terhitung (min 80 ms); tahan lama: n tidak bertambah selama masih aktif
    out, t = feed(det, [sig(mouth_open=0.7)] * 30, t)
    assert out[-1]["mouth_open"] == (True, 1)
    out, t = feed(det, [sig()] * 3, t)
    assert out[-1]["mouth_open"][0] is False


def test_actions_exclusive_and_wink_vs_blink():
    cal, _ = run_calibration(FakeUser())
    det = ActionDetector(cal)
    # senyum kuat + rahang sedikit di atas ambang: hanya yang skor relatifnya terbesar yang aktif
    p = cal.actions["mouth_open"]
    jaw_just_above = p["on"] + 0.02
    out, t = feed(det, [sig(smile=0.65, mouth_open=jaw_just_above)] * 15)
    assert out[-1]["smile"][0] and not out[-1]["mouth_open"][0]
    # wink kiri: bukan blink, bukan wink kanan
    det = ActionDetector(cal)
    out, t = feed(det, [sig(wink_left=0.7, wink_right=-0.7, blink=0.1)] * 15)
    assert out[-1]["wink_left"][0] and not out[-1]["blink"][0] and not out[-1]["wink_right"][0]
    # dua mata tertutup: blink, bukan wink
    det = ActionDetector(cal)
    out, t = feed(det, [sig(blink=0.85, wink_left=0.0, wink_right=0.0)] * 15)
    assert out[-1]["blink"][0] and not out[-1]["wink_left"][0] and not out[-1]["wink_right"][0]
    # hysteresis: sinyal turun sedikit di bawah ambang masuk tetapi di atas ambang keluar -> tetap aktif
    det = ActionDetector(cal)
    p = cal.actions["brow_raise"]
    mid = (p["on"] + p["off"]) / 2
    out, t = feed(det, [sig(brow_raise=p["peak"])] * 6 + [sig(brow_raise=mid)] * 10)
    assert out[-1]["brow_raise"][0]


def test_actions_disabled_never_fire():
    cal, _ = run_calibration(FakeUser(), skip=("smile",))
    det = ActionDetector(cal)
    out, _ = feed(det, [sig(smile=0.9)] * 20)
    assert out[-1]["smile"] == (False, 0)


def test_engine_messages_and_face_lost():
    cal, _ = run_calibration(FakeUser())
    eng = ControlEngine(cal)
    u = FakeUser()
    t = 0.0
    for _ in range(10):
        y, p = u.sample("center")
        m = eng.step(t, FaceFrame(y, p, 0, bs_neutral()), t_capture_ms=1000 + t)
        t += DT
    assert m["v"] == 2 and m["face"] and m["label"] == "center" and m["conf"] == 1.0
    assert [a["name"] for a in m["actions"]] == C.ACTION_NAMES
    assert len(encode(m)) < 600, len(encode(m))
    json.loads(encode(m).decode())
    ids = [m["frame_id"]]
    for _ in range(12):
        y, p = u.sample("left")
        m = eng.step(t, FaceFrame(y, p, 0, bs_neutral()))
        t += DT
    assert m["label"] == "left" and 0.8 <= m["conf"] <= 1.0 and m["frame_id"] > ids[0]
    # wajah hilang sesaat (100 ms): keadaan dipertahankan, conf tetap tinggi (agar Unity tidak menganggap netral)
    m = eng.step(t, None); t += DT
    m = eng.step(t, None); t += DT
    assert m["label"] == "left" and m["face"] and m["conf"] >= 0.8
    # hilang lama: none + semua aksi mati
    for _ in range(10):
        m = eng.step(t, None); t += DT
    assert m["label"] == "none" and not m["face"] and all(not a["on"] for a in m["actions"])
    # wajah kembali: pulih ke center tanpa sisa state
    y, p = u.sample("center")
    m = eng.step(t, FaceFrame(y, p, 0, bs_neutral()))
    assert m["face"] and m["label"] == "center"


def test_engine_counter_survives_loss():
    """Counter n hanya naik; paket yang hilang di UDP tidak membuat pemicu terlewat karena Unity membandingkan n."""
    cal, _ = run_calibration(FakeUser())
    eng = ControlEngine(cal)
    u = FakeUser()
    t, ns = 0.0, []
    for k in range(3):
        for _ in range(14):
            y, p = u.sample("center")
            m = eng.step(t, FaceFrame(y, p, 0, bs_with(jawOpen=0.75)))
            t += DT
        for _ in range(12):
            y, p = u.sample("center")
            m = eng.step(t, FaceFrame(y, p, 0, bs_neutral()))
            t += DT
        ns.append(next(a["n"] for a in m["actions"] if a["name"] == "mouth_open"))
    assert ns == [1, 2, 3], ns


def test_calibration_roundtrip():
    cal, _ = run_calibration(FakeUser())
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "c.json")
        cal.to_json(p)
        c2 = Calibration.from_json(p)
    assert c2.on_deg == cal.on_deg and c2.actions == cal.actions and c2.eye_swap == cal.eye_swap


def test_throughput():
    import time
    cal, _ = run_calibration(FakeUser())
    eng = ControlEngine(cal)
    u = FakeUser()
    t0 = time.perf_counter()
    for i in range(3000):
        y, p = u.sample("center")
        eng.step(i * DT, FaceFrame(y, p, 0, bs_neutral()))
    per = (time.perf_counter() - t0) / 3000 * 1000
    assert per < 1.0, per
    print(f"   (logika kontrol: {per:.3f} ms/frame)")


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"LULUS  {name}")
        except Exception as e:   # noqa
            failed += 1
            import traceback
            print(f"GAGAL  {name}: {type(e).__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} tes lulus")
    sys.exit(1 if failed else 0)
