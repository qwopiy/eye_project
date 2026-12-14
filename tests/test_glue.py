"""Uji 'perekat': calibrate.py dan run_control.py dijalankan penuh dengan kamera + landmarker PALSU
(mp.Image, soket UDP, berkas CSV/JSON betulan). Tidak menguji model MediaPipe itu sendiri."""
import json
import os
import socket
import sys
import tempfile
import time
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.dirname(__file__))
import cv2
import config as C
C.HORIZ_AXIS = "yaw"   # uji ini memeriksa logika sumbu yaw; sumbu roll diuji di test_roll.py
import calibrate
import run_control
from calibration import Calibration
from test_logic import FakeUser, rot_matrix

USER = FakeUser()


def result_for(pose, act=None):
    y, p = USER.sample(pose)
    bs = USER.action_bs(act)   # netral jika act None -> action_bs(None) tidak mengubah apa pun
    cats = [NS(category_name=k, score=v) for k, v in bs.items()]
    return NS(face_landmarks=[[NS(x=.5, y=.5)]], face_blendshapes=[cats], facial_transformation_matrixes=[rot_matrix(y, p)])


EMPTY = NS(face_landmarks=[], face_blendshapes=[], facial_transformation_matrixes=[])


class FakeCap:
    reads_left = 10 ** 9
    delay = 0.002

    def __init__(self, *a, **k): pass
    def isOpened(self): return True
    def set(self, *a): return True
    def release(self): pass

    def read(self):
        time.sleep(FakeCap.delay)
        if FakeCap.reads_left <= 0:
            raise KeyboardInterrupt
        FakeCap.reads_left -= 1
        return True, np.zeros((480, 640, 3), np.uint8)


def patch_cv2():
    cv2.VideoCapture = FakeCap
    cv2.imshow = lambda *a, **k: None
    cv2.waitKey = lambda *a, **k: -1
    cv2.destroyAllWindows = lambda *a, **k: None


def test_calibrate_glue():
    patch_cv2()
    C.CAL_PREPARE_S, C.CAL_RECORD_S = 0.05, 0.25
    cur = {"step": "center"}
    orig_put = calibrate.put

    def spy_put(img, text, y, *a, **k):
        if text.startswith("["):
            cur["step"] = text.split("]")[1].split()[0]
        return orig_put(img, text, y, *a, **k)

    calibrate.put = spy_put

    class FakeLM:
        def detect_for_video(self, img, ts):
            assert img.width == 640 and img.height == 480          # mp.Image betulan
            s = cur["step"]
            return result_for("center", s) if s in C.ACTION_NAMES else result_for(s)
        def close(self): pass

    calibrate.make_landmarker = lambda *a, **k: FakeLM()
    FakeCap.reads_left = 10 ** 9
    FakeCap.delay = 0.002
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "cal.json")
        sys.argv = ["calibrate.py", "--out", out]
        calibrate.main()
        cal = Calibration.from_json(out)
    assert all(p["enabled"] for p in cal.actions.values()), cal.actions
    assert cal.extent["left"] > 20 and cal.extent["up"] > 12
    print("   kalibrasi lewat perekat OK: ext", {k: round(v, 1) for k, v in cal.extent.items()})


def test_run_control_glue():
    patch_cv2()
    C.CAL_PREPARE_S, C.CAL_RECORD_S = 0.05, 0.25
    # kalibrasi dari kalibrator langsung
    from test_logic import run_calibration
    cal, _ = run_calibration(USER)
    script = ([("center", None)] * 20 + [("left", None)] * 20 + [("center", "mouth_open")] * 12 +
              [("center", None)] * 12 + [("up", None)] * 12 + [("center", None)] * 10)
    script += [None] * 12 + [("center", None)] * 10          # wajah hilang 12 frame (> FACE_LOST_MS)
    idx = {"i": 0}

    class FakeLM:
        def detect_for_video(self, img, ts):
            k = idx["i"]; idx["i"] += 1
            e = script[min(k, len(script) - 1)]
            return EMPTY if e is None else result_for(*e)
        def close(self): pass

    run_control.make_landmarker = lambda *a, **k: FakeLM()
    FakeCap.reads_left = len(script)
    FakeCap.delay = 0.02          # ~50 fps agar jam nyata berjalan seperti kamera sungguhan
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0)); rx.settimeout(0.2)
    port = rx.getsockname()[1]
    with tempfile.TemporaryDirectory() as d:
        cpath, lpath = os.path.join(d, "cal.json"), os.path.join(d, "log.csv")
        cal.to_json(cpath)
        sys.argv = ["run_control.py", "--calibration", cpath, "--port", str(port), "--log", lpath, "--show"]
        run_control.main()
        pk = []
        try:
            while True:
                pk.append(json.loads(rx.recv(4096).decode()))
        except socket.timeout:
            pass
        rows = open(lpath, encoding="utf-8").read().strip().splitlines()
    assert len(pk) >= len(script) - 3, (len(pk), len(script))     # UDP loopback boleh kehilangan sedikit
    labels = [p["label"] for p in pk]
    assert "left" in labels and "up" in labels and "none" in labels, set(labels)
    assert any(a["on"] for p in pk for a in p["actions"] if a["name"] == "mouth_open")
    assert max(a["n"] for p in pk for a in p["actions"] if a["name"] == "mouth_open") == 1
    assert [p["frame_id"] for p in pk] == sorted(p["frame_id"] for p in pk)
    assert len(rows) == len(script) + 1 and rows[0].startswith("t_ms,face")
    print(f"   run_control lewat perekat OK: {len(pk)} paket, label {sorted(set(labels))}")


if __name__ == "__main__":
    bad = 0
    for name, fn in [("test_calibrate_glue", test_calibrate_glue), ("test_run_control_glue", test_run_control_glue)]:
        try:
            fn(); print("LULUS ", name)
        except Exception as e:
            bad += 1
            import traceback; print("GAGAL ", name, type(e).__name__, e); traceback.print_exc()
    sys.exit(1 if bad else 0)
