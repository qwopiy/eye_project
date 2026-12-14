"""Uji sumbu ROLL (miring kepala) untuk kiri/kanan:  python -m pytest tests/test_roll.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.dirname(__file__))
import config as C
from calibration import Calibrator, HEAD_STEPS
from control import ControlEngine
from features import FaceFrame, head_angles_from_matrix, horizontal_angle
from test_logic import bs_neutral, rot_matrix

rng = np.random.default_rng(3)
DT = 33.0


def setup_module(_):
    C.HORIZ_AXIS = "roll"


def teardown_module(_):
    C.HORIZ_AXIS = "yaw"      # kembalikan agar uji lain (yang memakai yaw) tidak terganggu


def frame(yaw=0.0, pitch=0.0, roll=0.0, noise=0.6):
    """FaceFrame dari matriks rotasi sintetis (jalur yang sama dengan MediaPipe)."""
    y, p, r = head_angles_from_matrix(rot_matrix(yaw, pitch, roll))
    return FaceFrame(y + rng.normal(0, noise), p + rng.normal(0, noise), r + rng.normal(0, noise), bs_neutral())


def calibrate(sign=+1):
    """Pengguna sintetis: miring kiri = roll mentah +sign*25, kanan = -sign*22; dongak +18, tunduk -20."""
    poses = dict(center=(0, 0), left=(sign * 25, 0), right=(-sign * 22, 0), up=(0, 18), down=(0, -20))
    cal = Calibrator()
    for s in HEAD_STEPS:
        r, p = poses[s]
        for _ in range(45):
            f = frame(pitch=p, roll=r)
            cal.add(s, horizontal_angle(f, "roll"), f.pitch, f.bs)
    out, warn = cal.finish()
    return out


def drive(engine, n, **kw):
    labels = []
    for i in range(n):
        labels.append(engine.step(i * DT, frame(**kw))["label"])
    return labels


def test_horizontal_angle_selects_axis():
    f = FaceFrame(yaw=11.0, pitch=2.0, roll=-7.0)
    assert horizontal_angle(f, "roll") == -7.0 and horizontal_angle(f, "yaw") == 11.0


def test_calibration_records_axis():
    cal = calibrate()
    assert cal.horiz_axis == "roll"
    assert cal.extent["left"] > 20 and cal.extent["right"] > 18


def test_tilt_gives_left_right_for_both_raw_signs():
    for sign in (+1, -1):
        cal = calibrate(sign)
        eng = ControlEngine(cal)
        assert drive(eng, 20)[-1] == "center"
        assert drive(eng, 20, roll=sign * 25)[-1] == "left"
        assert drive(eng, 20)[-1] == "center"
        assert drive(eng, 20, roll=-sign * 22)[-1] == "right"
        assert drive(eng, 20)[-1] == "center"


def test_turning_head_no_longer_triggers_left_right():
    eng = ControlEngine(calibrate())
    drive(eng, 20)
    for yaw in (30, -30):
        assert set(drive(eng, 40, yaw=yaw)) <= {"center"}, yaw


def test_up_down_still_work():
    eng = ControlEngine(calibrate())
    drive(eng, 20)
    assert drive(eng, 20, pitch=18)[-1] == "up"
    drive(eng, 20)
    assert drive(eng, 20, pitch=-20)[-1] == "down"


def test_pitch_with_slight_turn_does_not_leak_into_left_right():
    """Dongak/tunduk sambil agak menoleh tidak boleh dibaca sebagai miring."""
    eng = ControlEngine(calibrate())
    drive(eng, 20)
    labs = drive(eng, 60, yaw=12, pitch=18) + drive(eng, 60, yaw=-12, pitch=-20)
    assert "left" not in labs and "right" not in labs, set(labs)


def test_message_still_has_game_labels():
    eng = ControlEngine(calibrate())
    drive(eng, 5)
    msg = eng.step(1000.0, frame(roll=25))
    assert msg["label"] in {"center", "left"} and msg["face"] is True
