"""Dari hasil MediaPipe Face Landmarker -> sudut kepala (derajat) dan sinyal ekspresi wajah (blendshape).

Hanya fungsi murni (numpy), kecuali extract() yang membaca objek hasil MediaPipe.
"""
import math
from dataclasses import dataclass, field

import numpy as np

# Blendshape yang dipakai (nama resmi keluaran Face Landmarker; skor 0..1)
BLENDSHAPES_USED = [
    "jawOpen", "eyeBlinkLeft", "eyeBlinkRight",
    "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "mouthSmileLeft", "mouthSmileRight",
]


@dataclass
class FaceFrame:
    yaw: float                      # derajat, tanda MENTAH dari matriks (diperbaiki oleh kalibrasi)
    pitch: float
    roll: float
    bs: dict = field(default_factory=dict)   # nama blendshape -> skor 0..1 (hanya BLENDSHAPES_USED)


def horizontal_angle(face, axis):
    """Sudut yang dipakai untuk kiri/kanan: 'roll' (miring kepala) atau 'yaw' (menoleh)."""
    if axis == "roll":
        return face.roll
    if axis == "yaw":
        return face.yaw
    raise ValueError(f"HORIZ_AXIS harus 'roll' atau 'yaw', bukan {axis!r}")


def head_angles_from_matrix(M):
    """Matriks transformasi wajah 4x4 (kanonik -> kamera) -> (yaw, pitch, roll) dalam derajat.

    Kita tidak memakai sudut Euler, tetapi arah 'depan' wajah (kolom ke-3 rotasi) di ruang kamera:
      yaw   = atan2(fx, |fz|)               -> menoleh kiri/kanan
      pitch = atan2(fy, sqrt(fx^2 + fz^2))  -> mendongak/menunduk
      roll  = atan2(ux, |uy|)               -> memiringkan kepala (u = arah 'atas' wajah)
    Sumbu x kamera = horizontal dan y = vertikal pada konvensi apa pun, sehingga pemisahan yaw/pitch aman.
    TANDA (kiri/kanan, atas/bawah) tidak diasumsikan: ditentukan oleh kalibrasi.
    """
    M = np.asarray(M, dtype=np.float64)
    if M.shape != (4, 4):
        raise ValueError(f"matriks harus 4x4, dapat {M.shape}")
    R = M[:3, :3]
    norms = np.linalg.norm(R, axis=0)
    if np.any(norms < 1e-9):
        raise ValueError("matriks rotasi tidak valid")
    R = R / norms                       # buang skala (jika ada)
    fwd, up = R[:, 2], R[:, 1]
    yaw = math.degrees(math.atan2(fwd[0], abs(fwd[2])))
    pitch = math.degrees(math.atan2(fwd[1], math.hypot(fwd[0], fwd[2])))
    roll = math.degrees(math.atan2(up[0], abs(up[1])))
    return yaw, pitch, roll


def compute_signals(bs, eye_swap=False):
    """Blendshape -> sinyal tiap aksi (0..1, makin besar makin 'aktif').

    eye_swap=True jika 'eyeBlinkLeft' ternyata mata KANAN pengguna (ditentukan saat kalibrasi).
    wink = selisih kedipan kedua mata, sehingga kedip dua mata (blink) tidak ikut terhitung wink.
    """
    left = float(bs.get("eyeBlinkLeft", 0.0))
    right = float(bs.get("eyeBlinkRight", 0.0))
    if eye_swap:
        left, right = right, left       # left = mata kiri PENGGUNA
    brow = (bs.get("browInnerUp", 0.0) + bs.get("browOuterUpLeft", 0.0) + bs.get("browOuterUpRight", 0.0)) / 3.0
    smile = (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)) / 2.0
    return {
        "mouth_open": float(bs.get("jawOpen", 0.0)),
        "blink": min(left, right),
        "wink_left": left - right,
        "wink_right": right - left,
        "brow_raise": float(brow),
        "smile": float(smile),
    }


def extract(result):
    """Hasil FaceLandmarker (harus dibuat dengan output_face_blendshapes dan
    output_facial_transformation_matrixes = True) -> FaceFrame, atau None jika wajah tidak ada."""
    if not result.face_landmarks or not result.facial_transformation_matrixes:
        return None
    try:
        yaw, pitch, roll = head_angles_from_matrix(result.facial_transformation_matrixes[0])
    except ValueError:
        return None
    bs = {}
    if result.face_blendshapes:
        for c in result.face_blendshapes[0]:
            if c.category_name in BLENDSHAPES_USED:
                bs[c.category_name] = float(c.score)
    return FaceFrame(yaw, pitch, roll, bs)


def make_landmarker(model_path, video=True):
    """Face Landmarker dengan blendshape + matriks pose aktif. video=True untuk webcam."""
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(opts)
