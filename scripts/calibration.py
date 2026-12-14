"""Kalibrasi per pengguna: ambang gerak kepala dan ambang tiap aksi dihitung dari data pengguna sendiri.

Kalibrator tidak tahu soal kamera/MediaPipe: ia hanya menerima sampel (yaw, pitch, blendshape) per langkah,
sehingga bisa diuji dengan data sintetis. Antarmuka wizard ada di calibrate.py.
"""
import json
import time
from dataclasses import dataclass, field, asdict

import numpy as np

import config as C
from features import compute_signals

HEAD_STEPS = ["center", "left", "right", "up", "down"]


class CalibrationError(Exception):
    pass


@dataclass
class Calibration:
    yaw0: float                   # posisi netral sumbu HORIZONTAL (nama 'yaw' dipertahankan; isinya roll jika horiz_axis='roll')
    pitch0: float
    yaw_sign: int                 # +1/-1 agar  yaw_sign*(sudut-yaw0) > 0  berarti KIRI pengguna (menoleh / memiringkan kepala)
    pitch_sign: int               # +1/-1 agar  pitch_sign*(pitch-pitch0) > 0 berarti mendongak (ATAS)
    extent: dict                  # arah -> jangkauan (derajat) yang dicapai pengguna
    on_deg: dict                  # arah -> ambang masuk (derajat)
    off_deg: dict                 # arah -> ambang keluar (derajat)
    eye_swap: bool = False
    actions: dict = field(default_factory=dict)   # nama -> {enabled, base, peak, on, off}
    created: str = ""
    horiz_axis: str = "yaw"       # sumbu kiri/kanan saat kalibrasi ('yaw' atau 'roll'); berkas lama tanpa field ini = yaw

    def to_json(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(**d)


class Calibrator:
    def __init__(self):
        self.samples = {}   # langkah -> list of (yaw, pitch, bs)

    def add(self, step, yaw, pitch, bs):
        """'yaw' = sudut sumbu horizontal yang dipilih (roll atau yaw), lihat features.horizontal_angle."""
        self.samples.setdefault(step, []).append((float(yaw), float(pitch), dict(bs)))

    def count(self, step):
        return len(self.samples.get(step, []))

    # ---------------------------------------------------------------- hitung
    def finish(self):
        """Hitung kalibrasi. Mengembalikan (Calibration, daftar peringatan). Melempar CalibrationError
        jika gerakan kepala tidak cukup jelas."""
        warnings = []
        for s in HEAD_STEPS:
            if self.count(s) < 8:
                raise CalibrationError(f"langkah '{s}' hanya {self.count(s)} sampel (wajah sering hilang?) - ulangi")

        med = {s: (float(np.median([x[0] for x in self.samples[s]])),
                   float(np.median([x[1] for x in self.samples[s]]))) for s in HEAD_STEPS}
        yaw0, pitch0 = med["center"]

        # tanda ditentukan dari data: arah mana yang lebih besar nilainya
        yaw_sign = 1 if med["left"][0] > med["right"][0] else -1
        pitch_sign = 1 if med["up"][1] > med["down"][1] else -1
        ext = {
            "left": yaw_sign * (med["left"][0] - yaw0),
            "right": -yaw_sign * (med["right"][0] - yaw0),
            "up": pitch_sign * (med["up"][1] - pitch0),
            "down": -pitch_sign * (med["down"][1] - pitch0),
        }
        for d, v in ext.items():
            if v < C.HEAD_MIN_EXTENT_DEG:
                raise CalibrationError(
                    f"jangkauan arah '{d}' hanya {v:.1f} derajat (minimal {C.HEAD_MIN_EXTENT_DEG:.0f}). "
                    f"Gerakkan kepala lebih jauh atau periksa apakah langkah '{d}' dilakukan dengan benar")

        on_deg, off_deg = {}, {}
        for d, v in ext.items():
            on = max(C.HEAD_MIN_ON_DEG, C.HEAD_ON_RATIO * v)
            off = min(C.HEAD_OFF_RATIO * v, 0.75 * on)
            on_deg[d], off_deg[d] = on, off

        # arah kiri/kanan yang berbeda jauh -> beri tahu
        if max(ext["left"], ext["right"]) / min(ext["left"], ext["right"]) > 2.0:
            warnings.append("jangkauan kiri dan kanan berbeda lebih dari 2x "
                            "(wajar jika posisi duduk miring terhadap kamera)")

        eye_swap = self._decide_eye_swap(warnings)

        # ---- aksi: dasar (netral) dari semua frame langkah kepala, puncak dari langkah aksi ----
        neutral = [x for s in HEAD_STEPS for x in self.samples[s]]
        base_sig = [compute_signals(x[2], eye_swap) for x in neutral]
        actions = {}
        for a in C.ACTIONS:
            name = a["name"]
            if self.count(name) < 8:
                actions[name] = dict(enabled=False, base=0.0, peak=0.0, on=1.0, off=1.0)
                warnings.append(f"aksi '{name}' dilewati / data kurang -> dinonaktifkan")
                continue
            base = float(np.percentile([s[name] for s in base_sig], 90))
            act_sig = [compute_signals(x[2], eye_swap)[name] for x in self.samples[name]]
            peak = float(np.percentile(act_sig, 70))
            if peak - base < C.ACTION_MIN_SEPARATION:
                actions[name] = dict(enabled=False, base=base, peak=peak, on=1.0, off=1.0)
                warnings.append(f"aksi '{name}' kurang jelas (dasar {base:.2f}, puncak {peak:.2f}) -> dinonaktifkan")
                continue
            actions[name] = dict(
                enabled=True, base=base, peak=peak,
                on=base + C.ACTION_ON_RATIO * (peak - base),
                off=base + C.ACTION_OFF_RATIO * (peak - base))

        cal = Calibration(yaw0=yaw0, pitch0=pitch0, yaw_sign=yaw_sign, pitch_sign=pitch_sign,
                          extent=ext, on_deg=on_deg, off_deg=off_deg, eye_swap=eye_swap, actions=actions,
                          created=time.strftime("%Y-%m-%d %H:%M:%S"), horiz_axis=C.HORIZ_AXIS)
        return cal, warnings

    def _decide_eye_swap(self, warnings):
        """Tentukan apakah 'eyeBlinkLeft' = mata kanan pengguna, dari langkah wink_left / wink_right."""
        votes = 0.0
        def mean(step, key):
            return float(np.mean([x[2].get(key, 0.0) for x in self.samples[step]]))
        if self.count("wink_left") >= 8:
            diff = mean("wink_left", "eyeBlinkRight") - mean("wink_left", "eyeBlinkLeft")
            if abs(diff) > 0.2:
                votes += 1 if diff > 0 else -1
        if self.count("wink_right") >= 8:
            diff = mean("wink_right", "eyeBlinkLeft") - mean("wink_right", "eyeBlinkRight")
            if abs(diff) > 0.2:
                votes += 1 if diff > 0 else -1
        if votes == 0 and (self.count("wink_left") >= 8 or self.count("wink_right") >= 8):
            warnings.append("kiri/kanan mata tidak bisa dipastikan dari data (wink kurang jelas); "
                            "dianggap tidak tertukar")
        return votes > 0
