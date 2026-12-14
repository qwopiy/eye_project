"""Logika kontrol: sudut kepala -> 5 kelas, sinyal wajah -> aksi, lalu digabung jadi satu paket UDP.

Semua kelas di sini murni Python (tanpa kamera/MediaPipe) agar bisa diuji dengan data sintetis.
"""
import json

import config as C
from features import compute_signals, horizontal_angle


class HeadClassifier:
    """Sudut kepala (derajat) -> center / left / right / up / down.

    Langkah per frame:
      1. penghalus EMA pada sudut horizontal (roll/yaw, lihat config.HORIZ_AXIS) dan pitch
      2. selisih terhadap posisi netral hasil kalibrasi, diberi tanda agar kiri/atas positif
      3. tiap arah dinormalisasi: nilai >= 1 berarti melewati ambang masuk pengguna itu sendiri
      4. arah dengan nilai normal terbesar menang (jangkauan kiri/kanan/atas/bawah bisa beda, tetap adil)
      5. hysteresis: arah yang sedang aktif bertahan sampai nilainya turun di bawah ambang keluar
      6. debounce: arah baru harus muncul HEAD_ENTER_FRAMES frame berturut-turut
    """

    def __init__(self, cal):
        self.cal = cal
        self.reset()

    def reset(self):
        self.yaw_f = None
        self.pitch_f = None
        self.label = "center"
        self._cand = "center"
        self._cand_n = 0

    def recenter(self):
        """Jadikan pose saat ini sebagai posisi netral baru (tombol 'z' saat bermain, mis. setelah bergeser duduk)."""
        if self.yaw_f is not None:
            self.cal.yaw0, self.cal.pitch0 = self.yaw_f, self.pitch_f

    def _normalized(self, dy, dp):
        c = self.cal
        n = {"left": 0.0, "right": 0.0, "up": 0.0, "down": 0.0}
        if dy > 0:
            n["left"] = dy / c.on_deg["left"]
        else:
            n["right"] = -dy / c.on_deg["right"]
        if dp > 0:
            n["up"] = dp / c.on_deg["up"]
        else:
            n["down"] = -dp / c.on_deg["down"]
        return n

    def update(self, yaw, pitch):
        """Mengembalikan (label, strength, dyaw, dpitch). strength = jarak ke ambang masuk (1.0 = tepat di ambang)."""
        a = C.POSE_EMA_ALPHA
        self.yaw_f = yaw if self.yaw_f is None else a * yaw + (1 - a) * self.yaw_f
        self.pitch_f = pitch if self.pitch_f is None else a * pitch + (1 - a) * self.pitch_f
        c = self.cal
        dy = c.yaw_sign * (self.yaw_f - c.yaw0)
        dp = c.pitch_sign * (self.pitch_f - c.pitch0)
        n = self._normalized(dy, dp)

        best = max(n, key=n.get)
        cur = self.label
        keep = 0.0
        if cur != "center":
            keep = c.off_deg[cur] / c.on_deg[cur]       # < 1
        if cur != "center" and n[cur] >= keep and not (best != cur and n[best] >= 1.0 and n[best] > n[cur]):
            raw = cur
        elif n[best] >= 1.0:
            raw = best
        else:
            raw = "center"

        # debounce
        if raw == self.label:
            self._cand, self._cand_n = raw, 0
        else:
            if raw == self._cand:
                self._cand_n += 1
            else:
                self._cand, self._cand_n = raw, 1
            need = C.HEAD_EXIT_FRAMES if raw == "center" else C.HEAD_ENTER_FRAMES
            if self._cand_n >= need:
                self.label, self._cand_n = raw, 0
        strength = 0.0 if self.label == "center" else n[self.label]
        return self.label, strength, dy, dp


class ActionDetector:
    """Sinyal wajah -> aksi. Tiap aksi punya: ambang masuk/keluar (hysteresis), waktu tahan minimal (anti
    salah-picu), dan cooldown. Hanya SATU aksi yang boleh aktif dalam satu waktu (yang skor relatifnya terbesar),
    karena banyak ekspresi saling bocor (senyum ikut membuka rahang, buka mulut ikut mengangkat alis)."""

    def __init__(self, cal, actions=None):
        self.cal = cal
        self.defs = {a["name"]: a for a in (actions or C.ACTIONS)}
        self.reset()

    def reset(self):
        self.state = {n: dict(on=False, n=0, since=None, cool_until=0.0) for n in self.defs}

    def _norm(self, name, x):
        p = self.cal.actions[name]
        return (x - p["base"]) / max(1e-6, p["peak"] - p["base"])

    def update(self, t_ms, signals):
        """signals: dict nama -> nilai (dari compute_signals). Mengembalikan dict nama -> state (on, n)."""
        eligible = {}
        for name in self.defs:
            p = self.cal.actions.get(name)
            if not p or not p["enabled"]:
                continue
            st = self.state[name]
            th = p["off"] if st["on"] else p["on"]       # hysteresis
            if signals[name] >= th:
                eligible[name] = self._norm(name, signals[name])
        winner = max(eligible, key=eligible.get) if eligible else None

        for name in self.defs:
            st = self.state[name]
            if name == winner:
                if st["since"] is None:
                    st["since"] = t_ms
                if (not st["on"] and t_ms - st["since"] >= self.defs[name]["min_hold_ms"]
                        and t_ms >= st["cool_until"]):
                    st["on"] = True
                    st["n"] += 1
            else:
                st["since"] = None
                if st["on"]:
                    st["on"] = False
                    st["cool_until"] = t_ms + self.defs[name]["cooldown_ms"]
        return {n: (s["on"], s["n"]) for n, s in self.state.items()}

    def all_off(self, t_ms):
        for name, st in self.state.items():
            st["since"] = None
            if st["on"]:
                st["on"] = False
                st["cool_until"] = t_ms + self.defs[name]["cooldown_ms"]


class ControlEngine:
    """Gabungan: terima FaceFrame (atau None) -> hasilkan dict pesan UDP v2."""

    def __init__(self, cal):
        self.cal = cal
        self.head = HeadClassifier(cal)
        self.actions = ActionDetector(cal)
        self.last_face_ms = None
        self.frame_id = 0
        self._last_strength = 0.0

    def step(self, t_ms, face, t_capture_ms=None, infer_ms=0.0):
        """t_ms: jam monoton (ms) untuk logika waktu. face: FaceFrame atau None."""
        if face is not None:
            self.last_face_ms = t_ms
        lost = self.last_face_ms is None or (t_ms - self.last_face_ms) > C.FACE_LOST_MS

        if face is not None:
            label, strength, dy, dp = self.head.update(horizontal_angle(face, C.HORIZ_AXIS), face.pitch)
            self._last_strength = strength
            acts = self.actions.update(t_ms, compute_signals(face.bs, self.cal.eye_swap))
            face_ok, yaw_d, pitch_d = True, dy, dp
        elif lost:
            self.head.reset()
            self.actions.all_off(t_ms)
            label, strength, face_ok, yaw_d, pitch_d = "center", 0.0, False, 0.0, 0.0
            self._last_strength = 0.0
            acts = {n: (False, s["n"]) for n, s in self.actions.state.items()}
        else:   # kehilangan wajah sesaat (< FACE_LOST_MS): pertahankan keadaan terakhir
            label, strength, face_ok, yaw_d, pitch_d = self.head.label, self._last_strength, True, 0.0, 0.0
            acts = {n: (s["on"], s["n"]) for n, s in self.actions.state.items()}

        msg = {
            "v": C.PROTOCOL_VERSION,
            "frame_id": self.frame_id,
            "t_capture_ms": round(t_capture_ms if t_capture_ms is not None else t_ms, 1),
            "face": face_ok,
            "label": label if face_ok else "none",
            "conf": round(min(1.0, 0.5 + 0.5 * strength), 3) if label != "center" else 1.0,
            "yaw": round(yaw_d, 1),
            "pitch": round(pitch_d, 1),
            "actions": [{"name": n, "on": bool(on), "n": int(cnt)} for n, (on, cnt) in acts.items()],
            "model": "mediapipe",
            "infer_ms": round(float(infer_ms), 2),
        }
        self.frame_id += 1
        return msg


def encode(msg):
    return json.dumps(msg, separators=(",", ":")).encode("utf-8")
