"""Wizard kalibrasi (jalankan SEKALI per pengguna / tiap berpindah posisi duduk atau kamera).

  python scripts/calibrate.py --landmarker face_landmarker.task

Urutan: 5 pose kepala (center, left, right, up, down), lalu 6 aksi wajah. Tiap langkah: bersiap 2 detik lalu merekam
1,5 detik. Tekan 's' saat bersiap untuk MELEWATI aksi (aksi itu dinonaktifkan). 'q' = batal.
Hasil: calibration.json
"""
import argparse
import sys
import time

import cv2
import mediapipe as mp
import numpy as np

import config as C
from calibration import HEAD_STEPS, Calibrator, CalibrationError
from features import extract, horizontal_angle, make_landmarker

HEAD_PROMPTS = {
    "center": "LIHAT LURUS ke layar (posisi netral), tenang",
    "up": "DONGAKKAN KEPALA (dagu naik), tahan",
    "down": "TUNDUKKAN KEPALA (dagu turun), tahan",
}
if C.HORIZ_AXIS == "roll":
    HEAD_PROMPTS["center"] = "LIHAT LURUS ke layar, kepala TEGAK (posisi netral), tenang"
    HEAD_PROMPTS["left"] = "MIRINGKAN KEPALA KE KIRI-MU (telinga kiri ke bahu kiri), tahan"
    HEAD_PROMPTS["right"] = "MIRINGKAN KEPALA KE KANAN-MU (telinga kanan ke bahu kanan), tahan"
else:
    HEAD_PROMPTS["left"] = "TOLEH KEPALA KE KIRI-MU sejauh yang nyaman, tahan"
    HEAD_PROMPTS["right"] = "TOLEH KEPALA KE KANAN-MU sejauh yang nyaman, tahan"


def put(img, text, y, color=(255, 255, 255), scale=0.7, thick=2):
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3)
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarker", default=C.LANDMARKER_PATH)
    ap.add_argument("--out", default=C.CALIBRATION_PATH)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-mirror", action="store_true",
                    help="jangan cerminkan tampilan (hanya tampilan; perhitungan tidak terpengaruh)")
    args = ap.parse_args()

    steps = [(s, HEAD_PROMPTS[s], False) for s in HEAD_STEPS] + [(a["name"], a["prompt"], True) for a in C.ACTIONS]
    landmarker = make_landmarker(args.landmarker, video=True)
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        sys.exit(f"Kamera {args.camera} tidak bisa dibuka")

    cal = Calibrator()
    last_ts = -1

    def grab():
        nonlocal last_ts
        ok, frame = cap.read()
        if not ok:
            return None, None
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = int(time.monotonic() * 1000)
        ts = ts if ts > last_ts else last_ts + 1
        last_ts = ts
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = landmarker.detect_for_video(img, ts)
        view = frame if args.no_mirror else cv2.flip(frame, 1)
        return view, extract(res)

    try:
        for i, (name, prompt, optional) in enumerate(steps, 1):
            head = f"[{i}/{len(steps)}] {name}"
            # ---- bersiap ----
            t0 = time.time()
            skipped = False
            while time.time() - t0 < C.CAL_PREPARE_S:
                view, ff = grab()
                if view is None:
                    continue
                put(view, head, 28, (0, 255, 255))
                put(view, prompt, 58)
                left_s = C.CAL_PREPARE_S - (time.time() - t0)
                hint = "   (s = lewati)" if optional else ""
                put(view, f"mulai dalam {left_s:.1f} s" + hint, 88, (200, 200, 200))
                if ff is None:
                    put(view, "WAJAH TIDAK TERDETEKSI", 460, (0, 0, 255))
                cv2.imshow("kalibrasi", view)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    sys.exit("dibatalkan")
                if k == ord("s") and optional:
                    skipped = True
                    break
            if skipped:
                continue
            # ---- rekam ----
            t0 = time.time()
            while time.time() - t0 < C.CAL_RECORD_S:
                view, ff = grab()
                if view is None:
                    continue
                if ff is not None:
                    cal.add(name, horizontal_angle(ff, C.HORIZ_AXIS), ff.pitch, ff.bs)
                frac = (time.time() - t0) / C.CAL_RECORD_S
                put(view, head + "  MEREKAM", 28, (0, 0, 255))
                put(view, prompt, 58)
                cv2.rectangle(view, (12, 100), (12 + int(300 * frac), 116), (0, 255, 0), -1)
                if ff is not None:
                    jaw = ff.bs.get('jawOpen', 0)
                    put(view, f"{C.HORIZ_AXIS} {horizontal_angle(ff, C.HORIZ_AXIS):+.1f}  pitch {ff.pitch:+.1f}  rahang {jaw:.2f}",
                        450, (200, 255, 200), 0.6, 1)
                cv2.imshow("kalibrasi", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    sys.exit("dibatalkan")
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()

    try:
        result, warnings = cal.finish()
    except CalibrationError as e:
        sys.exit(f"KALIBRASI GAGAL: {e}\nJalankan ulang skrip ini.")
    result.to_json(args.out)

    print(f"\nKalibrasi tersimpan di {args.out}")
    print(f"sumbu kiri/kanan: {result.horiz_axis}")
    print(f"posisi netral: {result.horiz_axis} {result.yaw0:+.1f}  pitch {result.pitch0:+.1f}  "
          f"(tanda {result.horiz_axis} {result.yaw_sign:+d}, pitch {result.pitch_sign:+d})")
    for d in ("left", "right", "up", "down"):
        print(f"  {d:<6} jangkauan {result.extent[d]:5.1f} deg | masuk >= {result.on_deg[d]:4.1f} "
              f"| keluar < {result.off_deg[d]:4.1f}")
    print(f"mata kiri/kanan tertukar: {result.eye_swap}")
    for name, p in result.actions.items():
        status = "AKTIF" if p["enabled"] else "nonaktif"
        print(f"  {name:<11} {status:<9} dasar {p['base']:.2f} puncak {p['peak']:.2f} ambang {p['on']:.2f}")
    for w in warnings:
        print("  PERINGATAN:", w)


if __name__ == "__main__":
    main()
