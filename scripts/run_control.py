"""Runtime game: webcam -> MediaPipe -> kontrol (kepala + aksi wajah) -> UDP ke Unity.

  python scripts/run_control.py --landmarker face_landmarker.task --calibration calibration.json --show

Tombol di jendela --show:  q = keluar,  z = jadikan pose sekarang sebagai posisi netral baru
Paket UDP (JSON, satu per frame, 127.0.0.1:5005) - lihat control.ControlEngine.step untuk isinya.
"""
import argparse
import csv
import socket
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

import config as C
from calibration import Calibration
from control import ControlEngine, encode
from features import compute_signals, extract, horizontal_angle, make_landmarker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarker", default=C.LANDMARKER_PATH)
    ap.add_argument("--calibration", default=C.CALIBRATION_PATH)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--host", default=C.UDP_HOST)
    ap.add_argument("--port", type=int, default=C.UDP_PORT)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--log", default=None, help="simpan log per frame ke berkas CSV (untuk evaluasi)")
    args = ap.parse_args()

    cal = Calibration.from_json(args.calibration)
    if cal.horiz_axis != C.HORIZ_AXIS:
        raise SystemExit(f"Kalibrasi ini dibuat untuk sumbu '{cal.horiz_axis}', tetapi config.HORIZ_AXIS = "
                         f"'{C.HORIZ_AXIS}'. Jalankan ulang scripts/calibrate.py.")
    engine = ControlEngine(cal)
    landmarker = make_landmarker(args.landmarker, video=True)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest = (args.host, args.port)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit(f"Kamera {args.camera} tidak bisa dibuka")

    log_f = log_w = None
    if args.log:
        log_f = open(args.log, "w", newline="", encoding="utf-8")
        log_w = csv.writer(log_f)
        log_w.writerow(["t_ms", "face", "horiz_raw", "pitch_raw", "dyaw", "dpitch", "label", "conf", "proc_ms"]
                       + [f"sig_{n}" for n in C.ACTION_NAMES] + [f"on_{n}" for n in C.ACTION_NAMES])

    last_ts, fps_t, fps_n, fps = -1, time.time(), 0, 0.0
    proc = deque(maxlen=300)
    print(f"Mengirim ke udp://{args.host}:{args.port} | aksi aktif: "
          f"{[n for n, p in cal.actions.items() if p['enabled']]}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            t_wall_ms = time.time() * 1000.0
            t0 = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = int(time.monotonic() * 1000)
            ts = ts if ts > last_ts else last_ts + 1
            last_ts = ts
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = landmarker.detect_for_video(img, ts)
            face = extract(res)
            proc_ms = (time.perf_counter() - t0) * 1000.0
            msg = engine.step(ts, face, t_capture_ms=t_wall_ms, infer_ms=proc_ms)
            sock.sendto(encode(msg), dest)
            proc.append(proc_ms)

            if log_w:
                sig = compute_signals(face.bs, cal.eye_swap) if face else {n: 0.0 for n in C.ACTION_NAMES}
                on = {a["name"]: a["on"] for a in msg["actions"]}
                horiz_raw = f"{horizontal_angle(face, C.HORIZ_AXIS):.2f}" if face else ""
                pitch_raw = f"{face.pitch:.2f}" if face else ""
                log_w.writerow([ts, int(msg["face"]), horiz_raw, pitch_raw, msg["yaw"], msg["pitch"],
                                msg["label"], msg["conf"], f"{proc_ms:.2f}"]
                               + [f"{sig[n]:.3f}" for n in C.ACTION_NAMES]
                               + [int(on[n]) for n in C.ACTION_NAMES])

            fps_n += 1
            if time.time() - fps_t >= 1.0:
                fps, fps_n, fps_t = fps_n / (time.time() - fps_t), 0, time.time()

            if args.show:
                view = frame if args.no_mirror else cv2.flip(frame, 1)
                head_txt = (f"{msg['label']}  {C.HORIZ_AXIS} {msg['yaw']:+.0f} pitch {msg['pitch']:+.0f}  "
                            f"{fps:.0f} fps  {proc_ms:.1f} ms")
                cv2.putText(view, head_txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                y = 56
                for a in msg["actions"]:
                    if cal.actions[a["name"]]["enabled"]:
                        col = (0, 255, 0) if a["on"] else (160, 160, 160)
                        cv2.putText(view, f"{a['name']}: {'ON ' if a['on'] else 'off'}  x{a['n']}", (10, y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
                        y += 24
                cv2.imshow("kontrol (q=keluar, z=netral baru)", view)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("z"):
                    engine.head.recenter()
                    print("posisi netral diperbarui")
    except KeyboardInterrupt:
        pass
    finally:
        if proc:
            a = np.array(proc)
            print(f"proses per frame: median {np.median(a):.1f} ms | p95 {np.percentile(a, 95):.1f} ms "
                  f"| maks {a.max():.1f} ms")
        if log_f:
            log_f.close()
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
