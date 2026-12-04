"""Ringkas berkas CSV dari  run_control.py --log  untuk laporan evaluasi.

  python scripts/summarize_log.py sesi_diam.csv
Keluaran: lama sesi, fps, waktu proses per frame, persentase wajah hilang, jumlah segmen tiap label kepala,
jumlah pemicu tiap aksi, dan lama tiap aksi aktif. Untuk uji DIAM (tidak bergerak), semua angka selain 'center'
dan 0 pemicu adalah salah-picu.
"""
import csv
import sys

import numpy as np


def summarize(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("berkas kosong")
    t = np.array([float(r["t_ms"]) for r in rows]) / 1000.0
    dur = float(t[-1] - t[0])
    out = {"frame": len(rows), "durasi_s": round(dur, 1), "fps": round((len(rows) - 1) / dur, 1) if dur > 0 else 0.0}
    proc = np.array([float(r["proc_ms"]) for r in rows])
    out["proses_median_ms"] = round(float(np.median(proc)), 2)
    out["proses_p95_ms"] = round(float(np.percentile(proc, 95)), 2)
    out["wajah_hilang_persen"] = round(100.0 * sum(1 for r in rows if r["face"] == "0") / len(rows), 1)

    seg = {}
    prev = None
    for r in rows:
        if r["label"] != prev:
            seg[r["label"]] = seg.get(r["label"], 0) + 1
            prev = r["label"]
    out["segmen_label"] = seg

    names = [k[3:] for k in rows[0].keys() if k.startswith("on_")]
    trig, held = {}, {}
    for n in names:
        col = [int(r[f"on_{n}"]) for r in rows]
        trig[n] = sum(1 for a, b in zip([0] + col, col) if b == 1 and a == 0)
        held[n] = round(float(sum(col)) / len(col) * float(dur), 2) if len(col) else 0.0
    out["pemicu_aksi"] = trig
    out["detik_aktif_aksi"] = held
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    s = summarize(sys.argv[1])
    for k, v in s.items():
        print(f"{k:<22} {v}")
