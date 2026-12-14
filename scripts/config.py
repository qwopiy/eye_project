"""Konfigurasi bersama (kontrol KEPALA + AKSI WAJAH, hanya MediaPipe, tanpa model terlatih).
Ubah angka di sini, bukan di tiap skrip."""

# ---------------- Jaringan ----------------
UDP_HOST = "127.0.0.1"
UDP_PORT = 5005                    # sama dengan port di PlayerInputHandler (Unity)
LANDMARKER_PATH = "face_landmarker.task"
CALIBRATION_PATH = "calibration.json"
PROTOCOL_VERSION = 2

# ---------------- Gerakan kepala (5 kelas, sama seperti sebelumnya) ----------------
HEAD_CLASSES = ["center", "left", "right", "up", "down"]

# Sumbu yang dipakai untuk KIRI/KANAN:
#   "roll" = memiringkan kepala (telinga ke bahu)  <- bawaan sekarang
#   "yaw"  = menoleh (cara lama)
# Atas/bawah tetap memakai pitch (dongak/tunduk). Ganti nilai ini lalu JALANKAN ULANG calibrate.py.
HORIZ_AXIS = "roll"

POSE_EMA_ALPHA = 0.60       # penghalus sudut: 1.0 = tanpa penghalus, makin kecil makin halus tapi makin lambat
HEAD_ON_RATIO = 0.50        # ambang MASUK = 50% dari jangkauan gerak pengguna (hasil kalibrasi)
HEAD_OFF_RATIO = 0.30       # ambang KELUAR (hysteresis), harus lebih kecil dari ON
HEAD_MIN_ON_DEG = 8.0       # ambang masuk tidak boleh lebih kecil dari ini (derajat); getaran kecil tidak terhitung
HEAD_MIN_EXTENT_DEG = 12.0  # jangkauan minimal tiap arah saat kalibrasi; kurang dari ini kalibrasi ditolak
HEAD_ENTER_FRAMES = 2       # frame berturut-turut agar pindah ke left/right/up/down
HEAD_EXIT_FRAMES = 1        # frame berturut-turut agar kembali ke center
FACE_LOST_MS = 200          # wajah hilang selama ini -> center + semua aksi mati

# ---------------- Aksi wajah (slot tambahan di luar 5 kelas kepala) ----------------
# name        : nama aksi (juga nama sinyalnya, lihat features.compute_signals)
# min_hold_ms : sinyal harus bertahan di atas ambang selama ini baru dianggap aksi (anti salah-picu)
# cooldown_ms : jeda setelah aksi selesai sebelum boleh dipicu lagi
# prompt      : kalimat petunjuk di wizard kalibrasi
ACTIONS = [
    dict(name="mouth_open", min_hold_ms=80,  cooldown_ms=150, prompt="BUKA MULUT lebar, tahan"),
    dict(name="blink",      min_hold_ms=300, cooldown_ms=250, prompt="PEJAMKAN KEDUA MATA (kedip lama), tahan"),
    dict(name="brow_raise", min_hold_ms=120, cooldown_ms=200, prompt="ANGKAT ALIS tinggi, tahan"),
    dict(name="smile",      min_hold_ms=150, cooldown_ms=200, prompt="SENYUM lebar, tahan"),
    dict(name="wink_left",  min_hold_ms=200, cooldown_ms=250,
         prompt="KEDIPKAN MATA KIRI saja (mata kanan terbuka), tahan"),
    dict(name="wink_right", min_hold_ms=200, cooldown_ms=250,
         prompt="KEDIPKAN MATA KANAN saja (mata kiri terbuka), tahan"),
]
ACTION_NAMES = [a["name"] for a in ACTIONS]

ACTION_ON_RATIO = 0.55      # ambang aktif = dasar + 55% dari (puncak - dasar)
ACTION_OFF_RATIO = 0.35     # ambang lepas (hysteresis)
ACTION_MIN_SEPARATION = 0.20  # (puncak - dasar) minimal; kurang dari ini aksi dinonaktifkan otomatis

# ---------------- Kalibrasi ----------------
CAL_PREPARE_S = 2.0         # waktu bersiap sebelum merekam tiap langkah
CAL_RECORD_S = 1.5          # lama merekam tiap langkah
