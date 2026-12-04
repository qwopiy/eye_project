"""Salinan logika PlayerInputHandler.cs (hanya untuk uji, bukan untuk dikirim). Dibuat baris-per-baris dari C#."""
N, L, R, U, D = "N", "L", "R", "U", "D"
MAP = {"left": L, "right": R, "up": U, "down": D}
NAMES = ["mouth_open", "blink", "brow_raise", "smile", "wink_left", "wink_right"]


class Handler:
    def __init__(s, minConf=.6, enter=1, release=1, jcd=.15, acd=.3, carry=True, win=.35, maxAgeMs=250):
        s.minConf, s.enter, s.release, s.jcd, s.acd, s.carry, s.win = minConf, enter, release, jcd, acd, carry, win
        s.maxAgeMs = maxAgeMs
        s.state = N; s.cand = N; s.cnt = 0; s.jh = s.ah = False; s.lj = s.la = -999.0; s.lht = -999.0; s.lhd = 0; s.cd = 0
        s.x = 0; s.ev = []
        s.held = [False] * 6; s.seen = [False] * 6; s.lastn = [0] * 6
        s.last_frame_id = None; s.last_recv = None

    # --- head FSM ---
    def raw(s, p):
        if not p["face"] or p["conf"] < s.minConf or not p.get("label"):
            return N
        return MAP.get(p["label"], N)

    def step(s, obs, now):
        if obs == s.state:
            s.cand = s.state; s.cnt = 0; return
        if obs == s.cand: s.cnt += 1
        else: s.cand = obs; s.cnt = 1
        need = s.release if obs == N else s.enter
        if s.cnt >= need:
            s.cnt = 0; s.apply(obs, now)

    def apply(s, nxt, now):
        prev = s.state
        if nxt != prev:
            if prev in (L, R): s.lhd = -1 if prev == L else 1; s.lht = now
            if nxt == U:
                s.cd = 0
                if s.carry and now - s.lht <= s.win: s.cd = s.lhd
            s.state = nxt
        s.x = -1 if s.state == L else 1 if s.state == R else (s.cd if s.state == U and s.carry else 0)
        if s.state == U:
            if not s.jh and now - s.lj >= s.jcd: s.jh = True; s.lj = now; s.ev.append(("JumpP", round(now, 3)))
        elif s.jh: s.jh = False; s.ev.append(("JumpR", round(now, 3)))
        if s.state == D:
            if not s.ah and now - s.la >= s.acd: s.ah = True; s.la = now; s.ev.append(("AtkP", round(now, 3)))
        elif s.ah: s.ah = False; s.ev.append(("AtkR", round(now, 3)))

    # --- aksi ---
    def process_actions(s, p):
        acts = p.get("actions")
        if acts is None: return
        for a in acts:
            k = NAMES.index(a["name"]) if a["name"] in NAMES else -1
            if k < 0: continue
            if not s.seen[k]:
                s.seen[k] = True; s.lastn[k] = a["n"]; continue
            if a["n"] < s.lastn[k]: s.lastn[k] = 0
            rising = a["n"] > s.lastn[k]
            s.lastn[k] = a["n"]
            if rising:
                if s.held[k]: s.ev.append(("ActR", NAMES[k]))
                s.held[k] = True
                s.ev.append(("ActP", NAMES[k]))
            if not a["on"] and s.held[k]:
                s.held[k] = False
                s.ev.append(("ActR", NAMES[k]))

    def release_all(s):
        for k in range(6):
            if s.held[k]:
                s.held[k] = False; s.ev.append(("ActR", NAMES[k]))

    # --- Update() ---
    def update(s, now, packet=None):
        """packet: dict baru yang tiba pada frame ini (atau None). now dalam detik."""
        if packet is not None:
            s.last_recv = now
            if packet["frame_id"] != s.last_frame_id:
                s.last_frame_id = packet["frame_id"]
                s.step(s.raw(packet), now)
                s.process_actions(packet)
        fresh = s.last_recv is not None and (now - s.last_recv) * 1000 <= s.maxAgeMs
        if not fresh:
            s.cand = N; s.cnt = 0
            s.apply(N, now); s.release_all()
            return
        s.apply(s.state, now)
