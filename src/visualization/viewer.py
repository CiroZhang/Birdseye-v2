"""Data for the site's 3D rally viewer (docs/viewer).

student  the final student on CCTV rallies (docs/viewer/d): held-out matches, plus a few training-match singles
         rallies, flagged "train", since every held-out match is doubles. Per rally: the broadcast camera
         (BirdsCourt), and per frame the student's shuttle, every present player's 24 SMPL joints, each player's
         racket (grip at the racket-hand wrist, head 0.47 m along the predicted direction) and the hits (peaks of the
         hit head). Display-only smoothing: joints, rackets and shuttle get a light centred moving average (SMOOTH
         frames) so the page does not shimmer, and at hits the racket head is eased onto the shuttle (CONTACT); nothing
         is moved towards any reference. The side-view cross-check of the rally (outputs/xview/cctv_<XV_TAG>.json) is
         copied in as its stats.
teacher  the teacher viewer (docs/viewer/dt) for the paper recipe: the paper teacher (shot_fit_tp shuttle, body_tp
         bodies, racket_tp rackets, teach_all hits) on the same rallies and frames as the current site file, every
         teacher frame a label, and the student block re-made with the current student (TAG) on those frames.

Display helpers: a racket face that turns with the swing (face_normals) and a two-bone arm solve (_two_bone).

usage: env <student env, as scripts/04_other_view.sh> TAG=sd0 python src/visualization/viewer.py student OUT_DIR uid[:k0] ...
         -> OUT_DIR/d/<uid>.json + index.json (merged), OUT_DIR/v/<uid>.mp4
         (TAG default t3; XV_TAG: the side-camera scores' tag, default TAG; NOVIDEO=1 keeps the clips)
       env <student env> TAG=sd0 python src/visualization/viewer.py teacher SITE_DOCS OUT_DIR [uid ...]
         -> OUT_DIR/dt/<uid>.json + index.json (names and order kept from the site's index; TAG default sd0)
"""
import json, os, subprocess, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


import student.train as TR  # noqa: E402
import student.rallyphys as RN  # noqa: E402
from detection.court import NET_Y  # noqa: E402
import imageio_ffmpeg  # noqa: E402


# ---- student viewer (docs/viewer/d) ---------------------------------------------------------------
SMOOTH = 3
CONTACT = True  # display-only racket-to-shuttle easing at hits (recorded in each rally's "display")
L_WRIST, R_WRIST = 20, 21  # SMPL-24


def smooth(x, ok, k=SMOOTH):
    """Centred moving average over time (axis 0) using only frames where ok (shape (T,)); frames not ok -> NaN."""
    T = len(x)
    out = np.full(x.shape, np.nan)
    for t in np.where(ok)[0]:
        a, b = max(0, t - k // 2), min(T, t + k // 2 + 1)
        m = ok[a:b]
        out[t] = x[a:b][m].mean(0)
    return out


def contact_swing24(S, J, u, pres, hits, hand, fps, sd=3.0, k=9, max_lean=0.35, max_gap=3.0):
    """Display only (on SMPL-24): around each hit the hitter's racket
    head is eased onto the shuttle (Gaussian in time, sd frames) by re-solving shoulder -> elbow -> wrist with the
    arm's own bone lengths and elbow bend; a contact beyond reach leans the body towards it (<= max_lean m)."""
    J, u = J.copy(), u.copy()
    T = len(S)
    Lr = RN.GRIP_TO_HEAD
    for h in hits:
        k0, q = int(h["f"]), int(h["slot"])
        if q < 0 or not np.isfinite(S[k0]).all() or not pres[k0, q]:
            continue
        sj, ej, wj, hj = (17, 19, 21, 23) if hand[q] else (16, 18, 20, 22)
        X = S[k0]
        if np.linalg.norm(J[k0, q, wj] + Lr * u[k0, q] - X) > max_gap:
            continue
        ua = np.linalg.norm(J[k0, q, ej] - J[k0, q, sj]); fa = np.linalg.norm(J[k0, q, wj] - J[k0, q, ej])
        short = max(np.linalg.norm(X - J[k0, q, sj]) - 0.97 * (ua + fa + Lr), 0.0)
        lean = min(short, max_lean) * _unit((X - J[k0, q, sj]) * np.array([1, 1, 0]))
        k2 = min(k0 + 3, T - 1)
        vout = (S[k2] - X) * fps / max(k2 - k0, 1) if np.isfinite(S[k2]).all() else np.zeros(3)
        vr = _unit(vout) * np.clip(0.4 * np.linalg.norm(vout), 4.0, 15.0) if np.linalg.norm(vout) > 1e-6 else np.zeros(3)
        for t in range(max(0, k0 - k), min(T, k0 + k + 1)):
            if not pres[t, q] or not np.isfinite(J[t, q]).all():
                continue
            g = float(np.exp(-0.5 * ((t - k0) / sd) ** 2))
            J[t, q] = J[t, q] + g * lean
            sh, el0, wr0 = J[t, q, sj], J[t, q, ej], J[t, q, wj]
            H = wr0 + Lr * u[t, q]
            H = H + g * (X + vr * (t - k0) / fps - H)
            dvec = _unit((1 - g) * u[t, q] + g * _unit(H - sh))
            el, wr = _two_bone(sh, el0, H - Lr * dvec, ua, fa)
            J[t, q, hj] = J[t, q, hj] + (wr - wr0)
            J[t, q, ej], J[t, q, wj] = el, wr
            u[t, q] = _unit(H - wr)
    return J, u


def steady_face(n, u, ok, k=5):
    """Display: a racket-face normal for every present frame, with no flips. Gaps are filled from the nearest frame
    that has one, the sign is kept consistent in time (a face has two sides), a centred k-frame average smooths
    single-frame flips, and the result is kept across the current shaft."""
    T = len(n)
    good = np.isfinite(n).all(1) & ok
    if not good.any():
        return n
    idx = np.where(good)[0]
    out = n.copy()
    for t in range(T):  # nearest frame with a normal
        if ok[t] and not good[t]:
            out[t] = n[idx[np.argmin(np.abs(idx - t))]]
    prev = None
    for t in range(T):  # consistent sign
        if ok[t] and np.isfinite(out[t]).all():
            if prev is not None and out[t] @ prev < 0:
                out[t] = -out[t]
            prev = out[t]
    sm = out.copy()
    for t in np.where(ok)[0]:
        a, b = max(0, t - k // 2), min(T, t + k // 2 + 1)
        m = ok[a:b] & np.isfinite(out[a:b]).all(1)
        v = out[a:b][m].mean(0)
        v = v - (v @ u[t]) * u[t] if np.isfinite(u[t]).all() else v
        sm[t] = v / (np.linalg.norm(v) + 1e-9)
    return np.where(ok[:, None], sm, np.nan)


def r(x, d=3):
    return None if x is None or not np.all(np.isfinite(x)) else np.round(np.asarray(x, float), d).tolist()


def merge_side(o, per_side):
    """One player per court side and per slot (singles: per_side=1). The detector can lose a player and pick them up
    under a new id; the student then has two half-present tracks of one person, and the viewer would hold the absent
    one frozen. Tracks on the same side are merged frame by frame: a frame takes the track that is present (if both
    are, the one that has been present longer). Hit owners are remapped."""
    out, remap = [], {}
    for side in ("near", "far"):
        ps = [(i, p) for i, p in enumerate(o["players"]) if p["side"] == side]
        if len(ps) <= per_side:
            for i, p in ps:
                remap[i] = len(out)
                out.append(p)
            continue
        ps.sort(key=lambda ip: -sum(ip[1]["on"]))
        T = len(ps[0][1]["on"])
        m = {k: [None] * T for k in ("j", "rk", "fn")}
        on = [0] * T
        for t in range(T):
            for i, p in ps:
                if p["on"][t] and p["j"][t] is not None:
                    for k in m:
                        m[k][t] = p[k][t]
                    on[t] = 1
                    break
        fr = [t for t in range(T) if on[t]]
        base = dict(ps[0][1])
        base.update(m, on=on, f0=fr[0], f1=fr[-1])
        for i, _ in ps:
            remap[i] = len(out)
        out.append(base)
    o["hits"] = [dict(h, p=remap.get(h["p"], -1)) for h in o["hits"]]
    for fr_ in o.get("det", []):  # the input panel's per-player keypoints follow the same merge
        pl = [None] * len(out)
        for i, a in enumerate(fr_["p"]):
            if a is not None and pl[remap[i]] is None:
                pl[remap[i]] = a
        fr_["p"] = pl
    o["players"] = out
    return o


def rodrigues(rv):
    rv = np.asarray(rv, float)
    th = np.linalg.norm(rv)
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def detections(f, cam, sl, slots):
    """What the network is given, back in the picture: each input ray (court frame, from the camera centre) projected
    into the broadcast camera (pinhole, no distortion), as image fractions (u/w, v/h). Per frame: per exported player
    the 17 COCO keypoints [u, v, conf] (null where the slot is empty), the shuttle [u, v] where detected, and racket
    boxes [u, v, diagonal as a fraction of the width, conf]."""
    R, fpx, (w, h) = rodrigues(cam["rvec"]), float(cam["f"]), cam["size"]

    def px(d):  # (..., 3) court-frame directions -> (..., 2) image fractions, NaN behind the camera / missing
        c = np.asarray(d, float) @ R.T
        z = c[..., 2]
        ok = np.isfinite(z) & (z > 1e-6)
        z = np.where(ok, z, np.nan)
        return np.stack([(fpx * c[..., 0] / z + w / 2) / w, (fpx * c[..., 1] / z + h / 2) / h], -1)

    kp, kc = px(np.asarray(f["kp_dir"])[sl]), np.asarray(f["kp_conf"])[sl]  # (T,P,17,2), (T,P,17)
    sh, sv = px(np.asarray(f["sh_dir"])[sl]), np.asarray(f["sh_vis"])[sl] > 0
    rk, rs, rc = px(np.asarray(f["rk_dir"])[sl]), np.asarray(f["rk_size"])[sl], np.asarray(f["rk_conf"])[sl]
    pres = np.asarray(f["present"])[sl] > 0
    out = []
    for t in range(len(kp)):
        pl = []
        for q in slots:
            if not pres[t, q]:
                pl.append(None)
                continue
            a = np.concatenate([kp[t, q], kc[t, q, :, None]], 1)
            a[~np.isfinite(a).all(1)] = 0
            pl.append(np.round(a, 3).reshape(-1).tolist())
        rks = [[*np.round(rk[t, i], 3).tolist(), round(float(fpx * rs[t, i] / w), 3), round(float(rc[t, i]), 2)]
               for i in range(rk.shape[1]) if rc[t, i] > 0 and np.isfinite(rk[t, i]).all()]
        out.append({"p": pl, "s": np.round(sh[t], 3).tolist() if sv[t] and np.isfinite(sh[t]).all() else None, "r": rks})
    return out


def student_rally(model, uid, k0=0, T=None, det=False, st="cctv"):
    """The student's display-ready output on CCTV rally uid, frames k0 .. k0+T-1 of its clip."""
    f = TR.load_feats(os.path.join(TR.OBS, st, uid + ".npz"))
    o = TR.infer(model, f)
    fps = float(np.asarray(f["fps"]).reshape(-1)[0]) if "fps" in f else 25.0
    T = len(f["C"]) - k0 if T is None else min(T, len(f["C"]) - k0)
    sl = slice(k0, k0 + T)
    pres = (np.asarray(f["present"]) > 0)[sl]  # (T, P)
    J = o["joints24"][sl]  # (T, P, 24, 3)
    P = J.shape[1]
    hand = (o["hand_p"].mean(0) > 0.5).astype(int)  # 1 = right hand holds the racket
    u = o["racket_u"][sl]
    S = o["shuttle"][sl]
    hp = 1 / (1 + np.exp(-o["hit"][sl]))  # (T, P)
    pk = TR.hits_from(hp.max(1))
    Js = np.stack([smooth(J[:, q], pres[:, q]) for q in range(P)], 1)
    us = np.stack([smooth(u[:, q], pres[:, q]) for q in range(P)], 1)
    us = us / (np.linalg.norm(us, axis=-1, keepdims=True) + 1e-9)
    Ss = smooth(S, np.ones(T, bool), k=max(1, SMOOTH - 1))
    hh = [{"f": int(k), "slot": int(np.argmax(hp[k]))} for k in pk]
    Js, us = contact_swing24(Ss, Js, us, pres, hh, hand, fps)
    players = []
    for q in range(P):
        if pres[:, q].sum() < 10:
            continue
        wr = Js[:, q, R_WRIST if hand[q] else L_WRIST]
        head = wr + RN.GRIP_TO_HEAD * us[:, q]
        fn = face_normals(np.where(pres[:, q, None], wr, np.nan), np.where(pres[:, q, None], us[:, q], np.nan))
        fn = steady_face(fn, us[:, q], pres[:, q])
        fr = np.where(pres[:, q])[0]
        players.append({
            "hand": "R" if hand[q] else "L",
            "f0": int(fr[0]), "f1": int(fr[-1]),
            "on": pres[:, q].astype(int).tolist(),
            "j": [r(Js[t, q].reshape(-1), 3) if pres[t, q] else None for t in range(T)],
            "rk": [r(np.r_[wr[t], head[t]], 3) if pres[t, q] else None for t in range(T)],
            "fn": [r(fn[t], 3) if pres[t, q] else None for t in range(T)],  # racket-face normal, turning smoothly
            "side": "near" if np.nanmedian(Js[pres[:, q], q, 0, 1]) < NET_Y else "far",
        })
    slot = [q for q in range(P) if pres[:, q].sum() >= 10]  # slot -> exported player index
    hits = [{"f": int(k), "p": slot.index(int(np.argmax(hp[k]))) if int(np.argmax(hp[k])) in slot else -1} for k in pk]
    o = {"fps": fps, "T": T, "shuttle": [r(Ss[t]) for t in range(T)], "players": players, "hits": hits}
    if det:
        cam = json.load(open(os.path.join(ROOT, "outputs", "cctv", "calib_bc", uid + ".json")))["cam"]
        o["det"] = detections(f, cam, sl, slot)
    return o


def merge_index(path, entries):
    """index.json keeps every rally exported before; entries replace rallies with the same uid."""
    old = json.load(open(path)) if os.path.exists(path) else []
    new = {e["uid"]: e for e in entries}
    out = [{**e, **new.pop(e["uid"])} if e["uid"] in new else e for e in old]  # in place, keeping hand-set fields (name)
    json.dump(out + list(new.values()), open(path, "w"), indent=1)


def export_student(out_dir, uids):
    os.makedirs(os.path.join(out_dir, "d"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "v"), exist_ok=True)
    model = TR.load_model(os.environ.get("TAG", "t3"))
    xt = os.environ.get("XV_TAG", os.environ.get("TAG", "t3"))  # the side-camera scores of this student
    xv = json.load(open(os.path.join(ROOT, "outputs", "xview", f"cctv_{xt}.json")))
    # training-match rallies shown as examples (scored the same way, by the side camera; kept out of training by HOLDOUT)
    xtr_p = os.path.join(ROOT, "outputs", "xview", f"cctv_{xt}_demo.json")
    if not os.path.exists(xtr_p):
        xtr_p = os.path.join(ROOT, "outputs", "xview", f"cctv_{xt}_train_demo.json")
    xtr = json.load(open(xtr_p)) if os.path.exists(xtr_p) else {}
    index = []
    for arg in uids:  # uid, or uid:k0 to start the clip at frame k0 (e.g. after a cut from a close-up)
        uid, k0 = (arg.split(":") + ["0"])[:2]
        k0 = int(k0)
        d = student_rally(model, uid, k0, det=True)
        # players per side seen at once (1 singles, 2 doubles); extra same-side tracks are one person re-picked
        per = max(max(sum(p["on"][t] for p in d["players"] if p["side"] == s_) for t in range(d["T"])) for s_ in ("near", "far"))
        d = merge_side(d, max(per, 1))
        train = uid not in xv
        st = xtr.get(uid, {}) if train else xv[uid]
        cam = json.load(open(os.path.join(ROOT, "outputs", "cctv", "calib_bc", uid + ".json")))["cam"]
        d = {"uid": uid, **d, "cam": cam, "train": train, "k0": k0,
             "stats": {"shuttle_cm": None if st.get("shuttle") is None else round(100 * st["shuttle"], 1),
                       "player_cm": None if st.get("player") is None else round(100 * st["player"], 1),
                       "n_shuttle": st.get("n_sh"), "n_player": st.get("n_pl")},
             "singles": len(d["players"]) <= 2, "display": {"smooth": SMOOTH, "contact": CONTACT}}
        json.dump(d, open(os.path.join(out_dir, "d", uid + ".json"), "w"), separators=(",", ":"))
        src = os.path.join(ROOT, "data", "cctv", "clips", uid + ".mp4")
        dst = os.path.join(out_dir, "v", uid + ".mp4")
        trim = ["-vf", f"select=gte(n\\,{k0}),setpts=PTS-STARTPTS"] if k0 else []
        if not os.environ.get("NOVIDEO"):  # NOVIDEO=1: keep the site's clips (only the reconstruction changes)
          subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", src, *trim, "-an", "-c:v", "libx264", "-preset", "slow",
                        "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst], check=True)
        index.append({"uid": uid, "sec": round(d["T"] / d["fps"], 1), "players": len(d["players"]), "hits": len(d["hits"]),
                      "train": train, **d["stats"]})
        print(uid, d["T"], "players", len(d["players"]), "hits", len(d["hits"]), d["stats"], flush=True)
    merge_index(os.path.join(out_dir, "d", "index.json"), index)


# ---- display helpers: racket face, arm solve -------------------------------------------------------


def face_normals(w, u, full_speed=3.0):
    """Racket-face normal per frame, turning continuously: a swung racket moves face-first, so the head's velocity
    across the shaft says where the face points, trusted in proportion to the swing's speed (full at full_speed m/s)
    and otherwise carried along; filtered forward in time, sign-aligned (a face has two sides), always
    across the current shaft. Before the first swing it keeps the first swing's face."""
    T = len(u)
    head = np.nan_to_num(w + RN.GRIP_TO_HEAD * u)
    v = np.gradient(head, axis=0) * 30.0
    vp = v - np.sum(v * u, 1, keepdims=True) * u
    sp = np.linalg.norm(vp, axis=1)
    a = np.clip(sp / full_speed, 0, 1) ** 2 * 0.5
    d = vp / (sp[:, None] + 1e-9)
    ok = np.isfinite(u).all(1)

    def run(order):
        n, out = None, np.full((T, 3), np.nan)
        for i in order:
            if not ok[i]:
                continue
            if n is None:
                if a[i] < 0.1:
                    continue
                n = d[i]
            di = d[i] if d[i] @ n >= 0 else -d[i]
            m = (1 - a[i]) * n + a[i] * di
            m = m - (m @ u[i]) * u[i]
            if np.linalg.norm(m) > 1e-6:
                n = m / np.linalg.norm(m)
            out[i] = n
        return out
    f = run(range(T))
    b = run(range(T - 1, -1, -1))  # before the first swing: the first swing's face, carried back
    return np.where(np.isfinite(f), f, b)


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def _two_bone(sh, el0, target, a, b):
    """Elbow and wrist reaching from the shoulder towards target with bone lengths a, b; the elbow bends the way it
    already did (el0 is the pole). Out of reach: the arm straightens towards the target."""
    v = target - sh
    D = np.clip(np.linalg.norm(v), abs(a - b) + 1e-3, a + b - 1e-3)
    e = _unit(v)
    pole = (el0 - sh) - ((el0 - sh) @ e) * e
    if np.linalg.norm(pole) < 1e-4:
        pole = np.array([0, 0, -1.0]) - e[2] * e
    pole = _unit(pole)
    x = (a * a + D * D - b * b) / (2 * D)
    el = sh + x * e + np.sqrt(max(a * a - x * x, 0.0)) * pole
    return el, sh + D * e


# ---- teacher viewer (docs/viewer/dt) ---------------------------------------------------------------
CC = os.path.join(ROOT, "outputs", "cctv")
HEAD_D = 0.47


def new_rally(uid, src, old):
    k0, k1 = int(src["k0"]), int(src["k1"]); T = k1 - k0 + 1
    sf = json.load(open(os.path.join(CC, "shot_fit_tp", uid + ".json")))
    tp = json.load(open(os.path.join(CC, "teach_tp", uid + ".json")))
    P = np.array(sf["P"], float); fr0 = int(sf["frames"][0]) if "frames" in sf and len(sf["frames"]) else 0
    kept = {int(row[0]) for row in tp["S"]}
    sh, lab = [None] * T, [0] * T
    for i in range(len(P)):
        f = fr0 + i; t = f - k0
        if 0 <= t < T and np.isfinite(P[i]).all():
            sh[t] = r(P[i]); lab[t] = int(f in kept)
    B = np.load(os.path.join(CC, "body_tp", uid + ".npz")); R = np.load(os.path.join(CC, "racket_tp", uid + ".npz"))
    bfr = B["frames"].astype(int)
    players = []
    for s in ("bottom0", "bottom1", "top0", "top1"):
        if s not in B.files:
            continue
        J = np.full((T, 24, 3), np.nan); g = np.full((T, 3), np.nan); u = np.full((T, 3), np.nan)
        for i, f in enumerate(bfr):
            t = f - k0
            if 0 <= t < T:
                J[t] = B[s][i]
                if s + "_grip" in R.files:
                    g[t], u[t] = R[s + "_grip"][i], R[s + "_u"][i]
        on = np.isfinite(J).all((1, 2))
        if on.sum() < 10:
            continue
        rk_on = on & np.isfinite(u).all(1) & np.isfinite(g).all(1)
        u = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)
        fn = steady_face(face_normals(np.where(rk_on[:, None], g, np.nan), np.where(rk_on[:, None], u, np.nan)), u, rk_on)
        head = g + HEAD_D * u
        hand = "R" if (s + "_hand" in R.files and int(R[s + "_hand"]) == 21) else "L"
        players.append({"hand": hand, "side": "near" if s.startswith("bottom") else "far",
                        "f0": int(np.where(on)[0][0]), "f1": int(np.where(on)[0][-1]), "on": on.astype(int).tolist(),
                        "j": [r(J[t].reshape(-1)) if on[t] else None for t in range(T)],
                        "rk": [r(np.r_[g[t], head[t]]) if rk_on[t] else None for t in range(T)],
                        "fn": [r(fn[t]) if rk_on[t] and np.isfinite(fn[t]).all() else None for t in range(T)]})
    hits = [{"f": int(h) - k0, "p": -1} for h in tp["hits"] if 0 <= int(h) - k0 < T]
    o = dict(old)
    o.update({"shuttle": sh, "label": lab, "players": players, "hits": hits, "video": f"teacher/v/{uid}.mp4",
              "stats": {"labelled_frac": round(100 * float(tp.get("conf_frac", 0)), 0), "hits": len(hits),
                        "student_cm": old.get("stats", {}).get("student_cm")}})
    return o



def export_teacher(docs, out, uids):
    idx = json.load(open(os.path.join(docs, "viewer", "dt", "index.json")))
    uids = uids or [e["uid"] for e in idx]
    os.makedirs(os.path.join(out, "dt"), exist_ok=True)
    model = TR.load_model(os.environ.get("TAG", "sd0"))
    new_idx = []
    for e in idx:
        uid = e["uid"]
        if uid not in uids:
            continue
        src = json.load(open(os.path.join(docs, "teacher", "d", uid + ".json")))
        old = json.load(open(os.path.join(docs, "viewer", "dt", uid + ".json")))
        o = new_rally(uid, src, old)
        o["video"] = old["video"]
        o.pop("label", None)  # every teacher frame trains the student
        k0, T = int(src["k0"]), o["T"]
        ta = json.load(open(os.path.join(ROOT, "outputs", "cctv", "teach_all", uid + ".json")))  # its hits: all decoded
        o["hits"] = [{"f": int(round(h)) - k0, "p": -1} for h in ta["hits"] if 0 <= int(round(h)) - k0 < T]
        st = student_rally(model, uid, k0, T)
        per = max(max(sum(p["on"][t] for p in st["players"] if p["side"] == s_) for t in range(st["T"])) for s_ in ("near", "far"))
        st = merge_side(st, max(per, 1))
        o["student"] = {k: st[k] for k in ("fps", "T", "shuttle", "players", "hits")}
        a = np.array([x if x is not None else [np.nan] * 3 for x in o["shuttle"]], float)
        b = np.array([x if x is not None else [np.nan] * 3 for x in st["shuttle"]], float)
        n = min(len(a), len(b))
        dd = np.linalg.norm(a[:n] - b[:n], axis=1)
        o["stats"] = {"hits": len(o["hits"]), "student_cm": round(100 * float(np.nanmedian(dd)), 1)}
        o["uid"] = uid
        json.dump(o, open(os.path.join(out, "dt", uid + ".json"), "w"), separators=(",", ":"))
        new_idx.append({"uid": uid, "mode": "teacher", "sec": round(T / float(o["fps"]), 1), "players": len(o["players"]),
                        "hits": len(o["hits"]), "name": e.get("name", uid)})
        print(uid, "teacher players", len(o["players"]), "hits", len(o["hits"]), "| student players", len(st["players"]),
              "hits", len(st["hits"]), "| student-teacher shuttle", o["stats"]["student_cm"], "cm", flush=True)
    json.dump(new_idx, open(os.path.join(out, "dt", "index.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["student"] and len(sys.argv) > 2:
        export_student(sys.argv[2], sys.argv[3:])
    elif sys.argv[1:2] == ["teacher"] and len(sys.argv) > 3:
        export_teacher(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        sys.exit(__doc__)
