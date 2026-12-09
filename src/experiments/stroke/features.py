"""Data side of the stroke experiments, in Birdseye v1's BFMD layout (third_party/birdseye_v1/action/train_final.py,
imported as tf): v1's split rule applied again to the non-test matches (split_matches), and the extra per-frame points
the classifier (src/experiments/stroke/classifier.py) appends to v1's joints, in place on a v1 training set.
Library module (no command line).

FEAT=shuttle (or shuttle+racket, racket) adds the TrackNet shuttle (outputs/bfmd/refined) as two extra "joints" per
frame: where its camera ray meets the floor and the plane 2 m up (together they fix the ray), pelvis-relative and
canonicalised like v1's joints, so v1's velocity/acceleration features and left-right mirroring apply unchanged
(in_dim 360 -> 390).
FEAT=shuttle2d adds the TrackNet shuttle in the image instead, for 2D representations (SD=k2d_sd).
FEAT=own adds the student's own 3D shuttle and racket head (SD=t3own_sd, src/experiments/stroke/export_student.py OWN=1).
FEAT=...racket adds each player's racket head (rackets(), below), only while a racket box was seen near that hand,
as one more point (+15 dims).
env: BFMD_DATA_ROOT (read by train_final), FEAT=pose|own|..., SD (the per-rally inputs), KEEP (rally list)

Racket placement (rackets): a fixed 675 mm racket held in the VIMO hand, pointed at the YOLOv8x COCO 'tennis racket'
box (src/detection/rackets.py, lifted at the hand's depth), carried across short gaps, forearm direction otherwise
(as src/detection/tracks.py).
"""
import json, os, sys
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


# ---- v1 training set + extra per-frame points --------------------------------------------------------
sys.path.insert(0, os.path.join(ROOT, "third_party", "birdseye_v1", "action"))
import train_final as tf  # noqa: E402

FEAT = os.environ.get("FEAT", "pose")
FEATS = set(FEAT.split("+"))
KEEP = os.environ.get("KEEP")  # file of rally tags (match::gN_rNNN): train/select/test on these only, so every
                               # representation is scored on the same rallies
tf.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_matches(match_of_rally, matches):
    """v1's load_split rule applied to a subset of matches."""
    matches = sorted(matches)
    perm = np.random.default_rng(0).permutation(len(matches))
    n_val = max(2, len(matches) // 5)
    return {matches[i] for i in perm[n_val:]}, {matches[i] for i in perm[:n_val]}


SHUTTLE_Z = (0.0, 2.0)  # m: the two planes the shuttle's camera ray is cut with
# where the per-rally inputs live; classifier.load / skeleton_baselines.build point these at FineBadminton-20K
SRC = {"sd": os.path.join(ROOT, "data", "bfmd", os.environ.get("SD", "v2_sd")),  # <sd>/<match>/joints_selfdetected.json
       "out": os.path.join(ROOT, "outputs", "bfmd"),  # <out>/{calib_bc,refined,racket}/<uid>.*
       "uid": lambda m, rt: f"{m}__{rt}"}


def set_pelvis(dataset):
    """World pelvis per side (from the self-detected joints) for append_points."""
    sd = SRC["sd"]
    cache = {}
    for tag, r in dataset["rallies"].items():
        m, rt = tag.split("::")
        if m not in cache:
            cache[m] = json.load(open(os.path.join(sd, m, "joints_selfdetected.json")))["rallies"]
        n = r["n_frames"]
        for side in ("top", "bottom"):
            J = cache[m][rt]["joints"].get(side)
            P = np.full((n, 3), np.nan)
            if J is not None:
                J = np.array(J, float)[:n, 0]
                P[:len(J)] = J
            r["_pelvis_" + side] = P


def append_points(r, side, pts):
    """Append (T,k,3) world points to one side's _rel/_vel as extra joints, pelvis-relative and canonicalised."""
    pelvis = r["_pelvis_" + side]
    rel = np.clip(pts - pelvis[:, None], -20, 20)
    if side == "top":  # as build_training_data_selfdetected.canonicalize
        rel[..., :2] *= -1
    vel = np.zeros_like(rel)
    vel[1:] = rel[1:] - rel[:-1]
    vel[~np.isfinite(vel)] = 0  # no velocity across a missing point
    r[side + "_rel"] = np.concatenate([np.array(r[side + "_rel"], np.float32), rel], 1)
    r[side + "_vel"] = np.concatenate([np.array(r[side + "_vel"], np.float32), vel], 1)


def add_racket(dataset):
    """Append each side's racket head (T,1,3) to its own _rel/_vel, in place."""
    from detection.people import load_rackets
    sd = SRC["sd"]
    joints_by_match, n_seen, n_all = {}, 0, 0
    for tag, r in dataset["rallies"].items():
        m, rt = tag.split("::")
        if m not in joints_by_match:
            joints_by_match[m] = json.load(open(os.path.join(sd, m, "joints_selfdetected.json")))["rallies"]
        uid = SRC["uid"](m, rt)
        n = r["n_frames"]
        cam = frame_cams(uid, n)
        p = os.path.join(SRC["out"], "racket", uid + ".npz")
        boxes = load_rackets(p) if os.path.exists(p) else []
        boxes = boxes + [np.zeros((0, 5))] * max(0, n - len(boxes))
        for side in ("top", "bottom"):
            head = np.full((n, 1, 3), np.nan)
            J = joints_by_match[m][rt]["joints"].get(side)
            if J is not None:
                J = np.array(J, float)[:n]
                J = np.concatenate([J, np.full((n - len(J), 24, 3), np.nan)]) if len(J) < n else J
                if np.isfinite(J[:, 0, 0]).sum() >= 8:
                    w, u, near, _ = rackets(cam, J, boxes[:n])
                    h = w + HEAD_R * u
                    h[~near] = np.nan
                    head[:, 0] = h
                    n_seen += near.sum()
            n_all += n
            append_points(r, side, head)
    print(f"racket seen in {n_seen / max(n_all, 1):.3f} of player-frames", flush=True)


def add_own(dataset):
    """FEAT=own: the student's own 3D shuttle and racket head (src/experiments/stroke/export_student.py OWN=1, in <sd>) as two
    more points per side, in place of the TrackNet ray and the racket boxes."""
    by_match, n_vis, n_all = {}, 0, 0
    for tag in dataset["rallies"]:
        by_match.setdefault(tag.split("::")[0], []).append(tag)
    for m, tags in by_match.items():
        src = json.load(open(os.path.join(SRC["sd"], m, "joints_selfdetected.json")))["rallies"]
        for tag in tags:
            r, o = dataset["rallies"][tag], src[tag.split("::")[1]]
            n = r["n_frames"]
            fit = lambda a: np.concatenate([a, np.full((max(0, n - len(a)), 3), np.nan)])[:n]
            sh = fit(np.array(o["shuttle"], float))
            n_vis += np.isfinite(sh[:, 0]).sum(); n_all += n
            for side in ("top", "bottom"):
                rk = fit(np.array(o.get("racket_" + side, []), float).reshape(-1, 3))
                append_points(r, side, np.stack([sh, rk], 1))
    tf.LR_PERM = tf.LR_PERM + [len(tf.LR_PERM), len(tf.LR_PERM) + 1]  # no left/right twins; mirror_lr flips x
    print(f"own shuttle present in {n_vis / max(n_all, 1):.3f} of frames", flush=True)


def video_size(uid):
    import cv2
    for d in (("fbbench", "hf_video_clips_qa"), ("bfmd", "clips")):
        p = os.path.join(ROOT, "data", *d, uid + ".mp4")
        if os.path.exists(p):
            c = cv2.VideoCapture(p)
            return int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return None


def frame_cams(uid, n):
    """The clip camera, or per frame (list, None = no court view) from <out>/camtrack/<uid>.json when present
    (src/detection/camera_track.py). None when the clip has no calibration."""
    import detection.camera_track as camtrack
    from detection.court import Camera
    p = os.path.join(SRC["out"], "calib_bc", uid + ".json")
    c = json.load(open(p)).get("cam") if os.path.exists(p) else None
    cam = Camera.from_dict(c) if c else None
    tp = os.path.join(SRC["out"], "camtrack", uid + ".json")
    if os.path.exists(tp):
        size = cam.size if cam is not None else video_size(uid)
        cams = camtrack.load(tp, size)[:n] if size else []
        if any(x is not None for x in cams):
            return cams + [None] * (n - len(cams))
    return cam


def add_shuttle2d(dataset):
    """FEAT=shuttle2d: the TrackNet shuttle in the image, for 2D representations (SD=k2d_sd): (u/H, 0, -v/H) as
    src/experiments/stroke/export_2d.py writes the 2D joints, appended twice (the slots of add_shuttle's two ray points) and made
    relative to the 2D pelvis, so a 2D input never sees court geometry or a 3D pelvis."""
    n_vis = n_all = 0
    for tag, r in dataset["rallies"].items():
        m, rt = tag.split("::")
        uid = SRC["uid"](m, rt)
        n = r["n_frames"]
        pts = np.full((n, 2, 3), np.nan)
        p = os.path.join(SRC["out"], "refined", uid + ".json")
        if os.path.exists(p):
            cp = os.path.join(SRC["out"], "calib_bc", uid + ".json")
            c = json.load(open(cp)).get("cam") if os.path.exists(cp) else None
            H = c["size"][1] if c else 720
            tr = json.load(open(p))
            f = np.array(tr["frames"], int)
            px = np.array(tr["px"], float).reshape(-1, 2)
            k = (f >= 0) & (f < n) & np.isfinite(px).all(1)
            q = np.c_[px[k, 0] / H, np.zeros(k.sum()), -px[k, 1] / H]
            pts[f[k], 0] = q
            pts[f[k], 1] = q
        n_vis += np.isfinite(pts[:, 0, 0]).sum(); n_all += n
        for side in ("top", "bottom"):
            append_points(r, side, pts)
    tf.LR_PERM = tf.LR_PERM + [len(tf.LR_PERM), len(tf.LR_PERM) + 1]  # as add_shuttle: no left/right twin
    print(f"2D shuttle seen in {n_vis / max(n_all, 1):.3f} of frames", flush=True)


def add_shuttle(dataset):
    """Append the shuttle's two ray points to every rally's top/bottom _rel (T,24,3)->(T,26,3) and _vel, in place."""
    by_match = {}
    for tag in dataset["rallies"]:
        by_match.setdefault(tag.split("::")[0], []).append(tag)
    n_vis = n_all = 0
    for m, tags in by_match.items():
        for tag in tags:
            r, rt = dataset["rallies"][tag], tag.split("::")[1]
            uid = SRC["uid"](m, rt)
            n = r["n_frames"]
            ray = np.full((n, 2, 3), np.nan)
            p = os.path.join(SRC["out"], "refined", uid + ".json")
            cam = frame_cams(uid, n) if os.path.exists(p) else None
            if cam is not None:  # no valid court calibration: shuttle points stay NaN
                tr = json.load(open(p))
                f = np.array(tr["frames"], int)
                k = f < n
                if isinstance(cam, list):
                    k &= np.array([fi < n and cam[fi] is not None for fi in f], bool)
                if k.any():
                    px = np.array(tr["px"], float).reshape(-1, 2)[k]
                    for j, z in enumerate(SHUTTLE_Z):
                        if isinstance(cam, list):
                            g = np.stack([cam[fi].pixel_to_ground(q[None], z=z)[0] for fi, q in zip(f[k], px)])
                        else:
                            g = cam.pixel_to_ground(px, z=z)
                        ray[f[k], j] = np.c_[g[:, :2], np.full(len(g), z)]
            vis = np.isfinite(ray[:, 0, 0])
            n_vis += vis.sum(); n_all += n
            for side in ("top", "bottom"):
                append_points(r, side, ray)  # near-horizontal rays meet the floor far away: clipped
    tf.LR_PERM = tf.LR_PERM + [len(tf.LR_PERM), len(tf.LR_PERM) + 1]  # no left/right twin; mirror_lr only flips x
    print(f"shuttle visible in {n_vis / max(n_all, 1):.3f} of frames", flush=True)


# ---- racket placement: a fixed racket in the VIMO hand, pointed at the racket box ---------------------
from detection.tracks import RACKET_HOLD, RACKET_LEN, SIGMA_RACKET, _fill, _smooth  # noqa: E402

WRIST, ELBOW, HAND = {"L": 20, "R": 21}, {"L": 18, "R": 19}, {"L": 22, "R": 23}  # SMPL-24
HEAD_R = 0.48  # m, grip to racket-head centre (675 mm racket, 290 mm head, grip 80 mm from the butt)
TIP_R = RACKET_LEN - 0.08  # m, grip to racket tip


def rackets(cam, J, boxes):
    """J: (T,24,3) VIMO world joints for one player. -> grip w (T,3), unit dir u (T,3), seen (T,) bool.
    cam: one Camera or one per frame (None = no court view: no racket box used)."""
    T = len(J)
    ok = np.isfinite(J[:, 0, 0])
    uv = np.full((T, 24, 2), np.nan)
    if isinstance(cam, list):
        cams = cam + [None] * (T - len(cam))
        ok &= np.array([c is not None for c in cams[:T]])
        for i in np.where(ok)[0]:
            uv[i] = cams[i].project(J[i])
    else:
        cams = [cam] * T
        uv[ok] = cam.project(J[ok].reshape(-1, 3)).reshape(-1, 24, 2)
    assign = []
    for i in range(min(T, len(boxes))):
        if not ok[i]:
            continue
        k = uv[i]
        x0, y0 = k.min(0); x1, y1 = k.max(0); w, h = x1 - x0, y1 - y0
        for bx0, by0, bx1, by1, conf in boxes[i]:
            c = np.array([(bx0 + bx1) / 2, (by0 + by1) / 2])
            if conf >= 0.25 and x0 - 0.6 * w <= c[0] <= x1 + 0.6 * w and y0 - 0.7 * h <= c[1] <= y1 + 0.1 * h:
                d = {s: np.linalg.norm(c - k[WRIST[s]]) for s in "LR"}
                assign.append((i, (bx0, by0, bx1, by1), min(d, key=d.get)))
    votes = [s for _, _, s in assign]
    hand = max("LR", key=votes.count) if votes else "R"
    wr = J[:, HAND[hand]]
    fore = J[:, WRIST[hand]] - J[:, ELBOW[hand]]
    fore /= np.linalg.norm(fore, axis=1, keepdims=True) + 1e-9
    # no racket seen: forearm direction, but a hanging arm still holds the head up -> at least 0.2 rise
    h = np.linalg.norm(fore[:, :2], axis=1, keepdims=True) + 1e-9
    low = fore[:, 2] < 0.2
    fore[low] = np.c_[fore[low, :2] / h[low] * np.sqrt(1 - 0.2 ** 2), np.full(low.sum(), 0.2)]
    u_det = np.full((T, 3), np.nan)
    for i, b, s in assign:
        if s != hand:
            continue
        # The box spans the whole racket, so its centre is mid-shaft, not the head: the tip is the box corner
        # farthest from the hand, on the camera ray through it, TIP_R from the hand. Of the two ray-sphere
        # solutions keep the one closer to the forearm direction (keeping the higher one tipped rackets toward
        # or away from the camera); if the ray misses the sphere, its closest point. Checked from the top
        # drone (tools/eval_racket.py, 6 test rallies): tip 0.52 -> 0.27 m, direction 40 -> 14 deg.
        corners = np.array([[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]])
        hp = cams[i].project(wr[i][None])[0]
        tip = corners[np.argmax(np.linalg.norm(corners - hp, axis=1))]
        cc, d = cams[i].rays(tip[None])
        cc = np.ravel(cc)[:3]
        d = d[0] / np.linalg.norm(d[0])
        tc = np.dot(wr[i] - cc, d)
        disc = TIP_R ** 2 - np.sum((cc + tc * d - wr[i]) ** 2)
        if disc <= 0 and np.sqrt(-disc + TIP_R ** 2) > 1.0:  # box ray passes > 1 m from the hand: not this racket
            continue
        tips = [cc + (tc + s * np.sqrt(disc)) * d for s in (-1, 1)] if disc > 0 else [cc + tc * d]
        vs = [(t - wr[i]) / (np.linalg.norm(t - wr[i]) + 1e-9) for t in tips]
        u_det[i] = max(vs, key=lambda v: v @ fore[i])
    seen = np.isfinite(u_det).all(1)
    u = _fill(np.arange(T), u_det, max_gap=2 * RACKET_HOLD)
    near = np.zeros(T, bool)
    for i in np.where(seen)[0]:
        near[max(0, i - RACKET_HOLD):i + RACKET_HOLD + 1] = True
    u[~near] = fore[~near]
    u = np.nan_to_num(u)
    u = _smooth(u, SIGMA_RACKET)
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9
    return wr, u, near, hand
