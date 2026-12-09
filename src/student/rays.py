"""The only interface between the 2D detectors and the 3D model: one rally's detections as camera rays in the
court frame (court), so the model never sees pixels or which way the camera looks.

Inputs (all per video frame): a camera (one Camera, or a list with None where no court is in view), YOLO-pose
people (k,17,3), TrackNet shuttle detections (frames, px), YOLO racket boxes (k,5).

obs(...) -> dict of arrays, T = frames, P = player slots (tracked identities, up to MAX_P), R = racket slots:
  C        (T,3)      camera centre (NaN: no camera this frame)
  kp_dir   (T,P,17,3) unit ray direction through each keypoint (NaN: unseen / no camera)
  kp_conf  (T,P,17)   keypoint score (0 when unseen)
  foot     (T,P,2)    ground point under the ankles (ray cut at ankle height) -- a starting depth, not a label
  sh_dir   (T,3)      ray through the shuttle detection; sh_vis (T,)
  rk_dir   (T,R,3)    ray through each racket box centre; rk_size (T,R) box diagonal as an angle (rad); rk_conf (T,R)
  fps, size

`build` turns every rally of one dataset into these arrays (rally_obs), the 3D model's only input:
  drone  DroneData back view (BirdsCourt back camera, outputs/pose, the GT file's back-view TrackNet track,
         outputs/racket) + the evaluation targets: two-view shuttle GT, top-view player positions, labelled hits
  cctv   CCTV training rallies, TV view (calib_bc, pose1280, refined, racket)
  bfmd   BFMD broadcast rallies (calib_bc, pose1280, refined, racket)
  fb     FBBench clips (per-frame camtrack cameras, pose1280, refined, racket)
  fb20k  FineBadminton-20K training rallies (calib_bc, pose1280, refined when present)

usage: python src/student/rays.py build [drone|cctv|bfmd|fb|fb20k] [uid ...]   (set default drone; env WORKERS=8)
       -> outputs/rally_obs/<set>/<uid>.npz (+ drone: <uid>_gt.json)
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
import csv, glob, json, os, sys
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]

from detection.court import L, W
from detection.people import foot_point


# ---- detections -> rays (obs) ------------------------------------------------------------------
MAX_P = 4
MAX_R = 4
MAX_GAP = 30  # frames a track may go unseen and still be continued
COURT_MARGIN = 1.5  # m: people standing further off the court are not players


def _cam(cams, f):
    if isinstance(cams, list):
        return cams[f] if f < len(cams) else None
    return cams


def _rays(cam, uv):
    c, d = cam.rays(np.asarray(uv, float).reshape(-1, 2))
    return c, d


def track(cams, poses, T, max_p=MAX_P, min_frac=0.15):
    """Identities across frames by ground position (Hungarian on foot distance) -> list of (T,17,3) keypoints."""
    tracks, frames_people = [], []
    for f in range(T):
        cam = _cam(cams, f)
        people = []
        frames_people.append(people)
        if cam is not None and f < len(poses):
            for kp in poses[f]:
                ft = foot_point(cam, kp)
                if ft is not None and -COURT_MARGIN < ft[0] < W + COURT_MARGIN and -COURT_MARGIN < ft[1] < L + COURT_MARGIN:
                    people.append((ft, kp))
        live = [k for k, t in enumerate(tracks) if f - t["last"] <= MAX_GAP]
        pairs = []
        if people and live:
            # cost = distance; a track unseen for a while may have moved further (looser gate, not a lower cost --
            # a lower cost makes stale duplicates win and identities alternate frame to frame)
            Cm = np.array([[np.linalg.norm(p[0] - tracks[k]["foot"]) for k in live] for p in people])
            gate = np.array([1.2 + 0.1 * (f - tracks[k]["last"]) for k in live])
            r, c = linear_sum_assignment(Cm)
            pairs = [(i, live[j]) for i, j in zip(r, c) if Cm[i, j] < gate[j]]
        used = {i for i, _ in pairs}
        for i, k in pairs:
            tracks[k]["kp"][f] = people[i][1]
            tracks[k]["foot"], tracks[k]["last"] = people[i][0], f
        for i, p in enumerate(people):
            if i not in used:
                tracks.append({"kp": {f: p[1]}, "foot": p[0], "last": f})
    # sparse while tracking (broadcasts have many short-lived people near the court); short pieces never matter
    tracks = [t for t in tracks if len(t["kp"]) >= 5]
    for t in tracks:
        kp = np.full((T, 17, 3), np.nan, np.float32)
        for f, k in t["kp"].items():
            kp[f] = k
        t["kp"] = kp
    tracks = _join(tracks, cams)
    seen = [np.isfinite(t["kp"][:, 0, 0]).sum() for t in tracks]
    tracks, seen = _dedupe(tracks, seen, cams)
    keep, off = _players(tracks, seen, cams, T, max_p, min_frac)
    if off:  # detections standing where an officials' track stands are never handed to a player slot
        frames_people = [[p for p in ps if all(np.linalg.norm(p[0] - o) > OFFICIAL_NEAR for o in off)] for ps in frames_people]
    return _fill_slots([tracks[k]["kp"] for k in sorted(keep)], frames_people, cams)


OFFICIAL_OUT = 0.3  # m: median foot this far outside the court lines ...
OFFICIAL_SPREAD = 1.0  # m: ... while the feet stay within this (10th-90th percentile extent): an umpire or line judge
OFFICIAL_NEAR = 0.6  # m


def _out_of_court(ft):
    """Distance (m) of ground points (N,2) outside the court lines (0 inside)."""
    dx = np.maximum(np.maximum(-ft[:, 0], ft[:, 0] - W), 0)
    dy = np.maximum(np.maximum(-ft[:, 1], ft[:, 1] - L), 0)
    return np.hypot(dx, dy)


def _players(tracks, seen, cams, T, max_p, min_frac):
    """The player tracks, most-seen first. A track that stands still outside the court lines for the whole rally is
    an official (umpire, service or line judge), not a player; players cover ground. With four slots (doubles) a
    side of the net takes at most two players."""
    keep, off, side_n = [], [], {0: 0, 1: 0}
    for k in np.argsort(seen)[::-1]:
        if seen[k] < min_frac * T or len(keep) >= max_p:
            break
        fs = [foot_point(_cam(cams, f), tracks[k]["kp"][f]) for f in np.where(np.isfinite(tracks[k]["kp"][:, 0, 0]))[0]]
        fs = np.array([x for x in fs if x is not None])
        if len(fs) < 5:
            continue
        med = np.median(fs, axis=0)
        spread = np.linalg.norm(np.percentile(fs, 90, axis=0) - np.percentile(fs, 10, axis=0))
        if np.median(_out_of_court(fs)) > OFFICIAL_OUT and spread < OFFICIAL_SPREAD:
            off.append(med)
            continue
        side = int(med[1] > L / 2)
        if max_p == 4 and side_n[side] >= 2:
            continue
        side_n[side] += 1
        keep.append(k)
    return keep, off


def _fill_slots(kps, frames_people, cams, gate=0.5, per_frame=0.15, max_gate=3.0):
    """The players are a fixed set: where a kept track is unseen but a detection in that frame belongs to no kept
    track (a piece the identity bookkeeping lost), give it to the nearest unseen track (forward, then backward for a
    track's leading frames), gated by distance to that track's nearest sighting."""
    if not kps:
        return kps
    T = len(kps[0])
    feet = np.full((len(kps), T, 2), np.nan)
    for q, kp in enumerate(kps):
        for f in np.where(np.isfinite(kp[:, 0, 0]))[0]:
            ft = foot_point(_cam(cams, f), kp[f])
            if ft is not None:
                feet[q, f] = ft
    for order in (range(T), range(T - 1, -1, -1)):
        last = [None] * len(kps)  # (frame, foot) of the latest sighting in this pass's direction
        for f in order:
            miss = []
            for q in range(len(kps)):
                if np.isfinite(feet[q, f, 0]):
                    last[q] = (f, feet[q, f])
                elif last[q] is not None:
                    miss.append(q)
            people = frames_people[f] if f < len(frames_people) else []
            if not miss or not people:
                continue
            taken = [feet[q, f] for q in range(len(kps)) if np.isfinite(feet[q, f, 0])]
            free = [i for i, (ft, _) in enumerate(people) if all(np.linalg.norm(ft - x) > 0.3 for x in taken)]
            if not free:
                continue
            Cm = np.array([[np.linalg.norm(people[i][0] - last[q][1]) for q in miss] for i in free])
            g = np.array([min(gate + per_frame * abs(f - last[q][0]), max_gate) for q in miss])  # players move < 0.3 m a frame
            r, c = linear_sum_assignment(Cm)
            for i, j in zip(r, c):
                if Cm[i, j] < g[j]:
                    q = miss[j]
                    kps[q][f] = people[free[i]][1]
                    feet[q, f] = people[free[i]][0]
                    last[q] = (f, feet[q, f])
    return kps


def _join(tracks, cams, max_gap=150, max_overlap=15):
    """Join track pieces that do not overlap in time when one ends near where the other starts (a player lost
    for longer than MAX_GAP, or briefly mismatched). Pieces may overlap by a few frames (the old track briefly held
    a neighbour's detection before the player's own track restarted); from its start the later piece wins."""
    def ends(t):
        ok = np.where(np.isfinite(t["kp"][:, 0, 0]))[0]
        a, b = ok[0], ok[-1]
        fa = foot_point(_cam(cams, a), t["kp"][a])
        fb = foot_point(_cam(cams, b), t["kp"][b])
        return a, b, fa, fb
    changed = True
    while changed:
        changed = False
        info = [ends(t) for t in tracks]
        best = None
        for i, (a1, b1, _, fb1) in enumerate(info):
            for j, (a2, b2, fa2, _) in enumerate(info):
                if i == j or a2 <= a1 or a2 < b1 - max_overlap or a2 - b1 > max_gap or fb1 is None or fa2 is None:
                    continue
                if b1 >= a2 and b2 <= b1:
                    continue  # the later piece is not a continuation (ends inside the first)
                if a2 <= b1:  # overlap: i where j starts
                    fs = np.where(np.isfinite(tracks[i]["kp"][:a2 + 1, 0, 0]))[0]  # i's last sighting up to there
                    fi = foot_point(_cam(cams, fs[-1]), tracks[i]["kp"][fs[-1]]) if len(fs) else None
                    if fi is None:
                        continue
                    fb1 = fi
                d = np.linalg.norm(fa2 - fb1)
                if d < 1.2 + 0.03 * (a2 - b1) and (best is None or d < best[0]):
                    best = (d, i, j)
        if best:
            _, i, j = best
            ok = np.isfinite(tracks[j]["kp"][:, 0, 0])
            tracks[i]["kp"][info[j][0]:] = np.nan  # an overlap: from its start the later piece wins
            tracks[i]["kp"][ok] = tracks[j]["kp"][ok]
            tracks.pop(j)
            changed = True
    return tracks


def _dedupe(tracks, seen, cams, near=0.6):
    """Drop a track that, where it overlaps a bigger one in time, stands on top of it (a second skeleton on the
    same person)."""
    def feet(t):
        out = np.full((len(t["kp"]), 2), np.nan)
        for f in np.where(np.isfinite(t["kp"][:, 0, 0]))[0]:
            ft = foot_point(_cam(cams, f), t["kp"][f])
            if ft is not None:
                out[f] = ft
        return out
    F = [feet(t) for t in tracks]
    order = np.argsort(seen)[::-1]
    keep = []
    for k in order:
        dup = False
        for j in keep:
            both = np.isfinite(F[k][:, 0]) & np.isfinite(F[j][:, 0])
            if both.sum() >= 5 and np.median(np.linalg.norm(F[k][both] - F[j][both], axis=1)) < near:
                dup = True
                break
        if not dup:
            keep.append(k)
    keep = sorted(keep)
    return [tracks[k] for k in keep], [seen[k] for k in keep]


def obs(cams, poses, shuttle, rackets, T=None, fps=30.0, min_kp=0.3):
    """See the module docstring. shuttle: (frames, px) or None; rackets: list of (k,5) boxes per frame or None."""
    T = T or len(poses)
    C = np.full((T, 3), np.nan)
    for f in range(T):
        cam = _cam(cams, f)
        if cam is not None:
            C[f] = cam.center
    any_cam = next((c for c in (cams if isinstance(cams, list) else [cams]) if c is not None), None)
    P = MAX_P
    kp_dir = np.full((T, P, 17, 3), np.nan, np.float32)
    kp_conf = np.zeros((T, P, 17), np.float32)
    foot = np.full((T, P, 2), np.nan, np.float32)
    for p, kp in enumerate(track(cams, poses, T)):
        for f in np.where(np.isfinite(kp[:, 0, 0]))[0]:
            cam = _cam(cams, f)
            ok = kp[f, :, 2] > min_kp
            if not ok.any():
                continue
            _, d = _rays(cam, kp[f, ok, :2])
            kp_dir[f, p, ok] = d
            kp_conf[f, p, ok] = kp[f, ok, 2]
            ft = foot_point(cam, kp[f])
            if ft is not None:
                foot[f, p] = ft
    sh_dir = np.full((T, 3), np.nan, np.float32)
    if shuttle is not None:
        for f, uv in zip(*shuttle):
            f = int(round(f))
            cam = _cam(cams, f) if 0 <= f < T else None
            if cam is not None:
                sh_dir[f] = _rays(cam, uv)[1][0]
    rk_dir = np.full((T, MAX_R, 3), np.nan, np.float32)
    rk_size = np.zeros((T, MAX_R), np.float32)
    rk_conf = np.zeros((T, MAX_R), np.float32)
    if rackets is not None:
        for f in range(min(T, len(rackets))):
            cam = _cam(cams, f)
            b = rackets[f]
            if cam is None or not len(b):
                continue
            b = b[np.argsort(-b[:, 4])][:MAX_R]
            ctr = (b[:, :2] + b[:, 2:4]) / 2
            _, dc = _rays(cam, ctr)
            _, d0 = _rays(cam, b[:, :2])
            _, d1 = _rays(cam, b[:, 2:4])
            k = len(b)
            rk_dir[f, :k] = dc
            rk_size[f, :k] = np.arccos(np.clip((d0 * d1).sum(1), -1, 1))
            rk_conf[f, :k] = b[:, 4]
    return {"C": C.astype(np.float32), "kp_dir": kp_dir, "kp_conf": kp_conf, "foot": foot,
            "sh_dir": sh_dir, "sh_vis": np.isfinite(sh_dir[:, 0]), "rk_dir": rk_dir, "rk_size": rk_size,
            "rk_conf": rk_conf, "fps": np.float32(fps), "size": np.array(any_cam.size if any_cam else (0, 0), np.int32)}


# ---- build: every rally of a dataset -> outputs/rally_obs/<set> ----------------------------------------
OUT = os.path.join(ROOT, "outputs", "rally_obs")
# read from argv at import so the Pool workers (which re-import this file as __mp_main__) see it too
SET = (sys.argv[2:3] or ["drone"])[0] if __name__ in ("__main__", "__mp_main__") and sys.argv[1:2] == ["build"] else "drone"
MAX_T = 2000  # frames
CLIPS = {"bfmd": ("bfmd", "clips"), "fb": ("fbbench", "hf_video_clips_qa"), "fb20k": ("fb20k", "clips"),
         "cctv": ("cctv", "clips")}  # CCTV multi-camera sessions, TV view (src/ingest/cctv_rallies.py)


def video_info(path):
    import cv2
    c = cv2.VideoCapture(path)
    return int(c.get(cv2.CAP_PROP_FRAME_COUNT)), c.get(cv2.CAP_PROP_FPS) or 30.0


def uids():
    if SET == "drone":
        return sorted(f"{p.replace(os.sep, '/').split('/')[-2]}/{os.path.basename(p)[:-5]}"
                      for p in glob.glob(os.path.join(ROOT, "outputs", "gt", "*", "*.json")))
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(ROOT, "outputs", SET, "pose1280", "*.npz")))


def drone(mr):
    from detection.court import Camera
    from detection.people import load_pose, load_rackets
    from detection.dronedata import gt_players
    m, r = mr.split("/")
    g = json.load(open(os.path.join(ROOT, "outputs", "gt", m, r + ".json")))
    cal = json.load(open(os.path.join(ROOT, "outputs", "calib_bc", m, r + ".json")))
    pp = os.path.join(ROOT, "outputs", "pose", m, r + ".npz")
    if not (os.path.exists(pp) and g.get("sync") and g.get("back_track") and cal.get("back")):
        return None
    cam, top = Camera.from_dict(cal["back"]), Camera.from_dict(cal["top"])
    poses = load_pose(pp)
    rp = os.path.join(ROOT, "outputs", "racket", m, r + ".npz")
    rk = load_rackets(rp) if os.path.exists(rp) else None
    T, fps = video_info(os.path.join(ROOT, "data", "videos", m, r, "(1).mp4"))
    T = min(T, len(poses))
    sh = (np.array(g["back_track"]["frames"], float), np.array(g["back_track"]["px"], float).reshape(-1, 2))
    off = g["sync"]["offset"]
    labels = [int(x["frame"]) + off for x in csv.DictReader(open(os.path.join(ROOT, "data", "datacsv", m, r, "1.csv")))
              if x["status"] not in ("0", "")]
    gp = {int(round(ft + off)): P.round(3).tolist() for ft, P in gt_players(m, r, top).items()}
    gt = {"shuttle": [[p["frame"] + off] + list(np.ravel(p["X"])) for p in g["points"]], "players": gp, "hits": labels,
          "cam": cal["back"]}
    return cam, poses, sh, rk, T, fps, gt


def frame_cams(base, uid, T, size):
    """Per-frame cameras from <base>/camtrack/<uid>.json when present, else the clip's calib_bc camera.
    (Not experiments.stroke.features.frame_cams: importing that module loads Birdseye v1's training set, ~4 GB per worker.)"""
    import detection.camera_track as camtrack
    from detection.court import Camera
    p = os.path.join(base, "calib_bc", uid + ".json")
    c = json.load(open(p)).get("cam") if os.path.exists(p) else None
    cam = Camera.from_dict(c) if c else None
    tp = os.path.join(base, "camtrack", uid + ".json")
    if os.path.exists(tp):
        cams = camtrack.load(tp, cam.size if cam is not None else size)[:T]
        if any(x is not None for x in cams):
            return cams + [None] * (T - len(cams))
    return cam


def broadcast(uid):
    import cv2
    from detection.people import load_pose, load_rackets
    base = os.path.join(ROOT, "outputs", SET)
    vp = os.path.join(ROOT, "data", *CLIPS[SET], uid + ".mp4")
    T, fps = video_info(vp)
    if T > MAX_T:  # multi-rally clips (FBBench long clips): not one rally, and memory-hungry
        return None
    c = cv2.VideoCapture(vp)
    cams = frame_cams(base, uid, T, (int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))))
    if cams is None:
        return None
    poses = load_pose(os.path.join(base, "pose1280", uid + ".npz"))
    T = min(T, len(poses))
    sp = os.path.join(base, "refined", uid + ".json")
    sh = None
    if os.path.exists(sp):
        tr = json.load(open(sp))
        sh = (np.array(tr["frames"], float), np.array(tr["px"], float).reshape(-1, 2))
    rp = os.path.join(base, "racket", uid + ".npz")
    rk = load_rackets(rp) if os.path.exists(rp) else None
    return cams, poses, sh, rk, T, fps, None


def run(uid):
    dst = os.path.join(OUT, SET, uid.replace("/", "__") + ".npz")
    if os.path.exists(dst):
        return None
    try:
        src = drone(uid) if SET == "drone" else broadcast(uid)
        if src is None:
            return f"skip {uid}"
        cams, poses, sh, rk, T, fps, gt = src
        o = obs(cams, poses, sh, rk, T=T, fps=fps)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.savez_compressed(dst, **o)
        if gt is not None:
            json.dump(gt, open(dst[:-4] + "_gt.json", "w"))
        npl = int((o["kp_conf"].max(2) > 0).any(0).sum())
        return f"{uid} T={T} players={npl} shuttle={o['sh_vis'].mean():.2f} racket={(o['rk_conf'] > 0).any(1).mean():.2f}"
    except Exception as e:
        return f"FAILED {uid} {e!r}"


def build(us):
    us = us or uids()
    with Pool(int(os.environ.get("WORKERS", "8"))) as pool:
        for msg in pool.imap_unordered(run, us):
            if msg:
                print(msg, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build(sys.argv[3:])
    else:
        sys.exit(__doc__)
