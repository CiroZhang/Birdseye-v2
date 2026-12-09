"""Run the two-view physics teacher (src/teacher/teacher_dense.py) over the CCTV training rallies.

Each rally: the TV and fixed side camera's refined shuttle tracks on the TV frame clock (side frame = TV frame + the
session's shift, src/detection/cctv_tri.py), the triangulated points as initial guesses.
Output: outputs/cctv/teach/<uid>.json {frames, P, V, sd, hits, ..., S: [[frame, x, y, z], ...] for the confident frames
only (the student's labels)}. Held-out test matches (outputs/cctv/split.json) are skipped.
usage: python src/teacher/cctv_teach.py [uid ...]   (env T_OUT output dir; T_PCAM=1: add the player cameras
(teach_all); NPROC, default 12)"""
import json, os, sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "outputs", "cctv", os.environ.get("T_OUT", "teach"))
FPS = 25.0


def load(uid):
    """-> (Views on the TV frame clock, triangulated points (n,4), player context for the teacher's priors)."""
    from court import Camera
    import teacher as TE, shuttle3d as S3
    import cctv_tri as CT
    S3.FPS = FPS
    tri = json.load(open(os.path.join(ROOT, "outputs", "cctv", "tri", uid + ".json")))
    side, _ = CT.side_camera(uid)
    tv = Camera.from_dict(json.load(open(os.path.join(ROOT, "outputs", "cctv", "calib_bc", uid + ".json")))["cam"])
    a = CT.track(os.path.join(ROOT, "outputs", "cctv", "refined", uid + ".json"))
    b = CT.track(os.path.join(ROOT, "outputs", "cctv_side", "refined", uid + ".json"))
    if len(a) + len(b) < 20 or not b:
        raise ValueError("too few detections" if b else "no side-camera detections")
    fa, fb = np.array(sorted(a), float), np.array(sorted(b), float)
    ctx = {}
    ob = os.path.join(ROOT, "outputs", "rally_obs", "cctv", uid + ".npz")
    if os.path.exists(ob):
        o = np.load(ob)
        ctx = {"foot": o["foot"], "C": o["C"], "rk_dir": o["rk_dir"], "rk_conf": o["rk_conf"]}
    V = TE.Views([tv, side], [fa, fb - tri["shift"]], [np.array([a[k] for k in sorted(a)]), np.array([b[k] for k in sorted(b)])], **ctx)
    return V, np.array(tri["shuttle"], float).reshape(-1, 4), ctx


def _gap(c1, d1, c2, d2):
    """Closest approach of two rays -> (gap m, midpoint, depth1, depth2)."""
    w = c1 - c2
    a, b, c, d, e = d1 @ d1, d1 @ d2, d2 @ d2, d1 @ w, d2 @ w
    den = a * c - b * b
    if abs(den) < 1e-9:
        return np.inf, None, -1, -1
    s, t = (b * e - c * d) / den, (a * e - b * d) / den
    p1, p2 = c1 + s * d1, c2 + t * d2
    return float(np.linalg.norm(p1 - p2)), (p1 + p2) / 2, s, t


PCAM_SYNC = {"p1": -7.5, "p2": -6.9}  # pcam frame k shows TV time k - sync (fractional scan, 30 dev rallies, sf)


def pcam_candidates(uid):
    """Per player camera with a calibration and stabilised detections: [(TV frame t, peaks (m,2), R, f)], C, k1."""
    from scipy.spatial.transform import Rotation
    out = {}
    for v in ("p1", "p2"):
        cp = os.path.join(ROOT, "outputs", "cctv_" + v, "pcam", "calib", uid + ".npz")
        sp = os.path.join(ROOT, "outputs", "cctv_" + v, "shuttle_streak_m", uid + ".json")
        if not (os.path.exists(cp) and os.path.exists(sp)):
            continue
        z = np.load(cp); S = json.load(open(sp)); sh = PCAM_SYNC.get(v, float(z["shift"]))
        R = Rotation.from_rotvec(z["rvec"]).as_matrix()
        rows = [(k - sh, np.array(pk)[:, :2], R[k], float(z["f"][k])) for k, pk in zip(S["frames"], S["peaks"]) if pk and k < len(R)]  # TV time, fractional
        out[v] = (rows, np.asarray(z["C"], float), float(z["k1"]))
    return out


MIN_TRACK = 3     # frames: a player-camera track must be this long to be kept
MAX_STEP = 1.4    # m per frame (~35 m/s)
MAX_ACC = 0.35    # m per frame^2 second difference: a flying shuttle is smooth from frame to frame


def _tracks(nodes):
    """nodes [(t, X, payload)] -> smooth 3D tracks: longest chains where each step is <= MAX_STEP per frame and the
    second difference <= MAX_ACC (gaps of 1-2 frames allowed). Greedy, longest first; each node used once."""
    nodes = sorted(nodes, key=lambda n: n[0])
    N = len(nodes)
    used = np.zeros(N, bool)
    out = []
    while True:
        best, prev = np.zeros(N, int), np.full(N, -1)
        for i in range(N):
            if used[i]:
                continue
            best[i] = 1
            ti, Xi = nodes[i][0], nodes[i][1]
            for j in range(i - 1, -1, -1):
                tj, Xj = nodes[j][0], nodes[j][1]
                if ti - tj > 3:
                    break
                if used[j] or ti == tj or np.linalg.norm(Xi - Xj) > MAX_STEP * (ti - tj):
                    continue
                k = prev[j]
                if k >= 0:  # smoothness against the chain's previous step (velocity per frame)
                    v1 = (Xj - nodes[k][1]) / (tj - nodes[k][0]); v2 = (Xi - Xj) / (ti - tj)
                    if np.linalg.norm(v2 - v1) > MAX_ACC * max(1, ti - tj):
                        continue
                if best[j] + 1 > best[i]:
                    best[i], prev[i] = best[j] + 1, j
        if not N or best.max() < MIN_TRACK:
            return out
        i = int(best.argmax()); chain = []
        while i >= 0:
            chain.append(i); i = prev[i]
        used[chain] = True
        out.append([nodes[i] for i in chain[::-1]])


STATIC_DEG = 0.4  # a peak pointing within this of a direction peaked >= STATIC_DT frames away is a fixed object
STATIC_DT = 8


def _static(rows, C, k1):
    """Per row, per peak: True where the peak's world direction recurs far apart in time -- a fixed thing in the hall
    (umpire, ad board corner), not a shuttle. A fixed point + a moving TV ray makes a smooth fake 3D track otherwise."""
    from teacher_dense import ObsCams
    T, D, owner = [], [], []
    for r, (t, pk, R, f) in enumerate(rows):
        _, d = ObsCams(np.repeat(R[None], len(pk), 0), np.full(len(pk), f), C, k1).rays(pk)
        for i in range(len(pk)):
            T.append(t); D.append(d[i]); owner.append((r, i))
    out = [np.zeros(len(r[1]), bool) for r in rows]
    if not T:
        return out
    T, D = np.array(T), np.array(D)
    cos = np.cos(np.radians(STATIC_DEG))
    for a in range(len(T)):
        far = np.abs(T - T[a]) >= STATIC_DT
        if far.any() and np.sum(D[far] @ D[a] > cos) >= 2:
            r, i = owner[a]; out[r][i] = True
    return out


G_SDK = 2.5       # search +- this many teacher sds along the TV ray
G_SEG_MIN = 1.0   # m: and at least +- this far
G_PX = 25.0       # px: a player-camera peak this close to that segment
G_GAP = 0.25      # m: and its ray this close to the TV ray


def guided_pass(V, out, cand):
    """Player-camera detections in the frames the TV sees and the side camera misses: the shuttle is on the TV ray
    within the teacher's own depth interval (+- G_SDK sd, at least G_SEG_MIN) -- a short segment in each player camera.
    Peaks on that segment whose rays meet the TV ray (G_GAP), not fixed hall objects (_static), chained into smooth
    tracks (_tracks) -> (Views with them added, tri points to add, count)."""
    from teacher import Views
    from teacher_dense import ObsCams, positions
    fr = np.asarray(out["frames"])
    tvp = {int(round(f)): p for f, p in zip(V.frames[0], V.px[0])}
    side = set(np.round(V.frames[1]).astype(int).tolist()) if len(V.frames) > 1 else set()
    cams, frames, px = list(V.cams), list(V.frames), list(V.px)
    pts, n = [], 0
    for v, (rows, C, k1) in cand.items():
        static = _static(rows, C, k1)
        nodes = []
        for (t, pk, R, f), st in zip(rows, static):
            ti = int(round(t))
            if ti not in tvp or ti in side:
                continue
            P = positions(out, [t])[0]
            if not np.isfinite(P).all():
                continue
            s_ = float(np.interp(t, fr, out["sd"]))
            c, d = V.cams[0].rays(np.asarray(tvp[ti])[None]); d = d[0]
            dep = (P - c) @ d
            hw = max(G_SDK * s_, G_SEG_MIN)
            seg = c + np.linspace(max(dep - hw, 1.0), dep + hw, 80)[:, None] * d
            oc = ObsCams(np.repeat(R[None], len(seg), 0), np.full(len(seg), f), C, k1)
            q = oc.project(seg)
            z = np.einsum("ij,mj->mi", R, seg - C)[:, 2]
            q = q[z > 0.3]
            if len(q) < 2:
                continue
            _, dirs = ObsCams(np.repeat(R[None], len(pk), 0), np.full(len(pk), f), C, k1).rays(pk)
            for i in range(len(pk)):
                if st[i]:
                    continue
                if np.min(np.linalg.norm(q - pk[i], axis=1)) > G_PX:
                    continue
                g, mid, s1, s2 = _gap(C, dirs[i], c, d)
                if mid is not None and g < G_GAP and s1 > 0.5 and s2 > 0.5 and -0.05 < mid[2] < 9:
                    nodes.append((t, mid, (i, R, f, pk)))
        Rs, fs, fr_, px_ = [], [], [], []
        for tr in _tracks(nodes):
            for t, X, (i, R, f, pk) in tr:
                Rs.append(R); fs.append(f); fr_.append(t); px_.append(pk[i]); pts.append([int(round(t)), *X])
        if fr_:
            o = np.argsort(fr_)
            cams.append(ObsCams(np.array(Rs)[o], np.array(fs)[o], C, k1)); frames.append(np.array(fr_, float)[o]); px.append(np.array(px_)[o])
            n += len(fr_)
    return Views(cams, frames, px, foot=V.foot, C=V.C, rk_dir=V.rk_dir, rk_conf=V.rk_conf), np.array(pts).reshape(-1, 4), n


def teach_all(V, tri, cand):
    """The teacher with every view: TV + side, then player-camera detections searched along the TV ray where the side
    camera misses (guided_pass), then solved again with them."""
    import teacher_dense as TE
    out = TE.teach(V, tri)
    if not cand:
        return out, {"pcam_guided": 0}
    Vg, pts, n = guided_pass(V, out, cand)
    if n:
        have = set(tri[:, 0].astype(int).tolist())
        add = pts[[int(p[0]) not in have for p in pts]] if len(pts) else pts
        tri2 = np.concatenate([tri, add]) if len(add) else tri
        out = TE.teach(Vg, tri2[np.argsort(tri2[:, 0])])
    return out, {"pcam_guided": n}


def one(uid):
    import teacher_dense as TE
    dst = os.path.join(OUT, uid + ".json")
    if os.path.exists(dst):
        return uid, "done"
    try:
        V, tri, _ = load(uid)
        out, st = teach_all(V, tri, pcam_candidates(uid)) if os.environ.get("T_PCAM", "0") == "1" else (TE.teach(V, tri), {})
        out.update(st)
        fr = np.asarray(out["frames"])
        conf = TE.confidence(out, fr)
        P = np.asarray(out["P"])
        # labels: only the frames the teacher pins down (Laplace sd < CONF_SIGMA); the rest stays unlabeled
        out["S"] = [[int(f)] + [round(float(v), 4) for v in p] for f, p, c in zip(fr, P, conf) if c and np.isfinite(p).all()]
        out["conf_frac"] = round(float(conf.mean()), 3)
        out["fps"] = FPS
        json.dump(out, open(dst, "w"))
        return uid, f"{len(out['hits'])} hits, confident {conf.mean():.0%} of {len(fr)}"
    except Exception as ex:
        return uid, "FAILED " + repr(ex)[:200]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    test = set(json.load(open(os.path.join(ROOT, "outputs", "cctv", "split.json")))["test"])
    uids = sys.argv[1:] or sorted(os.path.basename(p)[:-5] for p in os.listdir(os.path.join(ROOT, "outputs", "cctv", "tri"))
                                  if p.endswith(".json"))
    uids = [u for u in uids if u not in test]
    with Pool(int(os.environ.get("NPROC", "12"))) as pool:
        for uid, msg in pool.imap_unordered(one, uids):
            print(uid, msg, flush=True)
