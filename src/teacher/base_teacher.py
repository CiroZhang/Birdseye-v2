"""Base teacher: the two-view physics teacher for the CCTV shuttle (training-time only; the student never runs it). Its
hits seed the video hit detector's labels and the racket grip prior.

Input (load, Views): every camera's shuttle detections of one rally on the TV frame clock -- the TV and fixed side
camera's refined tracks (side frame = TV frame + the session's shift, src/teacher/triangulation.py), the triangulated
points as initial guesses, and with T_PCAM=1 the player cameras' streak peaks found along the TV ray where the side
camera misses (guided_pass, teach_all).

Dense solve (teach): the rally's shuttle is one state (position, velocity) per TV frame. Between consecutive frames the
state follows gravity + quadratic drag exactly (RK4 sub-steps); the shuttle's position is continuous, its velocity may
jump -- a hit -- at an L1 cost, so jumps are few. A jump costs less where a player can reach (within REACH of a
player's feet on the court, below MAX_HIT_Z): a TV-only flight is thereby pinned in depth between the two players who
hit it. Detections of all cameras enter as robust (Cauchy) pixel residuals; the floor is a soft wall. One sparse
least-squares problem per rally. T_DV_SPARSE=<m/s>: a last stage where a jump costs log(1 + (dv/s)^2).
Confidence: the Laplace approximation of the fit (inverse Gauss-Newton Hessian) gives each frame's 3D standard
deviation; frames above CONF_SIGMA are not labels. Hits: where the velocity along the court reverses, in the stretches
the teacher is sure of (hits_of). Interface: teach(V, tri) -> dict, positions(out, t), confidence(out, t).

Global start (chain, T_GLOBAL=1): where only the TV sees the shuttle its rays carry almost no depth, so the same model
is also searched globally as a chain of hits found by dynamic programming:
  nodes  -- candidate hits: points on a camera ray within REACH of a player's feet (and below MAX_HIT_Z), plus
            landings (ray meets the floor);
  edges  -- the drag flight between two nodes (boundary-value problem, solved by Newton shooting), scored by the
            robust pixel cost of every fixed camera's detections along it (Cauchy, as in the dense solve);
  chain  -- a second-order DP over edges: a hit costs log(1 + (dv/s)^2) of the velocity change it makes, detections
            before the first and after the last flight cost a constant each.
The best chain is a second start for the dense solve; the lower final cost is kept.

usage: python src/teacher/base_teacher.py run [uid ...]   (no uid = every rally in outputs/cctv/tri)
       -> outputs/cctv/<T_OUT or teach>/<uid>.json {frames, P, V, sd, hits, ..., S: [[frame, x, y, z], ...] for the
          confident frames only (the student's labels)}. Held-out test matches (outputs/cctv/split.json) are skipped.
       env: T_OUT output dir; T_PCAM=1 add the player cameras (teach_all); T_GLOBAL=1 the hit-chain start;
            T_DV_SPARSE sparse-jump stage; NPROC worker processes (default 12)
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]

import teacher.physics as S3  # noqa: E402


# ---- Rally input and the player-camera guided pass ----------------------------------------------------------
OUT = os.path.join(ROOT, "outputs", "cctv", os.environ.get("T_OUT", "teach"))
FPS = 25.0


def load(uid):
    """-> (Views on the TV frame clock, triangulated points (n,4), player context for the teacher's priors)."""
    from detection.court import Camera
    import teacher.triangulation as CT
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
    V = Views([tv, side], [fa, fb - tri["shift"]], [np.array([a[k] for k in sorted(a)]), np.array([b[k] for k in sorted(b)])], **ctx)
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
    out = teach(V, tri)
    if not cand:
        return out, {"pcam_guided": 0}
    Vg, pts, n = guided_pass(V, out, cand)
    if n:
        have = set(tri[:, 0].astype(int).tolist())
        add = pts[[int(p[0]) not in have for p in pts]] if len(pts) else pts
        tri2 = np.concatenate([tri, add]) if len(add) else tri
        out = teach(Vg, tri2[np.argsort(tri2[:, 0])])
    return out, {"pcam_guided": n}


def one(uid):
    dst = os.path.join(OUT, uid + ".json")
    if os.path.exists(dst):
        return uid, "done"
    try:
        V, tri, _ = load(uid)
        out, st = teach_all(V, tri, pcam_candidates(uid)) if os.environ.get("T_PCAM", "0") == "1" else (teach(V, tri), {})
        out.update(st)
        fr = np.asarray(out["frames"])
        conf = confidence(out, fr)
        P = np.asarray(out["P"])
        # labels: only the frames the teacher pins down (Laplace sd < CONF_SIGMA); the rest stays unlabeled
        out["S"] = [[int(f)] + [round(float(v), 4) for v in p] for f, p, c in zip(fr, P, conf) if c and np.isfinite(p).all()]
        out["conf_frac"] = round(float(conf.mean()), 3)
        out["fps"] = FPS
        json.dump(out, open(dst, "w"))
        return uid, f"{len(out['hits'])} hits, confident {conf.mean():.0%} of {len(fr)}"
    except Exception as ex:
        return uid, "FAILED " + repr(ex)[:200]


def run(uids=()):
    """Every given rally (default: all triangulated ones) except the held-out test matches, NPROC processes."""
    os.makedirs(OUT, exist_ok=True)
    test = set(json.load(open(os.path.join(ROOT, "outputs", "cctv", "split.json")))["test"])
    uids = list(uids) or sorted(os.path.basename(p)[:-5] for p in os.listdir(os.path.join(ROOT, "outputs", "cctv", "tri"))
                                if p.endswith(".json"))
    uids = [u for u in uids if u not in test]
    with Pool(int(os.environ.get("NPROC", "12"))) as pool:
        for uid, msg in pool.imap_unordered(one, uids):
            print(uid, msg, flush=True)


# ---- Dense physics solve ------------------------------------------------------------------------------------
G = np.array([0.0, 0.0, -9.81])
V_TERM = 6.4
SIG_PX = 3.0  # px, Cauchy scale of the reprojection residuals
SIG_POS = 0.002  # m, position continuity frame to frame (tight: slack here is a hidden impulse)
SIG_DV = 3.0  # m/s, scale of the L1 velocity jumps
AIR = 30.0  # extra cost factor of a jump out of the players' reach
REACH = 2.0  # m, horizontal reach around a player's feet
MAX_HIT_Z = 3.6  # m
SIG_FLOOR = 0.02
SUB = 6  # RK4 sub-steps per frame
CONF_SIGMA = 0.15  # m
HIT_SD = 0.3  # m, the teacher labels hits (and their absence) below this
# T_DV_SPARSE=<m/s>: a last stage where a velocity jump costs log(1 + (dv/s)^2) -- about the same for any real hit, so
# a hit is an event (racket), never a stream of small pushes (which the L1 cost allows: a "hovering" shuttle)
DV_SPARSE = float(os.environ.get("T_DV_SPARSE", "0"))


def _cauchy(r):
    return np.sqrt(np.log1p(r * r))


def _cauchy_vec(r):
    """Cauchy on the length of each row's 3-vector, spread over its 3 entries (a jump's cost does not depend on its
    direction)."""
    n = np.linalg.norm(r, axis=-1, keepdims=True)
    return r / np.maximum(n, 1e-9) * np.sqrt(np.log1p(n * n))


def _l1(r):
    return np.sign(r) * np.sqrt(2 * (np.sqrt(1 + r * r) - 1))


def step(P, Vv, dt, k=9.81 / V_TERM ** 2):
    """Exact-ish (RK4, SUB sub-steps) gravity + drag transition of many states at once."""
    h = dt / SUB
    acc = lambda v: G - k * np.linalg.norm(v, axis=-1, keepdims=True) * v
    for _ in range(SUB):
        k1v = acc(Vv); k1p = Vv
        k2v = acc(Vv + 0.5 * h * k1v); k2p = Vv + 0.5 * h * k1v
        k3v = acc(Vv + 0.5 * h * k2v); k3p = Vv + 0.5 * h * k2v
        k4v = acc(Vv + h * k3v); k4p = Vv + h * k3v
        P = P + h / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        Vv = Vv + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return P, Vv


class ObsCams:
    """A panning / zooming camera seen as one pose per observation: R (m,3,3) world->camera, focal f (m,), fixed centre
    C, radial k1, principal point at the image centre. Behaves like a Camera for project / rays over its observations
    (row i of X is projected with pose i); subset(mask) keeps the poses of the kept observations."""

    PX_SCALE = 6.0  # x SIG_PX: per-frame calibration and sync are looser than the fixed cameras'

    def __init__(self, R, f, C, k1, size=(864, 486)):
        self.R, self.f = np.asarray(R, float).reshape(-1, 3, 3), np.asarray(f, float).ravel()
        self.C, self.k1, self.size = np.asarray(C, float), float(k1), size

    def subset(self, m):
        return ObsCams(self.R[m], self.f[m], self.C, self.k1, self.size)

    def project(self, X):
        Y = np.einsum("mij,mj->mi", self.R, np.asarray(X, float).reshape(-1, 3) - self.C)
        z = np.maximum(Y[:, 2], 1e-3)
        x, y = Y[:, 0] / z, Y[:, 1] / z
        d = 1 + self.k1 * (x * x + y * y)
        return np.c_[self.f * x * d + self.size[0] / 2, self.f * y * d + self.size[1] / 2]

    def rays(self, uv):
        uv = np.asarray(uv, float).reshape(-1, 2)
        x, y = (uv[:, 0] - self.size[0] / 2) / self.f, (uv[:, 1] - self.size[1] / 2) / self.f
        xu, yu = x.copy(), y.copy()
        for _ in range(5):  # undo the radial term
            d = 1 + self.k1 * (xu * xu + yu * yu)
            xu, yu = x / d, y / d
        dc = np.c_[xu, yu, np.ones(len(uv))]
        dw = np.einsum("mji,mj->mi", self.R, dc)
        return self.C, dw / np.linalg.norm(dw, axis=1, keepdims=True)


def _cam(cam, m):
    return cam.subset(m) if hasattr(cam, "subset") else cam


def _players(V, fr):
    """(T,4,2) player feet on the court at TV frames fr (NaN where unknown)."""
    T = len(fr)
    if V.foot is None:
        return np.full((T, 4, 2), np.nan)
    F = np.full((T, 4, 2), np.nan)
    idx = fr.astype(int)
    ok = (idx >= 0) & (idx < len(V.foot))
    F[ok] = V.foot[idx[ok]]
    return F


def _init(V, fr, tri):
    """Initial positions: triangulated points; else a ray point at the depth interpolated (in time) from the
    triangulated points' depth along that camera; else linear in time; velocity by differences."""
    T = len(fr)
    P = np.full((T, 3), np.nan)
    lo = fr[0]
    if tri is not None and len(tri):
        m = (tri[:, 0] >= fr[0]) & (tri[:, 0] <= fr[-1])
        P[(tri[m, 0] - lo).astype(int)] = tri[m, 1:]
    have = np.isfinite(P[:, 0])
    for j in range(len(V.cams)):
        f, px = V.frames[j], V.px[j]
        m = (f >= fr[0]) & (f <= fr[-1])
        if not m.any():
            continue
        c, d = _cam(V.cams[j], m).rays(px[m])
        if have.sum() >= 2:
            dep = np.linalg.norm(P[have] - c, axis=1)
            s = np.interp(f[m], fr[have], dep)
        else:
            s = np.full(m.sum(), np.linalg.norm(np.array([3.05, 6.7, 1.5]) - c))
        idx = (f[m] - lo).astype(int)
        new = ~np.isfinite(P[idx, 0])
        P[idx[new]] = c + s[new, None] * d[new]
        have = np.isfinite(P[:, 0])
    for a in range(3):
        P[~have, a] = np.interp(fr[~have], fr[have], P[have, a])
    P[:, 2] = np.maximum(P[:, 2], 0.05)
    Vv = np.gradient(P, axis=0) * V.fps
    return P, np.clip(Vv, -60, 60)


class Problem:
    def __init__(self, V, fr, k=9.81 / V_TERM ** 2):
        self.V, self.fr, self.T, self.k = V, fr, len(fr), k
        self.px_loss, self.sig_px = _l1, SIG_PX
        self.dv_loss, self.sig_dv = _l1, SIG_DV
        self.dt = 1.0 / V.fps
        self.feet = _players(V, fr)
        self.obs, self.cams, self.frac = [], [], []
        for j in range(len(V.cams)):
            f = V.frames[j]
            m = (f >= fr[0]) & (f <= fr[-1])
            # fractional times (player cameras are not frame-locked to the TV): position interpolated between frames
            u = f[m] - fr[0]
            idx = np.minimum(np.floor(u).astype(int), self.T - 1)
            a = np.where(idx < self.T - 1, u - idx, 0.0)
            self.obs.append((idx, V.px[j][m]))
            self.frac.append(a)
            self.cams.append(_cam(V.cams[j], m))

    def at(self, P, j):
        idx, a = self.obs[j][0], self.frac[j]
        if not a.any():
            return P[idx]
        return P[idx] * (1 - a)[:, None] + P[np.minimum(idx + 1, self.T - 1)] * a[:, None]

    def unpack(self, x):
        X = x.reshape(self.T, 6)
        return X[:, :3], X[:, 3:]

    def reach_weight(self, P, feet):
        """1 within a player's reach, 1 + AIR beyond (smooth); also above MAX_HIT_Z."""
        d = np.linalg.norm(feet - P[:, None, :2], axis=2)
        d = np.where(np.isfinite(d), d, 99.0).min(1)
        if not np.isfinite(feet).any():
            d = np.zeros(len(P))
        far = 1 / (1 + np.exp(-(d - REACH) / 0.15)) + 1 / (1 + np.exp(-(P[:, 2] - MAX_HIT_Z) / 0.15))
        return 1 + AIR * np.minimum(far, 1.0)

    def residuals(self, x):
        P, Vv = self.unpack(x)
        out = []
        for j, (idx, px) in enumerate(self.obs):
            sc = getattr(self.cams[j], "PX_SCALE", 1.0)
            out.append(self.px_loss(((self.cams[j].project(self.at(P, j)) - px) / (self.sig_px * sc))).ravel())
        P1, V1 = step(P[:-1], Vv[:-1], self.dt, self.k)
        out.append(((P[1:] - P1) / SIG_POS).ravel())
        w = self.reach_weight(P[1:], self.feet[1:])
        out.append((np.sqrt(w)[:, None] * self.dv_loss((Vv[1:] - V1) / self.sig_dv)).ravel())
        out.append(np.minimum(P[:, 2], 0) / SIG_FLOOR)
        return np.concatenate(out)

    def sparsity(self):
        T = self.T
        rows = sum(2 * len(idx) for idx, _ in self.obs) + 6 * (T - 1) + T
        S = lil_matrix((rows, 6 * T), dtype=int)
        r = 0
        for (idx, _), a in zip(self.obs, self.frac):
            for t, aa in zip(idx, a):
                S[r:r + 2, 6 * t:6 * t + 3] = 1
                if aa > 0:
                    S[r:r + 2, 6 * (t + 1):6 * (t + 1) + 3] = 1
                r += 2
        for t in range(T - 1):
            S[r:r + 3, 6 * t:6 * t + 12] = 1
            r += 3
        for t in range(T - 1):
            S[r:r + 3, 6 * t:6 * t + 12] = 1
            r += 3
        for t in range(T):
            S[r, 6 * t + 2] = 1
            r += 1
        return S


def teach(V, tri=None):
    """The dense solve (terminal velocity V_TERM). T_GLOBAL=1: also solved from the hit-graph chain (chain); the
    lower final cost is kept (same objective, so the cost decides)."""
    v_term = V_TERM
    o = _teach(V, tri, v_term)
    if os.environ.get("T_GLOBAL", "0") != "1":
        return o
    allf = np.concatenate(V.frames)
    fr = np.arange(np.floor(allf.min()), np.ceil(allf.max()) + 1)
    ch = chain(V, fr, 9.81 / v_term ** 2, DV_SPARSE if DV_SPARSE > 0 else 0.5)
    if ch is None:
        o["global"] = "none"
        return o
    P, Vv, cov, hits, _ = ch
    P0, V0 = _init(V, fr, tri)
    P0[cov], V0[cov] = P[cov], Vv[cov]
    g = _teach(V, tri, v_term, init=(P0, V0))
    g["global"] = "won" if g["cost"] < o["cost"] else "lost"
    g["cost_local"], g["cost_global"] = o["cost"], g["cost"]
    if g["cost"] < o["cost"]:
        return g
    o["global"], o["cost_global"] = "lost", g["cost"]
    return o


def _teach(V, tri, v_term, init=None):
    allf = np.concatenate(V.frames)
    fr = np.arange(np.floor(allf.min()), np.ceil(allf.max()) + 1)
    pb = Problem(V, fr, k=9.81 / v_term ** 2)
    P0, V0 = _init(V, fr, tri) if init is None else init
    x0 = np.c_[P0, V0].ravel()
    sc = np.tile([1, 1, 1, 10, 10, 10], len(fr)).astype(float)
    # graduated: L1 pixels (near-convex; every detection pulls) from a wide scale down, then Cauchy (outliers let go)
    S = pb.sparsity()
    x = x0
    stages = [(_l1, 4 * SIG_PX, _l1, SIG_DV), (_l1, SIG_PX, _l1, SIG_DV), (_cauchy, SIG_PX, _l1, SIG_DV)]
    if DV_SPARSE > 0:
        stages.append((_cauchy, SIG_PX, _cauchy_vec, DV_SPARSE))
    for loss, sp, dvl, sdv in stages:
        pb.px_loss, pb.sig_px, pb.dv_loss, pb.sig_dv = loss, sp, dvl, sdv
        r = least_squares(pb.residuals, x, jac_sparsity=S, x_scale=sc, method="trf", tr_solver="lsmr",
                          max_nfev=150)
        x = r.x
    P, Vv = pb.unpack(r.x)
    # Laplace: 3D standard deviation per frame from the Gauss-Newton Hessian
    J = r.jac.tocsc() if hasattr(r.jac, "tocsc") else r.jac
    H = (J.T @ J)
    H = H.toarray() if hasattr(H, "toarray") else H
    try:
        Ci = np.linalg.inv(H + 1e-6 * np.eye(len(H)))
        sd = np.sqrt(np.clip(np.diag(Ci).reshape(-1, 6)[:, :3].sum(1), 0, None))
    except np.linalg.LinAlgError:
        sd = np.full(len(fr), np.inf)
    _, V1 = step(P[:-1], Vv[:-1], pb.dt, pb.k)
    dv = np.r_[0.0, np.linalg.norm(Vv[1:] - V1, axis=1)]
    hits, hit_mask = hits_of(fr, Vv, sd)
    rep = []
    for j, (idx, px) in enumerate(pb.obs):
        e = np.linalg.norm(pb.cams[j].project(pb.at(P, j)) - px, axis=1) if len(idx) else np.zeros(0)
        rep.append(round(float(np.median(e)), 2) if len(e) else None)
    return {"frames": fr.tolist(), "P": P.round(4).tolist(), "V": Vv.round(3).tolist(), "sd": sd.round(4).tolist(),
            "dv": dv.round(2).tolist(), "hits": hits, "hit_mask": hit_mask, "rep_med_px": rep, "cost": float(r.cost), "nfev": int(r.nfev),
            "v_term": v_term,
            "shots": [[float(fr[0]), float(fr[-1])]]}


def hits_of(fr, Vv, sd, max_sd=None):
    """Hits: every hit sends the shuttle back toward the other side, so a hit is where the velocity along the court
    changes sign (two-view hits: recall 0.97 within 2 frames). Only where the teacher is sure (sd < HIT_SD): there it
    can also say "no hit" -> hit_mask [[first, last], ...] frame ranges where the hit labels are complete."""
    max_sd = HIT_SD if max_sd is None else max_sd
    ok = np.asarray(sd) < max_sd
    vy = np.asarray(Vv)[:, 1]
    # a reversal, not a vertical fall flickering around zero: >= 1 m/s along the court within 3 frames on each side
    # (two-view hits: recall 0.97, 1.02 hits per labelled second; real play ~1/s)
    hits = [float(fr[i]) for i in range(1, len(fr)) if vy[i - 1] * vy[i] < 0 and ok[i] and ok[i - 1]
            and np.abs(vy[max(i - 3, 0):i]).max() > 1.0 and np.abs(vy[i:i + 3]).max() > 1.0]
    mask, i = [], 0
    while i < len(fr):
        if ok[i]:
            j = i
            while j + 1 < len(fr) and ok[j + 1]:
                j += 1
            mask.append([int(fr[i]), int(fr[j])])
            i = j + 1
        else:
            i += 1
    return hits, mask


def positions(out, t):
    fr = np.asarray(out["frames"])
    P = np.asarray(out["P"])
    t = np.asarray(t, float)
    res = np.full((len(t), 3), np.nan)
    m = (t >= fr[0]) & (t <= fr[-1])
    for a in range(3):
        res[m, a] = np.interp(t[m], fr, P[:, a])
    return res


def confidence(out, t, thr=None):
    thr = CONF_SIGMA if thr is None else thr
    fr = np.asarray(out["frames"])
    sd = np.asarray(out["sd"])
    t = np.asarray(t, float)
    m = (t >= fr[0]) & (t <= fr[-1])
    c = np.zeros(len(t), bool)
    c[m] = np.interp(t[m], fr, sd) < thr
    return c


# ---- Views: detections of every camera on the TV frame clock -----------------------------------------------
class Views:
    """Detections of every camera on the TV frame clock: cams[j], frames[j] (float), px[j] (n,2)."""

    def __init__(self, cams, frames, px, foot=None, C=None, rk_dir=None, rk_conf=None):
        self.cams = cams
        self.foot, self.C, self.rk_dir, self.rk_conf = foot, C, rk_dir, rk_conf  # TV-frame player context (rally_obs)
        self.fps = S3.FPS
        self.frames = [np.asarray(f, float) for f in frames]
        self.px = [np.asarray(p, float).reshape(-1, 2) for p in px]


# ---- Global start: the rally as a chain of hits (dynamic programming) --------------------------------------
STRIDE = 3  # candidate hit frames every STRIDE frames (the solve refines)
DMIN, DMAX = 8, 80  # frames between two hits
OFFS = (0.0,)  # m along the ray around its closest pass to a player
HG_PX = 8.0  # px: pixel scale of the chain (its hit times and depths are on a coarse grid)
U_PX = 25.0  # px: a detection the chain leaves unexplained costs as much as this residual


def _obs(V, fr):
    """Per frame index: list of (camera, px) of the fixed cameras."""
    per = [[] for _ in fr]
    for j, cam in enumerate(V.cams):
        if isinstance(cam, ObsCams):
            continue
        for f, p in zip(V.frames[j], V.px[j]):
            i = int(round(f - fr[0]))
            if 0 <= i < len(fr):
                per[i].append((j, np.asarray(p, float)))
    return per


def _obs_arrays(V, fr):
    """Per fixed camera: (T,2) detection px, NaN where none."""
    out = []
    for j, cam in enumerate(V.cams):
        if isinstance(cam, ObsCams):
            continue
        A = np.full((len(fr), 2), np.nan)
        i = np.round(V.frames[j] - fr[0]).astype(int)
        m = (i >= 0) & (i < len(fr))
        A[i[m]] = V.px[j][m]
        out.append((cam, A))
    return out


def _path_cost(oa, F, X):
    """Robust pixel cost of paths: F (Q,d) frame indices, X (Q,d,3) positions -> (Q,)."""
    c = np.zeros(F.shape[0])
    for cam, A in oa:
        p = A[F]  # (Q,d,2)
        ok = np.isfinite(p[..., 0])
        if not ok.any():
            continue
        r = (cam.project(X[ok]) - p[ok]) / HG_PX
        cc = np.zeros(F.shape)
        cc[ok] = np.log1p(r * r).sum(1)
        c += cc.sum(1)
    return c


def _px_cost(V, per, i, X):
    """Robust pixel cost (dense solve's last stage) of frame i's detections against positions X (n,3)."""
    c = np.zeros(len(X))
    for j, p in per[i]:
        r = (V.cams[j].project(X) - p) / HG_PX
        c += np.log1p(r * r).sum(1)
    return c


def _nodes(V, fr, per, feet):
    nodes = []  # (frame index, X, kind) kind 0 hit, 1 landing
    for i in range(len(fr)):
        if not per[i]:
            continue
        for j, p in per[i]:
            c, d = V.cams[j].rays(p[None])
            c = np.asarray(c, float).reshape(-1)[:3]; d = d[0]
            if d[2] < -1e-3:
                s = -c[2] / d[2]
                X = c + s * d
                if -3 < X[0] < 9.1 and -3 < X[1] < 16.4:
                    nodes.append((i, X, 1))
            if i % STRIDE:
                continue
            dxy = d[:2]; n2 = dxy @ dxy
            if n2 < 1e-6:
                continue
            for F in feet[i]:
                if not np.isfinite(F).all():
                    continue
                s0 = (F - c[:2]) @ dxy / n2
                for o in OFFS:
                    s = s0 + o / np.sqrt(n2)
                    X = c + s * d
                    if s > 0.5 and np.linalg.norm(X[:2] - F) < REACH and 0.2 < X[2] < MAX_HIT_Z:
                        if not any(n[0] == i and n[2] == 0 and np.linalg.norm(n[1] - X) < 0.5 for n in nodes[-12:]):
                            nodes.append((i, X, 0))
    return nodes


def _step1(P, W, dt, k):
    """One RK4 step of gravity + drag (the dense solve refines with sub-steps)."""
    acc = lambda v: G - k * np.linalg.norm(v, axis=-1, keepdims=True) * v
    a1 = acc(W); a2 = acc(W + 0.5 * dt * a1); a3 = acc(W + 0.5 * dt * a2); a4 = acc(W + dt * a3)
    P = P + dt * W + dt * dt / 6 * (a1 + a2 + a3)
    return P, W + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)


def _shoot(Xa, Xb, n, dt, k, iters=7):
    """Initial velocities of drag flights from Xa to Xb in n frames (all rows the same n) -> v0, ok, path (n+1,m,3), vel."""
    T = n * dt
    v = (Xb - Xa) / T - 0.5 * G * T
    def fly(v0):
        P, W = Xa.copy(), v0.copy()
        for _ in range(n):
            P, W = _step1(P, W, dt, k)
        return P
    eps = 0.01
    for _ in range(iters):
        E = fly(v) - Xb
        J = np.empty((len(v), 3, 3))
        for a in range(3):
            dv = np.zeros(3); dv[a] = eps
            J[:, :, a] = (fly(v + dv) - Xb - E) / eps
        try:
            st = np.linalg.solve(J, -E[..., None])[..., 0]
        except np.linalg.LinAlgError:
            st = -E / T
        nrm = np.linalg.norm(st, axis=1, keepdims=True)
        v = v + st * np.minimum(1.0, 15.0 / np.maximum(nrm, 1e-9))
    path, vel = [Xa.copy()], [v.copy()]
    P, W = Xa.copy(), v.copy()
    for _ in range(n):
        P, W = _step1(P, W, dt, k)
        path.append(P); vel.append(W)
    path, vel = np.array(path), np.array(vel)
    ok = (np.linalg.norm(path[-1] - Xb, axis=1) < 0.05) & (np.linalg.norm(v, axis=1) < 110) \
        & (path[..., 2].min(0) > -0.05) & (path[..., 2].max(0) < 12)
    return v, ok, path, vel


def chain(V, fr, k, sig_dv):
    """-> (P (T,3), Vv (T,3), covered (T,) bool, hits [frame...]) or None."""
    dt = 1.0 / V.fps
    per = _obs(V, fr)
    oa = _obs_arrays(V, fr)
    feet = _players(V, fr)
    nodes = _nodes(V, fr, per, feet)
    if len(nodes) < 2:
        return None
    ti = np.array([n[0] for n in nodes]); X = np.array([n[1] for n in nodes]); kind = np.array([n[2] for n in nodes])
    nobs = np.array([len(o) for o in per])
    cum = np.r_[0, np.cumsum(nobs)]
    U = np.log1p((U_PX / HG_PX) ** 2) * 2
    # edges, grouped by length
    E = []  # (a, b, v0, vend, cost, path, vel)
    for d in range(DMIN, DMAX + 1):
        a_idx, b_idx = [], []
        for a in np.nonzero(kind == 0)[0]:
            bs = np.nonzero(ti == ti[a] + d)[0]
            if len(bs):
                bs = bs[np.linalg.norm(X[bs] - X[a], axis=1) < 40 * d * dt]
                a_idx += [a] * len(bs); b_idx += bs.tolist()
        if not a_idx:
            continue
        a_idx, b_idx = np.array(a_idx), np.array(b_idx)
        v0, ok, path, vel = _shoot(X[a_idx], X[b_idx], d, dt, k)
        if not ok.any():
            continue
        q = np.nonzero(ok)[0]
        F = ti[a_idx[q]][:, None] + np.arange(1, d + 1)[None]
        cst = _path_cost(oa, F, path[1:, q].transpose(1, 0, 2))
        for n_, qq in enumerate(q):
            E.append((a_idx[qq], b_idx[qq], v0[qq], vel[-1, qq], cst[n_], path[:, qq], vel[:, qq]))
    if not E:
        return None
    ea = np.array([e[0] for e in E]); eb = np.array([e[1] for e in E])
    ev0 = np.array([e[2] for e in E]); ev1 = np.array([e[3] for e in E]); ec = np.array([e[4] for e in E])
    hitc = lambda dv: np.log1p((np.linalg.norm(dv, axis=-1) / sig_dv) ** 2)
    # start: everything before the first hit unexplained, the serve from rest
    best = U * cum[ti[ea]] + np.array([_px_cost(V, per, ti[a], X[a][None])[0] if per[ti[a]] else 0 for a in ea]) \
        + hitc(ev0) + ec
    back = np.full(len(E), -1)
    order = np.argsort(ti[ea], kind="stable")
    into = {}
    for e in range(len(E)):
        into.setdefault(eb[e], []).append(e)
    for e2 in order:  # edges in order of start frame: all edges into its start node are final already
        ins = into.get(ea[e2], [])
        if not ins:
            continue
        ins = np.array(ins)
        c = best[ins] + hitc(ev0[e2] - ev1[ins]) + ec[e2]
        m = np.argmin(c)
        if c[m] < best[e2]:
            best[e2], back[e2] = c[m], ins[m]
    tot = best + U * (cum[-1] - cum[ti[eb] + 1])
    e = int(np.argmin(tot))
    path = []
    while e >= 0:
        path.append(e); e = back[e]
    path = path[::-1]
    T = len(fr)
    P = np.full((T, 3), np.nan); Vv = np.full((T, 3), np.nan)
    hits = []
    for e in path:
        a, b = ea[e], eb[e]
        P[ti[a]:ti[b] + 1] = E[e][5]; Vv[ti[a]:ti[b] + 1] = E[e][6]
        hits.append(float(fr[ti[a]]))
    cov = np.isfinite(P[:, 0])
    return P, Vv, cov, hits, float(tot.min())


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run(sys.argv[2:])
    else:
        sys.exit(__doc__)
