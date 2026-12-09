"""Dense two-view physics teacher for the CCTV rallies (training-time only; the student never runs this).

The rally's shuttle is one state (position, velocity) per TV frame. Between consecutive frames the state follows
gravity + quadratic drag exactly (RK4 sub-steps); the shuttle's position is continuous, its velocity may jump -- a
hit -- at an L1 cost, so jumps are few. A jump costs less where a player can reach (within REACH of a player's feet
on the court, below MAX_HIT_Z): a TV-only flight is thereby pinned in depth between the two players who hit it.
Detections of both cameras enter as robust (Cauchy) pixel residuals; the floor is a soft wall.
No segmentation search: one sparse least-squares problem per rally.

Confidence: the Laplace approximation of the fit (inverse Gauss-Newton Hessian) gives each frame's 3D standard
deviation; frames above CONF_SIGMA are not labels (the student does not learn from what the teacher cannot see).
Hits: where the velocity along the court reverses, in the stretches the teacher is sure of (hits_of).

Interface as teacher: teach(V, tri) -> dict, positions(out, t), confidence(out, t).
"""
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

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
    """The dense solve (terminal velocity V_TERM). T_GLOBAL=1: also solved from the hit-graph chain (hitgraph); the
    lower final cost is kept (same objective, so the cost decides)."""
    v_term = V_TERM
    o = _teach(V, tri, v_term)
    if os.environ.get("T_GLOBAL", "0") != "1":
        return o
    import hitgraph
    allf = np.concatenate(V.frames)
    fr = np.arange(np.floor(allf.min()), np.ceil(allf.max()) + 1)
    ch = hitgraph.chain(V, fr, 9.81 / v_term ** 2, DV_SPARSE if DV_SPARSE > 0 else 0.5)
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
