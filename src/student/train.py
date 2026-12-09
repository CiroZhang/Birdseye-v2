"""Train the student (RallyPhys, src/student/rallyphys.py) on broadcast rallies without 3D labels; evaluate on DroneData
against two-view ground truth: player position vs the top-view annotations, the network's own shuttle 3D error,
labelled hits recovered within 3 frames.

Train sets: outputs/rally_obs/<SETS>; DroneData (outputs/rally_obs/drone) only its training matches (DRONE_DEV, DRONE_TRAIN).
Env as in scripts/03_student.sh: TAG, SETS, STEPS, INIT, LR, ...

usage: python -u src/student/train.py train   TF32 matmul + cuDNN on, then train -> outputs/rallynet/<TAG>.pt
       python -u src/student/train.py eval    (TF32 off) score outputs/rallynet/<TAG>.pt on DroneData, print per rally + summary
"""
import glob, json, os, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


# ---- data: rally_obs -> model inputs + training targets ------------------------------------------
import student.rallyphys as RN  # noqa: E402

OBS = os.path.join(ROOT, "outputs", "rally_obs")
OUT = os.path.join(ROOT, "outputs", "rallynet")
TAG = os.environ.get("TAG", "v0")
CROP = 160
STEPS = int(os.environ.get("STEPS", "20000"))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "5000"))
BATCH = 12
SETS = os.environ.get("SETS", "bfmd+fb+fb20k").split("+")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ARCH = "rallyphys"  # the student's architecture (src/student/rallyphys.py)


def new_model():
    import student.rallyphys as rallyphys
    return rallyphys.RallyPhys().to(DEV)


def model_losses(out, b):
    import student.rallyphys as rallyphys
    return rallyphys.losses(out, b)


def load_model(tag=None):
    m = new_model()
    m.load_state_dict(torch.load(os.path.join(OUT, (tag or TAG) + ".pt"), map_location=DEV), strict=False)
    return m


_LAB = None


def labels():
    global _LAB
    if _LAB is None:
        lp = os.path.join(OBS, "hit_labels.json")
        _LAB = json.load(open(lp)) if os.path.exists(lp) else {"labels": {}, "bfmd_test": []}
    return _LAB


VTEACH = float(os.environ.get("VTEACH", "0"))  # weight of the VIMO bone-direction teacher (training only)
SHUTTLE3D = float(os.environ.get("SHUTTLE3D", "0"))  # weight of the two-view 3D shuttle on DroneData training matches
CONTACT3D = float(os.environ.get("CONTACT3D", "0"))  # weight of the physical contact points (racket head at labelled hits)
RACKET_TOP = float(os.environ.get("RACKET_TOP", "0"))  # weight of the top drone's racket rays (DroneData training matches)
TEACH_DIR = os.environ.get("TEACH_DIR", "teach")  # outputs/cctv/<dir>: teacher labels (src/teacher/base_teacher.py, src/teacher/export.py)
VCAM = float(os.environ.get("VCAM", "0"))  # share of CCTV training rallies seen from a virtual camera (src/student/virtual_cameras.py)
XSIDE = float(os.environ.get("XSIDE", "0"))  # weight of the side camera's keypoints + racket boxes (Eq. 11, side view)
# label-free self-fine-tune on DroneData (user 2026-12-07): the training matches give footage only -- no annotated hits,
# no two-drone poses/shuttle/contacts, and the dev matches (BD12-14) stay out; TOPVIEW=1 adds the top drone's 2D
# detections (src/student/second_view.py) through the same side-view terms as the CCTV side camera
LABELFREE = os.environ.get("LABELFREE", "0") == "1"
TOPVIEW = os.environ.get("TOPVIEW", "0") == "1"
RT = 8  # top-view racket rays kept per frame


def top_rackets(uid, T):
    """The top drone's racket boxes (src/detection/rackets.py) as rays in the court frame at the back view's frames:
    (T,3) camera centre, (T,RT,3) unit rays through the box centres, (T,RT) mask."""
    from detection.court import Camera
    C, D, M = np.zeros((T, 3), np.float32), np.zeros((T, RT, 3), np.float32), np.zeros((T, RT), np.float32)
    m_, r_ = uid.split("__")
    rp, cp = os.path.join(ROOT, "outputs", "racket_top", m_, r_ + ".npz"), os.path.join(ROOT, "outputs", "calib_bc", m_, r_ + ".json")
    g = json.load(open(os.path.join(ROOT, "outputs", "gt", m_, r_ + ".json")))
    if not (os.path.exists(rp) and os.path.exists(cp) and g.get("sync")):
        return C, D, M
    cal = json.load(open(cp))
    if not cal.get("top"):
        return C, D, M
    top = Camera.from_dict(cal["top"])
    d = np.load(rp)
    B = dict(zip(d["frames"].tolist(), np.split(d["boxes"], np.cumsum(d["counts"])[:-1])))
    off = g["sync"]["offset"]
    for fb in range(T):
        bx = B.get(int(round(fb - off)))
        if bx is None:
            continue
        bx = bx[bx[:, 4] > 0.3][:RT]
        if not len(bx):
            continue
        c, dr = top.rays(np.c_[(bx[:, 0] + bx[:, 2]) / 2, (bx[:, 1] + bx[:, 3]) / 2])
        C[fb], D[fb, :len(bx)], M[fb, :len(bx)] = np.ravel(c), dr, 1.0
    return C, D, M


def contact_points(G, hits):
    """Physical contact point of each labelled hit from the two-view shuttle: one gravity + drag flight fitted to the
    first GT samples after the hit (>= 5, clear of the contact by a frame), integrated from the hit -> {hit: xyz}."""
    from scipy.optimize import least_squares
    from teacher.physics import simulate, FPS
    out = {}
    H = sorted(hits)
    for i, h in enumerate(H):
        nxt = H[i + 1] if i + 1 < len(H) else 1e9
        R = G[(G[:, 0] > h + 1) & (G[:, 0] < nxt - 1)][:12]
        if len(R) < 5:
            continue
        t = (R[:, 0] - h) / FPS
        v0 = (R[3, 1:] - R[0, 1:]) / ((R[3, 0] - R[0, 0]) / FPS)
        q = least_squares(lambda q: (simulate(q[:3], q[3:], t) - R[:, 1:]).ravel(), np.r_[R[0, 1:] - v0 * t[0], v0]).x
        if np.sqrt(np.mean((simulate(q[:3], q[3:], t) - R[:, 1:]) ** 2)) < 0.1:
            out[h] = q[:3]
    return out
# COCO joints of our bones (from, to) and their SMPL-24 counterparts; the trunk is hip centre -> shoulder centre
TEACH_BONES = [(12, 11), (11, 13), (13, 15), (12, 14), (14, 16), None, (6, 5), (5, 7), (7, 9), (6, 8), (8, 10)]
_SMPL_OF = {5: 16, 6: 17, 7: 18, 8: 19, 9: 20, 10: 21, 11: 1, 12: 2, 13: 4, 14: 5, 15: 7, 16: 8}


def vimo_teacher(f, st, uid, agree=8.0):
    """VIMO's bone directions for each player slot -> Vd (T,P,11,3), Vd_mask (T,P,11). A bone counts only where both of
    its VIMO joints project within `agree` px (at f = 1000) of a confident YOLO keypoint: VIMO then only says how
    the bone runs in depth, which one view cannot."""
    T = len(f["C"])
    Vd = np.zeros((T, RN.P, len(TEACH_BONES), 3), np.float32)
    Vm = np.zeros((T, RN.P, len(TEACH_BONES)), np.float32)
    vp = os.path.join(ROOT, "outputs", st, "vimo_bc", uid + ".npz")
    if st not in ("bfmd", "fb", "fb20k", "cctv") or not os.path.exists(vp):
        return Vd, Vm
    v = np.load(vp)
    fr = v["frames"].astype(int)
    keep = (fr >= 0) & (fr < T)
    fr = fr[keep]
    cj = sorted(_SMPL_OF)
    for who in ("top", "bottom"):
        X = v[who][keep]  # (n,24,3)
        ok = np.isfinite(X).all((1, 2)) & np.isfinite(f["C"][fr]).all(1)
        if not ok.any():
            continue
        X, frs = X[ok], fr[ok]
        foot = X[:, [7, 8], :2].mean(1)
        dd = np.where(f["present"][frs] > 0, np.linalg.norm(f["root"][frs] - foot[:, None], axis=-1), 1e9)
        q = dd.argmin(1)
        m = dd[np.arange(len(q)), q] < 0.8
        X, frs, q = X[m], frs[m], q[m]
        J = np.zeros((len(frs), 17, 3))
        for c in cj:
            J[:, c] = X[:, _SMPL_OF[c]]
        r = J[:, cj] - f["C"][frs][:, None]
        r /= np.linalg.norm(r, axis=-1, keepdims=True)
        e = np.linalg.norm(r - f["kp_dir"][frs, q][:, cj], axis=-1) * 1000
        good = np.zeros((len(frs), 17), bool)
        good[:, cj] = (e < agree) & (f["kp_conf"][frs, q][:, cj] > 0.5)
        for i, bc in enumerate(TEACH_BONES):
            if bc is None:
                a, b_ = J[:, [11, 12]].mean(1), J[:, [5, 6]].mean(1)
                g = good[:, [5, 6, 11, 12]].all(1)
            else:
                a, b_ = J[:, bc[0]], J[:, bc[1]]
                g = good[:, bc[0]] & good[:, bc[1]]
            d = b_ - a
            d /= np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9
            Vd[frs, q, i] = d
            Vm[frs, q, i] = g
    return Vd, Vm


def side_rays(uid, T):
    """The rally's session side camera (frame and frame shift as chosen by src/teacher/triangulation.py) and its rays through the
    side view's refined shuttle track, indexed by TV frame (side frame = TV frame + shift)."""
    C, D, V = np.zeros((T, 3), np.float32), np.zeros((T, 3), np.float32), np.zeros(T, np.float32)
    so = os.path.join(ROOT, "outputs", "cctv_side", "student_obs", uid + ".npz")
    if os.path.exists(so):  # the same rays, precomputed by src/student/second_view.py
        z = np.load(so)
        n = min(T, len(z["ss_vis"]))
        C[:] = z["Cs"]
        D[:n], V[:n] = z["ss_dir"][:n], z["ss_vis"][:n]
        return C, D, V
    import teacher.triangulation as CT
    trk = CT.track(os.path.join(ROOT, "outputs", "cctv_side", "refined", uid + ".json"))
    sc = CT.side_camera(uid)
    if not trk or sc is None:
        return C, D, V
    cam, sh = sc
    ks = [k for k in range(T) if k + sh in trk]
    if ks:
        c, d = cam.rays(np.array([trk[k + sh] for k in ks]))
        C[:] = c
        D[ks], V[ks] = d, 1.0
    return C, D, V


def load_feats(path, virtual=False):
    """Model inputs + hit labels (T,P) where the rally's set has them (slot side from its median foot y).
    virtual (training only): with probability VCAM a CCTV rally's inputs are re-made from a virtual camera (src/student/virtual_cameras.py)."""
    f = RN.featurize(dict(np.load(path)))
    T = len(f["C"])
    # each player's racket hand for the rally, voted by the racket detections on the flat first-guess body
    J0 = f["X0"] + np.concatenate([f["root"], np.zeros_like(f["root"][..., :1])], -1)[..., None, :]
    J0[f["kp_conf"] <= 0] = np.nan
    f["hand"] = np.repeat(RN.racket_hand(J0, f, return_vote=True)[1][None], T, 0)  # share of votes for the right hand
    st, uid = os.path.basename(os.path.dirname(path)), os.path.basename(path)[:-4]
    lab = labels()["labels"].get(st, {}).get(uid)
    f["hit_lbl"] = np.zeros((T, RN.P), np.float32)
    f["hit_has"] = np.float32(lab is not None)
    f["hit_any"] = np.zeros(T, np.float32)
    f["hit_any_has"] = np.float32(0)
    f["hit_any_m"] = np.ones(T, np.float32)  # frames where the hit/no-hit label holds (the teacher masks its unsure hits)
    if st == "drone" and uid.startswith(TRAIN_DRONE) and not LABELFREE:  # DroneData training matches: hit frames, hitter not given
        for l in json.load(open(path[:-4] + "_gt.json"))["hits"]:
            if 0 <= int(round(l)) < T:
                f["hit_any"][int(round(l))] = 1.0
        f["hit_any_has"] = np.float32(1)
    f["J3d"] = np.zeros((T, RN.P, RN.J, 3), np.float32)
    f["J3d_mask"] = np.zeros((T, RN.P, RN.J), np.float32)
    if st == "drone" and uid.startswith(TRAIN_DRONE) and not LABELFREE:  # two-drone triangulated joints, matched to slots by position
        m_, r_ = uid.split("__")
        tp = os.path.join(ROOT, "outputs", "pose3d", m_, r_ + ".npz")
        if os.path.exists(tp):
            d = np.load(tp)
            for fr, Jt in zip(d["frames"], d["J"]):
                if not 0 <= fr < T:
                    continue
                c = np.nanmean(Jt[[11, 12, 15, 16], :2], 0)
                if not np.isfinite(c).all():
                    continue
                dist = np.where(f["present"][fr] > 0, np.linalg.norm(f["root"][fr] - c, axis=1), 1e9)
                q = int(np.argmin(dist))
                if dist[q] < 0.6:
                    ok = np.isfinite(Jt[:, 0])
                    f["J3d"][fr, q, ok] = Jt[ok]
                    f["J3d_mask"][fr, q] = ok
    f["S3d"] = np.zeros((T, 3), np.float32)
    f["S3d_mask"] = np.zeros(T, np.float32)
    if SHUTTLE3D > 0 and st == "drone" and uid.startswith(TRAIN_DRONE) and not LABELFREE:  # two-view shuttle at the whole frames
        G = np.array(json.load(open(path[:-4] + "_gt.json"))["shuttle"], float)
        if len(G) > 3:
            t = G[:, 0]
            k = np.arange(T, dtype=float)
            i = np.clip(np.searchsorted(t, k), 1, len(t) - 1)
            ok = (k >= t[0]) & (k <= t[-1]) & (t[i] - t[i - 1] <= 1.5)  # inside a run of GT samples (no long gaps)
            for c in range(3):
                f["S3d"][:, c] = np.interp(k, t, G[:, 1 + c])
            f["S3d_mask"] = ok.astype(np.float32)
    f["Con3d"] = np.zeros((T, 3), np.float32)
    f["Con3d_mask"] = np.zeros(T, np.float32)
    if CONTACT3D > 0 and st == "drone" and uid.startswith(TRAIN_DRONE) and not LABELFREE:  # physical contacts at the labelled hits
        gtj = json.load(open(path[:-4] + "_gt.json"))
        G = np.array(gtj["shuttle"], float).reshape(-1, 4)
        for h, X in contact_points(G, gtj["hits"]).items():
            k = int(round(h))
            if 0 <= k < T:
                f["Con3d"][k], f["Con3d_mask"][k] = X, 1.0
    # CCTV training rallies: the teacher's chain of flights at every frame, and its hits (when, not who)
    f["Tch"], f["Tch_mask"] = np.zeros((T, 3), np.float32), np.zeros(T, np.float32)
    tp = os.path.join(ROOT, "outputs", "cctv", TEACH_DIR, uid + ".json")
    if st == "cctv" and os.path.exists(tp):
        tj = json.load(open(tp))
        for a_, b_ in tj.get("hit_mask", []):  # src/teacher/export.py: decoded hits the teacher is unsure of
            f["hit_any_m"][max(int(a_), 0):max(int(b_) + 1, 0)] = 0.0
        for k, x, y, z in tj["S"]:
            if 0 <= k < T:
                f["Tch"][k], f["Tch_mask"][k] = (x, y, z), 1.0
        for h in tj["hits"]:
            if 0 <= int(round(h)) < T:
                f["hit_any"][int(round(h))] = 1.0
        f["hit_any_has"] = np.float32(1)
    if float(os.environ.get("BODY24", "0")) > 0:  # CCTV training rallies: the teacher's multi-camera TRAM bodies (src/teacher/bodies.py)
        f["B24"] = np.zeros((T, RN.P, 24, 3), np.float32)
        f["B24_mask"] = np.zeros((T, RN.P), np.float32)
        bp = os.path.join(ROOT, "outputs", "cctv", os.environ.get("BODY_DIR", "body_mvt2"), uid + ".npz")
        rkd = os.environ.get("RK_TEACH_DIR")  # the teacher's rackets (src/teacher/rackets.py): direction targets
        if rkd:
            f["Rk_u"] = np.zeros((T, RN.P, 3), np.float32)
            f["Rk_hand"] = np.zeros((T, RN.P), np.int64)
            f["Rk_mask"] = np.zeros((T, RN.P), np.float32)
        rp = os.path.join(ROOT, "outputs", "cctv", rkd, uid + ".npz") if rkd else None
        rz = np.load(rp) if rp and st == "cctv" and os.path.exists(rp) else None
        if st == "cctv" and os.path.exists(bp):
            vb = np.load(bp)
            for s in ("bottom0", "bottom1", "top0", "top1"):
                if s not in vb.files:
                    continue
                mc = int(os.environ.get("B24_MINCAM", "2"))  # cameras that saw the player (0: every teacher body frame)
                ok_cam = (vb[s + "_nobs"] > 0).sum(1) >= mc if s + "_nobs" in vb.files else np.ones(len(vb["frames"]), bool)
                for i, fr in enumerate(vb["frames"]):
                    Jt = vb[s][i]
                    if not (0 <= fr < T and ok_cam[i] and np.isfinite(Jt).all()):
                        continue
                    dist = np.where(f["present"][fr] > 0, np.linalg.norm(f["root"][fr] - Jt[0, :2], axis=1), 1e9)
                    q = int(np.argmin(dist))
                    if dist[q] < 0.6:
                        f["B24"][fr, q], f["B24_mask"][fr, q] = Jt, 1.0
                        if rz is not None and s + "_u" in rz.files and i < len(rz[s + "_u"]) and np.isfinite(rz[s + "_u"][i]).all():
                            f["Rk_u"][fr, q] = rz[s + "_u"][i]
                            f["Rk_hand"][fr, q] = int(rz[s + "_hand"]) - 20  # 0 left, 1 right (SMPL wrist 20 / 21)
                            f["Rk_mask"][fr, q] = 1.0
    # CCTV rallies: rays of the fixed side camera through its shuttle detections, at the TV frame
    f["Xs_C"], f["Xs_dir"], f["Xs_vis"] = (side_rays(uid, T) if st == "cctv" else
                                           (np.zeros((T, 3), np.float32), np.zeros((T, 3), np.float32), np.zeros(T, np.float32)))
    tpo = os.path.join(ROOT, "outputs", "drone_top", "student_obs", uid + ".npz")
    if TOPVIEW and st == "drone" and uid.startswith(TRAIN_DRONE) and os.path.exists(tpo):
        z = np.load(tpo)
        f["Xs_C"][:] = z["Cs"]
        f["Xs_dir"], f["Xs_vis"] = z["ss_dir"][:T].astype(np.float32), z["ss_vis"][:T].astype(np.float32)
    if XSIDE > 0:  # CCTV rallies: the side camera's keypoints (matched to slots) and racket boxes (src/student/second_view.py)
        T_ = T
        so = os.path.join(ROOT, "outputs", "cctv_side", "student_obs", uid + ".npz")
        if TOPVIEW and st == "drone" and uid.startswith(TRAIN_DRONE):
            so = os.path.join(ROOT, "outputs", "drone_top", "student_obs", uid + ".npz")
        f["ks_flip"] = np.zeros(T_, np.float32)
        if st in ("cctv", "drone") and os.path.exists(so) and (st == "cctv" or TOPVIEW):
            z = dict(np.load(so))
            f["Ks_C"] = np.repeat(z["Cs"][None], T_, 0).astype(np.float32)
            for k in ("ks_dir", "ks_conf", "rs_dir", "rs_size", "rs_conf"):
                f[k] = z[k][:T_].astype(np.float32)
            if "ks_flip" in z:  # top view: left/right labels unreliable, the loss takes the better labeling
                f["ks_flip"] = z["ks_flip"][:T_].astype(np.float32)
        else:
            f["Ks_C"] = np.zeros((T_, 3), np.float32)
            f["ks_dir"], f["ks_conf"] = np.zeros((T_, RN.P, 17, 3), np.float32), np.zeros((T_, RN.P, 17), np.float32)
            f["rs_dir"] = np.zeros((T_, f["rk_dir"].shape[1], 3), np.float32)
            f["rs_size"], f["rs_conf"] = np.zeros((T_, f["rk_dir"].shape[1]), np.float32), np.zeros((T_, f["rk_dir"].shape[1]), np.float32)
    if RACKET_TOP > 0:
        f["Tk_C"], f["Tk_dir"], f["Tk_m"] = (top_rackets(uid, T) if st == "drone" and uid.startswith(TRAIN_DRONE) else
                                             (np.zeros((T, 3), np.float32), np.zeros((T, RT, 3), np.float32), np.zeros((T, RT), np.float32)))
    if virtual and VCAM > 0 and st == "cctv" and "B24" in f and "Tch" in f and np.random.default_rng().random() < VCAM:
        import student.virtual_cameras as vcam
        r = vcam.synth(f["B24"], f["B24_mask"], f["Tch"], f["Tch_mask"], 1.0 / float(f["dt"]), np.random.default_rng())
        if r is not None:  # the same slots, labels unchanged: only what the camera saw is new
            f.update(RN.featurize(r[0]))
            f["vcam"] = np.float32(1)
    f.setdefault("vcam", np.float32(0))
    if VTEACH > 0:
        f["Vd"], f["Vd_mask"] = vimo_teacher(f, st, uid)
    if lab is not None:
        from detection.court import NET_Y
        main = {}  # singles: each side's label goes to that side's main player (most present), not officials
        for q in range(RN.P):
            ok = f["present"][:, q] > 0
            if ok.sum() < 5:
                continue
            side = "top" if np.median(f["root"][ok, q, 1]) > NET_Y else "bottom"
            if side not in main or ok.sum() > main[side][1]:
                main[side] = (q, ok.sum())
        for side, (q, _) in main.items():
            for fr in lab[side]:
                if 0 <= fr < T:
                    f["hit_lbl"][fr, q] = 1.0
    return f


class Crops(Dataset):
    def __init__(self, paths, n):
        self.paths, self.n = paths, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng()
        for _ in range(20):
            f = load_feats(self.paths[rng.integers(len(self.paths))], virtual=True)
            T = len(f["C"])
            if T < 40 or f["present"].sum() < 20:
                continue
            a = int(rng.integers(0, max(1, T - CROP + 1)))
            return crop(f, a, a + CROP)
        return crop(f, 0, CROP)


def crop(f, a, b):
    out = {}
    for k, v in f.items():
        if np.ndim(v) == 0:
            out[k] = np.float32(v)
            continue
        x = v[a:b]
        if len(x) < b - a:  # pad (masked: cam_ok / present / vis = 0)
            x = np.concatenate([x, np.zeros((b - a - len(x),) + x.shape[1:], x.dtype)])
        out[k] = x
    return out


def to_dev(b):
    return {k: (torch.as_tensor(v) if not torch.is_tensor(v) else v).to(DEV).float() for k, v in b.items()}


# ---- training ----------------------------------------------------------------------------------------
def train():
    test = set(labels()["bfmd_test"])  # BFMD's test matches: never trained on
    sp = os.path.join(ROOT, "outputs", "cctv", "split.json")
    if os.path.exists(sp):  # nor the held-out CCTV matches (src/ingest/cctv_split.py)
        test |= set(json.load(open(sp))["test"])
    if os.environ.get("HOLDOUT"):  # a file of rally uids kept out of training too (e.g. the viewer's rallies)
        test |= set(open(os.environ["HOLDOUT"]).read().split())
    paths = [p for s in SETS for p in glob.glob(os.path.join(OBS, s, "*.npz")) if os.path.basename(p)[:-4] not in test]
    if os.environ.get("DRONE_DEV", "1") == "1":  # DroneData training matches (dev BD12-14 + DRONE_TRAIN) with hit labels, x3
        paths += [p for p in glob.glob(os.path.join(OBS, "drone", "*.npz")) if os.path.basename(p).startswith(TRAIN_DRONE)
                  and not (LABELFREE and os.path.basename(p).startswith(DEV_MATCHES))] * 3
    print(len(paths), "training rallies from", SETS, flush=True)
    model = new_model()
    if os.environ.get("INIT"):  # fine-tune from a trained checkpoint (outputs/rallynet/<INIT>.pt)
        sd = torch.load(os.path.join(OUT, os.environ["INIT"] + ".pt"), map_location=DEV)
        print("INIT from", os.environ["INIT"], model.load_state_dict(sd, strict=False), flush=True)
    print(ARCH, sum(p.numel() for p in model.parameters()) / 1e6, "M params", flush=True)
    LR = float(os.environ.get("LR", "3e-4"))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.05)
    dl = DataLoader(Crops(paths, STEPS * BATCH), batch_size=BATCH, num_workers=int(os.environ.get("WORKERS", "5")), persistent_workers=True)
    os.makedirs(OUT, exist_ok=True)
    t0, run = time.time(), {}
    for step, b in enumerate(dl):
        b = to_dev(b)
        if not all(torch.isfinite(v).all() for v in b.values()):
            print("skip: non-finite input", flush=True)
            continue
        # the labelled hits where a rally has them (70%) stand in for the network's own hit frames (out["hits"])
        lab = torch.maximum(b["hit_lbl"].max(-1).values, b["hit_any"])
        has = ((b["hit_has"] > 0) | (b["hit_any_has"] > 0)) & (torch.rand(len(lab), device=DEV) < 0.7)
        has = has & ((b["hit_any_m"] + 1 - b["cam_ok"]).min(-1).values > 0)  # not where the teacher left a hit unlabelled
        out = model(b, hits=lab, has=has)
        loss, parts = model_losses(out, b)
        if not torch.isfinite(loss):
            print("skip: non-finite loss", {k: v for k, v in parts.items() if not np.isfinite(v)}, flush=True)
            continue
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            print("skip: non-finite gradient", flush=True)
            opt.zero_grad()
            continue
        opt.step(); sched.step()
        for k, v in parts.items():
            run[k] = 0.98 * run.get(k, v) + 0.02 * v
        if step % 200 == 0:
            print(f"{step} {time.time() - t0:.0f}s " + " ".join(f"{k} {v:.3g}" for k, v in run.items()), flush=True)
        if step % int(os.environ.get("SAVE_EVERY", "2000")) == 0 or step == STEPS - 1:
            torch.save(model.state_dict(), os.path.join(OUT, TAG + ".pt"))
        if step and (step % EVAL_EVERY == 0 or step == STEPS - 1):
            print("EVAL", step, "net-shuttle", evaluate(model), flush=True)
            model.train()
        if step >= STEPS - 1:
            break


# ---- inference + DroneData evaluation ------------------------------------------------------------------
@torch.no_grad()
def infer(model, f, win=CROP, stride=CROP // 2):
    """Whole rally by overlapping windows, outputs averaged with a triangular weight."""
    model.eval()
    T = len(f["C"])
    acc, wsum = None, np.zeros(T)
    starts = list(range(0, max(1, T - win + 1), stride))
    if starts[-1] + win < T:
        starts.append(T - win)
    for a in starts:
        b = to_dev({k: v[None] for k, v in crop(f, a, a + win).items()})
        out = {k: v[0].cpu().numpy() for k, v in model(b).items() if v.shape[1] == win}  # per-frame outputs
        n = min(win, T - a)
        w = np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1)).astype(float)
        if acc is None:
            acc = {k: np.zeros((T,) + v.shape[1:]) for k, v in out.items()}
        for k, v in out.items():
            acc[k][a:a + n] += v[:n] * w.reshape(-1, *[1] * (v.ndim - 1))
        wsum[a:a + n] += w
    return {k: v / wsum.reshape(-1, *[1] * (v.ndim - 1)) for k, v in acc.items()}


def hits_from(prob, thr=None, nms=6):
    thr = HIT_THR if thr is None else thr
    from scipy.signal import find_peaks
    pk, _ = find_peaks(prob, height=thr, distance=nms)
    return pk


DEV_MATCHES = ("BD12_", "BD13_", "BD14_")  # DroneData dev matches (thresholds are chosen here); never in the scores
# more DroneData matches moved from the scores into training (their hits and two-drone poses), e.g. DRONE_TRAIN=BD26+BD27
TRAIN_DRONE = DEV_MATCHES + tuple(m + "_" for m in os.environ.get("DRONE_TRAIN", "").split("+") if m)
HIT_THR = 0.5
DEMO = ["BD15__Rally-39", "BD15__Rally-31", "BD17__Rally-1", "BD19__Rally-32", "BD21__Rally-9", "BD23__Rally-27"]


def eval_paths(full=False):
    """All DroneData rallies, or a fixed 60 (the six demo rallies + 54 others) for checks during training."""
    ps = [p for p in sorted(glob.glob(os.path.join(OBS, "drone", "*.npz"))) if not os.path.basename(p).startswith(EVAL_SKIP)]
    if full:
        return ps
    demo = [p for p in ps if os.path.basename(p)[:-4] in DEMO]
    rest = [p for p in ps if p not in demo]
    return demo + [rest[i] for i in np.random.default_rng(0).choice(len(rest), min(54, len(rest)), replace=False)]


EVAL_SKIP = TRAIN_DRONE
BODY = list(range(5, 17))  # COCO shoulders..ankles (the face is not scored)
ARMS = [7, 8, 9, 10]


def pose_err(J, f, uid):
    """3D pose against the two-drone triangulated skeletons (outputs/pose3d, scored matches only): each GT skeleton
    goes to the predicted player standing nearest it (< 0.6 m); errors are root-relative (hip centre removed), over
    the body joints and over elbows + wrists. Per-rally medians over joints seen in both views."""
    m_, r_ = uid.split("__") if "__" in uid else ("", uid)
    tp = os.path.join(ROOT, "outputs", "pose3d", m_, r_ + ".npz")
    if not m_ or not os.path.exists(tp):
        return {"pose_rel": None, "arm_rel": None, "pose_n": 0}
    d = np.load(tp)
    T = len(J)
    root = J[:, :, [11, 12]].mean(2)
    eb, ea = [], []
    for fr, G in zip(d["frames"], d["J"]):
        if not 0 <= fr < T or not np.isfinite(G[[11, 12]]).all():
            continue
        g0 = G[[11, 12]].mean(0)
        dist = np.where(f["present"][fr] > 0, np.linalg.norm(root[fr, :, :2] - g0[:2], axis=1), 1e9)
        q = int(np.argmin(dist))
        if dist[q] >= 0.6:
            continue
        e = np.linalg.norm((J[fr, q] - root[fr, q]) - (G - g0), axis=1)
        eb += [x for x in e[BODY] if np.isfinite(x)]
        ea += [x for x in e[ARMS] if np.isfinite(x)]
    r3 = lambda v: round(float(np.median(v)), 3) if v else None
    return {"pose_rel": r3(eb), "arm_rel": r3(ea), "pose_n": len(eb)}


def evaluate_one(model, p):
    """One DroneData rally: median player error (ankle midpoint vs top-view annotation), the network's own shuttle's
    3D error at the two-view GT times, labelled hits recovered within 3 frames."""
    from detection.dronedata import match_err
    gt = json.load(open(p[:-4] + "_gt.json"))
    f = load_feats(p)
    out = infer(model, f)
    T = len(f["C"])
    feet = out["joints"][:, :, [15, 16], :2].mean(2)
    pe = []
    for fr, P in gt["players"].items():
        fr = int(fr)
        if 0 <= fr < T:
            pr = feet[fr][f["present"][fr] > 0]
            pe += [x for x in match_err(np.array(P), pr) if x is not None]
    S = out["shuttle"]  # the network's own shuttle, one forward pass
    se = []
    for t, *X in gt["shuttle"]:
        k = int(np.floor(t))
        if 0 <= k < T - 1:
            x = S[k] + (t - k) * (S[k + 1] - S[k])
            se.append(np.linalg.norm(x - np.array(X)))
    hp = 1 - np.prod(1 - 1 / (1 + np.exp(-out["hit"])) * f["present"], axis=1)
    hits = hits_from(hp, nms=8)
    rec = float(np.mean([any(abs(h - l) <= 3 for h in hits) for l in gt["hits"]])) if gt["hits"] else np.nan
    r3 = lambda v: round(float(v), 3)
    pose = pose_err(out["joints"], f, os.path.basename(p)[:-4])
    return {**pose, "player": r3(np.median(pe)) if pe else None, "shuttle": r3(np.median(se)) if se else None,
            "shuttle_mean": r3(np.mean(se)) if se else None, "n_gt": len(se), "recall": round(rec, 2),
            "hits": len(hits), "labels": len(gt["hits"])}


def evaluate(model, verbose=False):
    res = []
    nan = lambda v: np.nan if v is None else v
    for p in eval_paths():
        e = evaluate_one(model, p)
        res.append((nan(e["player"]), nan(e["shuttle"]), e["recall"], e["hits"], e["labels"], nan(e["pose_rel"]), nan(e["arm_rel"])))
        if verbose:
            print(os.path.basename(p), "player %.3f shuttle %.3f recall %.2f hits %d/%d pose %.3f arm %.3f" % res[-1], flush=True)
    r = np.array(res, float)
    md = lambda c: round(float(np.nanmedian(r[:, c])), 3) if np.isfinite(r[:, c]).any() else None
    return {"rallies": len(r), "player_med": md(0), "shuttle_med": md(1),
            "hit_recall": round(float(np.nanmean(r[:, 2])), 3), "hits_per_label": round(float(r[:, 3].sum() / max(r[:, 4].sum(), 1)), 2),
            "pose_rel_med": md(5), "arm_rel_med": md(6), "pose_rallies": int(np.isfinite(r[:, 5]).sum())}


if __name__ == "__main__":
    if sys.argv[1:2] == ["train"]:
        torch.backends.cuda.matmul.allow_tf32 = True  # training runs with TF32 (eval does not)
        torch.backends.cudnn.allow_tf32 = True
        train()
    elif sys.argv[1:2] == ["eval"]:
        m = load_model()
        print(evaluate(m, verbose=True))
    else:
        sys.exit(__doc__)
