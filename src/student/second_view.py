"""A second camera's detections as training targets for the student (Eq. 11, second view): the second camera's YOLOv8
keypoints matched to the student's player slots, its racket boxes and its shuttle track, all as rays in the court
frame, indexed by the broadcast (input) frame. No triangulation.

side  CCTV: the fixed side camera (outputs/cctv_side/{pose_side,racket,refined}), side frame = TV frame + the
      session's shift (src/teacher/triangulation.py). Slot matching: each side person's ground point (mid-ankle ray
      cut at ankle height) vs the slots' ground positions from the broadcast input (rallyphys.featurize root),
      Hungarian, within MATCH m.
top   DroneData, LABEL-FREE (the self-fine-tune's second view, the role the side camera plays on CCTV): the top drone
      (outputs/pose_top, outputs/racket_top, outputs/gt/<m>/<r>.json top_track), top frame = back frame - sync offset;
      no annotated hits. Slot matching by the mid-hip ray cut at hip height; top-view keypoints often swap
      left/right, so the loss takes the better of the two labelings (ks_flip=1).

Output keys: Cs (3,), ks_dir (T,P,17,3), ks_conf (T,P,17), rs_dir (T,R,3), rs_size (T,R), rs_conf (T,R), ss_dir (T,3),
ss_vis (T,); top also ks_flip (T,).

usage: python src/student/second_view.py side [uid ...]   (default: every rally in outputs/rally_obs/cctv; env SO_SHARD=i/n)
         -> outputs/cctv_side/student_obs/<uid>.npz
       python src/student/second_view.py top [uid ...]    (default: DroneData rallies of MATCHES, BD26+BD27+BD28+BD29+BD30)
         -> outputs/drone_top/student_obs/<uid>.npz
"""
import glob, json, os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


import teacher.triangulation as CT  # noqa: E402
import student.rallyphys as RN  # noqa: E402
from detection.people import foot_point  # noqa: E402
from student.rays import MAX_R  # noqa: E402
from detection.court import Camera  # noqa: E402

MATCH = 1.0  # m
MIN_KP = 0.3


# ---- CCTV side camera ---------------------------------------------------------------------------------
SIDE_OUT = os.path.join(ROOT, "outputs", "cctv_side", "student_obs")


def split(path, key):
    d = np.load(path)
    return np.split(d[key], np.cumsum(d["counts"])[:-1])


def build_side(uid):
    f = RN.featurize(dict(np.load(os.path.join(ROOT, "outputs", "rally_obs", "cctv", uid + ".npz"))))
    T, P = len(f["C"]), RN.P
    o = {"Cs": np.zeros(3, np.float32), "ks_dir": np.zeros((T, P, 17, 3), np.float32),
         "ks_conf": np.zeros((T, P, 17), np.float32), "rs_dir": np.zeros((T, MAX_R, 3), np.float32),
         "rs_size": np.zeros((T, MAX_R), np.float32), "rs_conf": np.zeros((T, MAX_R), np.float32),
         "ss_dir": np.zeros((T, 3), np.float32), "ss_vis": np.zeros(T, np.float32)}
    sc = CT.side_camera(uid)
    if sc is None:
        return o, 0
    cam, sh = sc
    o["Cs"] = np.asarray(cam.center, np.float32).ravel()
    pp = os.path.join(ROOT, "outputs", "cctv_side", "pose_side", uid + ".npz")
    rp = os.path.join(ROOT, "outputs", "cctv_side", "racket", uid + ".npz")
    poses = split(pp, "kp") if os.path.exists(pp) else []
    boxes = split(rp, "boxes") if os.path.exists(rp) else []
    n = 0
    for k in range(T):
        s = k + sh
        if 0 <= s < len(poses) and len(poses[s]):
            people = [kp for kp in poses[s] if (kp[:, 2] > MIN_KP).sum() >= 5]
            g = [foot_point(cam, kp) for kp in people]
            ok = [i for i, x in enumerate(g) if x is not None]
            slots = [q for q in range(P) if f["present"][k, q] > 0]
            if ok and slots:
                D = np.array([[np.linalg.norm(g[i] - f["root"][k, q]) for q in slots] for i in ok])
                for a, b in zip(*linear_sum_assignment(D)):
                    if D[a, b] > MATCH:
                        continue
                    kp, q = people[ok[a]], slots[b]
                    m = kp[:, 2] > MIN_KP
                    o["ks_dir"][k, q, m] = cam.rays(kp[m, :2].astype(float))[1]
                    o["ks_conf"][k, q, m] = kp[m, 2]
                    n += 1
        if 0 <= s < len(boxes) and len(boxes[s]):
            b = boxes[s][np.argsort(-boxes[s][:, 4])][:MAX_R]
            _, dc = cam.rays((b[:, :2] + b[:, 2:4]) / 2)
            _, d0 = cam.rays(b[:, :2]); _, d1 = cam.rays(b[:, 2:4])
            o["rs_dir"][k, :len(b)] = dc
            o["rs_size"][k, :len(b)] = np.arccos(np.clip((d0 * d1).sum(1), -1, 1))
            o["rs_conf"][k, :len(b)] = b[:, 4]
    trk = CT.track(os.path.join(ROOT, "outputs", "cctv_side", "refined", uid + ".json"))
    ks = [k for k in range(T) if k + sh in trk]
    if ks:
        o["ss_dir"][ks] = cam.rays(np.array([trk[k + sh] for k in ks]))[1]
        o["ss_vis"][ks] = 1.0
    return o, n


def run_side(uids):
    os.makedirs(SIDE_OUT, exist_ok=True)
    uids = uids or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(ROOT, "outputs", "rally_obs", "cctv", "*.npz")))
    sh = os.environ.get("SO_SHARD")  # i/n
    if sh:
        i, n_ = map(int, sh.split("/")); uids = uids[i::n_]
    tot = 0
    for u in uids:
        if os.path.exists(os.path.join(SIDE_OUT, u + ".npz")):
            continue
        try:
            o, n = build_side(u)
        except Exception as e:
            print(u, "FAILED", e, flush=True); continue
        np.savez_compressed(os.path.join(SIDE_OUT, u + ".npz"), **o)
        tot += n
        print(u, "matched person-frames", n, flush=True)
    print("done", len(uids), "rallies, matched", tot)


# ---- DroneData top drone (label-free) -----------------------------------------------------------------
TOP_OUT = os.path.join(ROOT, "outputs", "drone_top", "student_obs")
MATCHES = ("BD26", "BD27", "BD28", "BD29", "BD30")  # the DroneData training matches (DRONE_TRAIN of the label-free fine-tune)


def ground_top(cam, kp):
    h = kp[[11, 12]]
    h = h[h[:, 2] > MIN_KP]
    if not len(h):
        return None
    return cam.pixel_to_ground(h[:, :2].mean(0)[None], z=0.95)[0][:2]


def build_top(uid):
    m, r = uid.split("__")
    f = RN.featurize(dict(np.load(os.path.join(ROOT, "outputs", "rally_obs", "drone", uid + ".npz"))))
    T, P = len(f["C"]), RN.P
    o = {"Cs": np.zeros(3, np.float32), "ks_dir": np.zeros((T, P, 17, 3), np.float32),
         "ks_conf": np.zeros((T, P, 17), np.float32), "rs_dir": np.zeros((T, MAX_R, 3), np.float32),
         "rs_size": np.zeros((T, MAX_R), np.float32), "rs_conf": np.zeros((T, MAX_R), np.float32),
         "ss_dir": np.zeros((T, 3), np.float32), "ss_vis": np.zeros(T, np.float32), "ks_flip": np.ones(T, np.float32)}
    g = json.load(open(os.path.join(ROOT, "outputs", "gt", m, r + ".json")))
    cp = os.path.join(ROOT, "outputs", "calib_bc", m, r + ".json")
    if not (g.get("sync") and os.path.exists(cp)):
        return o, 0
    cal = json.load(open(cp))
    if not cal.get("top"):
        return o, 0
    cam, off = Camera.from_dict(cal["top"]), g["sync"]["offset"]
    o["Cs"] = np.asarray(cam.center, np.float32).ravel()
    pp, rp = os.path.join(ROOT, "outputs", "pose_top", m, r + ".npz"), os.path.join(ROOT, "outputs", "racket_top", m, r + ".npz")
    poses = []
    if os.path.exists(pp):
        d = np.load(pp)
        poses = np.split(d["kp"], np.cumsum(d["counts"])[:-1])
    boxes = {}
    if os.path.exists(rp):
        d = np.load(rp)
        boxes = dict(zip(d["frames"].tolist(), np.split(d["boxes"], np.cumsum(d["counts"])[:-1])))
    n = 0
    for k in range(T):
        s = int(round(k - off))
        if 0 <= s < len(poses) and len(poses[s]):
            people = [kp for kp in poses[s] if (kp[:, 2] > MIN_KP).sum() >= 5]
            gp = [ground_top(cam, kp) for kp in people]
            ok = [i for i, x in enumerate(gp) if x is not None]
            slots = [q for q in range(P) if f["present"][k, q] > 0]
            if ok and slots:
                D = np.array([[np.linalg.norm(gp[i] - f["root"][k, q]) for q in slots] for i in ok])
                for a, b in zip(*linear_sum_assignment(D)):
                    if D[a, b] > MATCH:
                        continue
                    kp, q = people[ok[a]], slots[b]
                    mk = kp[:, 2] > MIN_KP
                    o["ks_dir"][k, q, mk] = cam.rays(kp[mk, :2].astype(float))[1]
                    o["ks_conf"][k, q, mk] = kp[mk, 2]
                    n += 1
        bx = boxes.get(s)
        if bx is not None and len(bx):
            b = bx[np.argsort(-bx[:, 4])][:MAX_R]
            _, dc = cam.rays((b[:, :2] + b[:, 2:4]) / 2)
            _, d0 = cam.rays(b[:, :2]); _, d1 = cam.rays(b[:, 2:4])
            o["rs_dir"][k, :len(b)] = dc
            o["rs_size"][k, :len(b)] = np.arccos(np.clip((d0 * d1).sum(1), -1, 1))
            o["rs_conf"][k, :len(b)] = b[:, 4]
    tt = g.get("top_track") or {}
    if tt.get("frames"):
        px = np.array(tt["px"], float).reshape(-1, 2)
        for ft, uv in zip(tt["frames"], px):
            k = int(round(ft + off))
            if 0 <= k < T and np.isfinite(uv).all():
                o["ss_dir"][k] = cam.rays(uv[None])[1][0]
                o["ss_vis"][k] = 1.0
    return o, n


def run_top(uids):
    os.makedirs(TOP_OUT, exist_ok=True)
    ms = tuple(x + "__" for x in MATCHES)
    uids = uids or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(ROOT, "outputs", "rally_obs", "drone", "*.npz"))
                                  if os.path.basename(p).startswith(ms))
    tot = 0
    for u in uids:
        if os.path.exists(os.path.join(TOP_OUT, u + ".npz")):
            continue
        try:
            o, n = build_top(u)
        except Exception as e:
            print(u, "FAILED", e, flush=True); continue
        np.savez_compressed(os.path.join(TOP_OUT, u + ".npz"), **o)
        tot += n
        print(u, "matched person-frames", n, "shuttle", int(o["ss_vis"].sum()), "of", len(o["ss_vis"]), flush=True)
    print("done", len(uids), "rallies, matched", tot)


if __name__ == "__main__":
    if sys.argv[1:2] == ["side"]:
        run_side(sys.argv[2:])
    elif sys.argv[1:2] == ["top"]:
        run_top(sys.argv[2:])
    else:
        sys.exit(__doc__)
