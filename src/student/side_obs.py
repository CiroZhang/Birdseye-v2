"""Side-camera detections as training targets for the student (Eq. 11, side view): for every CCTV rally, the fixed side
camera's YOLOv8 keypoints (outputs/cctv_side/pose_side) matched to the student's player slots, its racket boxes
(outputs/cctv_side/racket) and its shuttle track (outputs/cctv_side/refined), all as rays in the court frame, indexed
by TV frame (side frame = TV frame + the session's shift, src/detection/cctv_tri.py).

Slot matching: each side person's ground point (mid-ankle ray cut at ankle height) is matched to the slots' ground
positions from the broadcast input (rallynet.featurize root), Hungarian, within MATCH m.

Writes outputs/cctv_side/student_obs/<uid>.npz: Cs (3,), ks_dir (T,P,17,3), ks_conf (T,P,17), rs_dir (T,R,3),
rs_size (T,R), rs_conf (T,R), ss_dir (T,3), ss_vis (T,)
usage: python src/student/side_obs.py [uid ...]   (default: every CCTV rally in outputs/rally_obs/cctv)"""
import glob, os, sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
sys.path.insert(0, ROOT)
import cctv_tri as CT  # noqa: E402
from birdseye_v2 import rallynet as RN  # noqa: E402
from birdseye_v2.players import foot_point  # noqa: E402
from birdseye_v2.rally_obs import MAX_R  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "cctv_side", "student_obs")
MATCH = float(os.environ.get("SO_MATCH", "1.0"))  # m
MIN_KP = 0.3


def split(path, key):
    d = np.load(path)
    return np.split(d[key], np.cumsum(d["counts"])[:-1])


def build(uid):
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


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    uids = sys.argv[1:] or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(ROOT, "outputs", "rally_obs", "cctv", "*.npz")))
    sh = os.environ.get("SO_SHARD")  # i/n
    if sh:
        i, n_ = map(int, sh.split("/")); uids = uids[i::n_]
    tot = 0
    for u in uids:
        if os.path.exists(os.path.join(OUT, u + ".npz")) and not os.environ.get("SO_FORCE"):
            continue
        try:
            o, n = build(u)
        except Exception as e:
            print(u, "FAILED", e, flush=True); continue
        np.savez_compressed(os.path.join(OUT, u + ".npz"), **o)
        tot += n
        print(u, "matched person-frames", n, flush=True)
    print("done", len(uids), "rallies, matched", tot)
