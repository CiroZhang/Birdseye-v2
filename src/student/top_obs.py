"""Top-drone detections as LABEL-FREE training targets for the student's self-fine-tune on DroneData (Eq. 11 in the
second view, the same role the side camera plays on CCTV): for every DroneData training rally, the top drone's YOLOv8
keypoints (outputs/pose_top) matched to the student's player slots, its racket boxes (outputs/racket_top) and its
shuttle track (outputs/gt/<m>/<r>.json top_track, TrackNet), all as rays in the court frame, indexed by back frame
(top frame = back frame - sync offset). No triangulation, no annotated hits.

Slot matching: each top person's ground point (mid-hip ray cut at hip height) vs the slots' ground positions from the
back-view input (rallynet.featurize root), Hungarian, within MATCH m. Top-view keypoints often swap left/right, so the
loss takes the better of the two labelings (ks_flip=1).

Writes outputs/drone_top/student_obs/<uid>.npz with src/student/side_obs.py's keys + ks_flip (T,).
usage: python src/student/top_obs.py [uid ...]   (default: DroneData rallies of TO_MATCHES, BD26+BD27+BD28+BD29+BD30)"""
import glob, json, os, sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
sys.path.insert(0, ROOT)
from birdseye_v2 import rallynet as RN  # noqa: E402
from birdseye_v2.court import Camera  # noqa: E402
from birdseye_v2.rally_obs import MAX_R  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "drone_top", "student_obs")
MATCH = float(os.environ.get("TO_MATCH", "1.0"))  # m
MIN_KP = 0.3


def ground_top(cam, kp):
    h = kp[[11, 12]]
    h = h[h[:, 2] > MIN_KP]
    if not len(h):
        return None
    return cam.pixel_to_ground(h[:, :2].mean(0)[None], z=0.95)[0][:2]


def build(uid):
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


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    ms = tuple(x + "__" for x in os.environ.get("TO_MATCHES", "BD26+BD27+BD28+BD29+BD30").split("+"))
    uids = sys.argv[1:] or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(ROOT, "outputs", "rally_obs", "drone", "*.npz"))
                                  if os.path.basename(p).startswith(ms))
    tot = 0
    for u in uids:
        if os.path.exists(os.path.join(OUT, u + ".npz")) and not os.environ.get("TO_FORCE"):
            continue
        try:
            o, n = build(u)
        except Exception as e:
            print(u, "FAILED", e, flush=True); continue
        np.savez_compressed(os.path.join(OUT, u + ".npz"), **o)
        tot += n
        print(u, "matched person-frames", n, "shuttle", int(o["ss_vis"].sum()), "of", len(o["ss_vis"]), flush=True)
    print("done", len(uids), "rallies, matched", tot)
