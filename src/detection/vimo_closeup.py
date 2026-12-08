"""VIMO (TRAM) bodies from the two close-up player cameras, for the paper teacher.

Each close-up camera is calibrated per frame from the triangulated players (src/detection/pcam_selfcal.py: fixed centre per
session, per-frame rotation + focal length, `ok` where the fit holds). For every player of the multi-camera tracks
(src/detection/mv_track.py: <view>_idx = that camera's pose detection of the player), the close-up's person box is cut from
its YOLOv8 keypoints, VIMO runs with the calibrated focal length (one run per stretch of similar zoom,
fb_vimo.per_camera_inference), and its joints are turned into court coordinates with that frame's rotation.
Frames without a calibration or without the player are left empty; the body fit falls back to the broadcast VIMO there.

Output outputs/cctv/vimo_<view>/<uid>.npz: frames (TV frame index t = 0..T-1), <slot> (T,24,3) court joints (NaN where
this close-up has no VIMO body), slots named as fb_vimo's VIMO_MV boxes (near players bottom0/1, far top0/1).
Run in .venv_vimo:  .venv_vimo/Scripts/python src/detection/vimo_closeup.py p1|p2 [uid ...]"""
import glob, os, shutil, sys, tempfile, time

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
pass  # paths set with ROOT
os.environ.setdefault("FB_SET", "cctv")
import fb_vimo as FV  # noqa: E402  (TRAM on sys.path, inference helpers)
from birdseye_v2.court import Camera, NET_Y  # noqa: E402
from birdseye_v2.players import load_pose  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

CLIPS = os.environ.get("VC_CLIPS", "D:/BirdsBench/cctv")
SYNC = {"p1": -7.5, "p2": -6.9}  # close-up frame k shows TV time k - SYNC (cctv_teach.PCAM_SYNC)
SIZE = (864, 486)
SLOTS = ("bottom0", "bottom1", "top0", "top1")


def cameras(view, uid):
    z = np.load(os.path.join(ROOT, "outputs", "cctv_" + view, "selfcal", uid + ".npz"))
    out = []
    for k in range(len(z["f"])):
        if not z["ok"][k]:
            out.append(None); continue
        R = Rotation.from_rotvec(z["rvec"][k]).as_matrix()
        out.append(Camera(float(z["f"][k]), cv2.Rodrigues(R)[0].ravel(), -R @ z["C"], SIZE, (0, 0)))
    return out


def fill_cams(cams, valid, max_gap=8):
    """a close-up frame where the player is seen but the calibration failed borrows the nearest calibrated frame
    within max_gap (VIMO needs unbroken runs; the rotation of that frame is used to place the body)"""
    ok = [k for k, c in enumerate(cams) if c is not None]
    out = list(cams)
    if not ok:
        return out
    okk = np.array(ok)
    for k in np.flatnonzero(valid):
        if out[k] is None:
            j = okk[np.argmin(np.abs(okk - k))]
            if abs(j - k) <= max_gap:
                out[k] = cams[j]
    return out


def boxes(view, uid, poses, Tk):
    """per slot: box (Tk,4), valid (Tk,) in close-up frames, from the multi-camera tracks' detection of this camera"""
    m = np.load(os.path.join(ROOT, "outputs", "cctv", "mv_track", uid + ".npz"))
    K, foot, idx = int(m["K"]), m["foot"], m[view + "_idx"]
    side = [np.nanmedian(foot[:, k, 1]) > NET_Y for k in range(K)]
    names = {k: ("top" if side[k] else "bottom") + str(sum(1 for j in range(k) if side[j] == side[k])) for k in range(K)}
    out = {s: {"box": np.zeros((Tk, 4), np.float32), "valid": np.zeros(Tk, bool)} for s in SLOTS}
    for f in range(len(idx)):
        k_ = int(round(f + SYNC[view]))
        if not 0 <= k_ < Tk:
            continue
        for k in range(K):
            j = int(idx[f, k])
            if j < 0 or j >= len(poses[k_]) or names[k] not in out:
                continue
            kp = poses[k_][j]; g = kp[kp[:, 2] > 0.3]
            if len(g) < 5:
                continue
            x1, y1 = g[:, :2].min(0); x2, y2 = g[:, :2].max(0); pad = 0.1 * max(x2 - x1, y2 - y1)
            out[names[k]]["box"][k_] = [x1 - pad, y1 - pad, x2 + pad, y2 + pad]; out[names[k]]["valid"][k_] = True
    return out, len(idx)


def main():
    view = sys.argv[1]
    os.chdir(FV.TRAM)
    from lib.models import get_hmr_vimo
    model = get_hmr_vimo(checkpoint=os.path.join(FV.TRAM, "data", "pretrain", "vimo_checkpoint.pth.tar"))
    device = next(model.parameters()).device
    vdir = os.path.join(CLIPS, "clips_" + view)
    uids = sys.argv[2:] or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(ROOT, "outputs", "cctv", "body_mvt2", "*.npz")))
    if os.environ.get("VC_SHARD"):  # "i/n": this worker takes every n-th rally
        i_, n_ = map(int, os.environ["VC_SHARD"].split("/")); uids = uids[i_::n_]
    od = os.path.join(ROOT, "outputs", "cctv", "vimo_" + view)
    os.makedirs(od, exist_ok=True)
    for uid in uids:
        dst = os.path.join(od, uid + ".npz")
        video = os.path.join(vdir, uid + ".mp4")
        sp = os.path.join(ROOT, "outputs", "cctv_" + view, "selfcal", uid + ".npz")
        pp = os.path.join(ROOT, "outputs", "cctv_" + view, "pose", uid + ".npz")
        if os.path.exists(dst) or not all(os.path.exists(p) for p in (video, sp, pp)):
            continue
        t0 = time.time()
        tmp = tempfile.mkdtemp(prefix="vimoc_")
        try:
            cap, files = cv2.VideoCapture(video), []
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                fn = os.path.join(tmp, f"{len(files):06d}.jpg"); cv2.imwrite(fn, im, [cv2.IMWRITE_JPEG_QUALITY, 95]); files.append(fn)
            Tk = len(files)
            cams = (cameras(view, uid) + [None] * Tk)[:Tk]
            pa = load_pose(pp)
            poses = [pa[k] if k < len(pa) else np.zeros((0, 17, 3), np.float32) for k in range(Tk)]
            sb, T = boxes(view, uid, poses, Tk)
            res = {"frames": np.arange(T)}
            for s in SLOTS:
                out = np.full((T, 24, 3), np.nan, np.float32)
                b, v = FV.fill_box_gaps(sb[s]["box"].copy(), sb[s]["valid"].copy())
                v = v & np.array([c is not None for c in fill_cams(cams, v)])
                if v.sum() >= 16:
                    r = FV.per_camera_inference(model, files, b, v, fill_cams(cams, v), step_rel=0.25, span_rel=1.0, move_m=5.0)
                    fc = fill_cams(cams, v)
                    if r is not None:
                        so = model.smpl.query({"pred_rotmat": r["pred_rotmat"].float().to(device),
                                               "pred_shape": r["pred_shape"].float().to(device)}, default_smpl=True)
                        j_cam = (so.joints[:, :24].float().cpu() + r["pred_trans"].float()).numpy()
                        for k_, j in zip(r["frame"].numpy().astype(int), j_cam):
                            f = int(round(k_ - SYNC[view]))
                            c = fc[k_]
                            if 0 <= f < T and c is not None:
                                out[f] = (c.R.T @ (j - c.tvec).T).T
                res[s] = out
            np.savez_compressed(dst, **res)
            print(f"{uid} {view} " + " ".join(f"{s} {np.isfinite(res[s][:, 0, 0]).mean():.2f}" for s in SLOTS)
                  + f" {time.time() - t0:.0f}s", flush=True)
        except Exception as e:
            print("FAILED", uid, repr(e), flush=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
