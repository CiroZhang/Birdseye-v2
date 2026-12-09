"""Court calibration: broadcast clips (BirdsCourt + court-line fallback), DroneData drones, CCTV side camera.

broadcast  BirdsCourt (github.com/CiroZhang/BirdsCourt) on broadcast clips; replaces an older line-model search, which
           often snapped to the wrong painted lines. FB_SET=bench|train|bfmd|cctv (the clip set, as broadcast.py).
             1. prep     per clip, the median of up to 15 court-view frames (players vanish) -> <OUT>/court_img/<uid>.jpg
             2. detect   BirdsCourt's 22 court-line points per image, run in WSL (/root/bc_venv, Linux MonoTrack binary,
                         src/detection/birdscourt_wsl.py) -> <OUT>/court_pts/<uid>.json
             2b. retry   clips whose median image failed: RETRY_N single frames, median of the solved frames' points
             3. fit      pinhole camera (f, R, t; principal point at the centre) to the 22 points by least squares
                         -> <OUT>/calib_bc/<uid>.json  {cam, stats: {valid, rms_px, n_pts, ...}}
             4. courtfit clips BirdsCourt could not calibrate (side / net-post / corner views): the view-agnostic
                         line-model fit (court_lines) on the median image, else on single frames (best one;
                         stats.moving if they disagree) -> calib_bc/<uid>.json with source "courtfit"
dronedata  BirdsCourt on DroneData's BACK camera (the pipeline's only input view). The courts are marked with yellow
           tape; BirdsCourt expects white paint, so the median back frame (720p) has every yellow-tape pixel painted
           white. 22 points -> pinhole + 2-term radial fit -> scaled to the 4K video. -> outputs/calib_bc/<m>/<r>.json
           {"back": BirdsCourt camera, "top": the existing top camera (ground truth only), "stats": fit + agreement
           with the existing back calibration}; if BirdsCourt fails, "back" = the existing one and stats.fallback = true.
dronedata_lines  top + back drone cameras for every downloaded rally by fitting the court line model to the yellow
           line mask; each rally starts from the previous rally of the match (drones hover), the first from the
           BD12/Rally-1 reference -> outputs/calib/<match>/<rally>.json {top, back, *_stats} + <rally>_{top,back}.jpg
side       a CCTV session's fixed side camera: median of side-view frames sampled across the session's rallies (cut
           by src/ingest/cctv_rallies.py), court-line fit -> outputs/cctv/side_cam_<session>.json {cam, stats}
           + side_fit_<session>.jpg (overlay to check by eye) + side_median_<session>.jpg

usage: python src/detection/calibrate.py broadcast prep|detect|retry|fit|courtfit|all [uid ... | @uids.txt]   (env FB_SET)
       python src/detection/calibrate.py dronedata [BD15 ...]          (no match = every match in outputs/gt)
       python src/detection/calibrate.py dronedata_lines [BD12 ...]    (no match = every downloaded match)
       python src/detection/calibrate.py side <session>
"""
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]
from detection.court import (Camera, court_line_points, draw_court, fit_to_mask, init_from_corners,  # noqa: E402
                             median_frame, yellow_mask)


# ---- broadcast clips: BirdsCourt points -> pinhole camera, court-line fallback --------------
# FB_SET is read at import so that ProcessPoolExecutor workers (which re-import this module) see the same set.
FB_SET = os.environ.get("FB_SET", "bench")
_FB_CLIPS = {"bench": ("fbbench", "hf_video_clips_qa"), "train": ("fb20k", "clips"),
             "bfmd": ("bfmd", "clips"), "cctv": ("cctv", "clips")}  # bfmd: BFMD singles rally clips; cctv: src/ingest/cctv_rallies.py TV views
_FB_OUT = {"bench": "fb", "train": "fb20k", "bfmd": "bfmd", "cctv": "cctv"}
CLIPS = os.path.join(ROOT, "data", *_FB_CLIPS[FB_SET]) if FB_SET in _FB_CLIPS else None  # only the broadcast subcommand uses these
OUT = os.path.join(ROOT, "outputs", _FB_OUT[FB_SET]) if FB_SET in _FB_OUT else None
W, L, NET_Y, SS, LS, SIN = 6.1, 13.4, 6.7, 1.98, 0.76, 0.46
POINTS_3D = {  # BirdsCourt's names (its camera_calibration.COURT_POINTS_3D); same court frame as ours
    "P1_TL": (0, L), "P2_BL": (0, 0), "P3_BR": (W, 0), "P4_TR": (W, L),
    "P5_singlesTL": (SIN, L), "P6_singlesBL": (SIN, 0), "P7_singlesBR": (W - SIN, 0), "P8_singlesTR": (W - SIN, L),
    "P9_serviceFarL": (0, NET_Y + SS), "P10_serviceFarR": (W, NET_Y + SS),
    "P11_serviceNearL": (0, NET_Y - SS), "P12_serviceNearR": (W, NET_Y - SS),
    "P13_serviceFarCenter": (W / 2, NET_Y + SS), "P14_serviceNearCenter": (W / 2, NET_Y - SS),
    "P15_netL": (0, NET_Y), "P16_netR": (W, NET_Y),
    "P17_singlesFarL": (0, L - LS), "P18_singlesFarR": (W, L - LS),  # long service line for doubles (see BirdsCourt)
    "P19_singlesNearL": (0, LS), "P20_singlesNearR": (W, LS),
    "P21_baseFarCenter": (W / 2, L), "P22_baseNearCenter": (W / 2, 0),
}
MAX_RMS = 5.0  # px at 720p (4.0 rejected good red-court back views at 4.1-4.3)
DETECT_WORKERS = 4


def wsl_path(p):
    p = os.path.abspath(p).replace("\\", "/")
    return "/mnt/" + p[0].lower() + p[2:]


def frames(path):
    cap, i = cv2.VideoCapture(path), 0
    while True:
        ok, im = cap.read()
        if not ok:
            return
        yield i, im
        i += 1


def prep(uid):
    dst = os.path.join(OUT, "court_img", uid + ".jpg")
    if os.path.exists(dst):
        return
    path = os.path.join(CLIPS, uid + ".mp4")
    green = np.array([cv2.inRange(cv2.cvtColor(cv2.resize(im, (320, 180)), cv2.COLOR_BGR2HSV),
                                  (35, 60, 60), (95, 255, 255)).mean() / 255 for _, im in frames(path)])
    if not len(green):
        return
    good = np.where(green >= 0.85 * green.max())[0]
    sel = set(good[np.linspace(0, len(good) - 1, min(15, len(good))).astype(int)].tolist())
    med = np.median(np.stack([im for i, im in frames(path) if i in sel]), 0).astype(np.uint8)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cv2.imwrite(dst, med, [cv2.IMWRITE_JPEG_QUALITY, 95])


def detect_images(imgs, out_dir):
    imgs = [p for p in imgs if os.path.exists(p) and not os.path.exists(os.path.join(out_dir, os.path.basename(p)[:-4] + ".json"))]
    if not imgs:
        return
    procs = []
    for k in range(DETECT_WORKERS):  # one WSL process per slice (MonoTrack + scorer are single-image, CPU)
        lst = os.path.join(os.path.dirname(imgs[0]), f"_todo{k}.txt")
        open(lst, "w", newline="\n").write("\n".join(wsl_path(p) for p in imgs[k::DETECT_WORKERS]) + "\n")
        procs.append(subprocess.Popen(["wsl", "-u", "root", "--", "/root/bc_venv/bin/python",
                                       wsl_path(os.path.join(ROOT, "src", "detection", "birdscourt_wsl.py")),
                                       wsl_path(lst), wsl_path(out_dir)]))
    for pr in procs:
        pr.wait()


def detect(uids):
    detect_images([os.path.join(OUT, "court_img", u + ".jpg") for u in uids], os.path.join(OUT, "court_pts"))


RETRY_N = 10


def retry_prep(uid):
    """Failed median image (usually close-ups/replays mixed in): RETRY_N single frames spread over the clip."""
    path = os.path.join(CLIPS, uid + ".mp4")
    n = int(cv2.VideoCapture(path).get(cv2.CAP_PROP_FRAME_COUNT))
    want = set(np.linspace(0, max(n - 1, 0), RETRY_N + 2)[1:-1].astype(int).tolist())
    d = os.path.join(OUT, "court_img_retry")
    os.makedirs(d, exist_ok=True)
    for i, im in frames(path):
        if i in want:
            cv2.imwrite(os.path.join(d, f"{uid}_{i:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])


LR_PAIRS = (("P1_TL", "P4_TR"), ("P2_BL", "P3_BR"), ("P5_singlesTL", "P8_singlesTR"), ("P6_singlesBL", "P7_singlesBR"),
            ("P9_serviceFarL", "P10_serviceFarR"), ("P11_serviceNearL", "P12_serviceNearR"), ("P15_netL", "P16_netR"),
            ("P17_singlesFarL", "P18_singlesFarR"), ("P19_singlesNearL", "P20_singlesNearR"))


def unswap(pts):
    """BirdsCourt sometimes returns the court mirrored left/right (the court is symmetric, so the lines still
    match). Seen from behind the near baseline, the far-left corner is always left of the far-right one."""
    if "P1_TL" in pts and "P4_TR" in pts and pts["P1_TL"][0] > pts["P4_TR"][0]:
        sw = {n: n for n in pts}
        for a, b in LR_PAIRS:
            sw[a], sw[b] = b, a
        return {sw[n]: v for n, v in pts.items()}, True
    return pts, False


def retry_merge(uid):
    """Median of each court point over the single frames BirdsCourt solved -> court_pts/<uid>.json."""
    found, srcs = [], []
    for p in sorted(glob.glob(os.path.join(OUT, "court_pts_retry", uid + "_*.json"))):
        d = json.load(open(p))
        if "error" not in d and all(c in d for c in ("P1_TL", "P2_BL", "P3_BR", "P4_TR")):
            found.append(unswap(d)[0]); srcs.append(os.path.join(OUT, "court_img_retry", os.path.basename(p)[:-5] + ".jpg"))
    dst = os.path.join(OUT, "court_pts", uid + ".json")
    if not found:
        json.dump({"error": f"retry: no court in {RETRY_N} single frames"}, open(dst, "w"))
        return
    # frames from another camera shot that still "solve" are outliers: keep those near the corner median
    C = np.array([[f[c] for c in ("P1_TL", "P2_BL", "P3_BR", "P4_TR")] for f in found])
    ok = np.abs(C - np.median(C, 0)).max((1, 2)) < 25
    if ok.sum() < 2:  # no agreement: no single camera view dominates
        json.dump({"error": f"retry: {len(found)} frames solved but disagree"}, open(dst, "w"))
        return
    keep = [f for f, k in zip(found, ok) if k]
    used = [s for s, k in zip(srcs, ok) if k]
    pts = {k: np.median([f[k] for f in keep if k in f], 0).tolist() for k in POINTS_3D if any(k in f for f in keep)}
    pts["_retry"] = {"frames_solved": len(found), "frames_used": len(keep), "frames_tried": RETRY_N}
    json.dump(pts, open(dst, "w"))
    # the merged points are drawn on a frame that solved (the failed median image is kept beside it)
    img = os.path.join(OUT, "court_img", uid + ".jpg")
    if os.path.exists(img) and not os.path.exists(os.path.join(OUT, "court_img", uid + ".median_failed.jpg")):
        os.replace(img, os.path.join(OUT, "court_img", uid + ".median_failed.jpg"))
    cv2.imwrite(img, cv2.imread(used[len(used) // 2]))


def retry(uids):
    failed = [u for u in uids if os.path.exists(os.path.join(OUT, "court_pts", u + ".json"))
              and "error" in json.load(open(os.path.join(OUT, "court_pts", u + ".json")))
              and "retry" not in json.load(open(os.path.join(OUT, "court_pts", u + ".json")))["error"]]
    if not failed:
        return
    print(f"retry {len(failed)} failed clips with single frames", flush=True)
    for u in failed:
        os.rename(os.path.join(OUT, "court_pts", u + ".json"), os.path.join(OUT, "court_pts", u + ".median_failed.json"))
    with ProcessPoolExecutor(6) as ex:
        list(ex.map(retry_prep, failed))
    detect_images(sorted(glob.glob(os.path.join(OUT, "court_img_retry", "*.jpg"))), os.path.join(OUT, "court_pts_retry"))
    for u in failed:
        retry_merge(u)


def fit_camera(pts, size, fit_dist=False):
    """fit_dist: also 2 radial distortion terms (drone lenses), refined after the pinhole fit."""
    pts, swapped = unswap(pts)
    names = [n for n in POINTS_3D if n in pts]
    X = np.array([[*POINTS_3D[n], 0.0] for n in names])
    uv = np.array([pts[n] for n in names], float)
    corners = [pts.get(n) for n in ("P2_BL", "P3_BR", "P4_TR", "P1_TL")]
    if any(c is None for c in corners) or len(names) < 8:
        return None, {"valid": False, "n_pts": len(names), "reason": "missing corners"}
    best = None
    for f0 in (900, 1300, 1800, 2500, 3500):  # multi-start over focal length
        c0 = init_from_corners([tuple(corners[i]) for i in range(4)], size, float(f0))
        if not np.all(np.isfinite(np.r_[c0.f, c0.rvec, c0.tvec])):  # degenerate corner quad at this focal start
            continue

        def res(p):
            return Camera(p[0], p[1:4], p[4:7], size).project(X).ravel() - uv.ravel()
        r = least_squares(res, np.r_[c0.f, c0.rvec, c0.tvec], loss="soft_l1", f_scale=3.0)
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return None, {"valid": False, "n_pts": len(names), "reason": "degenerate corners"}
    cam = Camera(best.x[0], best.x[1:4], best.x[4:7], size)
    if fit_dist:
        def res_d(p):
            return Camera(p[0], p[1:4], p[4:7], size, p[7:9]).project(X).ravel() - uv.ravel()
        r = least_squares(res_d, np.r_[best.x, 0.0, 0.0], loss="soft_l1", f_scale=3.0)
        cam = Camera(r.x[0], r.x[1:4], r.x[4:7], size, r.x[7:9])
    e = np.linalg.norm(cam.project(X) - uv, axis=1)
    rms = float(np.sqrt(np.mean(e ** 2))) * 720.0 / size[1]
    c = cam.center
    sane = 300 < cam.f < 8000 and c[2] > 0.8 and c[1] < 0  # above the floor (low corner cameras sit ~1 m up), behind the near baseline
    return cam, {"valid": bool(rms < MAX_RMS and sane), "lr_swapped": swapped, "rms_px": round(rms, 2), "max_px": round(float(e.max()), 1),
                 "n_pts": len(names), "f": round(cam.f, 1), "center": [round(float(x), 2) for x in c]}


def fit(uid):
    p = os.path.join(OUT, "court_pts", uid + ".json")
    img = os.path.join(OUT, "court_img", uid + ".jpg")
    if not os.path.exists(p) or not os.path.exists(img):
        return uid, None
    pts = json.load(open(p))
    im = cv2.imread(img)
    size = (im.shape[1], im.shape[0])
    if "error" in pts:
        st, cam = {"valid": False, "reason": pts["error"][:200]}, None
    else:
        cam, st = fit_camera(pts, size)
        if "_retry" in pts:
            st["retry"] = pts["_retry"]
    os.makedirs(os.path.join(OUT, "calib_bc"), exist_ok=True)
    json.dump({"cam": cam.to_dict() if cam else None, "stats": st, "source": "BirdsCourt"},
              open(os.path.join(OUT, "calib_bc", uid + ".json"), "w"), indent=1)
    if cam is not None:
        ov = draw_court(im, cam, thick=1)
        for n, (x, y) in ((n, v) for n, v in pts.items() if n in POINTS_3D):
            cv2.circle(ov, (int(x), int(y)), 4, (0, 255, 0), 1)
        cv2.imwrite(os.path.join(OUT, "calib_bc", uid + ".jpg"), ov)
    return uid, st


CF_FRAMES = 12  # single frames tried when the median image does not calibrate


def courtfit(uid):
    """View-agnostic fallback for a clip without a valid BirdsCourt camera."""
    import detection.court_lines as CF
    dst = os.path.join(OUT, "calib_bc", uid + ".json")
    old = json.load(open(dst)) if os.path.exists(dst) else {"stats": {}}
    if old.get("stats", {}).get("valid"):
        return uid, None
    img = os.path.join(OUT, "court_img", uid + ".jpg")
    tried, sols = [], []
    if os.path.exists(img):
        im = cv2.imread(img)
        cam, st = CF.calibrate(im)
        tried.append(("median", st))
        if cam is not None:
            sols.append((st["score"], "median", cam, st, im))
    if not sols:  # moving camera (smeared median) or a median spoilt by ghosts: single frames
        cap = cv2.VideoCapture(os.path.join(CLIPS, uid + ".mp4"))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in np.linspace(0, max(n - 2, 0), CF_FRAMES).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, im = cap.read()
            if not ok:
                continue
            cam, st = CF.calibrate(im)
            if cam is not None:
                sols.append((st["score"], int(i), cam, st, im))
    birdscourt = {k: old.get("stats", {}).get(k) for k in ("valid", "reason", "rms_px", "center")}
    if not sols:
        st = {"valid": False, "reason": "courtfit: " + (tried[0][1].get("reason", "") if tried else "no image"), "birdscourt": birdscourt}
        json.dump({"cam": None, "stats": st, "source": "courtfit"}, open(dst, "w"), indent=1)
        return uid, st
    sc, frame, cam, st, im = max(sols, key=lambda x: x[0])
    centres = np.array([c.center for _, _, c, _, _ in sols])
    st = {**st, "valid": True, "frame": frame, "n_frames_solved": len(sols),
          "moving": bool(len(sols) > 1 and np.linalg.norm(centres - centres.mean(0), axis=1).max() > 1.0),
          "birdscourt": birdscourt}
    json.dump({"cam": cam.to_dict(), "stats": st, "source": "courtfit"}, open(dst, "w"), indent=1)
    cv2.imwrite(os.path.join(OUT, "calib_bc", uid + ".jpg"), draw_court(im, cam, thick=1))
    return uid, st


def calibrate_broadcast(argv):
    """argv: prep|detect|retry|fit|courtfit|all [uid ... | @uids.txt]"""
    _FB_CLIPS[FB_SET], _FB_OUT[FB_SET]  # unknown FB_SET: KeyError, as before
    step, uids = argv[0], argv[1:]
    if uids and uids[0].startswith("@"):
        uids = [l.strip() for l in open(uids[0][1:]) if l.strip()]
    uids = uids or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CLIPS, "*.mp4")))
    if step in ("prep", "all"):
        with ProcessPoolExecutor(6) as ex:  # streamed: ~15 full-res frames per worker
            list(ex.map(prep, uids, chunksize=4))
    if step in ("detect", "all"):
        detect(uids)
    if step in ("retry", "all"):
        retry(uids)
    if step in ("fit", "all"):
        with ProcessPoolExecutor(8) as ex:
            res = [r for r in ex.map(fit, uids) if r[1] is not None]
        ok = [s for _, s in res if s.get("valid")]
        print(f"fit {len(res)} clips, valid {len(ok)} ({100 * len(ok) / max(len(res), 1):.0f}%), "
              f"median rms {np.median([s['rms_px'] for s in ok]) if ok else float('nan'):.2f} px")
    if step in ("courtfit", "all"):
        with ProcessPoolExecutor(8) as ex:
            res = [r for r in ex.map(courtfit, uids) if r[1] is not None]
        ok = [s for _, s in res if s.get("valid")]
        views = {v: sum(s.get("view") == v for s in ok) for v in ("end", "side")}
        print(f"courtfit {len(res)} clips without a BirdsCourt camera: solved {len(ok)} {views}, "
              f"moving {sum(s.get('moving', False) for s in ok)}")


# ---- DroneData back camera with BirdsCourt (yellow tape painted white) ----------------------
BC_OUT = os.path.join(ROOT, "outputs", "calib_bc")
BC_IMG = os.path.join(BC_OUT, "_img")
BC_PTS = os.path.join(BC_OUT, "_pts")


def prep_dronedata(mr):
    m, r = mr
    dst = os.path.join(BC_IMG, f"{m}_{r}.jpg")
    if os.path.exists(dst):
        return
    med = cv2.resize(median_frame(os.path.join(ROOT, "data", "videos", m, r, "(1).mp4")), (1280, 720), interpolation=cv2.INTER_AREA)
    tape = cv2.inRange(cv2.cvtColor(med, cv2.COLOR_BGR2HSV), (18, 60, 120), (40, 255, 255))
    tape = cv2.dilate(tape, np.ones((2, 2), np.uint8))
    os.makedirs(BC_IMG, exist_ok=True)
    cv2.imwrite(dst, np.where(tape[..., None] > 0, 255, med).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])


def fit_dronedata(mr):
    m, r = mr
    old = json.load(open(os.path.join(ROOT, "outputs", "calib", m, r + ".json")))
    ref = Camera.from_dict(old["back"])
    p = os.path.join(BC_PTS, f"{m}_{r}.json")
    pts = json.load(open(p)) if os.path.exists(p) else {"error": "no BirdsCourt output"}
    cam, st = (None, {"valid": False, "reason": pts["error"][:200]}) if "error" in pts else fit_camera(pts, (1280, 720), fit_dist=True)
    if cam is not None and st["valid"]:
        s = ref.size[0] / 1280.0
        cam = Camera(cam.f * s, cam.rvec, cam.tvec, ref.size, cam.dist)
        P = court_line_points()
        a, b = ref.project(P), cam.project(P)
        ok = (a[:, 0] >= 0) & (a[:, 0] < ref.size[0]) & (a[:, 1] >= 0) & (a[:, 1] < ref.size[1])
        d = np.linalg.norm(a[ok] - b[ok], axis=1)
        st.update(agree_median_px=round(float(np.median(d)), 1), agree_p90_px=round(float(np.percentile(d, 90)), 1),
                  centre_shift_m=round(float(np.linalg.norm(cam.center - ref.center)), 3), fallback=False)
        back = cam.to_dict()
        os.makedirs(os.path.join(BC_OUT, m), exist_ok=True)
        im = cv2.imread(os.path.join(BC_IMG, f"{m}_{r}.jpg"))
        cv2.imwrite(os.path.join(BC_OUT, m, r + ".jpg"), draw_court(im, Camera(cam.f / s, cam.rvec, cam.tvec, (1280, 720), cam.dist), thick=1))
    else:
        st["fallback"] = True
        back = old["back"]
    os.makedirs(os.path.join(BC_OUT, m), exist_ok=True)
    json.dump({"back": back, "top": old["top"], "stats": st, "source": "BirdsCourt"}, open(os.path.join(BC_OUT, m, r + ".json"), "w"), indent=1)
    return mr, st


def calibrate_dronedata(matches):
    matches = matches or sorted(os.listdir(os.path.join(ROOT, "outputs", "gt")))
    jobs = [(m, os.path.basename(p)[:-5]) for m in matches for p in sorted(glob.glob(os.path.join(ROOT, "outputs", "gt", m, "Rally-*.json")))
            if os.path.exists(os.path.join(ROOT, "outputs", "calib", m, os.path.basename(p)[:-5] + ".json"))]
    with ProcessPoolExecutor(6) as ex:  # 15 4K frames per worker
        list(ex.map(prep_dronedata, jobs))
    detect_images([os.path.join(BC_IMG, f"{m}_{r}.jpg") for m, r in jobs], BC_PTS)
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(fit_dronedata, jobs))
    ok = [s for _, s in res if not s.get("fallback")]
    print(f"{len(res)} rallies, BirdsCourt used {len(ok)} ({100 * len(ok) / max(len(res), 1):.0f}%), "
          f"agreement with the existing calibration: median {np.median([s['agree_median_px'] for s in ok]):.1f} px at 4K, "
          f"camera shift median {np.median([s['centre_shift_m'] for s in ok]):.3f} m")


# ---- DroneData top + back cameras from the yellow line mask ---------------------------------
VIDEOS = os.path.join(ROOT, "data", "videos")
CALIB_OUT = os.path.join(ROOT, "outputs", "calib")
SIZE = (3840, 2160)

# BD12/Rally-1 starting points (top: 4 hand-read corners from Birdseye; back: Birdseye's
# hand calibration) -- only used to seed the very first fit of each match
_R_BACK = np.array([[0.9999704, 0.00543918, -0.00544248],
                    [-0.00281185, -0.40008321, -0.91647451],
                    [-0.00716232, 0.91646268, -0.40005607]])
SEED_BACK = Camera(2472.5, cv2.Rodrigues(_R_BACK)[0], [-3.06615641, 1.90161457, 4.96874977], SIZE)
SEED_TOP = init_from_corners([(190, 286), (172, 1901), (3723, 1913), (3687, 296)], SIZE, 2472.5)


def fit_view(video, init):
    img = median_frame(video)
    mask = yellow_mask(img)
    c, st = fit_to_mask(init, mask, fit_f=False, fit_dist=False)
    # top view is near-fronto-parallel: focal length is weakly observable, so it is fit only
    # as a refinement after the pose has locked on
    c, st = fit_to_mask(c, mask, fit_f=True, fit_dist=True, truncs=(10, 5))
    return c, st, img


def rally_key(p):
    return int(os.path.basename(p).split("-")[1])


def calibrate_dronedata_lines(matches):
    for m in matches:
        prev = {"top": SEED_TOP, "back": SEED_BACK}
        os.makedirs(os.path.join(CALIB_OUT, m), exist_ok=True)
        for rd in sorted(glob.glob(os.path.join(VIDEOS, m, "Rally-*")), key=rally_key):
            rname = os.path.basename(rd)
            dst = os.path.join(CALIB_OUT, m, rname + ".json")
            if os.path.exists(dst):
                d = json.load(open(dst))
                prev = {v: Camera.from_dict(d[v]) for v in ("top", "back")}
                continue
            res = {}
            for view, vid in (("top", "1.mp4"), ("back", "(1).mp4")):
                path = os.path.join(rd, vid)
                if not os.path.exists(path):
                    break
                cams = [fit_view(path, prev[view])]
                if cams[0][1]["inlier_frac"] < 0.5:  # lost lock: retry from the reference seed
                    cams.append(fit_view(path, SEED_TOP if view == "top" else SEED_BACK))
                cam, st, img = max(cams, key=lambda c: c[1]["inlier_frac"])
                res[view] = cam.to_dict()
                res[view + "_stats"] = st
                cv2.imwrite(os.path.join(CALIB_OUT, m, f"{rname}_{view}.jpg"),
                            cv2.resize(draw_court(img, cam, thick=3), None, fx=0.25, fy=0.25))
                if st["inlier_frac"] >= 0.5:
                    prev[view] = cam
            if len(res) == 4:
                json.dump(res, open(dst, "w"), indent=1)
                print(m, rname, "top %.2f back %.2f" % (res["top_stats"]["inlier_frac"],
                      res["back_stats"]["inlier_frac"]), flush=True)


# ---- CCTV fixed side camera, once per session -----------------------------------------------
def calibrate_side(sess):
    import detection.court_lines as CF

    clips = sorted(glob.glob(os.path.join(ROOT, "data", "cctv", sess, "rallies", "*", "side.mp4")))
    frames = []
    for p in clips[:: max(1, len(clips) // 60)]:
        cap = cv2.VideoCapture(p)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
        ok, im = cap.read()
        if ok:
            frames.append(im)
    med = np.median(np.stack(frames), 0).astype(np.uint8)
    cam, st = CF.calibrate(med)
    out = os.path.join(ROOT, "outputs", "cctv")
    cv2.imwrite(os.path.join(out, f"side_median_{sess}.jpg"), med)
    if cam is None:
        print(sess, "side camera NOT calibrated:", st)
        sys.exit(1)
    json.dump({"cam": cam.to_dict(), "stats": {k: v for k, v in st.items() if isinstance(v, (int, float, str, bool))},
               "frames": len(frames)}, open(os.path.join(out, f"side_cam_{sess}.json"), "w"), indent=1)
    cv2.imwrite(os.path.join(out, f"side_fit_{sess}.jpg"), draw_court(med, cam, thick=1))
    print(sess, "side camera:", {k: st.get(k) for k in ("view", "score", "precision", "f")}, "from", len(frames), "frames")


if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else (None, [])
    if cmd == "broadcast":
        calibrate_broadcast(args)
    elif cmd == "dronedata":
        calibrate_dronedata(args)
    elif cmd == "dronedata_lines":
        calibrate_dronedata_lines(args or sorted(os.listdir(VIDEOS)))
    elif cmd == "side":
        calibrate_side(args[0])
    else:
        sys.exit(__doc__)
