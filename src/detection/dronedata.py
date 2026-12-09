"""DroneData two-drone ground truth: time sync, 3D shuttle triangulation, relabeled annotations, player references.

Sync: the two drones are not genlocked, so the back-view clock is  t_back = t_top + offset  with a fractional-frame
offset. A shuttle moves up to ~1 m per frame, so the offset is estimated to 0.05 frame by minimising the 3D ray-to-ray
distance of the two views' 2D shuttle tracks (estimate_offset), checked against the annotated hits (offset_from_hits).

gt, per rally:
  1. TrackNetV3 2D tracks in both views (shuttle.py dronedata), refined to the motion-blur centroid (refine_track).
  2. Back-minus-top time offset (ray consistency + hits, pooled over the match).
  3. Per-frame two-view triangulation; a point is kept as 3D GT only if its viewing rays pass within MAX_GAP_M of
     each other (a TrackNet false positive in either view breaks this).
  Outputs:
    outputs/gt/<match>/<rally>.json                  offset, sync stats, 3D points
    outputs/refined/<match>/<rally>.json             refined 2D tracks (cache)
    data/relabeled/<match>/<rally>/1.csv             original top-view CSV with the shuttle columns replaced + provenance:
        shuttle_x, shuttle_y   new top-view label (-1 if none)
        shuttle_src            2view = confirmed by the back view (3D consistent)
                               top    = refined TrackNet top-view detection, unconfirmed
                               none   = no detection
        shuttle_X/Y/Z          3D position in metres (court frame) for 2view rows, else empty
        old_shuttle_x/y        the original annotation, kept for comparison

Player references (shared by the cross-view scorer src/experiments/other_view/evaluate.py, the student's DroneData
evaluation src/student/train.py, src/student/rays.py and the viewer export):
  gt_players: CSV player{1..4}x/y (top-view px, top clock) -> floor (z = 0) via the calibrated top camera.
  match_err: per frame, GT and predicted players matched one-to-one (Hungarian); a GT player left unmatched (or
  farther than MAX_MATCH) counts as missed. Same matching idea as Birdseye v1's compute_doubles_final_error.py.

usage: python src/detection/dronedata.py gt [BD12 BD13 ...]   (no match = all with calib)
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]
from detection.court import Camera  # noqa: E402


# ---- shuttle ground truth: relabeled CSVs + 3D points ---------------------------------------
MAX_GAP_M = 0.2  # two-view ray gap gate (see triangulate_track)
VIDEOS = os.path.join(ROOT, "data", "videos")
CSV_DIR = os.path.join(ROOT, "data", "datacsv")
TRACKS = os.path.join(ROOT, "outputs", "tracknet")
CALIB = os.path.join(ROOT, "outputs", "calib")
OUT_GT = os.path.join(ROOT, "outputs", "gt")
REFINED = os.path.join(ROOT, "outputs", "refined")  # cache: refinement streams 4K video (slow)
OUT_CSV = os.path.join(ROOT, "data", "relabeled")


def refined_tracks(m, r):
    from detection.shuttle import refine_track  # imports torch: only when a track must be refined

    cache = os.path.join(REFINED, m, r + ".json")
    if os.path.exists(cache):
        d = json.load(open(cache))
    else:
        d = {}
        for view, vid in (("top", "1.mp4"), ("back", "(1).mp4")):
            tr = load_track(os.path.join(TRACKS, m, r, view + ".csv"))
            px, ok, _ = refine_track(os.path.join(VIDEOS, m, r, vid), tr)
            d[view] = {"frames": tr[0][ok].tolist(), "px": np.round(px[ok], 2).tolist(), "n_det": int(len(tr[0]))}
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        json.dump(d, open(cache, "w"))
    return {v: (np.array(d[v]["frames"], int), np.array(d[v]["px"], float).reshape(-1, 2), d[v]["n_det"])
            for v in ("top", "back")}


def hit_frames(m, r):
    src = os.path.join(CSV_DIR, m, r, "1.csv")
    if not os.path.exists(src):
        return []
    return [int(x["frame"]) for x in csv.DictReader(open(src)) if x["status"] not in ("0", "")]


def sync_candidates(m, r, top, back, T, B):
    """Per-rally timing evidence: ray-consistency offset + one offset per annotated hit."""
    sync = estimate_offset(top, back, T, B)
    if not sync:
        return None
    _, per = offset_from_hits(T, B, hit_frames(m, r), guess=sync["offset"])
    sync["ray_offset"] = sync["offset"]
    sync["hit_offsets"] = [round(x, 3) for x in per]
    return sync


def match_offset(all_hits):
    """Clips of one match share (nearly) one offset: mode of the pooled per-hit offsets, refined
    as the median of the hits within 1.5 frames of it. None if too little evidence."""
    v = np.array(all_hits, float)
    if len(v) < 8:
        return None
    hist, edges = np.histogram(v, bins=np.arange(-40, 40.01, 0.25))
    mode = edges[np.argmax(hist)] + 0.125
    near = v[np.abs(v - mode) <= 1.5]
    return float(np.median(near)) if len(near) >= 5 else None


def choose_offset(sync, m_off):
    hits = np.array(sync["hit_offsets"], float)
    own = None
    if len(hits) >= 3:
        med = np.median(hits)
        agree = hits[np.abs(hits - med) <= 0.5]
        if len(agree) >= 3:
            own = float(np.median(agree))
    if own is not None and (m_off is None or abs(own - m_off) > 1.0):
        return own, "rally_hits"
    if m_off is not None:
        return m_off, "match_hits"
    return sync["ray_offset"], "rays"


def process(m, r, m_off):
    calib = json.load(open(os.path.join(CALIB, m, r + ".json")))
    top, back = Camera.from_dict(calib["top"]), Camera.from_dict(calib["back"])
    tr = refined_tracks(m, r)
    T, B = tr["top"][:2], tr["back"][:2]
    sync = sync_candidates(m, r, top, back, T, B)
    if sync:
        sync["offset"], sync["source"] = choose_offset(sync, m_off)
        sync["match_offset"] = m_off
    pts = triangulate_track(top, back, T, B, sync["offset"], max_gap_m=MAX_GAP_M) if sync else []
    gt = {"match": m, "rally": r, "sync": sync, "n_top_det": tr["top"][2], "n_top_refined": int(len(T[0])),
          "n_back_det": tr["back"][2], "n_back_refined": int(len(B[0])), "max_gap_m": MAX_GAP_M,
          "points": pts,
          "back_track": {"frames": B[0].tolist(), "px": np.round(B[1], 1).tolist()},
          "top_track": {"frames": T[0].tolist(), "px": np.round(T[1], 1).tolist()}}
    os.makedirs(os.path.join(OUT_GT, m), exist_ok=True)
    json.dump(gt, open(os.path.join(OUT_GT, m, r + ".json"), "w"))

    # relabeled top-view csv
    src = os.path.join(CSV_DIR, m, r, "1.csv")
    if os.path.exists(src):
        p3 = {p["frame"]: p["X"] for p in pts}
        top_lut = dict(zip(T[0].tolist(), T[1]))
        rows = list(csv.DictReader(open(src)))
        fields = [k for k in rows[0].keys() if k not in ("shuttle_x", "shuttle_y", "status")]
        fields += ["shuttle_x", "shuttle_y", "status", "shuttle_src", "shuttle_X", "shuttle_Y", "shuttle_Z",
                   "old_shuttle_x", "old_shuttle_y"]
        os.makedirs(os.path.join(OUT_CSV, m, r), exist_ok=True)
        with open(os.path.join(OUT_CSV, m, r, "1.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for row in rows:
                f = int(row["frame"])
                row["old_shuttle_x"], row["old_shuttle_y"] = row["shuttle_x"], row["shuttle_y"]
                if f in top_lut:
                    row["shuttle_x"], row["shuttle_y"] = "%.1f" % top_lut[f][0], "%.1f" % top_lut[f][1]
                    row["shuttle_src"] = "2view" if f in p3 else "top"
                else:
                    row["shuttle_x"] = row["shuttle_y"] = "-1"
                    row["shuttle_src"] = "none"
                X = p3.get(f)
                row["shuttle_X"], row["shuttle_Y"], row["shuttle_Z"] = (("%.3f" % X[0], "%.3f" % X[1], "%.3f" % X[2])
                                                                       if X is not None else ("", "", ""))
                w.writerow(row)
    return gt


def _refine_job(mr):
    try:
        refined_tracks(*mr)
    except Exception as e:
        print("FAILED refine", mr, repr(e), flush=True)


def build_gt(matches):
    # refinement streams 4K video: do it for every rally in parallel first (cached on disk)
    from concurrent.futures import ProcessPoolExecutor
    todo = [(m, os.path.basename(c)[:-5]) for m in matches for c in glob.glob(os.path.join(CALIB, m, "Rally-*.json"))
            if all(os.path.exists(os.path.join(TRACKS, m, os.path.basename(c)[:-5], v + ".csv")) for v in ("top", "back"))
            and not os.path.exists(os.path.join(REFINED, m, os.path.basename(c)[:-5] + ".json"))]
    with ProcessPoolExecutor(8) as ex:
        list(ex.map(_refine_job, todo))
    for m in matches:
        rallies = []
        for cj in sorted(glob.glob(os.path.join(CALIB, m, "Rally-*.json"))):
            r = os.path.basename(cj)[:-5]
            if all(os.path.exists(os.path.join(TRACKS, m, r, v + ".csv")) for v in ("top", "back")):
                rallies.append(r)
        # pass 1: timing evidence from every rally of the match (refinement is cached)
        pooled = []
        for r in rallies:
            try:
                calib = json.load(open(os.path.join(CALIB, m, r + ".json")))
                tr = refined_tracks(m, r)
                s = sync_candidates(m, r, Camera.from_dict(calib["top"]), Camera.from_dict(calib["back"]),
                                    tr["top"][:2], tr["back"][:2])
                if s:
                    pooled += s["hit_offsets"]
            except Exception as e:
                print("FAILED pass1", m, r, repr(e), flush=True)
        m_off = match_offset(pooled)
        print(m, "match offset", m_off, "from", len(pooled), "hits", flush=True)
        # pass 2: triangulate with the chosen offsets
        for r in rallies:
            try:
                gt = process(m, r, m_off)
            except Exception as e:
                print("FAILED", m, r, repr(e), flush=True)
                continue
            s = gt["sync"] or {}
            print(m, r, "offset %.2f (%s) ray %.2f hits %s" % (s.get("offset", np.nan), s.get("source"),
                  s.get("ray_offset", np.nan), s.get("hit_offsets")),
                  "3d", len(gt["points"]), "/", gt["n_top_refined"], flush=True)


# ---- two-view time sync and triangulation ---------------------------------------------------
def load_track(path):
    """TrackNet csv (Frame,Visibility,X,Y) or relabeled csv -> (N,) frames, (N,2) px  (visible only)."""
    fr, px = [], []
    for r in csv.DictReader(open(path)):
        if int(float(r.get("Visibility", 1))) and float(r["X"]) > 0:
            fr.append(int(r["Frame"]))
            px.append((float(r["X"]), float(r["Y"])))
    return np.array(fr, int), np.array(px, float).reshape(-1, 2)


def interp_track(frames, px, t, max_gap=1):
    """Linear interpolation of a 2D track at fractional times t; NaN where either neighbour is
    missing or more than max_gap frames apart (no bridging across occlusions)."""
    out = np.full((len(t), 2), np.nan)
    if len(frames) < 2:
        return out
    idx = np.searchsorted(frames, t, side="right") - 1
    ok = (idx >= 0) & (idx < len(frames) - 1)
    i = idx[ok]
    f0, f1 = frames[i], frames[i + 1]
    good = (f1 - f0) <= max_gap
    a = ((t[ok] - f0) / np.maximum(f1 - f0, 1))[:, None]
    val = px[i] * (1 - a) + px[i + 1] * a
    exact = np.isin(t, frames)  # exact integer hits always allowed
    res = np.where(good[:, None], val, np.nan)
    out[ok] = res
    if exact.any():
        lut = dict(zip(frames.tolist(), px))
        for k in np.where(exact)[0]:
            out[k] = lut[int(t[k])]
    return out


def ray_distance(c1, d1, c2, d2):
    """Closest-approach distance between ray sets (broadcast) + midpoints."""
    w = c1 - c2
    a = (d1 * d1).sum(-1); b = (d1 * d2).sum(-1); c = (d2 * d2).sum(-1)
    d = (d1 * w).sum(-1); e = (d2 * w).sum(-1)
    den = a * c - b * b
    s = (b * e - c * d) / den
    u = (a * e - b * d) / den
    p1 = c1 + s[..., None] * d1
    p2 = c2 + u[..., None] * d2
    return np.linalg.norm(p1 - p2, axis=-1), (p1 + p2) / 2


def estimate_offset(top_cam, back_cam, top_tr, back_tr, search=(-30, 30), cap=0.5, min_overlap=0.7):
    """Grid search (1 frame) then refine (0.05 frame) the back-minus-top time offset.
    Score = mean of min(ray distance, cap) over matched samples. Offsets whose overlap is below
    min_overlap x the best achievable overlap are rejected: with a handful of matches some
    far-off offset always finds a spuriously consistent pair set.
    Note the back camera looks down the court length, so shuttle motion along the length
    runs along its epipolar lines and barely constrains the offset; lateral motion and hits do."""
    tf, tp = top_tr
    bf, bp = back_tr
    if len(tf) < 10 or len(bf) < 10:
        return None
    ct, dt = top_cam.rays(tp)

    def score(off):
        q = interp_track(bf, bp, tf + off)
        ok = ~np.isnan(q[:, 0])
        if ok.sum() < 5:
            return np.inf, int(ok.sum())
        cb, db = back_cam.rays(q[ok])
        dist, _ = ray_distance(ct, dt[ok], cb, db)
        return float(np.minimum(dist, cap).mean()), int(ok.sum())

    coarse = [(o,) + score(o) for o in range(search[0], search[1] + 1)]
    nmax = max(c[2] for c in coarse)
    valid = [c for c in coarse if c[2] >= min_overlap * nmax]
    best = min(valid, key=lambda c: c[1])[0]
    fine = [(o,) + score(o) for o in np.arange(best - 1, best + 1.0001, 0.05)]
    fine = [c for c in fine if c[2] >= min_overlap * nmax]
    off, s, n = min(fine, key=lambda c: c[1])
    far = [c[1] for c in valid if abs(c[0] - off) >= 3]
    return {"offset": float(off), "score_m": float(s), "n": int(n),
            "second_best_ratio": float(min(far) / max(s, 1e-6)) if far else None}


def triangulate_px(cams, uvs):
    """Least-squares 3D point from >=2 views, minimising pixel reprojection error."""
    c0, d0 = cams[0].rays(uvs[0][None])
    c1, d1 = cams[1].rays(uvs[1][None])
    _, X0 = ray_distance(c0, d0, c1, d1)

    def res(X):
        return np.concatenate([cam.project(X[None])[0] - uv for cam, uv in zip(cams, uvs)])

    r = least_squares(res, X0[0], method="lm")
    return r.x, np.abs(r.fun).reshape(-1, 2)


def triangulate_track(top_cam, back_cam, top_tr, back_tr, offset, max_gap_m=0.2):
    """3D shuttle points at every top-view frame that has a back-view match at t+offset.

    Gate = closest-approach distance of the two viewing rays (metres). Pixel reprojection error
    is a poor gate here: ~30 px is only ~12 cm at these ranges, and the painted court is not
    exactly regulation, so calibration alone leaves ~5-15 cm of two-view inconsistency.
    Returns list of dicts {frame (top clock), X, gap_m, err_top_px, err_back_px}."""
    tf, tp = top_tr
    bf, bp = back_tr
    q = interp_track(bf, bp, tf + offset)
    out = []
    for f, uvt, uvb in zip(tf, tp, q):
        if np.isnan(uvb[0]):
            continue
        c0, d0 = top_cam.rays(uvt[None])
        c1, d1 = back_cam.rays(uvb[None])
        gap, _ = ray_distance(c0, d0, c1, d1)
        if gap[0] > max_gap_m:
            continue
        X, err = triangulate_px([top_cam, back_cam], [uvt, uvb])
        if -0.3 < X[2] < 15:
            out.append({"frame": int(f), "X": X.tolist(), "gap_m": float(gap[0]),
                        "err_top_px": float(np.hypot(*err[0])), "err_back_px": float(np.hypot(*err[1]))})
    return out


def kink_time(frames, px, t_guess, win=6, step=0.05):
    """Sub-frame time of a hit (velocity discontinuity) in a 2D track near t_guess.
    Fits a continuous piecewise-quadratic in time with a knot at tau (independently per image
    axis) and returns the tau with the lowest residual, or None if either side has <3 samples."""
    m = np.abs(frames - t_guess) <= win
    t, p = frames[m].astype(float), px[m]
    best = None
    for tau in np.arange(t_guess - win + 2, t_guess + win - 2 + 1e-9, step):
        d = t - tau
        if (d < 0).sum() < 3 or (d > 0).sum() < 3:
            continue
        A = np.stack([np.ones_like(d), d, d ** 2, np.maximum(d, 0), np.maximum(d, 0) ** 2], 1)
        sse = sum(np.linalg.lstsq(A, p[:, k], rcond=None)[1].sum() for k in range(2))
        if best is None or sse < best[0]:
            best = (sse, tau)
    return None if best is None else float(best[1])


def offset_from_hits(top_tr, back_tr, hit_frames, guess=0.0, search=4):
    """Back-minus-top offset from hit instants seen in both views (independent of calibration).
    hit_frames: annotated hit frames in the top-view clock. Returns (median offset, per-hit list)."""
    per = []
    for h in hit_frames:
        tt = kink_time(top_tr[0], top_tr[1], h, win=6)
        if tt is None:
            continue
        tb = kink_time(back_tr[0], back_tr[1], tt + guess, win=6 + search)
        if tb is not None:
            per.append(tb - tt)
    return (float(np.median(per)) if per else None), per


# ---- player references and matching ----------------------------------------------------------
if __name__ not in ("__main__", "__mp_main__"):  # as when imported for gt_players / match_err (not for the gt subcommand)
    os.environ.setdefault("OMP_NUM_THREADS", "1")

MAX_MATCH = 2.5  # m; a farther prediction is not this player


def gt_players(m, r, top):
    out = {}
    for row in csv.DictReader(open(os.path.join(ROOT, "data", "datacsv", m, r, "1.csv"))):
        pts = []
        for n in (1, 2, 3, 4):
            x, y = row.get(f"player{n}x", ""), row.get(f"player{n}y", "")
            if x in ("", None) or y in ("", None) or float(x) < 0 or float(y) < 0:
                continue
            pts.append(top.pixel_to_ground(np.array([[float(x), float(y)]]), z=0.0)[0][:2])
        if pts:
            out[int(row["frame"])] = np.array(pts)
    return out


def match_err(gt, pred):
    if not len(pred):
        return [None] * len(gt)
    C = np.linalg.norm(gt[:, None] - pred[None], axis=2)
    ri, ci = linear_sum_assignment(C)
    e = [None] * len(gt)
    for i, j in zip(ri, ci):
        if C[i, j] <= MAX_MATCH:
            e[i] = float(C[i, j])
    return e


if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else (None, [])
    if cmd == "gt":
        build_gt(args or sorted(os.listdir(CALIB)))
    else:
        sys.exit(__doc__)
