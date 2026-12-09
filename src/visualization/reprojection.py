"""Site figure data: every method's 3D shuttle and players, projected into the input view and into the held-out view
that scores it (CCTV: broadcast -> fixed side camera; DroneData: back drone -> top drone), next to that view's own
detections (the reference of Table 1). Nothing is fitted or moved here: the 3D is each method's own output, exactly as
scored by src/experiments/other_view/evaluate.py / src/experiments/other_view/shuttle_dronedata.py (same tracks, hits,
people and calibration).

methods  birdseye (TAG, default sd0; shuttle + 24 joints), birdseye_da (DA_TAG on DroneData, default lf1),
         monotrack / freetrack (shuttle), tram / gvhmr (mid-ankles; TRAM also its 24 joints)

usage: env <student env> python src/visualization/reprojection.py export OUT_DIR d1026_0697 sf_0368 BD21__Rally-3 ...
         -> OUT_DIR/r/<id>.json (+ <id>_in.mp4, <id>_ref.mp4: both views cut to the input view's frame clock),
            OUT_DIR/r/index.json (merged)
       python src/visualization/reprojection.py index OUT_DIR
         adds each rally's per-method scores (cm, held-out view; the same files as Table 1) and a label to
         OUT_DIR/r/index.json
"""
import json, os, subprocess, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 2))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


# the DroneData evaluation's settings (read by experiments.other_view.shuttle_dronedata when it is imported)
os.environ.setdefault("XTOP", "1")
os.environ.setdefault("DRONE_CALIB", "calib_bc")
import imageio_ffmpeg  # noqa: E402

from detection.court import Camera  # noqa: E402
import experiments.other_view.monotrack as MTF  # noqa: E402
import experiments.other_view.freetrack as FTF  # noqa: E402


# ---- export: every method projected into both views ------------------------------------------------

CLIPS = os.environ.get("CCTV_CLIPS", os.path.join(ROOT, "data", "cctv"))  # clips/ and clips_side/ per rally
SMPL_ANK = (7, 8)
CAP = {}  # the callables MonoTrack / FreeTrack return, captured as the eval code calls them


def _wrap(mod, key):
    f0 = mod.reconstruct

    def f(*a, **k):
        g = f0(*a, **k)
        CAP[key] = g
        return g
    mod.reconstruct = f


_wrap(MTF, "monotrack")
_wrap(FTF, "freetrack")


def rnd(a, d=4):
    a = np.asarray(a, float)
    return None if not np.isfinite(a).all() else np.round(a, d).tolist()


def proj(cam, X):
    """(..., 3) court points -> (..., 2) image fractions, NaN where missing or behind the camera."""
    X = np.asarray(X, float)
    sh = X.shape[:-1]
    P = X.reshape(-1, 3)
    out = np.full((len(P), 2), np.nan)
    ok = np.isfinite(P).all(1)
    if ok.any():
        zc = (cam.R @ P[ok].T + np.asarray(cam.tvec, float).reshape(3, 1))[2]
        uv = cam.project(P[ok])
        uv[zc <= 0.1] = np.nan
        out[ok] = uv / np.asarray(cam.size, float)
    return out.reshape(*sh, 2)


def per_frame(cam, S=None, F=None, J=None):
    """Per frame: shuttle [u,v] | null, feet [[u,v] per player] (null missing), joints [[u,v]*24] per player."""
    o = {}
    if S is not None:
        p = proj(cam, S)
        o["s"] = [rnd(x) for x in p]
    if F is not None:
        p = proj(cam, F)
        o["f"] = [[rnd(x) for x in fr] for fr in p]
    if J is not None:
        p = proj(cam, J)
        o["j"] = [[None if not np.isfinite(pp).all() else np.round(pp, 4).reshape(-1).tolist() for pp in fr] for fr in p]
    return o


def birdseye(tag, st, uid):
    import student.train as TR
    model = TR.load_model(tag)
    f = TR.load_feats(os.path.join(TR.OBS, st, uid + ".npz"))
    o = TR.infer(model, f)
    pres = np.asarray(f["present"]) > 0
    J = np.where(pres[..., None, None], o["joints24"], np.nan)
    keep = pres.sum(0) >= 10
    J = J[:, keep]
    return np.asarray(o["shuttle"], float), J[:, :, list(SMPL_ANK)].mean(2), J


def gvhmr(path, T):
    """GVHMR mid-ankles (T, n, 3), plus its 24 court-frame joints (T, n, 24, 3) when the full output of
    experiments/other_view/gvhmr_run.py (p<i>_joints_court) is in outputs/gvhmr/raw (the scored files keep only ankles)."""
    from experiments.other_view.evaluate import gvhmr_feet
    A = gvhmr_feet(path, T) if os.path.exists(path) else None
    raw = os.path.join(ROOT, "outputs", "gvhmr", "raw", os.path.basename(path))
    if A is None or not os.path.exists(raw):
        return dict(F=A) if A is not None else None
    v = np.load(raw, allow_pickle=True)
    J = np.full((T, int(v["n_players"]), 24, 3), np.nan)
    for i in range(int(v["n_players"])):
        f = v[f"p{i}_frames"]
        ok = f < T
        J[f[ok], i] = v[f"p{i}_joints_court"][ok]
    return dict(F=A, J=J)


def cut(src, dst, start, fps, n, width=960):
    """Frames start .. start+n-1 of src (start may be negative: padded with the first frame), re-encoded at fps."""
    vf = [f"scale={width}:-2"]
    if start > 0:
        vf.insert(0, f"select=gte(n\\,{start}),setpts=PTS-STARTPTS")
    elif start < 0:
        vf.insert(0, f"tpad=start={-start}:start_mode=clone")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", src, "-vf", ",".join(vf), "-r", str(fps),
                    "-frames:v", str(n), "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "26", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", dst], check=True)


def cctv(uid, out):
    import teacher.triangulation as CT
    import experiments.other_view.evaluate as XV
    tv = Camera.from_dict(json.load(open(os.path.join(ROOT, "outputs", "cctv", "calib_bc", uid + ".json")))["cam"])
    side, shift, sh, pl = XV.side_refs(uid)
    S, F, J = birdseye(os.environ.get("TAG", "sd0"), "cctv", uid)
    T = len(S)
    CAP.clear()
    XV.baselines_one(uid)
    XV.ft_one(uid)
    t = np.arange(T, dtype=float)
    M = {"birdseye": dict(S=S, F=F, J=J)}
    for k in ("monotrack", "freetrack"):
        if k in CAP:
            M[k] = dict(S=CAP[k](t))
    v = np.load(os.path.join(ROOT, "outputs", "cctv", "vimo_n4", uid + ".npz"))
    A = np.full((T, 4, 24, 3), np.nan)
    for q, h in enumerate(("top0", "top1", "bottom0", "bottom1")):
        if h + "_raw" in v.files:
            fr = v["frames"]
            ok = fr < T
            A[fr[ok], q] = v[h + "_raw"][ok]
    M["tram"] = dict(F=A[:, :, list(SMPL_ANK)].mean(2), J=A)
    G = gvhmr(os.path.join(ROOT, "outputs", "gvhmr", "cctv", uid + ".npz"), T)
    if G is not None:
        M["gvhmr"] = G
    trk = CT.track(os.path.join(ROOT, "outputs", "cctv", "refined", uid + ".json"))
    ref = {"s": [rnd(np.asarray(sh[k]) / side.size) if k in sh else None for k in range(T)],
           "f": [[rnd(np.asarray(x) / side.size) for x in pl[k]] if k in pl else [] for k in range(T)]}
    inp = {"s": [rnd(np.asarray(trk[k]) / tv.size) if k in trk else None for k in range(T)]}
    cut(os.path.join(CLIPS, "clips", uid + ".mp4"), os.path.join(out, uid + "_in.mp4"), 0, 25, T)
    cut(os.path.join(CLIPS, "clips_side", uid + ".mp4"), os.path.join(out, uid + "_ref.mp4"), shift, 25, T)
    return {"id": uid, "set": "cctv", "fps": 25, "T": T, "views": ["broadcast (input)", "side camera (held out)"],
            "methods": {k: {"in": per_frame(tv, **m), "ref": per_frame(side, **m)} for k, m in M.items()},
            "det": {"in": inp, "ref": ref}}


def drone(uid, out):
    import experiments.other_view.shuttle_dronedata as ES
    import csv
    m, r = uid.split("__")
    g = json.load(open(os.path.join(ROOT, "outputs", "gt", m, r + ".json")))
    cal = json.load(open(os.path.join(ROOT, "outputs", "calib_bc", m, r + ".json")))
    back, top = Camera.from_dict(cal["back"]), Camera.from_dict(cal["top"])
    off = g["sync"]["offset"]
    S, F, J = birdseye(os.environ.get("TAG", "sd0"), "drone", uid)
    T = len(S)
    M = {"birdseye": dict(S=S, F=F, J=J)}
    S2, F2, J2 = birdseye(os.environ.get("DA_TAG", "lf1"), "drone", uid)
    M["birdseye_da"] = dict(S=S2, F=F2, J=J2)
    CAP.clear()
    ES.eval_rally(m, r, "detected", only={"mt", "ft"})
    t = np.arange(T, dtype=float)
    for k in ("monotrack", "freetrack"):
        if k in CAP:
            M[k] = dict(S=CAP[k](t))
    v = np.load(os.path.join(ROOT, "outputs", "drone_vimo_bc", m, r + ".npz"))
    A = np.full((T, 4, 24, 3), np.nan)
    n = min(T, v["raw"].shape[1])
    A[:n, :v["raw"].shape[0]] = v["raw"][:, :n].transpose(1, 0, 2, 3)
    M["tram"] = dict(F=A[:, :, list(SMPL_ANK)].mean(2), J=A)
    G = gvhmr(os.path.join(ROOT, "outputs", "gvhmr", "drone", uid + ".npz"), T)
    if G is not None:
        M["gvhmr"] = G
    tt = g["top_track"]
    ts = {int(round(f + off)): np.asarray(p, float) for f, p in zip(tt["frames"], np.array(tt["px"], float).reshape(-1, 2))}
    rp = {}
    for row in csv.DictReader(open(os.path.join(ROOT, "data", "datacsv", m, r, "1.csv"))):
        pts = [(float(row[f"player{n_}x"]), float(row[f"player{n_}y"])) for n_ in (1, 2, 3, 4)
               if row.get(f"player{n_}x") not in ("", None) and float(row[f"player{n_}x"]) >= 0 and float(row[f"player{n_}y"]) >= 0]
        rp[int(round(int(row["frame"]) + off))] = pts
    bt = g["back_track"]
    bs = {int(f): np.asarray(p, float) for f, p in zip(bt["frames"], np.array(bt["px"], float).reshape(-1, 2))}
    ref = {"s": [rnd(ts[k] / top.size) if k in ts else None for k in range(T)],
           "f": [[rnd(np.asarray(x) / top.size) for x in rp.get(k, [])] for k in range(T)]}
    inp = {"s": [rnd(bs[k] / back.size) if k in bs else None for k in range(T)]}
    vd = os.path.join(ROOT, "data", "videos", m, r)
    cut(os.path.join(vd, "(1).mp4"), os.path.join(out, uid + "_in.mp4"), 0, 30, T)
    cut(os.path.join(vd, "1.mp4"), os.path.join(out, uid + "_ref.mp4"), -int(round(off)), 30, T)
    return {"id": uid, "set": "drone", "fps": 30, "T": T, "views": ["back drone (input)", "top drone (held out)"],
            "methods": {k: {"in": per_frame(back, **mm), "ref": per_frame(top, **mm)} for k, mm in M.items()},
            "det": {"in": inp, "ref": ref}}


def export(out_dir, uids):
    out = os.path.join(out_dir, "r")
    os.makedirs(out, exist_ok=True)
    idx = json.load(open(os.path.join(out, "index.json"))) if os.path.exists(os.path.join(out, "index.json")) else []
    idx = {e["id"]: e for e in idx}
    for uid in uids:
        d = drone(uid, out) if "__" in uid else cctv(uid, out)
        json.dump(d, open(os.path.join(out, uid + ".json"), "w"), separators=(",", ":"))
        idx[uid] = {"id": uid, "set": d["set"], "T": d["T"], "fps": d["fps"], "views": d["views"], "methods": list(d["methods"])}
        print(uid, d["T"], "frames, methods", list(d["methods"]), flush=True)
    json.dump(list(idx.values()), open(os.path.join(out, "index.json"), "w"), indent=1)


# ---- index: per-method scores and labels for the figure's index ------------------------------------
X = os.path.join(ROOT, "outputs", "xview")
RD = os.path.join(ROOT, "results", "recon_xview", "drone")


def load(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def drone_shuttle(fn, key):
    out = {}
    for r in load(os.path.join(RD, fn)).get("rallies", []):
        e = [x for x in r["methods"].get(key, {}).get("err", []) if x is not None]
        if e:
            out[f"{r['match']}__{r['rally']}"] = {"shuttle": float(np.median(e))}
    return out


def index(out_dir):
    src = {"cctv": {"birdseye": load(f"{X}/cctv_sd0.json"), "monotrack": load(f"{X}/cctv_mt.json"), "freetrack": load(f"{X}/cctv_ft.json"),
                    "tram": load(f"{X}/cctv_tram.json"), "gvhmr": load(f"{X}/cctv_gvhmr.json")},
           "drone": {"birdseye": load(f"{X}/drone_sd0.json"), "birdseye_da": load(f"{X}/drone_lf1.json"),
                     "monotrack": drone_shuttle("drone_shuttle_baselines_xtop.json", "mt"),
                     "freetrack": drone_shuttle("drone_shuttle_ft_xtop.json", "ft"),
                     "tram": load(f"{X}/drone_tram.json"), "gvhmr": load(f"{X}/drone_gvhmr.json")}}
    p = os.path.join(out_dir, "r", "index.json")
    idx = json.load(open(p))
    for e in idx:
        sc = {}
        for k, d in src[e["set"]].items():
            r = d.get(e["id"], {})
            v = {q: round(100 * r[q], 1) for q in ("shuttle", "player") if r.get(q) is not None}
            if v:
                sc[k] = v
        e["scores"] = sc
        if e["set"] == "drone":
            m, r = e["id"].split("__")
            e["label"] = f"{m} · {r.replace('-', ' ')}"
        else:
            e.setdefault("label", e["id"])
        print(e["id"], sc)
    json.dump(idx, open(p, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["export"] and len(sys.argv) > 2:
        export(sys.argv[2], sys.argv[3:])
    elif sys.argv[1:2] == ["index"] and len(sys.argv) > 2:
        index(sys.argv[2])
    else:
        sys.exit(__doc__)
