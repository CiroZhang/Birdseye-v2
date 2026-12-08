"""Cross-view racket check, same protocol as src/experiments/other_view/xview_eval.py: every method sees only the input view; its 3D racket is
scored in a second camera it never sees.
  cctv   held-out CCTV matches (test split), reference = side camera's YOLOv8x racket boxes (outputs/cctv_side/racket,
         side frame = tv frame + shift)
  drone  DroneData test matches BD15-BD23, input = back drone, reference = top drone's racket boxes (outputs/racket_top)
Error of a reference box = distance from the predicted racket centre (hand + RK_MID along the racket, RK_MID = 0.38 m,
the median hand-to-box-centre distance of the two-drone triangulated rackets) to the reference camera's ray through the
box centre. Per frame, boxes and predicted rackets (one per present player) are matched by Hungarian assignment on that
distance, kept if <= MAX_MATCH; per rally the median, table = median over rallies (95% bootstrap). Coverage = matched
share of reference boxes (conf >= CONF).
methods  <TAG>        the student's racket (its racket hand and racket direction)
         <TAG>:fore   control: the same student's racket hand, but the racket along the forearm (elbow -> wrist)
usage: python src/experiments/other_view/racket_xview.py cctv|drone TAG [TAG ...]    out outputs/xview/racket_<set>_<TAG>[_fore].json"""
import glob, json, os, sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
sys.path.insert(0, ROOT)
os.environ.setdefault("OMP_NUM_THREADS", "1")
import xview_eval as XV  # noqa: E402
from birdseye_v2.players import load_rackets  # noqa: E402

RK_MID, MAX_MATCH, CONF = 0.38, 1.0, 0.3
GRIP_TO_HEAD = 0.47
ELB, WRI = (18, 19), (20, 21)  # SMPL-24 left/right elbow, wrist


def rackets(o, present):
    """-> {"net": (T,P,3), "fore": (T,P,3)} racket centres; NaN where the player is absent."""
    u = o["racket_u"] / np.linalg.norm(o["racket_u"], axis=-1, keepdims=True)
    hand = o["head"] - GRIP_TO_HEAD * u
    net = hand + RK_MID * u
    J = o["joints24"]
    right = (o["hand_p"] > 0.5)[..., None]
    el = np.where(right, J[:, :, ELB[1]], J[:, :, ELB[0]])
    wr = np.where(right, J[:, :, WRI[1]], J[:, :, WRI[0]])
    fa = wr - el
    fa = fa / np.maximum(np.linalg.norm(fa, axis=-1, keepdims=True), 1e-6)
    fore = hand + RK_MID * fa
    m = (present > 0)[..., None]
    return {"net": np.where(m, net, np.nan), "fore": np.where(m, fore, np.nan)}


def match(cam, refs, P):
    """refs {frame: (n,2) px}, P (T,P,3) -> (errors list, n reference boxes)."""
    from scipy.optimize import linear_sum_assignment
    E, n = [], 0
    for f, uv in refs.items():
        n += len(uv)
        if not 0 <= f < len(P):
            continue
        pr = P[f][np.isfinite(P[f]).all(1)]
        if not len(pr):
            continue
        c, d = cam.rays(uv)
        C = np.stack([XV.ray_dist(pr, np.broadcast_to(c, (len(pr), 3)) if np.ndim(c) == 1 else np.broadcast_to(c[i], (len(pr), 3)),
                                  np.broadcast_to(d[i], (len(pr), 3))) for i in range(len(uv))])
        ri, ci = linear_sum_assignment(C)
        E += [float(C[i, j]) for i, j in zip(ri, ci) if C[i, j] <= MAX_MATCH]
    return E, n


def centres(boxes):
    b = boxes[boxes[:, 4] >= CONF]
    return np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]


def cctv_refs(uid):
    sc = XV.CT.side_camera(uid)
    p = os.path.join(ROOT, "outputs", "cctv_side", "racket", uid + ".npz")
    if sc is None or not os.path.exists(p):
        return None
    side, shift = sc
    refs = {}
    for fs, bx in enumerate(load_rackets(p)):
        c = centres(bx)
        if len(c):
            refs[fs - shift] = c
    return side, refs


def drone_refs(m, r):
    from birdseye_v2.court import Camera
    g = json.load(open(os.path.join(ROOT, "outputs", "gt", m, r + ".json")))
    p = os.path.join(ROOT, "outputs", "racket_top", m, r + ".npz")
    if not g.get("sync") or not os.path.exists(p):
        return None
    top = Camera.from_dict(json.load(open(os.path.join(ROOT, "outputs", "calib_bc", m, r + ".json")))["top"])
    off = g["sync"]["offset"]
    d = np.load(p)
    idx = np.r_[0, np.cumsum(d["counts"])]
    refs = {}
    for k, ft in enumerate(d["frames"]):
        c = centres(d["boxes"][idx[k]:idx[k + 1]])
        if len(c):
            refs[int(round(ft + off))] = c
    return top, refs


def run(which, tag):
    import train_rallynet as TR
    model = TR.load_model(tag)
    items = ([(u, os.path.join(TR.OBS, "cctv", u + ".npz")) for u in XV.test_uids()] if which == "cctv" else
             [(f"{m}__{r}", os.path.join(TR.OBS, "drone", f"{m}__{r}.npz")) for m, r in XV.drone_rallies()])
    R = {"net": {}, "fore": {}}
    for k, (uid, p) in enumerate(items):
        refs = cctv_refs(uid) if which == "cctv" else drone_refs(*uid.split("__"))
        if refs is None or not os.path.exists(p) or not refs[1]:
            continue
        cam, rf = refs
        f = TR.load_feats(p)
        o = TR.infer(model, f)
        for name, P in rackets(o, f["present"]).items():
            E, n = match(cam, rf, P)
            R[name][uid] = {"racket": float(np.median(E)) if E else None, "cov": len(E) / n, "n": n}
        if k % 50 == 0:
            print(which, tag, k, uid, R["net"][uid], flush=True)
    os.makedirs(os.path.join(ROOT, "outputs", "xview"), exist_ok=True)
    for name, v in R.items():
        out = os.path.join(ROOT, "outputs", "xview", f"racket_{which}_{tag}{'' if name == 'net' else '_fore'}.json")
        json.dump(v, open(out, "w"))
        s = [x["racket"] for x in v.values() if x["racket"] is not None]
        rng = np.random.default_rng(0)
        bs = [np.median(rng.choice(s, len(s))) for _ in range(1000)]
        print(f"{which} {tag}{'' if name == 'net' else ':fore'}  rallies {len(s)}  racket median {np.median(s):.3f} m "
              f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]  cov {np.mean([x['cov'] for x in v.values()]):.2f}", flush=True)


def tram_rackets(J):
    """J (n,T,24,3) TRAM joints in its own placement -> (T, 2n, 3): both hands' racket centres along the forearm
    (no racket hand is known, so both are candidates: an optimistic baseline)."""
    out = []
    for h in (0, 1):
        fa = J[:, :, WRI[h]] - J[:, :, ELB[h]]
        fa = fa / np.maximum(np.linalg.norm(fa, axis=-1, keepdims=True), 1e-6)
        out.append(J[:, :, WRI[h]] + RK_MID * fa)
    return np.concatenate(out, 0).transpose(1, 0, 2)


def run_tram(which):
    R = {}
    if which == "drone":
        for m, r in XV.drone_rallies():
            refs, vp = drone_refs(m, r), os.path.join(ROOT, "outputs", "drone_vimo_bc", m, r + ".npz")
            if refs is None or not refs[1] or not os.path.exists(vp):
                continue
            E, n = match(refs[0], refs[1], tram_rackets(np.load(vp)["raw"]))
            R[f"{m}__{r}"] = {"racket": float(np.median(E)) if E else None, "cov": len(E) / n, "n": n}
    else:
        for uid in XV.test_uids():
            refs, vp = cctv_refs(uid), os.path.join(ROOT, "outputs", "cctv", "vimo_n4", uid + ".npz")
            if refs is None or not refs[1] or not os.path.exists(vp):
                continue
            v = np.load(vp)
            T = int(v["frames"].max()) + 1
            J = np.full((4, T, 24, 3), np.nan)
            for q, h in enumerate(("top0", "top1", "bottom0", "bottom1")):
                if h + "_raw" in v.files:
                    J[q, v["frames"]] = v[h + "_raw"]
            E, n = match(refs[0], refs[1], tram_rackets(J))
            R[uid] = {"racket": float(np.median(E)) if E else None, "cov": len(E) / n, "n": n}
    json.dump(R, open(os.path.join(ROOT, "outputs", "xview", f"racket_{which}_tram.json"), "w"))
    s = [x["racket"] for x in R.values() if x["racket"] is not None]
    rng = np.random.default_rng(0)
    bs = [np.median(rng.choice(s, len(s))) for _ in range(1000)]
    print(f"{which} tram  rallies {len(s)}  racket median {np.median(s):.3f} m [{np.percentile(bs, 2.5):.3f}, "
          f"{np.percentile(bs, 97.5):.3f}]  cov {np.mean([x['cov'] for x in R.values()]):.2f}", flush=True)


if __name__ == "__main__":
    for t in sys.argv[2:]:
        run_tram(sys.argv[1]) if t == "tram" else run(sys.argv[1], t)
