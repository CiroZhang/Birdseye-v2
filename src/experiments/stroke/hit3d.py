"""Item keys for the stroke baselines: side_keys() gives the (rally tag, side) of every item stroke3d.load() returns,
in its order (src/experiments/stroke/stroke_baselines.py cuts its clips by them).
env as src/experiments/stroke/bfmd_stroke.py for the data (BFMD_DATA_ROOT, FEAT, SD, KEEP)"""
import json, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))  # repo root
__import__("sys").path[:0] = [ROOT] + [os.path.join(ROOT, d) for d in ("src", "src/detection", "src/teacher", "src/student", "src/experiments/other_view", "src/experiments/stroke", "src/experiments/qa", "src/visualization")]
import stroke3d as S3  # noqa: E402  (load(): per side (features, mirrored features, stroke label per frame))


def side_keys():
    """(tag, side) of every item of S3.load(), in its order: sorted tags, v1's rally filter, top then bottom."""
    BS = S3.BS
    d = json.load(open(f"{S3.tf.BASE}/training_dataset_all_selfdetected.json"))
    keep = set(open(BS.KEEP).read().split())
    d["rallies"] = {t: r for t, r in d["rallies"].items() if t in keep}
    _, test_tags, test_m = S3.tf.load_split(d)
    mor = d["match_of_rally"]
    tr_m, sel_m = BS.split_matches(mor, set(mor.values()) - test_m)
    tags = sorted(d["rallies"])
    ok = lambda t: d["rallies"][t]["nan_frac_top"] <= 0.5 and d["rallies"][t]["nan_frac_bottom"] <= 0.5
    keys = {"train": [t for t in tags if mor[t] in tr_m], "sel": [t for t in tags if mor[t] in sel_m], "test": test_tags}
    return {k: [(t, s) for t in v if ok(t) for s in ("top", "bottom")] for k, v in keys.items()}
