"""Table 1 numbers from the per-rally result files: median over rallies of each rally's median error (cm), with a
95% bootstrap half-width over rallies (2000 resamples, seed 0).
usage: python src/experiments/other_view/summarize.py results/other_view/students/cctv_sd0.json ..."""
import os
import json, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 3))  # repo root
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]


def summary(vals, n_boot=2000, seed=0):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float) * 100
    rng = np.random.default_rng(seed)
    boot = np.median(v[rng.integers(0, len(v), (n_boot, len(v)))], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return np.median(v), (hi - lo) / 2, len(v)


for path in sys.argv[1:]:
    d = json.load(open(path))
    keys = sorted({k for r in d.values() if isinstance(r, dict) for k, x in r.items()
                   if isinstance(x, (int, float)) and not k.startswith("n_") and not k.endswith("_cov")})
    for k in keys:
        m, h, n = summary([r.get(k) for r in d.values() if isinstance(r, dict)])
        print(f"{path.split('/')[-1]:28s} {k:10s} {m:6.1f} +- {h:.1f} cm   ({n} rallies)")
