"""Compare two tests/golden.sh result folders file by file: identical bytes, else numeric arrays within 1e-6."""
import json, os, sys
import numpy as np
A, B = sys.argv[1:3]
bad = same = close = 0
def num(p):
    if p.endswith(".npz"):
        z = np.load(p, allow_pickle=True); return {k: z[k] for k in z.files}
    if p.endswith(".json"):
        return json.load(open(p))
def eq(a, b):
    if isinstance(a, dict): return isinstance(b, dict) and a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and not (a and isinstance(a[0], (int, float))):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    try:
        x, y = np.asarray(a), np.asarray(b)
        if x.dtype.kind in "fc" or y.dtype.kind in "fc":
            return x.shape == y.shape and np.allclose(x, y, atol=1e-6, rtol=1e-6, equal_nan=True)
        return x.shape == y.shape and bool(np.all(x == y))
    except Exception:
        return a == b
for d, _, fs in os.walk(A):
    for f in fs:
        if f.startswith("log_"): continue
        pa = os.path.join(d, f); pb = os.path.join(B, os.path.relpath(pa, A))
        if not os.path.exists(pb): print("MISSING", pb); bad += 1; continue
        if open(pa, "rb").read() == open(pb, "rb").read(): same += 1; continue
        try: ok = eq(num(pa), num(pb))
        except Exception: ok = False
        if ok: close += 1
        else: print("DIFF", os.path.relpath(pa, A)); bad += 1
print(f"identical {same}, numerically equal {close}, different/missing {bad}")
sys.exit(bad > 0)
