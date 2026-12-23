"""Paired Monte Carlo: the same N dispersed flights flown by every controller."""
import warnings; warnings.filterwarnings("ignore")
import sys, csv, numpy as np
from multiprocessing import Pool
from harness import run, sample
MODES = ["old", "predictor", "predictor_T", "lut3d", "lut2d"]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
rng = np.random.default_rng(2026); DISPS = [sample(rng, i) for i in range(N)]
def job(a):
    i, mode = a
    try:
        r, _ = run(mode, DISPS[i])
    except Exception as e:          # RocketPy model-construction failures (e.g. static-margin spline NaN)
        return {"i": i, "mode": mode, "failed": repr(e)[:80]}
    r["i"] = i; return r
if __name__ == "__main__":
    with Pool(2) as p: res = p.map(job, [(i, m) for i in range(N) for m in MODES], chunksize=4)
    bad = {r["i"] for r in res if "failed" in r}
    res = [r for r in res if r["i"] not in bad]
    print(f"dropped {len(bad)} dispersion(s) RocketPy could not build: {sorted(bad)}")
    keys = list(res[0].keys())
    with open("mc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(res)
    print(f"N = {N - len(bad)} dispersed flights per controller (paired)")
    for m in MODES:
        e = np.array([r["err"] for r in res if r["mode"] == m]); tr = np.array([r["travel"] for r in res if r["mode"] == m])
        early = sum(r["deployed_before_burnout"] for r in res if r["mode"] == m)
        print(f"{m:10s} mean {e.mean():+6.1f}  σ {e.std():5.1f}  |err| p90 {np.percentile(abs(e),90):5.1f}  max {abs(e).max():5.1f}  "
              f"within ±30.5 m: {np.mean(abs(e) <= 30.48)*100:5.1f}%  travel med {np.median(tr):4.2f}  early-deploy {early}")
