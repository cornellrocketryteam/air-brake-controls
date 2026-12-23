import csv, numpy as np
from collections import defaultdict
mc = [r for r in csv.DictReader(open("mc.csv"))]
bd = defaultdict(dict)
for r in csv.DictReader(open("bounds.csv")): bd[int(r["i"])][r["mode"]] = float(r["err"])
E = defaultdict(dict); TR = defaultdict(dict); DT = {}
for r in mc:
    i = int(r["i"]); E[r["mode"]][i] = float(r["err"]); TR[r["mode"]][i] = float(r["travel"]); DT[i] = float(r["dT"])
ids = sorted(bd)
under = [i for i in ids if bd[i]["fixed0"] < 0]; over = [i for i in ids if bd[i]["fixed1"] > 0]
feas = [i for i in ids if i not in under and i not in over]
print(f"{len(ids)} flights: {len(feas)} reachable, {len(under)} undershoot even retracted, {len(over)} overshoot even fully open")
print(f"ballistic (u=0) indicated overshoot: median {np.median([bd[i]['fixed0'] for i in ids]):+.0f} m, range {min(bd[i]['fixed0'] for i in ids):+.0f}..{max(bd[i]['fixed0'] for i in ids):+.0f}")
print("\nREACHABLE flights only (indicated apogee error, m):")
for m in ["old", "predictor", "predictor_T", "lut3d", "lut2d"]:
    e = np.array([E[m][i] for i in feas]); t = np.array([TR[m][i] for i in feas])
    print(f"  {m:11s} mean {e.mean():+6.1f}  σ {e.std():5.1f}  p90|e| {np.percentile(abs(e),90):5.1f}  max|e| {abs(e).max():5.1f}  within ±30.5 m {np.mean(abs(e)<=30.48)*100:5.1f}%  travel med {np.median(t):.2f}")
d = np.array([abs(E['predictor'][i]) - abs(E['lut3d'][i]) for i in feas])
print(f"\npaired |e_pred| − |e_lut3d| (same flights, both without pad T): mean {d.mean():+.1f} m, predictor better in {np.mean(d<0)*100:.0f}%")
# bias vs launch-day temperature for ISA-only controllers
x = np.array([DT[i] for i in feas]); y = np.array([E['predictor'][i] for i in feas])
print(f"predictor (no pad T) error vs ΔT: slope {np.polyfit(x, y, 1)[0]:+.2f} m/K")
