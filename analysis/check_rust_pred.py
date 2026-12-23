import warnings; warnings.filterwarnings("ignore")
import math, abpy
from exp_predictors import truth
from vehicle import *; from refpred import *
worst = 0
for (u, wind) in [(0.0, 0), (0.5, 0), (1.0, 0), (0.5, 10), (0.5, -10), (1.0, 15)]:
    env, f = truth(u, wind); p0 = env.pressure(ELEV); apo = f.apogee - ELEV
    errs = []
    for t0 in (6.5, 8, 10, 13, 16, 20, 24):
        if f.vz(t0) <= 0: continue
        vz = f.vz(t0); Va = f.free_stream_speed(t0); tilt = math.degrees(math.acos(min(1, vz / Va)))
        r = abpy.predict_apogee(p0, f.z(t0) - ELEV, vz, tilt, u, 1.0)
        errs.append(r - apo); worst = max(worst, abs(r - apo))
    print(f"u={u} wind={wind:+d}: Rust predictor − RocketPy truth (m):", " ".join(f"{e:+.1f}" for e in errs))
print("worst |err| = %.1f m" % worst)
