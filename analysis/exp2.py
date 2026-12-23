import warnings; warnings.filterwarnings("ignore")
import math
from exp_predictors import truth
from vehicle import *; from refpred import *
print(f"{'case':18s}{'t0':>5s}{'tilt':>6s} | {'rk4_2d':>8s}{'semi2d':>8s}{'semi2d tilt+2deg':>18s}")
for (u, wind) in [(0.0, 0), (1.0, 0), (0.5, 10)]:
    env, f = truth(u, wind); atm = Atmo(env.pressure(ELEV), g=env.gravity(ELEV + 1500)); apo = f.apogee - ELEV
    for t0 in (6.5, 10.0, 15.0, 20.0):
        h0 = f.z(t0)-ELEV; vz = f.vz(t0); vx = math.hypot(f.vx(t0), f.vy(t0)); tilt = math.atan2(vx, vz)
        vx2 = vz*math.tan(tilt + math.radians(2))
        r = [rk4_2d(atm, DRY_MASS, h0, vz, vx, u), semi_analytic_2d(atm, DRY_MASS, h0, vz, vx, u),
             semi_analytic_2d(atm, DRY_MASS, h0, vz, vx2, u)]
        print(f"u={u:.1f} w={wind:+3d}       {t0:5.1f}{math.degrees(tilt):6.1f} | " + "".join(f"{p-apo:+8.1f}" for p in r[:2]) + f"{r[2]-apo:+18.1f}")
