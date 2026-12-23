import warnings; warnings.filterwarnings("ignore")
import math, numpy as np
from exp_predictors import truth
from vehicle import *; from refpred import *
# (1) 2D predictor with AIRSPEED tilt (what a body-axis attitude estimate gives) in wind
for wind in (10, -10, 15):
    env, f = truth(0.5, wind); atm = Atmo(env.pressure(ELEV), g=env.gravity(ELEV+1500)); apo = f.apogee-ELEV
    out=[]
    for t0 in (6.5, 10, 15, 20):
        vz = f.vz(t0); Va = f.free_stream_speed(t0); vxa = math.sqrt(max(Va**2 - vz**2, 0))
        out.append(semi_analytic_2d(atm, DRY_MASS, f.z(t0)-ELEV, vz, vxa, 0.5) - apo)
    print("wind %+d  2D semi w/ airspeed tilt, err at t0=6.5/10/15/20:" % wind, " ".join("%+.1f" % e for e in out))
# (2) Illinois root solve: predictions needed for |apogee(u)-target| < 1 m
env, f = truth(0.0, 0); atm = Atmo(env.pressure(ELEV), g=env.gravity(ELEV+1500))
def solve(h, vz, vx, target=3048.0, maxpred=6):
    P = lambda u: semi_analytic_2d(atm, DRY_MASS, h, vz, vx, u)
    a, fa = 0.0, P(0.0) - target; n = 1
    if fa <= 0: return 0.0, n, fa
    b, fb = 1.0, P(1.0) - target; n += 1
    if fb >= 0: return 1.0, n, fb
    side = 0
    while n < maxpred:
        c = (a*fb - b*fa) / (fb - fa); fc = P(c) - target; n += 1
        if fc * fb < 0: a, fa = b, fb; side_flag = 0
        else: fa *= 0.5
        b, fb = c, fc
        if abs(fc) < 0.5: break
    return b, n, fb
for t0 in (6.5, 8, 10, 12, 15, 18):
    vz = f.vz(t0); vx = math.hypot(f.vx(t0), f.vy(t0)); h = f.z(t0)-ELEV
    for mp in (4, 5, 6, 8):
        u, n, r = solve(h, vz, vx, maxpred=mp)
        print(f"t0={t0:4.1f} maxpred={mp}: u*={u:.4f} preds={n} residual={r:+.2f} m")
