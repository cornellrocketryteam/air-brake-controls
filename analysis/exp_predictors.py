import warnings; warnings.filterwarnings("ignore")
import math, time, numpy as np
from rocketpy import Flight
from vehicle import *
from refpred import *

def truth(u, wind=0.0, incl=84.0):
    env = make_env()
    if wind: env.set_atmospheric_model(type="custom_atmosphere", wind_u=wind, wind_v=0)
    r = make_rocket(make_motor(thrust=3200.0))
    def ctl(t, fs, st, h, o, ab): ab.deployment_level = u if t >= BURN else 0.0
    r.add_air_brakes(drag_coefficient_curve=lambda uu, M: kflap(M) * uu ** N_EXP, controller_function=ctl,
                     sampling_rate=20, clamp=True, override_rocket_drag=False)
    f = Flight(rocket=r, environment=env, rail_length=15, inclination=incl, heading=0,
               terminate_on_apogee=True, time_overshoot=False)
    return env, f

if __name__ == "__main__":
    print("errors = predicted − RocketPy truth apogee (m). Truth state fed in, no sensor noise.")
    print(f"{'case':22s}{'t0':>5s}{'h0':>7s}{'vz0':>7s}{'tilt':>6s} | {'closed':>8s}{'semi10':>8s}{'semi25':>8s}{'rk4vert':>8s}{'rk4_2d':>8s}{'old_euler':>10s}")
    for (u, wind) in [(0.0, 0), (0.5, 0), (1.0, 0), (0.5, 10), (0.5, -10)]:
        env, f = truth(u, wind)
        atm = Atmo(env.pressure(ELEV), g=env.gravity(ELEV + 1500))
        apo = f.apogee - ELEV
        for t0 in (6.5, 10.0, 15.0, 20.0):
            h0 = f.z(t0) - ELEV; vz = f.vz(t0); vx = math.hypot(f.vx(t0), f.vy(t0))
            tilt = math.degrees(math.atan2(vx, vz))
            # old controller_in_rust_v3 predictor, ported 1:1 (Euler dt=.01, tilt=0, AIRBRAKE_CD=0.3 area model) for reference
            row = [closed_form(atm, DRY_MASS, h0, vz, u), semi_analytic(atm, DRY_MASS, h0, vz, u, dv=10),
                   semi_analytic(atm, DRY_MASS, h0, vz, u, dv=25), rk4_vertical(atm, DRY_MASS, h0, vz, u),
                   rk4_2d(atm, DRY_MASS, h0, vz, vx, u)]
            print(f"u={u:.1f} wind={wind:+3d}     {t0:5.1f}{h0:7.0f}{vz:7.1f}{tilt:6.1f} | " + "".join(f"{p-apo:+8.1f}" for p in row))
        print(f"   truth apogee AGL {apo:.1f}")
