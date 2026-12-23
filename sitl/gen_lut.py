"""Generate approach-2 answer table u*(h, v_z, s) → controller_in_rust_v3/lut/ustar_h_v_s.bin

Physics = the onboard predictor (via abpy), so the table contains nothing the predictor doesn't.
Tilt is not a dimension: a nominal tilt-vs-v_z profile from a no-wind RocketPy flight is baked in.
Frozen at generation: target, mass, C_D table, pad pressure (site), launch angle (via tilt).
Usage: python gen_lut.py  [then rebuild abpy / firmware]
"""
import sys, os, warnings, time, numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import abpy
from rocketpy import Flight
from vehicle import make_env, make_motor, make_rocket, ELEV, BURN

CRATE = os.path.join(os.path.dirname(__file__), "..", "controller_in_rust_v4")
H = np.arange(64) * 50.0; V = np.arange(66) * 5.0; S = 0.5 + np.arange(16) * 0.1   # must match lut.rs
TARGET = 3048.0
RETRACT_TILT_DEG = 6.0 + 30.0   # nominal 84° rail + 30° gate, in tilt-from-vertical terms (frozen)

def nominal_tilt_profile():
    env = make_env(); r = make_rocket(make_motor(thrust=3200.0))
    f = Flight(rocket=r, environment=env, rail_length=15, inclination=84, heading=0, terminate_on_apogee=True)
    ts = np.linspace(BURN, f.apogee_time - 0.2, 300)
    vz = np.array([f.vz(t) for t in ts]); va = np.array([f.free_stream_speed(t) for t in ts])
    tilt = np.degrees(np.arccos(np.clip(vz / va, -1, 1)))
    o = np.argsort(vz); return env.pressure(ELEV), vz[o], tilt[o]

if __name__ == "__main__":
    p_pad, vz_nom, tilt_nom = nominal_tilt_profile()
    t0 = time.time(); out = np.zeros((len(H), len(V), len(S)), dtype=np.uint16); preds = 0
    for ih, h in enumerate(H):
        for iv, v in enumerate(V):
            tilt = float(np.interp(v, vz_nom, tilt_nom))      # clamps to end values outside range
            for js, s in enumerate(S):
                u, apo, n, st = abpy.solve_u_star(p_pad, float(h), float(v), tilt, float(s), TARGET, 14, RETRACT_TILT_DEG)
                preds += n
                out[ih, iv, js] = int(round(min(max(u, 0.0), 1.0) * 65535))
    path = os.path.join(CRATE, "lut", "ustar_h_v_s.bin")
    out.astype("<u2").tofile(path)
    np.savez(os.path.join(os.path.dirname(__file__), "lut_meta.npz"), p_pad=p_pad, vz_nom=vz_nom, tilt_nom=tilt_nom)
    print(f"wrote {path}: {out.nbytes} bytes, {out.size} cells, {preds} predictor calls, {time.time()-t0:.1f} s")
    print(f"pad pressure {p_pad:.0f} Pa; nominal tilt at v_z=250: {np.interp(250, vz_nom, tilt_nom):.1f}°, at 100: {np.interp(100, vz_nom, tilt_nom):.1f}°")
