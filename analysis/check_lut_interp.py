import numpy as np, abpy
import os
T = np.fromfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "controller_in_rust_v4", "lut", "ustar_h_v_s.bin"), dtype="<u2").reshape(64, 66, 16) / 65535.0
meta = np.load("sitl/lut_meta.npz"); p_pad = float(meta["p_pad"])
def ax(x, mn, st, n):
    t = np.clip((x - mn) / st, 0, n - 1); i = min(int(t), n - 2); return i, t - i
def look(h, v, s):
    (ih, fh), (iv, fv), (js, fs) = ax(h, 0, 50, 64), ax(v, 0, 5, 66), ax(s, .5, .1, 16)
    c = T[ih:ih+2, iv:iv+2, js:js+2]
    w = np.einsum('i,j,k->ijk', [1-fh, fh], [1-fv, fv], [1-fs, fs]); return float((c*w).sum())
rng = np.random.default_rng(1); errs = []
while len(errs) < 3000:
    h, v, s = rng.uniform(700, 2900), rng.uniform(30, 260), rng.uniform(0.7, 1.4)
    tilt = float(np.interp(v, meta["vz_nom"], meta["tilt_nom"]))
    u, apo, n, st = abpy.solve_u_star(p_pad, h, v, tilt, s, 3048.0, 14, 36.0)
    if st != "Interior": continue
    ul = look(h, v, s)
    errs.append((ul - u, abpy.predict_apogee(p_pad, h, v, tilt, ul, s, 36.0) - 3048.0, v))
e = np.array(errs)
print("interior states: %d" % len(e))
print("|Δu|  p50 %.4f  p95 %.4f  max %.4f" % tuple(np.percentile(abs(e[:,0]), [50, 95, 100])))
print("apogee error from interpolation (m): p50 %.2f  p95 %.2f  max %.2f" % tuple(np.percentile(abs(e[:,1]), [50, 95, 100])))
