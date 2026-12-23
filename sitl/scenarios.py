"""Named one-at-a-time scenarios (sensor noise on, everything else nominal)."""
import warnings; warnings.filterwarnings("ignore")
import sys, csv
from multiprocessing import Pool
from harness import run, Disp
MODES = ["old", "predictor", "predictor_T", "lut3d", "lut2d"]
CASES = {
    "nominal": Disp(),
    "wind 10 m/s": Disp(wind_speed=10, wind_dir_deg=90),
    "launch 80°": Disp(inclination=80),
    "flap C_D −30%": Disp(flap_k_scale=0.7),
    "flap C_D +30%": Disp(flap_k_scale=1.3),
    "body C_D +10%": Disp(body_cd_scale=1.1),
    "mass +2 kg": Disp(mass=54.62),
    "hot day +25 K": Disp(dT=25),
    "thrust +3%": Disp(thrust_scale=1.03),
    "burn 6.3 s (> MAV timer)": Disp(burn=6.3),
    "accel bias +0.5 m/s² axial": Disp(acc_bias=(0, 0, 0.5)),
    "mechanism 1.0/s": Disp(mech_rate=1.0),
    "GPS 1 Hz clock (FSW today)": Disp(clock="gps"),
    "pad temp set 5 K wrong (pred_T)": Disp(dT=25, pad_temp_err=5),
}
def job(a):
    name, mode = a; r, _ = run(mode, CASES[name]); return name, mode, r["err"], r["travel"], r["deployed_before_burnout"], r["err_geo"]
if __name__ == "__main__":
    jobs = [(n, m) for n in CASES for m in MODES]
    with Pool(2) as p: res = p.map(job, jobs)
    tab = {(n, m): (e, t, b, g) for n, m, e, t, b, g in res}
    with open("scenarios.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["case"] + [f"{m}_err" for m in MODES] + [f"{m}_travel" for m in MODES])
        for n in CASES: w.writerow([n] + [f"{tab[n,m][0]:.1f}" for m in MODES] + [f"{tab[n,m][1]:.2f}" for m in MODES])
    print(f"{'case':30s}" + "".join(f"{m:>16s}" for m in MODES))
    for n in CASES:
        print(f"{n:30s}" + "".join(f"{tab[n,m][0]:+8.1f} ({tab[n,m][1]:4.1f}){'!' if tab[n,m][2] else ' '}" for m in MODES))
    print("geometric error, hot day +25 K:", {m: round(tab['hot day +25 K', m][3], 1) for m in MODES})
    print("(INDICATED apogee error m, (flap travel Σ|Δu|), ! = flaps moved before true burnout)")
