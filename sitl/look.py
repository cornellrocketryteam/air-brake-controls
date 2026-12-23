import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np
from harness import run, Disp, LOG_COLS
kw = eval("dict(" + sys.argv[1] + ")"); mode = sys.argv[2] if len(sys.argv) > 2 else "predictor"
r, L = run(mode, Disp(**kw))
print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k in ("err", "err_geo", "travel", "u_max", "s_final")})
for row in L[(L[:, 0] >= 5.5)][::10]:
    print("  " + " ".join(f"{c}={v:.2f}" for c, v in zip(LOG_COLS, row) if c in ("t","h_true","vz_true","vz_est","tilt_true","tilt_est","s","u_cmd","u_act","pred","armed")))
