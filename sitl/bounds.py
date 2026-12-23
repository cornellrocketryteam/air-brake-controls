import warnings; warnings.filterwarnings("ignore")
import csv, numpy as np
from multiprocessing import Pool
import sys; sys.argv = ["mc.py", "150"]
from mc import DISPS
from harness import run
BAD = {16, 145, 146}
def job(a):
    i, m = a; r, _ = run(m, DISPS[i]); return i, m, r["err"]
if __name__ == "__main__":
    with Pool(2) as p: res = p.map(job, [(i, m) for i in range(len(DISPS)) if i not in BAD for m in ("fixed0", "fixed1")], chunksize=4)
    with open("bounds.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["i", "mode", "err"]); w.writerows(res)
    print("done", len(res))
