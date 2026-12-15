"""Progress of the EEGNet run: finished folds per dataset and seed, last log line, rough ETA.  python status.py"""
from pathlib import Path
import time, re
H = Path(r"E:\IIT KGP IEEE\EEGNet"); R = H / "results"
N = {"Frozen_P1_causal_lp": 56, "BNCI2014_008": 56, "Frozen_P2_causal_lp": 35, "Frozen_P0_causal_lp": 14}
tot = done = 0
for d, n in N.items():
    for s in (42, 123):
        k = len(list((R / d / "scores").glob(f"*__eegnet__seed{s}.npz"))) if (R / d / "scores").exists() else 0
        print(f"{d:22s} seed {s:3d}: {k:3d}/{n}"); tot += n; done += k
print(f"TOTAL {done}/{tot} folds ({100 * done / tot:.0f}%)")
log = H / "run_all.log"
if log.exists():
    lines = log.read_text(errors="ignore").splitlines(); print("last log line:", lines[-1] if lines else "-")
    print("log last modified:", time.strftime("%H:%M:%S", time.localtime(log.stat().st_mtime)), "| now", time.strftime("%H:%M:%S"))
    if any("ALL DONE" in l for l in lines[-3:]): print("STATUS: finished")
