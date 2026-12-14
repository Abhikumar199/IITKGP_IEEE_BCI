"""Pool every result into one markdown file. Run from anywhere:  python overnight_summary.py  [results_root]"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/e/IIT KGP IEEE/Results")
PH = ["Frozen_P0_causal_lp", "Frozen_P1_causal_lp", "Frozen_P2_causal_lp"]
DEV = ["SBJ01", "SBJ02"]
out = []; P = lambda *a: out.append(" ".join(str(x) for x in a))

main, extra, base = [], [], []
for d in PH:
    t = ROOT / d / "tables"
    if (t / "frozen_metrics_per_fold.csv").exists(): main.append(pd.read_csv(t / "frozen_metrics_per_fold.csv"))
    for f in sorted(glob.glob(str(t / "extra_*.csv"))): extra.append(pd.read_csv(f))
    if (t / "baselines_per_fold.csv").exists(): base.append(pd.read_csv(t / "baselines_per_fold.csv"))
M = pd.concat(main)[["participant", "session", "seed", "model", "test_auc"]]
parts = []
if extra:
    E = pd.concat(extra)[["participant", "session", "seed", "model", "test_auc"]]; parts.append(E)
parts.append(M)
A = pd.concat(parts)
if base:
    B = pd.concat(base); B = B[B.model != "lda"].assign(seed=np.nan)[["participant", "session", "seed", "model", "test_auc"]]; A = pd.concat([A, B])
A["model"] = A.model.replace({"lda_deriv": "lda_deriv", "xdawn_lda": "xdawn_lda"})

P("# Overnight summary"); P()
cov = A.groupby(["model", "seed"], dropna=False).size().unstack("seed")
P("## Coverage (fold results per model and seed; a full run is 105 per seed)"); P("```"); P(cov.to_string()); P("```"); P()
T = A.groupby(["participant", "model"]).test_auc.mean().unstack("model")          # mean over sessions, then seeds
order = [c for c in ["lda", "lda_deriv", "xdawn_lda", "orig", "abl", "opt", "rate"] if c in T.columns]
T = T[order]; P("## Mean held-out AUC per participant (mean over sessions and available seeds)"); P("```"); P(T.round(3).to_string()); P("```"); P()
U = T.drop(index=[d for d in DEV if d in T.index])
P(f"## Unseen participants (n = {len(U)}), mean AUC"); P("```"); P(U.mean().round(3).to_string()); P("```"); P()
def cmp(a, b, label):
    if a not in U or b not in U: return
    d = (U[a] - U[b]).dropna()
    if len(d) < 6: P(f"- {label}: only {len(d)} participants with both models, skipped"); return
    p = wilcoxon(d).pvalue if np.any(d != 0) else np.nan
    P(f"- **{label}**: mean diff {d.mean():+.3f} (SD {d.std(ddof=1):.3f}), first model higher in {(d > 0).sum()}/{len(d)}, Wilcoxon p = {p:.4f}")
P("## Paired comparisons across participants (descriptive when n is small; no multiplicity correction applied here)")
for a, b, l in [("opt", "lda", "optimized SNN - LDA"), ("opt", "xdawn_lda", "optimized SNN - xDAWN+LDA"), ("opt", "orig", "optimized - original SNN"),
                ("abl", "orig", "READOUT ALONE: original+per-step readout - original"), ("opt", "abl", "EVERYTHING ELSE: optimized - original+per-step readout"),
                ("abl", "lda", "original+per-step readout - LDA"), ("opt", "rate", "SPIKING vs NON-SPIKING: optimized - rate-unit control"), ("rate", "lda", "rate-unit control - LDA")]:
    cmp(a, b, l)
P(); P("## How to read the new rows")
P("- `abl` = original two-layer Adaptive-LIF with only the readout changed to per-step. If `abl - orig` is most of `opt - orig`, the readout is the main cause, as the diagnosis claims.")
P("- `rate` = frozen optimized model with graded non-spiking units (same input, time constants, readout, training). If `opt - rate` is near zero, the gain does not depend on spiking; say so.")
Path(ROOT / "OVERNIGHT_SUMMARY.md").write_text("\n".join(out), encoding="utf-8"); print("\n".join(out)); print("\nwritten to", ROOT / "OVERNIGHT_SUMMARY.md")
