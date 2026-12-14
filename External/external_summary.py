import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = Path(sys.argv[1]); t = R / "tables"; name = sys.argv[2]
cols = ["participant", "session", "seed", "model", "test_auc"]
A = pd.read_csv(t/"per_fold_from_scores.csv")   # rebuilt from the cached score files (frozen_metrics_per_fold.csv keeps only the last seed run)
out = []; P = lambda *a: out.append(" ".join(str(x) for x in a))
P(f"# External validation summary: {name}"); P()
P("CAVEAT: single-session dataset. Folds are leave-one-PSEUDO-session-out (7 contiguous groups of 5 characters per patient), not real sessions; see PLAN_external.md.")
P(); P("## Coverage (fold results per model and seed; a full run is 56 per seed)"); P("```"); P(A.groupby(["model","seed"],dropna=False).size().unstack("seed").to_string()); P("```"); P()
order = [c for c in ["lda","lda_deriv","xdawn_lda","orig","opt","rate"] if c in set(A.model)]
T = A.groupby(["participant","model"]).test_auc.mean().unstack("model")[order]
P("## Mean held-out AUC per participant (mean over pseudo-sessions and available seeds)"); P("```"); P(T.round(3).to_string()); P("```"); P()
P(f"## Mean over participants (n = {len(T)})"); P("```"); P(T.mean().round(3).to_string()); P("```"); P()
S = A.groupby(["seed","model"]).test_auc.mean().unstack("model"); P("Per-seed mean over all folds:"); P("```"); P(S.round(3).to_string()); P("```"); P()
def cmp(a,b,l):
    d=(T[a]-T[b]).dropna(); p=wilcoxon(d).pvalue if np.any(d!=0) else np.nan
    P(f"- **{l}**: mean diff {d.mean():+.3f} (SD {d.std(ddof=1):.3f}), first model higher in {(d>0).sum()}/{len(d)}, Wilcoxon p = {p:.4f}")
P("## Paired comparisons across participants (n = 8; minimum possible two-sided p = 0.0078; no multiplicity correction)")
for a,b,l in [("opt","lda","optimized SNN - LDA"),("opt","xdawn_lda","optimized SNN - xDAWN+LDA"),("opt","orig","optimized - original SNN"),("opt","rate","optimized - rate-unit control"),("rate","lda","rate-unit control - LDA"),("xdawn_lda","lda","xDAWN+LDA - LDA")]: cmp(a,b,l)
for sd in sorted(A.seed.unique()):
    Ts=A[A.seed==sd].groupby(["participant","model"]).test_auc.mean().unstack("model")
    for a,b in (("opt","lda"),("opt","xdawn_lda")):
        d=(Ts[a]-Ts[b]); P(f"- seed {sd}: {a} - {b}: mean diff {d.mean():+.3f}, higher in {(d>0).sum()}/8, Wilcoxon p = {wilcoxon(d).pvalue:.4f}")
(R/"EXTERNAL_SUMMARY.md").write_text("\n".join(out),encoding="utf-8"); print("\n".join(out))
