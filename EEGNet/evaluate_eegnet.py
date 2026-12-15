"""Per-participant AUC and paired Wilcoxon of EEGNet versus LDA, xDAWN+LDA, optimized SNN and rate control, from SAVED scores only.
Reads Results/ and External/ (never writes there). Writes EEGNet/results/EEGNET_SUMMARY.md and tables.   python evaluate_eegnet.py"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
ROOT = Path(r"E:\IIT KGP IEEE"); H = ROOT / "EEGNet"; OUT = H / "results"; OUT.mkdir(exist_ok=True)
MODELS = ["eegnet", "lda", "xdawn_lda", "opt", "rate", "orig"]; SEEDS = [42, 123]
SETS = {"BCIAUT_P0 (tuning: SBJ01-02)": ("Frozen_P0_causal_lp", ROOT / "Results" / "Frozen_P0_causal_lp"),
        "BCIAUT_P1": ("Frozen_P1_causal_lp", ROOT / "Results" / "Frozen_P1_causal_lp"),
        "BCIAUT_P2": ("Frozen_P2_causal_lp", ROOT / "Results" / "Frozen_P2_causal_lp"),
        "BNCI2014_008": ("BNCI2014_008", ROOT / "External" / "results" / "BNCI2014_008")}
rows = []
for name, (d, ref) in SETS.items():
    pre = np.load((ref / "cache_preproc" / "preprocessed_2P.npz") if (ref / "cache_preproc" / "preprocessed_2P.npz").exists() and not name.startswith("BNCI")
                  else ROOT / "External" / "preprocessed" / "BNCI2014_008_causal_lp_g7.npz", allow_pickle=False)
    y = pre["y_all"]
    for f in sorted((ref / "scores").glob("*__lda__seed42.npz")):
        stem = f.name.split("__")[0]
        for m in MODELS:
            for s in SEEDS:
                p = (H / "results" / d / "scores" if m == "eegnet" else ref / "scores") / f"{stem}__{m}__seed{s}.npz"
                if not p.exists(): continue
                z = np.load(p); rows.append(dict(set=name, participant=stem.split("_")[0], session=stem.split("_")[1], model=m, seed=s, auc=roc_auc_score(y[z["idx_te"]], z["z_te"])))
A = pd.DataFrame(rows); A.to_csv(OUT / "auc_per_fold_all_models.csv", index=False)
# keep only folds/seeds where EEGNet exists, and compare on exactly those folds
have = A[A.model == "eegnet"][["set", "participant", "session", "seed"]]
A = A.merge(have, on=["set", "participant", "session", "seed"])
P = A.groupby(["set", "participant", "model"]).auc.mean().unstack("model")
P.to_csv(OUT / "participant_auc.csv")
def stats(sub, label):
    out = [f"### {label} (n = {len(sub)} participants)", "", "| participant | " + " | ".join(m for m in MODELS if m in sub) + " |", "|---|" + "---:|" * len([m for m in MODELS if m in sub])]
    for p, r in sub.iterrows(): out.append(f"| {p[1]} | " + " | ".join(f"{r[m]:.3f}" for m in MODELS if m in sub) + " |")
    out.append("| **mean** | " + " | ".join(f"**{sub[m].mean():.3f}**" for m in MODELS if m in sub) + " |"); out += ["", "Paired Wilcoxon over participants (EEGNet minus other; descriptive, no multiplicity correction):", "",
                                                                                                         "| vs | mean diff | EEGNet higher | Wilcoxon p |", "|---|---:|---:|---:|"]
    for m in ("lda", "xdawn_lda", "opt", "rate", "orig"):
        if m not in sub: continue
        d = (sub["eegnet"] - sub[m]).dropna().values
        pv = wilcoxon(d).pvalue if len(d) >= 6 and np.any(d != 0) else float("nan")
        out.append(f"| {m} | {d.mean():+.3f} | {int((d > 0).sum())}/{len(d)} | {pv:.4f} |")
    return out + [""]
md = ["# EEGNet baseline: held-out ROC-AUC", "", "Per participant: mean over held-out sessions and the available seeds; only folds/seeds that EEGNet has finished are used for every model. Source: saved scores. Plan: PLAN_eegnet.md.", ""]
unseen = P.loc[[i for i in P.index if i[0] in ("BCIAUT_P1", "BCIAUT_P2")]] if len(P) else P
if len(unseen): md += stats(unseen, "13 unseen BCIAUT-P300 participants (SBJ03-SBJ15)")
for k in ("BNCI2014_008", "BCIAUT_P0 (tuning: SBJ01-02)"):
    if k in P.index.get_level_values(0): md += stats(P.loc[[i for i in P.index if i[0] == k]], f"{k} (8 ALS patients)" if k.startswith("BNCI") else f"{k}; reported separately")
(OUT / "EEGNET_SUMMARY.md").write_text("\n".join(md), encoding="utf-8"); print("\n".join(md))
