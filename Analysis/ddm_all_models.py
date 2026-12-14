"""Speller accuracy and drift-diffusion analysis for ALL models and ALL participants, from the saved held-out scores.

Run from Analysis/:   python ddm_all_models.py
No SNN is trained and torch is not needed. Every function that does the real work (LLR calibration, trial table, speller blocks,
DDM likelihood fit, policy simulation) is loaded unchanged from Code_Final_V_5P.ipynb, as in transfer_optimized_to_ddm.py.

What it does, per phase folder (Frozen_P0/P1/P2_causal_lp), per model, per seed, per fold (held-out session):
  1. loads z_ca (calibration-block scores) and z_te (held-out scores) from <phase>/scores/<participant>_S<nn>__<model>__seed<s>.npz;
  2. calibrates to log-likelihood-ratio increments with calibration blocks ONLY, in two ways:
       gauss : equal-variance Gaussian LLR (V5 fit_llr on the raw scores), as in the original pipeline;
       rank  : scores first mapped to normal scores through their calibration-block empirical CDF, then the same LLR.
               Extreme scores cannot distort it, which matters for models with unbounded outputs;
  3. builds the (block, object) trial table from HELD-OUT epochs only (build_trials raises on any epoch without held-out evidence);
  4. eight-way speller accuracy after 1..5 repetitions, area under that curve, accuracy with all repetitions;
  5. DDM fit (target/non-target drift, boundary) at theta = 3, empirical and predicted decision time, speed-accuracy sweep;
  6. participant-level statistics (sessions and seeds averaged first, then paired Wilcoxon over participants, Holm within a family).

Environment variables (all optional):
  DDM_ROOT    ../Results                 DDM_OUT     <root>/DDM_All_Models
  DDM_PHASES  Frozen_P0_causal_lp,Frozen_P1_causal_lp,Frozen_P2_causal_lp
  DDM_MODELS  lda,xdawn_lda,orig,abl,opt,rate        DDM_SEEDS  42,123        DDM_CALIB  gauss,rank
  DDM_DEV     SBJ01,SBJ02   (development participants, reported separately from the unseen group)
  DDM_FILTER  causal_lp     (every phase manifest must say this; guards against mixing preprocessing)
  DDM_V5      Code_Final_V_5P.ipynb      DDM_RESUME  1 (reuse finished phase tables)
"""
import os, sys, json, ast, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, wilcoxon
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
E = lambda k, d: os.environ.get(k, d)
ROOT = Path(E("DDM_ROOT", "../Results")); OUT = Path(E("DDM_OUT", str(ROOT / "DDM_All_Models")))
PHASES = [p for p in E("DDM_PHASES", "Frozen_P0_causal_lp,Frozen_P1_causal_lp,Frozen_P2_causal_lp").split(",") if p]
MODELS = [m for m in E("DDM_MODELS", "lda,xdawn_lda,orig,abl,opt,rate").split(",") if m]
SEEDS = [int(s) for s in E("DDM_SEEDS", "42,123").split(",") if s]
CALIBS = [c for c in E("DDM_CALIB", "gauss,rank").split(",") if c]
DEV = [d for d in E("DDM_DEV", "SBJ01,SBJ02").split(",") if d]
FILTER = E("DDM_FILTER", "causal_lp"); V5_NB = Path(E("DDM_V5", "Code_Final_V_5P.ipynb")); RESUME = E("DDM_RESUME", "1") == "1"
TAB, FIG = OUT / "tables", OUT / "figures"
for d in (TAB, FIG): d.mkdir(parents=True, exist_ok=True)
assert set(CALIBS) <= {"gauss", "rank"} and set(MODELS) >= {"lda"}, "DDM_MODELS must include lda; DDM_CALIB is gauss and/or rank"

# ------------------------------------------------------------------ constants (V5 cell 1) and V5 functions
SEED, N_OBJ, ES_FRAC, CAL_FRAC = 42, 8, 0.15, 0.15
THETA_REF, THETAS, RCOM = 3.0, [0.5, 1, 1.5, 2, 3, 4, 5, 6], 5      # RCOM: repetitions common to every block, used for every speller curve
if not V5_NB.exists(): sys.exit(f"MISSING FILE: {V5_NB.resolve()} (run from the Analysis folder)")
_nb = json.loads(V5_NB.read_bytes().decode("utf-8"))
V5 = {i: "".join(c["source"]) for i, c in enumerate(_nb["cells"]) if c["cell_type"] == "code"}

def take(src, names):
    keep = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in keep} == set(names), f"notebook cell changed: {set(names) - {n.name for n in keep}} not found"
    exec(compile(ast.Module(body=keep, type_ignores=[]), "<V5 cell>", "exec"), globals())
take(V5[19], ["fit_llr", "build_trials", "blocks_of"])
take(V5[23], ["ddm_tables", "run_policy", "fit_ddm", "ddm_predict", "empirical"])
_c10 = V5[10]; FOLD_SRC = _c10[_c10.index("folds = {}"):_c10.index("def fold_name")]

def rank_map(z, ref):
    """normal scores of z through the empirical CDF of the calibration scores `ref` (calibration blocks only)"""
    s = np.sort(np.asarray(ref, float)); u = (np.searchsorted(s, np.asarray(z, float), side="right") + 0.5) / (len(s) + 1)
    return norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))

# ------------------------------------------------------------------ one phase
def run_phase(ph):
    G = globals(); pdir = ROOT / ph
    man = json.loads((pdir / "RUN_MANIFEST.json").read_text()) if (pdir / "RUN_MANIFEST.json").exists() else {}
    if man.get("filter") != FILTER: sys.exit(f"{ph}: manifest filter is {man.get('filter')!r}, expected {FILTER!r}. Not mixing preprocessing pipelines.")
    z = np.load(pdir / "cache_preproc" / "preprocessed_2P.npz", allow_pickle=False)
    for n in ("y_all", "ev_all", "blk_all", "subj_all", "sess_all", "rep_all"): G[n] = z[n]
    G["SUBJECTS"] = [str(s) for s in z["subjects"]]; G["SEED"], G["ES_FRAC"], G["CAL_FRAC"] = SEED, ES_FRAC, CAL_FRAC
    exec(FOLD_SRC, G); folds, run_keys = G["folds"], list(G["folds"])
    assert SUBJECTS == man.get("participants", SUBJECTS), f"{ph}: participants differ from the manifest"
    HELD = np.zeros(len(y_all), bool)
    for k in run_keys: HELD[folds[k]["te"]] = True
    HO = np.where(HELD)[0]
    stem = lambda k: f"{SUBJECTS[k[0]]}_S{k[1] + 1:02d}"
    rows, sweeps, spread = [], [], []
    for model in MODELS:
        for seed in SEEDS:
            raw = {}
            for key in run_keys:
                f = pdir / "scores" / f"{stem(key)}__{model}__seed{seed}.npz"
                if not f.exists(): sys.exit(f"MISSING SCORES: {f}\nNothing was guessed or substituted.")
                d = np.load(f); fo = folds[key]
                assert np.array_equal(d["idx_te"], fo["te"]), f"{f.name}: held-out indices differ from the fold definition"
                assert len(d["z_ca"]) == len(fo["ca"]) and len(d["z_te"]) == len(fo["te"]), f"{f.name}: score lengths differ from the fold"
                assert np.isfinite(d["z_ca"]).all() and np.isfinite(d["z_te"]).all(), f"{f.name}: non-finite scores"
                raw[key] = (d["z_ca"].astype(float), d["z_te"].astype(float))
            for calib in CALIBS:
                llr, dp = np.full(len(y_all), np.nan), {}
                for key in run_keys:
                    fo = folds[key]; zc, zt = raw[key]
                    if calib == "rank": zc, zt = rank_map(zc, raw[key][0]), rank_map(zt, raw[key][0])
                    gain, mid, d_ = fit_llr(zc, y_all[fo["ca"]])                      # calibration blocks only
                    llr[fo["te"]] = gain * (zt - mid); dp[key] = float(d_)
                assert np.isfinite(llr[HELD]).all() and not np.isfinite(llr[~HELD]).any()
                tr = build_trials(HO, llr[HO]); blocks = blocks_of(tr); r_full = min(b["Rb"] for b in blocks)
                n_short = sum(b["Rb"] < RCOM for b in blocks)
                if n_short and (model, seed, calib) == (MODELS[0], SEEDS[0], CALIBS[0]): print(f"{ph}: {n_short} of {len(blocks)} blocks have fewer than {RCOM} repetitions (minimum {r_full}); speller accuracy after r repetitions uses the blocks that have at least r", flush=True)
                for key in run_keys:
                    fo = folds[key]; d_ = dp[key]; zt = raw[key][1]
                    msk = (tr["subj"] == key[0]) & (tr["sess"] == key[1])
                    inc, valid, R, y = tr["inc"][msk], tr["valid"][msk], tr["R"][msk], tr["y"][msk]
                    cum = np.cumsum(np.where(valid, inc, 0.0), axis=1)
                    sb = [b for b in blocks if b["subj"] == key[0] and b["sess"] == key[1]]
                    curve = np.array([np.mean([b["cum"][:, r - 1].argmax() == b["tgt"] for b in sb if b["Rb"] >= r]) if any(b["Rb"] >= r for b in sb) else np.nan
                                      for r in range(1, RCOM + 1)])                    # accuracy after r repetitions over the blocks that have r
                    row = dict(phase=ph, model=model, seed=seed, calib=calib, subject=SUBJECTS[key[0]], session=key[1] + 1,
                               auc=roc_auc_score(y_all[fo["te"]], zt), dprime=d_, max_abs_score=float(np.abs(zt).max()), sd_score=float(zt.std()),
                               **{f"acc_r{r}": curve[r - 1] for r in range(1, RCOM + 1)}, aurc=np.nanmean(curve),
                               n_blocks=len(sb), n_blocks_ge5=sum(b["Rb"] >= RCOM for b in sb),
                               final_acc=np.mean([b["cum"][:, -1].argmax() == b["tgt"] for b in sb]), n_trials=len(y), ddm_status="ok")
                    if d_ <= 0.02:                                                    # no usable evidence: speller accuracy is reported, the DDM is not fitted
                        row.update(ddm_status="d_nonpositive", ddm_suspect=1); rows.append(row); continue
                    emp, ch, dec, rt = empirical(cum, R, y, THETA_REF)
                    w = np.where(valid, inc, 0.0) / d_
                    v_mom = (w[valid & (y == 1)[:, None]].mean(), w[valid & (y == 0)[:, None]].mean())
                    vT, vN, a_fit, nll = fit_ddm(y, ch, rt, v_mom, THETA_REF / d_)
                    pred = ddm_predict(vT, vN, a_fit, R, y)
                    row.update(v_target=vT, v_nontarget=vN, drift_sep=vT - vN, a_fit=a_fit, a_policy=THETA_REF / d_, decision_reps=emp["rt"], pred_decision_reps=pred["rt"],
                               hit=emp["hit"], fa=emp["fa"], bacc=emp["bacc"], timeout=emp["timeout"],
                               ddm_suspect=int(max(abs(vT), abs(vN)) > 5 or not (1 / 3 < a_fit / (THETA_REF / d_) < 3)))
                    rows.append(row)
                    for th in THETAS:
                        e = empirical(cum, R, y, th)[0]; p = ddm_predict(vT, vN, th / d_, R, y)
                        sweeps.append(dict(phase=ph, model=model, seed=seed, calib=calib, subject=SUBJECTS[key[0]], session=key[1] + 1, theta=th,
                                           emp_bacc=e["bacc"], emp_rt=e["rt"], pred_bacc=p["bacc"], pred_rt=p["rt"]))
                print(f"{ph}: {model} seed {seed} {calib} done (trials {len(tr['R'])}, blocks {len(blocks)}, min repetitions {r_full})", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(sweeps)

frames, sweeps = [], []
for ph in PHASES:
    f1, f2 = TAB / f"phase_{ph}_folds.csv", TAB / f"phase_{ph}_sweep.csv"
    if RESUME and f1.exists() and f2.exists():
        a, b = pd.read_csv(f1), pd.read_csv(f2)
        if "n_blocks_ge5" in a.columns and set(MODELS) <= set(a.model) and set(SEEDS) <= set(a.seed) and set(CALIBS) <= set(a.calib): print(f"{ph}: reusing {f1.name}"); frames.append(a); sweeps.append(b); continue
    a, b = run_phase(ph); a.to_csv(f1, index=False); b.to_csv(f2, index=False); frames.append(a); sweeps.append(b)
FOLD = pd.concat(frames, ignore_index=True); SWEEP = pd.concat(sweeps, ignore_index=True)
FOLD = FOLD[FOLD.model.isin(MODELS) & FOLD.seed.isin(SEEDS) & FOLD.calib.isin(CALIBS)]; SWEEP = SWEEP[SWEEP.model.isin(MODELS) & SWEEP.seed.isin(SEEDS) & SWEEP.calib.isin(CALIBS)]
FOLD.to_csv(TAB / "per_fold_per_seed.csv", index=False); SWEEP.to_csv(TAB / "speed_accuracy_sweep.csv", index=False)

# ------------------------------------------------------------------ participant-level tables
FIT_COLS = ["v_target", "v_nontarget", "drift_sep", "a_fit", "pred_decision_reps"]
D = FOLD.copy(); D.loc[D.ddm_suspect.fillna(1) == 1, FIT_COLS] = np.nan            # poorly identified fits never enter a DDM-parameter statistic
METRICS = ["auc", "dprime", "acc_r1", "acc_r3", "acc_r5", "aurc", "final_acc", "bacc", "decision_reps", "drift_sep", "v_target", "v_nontarget", "a_fit"]
SES = D.groupby(["calib", "model", "subject", "session"])[METRICS].mean().reset_index()          # seeds averaged first
PART = SES.groupby(["calib", "model", "subject"])[METRICS].mean().reset_index()                   # then sessions
PART.to_csv(TAB / "participant_level.csv", index=False)
susp = FOLD.groupby(["calib", "model"]).ddm_suspect.mean().rename("frac_folds_ddm_suspect").reset_index()
spread = FOLD.groupby(["calib", "model"]).agg(frac_folds_max_score_gt_100=("max_abs_score", lambda s: (s > 100).mean()), median_score_sd=("sd_score", "median")).reset_index()
GROUPS = {"unseen": lambda s: ~s.isin(DEV), "all": lambda s: s == s}
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.full_like(p, np.nan); run = 0.0
    for i, j in enumerate(o):
        if np.isnan(p[j]): continue
        run = max(run, (np.isfinite(p).sum() - i) * p[j]); adj[j] = min(1.0, run)
    return adj
CMP = [("opt", "lda"), ("opt", "xdawn_lda"), ("opt", "orig"), ("opt", "abl"), ("abl", "orig"), ("opt", "rate"), ("rate", "lda"), ("abl", "lda")]
rows = []
for calib in CALIBS:
    for gname, sel in GROUPS.items():
        for a, b in CMP:
            if a not in MODELS or b not in MODELS: continue
            blk = []
            for m in METRICS:
                P = PART[(PART.calib == calib) & sel(PART.subject)].pivot(index="subject", columns="model", values=m)
                if P.empty or a not in P or b not in P: continue
                d = (P[a] - P[b]).dropna()
                p = wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan
                blk.append(dict(calib=calib, group=gname, comparison=f"{a} - {b}", metric=m, n_participants=len(d), mean_diff=d.mean() if len(d) else np.nan,
                                sd_diff=d.std(ddof=1) if len(d) > 1 else np.nan, n_first_higher=int((d > 0).sum()), p_wilcoxon=p))
            for r, ph_ in zip(blk, holm([r["p_wilcoxon"] for r in blk])): r["p_holm"] = ph_
            rows += blk
TEST = pd.DataFrame(rows, columns=["calib", "group", "comparison", "metric", "n_participants", "mean_diff", "sd_diff", "n_first_higher", "p_wilcoxon", "p_holm"]); TEST.to_csv(TAB / "participant_level_tests.csv", index=False)

# ------------------------------------------------------------------ figures
for calib in CALIBS:
    U = FOLD[(FOLD.calib == calib) & (~FOLD.subject.isin(DEV))]
    if U.empty: U = FOLD[FOLD.calib == calib]                      # only development participants were run: plot them instead
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m in MODELS:
        g = U[U.model == m].groupby(["subject", "session"])[[f"acc_r{r}" for r in range(1, RCOM + 1)]].mean().groupby("subject").mean().mean()   # NaN-skipping means
        ax[0].plot(range(1, RCOM + 1), g.values * 100, marker="o", label=m)
        s = SWEEP[(SWEEP.calib == calib) & (SWEEP.model == m) & (SWEEP.subject.isin(U.subject.unique()))].groupby("theta")[["emp_rt", "emp_bacc"]].mean()
        ax[1].plot(s.emp_rt, s.emp_bacc * 100, marker="o", label=m)
    ax[0].axhline(12.5, ls=":", c="grey"); ax[0].set(xlabel="repetitions", ylabel="eight-way speller accuracy (%)", title=f"unseen participants, {calib} calibration"); ax[0].legend()
    ax[1].set(xlabel="mean decision time (repetitions)", ylabel="balanced accuracy (%)", title="speed-accuracy over theta"); fig.tight_layout(); fig.savefig(FIG / f"speller_and_speed_accuracy_{calib}.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ SUMMARY.md
L = lambda *a: out.append(" ".join(str(x) for x in a)); out = []
L("# Speller and DDM summary", ""); L(f"Phases {PHASES}; models {MODELS}; seeds {SEEDS}; calibrations {CALIBS}; filter {FILTER}; development participants {DEV} reported separately.")
cov_ = FOLD[(FOLD.calib == CALIBS[0]) & (FOLD.model == MODELS[0]) & (FOLD.seed == SEEDS[0])].groupby("phase")[["n_blocks", "n_blocks_ge5"]].sum()
L("Blocks with at least 5 repetitions per phase (accuracy after r repetitions uses the blocks that have r):", "```", cov_.to_string(), "```")
L("Accuracy after r <= 5 repetitions; accuracy with all repetitions is `final_acc`. DDM statistics exclude folds flagged poorly identified; folds with calibration d' <= 0.02 get no DDM fit.", "")
for calib in CALIBS:
    for gname in ("unseen", "all"):
        if PART[(PART.calib == calib) & GROUPS[gname](PART.subject)].empty: continue
        T = PART[(PART.calib == calib) & GROUPS[gname](PART.subject)].groupby("model")[["auc", "dprime", "acc_r1", "acc_r3", "acc_r5", "aurc", "final_acc", "bacc", "decision_reps"]].mean()
        T = T.reindex([m for m in MODELS if m in T.index]); n = PART[(PART.calib == calib) & GROUPS[gname](PART.subject)].subject.nunique()
        L(f"## {calib} calibration, {gname} participants (n = {n}), mean over participants", "```", T.round(3).to_string(), "```", "")
L("## Score spread and DDM fit quality", "```", spread.merge(susp, on=["calib", "model"]).round(3).to_string(index=False), "```", "")
L("## Paired comparisons across participants (unseen group; Holm over the 13 metrics within each comparison)")
for calib in CALIBS:
    for a, b in CMP:
        t = TEST[(TEST.calib == calib) & (TEST.group == "unseen") & (TEST.comparison == f"{a} - {b}") & TEST.metric.isin(["auc", "acc_r5", "final_acc", "bacc", "decision_reps"])]
        if len(t): L(f"### {calib}: {a} - {b}", "```", t[["metric", "n_participants", "mean_diff", "n_first_higher", "p_wilcoxon", "p_holm"]].round(4).to_string(index=False), "```")
L("", "Not included in this script: onset latency and t90 (need E(t) regenerated from checkpoints) and the odd/even block cross-check.")
(OUT / "SUMMARY.md").write_text("\n".join(out), encoding="utf-8"); print("\n".join(out)); print("\nwritten to", OUT)
