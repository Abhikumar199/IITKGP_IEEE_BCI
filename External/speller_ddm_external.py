"""Speller (accuracy-vs-repetition, dynamic stopping) and drift-diffusion analysis on the external ALS dataset BNCI2014-008,
from the SAVED per-flash scores of the frozen run. No model is trained, retuned or re-run; torch is not needed.

Run from External/:   python speller_ddm_external.py
Outputs to results/BNCI2014_008/speller_ddm/ (tables/, figures/, SPELLER_DDM_SUMMARY.md). Nothing existing is overwritten.

Design (written before looking at any speller number):
  * 6x6 row/column speller: flash ids 1..6 are one group, 7..12 the other; the target character is the (one target in 1..6, one in 7..12)
    pair. 35 characters per participant, 10 repetitions of 12 flashes each. Character chance = 1/36, group chance = 1/6.
    A character is correct only if BOTH groups are decoded right.
  * Folds are the frozen leave-one-pseudo-session-out folds (the fold code is read unchanged from Code_Final_V_5P.ipynb). Every character is
    decoded from scores that were produced while it was held out. Calibration uses ONLY the fold's calibration blocks (z_ca).
  * Calibration: 'gauss' = equal-variance Gaussian LLR (V5 fit_llr on raw scores); 'rank' = scores first mapped to normal scores through the
    calibration-block empirical CDF, then the same LLR (immune to unbounded logits, needed for the rate control).
  * Dynamic stopping: after each repetition the evidence in each group is turned into posteriors by softmax of the cumulative LLR (uniform prior,
    exactly one target per group). Stop at the first repetition where BOTH group posteriors reach p, else at repetition 10. The whole grid of p is
    reported; p is never tuned on held-out data.
  * DDM: V5 functions (ddm_tables, run_policy, fit_ddm, ddm_predict, empirical) loaded unchanged. Trial = (block, flash id), 12 per block.
    (a) per-fold fits exactly as ddm_all_models.py (theta = 3 in LLR units), flagged suspect by the same rule; (b) a secondary per-participant
    pooled fit in d'-normalised units with common boundary 3 (a fold has only about 10 target trials, so (a) is weakly identified).
    Suspect fits never enter a DDM-parameter statistic and are counted separately.
  * Statistics: seeds averaged first, then sessions, then paired Wilcoxon over the 8 participants (min possible two-sided p = 0.0078),
    Holm over metrics within a comparison. No SNN advantage is claimed unless these show it.
  * Repetition counts here (12 flashes per repetition, 36-way) are NOT comparable with BCIAUT-P300 (8-way). Only causal_lp is used.
"""
import os, sys, json, ast, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, wilcoxon
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

DS = "BNCI2014_008"; RES = Path("results") / DS; SC = RES / "scores"; OUT = RES / "speller_ddm"; TAB, FIG = OUT / "tables", OUT / "figures"
for d in (TAB, FIG): d.mkdir(parents=True, exist_ok=True)
V5_NB = Path("../Analysis/Code_Final_V_5P.ipynb"); PRE = Path("preprocessed/BNCI2014_008_causal_lp_g7.npz")
MODELS = os.environ.get("EXT_MODELS", "lda,lda_deriv,xdawn_lda,orig,opt,rate").split(","); SEEDS = [42, 123]; CALIBS = ["gauss", "rank"]
SEED, ES_FRAC, CAL_FRAC = 42, 0.15, 0.15; THETA_REF = 3.0; THETAS = [0.5, 1, 1.5, 2, 3, 4, 5, 6]; PSTOP = [0.5, 0.7, 0.9, 0.95, 0.99, 0.999]; NREP = 10
_nb = json.loads(V5_NB.read_bytes().decode("utf-8")); V5 = {i: "".join(c["source"]) for i, c in enumerate(_nb["cells"]) if c["cell_type"] == "code"}
def take(src, names):
    keep = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in keep} == set(names); exec(compile(ast.Module(body=keep, type_ignores=[]), "<V5>", "exec"), globals())
take(V5[19], ["fit_llr"]); take(V5[23], ["ddm_tables", "run_policy", "fit_ddm", "ddm_predict", "empirical"])
_c10 = V5[10]; FOLD_SRC = _c10[_c10.index("folds = {}"):_c10.index("def fold_name")]

z = np.load(PRE, allow_pickle=False)
for n in ("y_all", "ev_all", "blk_all", "subj_all", "sess_all", "rep_all"): globals()[n] = z[n]
SUBJECTS = [str(s) for s in z["subjects"]]; man = json.loads((RES / "RUN_MANIFEST.json").read_text()); assert man["filter"] == "causal_lp"
exec(FOLD_SRC, globals()); run_keys = list(folds)
assert len(run_keys) == 56 and len(y_all) == 33600
assert (np.bincount(blk_all) == 120).all() and set(np.unique(ev_all)) == set(range(1, 13)) and set(np.unique(rep_all)) == set(range(1, NREP + 1))
stem = lambda k: f"{SUBJECTS[k[0]]}_S{k[1] + 1:02d}"

# ---- block structure: target character = (target in 1..6, target in 7..12); verified for every block
BL = np.unique(blk_all); BIDX = {b: i for i, b in enumerate(BL)}
TG = np.zeros((len(BL), 2), int)
for b in BL:
    t = np.unique(ev_all[(blk_all == b) & (y_all == 1)])
    assert len(t) == 2 and t[0] <= 6 < t[1], f"block {b}: targets {t}"
    TG[BIDX[b]] = (t[0] - 1, t[1] - 7)
bi_all = np.array([BIDX[b] for b in blk_all]); ei_all = ev_all - 1; ri_all = rep_all - 1
blk_subj = np.array([subj_all[blk_all == b][0] for b in BL]); blk_sess = np.array([sess_all[blk_all == b][0] for b in BL])
for b in BL: assert len(set(sess_all[blk_all == b])) == 1

def rank_map(zv, ref):
    s = np.sort(np.asarray(ref, float)); u = (np.searchsorted(s, np.asarray(zv, float), side="right") + 0.5) / (len(s) + 1)
    return norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))

def block_cube(idx, llr):
    """LLR cube [block, flash id 0..11, repetition 0..9] for the epochs idx; every cell must be filled exactly once."""
    C = np.full((len(BL), 12, NREP), np.nan)
    assert np.isnan(C[bi_all[idx], ei_all[idx], ri_all[idx]]).all()
    C[bi_all[idx], ei_all[idx], ri_all[idx]] = llr; return C

def speller(cube, blocks):
    """cumulative evidence -> accuracy per repetition (group A, group B, character) and dynamic stopping over the grid PSTOP."""
    cum = np.cumsum(cube[blocks], axis=2); tg = TG[blocks]
    pa, pb = cum[:, :6].argmax(1), cum[:, 6:].argmax(1)                        # [block, rep]
    okA, okB = pa == tg[:, [0]], pb == tg[:, [1]]; okC = okA & okB
    def post_max(c):
        e = np.exp(c - c.max(1, keepdims=True)); return (e / e.sum(1, keepdims=True)).max(1)
    pm = np.minimum(post_max(cum[:, :6]), post_max(cum[:, 6:]))              # [block, rep] min over the two groups of the top posterior
    dyn = {}
    for p in PSTOP:
        hit = pm >= p; stop = np.where(hit.any(1), hit.argmax(1), NREP - 1)
        dyn[p] = (okC[np.arange(len(blocks)), stop].mean(), (stop + 1).mean(), hit.any(1).mean())
    return okA.mean(0), okB.mean(0), okC.mean(0), dyn

def trials(idx, llr):
    """V5-style trial table: one trial = one (block, flash id); 10 repetitions each."""
    order = np.lexsort((ri_all[idx], ei_all[idx], bi_all[idx])); ii = idx[order]; lv = np.asarray(llr)[order]
    inc = lv.reshape(-1, NREP); assert (ri_all[ii].reshape(-1, NREP) == np.arange(NREP)).all()
    y = y_all[ii].reshape(-1, NREP)[:, 0]; return inc, y, subj_all[ii].reshape(-1, NREP)[:, 0], sess_all[ii].reshape(-1, NREP)[:, 0]

def ddm_fit_block(cum, R, y, d_, theta):
    emp, ch, dec, rt = empirical(cum, R, y, theta)
    w = np.diff(np.c_[np.zeros(len(cum)), cum], axis=1) / d_
    v_mom = (w[y == 1].mean(), w[y == 0].mean())
    a_pol = theta / d_
    vT, vN, a_fit, nll = fit_ddm(y, ch, rt, v_mom, a_pol)
    return emp, vT, vN, a_fit, a_pol, ddm_predict(vT, vN, a_fit, R, y)

rows, sweeps, pooled = [], [], []
for model in MODELS:
    for seed in SEEDS:
        raw = {}
        for key in run_keys:
            f = SC / f"{stem(key)}__{model}__seed{seed}.npz"; assert f.exists(), f"MISSING {f}"
            d = np.load(f); fo = folds[key]
            assert np.array_equal(d["idx_te"], fo["te"]) and len(d["z_ca"]) == len(fo["ca"]) and len(d["z_te"]) == len(fo["te"])
            assert np.isfinite(d["z_ca"]).all() and np.isfinite(d["z_te"]).all()
            raw[key] = (d["z_ca"].astype(float), d["z_te"].astype(float))
        for calib in CALIBS:
            llr = np.full(len(y_all), np.nan); dp = {}
            for key in run_keys:
                fo = folds[key]; zc, zt = raw[key]
                if calib == "rank": zc, zt = rank_map(zc, raw[key][0]), rank_map(zt, raw[key][0])
                gain, mid, d_ = fit_llr(zc, y_all[fo["ca"]]); llr[fo["te"]] = gain * (zt - mid); dp[key] = float(d_)
            HELD = np.concatenate([folds[k]["te"] for k in run_keys]); assert len(set(HELD)) == len(HELD) == len(y_all) and np.isfinite(llr).all()
            cube = block_cube(HELD, llr[HELD]); assert np.isfinite(cube).all()
            inc_all, ty, tsub, tses = trials(HELD, llr[HELD])
            for key in run_keys:
                fo = folds[key]; d_ = dp[key]; zt = raw[key][1]
                blocks = np.where((blk_subj == key[0]) & (blk_sess == key[1]))[0]
                A, B, C, dyn = speller(cube, blocks)
                row = dict(model=model, seed=seed, calib=calib, subject=SUBJECTS[key[0]], session=key[1] + 1, n_blocks=len(blocks),
                           auc=roc_auc_score(y_all[fo["te"]], zt), dprime=d_, max_abs_score=float(np.abs(zt).max()), sd_score=float(zt.std()),
                           **{f"char_r{r}": C[r - 1] for r in range(1, NREP + 1)}, **{f"rowcol_r{r}": (A[r - 1] + B[r - 1]) / 2 for r in (1, 3, 5, 10)},
                           aurc_char=C.mean(), **{f"dyn_p{p}_acc": dyn[p][0] for p in PSTOP}, **{f"dyn_p{p}_reps": dyn[p][1] for p in PSTOP},
                           **{f"dyn_p{p}_frac_stopped": dyn[p][2] for p in PSTOP}, ddm_status="ok")
                m = (tsub == key[0]) & (tses == key[1]); inc, y = inc_all[m], ty[m]; cum = np.cumsum(inc, axis=1); R = np.full(len(y), NREP)
                if d_ <= 0.02: row.update(ddm_status="d_nonpositive", ddm_suspect=1); rows.append(row); continue
                emp, vT, vN, a_fit, a_pol, pred = ddm_fit_block(cum, R, y, d_, THETA_REF)
                row.update(v_target=vT, v_nontarget=vN, drift_sep=vT - vN, a_fit=a_fit, a_policy=a_pol, decision_reps=emp["rt"], pred_decision_reps=pred["rt"],
                           hit=emp["hit"], fa=emp["fa"], bacc=emp["bacc"], timeout=emp["timeout"], n_target_trials=int(y.sum()),
                           ddm_suspect=int(max(abs(vT), abs(vN)) > 5 or not (1 / 3 < a_fit / a_pol < 3)))
                rows.append(row)
                for th in THETAS:
                    e = empirical(cum, R, y, th)[0]; p = ddm_predict(vT, vN, th / d_, R, y)
                    sweeps.append(dict(model=model, seed=seed, calib=calib, subject=SUBJECTS[key[0]], session=key[1] + 1, theta=th,
                                       emp_bacc=e["bacc"], emp_rt=e["rt"], pred_bacc=p["bacc"], pred_rt=p["rt"]))
            # pooled per-participant fit in d'-normalised units, common boundary THETA_REF
            for pi_, subj in enumerate(SUBJECTS):
                ys, cs = [], []
                for key in [k for k in run_keys if k[0] == pi_]:
                    if dp[key] <= 0.02: continue
                    m = (tsub == key[0]) & (tses == key[1]); ys.append(ty[m]); cs.append(np.cumsum(inc_all[m] / dp[key], axis=1))
                if not ys: continue
                y, cum = np.concatenate(ys), np.vstack(cs); R = np.full(len(y), NREP)
                emp, ch, dec, rt = empirical(cum, R, y, THETA_REF); w = np.diff(np.c_[np.zeros(len(cum)), cum], axis=1)
                vT, vN, a_fit, nll = fit_ddm(y, ch, rt, (w[y == 1].mean(), w[y == 0].mean()), THETA_REF); pr = ddm_predict(vT, vN, a_fit, R, y)
                pooled.append(dict(model=model, seed=seed, calib=calib, subject=subj, n_trials=len(y), n_target_trials=int(y.sum()), v_target=vT, v_nontarget=vN,
                                   drift_sep=vT - vN, a_fit=a_fit, a_policy=THETA_REF, decision_reps=emp["rt"], pred_decision_reps=pr["rt"], bacc=emp["bacc"],
                                   suspect=int(max(abs(vT), abs(vN)) > 5 or not (1 / 3 < a_fit / THETA_REF < 3))))
            print(f"{model} seed {seed} {calib} done", flush=True)

FOLD = pd.DataFrame(rows); SWEEP = pd.DataFrame(sweeps); POOL = pd.DataFrame(pooled)
FOLD.to_csv(TAB / "per_fold_per_seed.csv", index=False); SWEEP.to_csv(TAB / "speed_accuracy_sweep.csv", index=False); POOL.to_csv(TAB / "ddm_pooled_per_participant.csv", index=False)

# ------------------------------------------------------------------ participant level
FIT = ["v_target", "v_nontarget", "drift_sep", "a_fit", "decision_reps", "pred_decision_reps", "bacc"]
D = FOLD.copy(); D.loc[D.ddm_suspect.fillna(1) == 1, FIT] = np.nan
CR = [f"char_r{r}" for r in range(1, NREP + 1)]; DYN = [c for c in FOLD.columns if c.startswith("dyn_p")]
METRICS = ["auc", "dprime"] + CR + ["aurc_char"] + DYN + ["rowcol_r1", "rowcol_r3", "rowcol_r5", "rowcol_r10", "drift_sep", "v_target", "v_nontarget", "a_fit", "decision_reps", "bacc"]
SES = D.groupby(["calib", "model", "subject", "session"])[METRICS].mean().reset_index()
PART = SES.groupby(["calib", "model", "subject"])[METRICS].mean().reset_index(); PART.to_csv(TAB / "participant_level.csv", index=False)
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.full_like(p, np.nan); run = 0.0
    for i, j in enumerate(o):
        if np.isnan(p[j]): continue
        run = max(run, (np.isfinite(p).sum() - i) * p[j]); adj[j] = min(1.0, run)
    return adj
CMP = [("opt", "lda"), ("opt", "xdawn_lda"), ("opt", "rate"), ("opt", "orig"), ("rate", "lda")]
KEYM = ["auc", "char_r1", "char_r3", "char_r5", "char_r10", "aurc_char", "dyn_p0.95_acc", "dyn_p0.95_reps"]
rows = []
for calib in CALIBS:
    for a, b in CMP:
        blk = []
        for m in KEYM:
            P = PART[PART.calib == calib].pivot(index="subject", columns="model", values=m); d = (P[a] - P[b]).dropna()
            p = wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan
            blk.append(dict(calib=calib, comparison=f"{a} - {b}", metric=m, n_participants=len(d), mean_diff=d.mean(), sd_diff=d.std(ddof=1), n_first_higher=int((d > 0).sum()), p_wilcoxon=p))
        for r, h in zip(blk, holm([r["p_wilcoxon"] for r in blk])): r["p_holm"] = h
        rows += blk
TEST = pd.DataFrame(rows); TEST.to_csv(TAB / "participant_level_tests.csv", index=False)

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
for ci, calib in enumerate(CALIBS):
    for m in MODELS:
        g = PART[(PART.calib == calib) & (PART.model == m)][CR].mean(); ax[ci].plot(range(1, NREP + 1), g.values * 100, marker="o", label=m)
    ax[ci].axhline(100 / 36, ls=":", c="grey"); ax[ci].set(xlabel="repetitions (12 flashes each)", ylabel="character accuracy, 36-way (%)", title=f"{calib} calibration, mean of 8 participants"); ax[ci].legend(fontsize=7)
for m in MODELS:
    t = PART[(PART.calib == "gauss") & (PART.model == m)]; xs = [t[f"dyn_p{p}_reps"].mean() for p in PSTOP]; ys = [t[f"dyn_p{p}_acc"].mean() * 100 for p in PSTOP]
    ax[2].plot(xs, ys, marker="o", label=m)
ax[2].set(xlabel="mean repetitions until stop", ylabel="character accuracy (%)", title="dynamic stopping (gauss), p grid " + ",".join(map(str, PSTOP))); ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "speller_curves.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ SUMMARY
out = []; L = lambda *a: out.append("\n".join(str(x) for x in a))
L(f"# Speller and DDM on {DS} (external, ALS), from saved frozen-run scores", "",
  "No retraining or retuning. 8 participants, 35 characters each, 12 flashes per repetition, 10 repetitions, 36-way character decision (chance 2.8%). "
  "Folds are leave-one-PSEUDO-session-out (single recording session). causal_lp only. Repetition counts are NOT comparable with BCIAUT-P300 (8-way, different flash structure).", "")
for calib in CALIBS:
    T = PART[PART.calib == calib].groupby("model")[["auc", "dprime", "char_r1", "char_r2", "char_r3", "char_r5", "char_r10", "aurc_char"]].mean().reindex(MODELS)
    L(f"## Character accuracy vs repetitions, {calib} calibration (mean over 8 participants)", "```", T.round(3).to_string(), "```", "")
for calib in CALIBS:
    L(f"## Dynamic stopping, {calib} calibration: accuracy / mean repetitions at posterior threshold p (mean over participants)", "```")
    tab = pd.DataFrame({m: {f"p={p}": f"{PART[(PART.calib==calib)&(PART.model==m)][f'dyn_p{p}_acc'].mean():.3f}/{PART[(PART.calib==calib)&(PART.model==m)][f'dyn_p{p}_reps'].mean():.2f}" for p in PSTOP} for m in MODELS})
    L(tab.to_string(), "```", "")
spread = FOLD[FOLD.calib == "gauss"].groupby("model").agg(median_sd=("sd_score", "median"), max_abs_score=("max_abs_score", "max"), frac_folds_max_gt_100=("max_abs_score", lambda s: (s > 100).mean()))
sus = FOLD.groupby(["calib", "model"]).ddm_suspect.mean().unstack("calib").rename(columns=lambda c: f"frac_folds_ddm_suspect_{c}")
L("## Score spread (raw scores) and per-fold DDM fit quality", "```", spread.join(sus).round(3).to_string(), "```", "")
L(f"Per-fold DDM fits use about {int(FOLD.n_target_trials.median())} target trials each, so many are weakly identified; suspect fits (|v|>5 or boundary off by >3x) are excluded from DDM parameter statistics.", "")
Pp = POOL.groupby(["calib", "model", "subject"])[["v_target", "v_nontarget", "drift_sep", "a_fit", "decision_reps", "pred_decision_reps", "suspect"]].mean().reset_index()
for calib in CALIBS:
    t = Pp[Pp.calib == calib].groupby("model")[["drift_sep", "a_fit", "decision_reps", "pred_decision_reps", "suspect"]].mean().reindex(MODELS)
    L(f"## DDM pooled per participant (d'-normalised units, boundary 3), {calib}: mean over participants; 'suspect' = fraction flagged", "```", t.round(3).to_string(), "```", "")
L("## Paired comparisons across participants (n = 8; min two-sided p = 0.0078; Holm over the 8 metrics within a comparison)")
for calib in CALIBS:
    for a, b in CMP:
        t = TEST[(TEST.calib == calib) & (TEST.comparison == f"{a} - {b}")]
        L(f"### {calib}: {a} - {b}", "```", t[["metric", "mean_diff", "n_first_higher", "p_wilcoxon", "p_holm"]].round(4).to_string(index=False), "```")
(OUT / "SPELLER_DDM_SUMMARY.md").write_text("\n".join(out), encoding="utf-8"); print("\n".join(out)); print("\nwritten to", OUT)
