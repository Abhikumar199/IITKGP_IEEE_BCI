"""Build SNN_Frozen_Run.ipynb from SNN_Architecture_Optimization.ipynb.

Run from Analysis/:   python make_frozen_notebook.py

What the generated notebook does (nothing is searched or tuned):
  * runs LDA, the ORIGINAL Adaptive-LIF and the FROZEN optimized Adaptive-LIF on the participants you name,
    on the same leave-one-session-out folds, with the preprocessing filter you name;
  * the frozen configuration is read from the original optimization run's best_config.json and asserted to be
    exactly {n_layers: 1, readout: perstep, temporal: deriv, ms: True};
  * all held-out scores are exported so transfer_optimized_to_ddm.py can be generalised afterwards.

Environment variables (set them in front of the nbconvert command):
  FROZEN_PARTICIPANTS   e.g. SBJ03,SBJ04,...   (default SBJ01,SBJ02)
  FROZEN_FILTER         zerophase | causal_bp | causal_lp      (REQUIRED, no default, so the choice is explicit)
  FROZEN_OUT            output folder name under ../Results     (REQUIRED, one folder per phase and filter)
  FROZEN_SEEDS          default 42
  FROZEN_LDA_ONLY=1     only preprocess and fit LDA (minutes, no SNN training): used to compare filters
"""
import json, re, sys
from pathlib import Path

SRC, DST = Path("SNN_Architecture_Optimization.ipynb"), Path("SNN_Frozen_Run.ipynb")
nb = json.loads(SRC.read_text(encoding="utf-8"))
code = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}


def patch(src, old, new, label):
    n = src.count(old)
    assert n == 1, f"patch '{label}' matched {n} times (expected 1): the source notebook changed, re-check this script"
    return src.replace(old, new)


# ---------------------------------------------------------------- cell 1: configuration
c1 = code[1]
c1 = patch(c1, 'PARTICIPANTS  = ["SBJ01", "SBJ02"]',
           'PARTICIPANTS  = [s.strip() for s in os.environ.get("FROZEN_PARTICIPANTS", "SBJ01,SBJ02").split(",") if s.strip()]\n'
           'assert len(PARTICIPANTS) >= 2 and len(set(PARTICIPANTS)) == len(PARTICIPANTS), "give at least two distinct participants"', "participants")
c1 = patch(c1, 'OUT = Path("..") / "Results" / ("SNN_Architecture_Optimization" + ("_smoke" if PROFILE == "smoke" else ""))',
           'assert "FROZEN_OUT" in os.environ, "set FROZEN_OUT (one output folder per phase and filter, so cached jobs never mix)"\n'
           'OUT = Path("..") / "Results" / os.environ["FROZEN_OUT"]', "out dir")

# ---------------------------------------------------------------- cell 3: V5 set-up with a selectable filter
FILTER_PRELUDE = '''
# ---- preprocessing filter switch (added for the frozen run)
assert os.environ.get("FROZEN_FILTER") in ("zerophase", "causal_bp", "causal_lp"), "set FROZEN_FILTER to zerophase, causal_bp or causal_lp"
FROZEN_FILTER = os.environ["FROZEN_FILTER"]
def _filt(X):
    """X: (N, C, T) float64. zerophase = V5. causal_*: forward-only Butterworth, state initialised at the first sample
    (steady state for a constant input), so a DC offset does not create a start-up transient."""
    from scipy.signal import butter as _bt, sosfilt as _sf, sosfilt_zi as _zi, sosfiltfilt as _sff
    if FROZEN_FILTER == "zerophase": return _sff(SOS, X, axis=-1)
    S = SOS if FROZEN_FILTER == "causal_bp" else _bt(4, BAND[1], btype="low", fs=FS, output="sos")
    z0 = _zi(S)[:, None, None, :] * X[None, :, :, :1]          # (sections, N, C, 2)
    return _sf(S, X, axis=-1, zi=z0)[0]
'''
c3 = code[3]
c3 = FILTER_PRELUDE + c3
c3 = patch(c3, "PREPROC_KEY = hashlib.sha256((V5[1] + V5[6] + json.dumps(PARTICIPANTS)).encode()).hexdigest()",
           "PREPROC_KEY = hashlib.sha256((V5[1] + V5[6] + json.dumps(PARTICIPANTS) + FROZEN_FILTER).encode()).hexdigest()", "preproc key")
V5_FILTER_PATCH = "[(r'^    Xf = sosfiltfilt\\(SOS, X\\.astype\\(np\\.float64\\), axis=-1\\)$', '    Xf = _filt(X.astype(np.float64))')]"
c3 = patch(c3, "v5_exec(4); v5_exec(6)", f"v5_exec(4); v5_exec(6, {V5_FILTER_PATCH})", "filter patch")


RATE_CELL = r"""
# ---- non-spiking control (added for the frozen run): same input, same membrane time constants, same readout and training;
# the binary spike, reset and adaptation are replaced by a graded ReLU(v - threshold). Selected with adapt="rate".
_SpikingLayer_orig = SpikingLayer
class RateLayer(_SpikingLayer_orig):
    def forward(self, x):
        cur = self.inp(x); beta = torch.sigmoid(self.beta_p); B, T, Hn = cur.shape
        v = cur.new_zeros(B, Hn); out = []
        for t in range(T):
            v = beta * v + cur[:, t]; out.append(F.relu(v - self.thr))
        return torch.stack(out, dim=1)
def SpikingLayer(inp, n_out, adapt="fixed", beta_ranges=((0.80, 0.97),), b0=0.2, thr=1.0):
    if adapt == "rate": return RateLayer(inp, n_out, "none", beta_ranges, b0=b0, thr=thr)
    return _SpikingLayer_orig(inp, n_out, adapt, beta_ranges, b0=b0, thr=thr)
"""

# ---------------------------------------------------------------- new cell: the frozen run
FROZEN_CELL = r'''
# ============================================================ FROZEN RUN: no search, no tuning
import subprocess
from scipy.stats import wilcoxon
assert Path("PLAN_frozen.md").exists(), "write and commit PLAN_frozen.md before running"
try: GIT = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
except Exception: GIT = "unknown"
SEEDS_RUN = [int(s) for s in os.environ.get("FROZEN_SEEDS", "42").split(",")]
SC = OUT / "scores"; SC.mkdir(exist_ok=True)

LDA_VAL = pd.DataFrame([dict(participant=SUBJECTS[k[0]], session=k[1] + 1, lda_val_auc=roc_auc_score(y_all[folds[k]["es"]], LDA_SC[k]["es"]),
                            lda_test_auc=roc_auc_score(y_all[folds[k]["te"]], LDA_SC[k]["te"])) for k in run_keys])
LDA_VAL.to_csv(TAB / f"lda_by_filter_{FROZEN_FILTER}.csv", index=False)
print(f"filter = {FROZEN_FILTER} | participants = {SUBJECTS} | git = {GIT}")
print("LDA mean AUC per participant (validation = early-stopping blocks; test shown for the record only, never used to choose a filter):")
print(LDA_VAL.groupby("participant")[["lda_val_auc", "lda_test_auc"]].mean().round(3).to_string())

if os.environ.get("FROZEN_LDA_ONLY") == "1":
    print("FROZEN_LDA_ONLY=1: stopping before any SNN training.")
elif os.environ.get("FROZEN_BASELINES_ONLY") == "1":
    # stronger linear baselines on the SAME folds and the SAME preprocessed data; no SNN training
    NF = 4                                                       # number of xDAWN filters, fixed in advance
    def xdawn_fit(Z, y, nf=NF):
        """difference-ERP xDAWN: spatial filters maximising target-ERP power relative to total power (training split only)"""
        C = Z.shape[2]; Sx = np.cov(Z.reshape(-1, C).T) + 1e-6 * np.eye(C)
        A = Z[y == 1].mean(0) - Z[y == 0].mean(0); Ss = A.T @ A / len(A)
        from scipy.linalg import eigh as _eigh
        w, V = _eigh(Ss, Sx); return V[:, np.argsort(w)[::-1][:nf]]
    def fit_lda(Ftr, ytr): return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(Ftr, ytr)
    LDA_IN = mk(BASE, "lda_input", temporal="deriv")             # same standardisation and causal derivative as the SNN input
    brows = []
    for key in run_keys:
        f = folds[key]; stem_ = f"{SUBJECTS[key[0]]}_S{key[1] + 1:02d}"; sc = {}
        inp = build_inputs(LDA_IN, key, ("tr", "es", "ca", "te"))
        clf = fit_lda(lda_features(inp["tr"]), y_all[f["tr"]]); sc["lda_deriv"] = {n: clf.decision_function(lda_features(inp[n])) for n in ("es", "ca", "te")}
        mu = Xb[f["tr"]].mean(axis=(0, 1), keepdims=True); sd = Xb[f["tr"]].std(axis=(0, 1), keepdims=True) + 1e-8
        Z = {n: (Xb[f[n]] - mu) / sd for n in ("tr", "es", "ca", "te")}; W = xdawn_fit(Z["tr"], y_all[f["tr"]])
        clf = fit_lda(lda_features(Z["tr"] @ W), y_all[f["tr"]]); sc["xdawn_lda"] = {n: clf.decision_function(lda_features(Z[n] @ W)) for n in ("es", "ca", "te")}
        sc["lda"] = {n: LDA_SC[key][n] for n in ("es", "ca", "te")}
        for tag, d in sc.items():
            for seed in SEEDS_RUN:
                np.savez_compressed(SC / f"{stem_}__{tag}__seed{seed}.npz", z_es=d["es"], z_ca=d["ca"], z_te=d["te"], idx_te=f["te"], best_val_auc=roc_auc_score(y_all[f["es"]], d["es"]))
            brows.append(dict(participant=SUBJECTS[key[0]], session=key[1] + 1, model=tag, val_auc=roc_auc_score(y_all[f["es"]], d["es"]), test_auc=roc_auc_score(y_all[f["te"]], d["te"])))
        print("baselines done", fold_label(key))
    B = pd.DataFrame(brows); B.to_csv(TAB / "baselines_per_fold.csv", index=False)
    P = B.groupby(["participant", "model"]).test_auc.mean().unstack("model")
    if (TAB / "frozen_metrics_per_fold.csv").exists():
        Mo = pd.read_csv(TAB / "frozen_metrics_per_fold.csv"); P["snn_opt"] = Mo[Mo.model == "opt"].groupby("participant").test_auc.mean()
    P.to_csv(TAB / "participant_auc_baselines.csv"); print(P.round(3).to_string()); print("mean over participants:", P.mean().round(3).to_dict())
elif os.environ.get("FROZEN_EXTRA_ONLY") == "1":
    # extra SNN controls trained under the identical protocol; never touches frozen_metrics_per_fold.csv
    _bc = json.loads(Path(os.environ.get("FROZEN_CFG", "../Results/SNN_Architecture_Optimization/best_model/best_config.json")).read_text())
    FROZEN = dict(_bc["config"]); FROZEN["name"] = "optimized_adaptive"
    if "beta_rng" in FROZEN: FROZEN["beta_rng"] = tuple(FROZEN["beta_rng"])
    _man = OUT / "RUN_MANIFEST.json"
    if _man.exists(): assert cfg_id(FROZEN) == json.loads(_man.read_text())["frozen_id"], "frozen configuration id differs from this folder's manifest"
    assert cfg_diff(FROZEN) == {"n_layers": 1, "readout": "perstep", "temporal": "deriv", "ms": True}, f"frozen configuration changed: {cfg_diff(FROZEN)}"
    EXTRA = {"abl": mk(BASE, "orig_perstep", readout="perstep"),            # ORIGINAL architecture and input, only the readout changed
             "rate": mk(FROZEN, "optimized_rate", adapt="rate")}            # frozen optimized model with non-spiking graded units
    want = [t for t in os.environ.get("FROZEN_EXTRA", "abl,rate").split(",") if t]; assert set(want) <= set(EXTRA), want
    print("extra models:", {t: (cfg_id(EXTRA[t]), cfg_diff(EXTRA[t])) for t in want})
    erows, FAILED, t0 = [], {}, time.time()
    for seed in SEEDS_RUN:
        for key in run_keys:
            f = folds[key]; stem_ = f"{SUBJECTS[key[0]]}_S{key[1] + 1:02d}"
            for tag in want:
                try: r = run_job(EXTRA[tag], key, seed, "frozen"); zt = ensure_test(EXTRA[tag], key, seed)
                except Exception:
                    FAILED[(tag, fold_label(key), seed)] = traceback.format_exc(); print("FAILED", tag, fold_label(key), seed, "\n", FAILED[(tag, fold_label(key), seed)]); continue
                np.savez_compressed(SC / f"{stem_}__{tag}__seed{seed}.npz", z_es=r["z_es"], z_ca=r["z_ca"], z_te=zt, idx_te=f["te"], best_val_auc=float(r["val_auc"]))
                erows.append(dict(participant=SUBJECTS[key[0]], session=key[1] + 1, seed=seed, model=tag, val_auc=float(r["val_auc"]), test_auc=roc_auc_score(y_all[f["te"]], zt),
                                  epochs=int(r["epochs"]), train_s=float(r["train_s"])))
            print(f"seed {seed} {fold_label(key)} done, {(time.time() - t0) / 60:.0f} min elapsed")
    E_ = pd.DataFrame(erows); E_.to_csv(TAB / f"extra_{'-'.join(want)}_seed{'-'.join(map(str, SEEDS_RUN))}.csv", index=False)
    print(E_.groupby(["participant", "model"]).test_auc.mean().unstack("model").round(3).to_string())
    if FAILED: raise RuntimeError(f"{len(FAILED)} job(s) failed; finished jobs are cached, re-run the same command")
else:
    _bc = json.loads(Path(os.environ.get("FROZEN_CFG", "../Results/SNN_Architecture_Optimization/best_model/best_config.json")).read_text())
    def _fixc(c):
        c = dict(c)
        if "beta_rng" in c: c["beta_rng"] = tuple(c["beta_rng"])
        return c
    FROZEN = _fixc(_bc["config"]); FROZEN["name"] = "optimized_adaptive"
    ORIG = mk(BASE, "orig_adaptive")
    assert cfg_diff(FROZEN) == {"n_layers": 1, "readout": "perstep", "temporal": "deriv", "ms": True}, f"frozen configuration changed: {cfg_diff(FROZEN)}"
    print("frozen configuration:", cfg_diff(FROZEN), "| id", cfg_id(FROZEN), "| original id", cfg_id(ORIG))
    rows, t0, FAILED = [], time.time(), {}
    for seed in SEEDS_RUN:
        for key in run_keys:
            f = folds[key]; stem_ = f"{SUBJECTS[key[0]]}_S{key[1] + 1:02d}"
            for tag, cfg in (("opt", FROZEN), ("orig", ORIG)):
                try:
                    r = run_job(cfg, key, seed, "frozen"); zt = ensure_test(cfg, key, seed)
                except Exception:
                    FAILED[(tag, fold_label(key), seed)] = traceback.format_exc(); print("FAILED", tag, fold_label(key), seed, "\n", FAILED[(tag, fold_label(key), seed)]); continue
                np.savez_compressed(SC / f"{stem_}__{tag}__seed{seed}.npz", z_es=r["z_es"], z_ca=r["z_ca"], z_te=zt, idx_te=f["te"], best_val_auc=float(r["val_auc"]))
                rows.append(dict(participant=SUBJECTS[key[0]], session=key[1] + 1, seed=seed, model=tag, val_auc=float(r["val_auc"]),
                                 test_auc=roc_auc_score(y_all[f["te"]], zt), epochs=int(r["epochs"]), train_s=float(r["train_s"])))
            np.savez_compressed(SC / f"{stem_}__lda__seed{seed}.npz", z_es=LDA_SC[key]["es"], z_ca=LDA_SC[key]["ca"], z_te=LDA_SC[key]["te"], idx_te=f["te"],
                                best_val_auc=roc_auc_score(y_all[f["es"]], LDA_SC[key]["es"]))
            rows.append(dict(participant=SUBJECTS[key[0]], session=key[1] + 1, seed=seed, model="lda", val_auc=roc_auc_score(y_all[f["es"]], LDA_SC[key]["es"]),
                             test_auc=roc_auc_score(y_all[f["te"]], LDA_SC[key]["te"]), epochs=np.nan, train_s=np.nan))
            print(f"seed {seed} {fold_label(key)} done, {(time.time() - t0) / 60:.0f} min elapsed")
    if FAILED: raise RuntimeError(f"{len(FAILED)} job(s) failed; finished jobs are cached, fix the error and re-run the same command")
    M = pd.DataFrame(rows); M.to_csv(TAB / "frozen_metrics_per_fold.csv", index=False)
    (OUT / "RUN_MANIFEST.json").write_text(json.dumps(dict(participants=SUBJECTS, filter=FROZEN_FILTER, seeds=SEEDS_RUN, frozen_cfg=cfg_diff(FROZEN), frozen_id=cfg_id(FROZEN),
                                                            orig_id=cfg_id(ORIG), git=GIT, v5_sha256=V5_SHA256, n_folds=len(run_keys)), indent=1))
    for seed in SEEDS_RUN:
        S_ = M[M.seed == seed]
        per_part = S_.groupby(["participant", "model"]).test_auc.agg(["mean", "std"]).unstack("model")
        print(f"\nseed {seed}: held-out ROC-AUC per participant, mean (SD) over {len(run_keys) // len(SUBJECTS)} sessions")
        print(pd.DataFrame({m: [f"{a:.3f} ({b:.3f})" for a, b in zip(per_part[("mean", m)], per_part[("std", m)])] for m in ("lda", "orig", "opt")}, index=per_part.index).to_string())
        P = S_.groupby(["participant", "model"]).test_auc.mean().unstack("model")
        P.to_csv(TAB / f"participant_auc_seed{seed}.csv")
        out = []
        for a, b in (("opt", "lda"), ("opt", "orig")):
            d = (P[a] - P[b]).to_numpy()
            p = wilcoxon(d).pvalue if len(d) >= 6 and np.any(d != 0) else np.nan
            out.append(dict(comparison=f"{a} - {b}", n_participants=len(d), mean_diff=d.mean(), sd_diff=d.std(ddof=1), participants_opt_higher=int((d > 0).sum()), wilcoxon_p=p))
        T_ = pd.DataFrame(out); T_.to_csv(TAB / f"across_participants_seed{seed}.csv", index=False)
        print(f"\nacross participants (n = {len(P)}), seed {seed}; descriptive when n is small:"); print(T_.round(4).to_string(index=False))
'''

# ---------------------------------------------------------------- assemble the notebook
keep = {1: c1, 3: c3}
for i in (5, 6, 7, 8, 9, 10): keep[i] = code[i]
cells = [dict(cell_type="markdown", metadata={}, source=[
    "# Frozen-configuration run (generated by make_frozen_notebook.py)\n",
    "No search and no tuning. Participants, filter and output folder come from environment variables; see the generator's docstring.\n"])]
for i in sorted(keep):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=keep[i].splitlines(keepends=True)))
    if i == 3: cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=RATE_CELL.strip("\n").splitlines(keepends=True)))
cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=FROZEN_CELL.strip("\n").splitlines(keepends=True)))
out = dict(nb); out["cells"] = cells
DST.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(f"wrote {DST} with {len(cells)} cells")
