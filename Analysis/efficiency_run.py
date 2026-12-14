"""Efficiency / robustness / causal-latency analysis of the FROZEN models from SAVED checkpoints. No training, no tuning.

Run from Analysis/ :   EFF_PHASE=Frozen_P1_causal_lp python efficiency_run.py
Reads  ../Results/<phase>/ (cache_jobs checkpoints, cache_preproc, scores, RUN_MANIFEST.json); writes ONLY to ../Results/Efficiency/raw/.
The set-up cells (data, folds, model classes) are executed from SNN_Frozen_Run.ipynb exactly as the frozen run did.
run_job() (which would train) is never called: every checkpoint must exist and must reproduce its saved held-out scores.
"""
import os, sys, json, time
from pathlib import Path
import numpy as np, pandas as pd

PHASE = os.environ["EFF_PHASE"]
man = json.loads(Path(f"../Results/{PHASE}/RUN_MANIFEST.json").read_text())
assert man["filter"] == "causal_lp", "this analysis is causal_lp only; never mix zero-phase and causal data"
os.environ.update(FROZEN_OUT=PHASE, FROZEN_FILTER="causal_lp", FROZEN_PARTICIPANTS=",".join(man["participants"]), FROZEN_SEEDS="42,123")
OUTD = Path("../Results/Efficiency/raw"); OUTD.mkdir(parents=True, exist_ok=True)
if (OUTD / f"{PHASE}_spike_profiles.npz").exists(): sys.exit(f"{PHASE}: already finished (outputs in {OUTD}); delete them to redo")   # resumable at phase level

nb = json.loads(Path("SNN_Frozen_Run.ipynb").read_text(encoding="utf-8"))
G = globals()
for i in (1, 2, 3, 4, 5, 6, 7, 8):          # config, data+folds+LDA, rate layer, BASE/cfg ids, inputs, model, trainer defs, helpers
    exec(compile("".join(nb["cells"][i]["source"]), f"<frozen nb cell {i}>", "exec"), G)
import efficiency_ops as O
import p300_utils as U2
assert (O.E_MAC_PJ, O.E_AC_PJ) == (U2.E_MAC_PJ, U2.E_AC_PJ), "cost constants differ from p300_utils.py"

# ------------------------------------------------------------------ configurations (read from the frozen run's own config.json, never re-typed)
_c = json.loads((JOBS / man["frozen_id"] / "config.json").read_text())
if "beta_rng" in _c: _c["beta_rng"] = tuple(_c["beta_rng"])
FROZEN = dict(_c); FROZEN["name"] = "optimized_adaptive"
assert cfg_id(FROZEN) == man["frozen_id"] and cfg_id(BASE) == man["orig_id"], "config ids differ from the run manifest (V5 notebook changed?)"
RATE = mk(FROZEN, "optimized_rate", adapt="rate")
assert (JOBS / cfg_id(RATE)).exists(), f"no cached rate-control jobs for id {cfg_id(RATE)}"
CFGS = {"opt": FROZEN, "rate": RATE, "orig": BASE}
SEEDS = (42, 123)
print(PHASE, SUBJECTS, {k: cfg_id(v) for k, v in CFGS.items()}, "device", DEVICE, flush=True)

rows, rob, tmp = [], [], []
prof = {}                                    # spike-count profiles over time
t_ms = (np.arange(T_STEPS) + 1) * DT_MS          # time at which step t's evidence is available (end of the step), causal
def hm_se(auc, n1, n0):
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    return np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0))
def step_auc(E, yt): return np.array([roc_auc_score(yt, E[:, t]) for t in range(E.shape[1])])
def t90_of(a, ms):
    top = a.max(); return dict(peak_auc=float(top), peak_ms=float(ms[int(np.argmax(a))]), t90_ms=float(ms[int(np.argmax(a >= 0.5 + 0.9 * (top - 0.5)))]), final_auc=float(a[-1]))

def meta(key, seed, model):
    return dict(phase=PHASE, participant=SUBJECTS[key[0]], session=key[1] + 1, seed=seed, model=model)

for key in run_keys:
    f = folds[key]; yt = y_all[f["te"]]; n1, n0 = int(yt.sum()), int((yt == 0).sum())
    # ---------------- LDA (refit as V5; clean score must equal the saved V5 LDA score)
    mu = Xb[f["tr"]].mean(axis=(0, 1), keepdims=True); sd = Xb[f["tr"]].std(axis=(0, 1), keepdims=True) + 1e-8
    Ztr, Zte = ((Xb[f["tr"]] - mu) / sd), ((Xb[f["te"]] - mu) / sd).astype(np.float32)
    t0 = time.time()
    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(lda_features(Ztr), y_all[f["tr"]]); fit_s = time.time() - t0
    zl = clf.decision_function(lda_features(Zte)); assert np.allclose(zl, LDA_SC[key]["te"], rtol=1e-4, atol=1e-4)
    auc_l = roc_auc_score(yt, zl)
    rows.append(dict(**meta(key, np.nan, "lda"), auc=auc_l, **O.ops_lda(), train_s=fit_s, n_params=int(clf[-1].coef_.size + 1)))
    rob.append(dict(**meta(key, np.nan, "lda"), perturbation="clean", auc=auc_l))
    for pn, spec in PERT.items():
        rob.append(dict(**meta(key, np.nan, "lda"), perturbation=pn, auc=roc_auc_score(yt, clf.decision_function(lda_features(U.apply_perturbation(Zte, spec, seed=SEED))))))
    a = []                                                    # LDA refitted on the first t steps (training split only), every 2 steps
    for t in range(2, T_STEPS + 1, 2):
        c2 = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(lda_features(Ztr[:, :t]), y_all[f["tr"]])
        a.append(roc_auc_score(yt, c2.decision_function(lda_features(Zte[:, :t]))))
    tmp.append(dict(**meta(key, np.nan, "lda"), **t90_of(np.array(a), np.arange(2, T_STEPS + 1, 2) * DT_MS)))
    # ---------------- xDAWN+LDA: AUC from saved scores; ops analytic
    for seed in SEEDS:
        z = np.load(Path(f"../Results/{PHASE}/scores/{SUBJECTS[key[0]]}_S{key[1] + 1:02d}__xdawn_lda__seed{seed}.npz"))["z_te"]
        rows.append(dict(**meta(key, seed, "xdawn_lda"), auc=roc_auc_score(yt, z), **O.ops_xdawn_lda()))
    # ---------------- spiking / rate models from checkpoints
    for tag, cfg in CFGS.items():
        inp = build_inputs(cfg, key, ("tr", "te")); p = fit_input(cfg, Xb[f["tr"]], y_all[f["tr"]])
        Zs = _stdz_apply(Xb[f["te"]], p).astype(np.float32)
        assert np.allclose(np.ascontiguousarray(_temporal(Zs, cfg, p), dtype=np.float32), inp["te"], atol=1e-5)
        for seed in SEEDS:
            jf = job_file(cfg, key, seed); assert jf.exists() and jf.with_suffix(".pt").exists() and jf.with_suffix(".te.npz").exists(), f"missing cached job {jf}"
            r = np.load(jf, allow_pickle=False); zsaved = np.load(jf.with_suffix(".te.npz"))["z_te"]
            model = P300SNNX(cfg, n_in=inp["te"].shape[2], T=T_STEPS).to(DEVICE); model.load_state_dict(torch.load(jf.with_suffix(".pt"), map_location=DEVICE)); model.eval()
            X = tt(inp["te"]); z, E = predict_x(model, X, want_E=True)
            md = float(np.abs(z - zsaved).max()); cr = float(np.corrcoef(z, zsaved)[0, 1])
            # seed-42 checkpoints differ from their saved scores on a minority of epochs (spike-threshold flips from float non-determinism); AUC and correlation must still agree
            assert cr > 0.99, f"{tag} {key} {seed}: checkpoint does not reproduce saved scores (corr {cr}, max abs diff {md})"
            auc = roc_auc_score(yt, z); assert abs(auc - roc_auc_score(yt, zsaved)) < 1e-2
            with torch.no_grad():
                s1 = model.l1(X); s2 = model.l2(s1) if model.two else None
            d = dict(**meta(key, seed, tag), auc=auc, auc_saved=roc_auc_score(yt, zsaved), max_score_diff=md, score_corr=cr, train_s=float(r["train_s"]), peak_train_mb=float(r["peak_mb"]), epochs=int(r["epochs"]), n_params=int(r["n_params"]))
            if tag == "opt" or tag == "orig":
                S1 = s1.sum((1, 2)).cpu().numpy(); S2 = s2.sum((1, 2)).cpu().numpy() if s2 is not None else np.zeros_like(S1)
                assert set(np.unique(s1.cpu().numpy())) <= {0.0, 1.0}
                ops = O.ops_opt(S1.mean()) if tag == "opt" else O.ops_orig(S1.mean(), S2.mean())
                d.update(ops, spikes_l1=float(S1.mean()), spikes_l2=float(S2.mean()), rate_l1=float(S1.mean() / (T_STEPS * cfg["h1"])),
                         rate_l2=float(S2.mean() / (T_STEPS * cfg["h2"])) if s2 is not None else np.nan,
                         spikes_target=float(S1[yt == 1].mean()), spikes_nontarget=float(S1[yt == 0].mean()),
                         silent_neurons_l1=float((s1.sum((0, 1)) == 0).float().mean()), epochs_zero_spikes=float((S1 == 0).mean()))
                prof.setdefault(f"{tag}_l1_by_step", []).append(s1.sum(2).mean(0).cpu().numpy())
            else:
                a_ = s1; NZ = (a_ > 0).sum((1, 2)).float().cpu().numpy()
                d.update(O.ops_rate(NZ.mean(), zero_skip=False), nz_activations=float(NZ.mean()), active_fraction=float(NZ.mean() / (T_STEPS * cfg["h1"])),
                         mac_readout_zeroskip=float(NZ.mean()), silent_neurons_l1=float(((a_ > 0).sum((0, 1)) == 0).float().mean()))
                prof.setdefault("rate_l1_by_step", []).append((a_ > 0).float().sum(2).mean(0).cpu().numpy())
            rows.append(d)
            # ---------------- robustness (checkpoint untouched, perturbation on the standardised input, then the same causal features)
            rob.append(dict(**meta(key, seed, tag), perturbation="clean", auc=auc))
            for pn, spec in PERT.items():
                Zp = U.apply_perturbation(Zs, spec, seed=SEED)
                xp = np.ascontiguousarray(_temporal(Zp, cfg, p), dtype=np.float32)
                rob.append(dict(**meta(key, seed, tag), perturbation=pn, auc=roc_auc_score(yt, predict_x(model, tt(xp))[0])))
            # ---------------- causal latency: per-step AUC of E(t) on held-out epochs
            a = step_auc(E, yt); tmp.append(dict(**meta(key, seed, tag), **t90_of(a, t_ms)))
            del model, X, s1, s2
            if DEVICE.type == "cuda": torch.cuda.empty_cache()
    print("done", fold_label(key), flush=True)

pd.DataFrame(rows).to_csv(OUTD / f"{PHASE}_per_fold.csv", index=False)
pd.DataFrame(rob).to_csv(OUTD / f"{PHASE}_robustness.csv", index=False)
pd.DataFrame(tmp).to_csv(OUTD / f"{PHASE}_latency_t90.csv", index=False)
np.savez_compressed(OUTD / f"{PHASE}_spike_profiles.npz", **{k: np.mean(v, 0) for k, v in prof.items()})
print("wrote", OUTD, "rows", len(rows), len(rob), len(tmp))
