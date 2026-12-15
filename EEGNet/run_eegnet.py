"""Run EEGNet on the frozen pipeline's data and folds. Resumable: one scores file per (fold, seed); finished folds are skipped.
Usage (Git Bash):  python run_eegnet.py <bciaut_P0|bciaut_P1|bciaut_P2|bnci2014_008> <seed[,seed]> [--smoke]
Reads (never writes) Analysis/ and Results/ and External/; writes only under EEGNet/results/."""
import os, sys, json, time, hashlib, ctypes, traceback
from pathlib import Path
ROOT = Path(r"E:\IIT KGP IEEE"); HERE = ROOT / "EEGNet"; AN = ROOT / "Analysis"
which, seeds = sys.argv[1], [int(s) for s in sys.argv[2].split(",")]; SMOKE = "--smoke" in sys.argv
PARTS = {"bciaut_P0": "SBJ01,SBJ02", "bciaut_P1": "SBJ03,SBJ04,SBJ05,SBJ06,SBJ07,SBJ08,SBJ09,SBJ10",
         "bciaut_P2": "SBJ11,SBJ12,SBJ13,SBJ14,SBJ15", "bnci2014_008": "S01,S02,S03,S04,S05,S06,S07,S08"}
OUTN = {"bciaut_P0": "Frozen_P0_causal_lp", "bciaut_P1": "Frozen_P1_causal_lp", "bciaut_P2": "Frozen_P2_causal_lp", "bnci2014_008": "BNCI2014_008"}
assert which in PARTS
try: ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no sleep while this process runs (nothing persistent is changed)
except Exception: pass

OUTDIR = HERE / ("results_smoke" if SMOKE else "results") / OUTN[which]
os.environ.update(FROZEN_PARTICIPANTS=PARTS[which], FROZEN_FILTER="causal_lp", FROZEN_OUT=str(OUTDIR), P300_PROFILE="standard")
if which == "bnci2014_008": os.environ["EXT_NPZ"] = str(ROOT / "External" / "preprocessed" / "BNCI2014_008_causal_lp_g7.npz")
os.chdir(AN); sys.path.insert(0, str(AN))

def patch(s, old, new, n=1):
    assert s.count(old) == n, f"{old[:70]!r} matched {s.count(old)} times"; return s.replace(old, new)
nb = json.loads((AN / "SNN_Frozen_Run.ipynb").read_text(encoding="utf-8"))
code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
c1, c2 = code[0], code[1]
assert c1.startswith("# ============================================================ configuration") and "preprocessing filter switch" in c2
c1 = patch(c1, 'OUT = Path("..") / "Results" / os.environ["FROZEN_OUT"]', 'OUT = Path(os.environ["FROZEN_OUT"])')   # all outputs go to EEGNet/results
if which != "bnci2014_008":     # reuse the frozen run's preprocessed tensors READ-ONLY (same key = same tensors); fall back to recomputing in our own folder
    c2 = patch(c2, '_cands = [DIAG_DIR / "cache_preproc" / "preprocessed_2P.npz", OUT / "cache_preproc" / "preprocessed_2P.npz"]',
               f'_cands = [Path(r"{ROOT}") / "Results" / "{OUTN[which]}" / "cache_preproc" / "preprocessed_2P.npz", DIAG_DIR / "cache_preproc" / "preprocessed_2P.npz", OUT / "cache_preproc" / "preprocessed_2P.npz"]')
else:                           # identical to External/make_external_notebook.py
    c2 = patch(c2, 'PREPROC_KEY = hashlib.sha256((V5[1] + V5[6] + json.dumps(PARTICIPANTS) + FROZEN_FILTER).encode()).hexdigest()   # same formula as the diagnostic notebook',
               'EXT_NPZ = Path(os.environ["EXT_NPZ"]); assert FROZEN_FILTER == "causal_lp" and EXT_NPZ.exists()\nPREPROC_KEY = str(np.load(EXT_NPZ, allow_pickle=False)["script_sha256"])')
    c2 = patch(c2, '_cands = [DIAG_DIR / "cache_preproc" / "preprocessed_2P.npz", OUT / "cache_preproc" / "preprocessed_2P.npz"]', '_cands = [EXT_NPZ]')
    c2 = patch(c2, 'if str(_t["key"]) == PREPROC_KEY:', 'if str(_t["script_sha256"]) == PREPROC_KEY:')
    c2 = patch(c2, "    v5_exec(4); v5_exec(6, [", '    raise RuntimeError("external preprocessed tensors not loaded")\n    v5_exec(4); v5_exec(6, [')
G = {"__name__": "__main__"}
for i, s in enumerate((c1, c2)): exec(compile(s, f"<frozen cell {i}>", "exec"), G)
sys.path.insert(0, str(HERE)); import eegnet_core as EC; import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
Xb, y_all, folds, run_keys, SUBJECTS, DEVICE = G["Xb"], G["y_all"], G["folds"], G["run_keys"], G["SUBJECTS"], G["DEVICE"]
SC = OUTDIR / "scores"; JB = OUTDIR / "cache_jobs"; TB = OUTDIR / "tables"
for d in (SC, JB, TB): d.mkdir(parents=True, exist_ok=True)
# the saved frozen LDA scores define the folds: every fold's held-out indices must match the existing ones exactly
FROZEN_SC = (ROOT / "Results" / OUTN[which] / "scores") if which != "bnci2014_008" else (ROOT / "External" / "results" / "BNCI2014_008" / "scores")
total = len(run_keys) * len(seeds); done = 0; t0 = time.time(); rows = []
PROG = HERE / "PROGRESS.md"; LOG = HERE / "results" / "progress_log.csv"
def note(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a") as f: f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{which},{msg}\n")
note(f"{which} start: {len(run_keys)} folds x seeds {seeds} -> {OUTDIR}  device={DEVICE}{' SMOKE' if SMOKE else ''}")
for seed in seeds:
    for key in run_keys:
        f = folds[key]; stem = f"{SUBJECTS[key[0]]}_S{key[1] + 1:02d}"; out = SC / f"{stem}__eegnet__seed{seed}.npz"
        ref = FROZEN_SC / f"{stem}__lda__seed{seed}.npz"
        assert np.array_equal(np.load(ref)["idx_te"], f["te"]), f"fold mismatch vs frozen scores for {stem}"
        if out.exists(): done += 1; continue
        if SMOKE and key[1] not in (0,): continue
        tt0 = time.time()
        mu = Xb[f["tr"]].mean(axis=(0, 1), keepdims=True); sd = Xb[f["tr"]].std(axis=(0, 1), keepdims=True) + 1e-8      # TRAINING split statistics only (as the LDA/SNN input)
        Z = {n: EC.to_input((Xb[f[n]] - mu) / sd) for n in ("tr", "es", "ca", "te")}
        model, best, n_ep, best_ep = EC.train_eegnet(Z["tr"], y_all[f["tr"]], Z["es"], y_all[f["es"]], seed + 10000 * key[0] + 100 * key[1], DEVICE,
                                                      max_epochs=3 if SMOKE else None)
        zs = {n: EC.predict(model, torch.tensor(Z[n]), DEVICE) for n in ("es", "ca", "te")}
        assert all(np.isfinite(v).all() for v in zs.values())
        assert abs(roc_auc_score(y_all[f["es"]], zs["es"]) - best) < 1e-6
        np.savez_compressed(out, z_es=zs["es"], z_ca=zs["ca"], z_te=zs["te"], idx_te=f["te"], best_val_auc=best)
        torch.save(model.state_dict(), JB / f"{stem}__seed{seed}.pt")
        te_auc = roc_auc_score(y_all[f["te"]], zs["te"]); done += 1
        pd.DataFrame([dict(participant=SUBJECTS[key[0]], session=key[1] + 1, seed=seed, model="eegnet", val_auc=best, test_auc=te_auc, epochs=n_ep, best_epoch=best_ep,
                           train_s=time.time() - tt0, n_train=len(f["tr"]))]).to_csv(TB / "eegnet_metrics_per_fold.csv", mode="a", header=not (TB / "eegnet_metrics_per_fold.csv").exists(), index=False)
        note(f"{stem} seed{seed} done: val {best:.3f} test {te_auc:.3f} ep {n_ep}/{best_ep} {time.time() - tt0:.0f}s ({done}/{total})")
(OUTDIR / "RUN_MANIFEST.json").write_text(json.dumps(dict(dataset=which, participants=SUBJECTS, filter="causal_lp", seeds=seeds, hp=EC.HP, n_folds=len(run_keys),
                                                         frozen_scores_reference=str(FROZEN_SC), torch=torch.__version__), indent=1, default=str))
note(f"{which} seeds {seeds} COMPLETE")
