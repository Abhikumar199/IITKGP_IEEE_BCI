"""Wall-clock latency / throughput / memory of the saved frozen models on THIS machine (CPU and RTX 2050). No training.
These numbers describe a PyTorch/sklearn implementation on a general-purpose processor; they are NOT neuromorphic energy or latency.
Run from Analysis/ :   python efficiency_bench.py      (uses one fold of Frozen_P2_causal_lp, seed 42; weights differ per fold but shapes and op counts do not)
"""
import os, sys, json, time, statistics
from pathlib import Path
import numpy as np, pandas as pd

PHASE = "Frozen_P2_causal_lp"
man = json.loads(Path(f"../Results/{PHASE}/RUN_MANIFEST.json").read_text())
os.environ.update(FROZEN_OUT=PHASE, FROZEN_FILTER="causal_lp", FROZEN_PARTICIPANTS=",".join(man["participants"]), FROZEN_SEEDS="42")
OUTD = Path("../Results/Efficiency/raw"); OUTD.mkdir(parents=True, exist_ok=True)
if (OUTD / "bench_latency.csv").exists(): sys.exit("bench already finished")
nb = json.loads(Path("SNN_Frozen_Run.ipynb").read_text(encoding="utf-8")); G = globals()
for i in (1, 2, 3, 4, 5, 6, 7, 8): exec(compile("".join(nb["cells"][i]["source"]), f"<frozen nb cell {i}>", "exec"), G)
try: import psutil
except Exception: psutil = None

_c = json.loads((JOBS / man["frozen_id"] / "config.json").read_text()); _c["beta_rng"] = tuple(_c["beta_rng"])
FROZEN = dict(_c); FROZEN["name"] = "optimized_adaptive"; RATE = mk(FROZEN, "optimized_rate", adapt="rate")
CFGS = {"opt": FROZEN, "rate": RATE, "orig": BASE}
key = run_keys[0]; f = folds[key]; seed = 42; NREP = 100

def timeit(fn, n=NREP, sync=None):
    for _ in range(10): fn()
    if sync: sync()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn()
        if sync: sync()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), float(np.percentile(ts, 95))

rows = []
cpu_threads_default = torch.get_num_threads()
for tag, cfg in CFGS.items():
    inp = build_inputs(cfg, key, ("tr", "te"))["te"]; jf = job_file(cfg, key, seed)
    sd = torch.load(jf.with_suffix(".pt"), map_location="cpu"); size_b = jf.with_suffix(".pt").stat().st_size
    nparam = sum(v.numel() for k, v in sd.items() if k not in ("l1.rho_fixed", "l2.rho_fixed"))
    for dev_name, nth in (("cpu_1thread", 1), (f"cpu_{cpu_threads_default}threads", cpu_threads_default), ("cuda", None)):
        if dev_name == "cuda" and not torch.cuda.is_available(): continue
        dev = torch.device("cuda" if nth is None else "cpu")
        if nth: torch.set_num_threads(nth)
        m = P300SNNX(cfg, n_in=inp.shape[2], T=T_STEPS).to(dev); m.load_state_dict(torch.load(jf.with_suffix(".pt"), map_location=dev)); m.eval()
        sync = torch.cuda.synchronize if dev.type == "cuda" else None
        if dev.type == "cuda": torch.cuda.reset_peak_memory_stats(); base_mem = torch.cuda.memory_allocated()
        out = dict(model=tag, device=dev_name, n_params=nparam, ckpt_file_bytes=size_b, fp32_weight_bytes=nparam * 4)
        with torch.no_grad():
            x1 = torch.tensor(inp[:1], device=dev); med, p95 = timeit(lambda: m(x1), sync=sync); out.update(lat_b1_ms_median=med * 1e3, lat_b1_ms_p95=p95 * 1e3)
            B = 512; xb = torch.tensor(inp[:B], device=dev); med, _ = timeit(lambda: m(xb), n=20, sync=sync); out.update(throughput_b512_epochs_per_s=B / med)
            if dev.type == "cuda": out.update(gpu_peak_inference_mb_b512=(torch.cuda.max_memory_allocated()) / 2 ** 20)
            if psutil and dev.type == "cpu": out.update(cpu_rss_mb=psutil.Process().memory_info().rss / 2 ** 20)
        rows.append(out); del m
        if dev.type == "cuda": torch.cuda.empty_cache()
torch.set_num_threads(cpu_threads_default)

# ---- LDA (sklearn pipeline as used for the AUCs; plus the same function folded into one numpy dot product)
mu = Xb[f["tr"]].mean(axis=(0, 1), keepdims=True); sdv = Xb[f["tr"]].std(axis=(0, 1), keepdims=True) + 1e-8
Zte = ((Xb[f["te"]] - mu) / sdv).astype(np.float32)
t0 = time.perf_counter(); clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(lda_features((Xb[f["tr"]] - mu) / sdv), y_all[f["tr"]]); fit_s = time.perf_counter() - t0
sc, lda = clf[0], clf[1]; w = (lda.coef_[0] / sc.scale_).astype(np.float32); b0 = float(lda.intercept_[0] - (lda.coef_[0] * sc.mean_ / sc.scale_).sum())
assert np.allclose(Zte[:64].reshape(64, 25, 2, 8).mean(2).reshape(64, -1) @ w + b0, clf.decision_function(lda_features(Zte[:64])), atol=1e-3)
for label, fn1, fnB in (("lda_sklearn", lambda: clf.decision_function(lda_features(Zte[:1])), lambda: clf.decision_function(lda_features(Zte[:512]))),
                        ("lda_numpy_folded", lambda: Zte[:1].reshape(1, 25, 2, 8).mean(2).reshape(1, -1) @ w + b0, lambda: Zte[:512].reshape(512, 25, 2, 8).mean(2).reshape(512, -1) @ w + b0)):
    med, p95 = timeit(fn1); medB, _ = timeit(fnB, n=50)
    rows.append(dict(model=label, device="cpu_default", n_params=int(w.size + 1), fp32_weight_bytes=(w.size + 1) * 4, lat_b1_ms_median=med * 1e3, lat_b1_ms_p95=p95 * 1e3,
                     throughput_b512_epochs_per_s=512 / medB, fit_s_one_fold=fit_s, cpu_rss_mb=(psutil.Process().memory_info().rss / 2 ** 20) if psutil else np.nan))
meta = dict(gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, torch=torch.__version__, cpu_count=os.cpu_count(), cpu_threads_default=cpu_threads_default, fold=fold_label(key), seed=seed)
pd.DataFrame(rows).to_csv(OUTD / "bench_latency.csv", index=False); (OUTD / "bench_meta.json").write_text(json.dumps(meta, indent=1))
print(pd.DataFrame(rows).round(3).to_string()); print(meta)
