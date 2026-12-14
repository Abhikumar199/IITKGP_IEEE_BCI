"""Aggregate Results/Efficiency/raw/* into tables and EFFICIENCY_SUMMARY.md. Pure post-processing; run from Analysis/."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import efficiency_ops as O

R = Path("../Results/Efficiency"); RAW = R / "raw"; TAB = R / "tables"; TAB.mkdir(exist_ok=True)
PH = ["Frozen_P1_causal_lp", "Frozen_P2_causal_lp"]
for p in PH:
    if not (RAW / f"{p}_spike_profiles.npz").exists(): sys.exit(f"{p} not finished; run resume_efficiency.sh")
cat = lambda suf: pd.concat([pd.read_csv(RAW / f"{p}_{suf}.csv") for p in PH], ignore_index=True)
F, ROB, LAT = cat("per_fold"), cat("robustness"), cat("latency_t90")
assert F.participant.nunique() == 13, F.participant.nunique()
NAME = {"opt": "Frozen Adaptive-LIF (optimized SNN)", "rate": "Rate-unit control (same net, ReLU)", "orig": "Original 2-layer Adaptive-LIF", "lda": "LDA", "xdawn_lda": "xDAWN+LDA"}
ORDER = ["opt", "rate", "orig", "lda", "xdawn_lda"]
def over_participants(df, cols):
    """mean over folds/seeds within participant, then mean and SD over the 13 participants"""
    pm = df.groupby(["model", "participant"])[cols].mean().reset_index()
    return pm.groupby("model")[cols].agg(["mean", "std"])

# ---------------------------------------------------------------- per-model cost table
cols = ["auc", "mac_input", "mac_state", "mac_readout", "ac_synaptic", "ac_state", "spikes_l1", "spikes_l2", "rate_l1", "rate_l2", "nz_activations", "active_fraction", "n_params", "train_s", "peak_train_mb", "epochs"]
M = F.groupby("model")[cols].mean()
rows = []
for m in ORDER:
    r = M.loc[m]; d = {c: (0 if pd.isna(r[c]) and c.startswith(("mac", "ac")) else r[c]) for c in cols[1:6]}
    t = O.totals(d); rows.append(dict(model=m, auc=r.auc, **{k: d[k] for k in d}, **t))
    if m == "rate":                       # zero-skipping variant of the control: only non-zero activations enter the readout multiply
        d2 = dict(d); d2["mac_readout"] = r.nz_activations; t2 = O.totals(d2)
        rows.append(dict(model="rate_zeroskip", auc=r.auc, **d2, **t2))
C = pd.DataFrame(rows).set_index("model")
C["mac_ratio_vs_opt"] = C["mac"] / C.loc["opt", "mac"]; C["e_fp32_vs_opt"] = C["e_fp32_nj"] / C.loc["opt", "e_fp32_nj"]
C = C.join(M[["n_params", "train_s", "peak_train_mb"]], how="left")
C.to_csv(TAB / "cost_per_model.csv")
auc = over_participants(F, ["auc"]); auc.to_csv(TAB / "auc_per_model.csv")
AUC = {m: (auc.loc[m, ("auc", "mean")], auc.loc[m, ("auc", "std")]) for m in ORDER}

# ---------------------------------------------------------------- sparsity
sp = F[F.model.isin(["opt", "orig", "rate"])].groupby("model")[["rate_l1", "rate_l2", "active_fraction", "silent_neurons_l1", "spikes_target", "spikes_nontarget", "epochs_zero_spikes"]].mean()
sp.to_csv(TAB / "sparsity.csv")
prof = np.load(RAW / "Frozen_P1_causal_lp_spike_profiles.npz")
pd.DataFrame({k: prof[k] for k in prof.files}).to_csv(TAB / "spikes_by_step_P1.csv", index_label="step")

# ---------------------------------------------------------------- robustness (AUC drop, no retraining)
R_ = ROB.groupby(["model", "participant", "perturbation"]).auc.mean().unstack("perturbation")
drop = R_.sub(R_["clean"], axis=0).mul(-1).drop(columns="clean")
drop["mean_drop"] = drop.mean(axis=1)
Dm = drop.groupby("model").mean().loc[["opt", "rate", "orig", "lda"]]; Dm.to_csv(TAB / "robustness_auc_drop.csv")
Dsd = drop.groupby("model").std()
# ---------------------------------------------------------------- causal latency
L = LAT.groupby(["model", "participant"])[["peak_auc", "peak_ms", "t90_ms"]].mean().groupby("model").agg(["mean", "std"]); L.to_csv(TAB / "latency_t90.csv")

# ---------------------------------------------------------------- bench
B = pd.read_csv(RAW / "bench_latency.csv") if (RAW / "bench_latency.csv").exists() else None
meta = json.loads((RAW / "bench_meta.json").read_text()) if B is not None else {}
chk = F[F.model.isin(["opt", "rate", "orig"])]
recon = dict(max_auc_diff=float((chk.auc - chk.auc_saved).abs().max()), min_corr=float(chk.score_corr.min()), n=len(chk), n_exact=int((chk.max_score_diff == 0).sum()))

def f(x, n=0): return f"{x:,.{n}f}"
def pm(a): return f"{a[0]:.3f} ± {a[1]:.3f}"
o, rt, og, ld, xd, rz = (C.loc[k] for k in ("opt", "rate", "orig", "lda", "xdawn_lda", "rate_zeroskip"))

md = []
md.append("# Efficiency of the frozen Adaptive-LIF SNN: honest summary\n")
md.append("**Scope.** Frozen config `588406de` (1 spiking layer of 64, per-step readout, causal derivative, multi-scale causal input), `causal_lp` data only, "
          "the 13 participants never used for model selection (SBJ03–SBJ15; 91 held-out sessions × seeds 42 and 123), evaluated from SAVED checkpoints. "
          "No training, no retuning, no model selection. All energies below are **estimates from operation counts under stated hardware assumptions, not measurements.**\n")
md.append("## Verdict (read this first)\n")
v_mac = o["mac"] / rt["mac"]; v_e = o["e_fp32_nj"] / rt["e_fp32_nj"]
md.append(f"* **Versus the non-spiking rate-unit control (same input layer, same readout, same AUC {AUC['rate'][0]:.3f} vs {AUC['opt'][0]:.3f}): no defensible advantage.** "
          f"Estimated multiplies per epoch are {f(o['mac'])} (SNN) vs {f(rt['mac'])} (control, dense) — ratio {v_mac:.2f}; estimated 32-bit energy {o['e_fp32_nj']:.0f} nJ vs {rt['e_fp32_nj']:.0f} nJ (ratio {v_e:.2f}). "
          f"Spiking removes the {f(rt['mac_readout'])} readout multiplies of the control but adds {f(o['mac_state']-rt['mac_state'])} adaptation-decay multiplies, so the totals are equal. "
          f"If the control skips its zero activations ({rt['mac_readout']:.0f} → {f(rz['mac_readout'])} readout multiplies), it is slightly cheaper than the SNN ({rz['e_fp32_nj']:.0f} nJ).")
md.append(f"* **Why:** {100*o['mac_input']/o['mac']:.0f}% of the SNN's multiplications are the analog-input layer (causal multi-scale convolution on 16 real-valued channels, {f(o['mac_input'])} MAC). "
          f"That layer is a MAC in the SNN **and** in the control, and spiking cannot change it. The spike-driven part of the network (readout) costs only ~{o['ac_synaptic']:.0f} accumulates per epoch.")
md.append(f"* **Versus LDA / xDAWN+LDA: the SNN is far more expensive**, ~{o['mac']/ld['mac']:.0f}× more multiplies and ~{o['e_fp32_nj']/ld['e_fp32_nj']:.0f}× more estimated energy than LDA "
          f"({ld['e_fp32_nj']:.1f} nJ), for +{AUC['opt'][0]-AUC['lda'][0]:.3f} AUC ({AUC['opt'][0]:.3f} vs {AUC['lda'][0]:.3f}). The AUC gain is real (see accuracy results), the energy cost is a trade-off, not a saving.")
md.append(f"* **Versus the original SNN** ({AUC['orig'][0]:.3f} AUC): the original is cheaper in raw multiplies ({f(og['mac'])} MAC; it has a plain 8-channel linear input and a spike-driven second layer) but is much less accurate. Cheaper-but-worse is not an efficiency win.")
md.append("* **Claims we can support:** (1) the network is sparse in time (mean layer-1 firing rate "
          f"{sp.loc['opt','rate_l1']*100:.1f}%, ~{M.loc['opt','spikes_l1']:.0f} spikes per 50-step epoch from 3,200 neuron-steps), so the *spike-driven* operations are few; "
          "(2) at equal accuracy the SNN matches the rate control and is neither cheaper nor costlier in estimated arithmetic; (3) the model is causal and streaming, producing evidence per 16 ms step. "
          "**Claims we cannot support:** 'N-fold fewer multiplications', 'lower energy than the non-spiking network', or any measured energy saving.\n")

md.append("## Per-model table (mean over the 13 unseen participants; counts per 0–800 ms epoch)\n")
md.append("| Model | AUC (mean ± SD over participants) | Params | MAC | AC | Est. energy fp32 (nJ) | Est. energy int8 (nJ)* | MAC vs SNN |")
md.append("|---|---|---|---|---|---|---|---|")
for m in ["opt", "rate", "rate_zeroskip", "orig", "lda", "xdawn_lda"]:
    r = C.loc[m]; a = AUC["rate" if m == "rate_zeroskip" else m]; nm = NAME.get(m, "Rate-unit control, zero-skipping readout")
    npar = {"opt": M.loc["opt", "n_params"], "rate": M.loc["rate", "n_params"], "rate_zeroskip": M.loc["rate", "n_params"], "orig": M.loc["orig", "n_params"], "lda": M.loc["lda", "n_params"], "xdawn_lda": np.nan}[m]
    md.append(f"| {nm} | {pm(a)} | {'n/a' if pd.isna(npar) else f(npar)} | {f(r['mac'])} | {f(r['ac'])} | {r['e_fp32_nj']:.1f} | {r['e_int8_nj']:.2f} | {r['mac_ratio_vs_opt']:.2f}× |")
md.append("\n*int8 uses 0.23 pJ per MAC and 0.03 pJ per add (8-bit integer, Horowitz, ISSCC 2014, \"Computing's energy problem\"). These values were taken from that paper's published table as commonly reproduced, **not re-verified here**, and the models were never quantised, so int8 accuracy is untested; treat the int8 column as illustrative only. xDAWN+LDA parameters: spatial filter (8×4) + LDA (101) per fold, not read from a checkpoint.\n")
md.append("### Operation breakdown (per epoch)\n")
md.append("| Model | MAC analog input | MAC neuron state (decay) | MAC readout | AC spike-driven | AC other (membrane adds, reset, bias, cumsum) |")
md.append("|---|---|---|---|---|---|")
for m in ["opt", "rate", "orig", "lda", "xdawn_lda"]:
    r = C.loc[m]; md.append(f"| {NAME[m]} | {f(r['mac_input'])} | {f(r['mac_state'])} | {f(r['mac_readout'])} | {f(r['ac_synaptic'])} | {f(r['ac_state'])} |")
md.append("\n## Sparsity (measured on held-out epochs from the saved checkpoints)\n")
md.append(f"* Frozen SNN layer-1 firing rate **{sp.loc['opt','rate_l1']*100:.1f}%** of neuron-steps (≈{M.loc['opt','spikes_l1']:.0f} spikes / epoch of 3,200 neuron-steps); silent neurons (never fire on held-out data): {sp.loc['opt','silent_neurons_l1']*100:.1f}%; epochs with zero spikes: {sp.loc['opt','epochs_zero_spikes']*100:.1f}%. "
          f"Spike count is nearly input-independent: {sp.loc['opt','spikes_target']:.0f} (target) vs {sp.loc['opt','spikes_nontarget']:.0f} (non-target) per epoch, so there is no data-dependent saving.")
md.append(f"* Original SNN: layer 1 {sp.loc['orig','rate_l1']*100:.1f}%, layer 2 {sp.loc['orig','rate_l2']*100:.1f}%.")
md.append(f"* Rate control: {sp.loc['rate','active_fraction']*100:.1f}% of ReLU activations are non-zero ({rt['nz_activations'] if 'nz_activations' in rt else M.loc['rate','nz_activations']:.0f} per epoch) — its activity is **also sparse**, which is why zero-skipping closes the gap.")
md.append("* **Caveat (central):** the input layer receives analog values and is counted as MAC; sparsity applies only to what comes after it.\n")

md.append("## Size, training and memory\n")
md.append("| Model | Params | fp32 weights (kB) | Training time per fold (s, mean) | Peak GPU memory during training (MB) |")
md.append("|---|---|---|---|---|")
for m in ["opt", "rate", "orig"]:
    md.append(f"| {NAME[m]} | {f(M.loc[m,'n_params'])} | {M.loc[m,'n_params']*4/1024:.1f} | {M.loc[m,'train_s']:.0f} | {M.loc[m,'peak_train_mb']:.0f} |")
md.append(f"| LDA | {f(M.loc['lda','n_params'])} | {M.loc['lda','n_params']*4/1024:.2f} | {M.loc['lda','train_s']:.2f} | n/a (CPU) |")
md.append("\nTraining times come from the saved job records (RTX 2050, wall-clock of the original training runs, so treat as indicative). Training the SNN takes orders of magnitude longer than fitting LDA.\n")
if B is not None:
    md.append("## Measured latency and throughput on this machine (wall-clock, NOT neuromorphic)\n")
    md.append(f"GPU: {meta.get('gpu')}; torch {meta.get('torch')}; CPU logical cores {meta.get('cpu_count')}; one fold ({meta.get('fold')}), PyTorch/sklearn implementations, median of 100 runs (batch 1) and 20 runs (batch 512).\n")
    md.append("| Model | Device | Latency, 1 epoch (ms, median) | p95 (ms) | Throughput, batch 512 (epochs/s) | Peak inference memory |")
    md.append("|---|---|---|---|---|---|")
    for r in B.itertuples():
        mem = f"GPU {r.gpu_peak_inference_mb_b512:.0f} MB" if hasattr(r, "gpu_peak_inference_mb_b512") and not pd.isna(r.gpu_peak_inference_mb_b512) else (f"process RSS {r.cpu_rss_mb:.0f} MB" if hasattr(r, "cpu_rss_mb") and not pd.isna(r.cpu_rss_mb) else "n/a")
        md.append(f"| {r.model} | {r.device} | {r.lat_b1_ms_median:.3f} | {r.lat_b1_ms_p95:.3f} | {r.throughput_b512_epochs_per_s:,.0f} | {mem} |")
    md.append("\nThe SNN is simulated step-by-step in a Python loop (50 sequential steps), so its wall-clock is dominated by interpreter and kernel-launch overhead and says nothing about spike-driven hardware. CPU RSS values are whole-process figures (they include the loaded Python environment and data), not model-only memory. GPU/CPU time is not neuromorphic energy.\n")
md.append("## Causal latency of the evidence\n")
md.append("Per-step AUC of the evidence E(t) on held-out epochs; **t90** = first time the AUC reaches 90% of the way from chance to its peak (end of the 16 ms step; mean ± SD over participants). LDA is refitted on the first t steps (training split only, every 2 steps), which makes it a causal windowed baseline.\n")
md.append("| Model | Peak AUC | Time of peak (ms) | t90 (ms) |"); md.append("|---|---|---|---|")
for m in ["opt", "rate", "orig", "lda"]:
    md.append(f"| {NAME[m]} | {L.loc[m,('peak_auc','mean')]:.3f} | {L.loc[m,('peak_ms','mean')]:.0f} ± {L.loc[m,('peak_ms','std')]:.0f} | {L.loc[m,('t90_ms','mean')]:.0f} ± {L.loc[m,('t90_ms','std')]:.0f} |")
md.append("\n**Reading:** the SNN reaches 90% of its peak evidence at the same time as the refitted-window LDA and the rate control (differences are well inside the participant SD; not tested formally), so there is **no causal-latency advantage** in time-to-evidence. What the SNN offers is a single fixed model that emits evidence every 16 ms step; the LDA needs one refit per window length to do the same.\n")
md.append("## Robustness (no retraining; AUC drop = clean − perturbed, mean over 13 participants)\n")
pc = list(Dm.columns); md.append("| Model | " + " | ".join(pc) + " |"); md.append("|---|" + "---|" * len(pc))
for m in Dm.index: md.append(f"| {NAME[m]} | " + " | ".join(f"{Dm.loc[m,c]:.3f}" for c in pc) + " |")
md.append("\nPerturbations are `make_perturbations` / `apply_perturbation` from `p300_utils.py` (Gaussian noise of 0.5/1/2 SD, 1–2 dropped channels, ±2/±4-bin circular jitter) applied to the standardised held-out input; the derivative and multi-scale features are recomputed from the perturbed input. Differences between models should be read with the participant-level SD (see `tables/robustness_auc_drop.csv` and the raw per-fold file) in mind.\n")
md.append("**Reading:** the SNN and the rate control are nearly identical in robustness (SNN drop is slightly smaller, mean 0.136 vs 0.143, a small difference that was not tested for significance). Against LDA the picture is mixed: the SNN is clearly more tolerant of timing jitter (±4 bins: 0.127 vs 0.239) but degrades more under additive noise (SD 2.0: 0.268 vs 0.217) and when two channels are dropped (0.160 vs 0.138). The original SNN shows small drops mainly because its clean AUC is already low (0.664), so its drops are not evidence of better robustness. No claim of general SNN robustness is supported; the jitter result is the only notable difference.\n")
md.append("## Assumptions and limits\n")
md.append("* Energy constants (`E_MAC_PJ=4.6`, `E_AC_PJ=0.9`, 32-bit float, 45 nm, Horowitz ISSCC 2014) are those already in `p300_utils.py`. Arithmetic only: memory/data-movement energy (usually dominant) and the cost of storing membrane/adaptation state are **not** included. A neuromorphic implementation could cut energy beyond this arithmetic count, and a conventional one would also pay for data movement; neither is measured here.")
md.append("* Counted per model: its own layers and derived features. Not counted (identical for every model): causal low-pass filtering, epoching, per-channel standardisation. Zero-padded taps of the causal convolution are counted as full MACs. Decay multiplications (β·v, ρ·w) are counted as MAC (hardware could use shifts).")
md.append("* A weight accumulate triggered by a binary spike is an AC; a weight times a graded activation is a MAC. The layer receiving analog input is always MAC.")
md.append(f"* Spike counts come from forward passes of the saved checkpoints on held-out epochs (13 participants, {recon['n']} model-fold-seed runs). {recon['n_exact']} of {recon['n']} reproduce the saved scores exactly; the rest (seed-42 jobs) differ on a minority of epochs through float non-determinism at the spike threshold (score correlation ≥ {recon['min_corr']:.4f}, largest fold-AUC difference {recon['max_auc_diff']:.4f}). AUCs in this file are those of the re-run checkpoints, which agree with the saved ones to that tolerance.")
md.append("* EEGNet-style model: **not included**. No saved checkpoints exist for it on these folds, and training one would break the 'saved checkpoints only, no new training' rule; it can be added as a separate, clearly labelled run if wanted.")
md.append("* This analysis is on BCIAUT-P300 `causal_lp`. The external ALS set was not analysed here (external results untouched).")
(R / "EFFICIENCY_SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("wrote", R / "EFFICIENCY_SUMMARY.md")
