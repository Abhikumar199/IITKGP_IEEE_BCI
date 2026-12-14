# Efficiency of the frozen Adaptive-LIF SNN: honest summary

**Scope.** Frozen config `588406de` (1 spiking layer of 64, per-step readout, causal derivative, multi-scale causal input), `causal_lp` data only, the 13 participants never used for model selection (SBJ03–SBJ15; 91 held-out sessions × seeds 42 and 123), evaluated from SAVED checkpoints. No training, no retuning, no model selection. All energies below are **estimates from operation counts under stated hardware assumptions, not measurements.**

## Verdict (read this first)

* **Versus the non-spiking rate-unit control (same input layer, same readout, same AUC 0.838 vs 0.838): no defensible advantage.** Estimated multiplies per epoch are 160,400 (SNN) vs 160,400 (control, dense) — ratio 1.00; estimated 32-bit energy 750 nJ vs 747 nJ (ratio 1.00). Spiking removes the 3,200 readout multiplies of the control but adds 3,200 adaptation-decay multiplies, so the totals are equal. If the control skips its zero activations (3200 → 322 readout multiplies), it is slightly cheaper than the SNN (733 nJ).
* **Why:** 96% of the SNN's multiplications are the analog-input layer (causal multi-scale convolution on 16 real-valued channels, 154,000 MAC). That layer is a MAC in the SNN **and** in the control, and spiking cannot change it. The spike-driven part of the network (readout) costs only ~233 accumulates per epoch.
* **Versus LDA / xDAWN+LDA: the SNN is far more expensive**, ~401× more multiplies and ~371× more estimated energy than LDA (2.0 nJ), for +0.045 AUC (0.838 vs 0.792). The AUC gain is real (see accuracy results), the energy cost is a trade-off, not a saving.
* **Versus the original SNN** (0.664 AUC): the original is cheaper in raw multiplies (38,500 MAC; it has a plain 8-channel linear input and a spike-driven second layer) but is much less accurate. Cheaper-but-worse is not an efficiency win.
* **Claims we can support:** (1) the network is sparse in time (mean layer-1 firing rate 7.3%, ~233 spikes per 50-step epoch from 3,200 neuron-steps), so the *spike-driven* operations are few; (2) at equal accuracy the SNN matches the rate control and is neither cheaper nor costlier in estimated arithmetic; (3) the model is causal and streaming, producing evidence per 16 ms step. **Claims we cannot support:** 'N-fold fewer multiplications', 'lower energy than the non-spiking network', or any measured energy saving.

## Per-model table (mean over the 13 unseen participants; counts per 0–800 ms epoch)

| Model | AUC (mean ± SD over participants) | Params | MAC | AC | Est. energy fp32 (nJ) | Est. energy int8 (nJ)* | MAC vs SNN |
|---|---|---|---|---|---|---|---|
| Frozen Adaptive-LIF (optimized SNN) | 0.838 ± 0.063 | 6,516 | 160,400 | 13,549 | 750.0 | 37.30 | 1.00× |
| Rate-unit control (same net, ReLU) | 0.838 ± 0.061 | 6,452 | 160,400 | 9,651 | 746.5 | 37.18 | 1.00× |
| Rate-unit control, zero-skipping readout | 0.838 ± 0.061 | 6,452 | 157,522 | 9,651 | 733.3 | 36.52 | 0.98× |
| Original 2-layer Adaptive-LIF | 0.664 ± 0.089 | 5,108 | 38,500 | 42,883 | 215.7 | 10.14 | 0.24× |
| LDA | 0.792 ± 0.058 | 201 | 400 | 201 | 2.0 | 0.10 | 0.00× |
| xDAWN+LDA | 0.801 ± 0.043 | n/a | 1,800 | 101 | 8.4 | 0.42 | 0.01× |

*int8 uses 0.23 pJ per MAC and 0.03 pJ per add (8-bit integer, Horowitz, ISSCC 2014, "Computing's energy problem"). These values were taken from that paper's published table as commonly reproduced, **not re-verified here**, and the models were never quantised, so int8 accuracy is untested; treat the int8 column as illustrative only. xDAWN+LDA parameters: spatial filter (8×4) + LDA (101) per fold, not read from a checkpoint.

### Operation breakdown (per epoch)

| Model | MAC analog input | MAC neuron state (decay) | MAC readout | AC spike-driven | AC other (membrane adds, reset, bias, cumsum) |
|---|---|---|---|---|---|
| Frozen Adaptive-LIF (optimized SNN) | 154,000 | 6,400 | 0 | 233 | 13,316 |
| Rate-unit control (same net, ReLU) | 154,000 | 3,200 | 3,200 | 0 | 9,651 |
| Original 2-layer Adaptive-LIF | 25,600 | 12,800 | 100 | 16,323 | 26,559 |
| LDA | 400 | 0 | 0 | 0 | 201 |
| xDAWN+LDA | 1,800 | 0 | 0 | 0 | 101 |

## Sparsity (measured on held-out epochs from the saved checkpoints)

* Frozen SNN layer-1 firing rate **7.3%** of neuron-steps (≈233 spikes / epoch of 3,200 neuron-steps); silent neurons (never fire on held-out data): 0.0%; epochs with zero spikes: 0.0%. Spike count is nearly input-independent: 235 (target) vs 232 (non-target) per epoch, so there is no data-dependent saving.
* Original SNN: layer 1 7.9%, layer 2 5.5%.
* Rate control: 10.0% of ReLU activations are non-zero (322 per epoch) — its activity is **also sparse**, which is why zero-skipping closes the gap.
* **Caveat (central):** the input layer receives analog values and is counted as MAC; sparsity applies only to what comes after it.

## Size, training and memory

| Model | Params | fp32 weights (kB) | Training time per fold (s, mean) | Peak GPU memory during training (MB) |
|---|---|---|---|---|
| Frozen Adaptive-LIF (optimized SNN) | 6,516 | 25.5 | 82 | 124 |
| Rate-unit control (same net, ReLU) | 6,452 | 25.2 | 57 | 122 |
| Original 2-layer Adaptive-LIF | 5,108 | 20.0 | 188 | 97 |
| LDA | 201 | 0.79 | 0.21 | n/a (CPU) |

Training times come from the saved job records (RTX 2050, wall-clock of the original training runs, so treat as indicative). Training the SNN takes orders of magnitude longer than fitting LDA.

## Measured latency and throughput on this machine (wall-clock, NOT neuromorphic)

GPU: NVIDIA GeForce RTX 2050; torch 2.6.0+cu124; CPU logical cores 12; one fold (SBJ11/S01), PyTorch/sklearn implementations, median of 100 runs (batch 1) and 20 runs (batch 512).

| Model | Device | Latency, 1 epoch (ms, median) | p95 (ms) | Throughput, batch 512 (epochs/s) | Peak inference memory |
|---|---|---|---|---|---|
| opt | cpu_1thread | 6.081 | 9.523 | 21,603 | process RSS 945 MB |
| opt | cpu_12threads | 5.321 | 6.129 | 20,218 | process RSS 948 MB |
| opt | cuda | 11.310 | 15.064 | 42,319 | GPU 29 MB |
| rate | cpu_1thread | 1.708 | 2.422 | 23,772 | process RSS 1358 MB |
| rate | cpu_12threads | 2.516 | 3.213 | 30,841 | process RSS 1358 MB |
| rate | cuda | 4.744 | 6.320 | 114,851 | GPU 29 MB |
| orig | cpu_1thread | 8.170 | 11.053 | 17,738 | process RSS 1343 MB |
| orig | cpu_12threads | 8.353 | 9.263 | 16,521 | process RSS 1344 MB |
| orig | cuda | 23.802 | 30.526 | 21,659 | GPU 34 MB |
| lda_sklearn | cpu_default | 0.212 | 0.388 | 302,985 | process RSS 1398 MB |
| lda_numpy_folded | cpu_default | 0.019 | 0.028 | 481,361 | process RSS 1398 MB |

The SNN is simulated step-by-step in a Python loop (50 sequential steps), so its wall-clock is dominated by interpreter and kernel-launch overhead and says nothing about spike-driven hardware. CPU RSS values are whole-process figures (they include the loaded Python environment and data), not model-only memory. GPU/CPU time is not neuromorphic energy.

## Causal latency of the evidence

Per-step AUC of the evidence E(t) on held-out epochs; **t90** = first time the AUC reaches 90% of the way from chance to its peak (end of the 16 ms step; mean ± SD over participants). LDA is refitted on the first t steps (training split only, every 2 steps), which makes it a causal windowed baseline.

| Model | Peak AUC | Time of peak (ms) | t90 (ms) |
|---|---|---|---|
| Frozen Adaptive-LIF (optimized SNN) | 0.838 | 776 ± 20 | 562 ± 83 |
| Rate-unit control (same net, ReLU) | 0.839 | 781 ± 21 | 575 ± 91 |
| Original 2-layer Adaptive-LIF | 0.676 | 560 ± 60 | 526 ± 65 |
| LDA | 0.797 | 755 ± 42 | 564 ± 58 |

**Reading:** the SNN reaches 90% of its peak evidence at the same time as the refitted-window LDA and the rate control (differences are well inside the participant SD; not tested formally), so there is **no causal-latency advantage** in time-to-evidence. What the SNN offers is a single fixed model that emits evidence every 16 ms step; the LDA needs one refit per window length to do the same.

## Robustness (no retraining; AUC drop = clean − perturbed, mean over 13 participants)

| Model | drop_1ch | drop_2ch | jitter_2bins | jitter_4bins | noise_0.5 | noise_1.0 | noise_2.0 | mean_drop |
|---|---|---|---|---|---|---|---|---|
| Frozen Adaptive-LIF (optimized SNN) | 0.022 | 0.160 | 0.032 | 0.127 | 0.130 | 0.210 | 0.268 | 0.136 |
| Rate-unit control (same net, ReLU) | 0.027 | 0.166 | 0.034 | 0.132 | 0.135 | 0.224 | 0.283 | 0.143 |
| Original 2-layer Adaptive-LIF | 0.013 | 0.096 | 0.010 | 0.040 | 0.027 | 0.068 | 0.114 | 0.053 |
| LDA | 0.026 | 0.138 | 0.082 | 0.239 | 0.086 | 0.159 | 0.217 | 0.135 |

Perturbations are `make_perturbations` / `apply_perturbation` from `p300_utils.py` (Gaussian noise of 0.5/1/2 SD, 1–2 dropped channels, ±2/±4-bin circular jitter) applied to the standardised held-out input; the derivative and multi-scale features are recomputed from the perturbed input. Differences between models should be read with the participant-level SD (see `tables/robustness_auc_drop.csv` and the raw per-fold file) in mind.

**Reading:** the SNN and the rate control are nearly identical in robustness (SNN drop is slightly smaller, mean 0.136 vs 0.143, a small difference that was not tested for significance). Against LDA the picture is mixed: the SNN is clearly more tolerant of timing jitter (±4 bins: 0.127 vs 0.239) but degrades more under additive noise (SD 2.0: 0.268 vs 0.217) and when two channels are dropped (0.160 vs 0.138). The original SNN shows small drops mainly because its clean AUC is already low (0.664), so its drops are not evidence of better robustness. No claim of general SNN robustness is supported; the jitter result is the only notable difference.

## Assumptions and limits

* Energy constants (`E_MAC_PJ=4.6`, `E_AC_PJ=0.9`, 32-bit float, 45 nm, Horowitz ISSCC 2014) are those already in `p300_utils.py`. Arithmetic only: memory/data-movement energy (usually dominant) and the cost of storing membrane/adaptation state are **not** included. A neuromorphic implementation could cut energy beyond this arithmetic count, and a conventional one would also pay for data movement; neither is measured here.
* Counted per model: its own layers and derived features. Not counted (identical for every model): causal low-pass filtering, epoching, per-channel standardisation. Zero-padded taps of the causal convolution are counted as full MACs. Decay multiplications (β·v, ρ·w) are counted as MAC (hardware could use shifts).
* A weight accumulate triggered by a binary spike is an AC; a weight times a graded activation is a MAC. The layer receiving analog input is always MAC.
* Spike counts come from forward passes of the saved checkpoints on held-out epochs (13 participants, 546 model-fold-seed runs). 392 of 546 reproduce the saved scores exactly; the rest (seed-42 jobs) differ on a minority of epochs through float non-determinism at the spike threshold (score correlation ≥ 0.9983, largest fold-AUC difference 0.0013). AUCs in this file are those of the re-run checkpoints, which agree with the saved ones to that tolerance.
* EEGNet-style model: **not included**. No saved checkpoints exist for it on these folds, and training one would break the 'saved checkpoints only, no new training' rule; it can be added as a separate, clearly labelled run if wanted.
* This analysis is on BCIAUT-P300 `causal_lp`. The external ALS set was not analysed here (external results untouched).
