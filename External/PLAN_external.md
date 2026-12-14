# External validation plan: BNCI2014-008 (written 2026-12-14, before any model has been run on this dataset)

Dataset: BNCI2014-008 via MOABB (MNE_DATA = External/mne_data). 8 ALS patients, 8 EEG channels (Fz, Cz, Pz, Oz, P3, P4, PO7, PO8), 256 Hz,
1 session and 1 run per patient, 4200 flashes (700 targets) per patient = 35 characters x 10 repetitions x 12 flashes, SOA 250 ms.
Channels: all 8 (same names and order as BCIAUT-P300).

Preprocessing (External/preprocess_external.py): epoch -200..+800 ms; linear-interpolation resampling 256 -> 250 Hz (no zero-phase filter);
causal_lp only (forward-only 4th-order Butterworth low-pass 20 Hz, state initialised at first sample); baseline = mean of -200..0 ms;
0-800 ms average-pooled by 4 -> 50 SNN steps. Zero-phase is never used. The stale V5 cache is never used.

Fold scheme: THERE IS NO SECOND SESSION. Each patient's 35 characters (blocks) are split into 7 contiguous groups of 5 characters
("pseudo-sessions"). Leave-one-pseudo-session-out: 7 folds per patient, 56 folds in total. Pseudo-sessions are NOT real sessions: they are
consecutive stretches of one recording, so cross-fold performance may be optimistic relative to a true cross-session test.
Chosen over literal leave-one-character-out (280 folds, 20+ h) for compute. Within the training groups, whole characters are split
15% early-stopping / 15% calibration / rest training, exactly as in the BCIAUT notebook code.

Models, all on identical folds and preprocessed tensors: frozen config 588406de (perstep readout, 1 spiking layer of 64, causal derivative,
multi-scale input; read from the original best_config.json, id asserted), LDA, xDAWN+LDA (4 filters), original Adaptive-LIF SNN,
non-spiking rate-unit control. Seeds 42 and 123. NO retuning of anything after seeing held-out results.
Statistics: per-patient mean AUC over the 7 pseudo-sessions, mean over 8 patients, paired Wilcoxon over patients (n = 8, minimum possible
two-sided p = 0.0078) for opt vs LDA and opt vs xDAWN+LDA, plus opt vs orig and opt vs rate. Everything is reported, no patient dropped.
No novelty is claimed for the per-step readout.
Second external dataset (BNCI2015-003, healthy) follows only after this one is reported.
