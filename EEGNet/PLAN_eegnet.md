# EEGNet baseline plan (written 2026-12-15, before any full-run result exists)

Purpose: add a standard compact CNN baseline (EEGNet) on the same data, folds, splits and scoring as the frozen SNN/LDA pipeline, so the comparison is fair.
Nothing in `Analysis/`, `Results/` or `External/` is modified; they are only read. All EEGNet output is under `EEGNet/results/`.

## Protocol (identical to the frozen pipeline, enforced in code)
- Data: the frozen `causal_lp` tensors only (forward-only 20 Hz low-pass, baseline -200..0 ms, 0-800 ms average-pooled by 4 -> 50 steps x 8 channels).
  BCIAUT-P300 tensors are read from the existing `Results/Frozen_P{0,1,2}_causal_lp/cache_preproc` (same participant sets, hence same cache key). BNCI2014-008 from `External/preprocessed/BNCI2014_008_causal_lp_g7.npz`. Zero-phase and the stale V5 cache are never used.
- Folds and splits: built by the unchanged frozen code (V5 cell 10): BCIAUT leave-one-session-out (14 + 56 + 35 folds); BNCI2014-008 7 pseudo-session folds per patient (56 folds). The same train / early-stopping / calibration block splits (15% / 15%). The run asserts, for every fold, that the held-out indices equal those in the existing saved LDA scores.
- Input standardisation: per-channel mean/SD from the fold's training split only (same as the LDA input). No clipping, no augmentation.
- Seeds 42 and 123, model seed = seed + 10000 * participant index + 100 * session index (same rule as the SNN runs).
- Held-out scores are saved in the existing format: `<participant>_S<session>__eegnet__seed<seed>.npz` with `z_es, z_ca, z_te, idx_te, best_val_auc`.

## EEGNet hyper-parameters (fixed now; NOT tuned, no selection of any kind)
Standard EEGNet-8,2 (Lawhern et al. 2018), adapted only for 8 channels and 50 time steps (62.5 Hz effective rate after pooling):
- F1 = 8, D = 2, F2 = 16; ELU; batch norm; dropout 0.5 (the within-subject value in the paper).
- Temporal kernel 32 (about fs/2, the paper's rule: 64 at 128 Hz), 'same' padding. Separable kernel 8 (fs/8; 16 at 128 Hz in the paper). Average pooling 2 then 4 (paper: 4 then 8; that would reduce 50 steps to 1). Flattened size 16 x 6 = 96, one logit output.
- Max-norm 1 on the depthwise spatial conv, 0.25 on the output layer (as in the paper).
- Adam, lr 1e-3, batch 64, no weight decay, no LR schedule. Loss: BCE with pos_weight = sqrt(n_neg/n_pos) from the training labels (same loss weighting as the frozen SNN).
- Up to 100 epochs, early stopping on validation AUC of the early-stopping split, patience 10, best-validation checkpoint restored. (The SNN used max 30 epochs and patience 6; EEGNet gets more because its standard recipe trains longer. Both pick the checkpoint on validation AUC only.)
- Because no selection is allowed on held-out data and the plan allows selection only on SBJ01/SBJ02, I do no selection at all: SBJ01/SBJ02 are run with the same fixed settings and reported separately from the 13 unseen participants.

## What was looked at before this plan
Only an engineering smoke test (3 epochs, first session of SBJ01/SBJ02 and one fold per BNCI patient) to check that the code runs and the folds match. Its AUCs were not used for any decision and its outputs were deleted.

## Reporting
- Per-participant AUC (mean over sessions, per seed and averaged over seeds) on the 13 unseen BCIAUT participants (SBJ03-SBJ15) and the 8 ALS patients; SBJ01/SBJ02 shown separately.
- Paired Wilcoxon over participants of EEGNet versus LDA, xDAWN+LDA, optimized SNN and rate-unit control, from the existing saved scores (`Results/Frozen_P*_causal_lp/scores`, `External/results/BNCI2014_008/scores`). No multiplicity correction; descriptive.
- Speller accuracy curves from the saved scores with the existing speller scripts' logic, if the existing code can be reused without changing it.
- Everything is reported, no participant or fold dropped. If a fold fails it is re-run, never skipped silently.
