# Reproducibility report

Generated 2026-12-11 17:43. Device: cuda. V5 notebook sha256 9a491ffc1abd.

## 1. V5 cache vs diagnostic notebook (same fold, same training seed formula, base seed 42)

* `lif`: 1/14 folds are bit-identical (max |score difference| < 1e-6); mean |test AUC difference| 0.010, max 0.023; evaluation set size identical in 14/14 folds.
* `adlif_base`: 1/14 folds are bit-identical (max |score difference| < 1e-6); mean |test AUC difference| 0.086, max 0.184; evaluation set size identical in 14/14 folds.

* Adaptive-LIF: bit-identical in 1 fold(s) (SBJ01/S1) and different in 13. Training time per epoch in the folds that differ: V5 cache 2.6 s vs diagnostic 8.6 s; epochs trained: V5 cache 19.8 vs diagnostic 29.8; best validation AUC: V5 cache 0.539 vs diagnostic 0.628.

  A bit-identical fold proves that model, training function, seed, split and evaluation samples are equivalent for that fold. A different training-time profile and early-stopping behaviour in the other folds is not a numerical-noise pattern; it indicates that those V5 cache entries were produced under another code or hyper-parameter state. The V5 cache file name contains only participant, session, model and seed (no configuration signature), so such stale entries are indistinguishable from valid ones. Treat the V5 cache for those folds as untrusted; the diagnostic jobs (configuration signature in the folder name, same logic as here) are the reference.

## 2. Code equivalence and run-to-run noise (this machine, 3 epochs, SBJ01/S01, same seed)

* V5 `train_one` vs configurable trainer: validation AUC 0.5339 vs 0.5339; max |score difference| 0.00e+00.
* Two identical runs of the configurable trainer: validation AUC 0.5339 vs 0.5339; max |score difference| 0.00e+00.
* Reading: if the V5-vs-new difference is of the same order as the run-to-run difference, the two trainers are equivalent and the residual is numerical noise. Compare both numbers with the fold-level differences above (up to several tenths of score units and about 0.1 AUC): noise of this size would have to appear in the run-to-run row too.

## 3. Hyper-parameters, seeds, samples

* Hyper-parameters now: {'H1': 64, 'H2': 64, 'BATCH': 256, 'MAX_EPOCHS': 30, 'PATIENCE': 6}; V5 cache run info: {'H1': 64, 'H2': 64, 'BATCH': 256, 'MAX_EPOCHS': 30, 'PATIENCE': 6, 'N_SEEDS_MAIN': 1, 'N_SEEDS_ABL': 1, 'MC_PASSES': 8, 'RUN_ABLATIONS': False}.
* Seeds: training seed = base seed + 10000 x participant index + 100 x session index; for base seed 42 this equals the V5 job `s0` (asserted above).
* Evaluation samples: fold partitions come from the V5 split seed and are asserted disjoint; the cached and new test sets have the same size where compared (table above).
* Model equivalence: unit test above asserts identical parameter names, initialisation and forward pass between V5 `P300SNN` and the configurable model for the original settings.

## 4. Consequence for this study

Baselines for Adaptive-LIF and LIF are taken from the diagnostic notebook, which was trained and logged with one signature for all 14 folds and two seeds (seed-to-seed AUC difference about 0.005). The V5 cache is used only in this report.