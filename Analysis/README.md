# Analysis code

Notebooks and scripts for the P300 SNN study. The project overview, results, pipeline order and caveats are in the top-level [README](../README.md); this file says where things are. Scripts are meant to be run from this folder.

## Core
- `p300_utils.py`: data loading, preprocessing, models and training helpers.
- `Code_Final_V_5P.ipynb`: the early two-participant pipeline. It is still needed, because `ddm_all_models.py`, `transfer_optimized_to_ddm.py` and `External/speller_ddm_external.py` load functions from it.
- `make_frozen_notebook.py` builds `SNN_Frozen_Run.ipynb`, which runs the frozen configuration and the baselines. It is driven by `FROZEN_*` environment variables (participants, filter, seeds, output folder, extra models).
- `PLAN_frozen.md`, `PLAN_addendum.md`: the pre-registered plan and the filter-choice rule.

## Runs
- `overnight.sh`: the full chain for the BCIAUT-P300 comparison. It retries failed steps and reuses cached folds. The executed notebooks it produces are `ovn_p{0,1,2}_s{42,123}.ipynb`. `overnight_summary.py` builds `Results/OVERNIGHT_SUMMARY.md`.
- `frozen_p0/p1/p2.ipynb`, `baselines_Frozen_*.ipynb`, `frozen_seed2_*.ipynb`: the first executed frozen runs, kept as a record.
- `frozen_lda_zerophase`, `frozen_lda_causal_bp`, `frozen_lda_causal_lp`: the filter comparison.
- `opt_*.ipynb`, `SNN_Architecture_Optimization.ipynb`, `SNN_Diagnostic_2P.ipynb`: the diagnosis and tuning on SBJ01 and SBJ02.

## Downstream analyses (no training)
- `ddm_all_models.py`: speller accuracy and drift-diffusion summary for all models (exploratory).
- `transfer_optimized_to_ddm.py`: the earlier optimized-only version. It needs `Results/SNN_Diagnostic_2P/cache_preproc`.
- `efficiency_run.py`, `efficiency_bench.py`, `efficiency_report.py`, `efficiency_ops.py`, `resume_efficiency.sh`: operation counts, sparsity and latency from the saved checkpoints.

## Early single-participant version (history)
`Code_Final_V.ipynb`, `abhi.ipynb`, `Test_Pipeline.ipynb`, `make_report.py`, `results_5p_standard/`, `results_b256_check/`, `gpu_results/` and the `.pth` and `.npz` files at this level come from the early version and are kept as a record.
