# Analysis code

Notebooks and scripts for the P300 SNN study. The project overview, results, pipeline order and caveats are in the top-level [README](../README.md); this file says where things are. Scripts are meant to be run from this folder.

## Core (runnable pipeline, run everything from this folder)
- `p300_utils.py`: data loading, preprocessing, models and training helpers.
- `Code_Final_V_5P.ipynb`: the early two-participant pipeline. It is still needed, because `ddm_all_models.py`, `transfer_optimized_to_ddm.py` and `External/speller_ddm_external.py` load functions from it.
- `SNN_Architecture_Optimization.ipynb`, `SNN_Diagnostic_2P.ipynb`: diagnosis and tuning on SBJ01 and SBJ02.
- `make_frozen_notebook.py` builds `SNN_Frozen_Run.ipynb`, which runs the frozen configuration and the baselines. It is driven by `FROZEN_*` environment variables (participants, filter, seeds, output folder, extra models).
- `PLAN_frozen.md`, `PLAN_addendum.md`: the pre-registered plan and the filter-choice rule.
- `overnight.sh`: the full chain for the BCIAUT-P300 comparison. It retries failed steps and reuses cached folds, and saves the executed notebooks in `records/04_overnight/`. `overnight_summary.py` builds `Results/OVERNIGHT_SUMMARY.md`.

## Downstream analyses (no training)
- `ddm_all_models.py`: speller accuracy and drift-diffusion summary for all models (exploratory).
- `transfer_optimized_to_ddm.py`: the earlier optimized-only version. It needs `Results/SNN_Diagnostic_2P/cache_preproc`.
- `efficiency_run.py`, `efficiency_bench.py`, `efficiency_report.py`, `efficiency_ops.py`, `resume_efficiency.sh`: operation counts, sparsity and latency from the saved checkpoints.

## Other folders
- `records/`: executed notebooks from the tuning, filter comparison, first frozen runs and overnight chain (records only, see its README).
- `legacy/`: the early single-participant version (history only).
- `results_5p_standard/`: output of the early version; kept in place because `SNN_Frozen_Run.ipynb` reads its cache.
