# Analysis code

Notebooks and scripts for the P300 SNN study. The project overview, results and caveats are in the top-level [README](../README.md), so this file only says where things are.

- `p300_utils.py`: data loading, preprocessing, models and training helpers.
- `SNN_Frozen_Run.ipynb`: runs the frozen configuration and the baselines. It is driven by `FROZEN_*` environment variables (participants, filter, seeds, output folder, extra models).
- `overnight.sh`: the full chain for the BCIAUT-P300 comparison. It retries failed steps and reuses cached folds.
- `overnight_summary.py`: builds `Results/OVERNIGHT_SUMMARY.md`.
- `ddm_all_models.py`: speller accuracy and drift-diffusion summary (exploratory).
- `opt_*.ipynb`, `SNN_Architecture_Optimization.ipynb`, `SNN_Diagnostic_2P.ipynb`: the diagnosis and tuning on SBJ01 and SBJ02.
- `PLAN_frozen.md`, `PLAN_addendum.md`: the pre-registered plan and the filter-choice rule.

Older notebooks (`Code_Final_V*.ipynb`, `abhi.ipynb`, `Test_Pipeline.ipynb`) and the `.pth` and `.npz` files at this level come from the early single-participant version and are kept as a record.
