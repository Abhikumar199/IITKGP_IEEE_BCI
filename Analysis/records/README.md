# Records of executed notebooks

These are executed copies of notebooks from earlier stages of the work, kept so that every reported number can be traced to a run. Nothing in the code reads them. They are not meant to be re-run in place: the notebooks expect to run from `Analysis/` (next to `p300_utils.py` and `Code_Final_V_5P.ipynb`). To reproduce a run, use `Analysis/SNN_Frozen_Run.ipynb` with the `FROZEN_*` environment variables, or `Analysis/overnight.sh`.

- `01_tuning/`: diagnosis and tuning on SBJ01 and SBJ02 (`opt_*`).
- `02_filter_comparison/`: zero-phase, causal band-pass and causal low-pass filter comparison.
- `03_first_frozen_runs/`: the first frozen runs, the baseline-only runs and the second-seed runs.
- `04_overnight/`: output of `overnight.sh` (it now writes here).
