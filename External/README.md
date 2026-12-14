# External validation: BNCI2014-008

The frozen configuration and the baselines, run on a second dataset (8 ALS patients). The plan, written before any model was run, is in [PLAN_external.md](PLAN_external.md). Results and caveats are in the top-level [README](../README.md).

Order: `dl_2014_008.py` (download, into `mne_data/`, not kept in the repository) then `preprocess_external.py` (writes `preprocessed/`) then `make_external_notebook.py` (builds `SNN_External_Run.ipynb` from the frozen notebook) then `run_bnci2014_008.sh` (executed copies in `executed/`, results in `results/BNCI2014_008`) then `external_summary.py` and `speller_ddm_external.py`.

`inspect_2014_008.py`, `probe2.py` and `probe_stim.py` are one-off scripts used to check the file and trigger layout before preprocessing.
