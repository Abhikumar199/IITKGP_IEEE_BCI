# Spiking networks for P300 decoding

This repository holds my work on single-trial P300 decoding with spiking neural networks (SNNs), using the BCIAUT-P300 dataset. It started as a small study on one participant, where my Adaptive-LIF network lost clearly to LDA. Most of the later work was about finding out why, and whether a fixed, pre-registered fix holds up on participants I had not looked at, and then on a second dataset.

It is a research prototype, and the claims below are deliberately narrow.

## What I found

On the 13 participants that were never used for any design decision (SBJ03 to SBJ15), mean held-out ROC-AUC under leave-one-session-out was:

| Model | Mean AUC |
| --- | ---: |
| Optimized SNN | 0.838 |
| Non-spiking rate-unit control | 0.838 |
| xDAWN + LDA | 0.801 |
| LDA | 0.792 |
| Original SNN with only the per-step readout added | 0.784 |
| Original SNN | 0.664 |

The optimized SNN was higher than LDA for 10 of the 13 participants (mean difference +0.045, Wilcoxon p = 0.0034). In short, it is comparable to or above strong linear baselines on this dataset.

The points that matter more than the headline number:

- **The readout does most of the work.** Changing only the original network's readout to a per-step readout moves it from 0.664 to 0.784. That alone is +0.120 on average and better in 13 of 13 participants. The remaining changes (one spiking layer of 64 units, a causal derivative feature, multi-scale causal input) add about +0.053 more. A per-step readout is a simple, standard idea and I am not claiming it as new.
- **Spiking does not appear to be what helps.** A control with the same input, time constants, readout and training, but graded non-spiking units, scores the same (difference -0.001, p = 0.54). I do not claim a benefit from spiking here.
- **No energy advantage.** From operation counts (an estimate under stated hardware assumptions, not a measurement), the SNN and the rate-unit control need the same number of multiplications, because about 96% of them are the real-valued input convolution that both networks share. The SNN is sparse in time (mean firing rate 7.3% in the spiking layer), but that does not turn into fewer operations overall. It is also far more expensive than LDA. Details: [Results/Efficiency/EFFICIENCY_SUMMARY.md](Results/Efficiency/EFFICIENCY_SUMMARY.md).
- **Speller and drift-diffusion (DDM) analysis.** Using the saved held-out scores, the optimized SNN reaches a higher eight-way speller accuracy than LDA after 5 repetitions (0.850 against 0.761 on the 13 unseen participants, equal-variance Gaussian calibration). This is exploratory, see the limitations. Details: [Results/DDM_All_Models/SUMMARY.md](Results/DDM_All_Models/SUMMARY.md).
- **The second dataset does not repeat the gain.** On BNCI2014-008 (ALS patients, 8 participants) the frozen SNN scored 0.841 against 0.859 for LDA (mean difference -0.017, LDA higher for 7 of 8 patients, p = 0.016). The rate control scored 0.836 and the original SNN 0.593. So the optimized SNN is a large improvement over the original network, but on this dataset it is slightly below LDA, not above it. Speller results on this dataset point the same way. See [External/results/BNCI2014_008/EXTERNAL_SUMMARY.md](External/results/BNCI2014_008/EXTERNAL_SUMMARY.md) and [External/results/BNCI2014_008/speller_ddm/SPELLER_DDM_SUMMARY.md](External/results/BNCI2014_008/speller_ddm/SPELLER_DDM_SUMMARY.md).

Seed 42 and seed 123 were both run, and the numbers above are means over participants and available seeds. With n = 13 (n = 8 externally), the p-values are descriptive and no multiplicity correction was applied to them. The per-participant table and all paired comparisons are in [Results/OVERNIGHT_SUMMARY.md](Results/OVERNIGHT_SUMMARY.md).

## How the work was organised

1. **Diagnosis and tuning** on SBJ01 and SBJ02 only. [Results/SNN_Architecture_Optimization/FINAL_REPORT.md](Results/SNN_Architecture_Optimization/FINAL_REPORT.md) walks through where information is lost in the original network and how each design choice was screened using validation data. The frozen configuration has id `588406de`: per-step readout, one spiking layer of 64 units, causal derivative, multi-scale causal input.
2. **Filter decision.** The preprocessing filter was chosen on validation data from SBJ01 and SBJ02 (`causal_lp`, a forward-only 20 Hz low-pass, with baseline subtraction handling slow drift). Earlier versions used a zero-phase filter, which is not causal. The comparison runs are kept in `Results/Frozen_P0_lda_*`, and the rule is in [Analysis/PLAN_addendum.md](Analysis/PLAN_addendum.md).
3. **Pre-registered test** of the frozen configuration. The plan was written before any result for SBJ03 to SBJ15 existed: [Analysis/PLAN_frozen.md](Analysis/PLAN_frozen.md). Nothing was retuned on held-out sessions, and all participants are reported.
4. **Overnight chain** (`overnight.sh`): optimized, original, ablation and rate-control models for both seeds, then the summary table.
5. **Speller and DDM, then efficiency**, both computed from the saved checkpoints and scores without any further training.
6. **External validation** on BNCI2014-008, with the plan written before any model was run on it: [External/PLAN_external.md](External/PLAN_external.md).

## Pipeline order

Run from `Analysis/` unless noted. The scripts assume my local paths (`E:\IIT KGP IEEE`, through Git Bash), so adjust them first.

| Step | What | Files | Output |
| --- | --- | --- | --- |
| 0 | Shared code: loading, preprocessing, models, training | `p300_utils.py` | |
| 1 | Diagnosis and tuning on SBJ01, SBJ02 | `SNN_Diagnostic_2P.ipynb`, `SNN_Architecture_Optimization.ipynb`; executed `opt_*` notebooks are in `Analysis/records/01_tuning` | `Results/SNN_Diagnostic_2P`, `Results/SNN_Architecture_Optimization` (holds `best_config.json`) |
| 2 | Filter comparison (zero-phase, causal band-pass, causal low-pass) | `frozen_lda_zerophase`, `frozen_lda_causal_bp`, `frozen_lda_causal_lp` (in `Analysis/records/02_filter_comparison`) | `Results/Frozen_P0_lda_*` |
| 3 | Frozen run, driven by `FROZEN_*` environment variables | `make_frozen_notebook.py` generates `SNN_Frozen_Run.ipynb` | `Results/Frozen_P0/P1/P2_causal_lp` (first executed runs in `Analysis/records/03_first_frozen_runs`) |
| 4 | Full chain for both seeds, with ablation and rate control | `overnight.sh` executes `SNN_Frozen_Run.ipynb` per phase and seed (executed copies go to `Analysis/records/04_overnight`), then runs `overnight_summary.py` | `Results/OVERNIGHT_SUMMARY.md` |
| 5 | Speller accuracy and DDM, all models | `ddm_all_models.py`; `transfer_optimized_to_ddm.py` for the earlier optimized-only version | `Results/DDM_All_Models`, `Results/SNN_DDM_Optimized` |
| 6 | Efficiency from saved checkpoints | `resume_efficiency.sh` runs `efficiency_run.py`, `efficiency_bench.py`, `efficiency_report.py` | `Results/Efficiency` |
| 7 | External BNCI2014-008 (run from `External/`) | `dl_2014_008.py`, `preprocess_external.py`, `make_external_notebook.py`, `run_bnci2014_008.sh`, `external_summary.py`, `speller_ddm_external.py` | `External/results/BNCI2014_008` |

`Code_Final_V_5P.ipynb` is also still used: several scripts load functions from it (LLR calibration, trial table, DDM fit), so do not remove it.

## Data and preprocessing

- BCIAUT-P300: 15 participants, 7 sessions each, 8 EEG channels, 250 Hz.
- Epochs cover 0 to 800 ms after the stimulus, average-pooled by 4 samples into 50 time steps, with a baseline taken from -200 to 0 ms.
- Evaluation is leave-one-session-out, so every test session is unseen during training.
- Baselines (LDA, xDAWN+LDA) use the same folds and the same preprocessing.
- BNCI2014-008: 8 ALS patients, 8 channels, one session each. There is no second session, so each patient's characters are split into 7 contiguous groups of 5 and used as "pseudo-sessions". These are consecutive stretches of one recording, so the results may be more optimistic than a true cross-session test.

## Limitations

- BCIAUT-P300 is a single dataset of 15 participants. On the second dataset the optimized SNN did not beat LDA.
- The gain is mostly explained by the readout, and a non-spiking model does equally well, so this work does not show an advantage of spiking, in accuracy or in estimated energy.
- The p-values come from a small number of participants and are not corrected for multiple comparisons, except where a table says Holm.
- Results use two seeds.
- The speller and DDM analyses are exploratory. The DDM decision time is counted in stimulus repetitions, not human reaction time, and the LLR calibration assumes equal-variance Gaussian classes.
- Energy figures are estimates from operation counts, not measurements.
- The early SBJ01 results (SNN 0.663 against LDA 0.781 with a zero-phase filter) came from the original model and filter. They are kept in the repository as history, but they no longer describe the current model.

## Repository layout

- `Analysis/`: the runnable pipeline (notebooks, scripts, plans), plus `records/` (executed notebooks from tuning, the filter comparison, first runs and the overnight chain) and `legacy/` (the early single-participant version). See [Analysis/README.md](Analysis/README.md).
- `External/`: the BNCI2014-008 pipeline, plan and results. See [External/README.md](External/README.md).
- `Results/`: result tables, reports and per-run outputs, including checkpoints. See [Results/README.md](Results/README.md).
- `PApers/`: the paper draft and background reading.
- `results_snn_ddm/`: output of the early single-participant version, kept as history.

`Dataset/` (the raw BCIAUT-P300 files) and a local scratch folder are not in the repository, and neither are large preprocessing caches. You need to obtain BCIAUT-P300 from its source yourself and follow its terms. Python packages are listed in `requirements.txt`.

## Reproducing and resuming

Finished jobs are cached per fold, so re-running a script resumes where it stopped instead of starting over.

```bash
# main comparison on BCIAUT-P300 (optimized, original, ablation, rate control; seeds 42 and 123)
bash Analysis/overnight.sh

# speller and DDM, from the saved scores (no training)
cd Analysis && python ddm_all_models.py

# efficiency, from the saved checkpoints
bash Analysis/resume_efficiency.sh

# external validation on BNCI2014-008
bash External/run_bnci2014_008.sh
```

## Citation

Please cite the original BCIAUT-P300 and BNCI2014-008 publications when you use those datasets. There is no formal publication for this repository yet.
