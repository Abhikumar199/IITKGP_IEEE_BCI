# Spiking networks for P300 decoding

This repository holds my work on single-trial P300 decoding with spiking neural networks (SNNs), using the BCIAUT-P300 dataset. It started as a small study on one participant, where my Adaptive-LIF network lost clearly to LDA. Most of the later work was about finding out why, and whether a fixed, pre-registered fix holds up on participants I had not looked at.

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

Three caveats matter more than the headline number:

- **The readout does most of the work.** Changing only the original network's readout to a per-step readout moves it from 0.664 to 0.784. That alone is +0.120 on average and better in 13 of 13 participants. The remaining changes (one spiking layer of 64 units, a causal derivative feature, multi-scale causal input) add about +0.053 more. A per-step readout is a simple, standard idea and I am not claiming it as new.
- **Spiking does not appear to be what helps.** A control with the same input, time constants, readout and training, but graded non-spiking units, scores the same (difference -0.001, p = 0.54). I do not claim a benefit from spiking here.
- **Seed 42 and seed 123 were both run**, and the numbers above are means over participants and available seeds. With n = 13, the p-values are descriptive and no multiplicity correction was applied.

The per-participant table and all paired comparisons are in [Results/OVERNIGHT_SUMMARY.md](Results/OVERNIGHT_SUMMARY.md).

## How the work was organised

- **Diagnosis and tuning** on SBJ01 and SBJ02 only. [Results/SNN_Architecture_Optimization/FINAL_REPORT.md](Results/SNN_Architecture_Optimization/FINAL_REPORT.md) walks through where information is lost in the original network and how each design choice was screened using validation data. The frozen configuration has id `588406de`: per-step readout, one spiking layer of 64 units, causal derivative, multi-scale causal input.
- **Pre-registered test** of that frozen configuration. The plan was written before any result for SBJ03 to SBJ15 existed: [Analysis/PLAN_frozen.md](Analysis/PLAN_frozen.md), with the filter-choice rule in [Analysis/PLAN_addendum.md](Analysis/PLAN_addendum.md). Nothing was retuned on held-out sessions, and all participants are reported.
- **Filter.** The preprocessing filter was chosen on validation data from SBJ01 and SBJ02 (`causal_lp`, a forward-only 20 Hz low-pass, with baseline subtraction handling slow drift). Earlier versions used a zero-phase filter, which is not causal.
- **External validation** on a second dataset, described next.

## Data and preprocessing

- BCIAUT-P300: 15 participants, 7 sessions each, 8 EEG channels, 250 Hz.
- Epochs cover 0 to 800 ms after the stimulus, average-pooled by 4 samples into 50 time steps, with a baseline taken from -200 to 0 ms.
- Evaluation is leave-one-session-out, so every test session is unseen during training.
- Baselines (LDA, xDAWN+LDA) use the same folds and the same preprocessing.

## External validation (in progress)

I am running the same frozen configuration and baselines on BNCI2014-008, a P300 speller dataset recorded from ALS patients (8 patients, 8 channels). There is no second session in that dataset, so each patient's characters are split into 7 contiguous groups of 5 and used as "pseudo-sessions". These are consecutive stretches of one recording, so the results may be more optimistic than a true cross-session test. The plan is in [External/PLAN_external.md](External/PLAN_external.md), written before any model was run on this data.

This run has not finished and I have no results from it yet, so there are no external numbers in this README.

## Limitations

- BCIAUT-P300 is a single dataset, and the participants are 15 people. The external check is not finished.
- The gain is mostly explained by the readout, and a non-spiking model does equally well, so this work does not show an advantage of spiking.
- The p-values come from a small number of participants and are not corrected for multiple comparisons.
- Results use two seeds.
- The speller and drift-diffusion (DDM) analyses in [Results/DDM_All_Models/SUMMARY.md](Results/DDM_All_Models/SUMMARY.md) are exploratory. The DDM decision time is counted in stimulus repetitions, not human reaction time, and the LLR calibration assumes equal-variance Gaussian classes.
- The early SBJ01 results (SNN 0.663 against LDA 0.781 with a zero-phase filter) came from the original model and filter. They are kept in the repository as history, but they no longer describe the current model.

## Repository layout

- `Analysis/`: notebooks, scripts and the plans (`p300_utils.py`, `SNN_Frozen_Run.ipynb`, `overnight.sh`, `ddm_all_models.py`).
- `External/`: preprocessing, notebook and run script for BNCI2014-008, plus its plan.
- `Results/`: result tables, reports and per-run outputs. I keep all of these, including superseded ones.
- `PApers/`: the paper draft and background reading.

`Dataset/` (the raw BCIAUT-P300 files) and a local scratch folder are not in the repository, and neither are large caches. You need to obtain BCIAUT-P300 from its source yourself and follow its terms. There is no requirements file yet, so check the imports in `Analysis/p300_utils.py` and the notebooks.

## Reproducing and resuming

The scripts assume my local paths (`E:\IIT KGP IEEE`, run through Git Bash), so adjust them first. Finished jobs are cached per fold, so re-running a script resumes where it stopped instead of starting over.

```bash
# main comparison on BCIAUT-P300 (optimized, original, ablation, rate control; seeds 42 and 123)
bash Analysis/overnight.sh

# external validation on BNCI2014-008
bash External/run_bnci2014_008.sh
```

The overview in `Results/OVERNIGHT_SUMMARY.md` is produced by `Analysis/overnight_summary.py`.

## Citation

Please cite the original BCIAUT-P300 and BNCI2014-008 publications when you use those datasets. There is no formal publication for this repository yet.
