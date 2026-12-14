# Results

Outputs of the runs described in the top-level [README](../README.md). I keep checkpoints and cached fold results, including those from superseded runs, because they took hours to train.

| Folder | What it is |
| --- | --- |
| `OVERNIGHT_SUMMARY.md` | Main comparison table and paired tests (source of the 0.838 vs 0.792 result) |
| `Frozen_P0_causal_lp`, `Frozen_P1_causal_lp`, `Frozen_P2_causal_lp` | Frozen-run outputs for SBJ01-02, SBJ03-10, SBJ11-15: `scores/`, `tables/`, `cache_jobs/` (checkpoints), `cache_preproc/` (regenerable), `RUN_MANIFEST.json` |
| `Frozen_P0_lda_zerophase`, `_causal_bp`, `_causal_lp` | Filter comparison on SBJ01-02 (tables and manifests only) |
| `SNN_Diagnostic_2P`, `SNN_Architecture_Optimization` | Diagnosis, tuning and the frozen configuration (`best_model/best_config.json`) |
| `DDM_All_Models`, `SNN_DDM_Optimized` | Speller accuracy and DDM (exploratory) |
| `Efficiency` | Operation counts, sparsity, latency, with `EFFICIENCY_SUMMARY.md` |

`Frozen_P1_causal_lp/scores_seed42_backup` and `tables_seed42_backup` are earlier seed-42 outputs; the LDA scores in them differ from the current files, so they are kept.
