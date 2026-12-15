# EEGNet baseline: held-out ROC-AUC

Per participant: mean over held-out sessions and the available seeds; only folds/seeds that EEGNet has finished are used for every model. Source: saved scores. Plan: PLAN_eegnet.md.

### 13 unseen BCIAUT-P300 participants (SBJ03-SBJ15) (n = 13 participants)

| participant | eegnet | lda | xdawn_lda | opt | rate | orig |
|---|---:|---:|---:|---:|---:|---:|
| SBJ03 | 0.779 | 0.750 | 0.754 | 0.743 | 0.746 | 0.620 |
| SBJ04 | 0.885 | 0.839 | 0.852 | 0.871 | 0.874 | 0.751 |
| SBJ05 | 0.849 | 0.804 | 0.793 | 0.844 | 0.832 | 0.621 |
| SBJ06 | 0.874 | 0.785 | 0.778 | 0.860 | 0.856 | 0.724 |
| SBJ07 | 0.870 | 0.801 | 0.788 | 0.834 | 0.837 | 0.606 |
| SBJ08 | 0.932 | 0.834 | 0.845 | 0.918 | 0.917 | 0.755 |
| SBJ09 | 0.793 | 0.686 | 0.763 | 0.773 | 0.782 | 0.586 |
| SBJ10 | 0.938 | 0.874 | 0.870 | 0.923 | 0.918 | 0.796 |
| SBJ11 | 0.899 | 0.851 | 0.849 | 0.883 | 0.884 | 0.737 |
| SBJ12 | 0.839 | 0.820 | 0.820 | 0.817 | 0.816 | 0.735 |
| SBJ13 | 0.814 | 0.698 | 0.758 | 0.782 | 0.785 | 0.552 |
| SBJ14 | 0.762 | 0.745 | 0.738 | 0.738 | 0.743 | 0.629 |
| SBJ15 | 0.914 | 0.811 | 0.807 | 0.903 | 0.905 | 0.519 |
| **mean** | **0.857** | **0.792** | **0.801** | **0.838** | **0.838** | **0.664** |

Paired Wilcoxon over participants (EEGNet minus other; descriptive, no multiplicity correction):

| vs | mean diff | EEGNet higher | Wilcoxon p |
|---|---:|---:|---:|
| lda | +0.065 | 13/13 | 0.0002 |
| xdawn_lda | +0.056 | 13/13 | 0.0002 |
| opt | +0.020 | 13/13 | 0.0002 |
| rate | +0.019 | 13/13 | 0.0002 |
| orig | +0.193 | 13/13 | 0.0002 |

### BNCI2014_008 (8 ALS patients) (n = 8 participants)

| participant | eegnet | lda | xdawn_lda | opt | rate | orig |
|---|---:|---:|---:|---:|---:|---:|
| S01 | 0.821 | 0.824 | 0.817 | 0.782 | 0.788 | 0.553 |
| S02 | 0.836 | 0.797 | 0.798 | 0.799 | 0.789 | 0.664 |
| S03 | 0.887 | 0.885 | 0.890 | 0.872 | 0.854 | 0.504 |
| S04 | 0.810 | 0.796 | 0.800 | 0.791 | 0.780 | 0.550 |
| S05 | 0.856 | 0.856 | 0.859 | 0.842 | 0.833 | 0.573 |
| S06 | 0.882 | 0.890 | 0.870 | 0.858 | 0.859 | 0.541 |
| S07 | 0.884 | 0.869 | 0.848 | 0.854 | 0.852 | 0.660 |
| S08 | 0.950 | 0.952 | 0.950 | 0.934 | 0.935 | 0.699 |
| **mean** | **0.866** | **0.859** | **0.854** | **0.841** | **0.836** | **0.593** |

Paired Wilcoxon over participants (EEGNet minus other; descriptive, no multiplicity correction):

| vs | mean diff | EEGNet higher | Wilcoxon p |
|---|---:|---:|---:|
| lda | +0.007 | 5/8 | 0.3828 |
| xdawn_lda | +0.012 | 6/8 | 0.0781 |
| opt | +0.024 | 8/8 | 0.0078 |
| rate | +0.030 | 8/8 | 0.0078 |
| orig | +0.273 | 8/8 | 0.0078 |

### BCIAUT_P0 (tuning: SBJ01-02); reported separately (n = 2 participants)

| participant | eegnet | lda | xdawn_lda | opt | rate | orig |
|---|---:|---:|---:|---:|---:|---:|
| SBJ01 | 0.788 | 0.781 | 0.780 | 0.763 | 0.764 | 0.682 |
| SBJ02 | 0.939 | 0.893 | 0.886 | 0.921 | 0.924 | 0.754 |
| **mean** | **0.864** | **0.837** | **0.833** | **0.842** | **0.844** | **0.718** |

Paired Wilcoxon over participants (EEGNet minus other; descriptive, no multiplicity correction):

| vs | mean diff | EEGNet higher | Wilcoxon p |
|---|---:|---:|---:|
| lda | +0.027 | 2/2 | nan |
| xdawn_lda | +0.031 | 2/2 | nan |
| opt | +0.021 | 2/2 | nan |
| rate | +0.020 | 2/2 | nan |
| orig | +0.146 | 2/2 | nan |
