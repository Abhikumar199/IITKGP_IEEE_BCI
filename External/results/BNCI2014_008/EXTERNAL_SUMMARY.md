# External validation summary: BNCI2014-008

CAVEAT: single-session dataset. Folds are leave-one-PSEUDO-session-out (7 contiguous groups of 5 characters per patient), not real sessions; see PLAN_external.md.

## Coverage (fold results per model and seed; a full run is 56 per seed)
```
seed       42   123
model              
lda         56   56
lda_deriv   56   56
opt         56   56
orig        56   56
rate        56   56
xdawn_lda   56   56
```

## Mean held-out AUC per participant (mean over pseudo-sessions and available seeds)
```
model          lda  lda_deriv  xdawn_lda   orig    opt   rate
participant                                                  
S01          0.824      0.813      0.817  0.553  0.782  0.788
S02          0.797      0.794      0.798  0.664  0.799  0.789
S03          0.885      0.876      0.890  0.504  0.872  0.854
S04          0.796      0.789      0.800  0.550  0.791  0.780
S05          0.856      0.850      0.859  0.573  0.842  0.833
S06          0.890      0.883      0.870  0.541  0.858  0.859
S07          0.869      0.867      0.848  0.660  0.854  0.852
S08          0.952      0.949      0.950  0.699  0.934  0.935
```

## Mean over participants (n = 8)
```
model
lda          0.859
lda_deriv    0.853
xdawn_lda    0.854
orig         0.593
opt          0.841
rate         0.836
```

Per-seed mean over all folds:
```
model    lda  lda_deriv    opt   orig   rate  xdawn_lda
seed                                                   
42     0.859      0.853  0.843  0.599  0.835      0.854
123    0.859      0.853  0.840  0.587  0.838      0.854
```

## Paired comparisons across participants (n = 8; minimum possible two-sided p = 0.0078; no multiplicity correction)
- **optimized SNN - LDA**: mean diff -0.017 (SD 0.014), first model higher in 1/8, Wilcoxon p = 0.0156
- **optimized SNN - xDAWN+LDA**: mean diff -0.013 (SD 0.013), first model higher in 2/8, Wilcoxon p = 0.0391
- **optimized - original SNN**: mean diff +0.248 (SD 0.071), first model higher in 8/8, Wilcoxon p = 0.0078
- **optimized - rate-unit control**: mean diff +0.005 (SD 0.008), first model higher in 5/8, Wilcoxon p = 0.1484
- **rate-unit control - LDA**: mean diff -0.022 (SD 0.009), first model higher in 0/8, Wilcoxon p = 0.0078
- **xDAWN+LDA - LDA**: mean diff -0.005 (SD 0.010), first model higher in 4/8, Wilcoxon p = 0.5469
- seed 42: opt - lda: mean diff -0.016, higher in 2/8, Wilcoxon p = 0.0391
- seed 42: opt - xdawn_lda: mean diff -0.011, higher in 2/8, Wilcoxon p = 0.0781
- seed 123: opt - lda: mean diff -0.019, higher in 0/8, Wilcoxon p = 0.0078
- seed 123: opt - xdawn_lda: mean diff -0.014, higher in 1/8, Wilcoxon p = 0.0234