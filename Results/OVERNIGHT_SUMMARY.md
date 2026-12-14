# Overnight summary

## Coverage (fold results per model and seed; a full run is 105 per seed)
```
seed       42.0   123.0  NaN  
model                         
abl        105.0  105.0    NaN
lda        105.0  105.0    NaN
lda_deriv    NaN    NaN  105.0
opt        105.0  105.0    NaN
orig       105.0  105.0    NaN
rate       105.0  105.0    NaN
xdawn_lda    NaN    NaN  105.0
```

## Mean held-out AUC per participant (mean over sessions and available seeds)
```
model          lda  lda_deriv  xdawn_lda   orig    abl    opt   rate
participant                                                         
SBJ01        0.781      0.780      0.780  0.682  0.745  0.763  0.764
SBJ02        0.893      0.889      0.886  0.754  0.878  0.921  0.924
SBJ03        0.750      0.748      0.754  0.620  0.725  0.743  0.746
SBJ04        0.839      0.838      0.852  0.751  0.846  0.871  0.874
SBJ05        0.804      0.805      0.793  0.621  0.792  0.844  0.832
SBJ06        0.785      0.783      0.778  0.724  0.805  0.860  0.856
SBJ07        0.801      0.798      0.788  0.606  0.773  0.834  0.837
SBJ08        0.834      0.840      0.845  0.755  0.844  0.918  0.917
SBJ09        0.686      0.675      0.763  0.586  0.725  0.773  0.782
SBJ10        0.874      0.870      0.870  0.796  0.876  0.923  0.918
SBJ11        0.851      0.848      0.849  0.737  0.839  0.883  0.884
SBJ12        0.820      0.820      0.820  0.735  0.804  0.817  0.816
SBJ13        0.698      0.707      0.758  0.552  0.671  0.782  0.785
SBJ14        0.745      0.744      0.738  0.629  0.708  0.738  0.743
SBJ15        0.811      0.809      0.807  0.519  0.785  0.903  0.905
```

## Unseen participants (n = 13), mean AUC
```
model
lda          0.792
lda_deriv    0.791
xdawn_lda    0.801
orig         0.664
abl          0.784
opt          0.838
rate         0.838
```

## Paired comparisons across participants (descriptive when n is small; no multiplicity correction applied here)
- **optimized SNN - LDA**: mean diff +0.045 (SD 0.036), first model higher in 10/13, Wilcoxon p = 0.0034
- **optimized SNN - xDAWN+LDA**: mean diff +0.036 (SD 0.034), first model higher in 10/13, Wilcoxon p = 0.0046
- **optimized - original SNN**: mean diff +0.174 (SD 0.079), first model higher in 13/13, Wilcoxon p = 0.0002
- **READOUT ALONE: original+per-step readout - original**: mean diff +0.120 (SD 0.055), first model higher in 13/13, Wilcoxon p = 0.0002
- **EVERYTHING ELSE: optimized - original+per-step readout**: mean diff +0.053 (SD 0.032), first model higher in 13/13, Wilcoxon p = 0.0002
- **original+per-step readout - LDA**: mean diff -0.008 (SD 0.022), first model higher in 5/13, Wilcoxon p = 0.1909
- **SPIKING vs NON-SPIKING: optimized - rate-unit control**: mean diff -0.001 (SD 0.005), first model higher in 5/13, Wilcoxon p = 0.5417
- **rate-unit control - LDA**: mean diff +0.046 (SD 0.037), first model higher in 10/13, Wilcoxon p = 0.0034

## How to read the new rows
- `abl` = original two-layer Adaptive-LIF with only the readout changed to per-step. If `abl - orig` is most of `opt - orig`, the readout is the main cause, as the diagnosis claims.
- `rate` = frozen optimized model with graded non-spiking units (same input, time constants, readout, training). If `opt - rate` is near zero, the gain does not depend on spiking; say so.