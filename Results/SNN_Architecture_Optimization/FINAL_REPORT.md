# Final scientific report

Generated 2026-12-12 15:24.

**1. Where is P300-discriminative information lost?**

Validation AUC along the trained Adaptive-LIF pathway: input 0.838 -> L1_bins 0.751 -> L2_bins 0.690 -> E(t) 0.672 -> logit 0.600. Largest drop: input -> L1_bins (-0.087). Time-collapsed spike counts: L1 0.544, L2 0.545 (vs time-binned L1 0.751, L2 0.690). Untrained network, L1 bins 0.742.

**2. Does the existing spike encoder preserve useful temporal information?**

Existing pathway (direct current into layer 1): linear probe on raw input 0.838; on layer-1 spikes (time-binned) 0.751 (trained Adaptive-LIF), 0.766 (trained LIF), 0.742 (untrained). Input-level audit of alternative encoders: delta ON/OFF spikes 0.761, existing (direct, v5 norm) 0.838, rate4 spike counts 0.717. The layer-1 spiking transform loses information relative to the raw input (-0.087 AUC).

**3. Does the first layer outperform the second layer as a representation?**

Adaptive-LIF (trained): L1 bins 0.751 vs L2 bins 0.690 (-0.061); Standard LIF (trained): L1 bins 0.766 vs L2 bins 0.697 (-0.069). Layer 1 is the better representation.

**4. Is the existing Adaptive-LIF architecture underpowered?**

control 0.811 (training AUC 0.834); hidden-size variants: hidden 128/128: 0.816 (+0.005); eliminated at rung 1: hidden 32/32 (0.810). 

**5. Does changing the readout improve performance?**

control 0.601 (training AUC 0.626); readouts: readout=perstep: 0.811 (+0.210); readout=binned: 0.803 (+0.202); eliminated at rung 1: readout=avg (0.569).

**6. Does adding or removing spiking layers help?**

control 0.811 (training AUC 0.834); depth variants: 1 spiking layer (64): 0.825 (+0.014); 2 layers + skip to readout: 0.823 (+0.012).

**7. Which neuronal parameters matter most?**

[S3b:adaptation] learnable heterogeneous adaptation: 0.830 (+0.005); rho=0.95: 0.825 (-0.000); rho=0.8: 0.824 (-0.001); [S3b:membrane] beta lower (0.60-0.85): 0.829 (+0.004); beta higher (0.90-0.99): 0.825 (+0.000)

**8. Which feature extraction method performs best?**

[norm] norm=per time-channel: 0.827 (+0.002); [spatial] spatial=4 ERP filters: 0.829 (+0.004); [temporal] temporal=+derivative: 0.834 (+0.009) | input-level audit probe AUC: delta ON/OFF spikes 0.761, existing (direct, v5 norm) 0.838, norm: per time-channel 0.838, norm: robust + clip 0.839, rate4 spike counts 0.717, spatial: 4 ERP filters 0.835, spatial: ZCA whitening 0.839, temporal: +derivative 0.836, temporal: smooth3 0.838

**9. Which hyper-parameters have the largest impact?**

Spread of mean validation AUC among completed candidates per factor group (larger = more impact): S3a:readout 0.210 (best: readout=perstep); S5:multiscale_input 0.015 (best: multi-scale causal input); S2:capacity_depth 0.014 (best: 1 spiking layer (64)); S4:temporal 0.009 (best: temporal=+derivative); S3b:adaptation 0.006 (best: learnable heterogeneous adaptation); S3c:surrogate 0.006 (best: control); S5:schedule 0.005 (best: plateau LR, 60 epochs); S4:spatial 0.004 (best: spatial=4 ERP filters); S3c:dropout 0.004 (best: dropout=0.1); S5:temporal_supervision 0.004 (best: control); S3c:weight_decay 0.004 (best: wd=0.0001); S3b:membrane 0.004 (best: beta lower (0.60-0.85)); S5:init_gain 0.003 (best: control); S4:norm 0.002 (best: norm=per time-channel); S1:training 0.001 (best: epochs=60). Spread is measured on the screening folds only and includes candidates that were worse than the control.

**10. What is the best validated Adaptive-LIF configuration?**

Adopted changes (validation-based, in order): {'S3a:readout': 'readout=perstep', 'S2:capacity_depth': '1 spiking layer (64)', 'S4:temporal': 'temporal=+derivative', 'S5:multiscale_input': 'multi-scale causal input'}; combined configuration differs from the original in: {'n_layers': 1, 'readout': 'perstep', 'temporal': 'deriv', 'ms': True}.

**11. Does the optimized model improve over the original Adaptive-LIF?**

SBJ01: optimized 0.757 vs original 0.644 test ROC-AUC (difference +0.113); validation 0.771 vs 0.648; SBJ02: optimized 0.919 vs original 0.601 test ROC-AUC (difference +0.318); validation 0.932 vs 0.614. Two participants: descriptive only.

**12. How does it compare with LDA?**

SBJ01: optimized 0.757 vs LDA 0.780 (gap +0.023); original gap +0.136; SBJ02: optimized 0.919 vs LDA 0.890 (gap -0.028); original gap +0.290.

**13. Does the improvement replicate across both participants and the confirmation seed?**

Difference optimized minus original (held-out ROC-AUC): SBJ01 seed 42: +0.111, better in 7/7 sessions; SBJ01 seed 123: +0.115, better in 7/7 sessions; SBJ02 seed 42: +0.320, better in 7/7 sessions; SBJ02 seed 123: +0.317, better in 7/7 sessions.
