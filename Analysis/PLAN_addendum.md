# Addendum to PLAN_frozen.md (written 2026-12-12, before any SBJ03-SBJ15 result and before any causal-filter result exists)

## Filter choice (replaces "causal band-pass" as a fixed choice)
Three preprocessing filters are compared on the development participants SBJ01 and SBJ02 only:
zerophase (V5), causal_bp (forward-only 0.5-20 Hz band-pass), causal_lp (forward-only 20 Hz low-pass; slow drift is
removed by the existing baseline subtraction). Causal filters start from the steady state of the first sample.

Decision rule, using VALIDATION (early-stopping block) LDA AUC only, mean over SBJ01 and SBJ02:
1. Choose the causal filter with the higher mean validation AUC.
2. If that causal filter is more than 0.03 AUC below zerophase, keep zerophase for all participants and report
   evidence timing (onset, t90) as offline-only. Otherwise use the causal filter for ALL participants.
Test AUC is printed for the record but is not used for this decision. The decision is made once and is not revisited.

## Everything else unchanged from PLAN_frozen.md
Frozen configuration (readout=perstep, n_layers=1, temporal=deriv, ms=True), seed 42 first, Phase 1 = SBJ03-SBJ10,
Phase 2 = SBJ11-SBJ15, all participants reported, no retuning.
