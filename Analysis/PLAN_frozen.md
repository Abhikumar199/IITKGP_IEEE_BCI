
# Pre-registered plan (written 2026-12-12, before any SBJ03-SBJ15 result exists)

Frozen model: readout=perstep, n_layers=1 (64 units), temporal=deriv, ms=True
Preprocessing: causal band-pass (sosfilt, 0.5-20 Hz, order 4), same for ALL participants
Baselines on identical folds and the same preprocessing: LDA, original Adaptive-LIF
Seed: 42 first; seed 123 only after the seed-42 results are reviewed

Phase 0 (development): SBJ01, SBJ02. Rerun under the causal filter.
Phase 1 (main test):   SBJ03-SBJ10, all 8 reported, none dropped.
Phase 2 (replication): SBJ11-SBJ15, run after Phase 1, all reported.

Rules:

- No retuning on any held-out session. If settings change, they are chosen on validation only.
- Report per participant plus mean +/- SD, with a paired test across participants.
- Phase 1 and Phase 2 are reported separately from the development participants.
- DDM fits flagged as poorly identified are listed, not reported as estimates.
