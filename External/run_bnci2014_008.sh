#!/bin/bash
# Run from anywhere. Two lanes on one GPU, finished jobs are cached so it is safe to re-run.
cd "/e/IIT KGP IEEE/Analysis" || exit 1
export EXT_NPZ="E:/IIT KGP IEEE/External/preprocessed/BNCI2014_008_causal_lp_g7.npz"
export FROZEN_PARTICIPANTS="S01,S02,S03,S04,S05,S06,S07,S08" FROZEN_FILTER=causal_lp FROZEN_OUT="../External/results/BNCI2014_008"
NB="E:/IIT KGP IEEE/External/SNN_External_Run.ipynb"; OD="E:/IIT KGP IEEE/External/executed"; mkdir -p "$OD"
LOG="/e/IIT KGP IEEE/External/run_bnci2014_008.log"
run() { local name=$1; shift; for a in 1 2 3; do echo "[$(date +%T)] $name attempt $a" >> "$LOG"
  env "$@" jupyter nbconvert --to notebook --execute "$NB" --output-dir "$OD" --output "ext_${name}.ipynb" --ExecutePreprocessor.timeout=-1 >> "$LOG" 2>&1 && { echo "[$(date +%T)] $name OK" >> "$LOG"; return 0; }; sleep 30; done; echo "[$(date +%T)] $name FAILED" >> "$LOG"; }
laneA() { run main42 FROZEN_SEEDS=42; run main123 FROZEN_SEEDS=123; }
laneB() { run base FROZEN_BASELINES_ONLY=1 FROZEN_SEEDS=42,123; run rate42 FROZEN_EXTRA_ONLY=1 FROZEN_EXTRA=rate FROZEN_SEEDS=42; run rate123 FROZEN_EXTRA_ONLY=1 FROZEN_EXTRA=rate FROZEN_SEEDS=123; }
echo "[$(date +%T)] started" >> "$LOG"; laneA & sleep 300; laneB & wait; echo "[$(date +%T)] ALL DONE" >> "$LOG"
