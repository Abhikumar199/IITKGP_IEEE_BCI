#!/bin/bash
# Re-runs every unfinished efficiency step (finished steps exit immediately). Run from Analysis/.
cd "$(dirname "$0")"; mkdir -p ../Results/Efficiency/raw
for P in Frozen_P2_causal_lp Frozen_P1_causal_lp; do EFF_PHASE=$P python efficiency_run.py >> ../Results/Efficiency/raw/${P}.log 2>&1; done
python efficiency_bench.py >> ../Results/Efficiency/raw/bench.log 2>&1
python efficiency_report.py >> ../Results/Efficiency/raw/report.log 2>&1
