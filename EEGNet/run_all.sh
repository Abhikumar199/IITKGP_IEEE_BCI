#!/bin/bash
# Resumable overnight chain for the EEGNet baseline. Safe to re-run any time: finished folds are skipped.
#   bash run_all.sh            (from anywhere)   progress: python status.py   log: EEGNet/run_all.log
cd "/e/IIT KGP IEEE/EEGNet" || exit 1
LOG="/e/IIT KGP IEEE/EEGNet/run_all.log"
echo "[$(date +%F' '%T)] chain started" >> "$LOG"
# seed 42 first over every dataset, then seed 123
for seed in 42 123; do
  for ds in bciaut_P1 bnci2014_008 bciaut_P2 bciaut_P0; do
    ok=0
    for attempt in 1 2 3; do
      echo "[$(date +%T)] $ds seed $seed attempt $attempt" >> "$LOG"
      python run_eegnet.py $ds $seed >> "$LOG" 2>&1 && { ok=1; break; }
      sleep 30
    done
    [ $ok = 1 ] || echo "[$(date +%T)] FAILED $ds seed $seed after 3 attempts (re-run run_all.sh)" >> "$LOG"
  done
done
echo "[$(date +%F' '%T)] ALL DONE" >> "$LOG"
