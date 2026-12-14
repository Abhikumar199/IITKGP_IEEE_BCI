#!/bin/bash
# Unattended overnight chain. Start from anywhere:  bash overnight.sh      (safe to run again: finished jobs are cached)
cd "/e/IIT KGP IEEE/Analysis" || exit 1
STAMP=$(date +%Y%m%d_%H%M); LOG="../Results/overnight_$STAMP.log"; FAILED="../Results/overnight_failed_$STAMP.txt"; : > "$FAILED"
P0="SBJ01,SBJ02"; P1="SBJ03,SBJ04,SBJ05,SBJ06,SBJ07,SBJ08,SBJ09,SBJ10"; P2="SBJ11,SBJ12,SBJ13,SBJ14,SBJ15"

# keep the machine awake while plugged in (ignore errors if not permitted)
powercfg /change standby-timeout-ac 0 >/dev/null 2>&1; powercfg /change hibernate-timeout-ac 0 >/dev/null 2>&1; powercfg /change monitor-timeout-ac 0 >/dev/null 2>&1

run() {   # out  participants  extra-models  seeds  name
  local out=$1 parts=$2 extra=$3 seeds=$4 name=$5 a
  for a in 1 2 3; do
    echo "[$(date +%T)] $name attempt $a" >> "$LOG"
    FROZEN_EXTRA_ONLY=1 FROZEN_EXTRA=$extra FROZEN_SEEDS=$seeds FROZEN_FILTER=causal_lp FROZEN_OUT=$out FROZEN_PARTICIPANTS=$parts \
      jupyter nbconvert --to notebook --execute SNN_Frozen_Run.ipynb --output-dir records/04_overnight --output "ovn_${name}.ipynb" --ExecutePreprocessor.timeout=-1 >> "$LOG" 2>&1 \
      && { echo "[$(date +%T)] $name OK" >> "$LOG"; return 0; }
    sleep 30
  done
  echo "[$(date +%T)] $name FAILED after 3 attempts" >> "$LOG"; echo "run $out \"$parts\" $extra $seeds $name" >> "$FAILED"; return 1
}
lane_a() { run Frozen_P1_causal_lp "$P1" abl,rate 42 p1_s42;  run Frozen_P1_causal_lp "$P1" abl,rate 123 p1_s123; }
lane_b() { run Frozen_P0_causal_lp "$P0" abl,rate 42 p0_s42;  run Frozen_P2_causal_lp "$P2" abl,rate 42 p2_s42
           run Frozen_P0_causal_lp "$P0" abl,rate 123 p0_s123; run Frozen_P2_causal_lp "$P2" abl,rate 123 p2_s123; }

echo "[$(date +%T)] overnight chain started" >> "$LOG"
lane_a & sleep 420; lane_b & wait

# anything that failed twice in parallel gets one more try on its own, with no GPU contention
if [ -s "$FAILED" ]; then cp "$FAILED" "$FAILED.pass1"; : > "$FAILED"; echo "[$(date +%T)] re-running failed steps sequentially" >> "$LOG"
  while read -r line; do eval "$line"; done < "$FAILED.pass1"; fi

python ../Analysis/overnight_summary.py "/e/IIT KGP IEEE/Results" >> "$LOG" 2>&1
echo "[$(date +%T)] ALL DONE. Read Results/OVERNIGHT_SUMMARY.md" >> "$LOG"
