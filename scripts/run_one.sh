#!/bin/bash
# run_one.sh <tag> <timeout_s> -- <bench.py args...>
# Hardened single-run wrapper: own process group, hard timeout, guaranteed
# child cleanup, heartbeat + terminal status lines in ~/ssd/bench/status.log.
TAG=$1; TMO=$2; shift 3
cd ~/ssd && source .venv/bin/activate
export SSD_CUDA_ARCH=8.0 SSD_HF_CACHE=$HOME/hf/hub SSD_DATASET_DIR=$HOME/hf/processed_datasets
cd bench
LOG=~/ssd/bench/runs/$TAG.log
ST=~/ssd/bench/status.log
for P in $(nvidia-smi -i 0,1,2 --query-compute-apps=pid --format=csv,noheader); do kill -9 $P 2>/dev/null; done; sleep 2
echo "$(date +%s) $TAG START" >> "$ST"
setsid timeout -k 10 "$TMO" python -O bench.py "$@" > "$LOG" 2>&1 &
PGID=$!
while kill -0 $PGID 2>/dev/null; do
  echo "$(date +%s) $TAG ALIVE $(stat -c %s "$LOG" 2>/dev/null)" >> "$ST"
  sleep 20
done
wait $PGID; RC=$?
kill -9 -- -$PGID 2>/dev/null   # reap any orphaned NCCL/spawn children
echo "$(date +%s) $TAG DONE exit=$RC" >> "$ST"
grep -E "Total Throughput|Avg draft step|Avg Cache Hits|Traceback|Error" "$LOG" | tail -5
exit $RC
