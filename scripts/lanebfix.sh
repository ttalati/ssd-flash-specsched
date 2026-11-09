#!/usr/bin/env bash
# lanebfix.sh — clean solo re-runs of lane B's async cells (they ran during
# the scheduler-churn window and read 2-3x low), plus the crashed van4_b16.
# Run AFTER lane A completes, alone on the box, GPUs 4,5,6.
set -uo pipefail
cd ~/ssd && source .venv/bin/activate
export SSD_CUDA_ARCH=8.0 SSD_HF_CACHE=$HOME/hf/hub SSD_DATASET_DIR=$HOME/hf/processed_datasets
export SSD_INTERLEAVE=1 CUDA_VISIBLE_DEVICES=4,5,6 SSD_MASTER_PORT=1337
GPUIDS=4,5,6
mkdir -p bench/runs
ST=~/ssd/bench/status_laneBfix.log
QWEN="--qwen --size 14"
INSTR="--all --numseqs 128 --output_len 256"

run() {
  local tag=$1 tmo=$2; shift 2
  local log=~/ssd/bench/runs/$tag.log
  for P in $(nvidia-smi -i $GPUIDS --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do tr "\0" " " < /proc/$P/cmdline 2>/dev/null | grep -q "bench.py" && kill -9 "$P" 2>/dev/null; done; sleep 2
  echo "$(date +%s) $tag START" >> "$ST"
  ( cd bench && setsid timeout -k 15 "$tmo" python -O bench.py $QWEN $INSTR "$@" > "$log" 2>&1 )
  local rc=$?
  echo "$(date +%s) $tag DONE exit=$rc" >> "$ST"
  grep -aE "Total Throughput|Avg Cache Hits" "$log" | tail -2
  if [ $rc -ne 0 ]; then echo "$(date +%s) $tag FAILFAST" >> "$ST"; exit $rc; fi
}

run ours_b4f  2700 --b 4  --gpus 3 --spec --async --k 4 --f 3 --backup fast --flash-ssd
run van6_b16f 1800 --b 16 --gpus 3 --spec --async --k 6 --f 3 --backup fast
run van4_b16f 1800 --b 16 --gpus 3 --spec --async --k 4 --f 3 --backup fast
run geoA_b16f 1800 --b 16 --gpus 3 --spec --async --k 6 --backup fast --flh 7 5 3 2 2 1 1
run geoB_b16f 1800 --b 16 --gpus 3 --spec --async --k 6 --backup fast --flh 5 4 3 3 2 2 2
run ours_b16f 1800 --b 16 --gpus 3 --spec --async --k 4 --f 3 --backup fast --flash-ssd
# K=4-budget geometric (sum 15), so "best Thm-12" also gets the better K:
run geoC_b2  3600 --b 2  --gpus 3 --spec --async --k 4 --backup fast --flh 6 4 2 2 1
run geoC_b4  2700 --b 4  --gpus 3 --spec --async --k 4 --backup fast --flh 6 4 2 2 1
run geoC_b8  2400 --b 8  --gpus 3 --spec --async --k 4 --backup fast --flh 6 4 2 2 1
run geoC_b16 1800 --b 16 --gpus 3 --spec --async --k 4 --backup fast --flh 6 4 2 2 1
# kernels-only row (matches the published B=8 grid row: flash K=6 fast):
run flash_b2  3600 --b 2  --gpus 3 --spec --async --k 6 --f 3 --backup fast --flash-ssd
run flash_b4  2700 --b 4  --gpus 3 --spec --async --k 6 --f 3 --backup fast --flash-ssd
run flash_b16 1800 --b 16 --gpus 3 --spec --async --k 6 --f 3 --backup fast --flash-ssd
# allocator row (matches the published B=8 grid row: flash+intra K=6 fast):
run intra_b2  3600 --b 2  --gpus 3 --spec --async --k 6 --f 3 --backup fast --flash-ssd --dynamic-mode intra_seq
run intra_b4  2700 --b 4  --gpus 3 --spec --async --k 6 --f 3 --backup fast --flash-ssd --dynamic-mode intra_seq
run intra_b16 1800 --b 16 --gpus 3 --spec --async --k 6 --f 3 --backup fast --flash-ssd --dynamic-mode intra_seq
echo "$(date +%s) LANEBFIX ALLDONE" >> "$ST"
