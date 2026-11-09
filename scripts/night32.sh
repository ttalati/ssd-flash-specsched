#!/usr/bin/env bash
# night32.sh — the paper's original model (Qwen3-32B TP=4 + 0.6B draft) on
# the 8-GPU box: dual-baseline showcase at B=8, then the B=1 trio.
# 131k instrument, T=0, fast backup. Devices 0,1,4,5 = target TP=4,
# device 6 = draft (GPUs 0,1 borrowed per ~/GPU_CLAIMS.md; 2,3,7 untouched).
set -uo pipefail
cd ~/ssd && source .venv/bin/activate
export SSD_CUDA_ARCH=8.0 SSD_HF_CACHE=$HOME/hf/hub SSD_DATASET_DIR=$HOME/hf/processed_datasets
export SSD_INTERLEAVE=1
export CUDA_VISIBLE_DEVICES=0,1,4,5,6
export SSD_MASTER_PORT=1521
mkdir -p bench/runs
ST=~/ssd/bench/status_n32.log
BASE="--qwen --size 32 --all --numseqs 128 --output_len 256 --backup fast"

run() { # run <tag> <timeout_s> <args...>
  local tag=$1 to=$2; shift 2
  local log=~/ssd/bench/runs/$tag.log
  for P in $(nvidia-smi -i 0,1,4,5,6 --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    tr "\0" " " < /proc/$P/cmdline 2>/dev/null | grep -q "bench.py" && kill -9 "$P" 2>/dev/null
  done; sleep 3
  echo "$(date +%s) $tag START" >> "$ST"
  ( cd bench && setsid timeout -k 20 "$to" python -O bench.py $BASE "$@" > "$log" 2>&1 )
  local rc=$?
  echo "$(date +%s) $tag DONE exit=$rc" >> "$ST"
  echo "=== $tag exit=$rc ==="
  grep -E "Total Throughput|Avg Cache Hits|Traceback|CUDA out of memory" "$log" | tail -3
  if [ $rc -ne 0 ]; then echo "$(date +%s) $tag FAILFAST" >> "$ST"; exit $rc; fi
}

# --- B=8 showcase (paper-comparison table) ---
run ar32_b8    3600 --b 8 --gpus 4
run van6_32b8  3600 --b 8 --gpus 5 --spec --async --k 6 --f 3
run van4_32b8  3600 --b 8 --gpus 5 --spec --async --k 4 --f 3
run geo32_b8   3600 --b 8 --gpus 5 --spec --async --k 4 --flh 6 4 2 2 1
run ours32_b8  3600 --b 8 --gpus 5 --spec --async --k 4 --f 3 --flash-ssd
run intra32_b8 3600 --b 8 --gpus 5 --spec --async --k 6 --f 3 --flash-ssd --dynamic-mode intra_seq

# --- B=1 trio (paper's headline regime) ---
run ar32_b1    9000 --b 1 --gpus 4
run van4_32b1  7200 --b 1 --gpus 5 --spec --async --k 4 --f 3
run ours32_b1  7200 --b 1 --gpus 5 --spec --async --k 4 --f 3 --flash-ssd

echo "$(date +%s) NIGHT32 ALLDONE" >> "$ST"
echo "NIGHT32 ALLDONE"
