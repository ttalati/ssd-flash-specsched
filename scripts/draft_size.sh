#!/usr/bin/env bash
# draft_size.sh — draft-model-size ablation (Qwen3-0.6B vs Qwen3-1.7B draft).
#
# Question: do the two contributions (Flash-SSD kernels, dynamic scheduler)
# hold when the draft model changes? Every published number uses the 0.6B
# draft. Both drafts are re-run here on the SAME commit so the comparison is
# apples-to-apples (do not mix with older 0.6B numbers).
#
# Usage (inside tmux, from anywhere):
#   scripts/draft_size.sh smoke     # ~10 min: does a 1.7B draft run at all? (14B target)
#   scripts/draft_size.sh smoke32   # same check with the 32B target (5 GPUs)
#   scripts/draft_size.sh b8        # 14B, B=8: 4 systems x drafts, K=4 F=3
#   scripts/draft_size.sh b1        # 14B, B=1: 4 systems x drafts, K=4 F=3
#   scripts/draft_size.sh k6        # 14B, B=8: vanilla + full stack at K=6
#   scripts/draft_size.sh 32b1      # 32B, B=1: vanilla vs kernels (needs 5 GPUs)
#   scripts/draft_size.sh 32b8      # 32B, B=8: all four systems (5 GPUs)
# Then:  python scripts/draft_size_table.py
#
# Knobs (env): REPO, VENV, GPUS14, GPUS32, DRAFTS, REPS, BACKUP, SSD_MASTER_PORT.
#   REPO=~/ssd-sara VENV=/tmp/specsched-env scripts/draft_size.sh smoke
#   REPS=3 scripts/draft_size.sh b8    # three repetitions per cell
# Finished cells are skipped on re-run, so the script is safe to restart.
#
# Unlike the older runbooks this script never kills other people's jobs: if
# the GPUs it needs are busy it stops and says so.
set -uo pipefail

STAGE=${1:-}
REPO=${REPO:-$HOME/ssd}
cd "$REPO" || { echo "repo not found at $REPO (set REPO=...)"; exit 2; }
source "${VENV:-$REPO/.venv}/bin/activate" || { echo "no virtualenv at ${VENV:-$REPO/.venv} (set VENV=...)"; exit 2; }

export SSD_CUDA_ARCH=${SSD_CUDA_ARCH:-8.0}
# Model / dataset folders: honour the env, else the shared /data copies, else ~/hf.
if [ -z "${SSD_HF_CACHE:-}" ]; then
  if [ -d /tmp/specsched-hf/hub ]; then SSD_HF_CACHE=/tmp/specsched-hf/hub
  elif [ -d /data/huggingface/hub ]; then SSD_HF_CACHE=/data/huggingface/hub; else SSD_HF_CACHE=$HOME/hf/hub; fi
fi
if [ -z "${SSD_DATASET_DIR:-}" ]; then
  if [ -d /tmp/specsched-datasets/processed_datasets ]; then SSD_DATASET_DIR=/tmp/specsched-datasets/processed_datasets
  elif [ -d /data/processed_datasets ]; then SSD_DATASET_DIR=/data/processed_datasets; else SSD_DATASET_DIR=$HOME/hf/processed_datasets; fi
fi
export SSD_HF_CACHE SSD_DATASET_DIR
[ -d "$SSD_HF_CACHE" ] || { echo "model folder not found: $SSD_HF_CACHE (set SSD_HF_CACHE=...)"; exit 2; }
[ -d "$SSD_DATASET_DIR" ] || { echo "dataset folder not found: $SSD_DATASET_DIR (set SSD_DATASET_DIR=...)"; exit 2; }
# A shared virtualenv may have another checkout's `ssd` installed. Put THIS
# checkout first on the import path and verify, so we measure this branch.
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
SSD_FILE=$(python -c "import ssd; print(ssd.__file__)" 2>&1 | tail -1)
case "$SSD_FILE" in
  "$(cd "$REPO" && pwd -P)"/ssd/*|"$REPO"/ssd/*) echo "engine code: $SSD_FILE" ;;
  *) echo "the python env imports ssd from: $SSD_FILE"; echo "expected it under $REPO/ssd — stopping"; exit 2 ;;
esac
export SSD_INTERLEAVE=1
export SSD_MASTER_PORT=${SSD_MASTER_PORT:-1777}
# NCCL transport: this host's login profile sets NCCL_NET=gIB (Google's
# InfiniBand plugin, /usr/local/gib), which the engine cannot initialise —
# rank 0 dies while the ranks build their communicator. Force plain sockets,
# unconditionally: a value inherited from the shell must not win here.
export NCCL_NET_PLUGIN=none NCCL_IB_DISABLE=1 NCCL_NET=Socket

GPUS14=${GPUS14:-4,5,6}          # 14B: TP=2 target + 1 draft GPU
GPUS32=${GPUS32:-0,1,4,5,6}      # 32B: TP=4 target + 1 draft GPU
DRAFTS=${DRAFTS:-"0.6 1.7"}
REPS=${REPS:-1}
BACKUP=${BACKUP:-fast}

RUNS="$REPO/bench/runs/draftsize"
ST="$RUNS/status.log"
mkdir -p "$RUNS"
INSTR="--all --numseqs 128 --output_len 256"
FAILED=0

need_model() { # need_model <Qwen3-size-name>
  if [ ! -d "$SSD_HF_CACHE/models--Qwen--$1" ]; then
    echo "MISSING MODEL: $SSD_HF_CACHE/models--Qwen--$1"
    echo "  fetch it with: python scripts/download_from_hf.py qwen"
    exit 2
  fi
}

gpus_busy() { # gpus_busy <comma-separated ids>
  local pids
  pids=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')
  [ -n "$pids" ]
}

dtag() { echo "d${1//./}"; }     # 0.6 -> d06, 1.7 -> d17

run() { # run <tag> <timeout_s> <gpu ids> <bench.py args...>
  local tag=$1 tmo=$2 gpus=$3; shift 3
  local log="$RUNS/$tag.log"
  if grep -aq "Total Throughput" "$log" 2>/dev/null; then
    echo "=== $tag already done, skipping ==="; return 0
  fi
  if gpus_busy "$gpus"; then
    echo "GPUs $gpus are in use by another process — not starting $tag."
    echo "Check nvidia-smi / ~/GPU_CLAIMS.md, or pick other GPUs via GPUS14= / GPUS32=."
    exit 3
  fi
  echo "$(date +%s) $tag START" >> "$ST"
  echo "=== $tag START $(date +%H:%M:%S) ==="
  {
    echo "# tag=$tag commit=$(git rev-parse --short HEAD) gpus=$gpus backup=$BACKUP"
    echo "# args: $*"
  } > "$log"
  ( cd bench && CUDA_VISIBLE_DEVICES=$gpus setsid timeout -k 20 "$tmo" \
      python -O bench.py --qwen "$@" >> "$log" 2>&1 )
  local rc=$?
  echo "$(date +%s) $tag DONE exit=$rc" >> "$ST"
  grep -aE "Total Throughput|Avg Cache Hits|Avg draft step|Traceback|CUDA out of memory" "$log" | tail -4
  if [ $rc -ne 0 ]; then
    echo "!!! $tag FAILED (exit=$rc) — see $log"
    FAILED=$((FAILED+1))
    sleep 5
  fi
}

# The four systems of the component-isolation table.
sys_args() { # sys_args <van|sched|flash|full>
  case $1 in
    van)   echo "" ;;
    sched) echo "--dynamic-mode intra_seq" ;;
    flash) echo "--flash-ssd" ;;
    full)  echo "--flash-ssd --dynamic-mode intra_seq" ;;
  esac
}

grid() { # grid <target size> <gpu ids> <ngpus> <B> <K> <timeout> <systems...>
  local size=$1 gpus=$2 ng=$3 b=$4 k=$5 tmo=$6; shift 6
  need_model "Qwen3-${size}B"
  for d in $DRAFTS; do need_model "Qwen3-${d}B"; done
  for r in $(seq 1 "$REPS"); do
    for d in $DRAFTS; do
      for s in "$@"; do
        # shellcheck disable=SC2046
        run "t${size}_b${b}_k${k}_${s}_$(dtag "$d")_r${r}" "$tmo" "$gpus" \
          --size "$size" --gpus "$ng" --b "$b" $INSTR \
          --spec --async --k "$k" --f 3 --backup "$BACKUP" --draft "$d" $(sys_args "$s")
      done
    done
  done
}

case "$STAGE" in
  smoke)
    # Tiny workload, 1.7B draft only: vanilla path, then the full stack.
    need_model "Qwen3-14B"; need_model "Qwen3-1.7B"
    SM="--size 14 --gpus 3 --b 8 --all --numseqs 8 --output_len 64 --spec --async --k 4 --f 3 --backup $BACKUP --draft 1.7"
    rm -f "$RUNS"/smoke_*.log
    # shellcheck disable=SC2086
    run smoke_van_d17  900 "$GPUS14" $SM
    # shellcheck disable=SC2086
    run smoke_full_d17 900 "$GPUS14" $SM --flash-ssd --dynamic-mode intra_seq
    ;;
  smoke32)
    # Same check with the 32B target (TP=4 + draft GPU = 5 GPUs).
    need_model "Qwen3-32B"; need_model "Qwen3-1.7B"
    SM="--size 32 --gpus 5 --b 8 --all --numseqs 8 --output_len 64 --spec --async --k 4 --f 3 --backup $BACKUP --draft 1.7"
    rm -f "$RUNS"/smoke32_*.log
    # shellcheck disable=SC2086
    run smoke32_van_d17  1500 "$GPUS32" $SM
    # shellcheck disable=SC2086
    run smoke32_full_d17 1500 "$GPUS32" $SM --flash-ssd --dynamic-mode intra_seq
    ;;
  b8)   grid 14 "$GPUS14" 3 8 4 2400 van sched flash full ;;
  b1)   grid 14 "$GPUS14" 3 1 4 3600 van sched flash full ;;
  k6)   grid 14 "$GPUS14" 3 8 6 2400 van full ;;
  32b1) grid 32 "$GPUS32" 5 1 4 7200 van flash ;;
  32b8) grid 32 "$GPUS32" 5 8 4 3600 van full sched flash ;;
  *)
    sed -n '2,26p' "$0"; exit 1 ;;
esac

echo "$(date +%s) $STAGE ALLDONE failed=$FAILED" >> "$ST"
echo "$STAGE done, $FAILED failed. Table: python scripts/draft_size_table.py"
[ "$FAILED" -eq 0 ]
