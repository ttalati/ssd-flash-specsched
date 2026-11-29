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
#   scripts/draft_size.sh probe     # ~35 min: which budgets keep draft < verify (1.7B)?
#   DRAFTS=1.7 BUDGETS="3:3" scripts/draft_size.sh budget   # full runs at chosen budgets
# Then:  python scripts/draft_size_table.py
#
# Knobs (env): REPO, VENV, GPUS14, GPUS32, DRAFTS, REPS, BACKUP, F, BUDGETS, BATCHES, SSD_MASTER_PORT.
#   REPO=~/ssd-sara VENV=/tmp/specsched-env scripts/draft_size.sh smoke
#   REPS=3 scripts/draft_size.sh b8    # three repetitions per cell
#   WAIT=1 scripts/draft_size.sh probe # if the GPUs are busy, wait for them instead of stopping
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
F=${F:-3}                        # fan-out per position (budget = (K+1) x F)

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
    if [ "${WAIT:-0}" = 1 ]; then
      # WAIT=1: queue politely. Start only after the GPUs have stayed empty
      # for WAIT_FREE_SECS (default 5 min, checked every 30 s), so we do not
      # jump into the gap between someone else's back-to-back runs. Never
      # touches other people's processes.
      local need=$(( ${WAIT_FREE_SECS:-300} / 30 )) ok=0
      echo "$(date +%H:%M:%S) GPUs $gpus busy — waiting to start $tag (WAIT=1)"
      while [ "$ok" -lt "$need" ]; do
        sleep 30
        if gpus_busy "$gpus"; then ok=0; else ok=$((ok + 1)); fi
      done
      echo "$(date +%H:%M:%S) GPUs $gpus free for ${WAIT_FREE_SECS:-300}s — starting $tag"
    else
      echo "GPUs $gpus are in use by another process — not starting $tag."
      echo "Check nvidia-smi, pick other GPUs via GPUS14= / GPUS32=, or queue with WAIT=1."
      exit 3
    fi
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
  grep -aE "Total Throughput|Avg Cache Hits|Avg draft step|Avg target verify|Traceback|CUDA out of memory" "$log" | tail -5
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
  local ktag="k${k}"; [ "$F" != 3 ] && ktag="k${k}f${F}"   # F=3 keeps the original tags
  for r in $(seq 1 "$REPS"); do
    for d in $DRAFTS; do
      for s in "$@"; do
        # shellcheck disable=SC2046
        run "t${size}_b${b}_${ktag}_${s}_$(dtag "$d")_r${r}" "$tmo" "$gpus" \
          --size "$size" --gpus "$ng" --b "$b" $INSTR \
          --spec --async --k "$k" --f "$F" --backup "$BACKUP" --draft "$d" $(sys_args "$s")
      done
    done
  done
}

# One line per probe log: does the vanilla draft round fit inside one verify pass?
probe_summary() {
  printf '\n%-26s %6s %8s %6s %9s %10s  %s\n' cell budget tok/s hit draft_ms verify_ms "draft<verify?"
  for log in "$RUNS"/probe_*.log; do
    [ -f "$log" ] || continue
    local name tps hit dms vms kf k f
    name=$(basename "$log" .log)
    tps=$(grep -ao 'Total Throughput: [0-9.]*' "$log" | tail -1 | awk '{print $3}')
    hit=$(grep -ao 'Avg Cache Hits: [0-9.]*' "$log" | tail -1 | awk '{print $4}')
    dms=$(grep -ao 'Avg draft step time (ms): [0-9.]*' "$log" | tail -1 | awk '{print $6}')
    vms=$(grep -ao 'Avg target verify time (ms): [0-9.]*' "$log" | tail -1 | awk '{print $6}')
    kf=$(echo "$name" | grep -o 'k[0-9]*f[0-9]*'); k=${kf#k}; k=${k%f*}; f=${kf#*f}
    if [ -z "$tps" ]; then printf '%-26s %6s %s\n' "$name" "$(( (k + 1) * f ))" "FAILED"; continue; fi
    printf '%-26s %6s %8s %6s %9s %10s  %s\n' "$name" "$(( (k + 1) * f ))" "$tps" "$hit" "$dms" "$vms" \
      "$(awk -v d="$dms" -v v="$vms" 'BEGIN { print (d < v) ? "yes" : "NO (" sprintf("%+.1f", d - v) " ms)" }')"
  done
  echo
  echo "Pick, per batch size, the LARGEST budget marked yes, then run it in full:"
  echo "  DRAFTS=1.7 BATCHES=<b> BUDGETS=\"K:F\" scripts/draft_size.sh budget"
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
  probe)
    # Quick sweep (short workload, vanilla engine only): for each budget,
    # is the draft round shorter than one verify pass? Kernels always fit,
    # so only the vanilla path decides which budgets are "in regime".
    need_model "Qwen3-32B"
    PROBE_DRAFTS=${PROBE_DRAFTS:-1.7}
    BATCHES=${BATCHES:-1 8}
    BUDGETS=${BUDGETS:-4:3 3:3 4:2 3:2 2:3 2:2}
    for d in $PROBE_DRAFTS; do
      need_model "Qwen3-${d}B"
      for b in $BATCHES; do
        for kf in $BUDGETS; do
          K_=${kf%:*}; F_=${kf#*:}
          run "probe_b${b}_k${K_}f${F_}_van_$(dtag "$d")" 1500 "$GPUS32" \
            --size 32 --gpus 5 --b "$b" --all --numseqs 16 --output_len 128 \
            --spec --async --k "$K_" --f "$F_" --backup "$BACKUP" --draft "$d"
        done
      done
    done
    probe_summary
    ;;
  probe-summary) probe_summary; exit 0 ;;
  budget)
    # Smaller speculation budgets, so the draft round fits inside the verify
    # window even with the larger draft (the regime the SSD paper's theory
    # assumes). BUDGETS is a list of K:F pairs; BATCHES a list of batch sizes.
    BATCHES=${BATCHES:-8 1}
    BUDGETS=${BUDGETS:-3:3 4:2 3:2}
    for b in $BATCHES; do
      for kf in $BUDGETS; do
        K_=${kf%:*}; F=${kf#*:}
        if [ "$b" = 1 ]; then grid 32 "$GPUS32" 5 1 "$K_" 7200 van flash
        else grid 32 "$GPUS32" 5 "$b" "$K_" 3600 van flash full; fi
      done
    done
    ;;
  *)
    sed -n '2,29p' "$0"; exit 1 ;;
esac

echo "$(date +%s) $STAGE ALLDONE failed=$FAILED" >> "$ST"
echo "$STAGE done, $FAILED failed. Table: python scripts/draft_size_table.py"
[ "$FAILED" -eq 0 ]
