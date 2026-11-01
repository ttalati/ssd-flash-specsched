#!/usr/bin/env bash
# Perf + correctness gate, run before and after EVERY optimization change.
#
#   bash scripts/perf_gate.sh <label>
#
# Runs a fixed standardized workload for the flash and vanilla paths, checks
# greedy byte-identity (losslessness), and appends one line per config to
# bench/perf_history.csv with the git sha — so every commit has a measured
# before/after and regressions are caught the moment they land.
# Workload: GSM8K-only, 16 prompts, 192 tokens, B=8, K=6, F=3, fast backup.
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export SSD_CUDA_ARCH=${SSD_CUDA_ARCH:-8.0}
export SSD_HF_CACHE=${SSD_HF_CACHE:-$HOME/hf/hub}
export SSD_DATASET_DIR=${SSD_DATASET_DIR:-$HOME/hf/processed_datasets}

LABEL=${1:?usage: perf_gate.sh <label>}
SHA=$(git rev-parse --short HEAD 2>/dev/null || echo nogit)
TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)
HIST=bench/perf_history.csv
[ -f "$HIST" ] || echo "ts,sha,label,config,tok_s,draft_round_ms,cache_hit,gate" > "$HIST"

cleanup() { for P in $(nvidia-smi -i 0,1,2 --query-compute-apps=pid --format=csv,noheader); do kill -9 "$P" 2>/dev/null; done; sleep 2; }

run_cfg() { # run_cfg <name> <extra args...>
  local NAME=$1; shift
  cleanup
  ( cd bench && setsid timeout -k 10 900 python -O bench.py \
      --qwen --size 14 --numseqs 16 --output_len 192 --b 8 --gpus 3 \
      --spec --async --k 6 --f 3 --backup fast "$@" \
      > "/tmp/pg_$NAME.log" 2>&1 )
  grep "^Generation:" "/tmp/pg_$NAME.log" > "/tmp/pg_gen_$NAME.txt"
  TOKS=$(grep -oE "Total Throughput: [0-9.]+" "/tmp/pg_$NAME.log" | tail -1 | grep -oE "[0-9.]+")
  DRMS=$(grep -oE "Avg draft step time \(ms\): [0-9.]+" "/tmp/pg_$NAME.log" | tail -1 | grep -oE "[0-9.]+$")
  HIT=$(grep -oE "Avg Cache Hits: [0-9.]+" "/tmp/pg_$NAME.log" | tail -1 | grep -oE "[0-9.]+$")
  echo "$NAME tok/s=${TOKS:-FAIL} round_ms=${DRMS:--} hit=${HIT:--}"
}

run_cfg vanilla
run_cfg flash --flash-ssd
run_cfg flashintra --flash-ssd --dynamic-mode intra_seq

# losslessness gate: greedy generations must be byte-identical across paths
GATE=PASS
cmp -s /tmp/pg_gen_vanilla.txt /tmp/pg_gen_flash.txt || GATE=FAIL
[ -s /tmp/pg_gen_vanilla.txt ] || GATE=FAIL

for NAME in vanilla flash flashintra; do
  TOKS=$(grep -oE "Total Throughput: [0-9.]+" "/tmp/pg_$NAME.log" | tail -1 | grep -oE "[0-9.]+")
  DRMS=$(grep -oE "Avg draft step time \(ms\): [0-9.]+" "/tmp/pg_$NAME.log" | tail -1 | grep -oE "[0-9.]+$")
  HIT=$(grep -oE "Avg Cache Hits: [0-9.]+" "/tmp/pg_$NAME.log" | tail -1 | grep -oE "[0-9.]+$")
  echo "$TS,$SHA,$LABEL,$NAME,${TOKS:-},${DRMS:-},${HIT:-},$GATE" >> "$HIST"
done
cleanup
echo "GATE=$GATE  (history: $HIST @ $SHA '$LABEL')"
tail -4 "$HIST"
[ "$GATE" = PASS ]
