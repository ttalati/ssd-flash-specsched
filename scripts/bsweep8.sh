#!/usr/bin/env bash
# bsweep8.sh <laneA|laneB> — B=2/4/16 dual-baseline grid columns on the 8xA100 box.
# 131k instrument: --all --numseqs 128 (=512 prompts, 4 datasets interleaved) x 256 tok.
# Lane A (GPUs 0,1,2): B=2 column + geo re-anchor at B=8 (lists re-derived, see ledger).
# Lane B (GPUs 4,5,6): B=4 and B=16 columns.
# Fail-fast within a lane; status heartbeats in bench/status_$LANE.log.
set -uo pipefail

LANE=${1:?usage: bsweep8.sh laneA|laneB}
cd ~/ssd && source .venv/bin/activate
export SSD_CUDA_ARCH=8.0 SSD_HF_CACHE=$HOME/hf/hub SSD_DATASET_DIR=$HOME/hf/processed_datasets
export SSD_INTERLEAVE=1
if [ "$LANE" = "laneA" ]; then
  export CUDA_VISIBLE_DEVICES=0,1,2; GPUIDS=0,1,2
else
  export CUDA_VISIBLE_DEVICES=4,5,6; GPUIDS=4,5,6
  export SSD_MASTER_PORT=1337   # avoid rendezvous-port collision with lane A
fi

mkdir -p bench/runs
ST=~/ssd/bench/status_$LANE.log
QWEN="--qwen --size 14"
INSTR="--all --numseqs 128 --output_len 256"

run() { # run <tag> <timeout_s> <args...>
  local tag=$1 tmo=$2; shift 2
  local log=~/ssd/bench/runs/$tag.log
  for P in $(nvidia-smi -i $GPUIDS --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do tr "\0" " " < /proc/$P/cmdline 2>/dev/null | grep -q "bench.py" && kill -9 "$P" 2>/dev/null; done; sleep 2
  echo "$(date +%s) $tag START" >> "$ST"
  ( cd bench && setsid timeout -k 15 "$tmo" python -O bench.py $QWEN $INSTR "$@" > "$log" 2>&1 )
  local rc=$?
  echo "$(date +%s) $tag DONE exit=$rc" >> "$ST"
  grep -E "Total Throughput|Avg Cache Hits|Traceback" "$log" | tail -3
  if [ $rc -ne 0 ]; then echo "$(date +%s) $tag FAILFAST lane aborted" >> "$ST"; exit $rc; fi
}

if [ "$LANE" = "laneA" ]; then
  run ar_b2    4800 --b 2  --gpus 2
  run sd_b2    4200 --b 2  --gpus 2 --spec --k 5
  run van6_b2  3600 --b 2  --gpus 3 --spec --async --k 6 --f 3 --backup fast
  run van4_b2  3600 --b 2  --gpus 3 --spec --async --k 4 --f 3 --backup fast
  run geoA_b2  3600 --b 2  --gpus 3 --spec --async --k 6 --backup fast --flh 7 5 3 2 2 1 1
  run geoB_b2  3600 --b 2  --gpus 3 --spec --async --k 6 --backup fast --flh 5 4 3 3 2 2 2
  run ours_b2  3600 --b 2  --gpus 3 --spec --async --k 4 --f 3 --backup fast --flash-ssd
  run geoA_b8  2400 --b 8  --gpus 3 --spec --async --k 6 --backup fast --flh 7 5 3 2 2 1 1
  run geoB_b8  2400 --b 8  --gpus 3 --spec --async --k 6 --backup fast --flh 5 4 3 3 2 2 2
  # re-runs of the cells that hit the admission thrash, now under the watermark:
  run geoA_b4r 2700 --b 4 --gpus 3 --spec --async --k 6 --backup fast --flh 7 5 3 2 2 1 1
  run geoB_b4r 2700 --b 4 --gpus 3 --spec --async --k 6 --backup fast --flh 5 4 3 3 2 2 2
  # b* recheck at B=2 (fast is the ours_b2 cell above; this is the jit arm):
  run ours_b2_jit 3600 --b 2 --gpus 3 --spec --async --k 4 --f 3 --backup jit --flash-ssd
else
  run ar_b4    3600 --b 4  --gpus 2
  run sd_b4    3600 --b 4  --gpus 2 --spec --k 5
  run van6_b4  2700 --b 4  --gpus 3 --spec --async --k 6 --f 3 --backup fast
  run van4_b4  2700 --b 4  --gpus 3 --spec --async --k 4 --f 3 --backup fast
  run geoA_b4  2700 --b 4  --gpus 3 --spec --async --k 6 --backup fast --flh 7 5 3 2 2 1 1
  run geoB_b4  2700 --b 4  --gpus 3 --spec --async --k 6 --backup fast --flh 5 4 3 3 2 2 2
  run ours_b4  2700 --b 4  --gpus 3 --spec --async --k 4 --f 3 --backup fast --flash-ssd
  run ar_b16   2400 --b 16 --gpus 2
  run sd_b16   2400 --b 16 --gpus 2 --spec --k 5
  run van6_b16 1800 --b 16 --gpus 3 --spec --async --k 6 --f 3 --backup fast
  run van4_b16 1800 --b 16 --gpus 3 --spec --async --k 4 --f 3 --backup fast
  run geoA_b16 1800 --b 16 --gpus 3 --spec --async --k 6 --backup fast --flh 7 5 3 2 2 1 1
  run geoB_b16 1800 --b 16 --gpus 3 --spec --async --k 6 --backup fast --flh 5 4 3 3 2 2 2
  run ours_b16 1800 --b 16 --gpus 3 --spec --async --k 4 --f 3 --backup fast --flash-ssd
fi
echo "$(date +%s) $LANE ALLDONE" >> "$ST"
