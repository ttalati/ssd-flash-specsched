#!/usr/bin/env bash
# ablation26.sh — estimator ablation (#26) at the allocator showcase cell
# (flash+intra, K=6 F=3, B=8, fast backup, 131k instrument).
# Phase 1: logging pass -> fit entropy-binned rank-CDF table.
# Phase 2: prior variants at T=0 and T=0.7.
set -uo pipefail
cd ~/ssd && source .venv/bin/activate
export SSD_CUDA_ARCH=8.0 SSD_HF_CACHE=$HOME/hf/hub SSD_DATASET_DIR=$HOME/hf/processed_datasets
export SSD_INTERLEAVE=1
export CUDA_VISIBLE_DEVICES=${ABL_GPUS:-4,5,6}
GPUIDS=${ABL_GPUS:-4,5,6}
export SSD_MASTER_PORT=${ABL_PORT:-1451}  # own rendezvous port per lane

mkdir -p bench/runs
ST=~/ssd/bench/status_abl.log
CELL="--qwen --size 14 --all --numseqs 128 --output_len 256 --b 8 --gpus 3 \
      --spec --async --k 6 --f 3 --backup fast --flash-ssd --dynamic-mode intra_seq"

run() { # run <tag> <extra env as K=V,...> <extra args...>
  local tag=$1 envs=$2; shift 2
  local log=~/ssd/bench/runs/$tag.log
  for P in $(nvidia-smi -i $GPUIDS --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do tr "\0" " " < /proc/$P/cmdline 2>/dev/null | grep -q "bench.py" && kill -9 "$P" 2>/dev/null; done; sleep 2
  echo "$(date +%s) $tag START" >> "$ST"
  ( cd bench && setsid timeout -k 15 2400 env $(echo "$envs" | tr ',' ' ') \
      python -O bench.py $CELL "$@" > "$log" 2>&1 )
  local rc=$?
  echo "$(date +%s) $tag DONE exit=$rc" >> "$ST"
  grep -E "Total Throughput|Avg Cache Hits|Traceback" "$log" | tail -3
  if [ $rc -ne 0 ]; then echo "$(date +%s) $tag FAILFAST" >> "$ST"; exit $rc; fi
}

# Phase 1: logging pass + fit
run abl_logpass "SSD_LOG_RANKCDF=$HOME/ssd/bench/rc_counts.pt"
python scripts/fit_rankcdf.py ~/ssd/bench/rc_counts.pt ~/ssd/bench/rankcdf_qwen14.pt \
  | tee -a ~/ssd/bench/runs/abl_fit.log || exit 1

# Phase 2: variants, T=0
run abl_gamma     "SSD_DUMMY=1"
run abl_gammaema  "SSD_ALLOC_PRIOR=gamma_ema"
run abl_abar      "SSD_ALLOC_PRIOR=abar"
run abl_rawc      "SSD_ALLOC_PRIOR=rawc"
run abl_table     "SSD_CDF_TABLE=$HOME/ssd/bench/rankcdf_qwen14.pt"

# Phase 2b: the three interesting ones at T=0.7 (estimator regime)
run abl_gamma_t7    "SSD_DUMMY=1"                                        --temp 0.7
run abl_gammaema_t7 "SSD_ALLOC_PRIOR=gamma_ema"                          --temp 0.7
run abl_table_t7    "SSD_CDF_TABLE=$HOME/ssd/bench/rankcdf_qwen14.pt"    --temp 0.7

echo "$(date +%s) ABL ALLDONE" >> "$ST"

# Confirmation pair that decided the default flip to rawc (run 2026-11-09 as
# an inline chain, logged here for reproducibility): same CELL but --b 16,
# SSD_MASTER_PORT=1489 —
#   abl16_gamma: (no env)              -> 1096.5 tok/s, hit .8551
#   abl16_rawc:  SSD_ALLOC_PRIOR=rawc  -> 1119.3 tok/s, hit .8794
# Decider at temperature:  abl_rawc_t7: SSD_ALLOC_PRIOR=rawc --temp 0.7
#   -> 607.6 tok/s, hit .8681 (beats gamma 586.7, gamma_ema 590.9, table 583.3)
