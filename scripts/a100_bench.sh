#!/usr/bin/env bash
# A100 benchmark runbook for Flash-SSD & SpecSched++ (AUDIT_AND_DEVIATIONS.md §3).
#
# Hardware: one node with 4x A100. On 40GB cards (school box ee339-ttalati) the
# primary eval is Qwen3-14B TP=2 target + Qwen3-0.6B draft (--gpus 3) — Qwen3-32B
# needs 80GB cards (D5 addendum). Llama-70B async is infeasible on 4 GPUs (D5).
#
# The paper's H100 numbers (Qwen3-32B: AR 88.8 / SD 136.8 / SSD 203.8 tok/s avg)
# are NOT comparable in absolute terms — compare same-hardware RATIOS.
#
# Usage:  bash scripts/a100_bench.sh setup     # one-time env + model/data pull
#         bash scripts/a100_bench.sh baseline  # phase 0: AR / SD / vanilla SSD
#         bash scripts/a100_bench.sh gputests  # unit tests incl. GPU-only ones
#         bash scripts/a100_bench.sh ablation  # phase 1+: the 5-config ladder
set -euo pipefail
cd "$(dirname "$0")/.."

export SSD_CUDA_ARCH=8.0                  # Ampere sm_80 (A100)
export SSD_HF_CACHE=${SSD_HF_CACHE:-/data/huggingface/hub}
export SSD_DATASET_DIR=${SSD_DATASET_DIR:-/data/processed_datasets}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/data}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}

QWEN_ARGS="--qwen --size ${BENCH_SIZE:-14} --k 6 --f 3"
COMMON="--all --numseqs 128 --output_len 512 --b 1"
RESULTS=bench/results_a100_$(date +%Y%m%d)
mkdir -p "$RESULTS"

run() { # run <tag> <args...>
  local tag=$1; shift
  echo "=== [$tag] python -O bench.py $* ==="
  (cd bench && python -O bench.py "$@" 2>&1 | tee "../$RESULTS/$tag.log")
  grep -E "tok/s|throughput|Avg draft step|cache_hit" "$RESULTS/$tag.log" | tail -5 || true
}

case "${1:-}" in
setup)
  uv sync && uv sync --extra scripts
  source .venv/bin/activate
  python scripts/download_from_hf.py qwen
  python scripts/get_data_from_hf.py --num-samples 10000
  ;;

gputests)
  source .venv/bin/activate
  python -m pytest tests/ -q          # includes Triton-vs-ref + LSE base-2 (D8)
  ;;

quick)
  # Fast-iteration signal (~45-60 min): core configs at B=1 + the B=8 pair
  # where dynamic allocation should matter most. Noisier than `baseline` —
  # use for direction, not for reported numbers.
  source .venv/bin/activate
  QCOMMON="--all --numseqs 32 --output_len 256"
  run q_ar          $QWEN_ARGS $QCOMMON --b 1 --gpus 2
  run q_sd          $QWEN_ARGS $QCOMMON --b 1 --gpus 2 --spec
  run q_ssd         $QWEN_ARGS $QCOMMON --b 1 --gpus 3 --spec --async
  run q_intraseq    $QWEN_ARGS $QCOMMON --b 1 --gpus 3 --spec --async --dynamic-mode intra_seq
  run q_ssd_b8      $QWEN_ARGS $QCOMMON --b 8 --gpus 3 --spec --async
  run q_intraseq_b8 $QWEN_ARGS $QCOMMON --b 8 --gpus 3 --spec --async --dynamic-mode intra_seq
  ;;

baseline)
  source .venv/bin/activate
  # Phase 0 on identical hardware. Greedy; temps/batch sweeps come after.
  run ar_qwen        $QWEN_ARGS $COMMON --gpus 2                     # AR, TP=2
  run sd_qwen        $QWEN_ARGS $COMMON --gpus 2 --spec              # sync SD
  run ssd_vanilla       $QWEN_ARGS $COMMON --gpus 3 --spec --async      # Saguaro
  # Batch scaling for the SpecSched++ story (stragglers appear at B>1):
  for B in 2 4 8 16; do
    run ssd_vanilla_b$B $QWEN_ARGS --all --numseqs 64 --output_len 512 --b $B --gpus 3 --spec --async
  done
  # Temperature sweep (geometric-fanout advantage region in the paper):
  for T in 0.3 0.7 1.0; do
    run ssd_vanilla_t$T $QWEN_ARGS $COMMON --gpus 3 --spec --async --temp $T
  done
  ;;

ablation)
  source .venv/bin/activate
  # (1) vanilla is `baseline` above; (2) +SpecSched++ intra_seq:
  run ssd_intraseq      $QWEN_ARGS $COMMON --gpus 3 --spec --async --dynamic-mode intra_seq
  for B in 2 4 8 16; do
    run ssd_intraseq_b$B $QWEN_ARGS --all --numseqs 64 --output_len 512 --b $B --gpus 3 --spec --async --dynamic-mode intra_seq
  done
  for T in 0.3 0.7 1.0; do
    run ssd_intraseq_t$T $QWEN_ARGS $COMMON --gpus 3 --spec --async --dynamic-mode intra_seq --temp $T
  done
  # (3) +Flash-SSD kernel, (4) +batch_global/+ngram, (5) +tree_beam (T=0 only):
  # gated until GPU validation lands — see AUDIT_AND_DEVIATIONS.md D3/D7/D8.
  # run ssd_flash       $QWEN_ARGS $COMMON --gpus 3 --spec --async --dynamic-mode intra_seq --flash-ssd
  # run ssd_global      $QWEN_ARGS $COMMON --gpus 3 --spec --async --dynamic-mode batch_global --ngram-fallback
  # run ssd_tree        $QWEN_ARGS $COMMON --gpus 3 --spec --async --dynamic-mode tree_beam
  ;;

profile)
  source .venv/bin/activate
  SSD_PROFILE_DRAFT=1 run ssd_profile $QWEN_ARGS --all --numseqs 8 --output_len 256 --b 1 --gpus 3 --spec --async
  ;;

*)
  echo "usage: $0 {setup|gputests|baseline|ablation|profile}"; exit 1 ;;
esac
