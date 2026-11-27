#!/usr/bin/env bash
# Instrumented run: log the dynamic scheduler's budget allocation.
#
# Produces alloc_log_k4b8.pt holding, accumulated over every request-round:
#   - the model's stopping distribution P (where it predicts verification stops)
#   - the allocated branch counts per outcome position (where budget went)
#   - a [K+1, f_max+1] histogram of per-position counts (full distribution)
#   - the verifier's realized stop positions (where verification actually stopped)
#
# Run on a GPU box after scripts/a100_bench.sh setup. ~15 min. Then:
#   python bench/analyze_alloc.py bench/alloc_log_k4b8.pt --fig alloc_dist.pdf
set -euo pipefail
cd "$(dirname "$0")/../bench"
export SSD_ALLOC_LOG=${SSD_ALLOC_LOG:-$PWD/alloc_log_k4b8.pt}
python -O bench.py --qwen --size 14 --gpus 3 --spec --async --k 4 --f 3 \
  --backup fast --flash-ssd --dynamic-mode intra_seq \
  --b 8 --numseqs 32 --output_len 256 --all
echo "alloc log at $SSD_ALLOC_LOG"
echo "analyze: python analyze_alloc.py $SSD_ALLOC_LOG --fig alloc_dist.pdf"
