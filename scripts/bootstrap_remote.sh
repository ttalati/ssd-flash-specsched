#!/usr/bin/env bash
# One-shot bootstrap of ANY fresh A100 box (school cluster, Lambda, EC2 DLAMI...)
# from this laptop: syncs this repo, installs the env, runs the GPU unit tests.
#
# Usage: bash scripts/bootstrap_remote.sh user@host [ssh_key_path]
#   then: ssh user@host 'cd ~/ssd && bash scripts/a100_bench.sh setup'   # models+data
#         ssh user@host 'cd ~/ssd && bash scripts/a100_bench.sh baseline'
#
# Requirements on the box: Ubuntu-ish with NVIDIA driver + CUDA >= 12.8 (any
# Deep Learning AMI / cluster image qualifies), ~300GB free disk for models.
set -euo pipefail

HOST=${1:?usage: bootstrap_remote.sh user@host [ssh_key_path]}
KEY=${2:-}
SSH=(ssh -o StrictHostKeyChecking=accept-new)
[ -n "$KEY" ] && SSH+=(-i "$KEY")
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "== sync repo -> $HOST:~/ssd =="
rsync -az -e "${SSH[*]}" \
  --exclude '.venv' --exclude '__pycache__' --exclude '*.pyc' \
  "$REPO_DIR/" "$HOST:ssd/"

echo "== remote env setup =="
"${SSH[@]}" "$HOST" 'bash -s' <<'REMOTE'
set -euo pipefail
cd ~/ssd
command -v nvidia-smi >/dev/null || { echo "NO NVIDIA DRIVER — wrong box?"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -8
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
export PATH="$HOME/.local/bin:$PATH"
# A100 = sm_80. (Harmless on H100: override with SSD_CUDA_ARCH=9.0.)
export SSD_CUDA_ARCH=${SSD_CUDA_ARCH:-8.0}
uv sync
source .venv/bin/activate
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# CPU math tests + GPU kernel tests (Triton stage2+3 vs reference, LSE base-2):
SSD_HF_CACHE=/tmp/x SSD_DATASET_DIR=/tmp/x python -m pytest tests/ -q
echo "== BOOTSTRAP OK =="
echo "next: export SSD_HF_CACHE/SSD_DATASET_DIR, then scripts/a100_bench.sh setup && ... baseline"
REMOTE
