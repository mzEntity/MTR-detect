#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Example: GPUS=0,2 CONFIG=configs/config_dinov3.yaml bash scripts/train.sh
GPUS="${GPUS:-0,1,2,3}"
export CONFIG="${CONFIG:-configs/config_dinov3.yaml}"
if [[ ! "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "GPUS must be a comma-separated list of GPU IDs, e.g. 0,2" >&2
    exit 2
fi
IFS=',' read -ra devices <<< "$GPUS"
export CUDA_VISIBLE_DEVICES="$GPUS"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
echo "GPUs=$GPUS  config=$CONFIG"
exec "${PYTHON:-python}" -m torch.distributed.run --standalone \
    --nproc_per_node="${#devices[@]}" --module detect.train
