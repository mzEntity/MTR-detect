#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CONFIG="${CONFIG:-configs/extract_vjepa.yaml}"
GPUS="${GPUS:-0,1,2,3}"
if [[ ! "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "GPUS must be a comma-separated list of GPU IDs" >&2
    exit 2
fi
IFS=',' read -ra devices <<< "$GPUS"
export CUDA_VISIBLE_DEVICES="$GPUS"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
exec "${PYTHON:-python}" -m torch.distributed.run --standalone \
    --nproc_per_node="${#devices[@]}" --module detect.extract.vjepa
