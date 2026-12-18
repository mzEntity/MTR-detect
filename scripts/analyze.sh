#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CONFIG="${CONFIG:-configs/config_dinov3.yaml}"
exec "${PYTHON:-python}" -m detect.analyze
