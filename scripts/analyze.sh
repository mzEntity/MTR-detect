#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CONFIG="${CONFIG:-configs/config.yaml}"
exec "${PYTHON:-python}" -m detect.analyze
