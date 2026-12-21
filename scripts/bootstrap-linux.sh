#!/usr/bin/env bash
# Optional OS setup for the NVIDIA Ubuntu 22.04 *devel* container in README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-first}" in first|full) scope=${1:-first} ;; *) echo "Usage: bash $0 [first|full]" >&2; exit 2 ;; esac
if [[ $EUID != 0 || ! -x /usr/local/cuda-12.1/bin/nvcc ]]; then
  echo "Run inside the CUDA 12.1 development container as root, or use your own Linux tools." >&2
  exit 2
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
export DEBIAN_FRONTEND=noninteractive
apt-get update -o Acquire::Retries=3
packages=(ca-certificates git build-essential python3-venv libgl1 libglib2.0-0
          libjpeg-dev libpng-dev libwebp-dev ninja-build)
if [[ $scope == full ]]; then
  packages+=(cuda-nvcc-11-8 cuda-cudart-dev-11-8 cuda-cccl-11-8)
fi
apt-get install -y --no-install-recommends "${packages[@]}"
python3 -m venv vendor/tools
vendor/tools/bin/python -m pip install uv==0.8.22
export UV_NATIVE_TLS=1 UV_HTTP_TIMEOUT=300
vendor/tools/bin/uv python install 3.11.13
if [[ $scope == full ]]; then vendor/tools/bin/uv python install 3.10.18; fi
echo "System prerequisites ready. Continue with scripts/setup.sh $scope."
