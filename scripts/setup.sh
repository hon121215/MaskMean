#!/usr/bin/env bash
# Build isolated inference environments in the current checkout on Linux x86_64.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=300
export MAX_JOBS="${MAX_JOBS:-4}" MPLBACKEND=Agg
export NO_ALBUMENTATIONS_UPDATE=1
unset PYTHONHOME PYTHONPATH
stage=${1:-first}
case "$stage" in
  first|full|sam|rba|extras|uem|pos|flow) ;;
  *) echo "Usage: bash $0 first|full|sam|rba|extras|uem|pos|flow" >&2; exit 2 ;;
esac
trap 'echo "Setup stopped at line $LINENO. Check the first error above. Retry the failed stage after fixing it." >&2' ERR

python_bin() {
  local v=$1
  if [[ -x vendor/tools/bin/uv ]]; then
    readlink -f "$(vendor/tools/bin/uv python find --system "$v")"
  else
    readlink -f "$(command -v python${v%.*})"
  fi
}
new_env() {
  local name=$1 version=${2:-3.11.13} exe
  exe=$(python_bin "$version") || { echo "Install Python $version first." >&2; return 1; }
  export VIRTUAL_ENV="$PWD/vendor/env/$name"
  if [[ ! -x $VIRTUAL_ENV/bin/python ]]; then "$exe" -m venv "$VIRTUAL_ENV"; fi
  export PATH="$VIRTUAL_ENV/bin:$PATH"
  python -c 'import sys; assert sys.version.split()[0].startswith(sys.argv[1]+"."); print(sys.executable, sys.version)' "${version%.*}"
  # Keep pip support for the upstream setup.py CUDA extensions.
  python -m pip install 'pip==24.0' 'setuptools==65.5.0' 'wheel==0.48.0' 'ninja==1.13.2'
}
toolkit() {
  export CUDA_HOME="$1"
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  "$CUDA_HOME/bin/nvcc" --version
}
check_gpu() {
  python -c 'import torch; assert torch.cuda.is_available(), "A visible NVIDIA GPU is required"; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))'
}
sources() { python -m paper.upstream "$@" --vendor vendor; }
torch121() {
  python -m pip install -r requirements.txt
  python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
  check_gpu
}
sam_package() { python -m pip install --no-deps --no-build-isolation -e vendor/src/SAM; }
mobile_package() { python -m pip install --no-deps --no-build-isolation -e vendor/src/MobileSAM; }
ready() {
  python -m pip check
  python -c "$1"
  echo "Ready: $VIRTUAL_ENV"
}
build_sam() (
  new_env sam
  torch121
  sources SAM
  sam_package
  ready 'import torch, segment_anything, cv2, scipy, skimage'
)
build_rba() (
  toolkit "${CUDA121_HOME:-/usr/local/cuda-12.1}"
  new_env rba
  torch121
  sources RbA Detectron2 SAM
  python -m pip install -c requirements.txt -r environments/rba.txt
  python -m pip install --no-build-isolation -c requirements.txt vendor/src/Detectron2
  (cd vendor/src/RbA/mask2former/modeling/pixel_decoder/ops && bash make.sh)
  sam_package
  ready 'import torch, detectron2, MultiScaleDeformableAttention, webp, segment_anything; from ood_metrics import fpr_at_95_tpr'
)
build_extras() (
  toolkit "${CUDA121_HOME:-/usr/local/cuda-12.1}"
  test -x vendor/env/rba/bin/python || { echo "Run the rba stage before extras." >&2; exit 1; }
  source vendor/env/rba/bin/activate
  sources Mask2Anomaly UNO UGainS MobileSAM
  python -m pip install -c requirements.txt 'torch==2.1.2+cu121' 'seaborn==0.13.2' 'kornia==0.7.3'
  (cd vendor/src/UGainS/ugains/models/mask2former/pixel_decoder/ops && bash make.sh)
  (cd vendor/src/UGainS/third_party/pointnet2 && python setup.py install)
  mobile_package
  ready 'import torch, pointnet2._ext, MultiScaleDeformableAttention, segment_anything, mobile_sam, kornia, seaborn'
)
build_uem() (
  toolkit "${CUDA118_HOME:-/usr/local/cuda-11.8}"
  new_env uem
  python -m pip install numpy==1.26.3
  python -m pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu118
  check_gpu
  sources UEM SAM MobileSAM DINOv2-FlowCLAS
  # PyTorch's cu118 wheels supply the headers missing from the minimal toolkit.
  includes=$(printf '%s:' "$VIRTUAL_ENV"/lib/python3.11/site-packages/nvidia/*/include)
  export CPATH="${includes%:}${CPATH:+:$CPATH}"
  (cd vendor/src/UEM/modeling/modules/pixel_decoder/ops && sh make.sh)
  # The upstream requirements refer to the local extension built above.
  python -m pip install -r vendor/src/UEM/requirements.txt
  sam_package
  mobile_package
  python -m paper.uem_cache
  ready 'import torch, MultiScaleDeformableAttention, lightning, albumentations, mobile_sam, segment_anything'
)
build_pos() (
  test -x vendor/env/rba/bin/python || { echo 'Run the rba stage before pos.' >&2; exit 1; }
  new_env pos
  # Keep these overrides local. Reuse the RbA native extensions on the same ABI.
  python - <<'PY'
import site
from pathlib import Path
base = Path("vendor/env/rba/lib/python3.11/site-packages").resolve(strict=True)
Path(site.getsitepackages()[0], "rba.pth").write_text(
    f"import site; site.addsitedir({str(base)!r})\n", encoding="utf8")
PY
  sources POS
  python -m pip install --no-deps timm==1.0.9 Pillow==9.3.0 open_clip_torch==2.24.0
  python -m pip install 'ftfy==6.3.1' 'regex==2024.11.6' 'sentencepiece==0.2.3' 'protobuf==6.33.6' 'safetensors==0.8.0'
  check_gpu
  ready 'import torch, detectron2, open_clip, safetensors, MultiScaleDeformableAttention, timm; assert timm.__version__ == "1.0.9"'
)
build_flow() (
  new_env flow 3.10.18
  python -m pip install 'setuptools==69.5.1'
  python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
  check_gpu
  sources FlowCLAS DINOv2-FlowCLAS SAM2
  python -m pip install --no-build-isolation -r environments/flow.txt
  ready 'import torch, timm, mmengine, FrEIA, cv2, normflows, hydra; from maskmean import flowclas'
)
case "$stage" in
  first) build_sam; build_rba ;;
  full)  build_sam; build_rba; build_extras; build_uem; build_pos; build_flow ;;
  *) "build_$stage" ;;
esac
