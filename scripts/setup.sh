#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
profile="${1:-gpu16}"
case "$profile" in
    lab96|gpu16) ;;
    *) printf 'Usage: bash scripts/setup.sh [gpu16|lab96]\n' >&2; exit 2 ;;
esac

uv venv --allow-existing --python 3.12 .venv
cuda_source=(--torch-backend cu130)
if [[ -n "${VISUAL_DEMO_CUDA_WHEELS:-}" ]]; then
    cuda_source=(--no-index)
    IFS=: read -r -a wheel_dirs <<< "$VISUAL_DEMO_CUDA_WHEELS"
    for directory in "${wheel_dirs[@]}"; do cuda_source+=(--find-links "$directory"); done
fi
uv pip install --python .venv/bin/python "${cuda_source[@]}" \
    'torch==2.13.0+cu130' 'torchvision==0.28.0+cu130'
uv pip install --python .venv/bin/python setuptools wheel
SAM2_BUILD_CUDA=0 uv pip install --python .venv/bin/python --no-build-isolation-package sam-2 \
    -r requirements.txt 'huggingface-hub==1.33.0' 'opencv-python-headless' 'pycolmap==4.2.1' \
    einops safetensors imageio addict tqdm evo 'moviepy==1.0.3'

da3=.upstream/depth-anything-3
revision=41736238f5bced4debf3f2a12375d2466874866d
if [[ ! -d "$da3/.git" ]]; then
    git init --quiet "$da3"
fi
if ! git -C "$da3" remote get-url origin >/dev/null 2>&1; then
    git -C "$da3" remote add origin https://github.com/ByteDance-Seed/Depth-Anything-3.git
fi
git -C "$da3" config remote.origin.promisor true
git -C "$da3" config remote.origin.partialclonefilter blob:none
if ! git -C "$da3" cat-file -e "$revision^{commit}" 2>/dev/null; then
    git -C "$da3" fetch --quiet --depth=1 --filter=blob:none origin "$revision"
fi
git -C "$da3" sparse-checkout set --no-cone /src/ /LICENSE
git -C "$da3" checkout --quiet --detach "$revision"
# The app only uses the prediction API. Its dependencies are installed above.
.venv/bin/python - "$da3" <<'PY'
from pathlib import Path
import sys
import sysconfig

source = Path(sys.argv[1]).resolve() / "src"
site_packages = Path(sysconfig.get_path("purelib"))
(site_packages / "visual_demo_da3.pth").write_text(f"{source}\n", encoding="utf-8")
PY

if [[ "$profile" == gpu16 ]]; then
    uv pip install --python .venv/bin/python 'transformers==5.17.0' 'accelerate==1.16.0' 'bitsandbytes==0.50.2'
else
    uv venv --allow-existing --python 3.12 .venv-vlm
    uv pip install --python .venv-vlm/bin/python --torch-backend cu130 'vllm==0.31.0' ninja
    uv pip check --python .venv-vlm/bin/python
fi
uv pip check --python .venv/bin/python
.venv/bin/python -c 'from depth_anything_3.api import DepthAnything3; from sam2.sam2_image_predictor import SAM2ImagePredictor'
