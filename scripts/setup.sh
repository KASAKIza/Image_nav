#!/usr/bin/env bash
# All extra dependencies/compiler/cache stay INSIDE the new project.
set -euo pipefail
GS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${GS_NAV_PYTHON:-}" ]];then GS_PYTHON="$GS_NAV_PYTHON"
elif [[ -x "$GS_ROOT/.venv/bin/python" ]];then GS_PYTHON="$GS_ROOT/.venv/bin/python"
else GS_PYTHON=python3;fi
"$GS_PYTHON" - <<'PY'
import torch,numpy,scipy,PIL,mujoco
if not torch.cuda.is_available():raise SystemExit('CUDA-capable PyTorch is required for native Gaussian rendering')
print('Existing Torch runtime:',torch.__version__,torch.version.cuda)
PY
if "$GS_PYTHON" -m pip --version >/dev/null 2>&1; then
 installer=("$GS_PYTHON" -m pip install)
elif command -v uv >/dev/null; then
 installer=(uv pip install --python "$GS_PYTHON")
else
 echo "Install pip in the selected Python environment or provide uv." >&2
 exit 1
fi
"${installer[@]}" --target "$GS_ROOT/.deps" --no-deps --upgrade \
 opencv-python-headless==4.11.0.86 gsplat==1.4.0 jaxtyping rich ninja wadler-lindig markdown-it-py mdurl pygments tqdm packaging setuptools
if [[ -z "${GS_NAV_CUDA_HOME:-}" ]];then
 bash "$GS_ROOT/scripts/python.sh" "$GS_ROOT/scripts/install_cuda.py"
fi
bash "$GS_ROOT/scripts/python.sh" "$GS_ROOT/scripts/warm_renderer.py"
