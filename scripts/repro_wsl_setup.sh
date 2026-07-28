#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv_dir="${repo_dir}/.venv-wsl"

command -v uv >/dev/null 2>&1 || {
  echo "uv is required but was not found in PATH." >&2
  exit 1
}

cd "${repo_dir}"
uv python install 3.11
uv venv --python 3.11 "${venv_dir}"

# RTX 50-series GPUs require a Blackwell-capable PyTorch build. PyTorch 2.12
# uses the CUDA 13.0 wheel as its standard Blackwell-capable release.
uv pip install \
  --python "${venv_dir}/bin/python" \
  --index-url https://download.pytorch.org/whl/cu130 \
  torch==2.12.0

uv pip install \
  --python "${venv_dir}/bin/python" \
  --requirements "${repo_dir}/requirements-wsl.txt"

"${venv_dir}/bin/python" - <<'PY'
import torch
import transformers
import peft
import datasets
import openai

print(f"torch={torch.__version__}")
print(f"transformers={transformers.__version__}")
print(f"peft={peft.__version__}")
print(f"datasets={datasets.__version__}")
print(f"openai={openai.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"cuda_device={torch.cuda.get_device_name(0)}")
    print(f"cuda_capability={torch.cuda.get_device_capability(0)}")
PY
