#!/usr/bin/env bash
# Set up .venv for AMD ROCm: PyTorch for the Radeon 8060S (gfx1151), plus WeightDB.
# No sudo needed: AMD's wheels bundle the ROCm runtime.
set -euo pipefail
cd "$(dirname "$0")/.."

TORCH_INDEX="https://repo.amd.com/rocm/whl-multi-arch/"
TORCH_SPEC="torch[device-gfx1151]==2.12.0+rocm7.14.1"

[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url "$TORCH_INDEX" "$TORCH_SPEC"
uv pip install --python .venv/bin/python -e ".[train,api,bench,dev]"

# Under WSL the ROCm runtime reaches the GPU through librocdxg. The wheel ships it as
# librocdxg.so.1, but the runtime opens librocdxg.so, so link the names it asks for.
if grep -qi microsoft /proc/sys/kernel/osrelease; then
  lib="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/_rocm_sdk_core/lib"
  ln -sf librocdxg.so.1 "$lib/librocdxg.so"
  ln -sf libhsa-runtime64.so.1 "$lib/libhsa-runtime64.so"
fi

.venv/bin/python -c 'import torch; print("torch", torch.__version__, "| GPU visible:", torch.cuda.is_available())'
