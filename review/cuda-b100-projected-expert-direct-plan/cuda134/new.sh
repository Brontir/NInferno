#!/usr/bin/env bash
set -euo pipefail
sha256sum --quiet -c files.sha256
python3 setup.py >&2
root="$PWD/toolchain/nvidia/cu13"
nvidia-smi --query-gpu=name,driver_version,pstate,clocks.sm,temperature.gpu,power.limit --format=csv >&2
echo "BUILD cuda134" >&2
(
export PATH="$root/bin:$PATH"
export CUDA_HOME="$root" CUDA_PATH="$root"
export LD_LIBRARY_PATH="$root/lib:$root/nvvm/lib64:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="$root/lib:${LIBRARY_PATH:-}"
export CPATH="$root/include:$root/include/cccl:${CPATH:-}"
nvcc --version >&2
bash run.sh "$@"
)
