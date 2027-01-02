#!/bin/bash
set -euo pipefail
unset ONLY
nvcc -std=c++20 -O3 -arch=sm_"$1" --expt-relaxed-constexpr -lineinfo -o bench confirm.cu 1>&2
./bench 162894 9 | awk -F, 'NR == 1 || $1 == "u126f" || $1 == "u27f"'
