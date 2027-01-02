#!/bin/bash
set -euo pipefail
unset ONLY
nvcc -std=c++20 -O3 -arch=sm_"$1" --expt-relaxed-constexpr -lineinfo -o bench screen.cu 1>&2
./bench 574113 7 | awk -F, 'NR == 1 || $1 == "r10g"'
