#!/bin/bash
set -euo pipefail
nvcc -std=c++20 -O3 -arch=sm_"$1" --expt-relaxed-constexpr -lineinfo -o bench na28042.cu 1>&2
echo 'path,seed,D,tile,scenario,status,detail'
./bench "$2" 0
for k in 1 4 5; do ./bench "$2" "$k"; done
