#!/bin/bash
set -eu
nvcc -O3 -std=c++20 -arch=sm_120a --expt-relaxed-constexpr -DNINFERNO_BUILD_ARCH=120 bench.cu -o bench >&2
./bench
