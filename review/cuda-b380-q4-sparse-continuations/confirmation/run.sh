#!/usr/bin/env bash
set -eu
nvcc -std=c++20 -O3 -arch=sm_120a --expt-relaxed-constexpr -DNINFERNO_BUILD_ARCH=120 -DNINFERNO_BUILD_ARCH_SPECIFIC -DNDEBUG -I. bench.cu -o bench >&2
./bench 314159 11 0
