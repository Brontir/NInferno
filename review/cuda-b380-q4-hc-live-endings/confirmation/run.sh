#!/usr/bin/env bash
set -eu
nvcc -std=c++20 -O3 -arch=sm_120a --expt-relaxed-constexpr -DNINFERNO_BUILD_ARCH=120 -DNINFERNO_BUILD_ARCH_SPECIFIC -DNDEBUG -Iinclude -Isrc -Ithird_party bench.cu -o measure
python3 weights.py
./measure 273489 11
