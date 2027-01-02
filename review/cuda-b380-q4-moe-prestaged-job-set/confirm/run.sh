#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
nvcc -std=c++20 -O3 -DNDEBUG -arch=sm_120a -DNINFERNO_BUILD_ARCH=120 -DNINFERNO_BUILD_ARCH_LABEL='"120a"' -Xptxas=-v -Iinclude -Isrc -Igenerated -DNINFERNO_BUILD_ARCH_SPECIFIC -rdc=false main.cu -o bench >&2
./bench 11 190321
