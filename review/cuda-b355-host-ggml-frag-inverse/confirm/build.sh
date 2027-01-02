#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sm=$1
repo=$2
[[ $(git -C "$repo" rev-parse HEAD) == 5860d1f0203847c7fbde28cd0f57d7e5bf802da5 ]]
n=${sm%a}
args=(-std=c++20 -O3 -DNDEBUG -arch=sm_"$sm" -DNINFERNO_BUILD_ARCH="$n" -DNINFERNO_BUILD_ARCH_LABEL="\"$sm\"" -Xptxas=-v -I"$repo/include" -I"$repo/src" -Igenerated)
if [[ $sm == 120a ]];then args+=(-DNINFERNO_BUILD_ARCH_SPECIFIC -rdc=false);else args+=(-DNINFERNO_WITHOUT_NVFP4 -rdc=false);fi
gg="$repo/third_party/ggml-cpu-dots"
gcc -std=gnu11 -O3 -mavx2 -mfma -mf16c -w -I"$gg/include" -c "$gg/src/ggml_cpu_dots.c" "$gg/src/ggml_quants.c"
nvcc "${args[@]}" -I"$gg/include" main.cu ggml_cpu_dots.o ggml_quants.o -o bench
./bench "$3" "$4"
