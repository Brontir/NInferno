#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sm=$1
repo=$2
[[ $(git -C "$repo" rev-parse HEAD) == 016320005cffdffbe23c87a0277f0f85c59404f3 ]]
n=${sm%a}
args=(-std=c++20 -O3 -DNDEBUG -arch=sm_"$sm" -DNINFERNO_BUILD_ARCH="$n" -DNINFERNO_BUILD_ARCH_LABEL="\"$sm\"" -Xptxas=-v -I"$repo/include" -I"$repo/src" -Igenerated)
if [[ $sm == 120a ]];then args+=(-DNINFERNO_BUILD_ARCH_SPECIFIC -rdc=false);else args+=(-DNINFERNO_WITHOUT_NVFP4 -rdc=false);fi
nvcc "${args[@]}" main.cu -o bench
./bench "$3" "$4"
