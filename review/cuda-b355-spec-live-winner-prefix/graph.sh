#!/usr/bin/env bash
set -eu
here=$(cd -- "$(dirname -- "$0")" && pwd)
cd -- "$1"
sm=$(echo "$2" | tr -d a)
opt=""
if [ "$sm" -lt 90 ];then opt=-DNINFERNO_WITHOUT_NVFP4;fi
scratch=$(mktemp -d)
trap 'rm -f -- "$scratch/op_test"; rmdir -- "$scratch"' EXIT
nvcc -std=c++20 -O1 -DNDEBUG -DNINFERNO_BUILD_ARCH=$sm $opt -arch=sm_"$2" --expt-relaxed-constexpr -Iinclude -Isrc -Itests -Ithird_party -I"$here/generated" -Xcompiler=-pthread,-ffunction-sections,-fdata-sections -Xlinker=--gc-sections src/core/tensor.cpp src/core/dtype.cpp src/core/layout.cpp src/core/arena.cu src/core/device.cu src/core/kernel_recording.cpp src/core/host_pages.cpp src/core/host_memory.cpp src/core/decode_graph.cpp src/core/weight_walk.cu src/core/weight_walk_shape.cpp src/core/device_class.cpp src/core/device_class_host.cpp src/core/device_image_probe.cu src/core/device_traits.cpp src/core/per_device.cpp src/core/machine_facts.cpp src/ops/launcher/speculative_round.cu src/ops/launcher/argmax.cu src/ops/wrapper/argmax.cpp src/ops/wrapper/speculative_round.cpp src/models/qwen3_5/program/round_buffers.cpp "$here/activegraph.cpp" -o "$scratch/op_test" >&2
"$scratch/op_test"
