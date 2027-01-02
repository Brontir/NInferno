#!/usr/bin/env bash
set -eu
kit=$(cd "$(dirname "$0")" && pwd)
cd "$1"
shift
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 - "$work" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1])/'core/embedded_gpu_facts.h'
p.parent.mkdir(parents=True)
facts=Path('src/core/data/gpu_facts.json').read_text(encoding="utf-8")
template=Path('src/core/embedded_gpu_facts.h.in').read_text(encoding="utf-8")
p.write_text(template.replace('@NINFERNO_GPU_FACTS_JSON@','R"ni355('+facts+')ni355"'),encoding="utf-8")
PY
sm=$(echo "$1"|tr -d a)
opt=""
if [ "$sm" -lt 90 ];then opt=-DNINFERNO_WITHOUT_NVFP4;fi
nvcc -std=c++20 -O1 -DNDEBUG -DNINFERNO_BUILD_ARCH=$sm $opt -arch=sm_"$1" --expt-relaxed-constexpr -I"$work" -I"$kit" -Iinclude -Isrc -Itests -Ithird_party -Xcompiler=-pthread,-ffunction-sections,-fdata-sections -Xlinker=--gc-sections src/core/tensor.cpp src/core/dtype.cpp src/core/layout.cpp src/core/arena.cu src/core/device.cu src/core/kernel_recording.cpp src/core/host_pages.cpp src/core/host_memory.cpp src/core/decode_graph.cpp src/core/weight_walk.cu src/core/weight_walk_shape.cpp src/core/device_class.cpp src/core/device_class_host.cpp src/core/device_image_probe.cu src/core/device_traits.cpp src/core/per_device.cpp src/core/machine_facts.cpp src/ops/launcher/speculative_round.cu "$kit/graph_entry.cu" "$kit/graph_aux.cpp" -o "$work/op_test" >&2
"$work/op_test"
