set -eu
sm=$(echo "$1"|tr -d a)
opt=""
if [ "$sm" -lt 90 ];then opt=-DNINFERNO_WITHOUT_NVFP4;fi
nvcc -std=c++20 -O3 -DNDEBUG -DNINFERNO_BUILD_ARCH=$sm $opt -arch=sm_"$1" --expt-relaxed-constexpr -Iinclude -Isrc -Itests -Ithird_party -Xcompiler=-ffunction-sections,-fdata-sections -Xlinker=--gc-sections -Xcompiler=-pthread src/core/tensor.cpp src/core/dtype.cpp src/core/layout.cpp src/core/arena.cu src/core/device.cu src/core/kernel_recording.cpp src/core/host_pages.cpp src/core/host_memory.cpp src/core/linear_attention_state.cpp src/core/cyclic_kv_cache.cpp src/models/qwen3_5/state/state_image.cpp src/models/qwen3_5/state/ring_period.cu src/core/machine_facts.cpp src/core/device_class.cpp src/core/device_class_host.cpp src/core/device_image_probe.cu src/core/debug_poison.cpp src/core/per_device.cpp tests/models/qwen3_5/test_state_image.cpp -o op_test >&2
./op_test
echo PASSED
