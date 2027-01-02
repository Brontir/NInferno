set -eu
sm=$(echo "$1"|tr -d a)
opt=""
if [ "$sm" -lt 90 ];then opt=-DNINFERNO_WITHOUT_NVFP4;fi
nvcc -std=c++20 -O3 -DNDEBUG -DNINFERNO_BUILD_ARCH=$sm $opt -arch=sm_"$1" --expt-relaxed-constexpr -Iinclude -Isrc -Itests -Ithird_party -Xcompiler=-ffunction-sections,-fdata-sections -Xlinker=--gc-sections -Xcompiler=-pthread src/core/tensor.cpp src/core/dtype.cpp src/core/layout.cpp src/core/arena.cu src/core/device.cu src/core/kernel_recording.cpp src/core/host_pages.cpp src/core/host_memory.cpp src/core/host_kv_arena.cpp src/core/paged_kv_cache.cpp src/core/kv_page_copy.cu src/core/machine_facts.cpp src/core/device_class.cpp src/core/device_class_host.cpp src/core/device_image_probe.cu src/core/debug_poison.cpp src/core/per_device.cpp tests/test_kv_cache.cpp -o op_test >&2
./op_test
echo PASSED
