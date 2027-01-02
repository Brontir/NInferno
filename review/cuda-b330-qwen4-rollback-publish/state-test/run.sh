set -eu
sm=$(echo "$1"|tr -d a)
opt=""
if [ "$sm" -lt 90 ];then opt=-DNINFERNO_WITHOUT_NVFP4;fi
nvcc -std=c++20 -O3 -DNDEBUG -DNINFERNO_BUILD_ARCH=$sm $opt -arch=sm_"$1" --expt-relaxed-constexpr -Iinclude -Isrc -Itests -Ithird_party -Xcompiler=-ffunction-sections,-fdata-sections -Xlinker=--gc-sections  src/core/tensor.cpp src/core/dtype.cpp src/core/arena.cu src/core/device.cu tests/models/qwen3_5/test_qwen4_state_sync.cpp probe.cpp src/models/qwen3_5/execution/qwen4_kernels.cu -o op_test >&2
./op_test
echo "PASS Qwen4 state and slot transfer"
