set -eu
sm=$(echo "$1"|tr -d a)
opt=""
if [ "$sm" -lt 90 ];then opt=-DNINFERNO_WITHOUT_NVFP4;fi
nvcc -std=c++20 -O3 -DNDEBUG -DNINFERNO_BUILD_ARCH=$sm $opt -arch=sm_"$1" --expt-relaxed-constexpr -Iinclude -Isrc -Itests -Ithird_party -Xcompiler=-ffunction-sections,-fdata-sections -Xlinker=--gc-sections  src/core/tensor.cpp src/core/dtype.cpp src/core/arena.cu src/core/device.cu tests/ops/test_gated_delta_net.cpp probe.cpp src/ops/linear_attention/gated_delta_net/recurrent.cu src/ops/linear_attention/gated_delta_net/gated_delta_net.cpp src/ops/prefill_routes.cpp -o op_test >&2
./op_test
