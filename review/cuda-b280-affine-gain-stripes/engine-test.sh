# Run from the repository root with the architecture as argument 1.
set -eu
sm=$(echo "$1"|tr -d a)
opt=""
if [ "$sm" -lt 90 ];then opt=-DNINFERNO_WITHOUT_NVFP4;fi
nvcc -std=c++20 -O3 -DNDEBUG -DNINFERNO_BUILD_ARCH=$sm $opt -arch=sm_"$1" --expt-relaxed-constexpr -Iinclude -Isrc -Itests -Ithird_party -Xcompiler=-ffunction-sections,-fdata-sections -Xlinker=--gc-sections  src/core/tensor.cpp src/core/dtype.cpp src/core/arena.cu src/core/device.cu tests/ops/test_layer_norm.cpp src/ops/launcher/layer_norm.cu src/ops/wrapper/layer_norm.cpp src/ops/launcher/add_bias.cu src/ops/wrapper/add_bias.cpp src/ops/launcher/residual_add.cu src/ops/wrapper/residual_add.cpp -o op_test >&2
./op_test
