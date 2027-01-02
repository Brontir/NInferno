set -eu
sm=$(echo "$1"|tr -d a)
opt=""
if [ "$sm" -lt 90 ];then opt=-DNINFERNO_WITHOUT_NVFP4;fi
nvcc -std=c++20 -O3 -DNDEBUG -DNINFERNO_BUILD_ARCH=$sm $opt -arch=sm_"$1" --expt-relaxed-constexpr -Iinclude -Isrc -Itests -Ithird_party -Xcompiler=-ffunction-sections,-fdata-sections -Xlinker=--gc-sections  src/core/tensor.cpp src/core/dtype.cpp src/core/arena.cu src/core/device.cu tests/models/dense/test_nemochonk_wide_step.cpp src/models/nemotron_h/pass_nemochonk.cu -o op_test >&2
./op_test
echo "Wide residual and exhaustive BF16 test passed"
