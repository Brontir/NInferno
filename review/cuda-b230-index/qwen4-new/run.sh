set -eu
arch="$1"
opts="-Igenerated -Iinclude -Isrc -Itests -DNINFERNO_BUILD_ARCH=${arch%a} -DNINFERNO_BUILD_ARCH_SPECIFIC -DNDEBUG -std=c++20 -O3 -ffunction-sections -fdata-sections"
nvcc -arch=sm_"$arch" -O3 -Igenerated -Iinclude -Isrc -Itests -DNINFERNO_BUILD_ARCH=${arch%a} -DNINFERNO_BUILD_ARCH_SPECIFIC -DNDEBUG -std=c++20 --expt-relaxed-constexpr -Xcompiler=-ffunction-sections,-fdata-sections -c src/models/qwen3_5/execution/qwen4_kernels.cu -o q.o >&2
cuda=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
g++ $opts -I"$cuda/include" -c src/core/tensor.cpp src/core/dtype.cpp probe.cpp -x c++ src/core/arena.cu >&2
echo "test,result"
for test in mtp_pack gdn_gating; do
    g++ $opts -I"$cuda/include" -L"$cuda/lib64" -Wl,--gc-sections "tests/models/qwen3_5/test_qwen4_$test.cpp" q.o tensor.o dtype.o probe.o arena.o -lcudart -o check >&2
    ./check >&2
    echo "$test,pass"
done
