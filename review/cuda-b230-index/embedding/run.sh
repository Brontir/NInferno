set -eu
arch="$1"
opts="-Ithird_party -Igenerated -Iinclude -Isrc -Itests -DNINFERNO_BUILD_ARCH=${arch%a} -DNINFERNO_BUILD_ARCH_SPECIFIC -DNDEBUG -std=c++20"
cuda=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
nvcc -arch=sm_"$arch" -O3 $opts --expt-relaxed-constexpr -Xcompiler=-ffunction-sections,-fdata-sections -c src/ops/launcher/embed_gather.cu src/ops/launcher/embed_gather_generic.cu >&2 &
pid=$!
g++ $opts -O1 -ffunction-sections -fdata-sections -I"$cuda/include" -c src/core/tensor.cpp src/core/dtype.cpp src/core/weight_view.cpp src/ops/wrapper/embedding.cpp src/ops/linear/fp8/fp8_format.cpp src/ops/generic/generic_select.cpp src/ops/generic/generic_resolve.cpp src/ops/route_table.cpp tests/ops/test_generic_embedding.cpp probe.cpp -x c++ src/core/arena.cu >&2
wait "$pid"
g++ -L"$cuda/lib64" -Wl,--gc-sections ./*.o -lcudart -o check >&2
./check >&2
echo "test,result"
echo "generic_embedding,pass"
