# IQ4_XS Down, native sm_120a mode

The original SM120a experiments used relocatable device code. In
src/ops/moe/sources.cmake, moe_gemm_ggml_iq4xs.cu belongs to
ninferno_ops. Its ninferno_cuda_archive configuration in
cmake/NInfernoTargets.cmake disables RDC in full builds with NVFP4.
Use this supplementary measurement for RTX 50 comparisons in the
default source-tree build. Its flags are sm_120a, -rdc=false,
NINFERNO_BUILD_ARCH_SPECIFIC, -lineinfo, -O3, -DNDEBUG and C++20.
The generic 86 and 89 builds use RDC. Their earlier measurements
enabled optional line info.

See [summary.md](summary.md) and [cells.csv](cells.csv). All timing
data comes from the isolated kernel, real Qwen4 35B-A3B weights and
generated activation and assignment patterns. The original source
archive's bank manifest and SHA-256 checks remain in force. The
first line in each saved test.log is from nvcc --version.

This repeats the guarded kit on UD-IQ3_XXS layer 8 with 9 paired
trials. The setup also times direct R and U decoder controls at
the original seed, including warm and uniform jobs. A is the original
generic launch. X is the guarded paired implementation. The
bandwidth input is forced to the threshold during timing. The
original device facts give 5.220 bytes per SM cycle for the 5070 Ti
and 4.367 for the 5080, so the former is nominally admitted and
the latter is an exclusion test. The app reads actual device
facts. No gain on an excluded device is attributed to dispatch.
The synthetic cases and shifted relocation use a four-byte code
offset. The launch keeps the stock relocated loads.

## Reproduce

From this directory use Python 3.10+ and Linux CUDA 12.8.93.

~~~sh
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
python3 summary.py > rebuilt.md
cmp summary.md rebuilt.md
mkdir replay
tar xzf kits/iq4nr.tgz -C replay
(cd replay && bash run.sh 120a 9 68232 >run.csv 2>test.log)
~~~

The instruction check uses the unlinked CUDA objects. With REPO
pointing to the checkout containing the production changes, use the
same toolkit for both objects.

~~~sh
(
  cd replay
  flags=(-std=c++20 -O3 -DNDEBUG -lineinfo -arch=sm_120a -DNINFERNO_BUILD_ARCH=120 -DNINFERNO_BUILD_ARCH_LABEL='"120a"' -DNINFERNO_BUILD_ARCH_SPECIFIC -Iinclude -Isrc -Igenerated -rdc=false)
  nvcc "${flags[@]}" -c main.cu -o kit.o
  nvcc "${flags[@]}" -c "$REPO/src/ops/moe/moe_gemm_ggml_iq4xs.cu" -o launch.o
  python3 ../sass.py launch.o kit.o
)
~~~

The supplied [sass.txt](sass.txt) used CUDA 13.4.59 on Windows
with MSVC /Zc:preprocessor. All four printed instruction streams
agree between production and the kit on that toolchain. Different
toolchains may allocate different registers and constant offsets.
