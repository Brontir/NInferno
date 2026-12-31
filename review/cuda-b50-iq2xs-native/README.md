# IQ2_XS Down, native sm_120a mode

The original SM120a experiments used relocatable device code. In
src/ops/moe/sources.cmake, moe_gemm_ggml_iq2xs.cu belongs to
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

This repeats the bound kit on held-out UD-IQ2_XXS layer 12, changing
only compilation mode. The seed and 11 paired trials are unchanged.
W is the proposed four-CTA minimum. X is the asymmetric two/five
alternative. A is current dispatch, O is generic and B uses the
existing direct sign decoder for either location. Strong picks the
fastest A/O/B per cell using their normalized paired medians.
The real aggregate uses 28 cells per GPU. Generated K256 and K768
rows compare only W and A.

The optional #2442 compatibility source also built in this mode.
Its only local differences from the IQ2_XS production instructions
were constant-pool relocation offsets for kIq2xsLevels (0x50 to
0x10) and kIq2xsGrid (0x20 to 0x38). The objects' R_CUDA_64 entries
name the same tables. Direct and relocated paths use the same
respective registers and instruction counts. The saved sass.txt
compares the original-base production source directly to the kit.

## Reproduce

From this directory use Python 3.10+ and Linux CUDA 12.8.93.

~~~sh
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
python3 summary.py > rebuilt.md
cmp summary.md rebuilt.md
mkdir replay
tar xzf kits/iq2nr.tgz -C replay
(cd replay && bash run.sh 120a 11 74819 >run.csv 2>test.log)
~~~

The instruction check uses the unlinked CUDA objects. With REPO
pointing to the checkout containing the production changes, use the
same toolkit for both objects.

~~~sh
(
  cd replay
  flags=(-std=c++20 -O3 -DNDEBUG -lineinfo -arch=sm_120a -DNINFERNO_BUILD_ARCH=120 -DNINFERNO_BUILD_ARCH_LABEL='"120a"' -DNINFERNO_BUILD_ARCH_SPECIFIC -Iinclude -Isrc -Igenerated -rdc=false)
  nvcc "${flags[@]}" -c main.cu -o kit.o
  nvcc "${flags[@]}" -c "$REPO/src/ops/moe/moe_gemm_ggml_iq2xs.cu" -o launch.o
  python3 ../sass.py launch.o kit.o
)
~~~

The supplied [sass.txt](sass.txt) used CUDA 13.4.59 on Windows
with MSVC /Zc:preprocessor. All four printed instruction streams
agree between production and the kit on that toolchain. Different
toolchains may allocate different registers and constant offsets.
