# Full linked SM89 test

Windows x64, MSVC 2022 Build Tools, CUDA 13.4.59, CMake Ninja Release.
Based on 19bff7ab9 with the four MoE files from this revision. One architecture,
SM89. The desktop GPU used for the test was an RTX 4070 Ti.
The scoped target includes the project's full device link of ninferno_ops.

    cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON -DNINFERNO_BUILD_APPS=OFF -DNINFERNO_BUILD_BENCHMARKS=OFF
    cmake --build build --target ninferno_moe_test
    build/tests/ninferno_moe_test.exe --part halves
    cuobjdump --dump-resource-usage build/tests/ninferno_moe_test.exe

The local configuration used a CMake module path for unrelated media/converter
dependencies (FFmpeg, libcurl and OpenSSL). They were not linked into this test.
Use the normal project prerequisites on a configured builder.

For this Windows toolchain I also needed three local adaptations outside MoE.
The separate gemma-compat.tgz contains the exact unstaged diff against the
revision. Apply gemma-only.patch only to reproduce this build on a host with
the same issues. No change to a MoE source or its tests is in that diff.

* Use a const router pointer array and its compile-time tuple size instead of
  converting the function pointers in a constant expression.
* Give the side-decode function pointer a name for explicit instantiation.
* On this build 54 Gemma token, vision and scale norm instantiations reached
  0xc004 bytes against the 0xc000 limit, with no error from the mixed kernels.
  For this test the sums and inverse storage were moved into each Gemma
  kernel and passed to the shared helper.

The link and the command with --part halves both exited 0. See halves.log
for the whole test output and resource.txt for all six mixed_step_kernel
entries from the actual executable. This does not certify the unmodified
Gemma build or reproduce the reviewer's CUDA 13.4.92 environment.
