# Combined Qwen4 reference tests

On RTX 3060, RTX 3080, RTX 4090, RTX 5080, RTX 5090, both repository tests passed against the **same** qwen4_kernels.cu, including [#2820](https://github.com/Brontir/NInferno/pull/2820), [#2826](https://github.com/Brontir/NInferno/pull/2826). CUDA 12.8 on Linux. No model file is required. The actual tests, device arena, tensor, dtype, host dispatch and kernels are built together. probe.cpp supplies a minimal device class with the real SM count and a CUDA error adapter. This isolates those tests from the rest of the runtime.

To repeat, use a scratch checkout with both patches applied. Copy probe.cpp, run.sh and inputs.sha256 beside the top-level CMakeLists.txt. Check the original files with `sha256sum --check inputs.sha256` then run `bash run.sh 89` at its root, replacing 89 by 86 or 120a for the other tested architectures. Run in a disposable copy because the script writes object files and a test executable. The two tests compare against FP64 references and include the short split and grid-fill boundaries.

The first harness attempt omitted the arena object and failed to link. The included script links it. This report only counts the successful builds and test executions.
