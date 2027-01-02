# Qwen4 MTP pack and GDN gate, two patches

Passed on RTX 3060, RTX 3080, RTX 4060 Ti, RTX 4070 Ti, RTX 4090, RTX 5070 Ti, RTX 5090 with CUDA 12.8 in Linux. These tests use master at `db862efbe` with the drafts applied together. No checkpoint is required.

These are the two repository FP64 reference tests for [#2820](https://github.com/Brontir/NInferno/pull/2820), [#2826](https://github.com/Brontir/NInferno/pull/2826) linked to the same combined qwen4_kernels.cu. The new base introduced a separate state slot helper in this file. The two tests were rerun after the change.

The included device probe uses the actual SM count. It supplies the minimal device class and CUDA error adapter in place of the complete runtime. Copy the contents of this directory to a disposable checkout of the combined source with LF line endings. Run `sha256sum --check inputs.sha256` from its root, then `bash run.sh 89` for Ada. Change the argument to `86` for Ampere or `120a` for Blackwell. Use a clean copy because the script writes object files and a test executable. The individual CSV files contain success markers emitted only after the relevant test returns zero.
