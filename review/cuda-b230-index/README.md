# CUDA validation · January 2027

- [Two Qwen4 repository tests linked to the combined CUDA source](qwen4/)
- [Repeat of the initial GGML Q4/Q5 gather](2830/)
- [Repeat of the initial groupwise Q4/Q5 and U4 gather](2833/)
- [Manifest delta for combining the two FP8 packers](joint-fp8.patch)

Run `python check_identity.py /path/to/combined` to recompute all four FP8 build identities from the combined checkout. Check each against the patch before applying it. Use the individual PR manifests when applying only one of the optimizations.

[The initial review table](summary.csv) pins the exact draft heads used at this stage.
