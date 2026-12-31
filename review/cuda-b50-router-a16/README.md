# BF16 fused MoE router, Qwen4 mixed precision routed slice

This supplement corrects the route used in the original chain experiment. The chain2 archive forced R8 for both expert stages, which is an explicit-plan sensitivity test on the three measured GPUs. Use chain3 for the representative fast mixed-precision plan. Both A and P use the same downstream computations within each experiment. P only changes the fused router.

## Dispatch and limits

Source at 7764028b47a96fcd99ac52b569fff2ba2e9ca0fa, non-relocated weights. This is a captured single-stream four-op microbenchmark using production device kernels with isolated launch adapters. It exercises these dispatch choices directly, without running a server, planner or shared-expert branch.

* BF16 fused router, 2048 hidden channels, 256 experts, top 8, T3 and T4. P uses the unrolled eight-stripe implementation. A stages x. Both produce the integer activation codes, routing weights, IDs and job plan.
* Paired IQ3_XXS fragment R8 GateUp, schedule 0 and four slots. For these widths, gate_up_r8_rule in src/ops/moe/moe.cpp accepts the eligible fast plan. down_r8_rule requires a build without tensor MMA. None of the 13 shipped routes/*.json files contains a GGUF override for this layer. Their only MoE entries concern MXFP4 or NVFP4 prefill.
* IQ3_S A16 Down. At K=512 and step 128, down_streaming_schedule selects schedule 3 in moe_plan.cpp. The one-subtile direct bank at this schedule satisfies the short_iq3s_down checks in moe_gemm_ggml_iq3s.cu. The archive includes that production kernel definition and launches iq3s_down<false> with the matching 128 threads and grid (2048/64, T*8). The harness keeps the R8-only metadata field down.r8_lanes, unused by this kernel.
* BF16 combine_pairs_kernel with 64 threads, as the wide grid is at most 16 CTAs (threshold 96). The shared branch is represented by synthetic precomputed values, so combine uses the non-PDL launch that corresponds to branch != nullptr. Upstream launches use the device feature flag, enabled here on 5090.

Weights come from block 0 of unsloth/Qwen4-35B-A3B-GGUF UD-IQ3_XXS, revision e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda. Inputs are synthetic. For each T, 16 input tensors drive distinct routes through a single real expert bank. One timing interval executes 32 four-op sequences in a captured graph. Rotating changes the input and router copy each sequence. Hot repeats one input. Each cell has 40 paired samples alternating ABBA and BAAB. The reported speedup is the median of paired A/P ratios, distinct from the ratio of the two latency medians. Latencies are microseconds per four-op sequence. The byte checks compare complete router scratch, intermediate, expert outputs and combine outputs plus a CPU reconstruction of slots. The common pass line in the harness mentions ties. Deliberate tie tests belong to the separate router-only experiments. No full model or token throughput claim is made here.

| Rotating, GPU | T | A µs | P µs | median A/P | wins/40 |
|---|---:|---:|---:|---:|---:|
| RTX 3090 | 3 | 83.896 | 82.240 | 1.02173 | 40 |
| RTX 3090 | 4 | 106.535 | 104.608 | 1.01848 | 39 |
| RTX 4090 | 3 | 30.646 | 29.677 | 1.03238 | 40 |
| RTX 4090 | 4 | 35.040 | 34.271 | 1.02238 | 40 |
| RTX 5090 | 3 | 21.486 | 21.419 | 1.00268 | 37 |
| RTX 5090 | 4 | 25.382 | 25.383 | 1.00000 | 20 |

The rotating 5090 T4 slice is flat (paired p10–p90 0.99749–1.00218). Hot cells and all raw data are included. Timing runs for chain2 and chain3 used different sessions. Do not compare absolute timings between those runs to choose a Down kernel.

## Reproduce

Run the following with Linux CUDA 12.8.93, Python 3.10+ and public GGUF range access. The archive ships sources and checksums, excluding tensors and binaries. Set sm to 86 for 3090, 89 for 4090 or 120a for 5090.

~~~sh
python3 verify.py > regenerated.csv
cmp cells.csv regenerated.csv

sm=89
mkdir chain3
tar xzf chain3.tgz -C chain3
(cd chain3 && bash run.sh "$sm" 40 170914 >run.csv 2>test.log)
~~~

The SASS reports use local Windows CUDA 13.4.59 with the MSVC preprocessor. Use the same procedure as in the main router review package, replacing the fourth argument to sass.py with the compiled chain3 object for 89 (RDC) or linked executable for 120a (whole program). All six router entries match the corresponding hold kernel instruction words on both local targets. These hashes cover the router kernels only. They are separate from the Linux performance runs.
