# BF16 fused MoE router measurements

This directory contains self-contained CUDA source archives, public tensor range manifests, raw graph samples and logs. No model weights or executables are embedded. The parent revision was 7764028b47a96fcd99ac52b569fff2ba2e9ca0fa. The router and its tests are unchanged at 97513f1a08a501c3010e311c90224093be2b6a60.

## Reproduce

Use Python 3.10+ and Linux CUDA 12.8.93. Run each archive in its own empty directory. Use sm 86 for RTX 3090, 89 for Ada, 120a for RTX 5080 or 5090. The supplied build uses RDC on 86 and 89, whole-program with line information on 120a. CUDA event times are in microseconds per graph sequence. Scripts fetch only GGUF ranges from pinned public revisions. The check archive runs offline.

```sh
python3 verify.py > regenerated.csv
cmp cells.csv regenerated.csv

sm=89
run_kit() {
  kit=$1
  mkdir "$kit"
  tar xzf "$kit.tgz" -C "$kit"
  (cd "$kit" && bash run.sh "$sm" "$2" "$3" >run.csv 2>test.log)
}
run_kit pilot 16 920187
run_kit stripes 16 920911
run_kit hold 24 171913
run_kit check 1 1
run_kit chain2 40 170914
```

`verify.py` requires the recorded byte checks and the exact number of cells. Each pair is ABBA or BAAB with A the original staged path. Time columns are medians of both legs averaged within a pair. Speedup is the median of the paired A/B ratios, so it can differ slightly from dividing the medians. P10 and P90 use inclusive quantiles on the same ratios. A win is strictly above one. Geometric means give each reported cell equal weight. No discarded pairs. Check logs for the tensor SHA-256 values, device, ptxas and PASS markers.

## What was measured

* `pilot` tried consumer changes while computing an actual BF16 router matrix, quantizing its activation and publishing the selections and ordered jobs. B removes reverse comparisons using match.any, C uses one-job publication, D combines them, X bypasses shared staging without unrolling, Y combines X and D. None qualified. The ticket count was 32 during timing. This is a separate negative experiment.
* `stripes` fixed the producer loop length. K stages x, P reads x directly, Q tries asynchronous staging in the original loop, S combines K and D, W combines K and asynchronous staging. The timed ticket count is zero to represent a separate combine path. P won overall. Across all 24 cells P/K/W speedups over A were 1.1454/1.1123/1.1179 geometrically. K and W are experimental controls. W wins some Blackwell cells. The gain against the strongest experimental control is smaller than the gain against the shipped kernel.
* `hold` changes seed and blocks from 0/1 to 3/7. P invokes the actual patched `launch_router_simt`. A calls its still-present staged `launch_route<T,Route,true>` directly. Qwen4 35B uses 2048 × 256 BF16 router weights with softmax top eight. Inkling 2 Mini uses 2304 × 128, sigmoid with selection bias and a routed multiplier of eight. Each matrix is rounded from its GGUF F32 weights. Activations and the order of graph inputs are generated. Cross cells truncate or repeat the matrix rows and matching bias to switch E. They are extrapolation tests. The rotating graphs visit 192 or 320 physical matrices made from two banks, and 16 activation rows per token index. Hot graphs repeat the first node. Graphs warm the code. These are isolated grids without overlapping shared experts.
* `check` compiles the patched router and the actual `check_router_route` test in a scoped runner. The standalone selector and planner use the shipping kernels, with only the large-shared-memory opt-in setup omitted since all plans fit in 48 KiB. Existing H512 coverage plus H2048 and H2304 checks cover 7,296 cases. The new FP64 oracle uses bounded binary fractions for exact BF16 dots and tests rankings and normalized softmax weights for T4 including ties, repeated rows and zeros. The wider byte checks also exercise sigmoid and scales, and the standalone grid is independent of the changed fused path. The full project test suite is separate.
* `chain2` runs four actual operations on Qwen4 block 0 in a single captured stream. These are the fused router, paired IQ3_XXS fragment R8 GateUp, IQ3_S R8 Down and the top-eight BF16 weighted combine. The two R8 stages use schedule 0 and four slots. Gate, up, down and router tensors are real. Input activations, shared expert outputs and shared scores are synthetic. No extra arithmetic was inserted in the timed operations. It checks full router scratch, intermediate, expert outputs and combine bytes on 16 inputs for T3 and T4. Unlike the isolated timing, the graph has 32 four-op nodes per timing interval and one fixed real expert bank. Rotating calls vary the activation and therefore the selected experts. Hot calls repeat one input. The first attempt failed to link because the isolated host adapter lacked `r8_stage_grid`. The successful archive includes the production host function. No timings came from that failed attempt.

The chain measures only the routed slice, without the cost or contention of the simultaneous shared branch. There is no token/s claim. The 5090 rotating chain is close to flat, including T4 with a median 0.99986× and 18 of 40 wins. Earlier Qwen4 router-share estimates predate several rewrites. They are not used to extrapolate throughput.

## Code generation

`sass89.csv` and `sass120a.csv` are local object-level checks using Windows CUDA 13.4.59 with the MSVC preprocessor, distinct from the 12.8.93 Linux performance measurements. For the matching SM flags in each build.sh, compile just `pilot/src/ops/moe/moe_router_simt.cu` in pilot, then `main.cu` separately from hold, check and chain2. Use the same include roots, release flags and target as build.sh. Add `-Xcompiler=/Zc:preprocessor -c` on Windows. The local 89 check used RDC and line information, and 120a used whole-program with line information. Supply the four outputs to `python3 sass.py ORIGINAL HOLD CHECK CHAIN` with `cuobjdump` on PATH. The tool reads the dumped instruction words as hexadecimal fields in display order. It counts and hashes only router entries, excluding the projected kernel, ELF data, debug data and unrelated kernels. Output size is not a binary size estimate.

Every one of 48 original router bodies matches the fallback instantiation, and all 64 in the holdout match the scoped test. The additional 16 are two router geometries times two complete row lengths times T1–4. Total instruction bytes on sm89 are 1,955,584 → 2,697,472 (+741,888). On sm120a they are 2,227,840 → 3,054,336 (+826,496). The largest new body is 54,528 and 61,056 bytes respectively. Each Qwen4 sm120a invocation fetches a single body, with T3 changing 56,064 → 56,576 bytes and T4 57,856 → 59,520. Instruction-cache behavior on unmeasured generations and in a concurrent server workload remains unqualified.

The code PR uses c970cec5d. The changes from the harness baseline do not affect moe_router_simt.cu or the comparison logic. A first standalone chain build failed at link time because the host grid helper was missing. The provided chain2.tgz includes the helper. No measurements from the failed build enter the data. A Turing rental never reached the test, so there is no SM75 hardware timing.
