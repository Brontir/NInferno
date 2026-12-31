# Qwen4 HC fast Q8 Combine

Baseline is the production launcher from `58d0d77c0b314773c4c8d0c5025d15e516a0124d`
(#2409). These are focused CUDA graph replays of the INT8 mix.
No model weights are distributed.

## Check the data without a GPU

Run `python3 verify.py --check` with Python 3.10 or later. To regenerate
the entire table, run `python3 verify.py >cells.csv` in Bash. The
verifier checks each kit's source manifest, the model checksums across
kits, the shape and arm sets, logged launches, positive timings and exact
pair order before computing speedups. It reads files in place and never
executes code in either archive.

Both kits take 83 different GPU weight addresses. The eight distinct
weight sets repeat in order. Seeded residuals, inject and block outputs
drive the graph. The `up` graph times the projection and, when moving a
folded reduction out of it, the cost of that new reduction too. At widths
5–8 the existing standalone reduction runs before the isolated graph.
The `chain` graph times the whole mix, passing residuals and inject to
the next mix and using a fresh block output for each. All entries use the
same arithmetic and are checked byte for byte against the production
route, including guards. An additional scalar check covers the first
eight projections using the same reduced inputs. The residual is exact,
and the BF16 mixed output is checked with a tolerance.

## Repeat the GPU runs

Run `(cd kits && python3 fetch_public.py)` to read the pinned model ranges
and verify all 24 tensor hashes. Copy the three files it creates to each
extracted kit. The checksums below also support manual extraction.


Extract each `kits/*.tgz` into a separate empty directory. The event runs used CUDA 12.8.93. Use CUDA 12.8
and the native target `86` for RTX 30 or `89` for RTX 40. Put the three
files below into each working directory and check `sha256sum -c model.sha256`.
Use the UD-IQ3_XXS GGUF of `unsloth/Qwen4-35B-A3B-GGUF`, revision
`e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`. For each file concatenate
raw bytes of the eight named tensors, skipping headers and padding.
Take blocks 0, 1, 20, 39 in this order, and in each block use
`attn`, then `ffn`, in place of `branch`.

| File | Tensor name | Bytes per tensor |
|---|---|---:|
| up.q8 | `blk.<i>.hc_<branch>_up.weight` | 2,228,224 |
| down.q8 | `blk.<i>.hc_<branch>_down_inject.weight` | 2,263,040 |
| norm.f32 | `blk.<i>.hc_<branch>_norm.weight` | 32,768 |

The Q8_0 matrices are unpacked into RowSplit codes and scales on load.
Only H=2048 is the original tensor shape. Synthetic controls truncate
or repeat each stream at multiples of 512, up to 4096 and any larger
shape at which the proposed grid can fit, through H=10240.

```bash
# From the extracted screen kit, for RTX 40
bash run.sh 89 694063 24 >run.csv 2>test.log
# From the extracted wave4 kit, for RTX 40
bash run.sh 89 995591 36 >run.csv 2>test.log
```

The screen probes a four-CTA-per-SM budget. In that stage `wave` is this
initial hypothesis, and `w4`, `w8`, `w16` force feasible tile widths.
`sep4` and `sep8` move the reduction outside the projection. The wave4
run tests the revised production choice as `wave` with a fresh seed.
`route` is #2409 throughout. At H=2048, `stock` is the earlier untiled
kernel and `separate` is that kernel after a standalone reduction.
`action` describes the tested dispatch for that shape. A shape is changed
in wave4 when the action is `short` or `split`. The logged `in_cta` field
describes the original folding regime. For action `split`, only wave4
moves that reduction outside the CTA.

For each graph, divide CUDA event time by 83. Scrub L2 before each
timing, shuffle arm order for even turns and reverse it on odd turns.
Average the two observations within each pair. The summary reports
median microseconds and the median of within-pair speed ratios.
`before_us` and `vs_2409` always use #2409. `best_us`, `vs_best` and
`over5` use the fastest available control by median time, including
`route`, `stock` and `separate` where present. `over5` counts pairs
with a ratio of at least 1.05. Diagnostic forced alternatives remain
in the screen table. Changes within the mix cannot be extrapolated to
tokens per second without measuring the served model.

## Duplicate runs

A second run with the same held-out seed on RTX 3060 and RTX 3060 Ti
confirmed all 13 changed H=2048 cases at ≥1.05× over the best control.
The geometric mean across changed widths was 1.267× on the 3060 and
1.061× on the 3060 Ti. At T4 the 3060 took 16.08 → 11.41 µs for Up
and 26.21 → 21.48 µs for the mix. Repeated synthetic unchanged Up
controls ranged from 0.998× to 1.004×. Neither repeat was pooled
into the five-board table.

The `samples/repeat` files use the wave4 kit with seed 995591 and 36
turns, exactly as above. Their `run` field in `cells.csv` is `repeat`.
