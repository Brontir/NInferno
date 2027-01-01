Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

## Split causal convolution on complete four-token strips

The Qwen text prefill path sends the projected channels into
'causal_conv1d_silu_split' before GDN. When the stripe grid is valid
and T is divisible by four, its last CTA has four real outputs.
Remove the per-tap bounds check at compile time in that one case.
Keep the launch shape, BF16 pairs, four ordered accumulations,
SiLU, history reads and exact-alias write path. Leave short calls,
irregular tails, the grid fallback and contiguous output unchanged.

### Before and after

Stock at 1bf0bcb3b against the guarded candidate. Time only the
convolution, one graph replay after an L2 sweep and a synthetic
QKV plus Z producer. A row is one GPU run. Time in µs is for
Q/K/V = 2048/2048/4096, 1024 tokens. The middle and all columns
are geometric means over both V4096 and V6144 with in-place state
at T256–1024 and T36–4096 respectively. Minimums cover the 24
complete strips per run in the stated cache regime.

| Run | GPU | T1024 µs | T1024 | Middle | All | Written min | Cold min |
|---|---|---:|---:|---:|---:|---:|---:|
| first | RTX 3090 | 48.64 → 47.36 | 1.027× | 1.035× | 1.049× | 1.005× | 0.970× |
| first | RTX 4080S | 29.26 → 27.38 | 1.084× | 1.067× | 1.049× | 0.992× | 0.944× |
| first | RTX 5080 | 31.22 → 26.10 | 1.201× | 1.186× | 1.105× | 1.000× | 0.984× |
| repeat | RTX 3090 | 48.13 → 46.85 | 1.027× | 1.033× | 1.040× | 1.000× | 1.000× |
| repeat | RTX 4060 Ti | 81.66 → 82.19 | 0.991× | 1.042× | 1.037× | 0.991× | 0.985× |
| repeat | RTX 4080S | 25.66 → 23.81 | 1.078× | 1.099× | 1.054× | 0.984× | 0.991× |
| repeat | RTX 5070 Ti | 55.80 → 46.06 | 1.207× | 1.173× | 1.111× | 0.984× | 0.971× |
| repeat | RTX 5080 | 22.53 → 20.48 | 1.100× | 1.116× | 1.071× | 1.000× | 0.994× |

For scale, repeating the observed T1024 difference 30 times on
the 35B geometry gives about 55 µs saved on 4080 SUPER, 284 µs on
5070 Ti and 61 µs on 5080 in the second run. These are isolated
operation estimates with generated inputs. Full-model speed and
real cache residency are unmeasured.

### Limits and checks

* The initial 5–15 % forecast for long calls was too optimistic.
  Many T1536–4096 calls were at parity and some were slightly
  slower. The worst written case was about 0.984×. One 4080 SUPER
  cold T64 case was 0.944×. Wider strips and packing alternatives
  lost enough elsewhere to drop. The dispatch has no device list.
* Counts below parity on all complete in-place strips were written 18/192 (minimum 0.9837×), cold 38/192 (minimum 0.9441×), warm 16/192 (minimum 0.9687×). Every comparison below parity, including the tail and distinct-state controls, is listed in losses.md.
* The replay checks every byte of the three output planes and
  history, including distinct and aliased state, partial strips,
  noncanonical channel counts and all BF16 bit patterns. The
  repository test adds T36 and T37 around the first complete strip
  above the short path. The focused public wrapper test passed on RTX 3090.
* The archive includes the initial screen, first and repeated
  comparisons, warm, cold and written data, plus a verifier.
  Each comparison uses four randomized/reversed pairs. The
  speedup is the median paired ratio, the two times are independent
  medians, so their quotient may differ slightly.


## Reproduce

Run 'python3 -B verify.py' in the extracted archive to verify all
SHA-256 hashes, order reversal, cases, outcomes and derived tables.
The raw CSV files and compiler logs are under samples/. The pilot
and edge notes record the forecasts before each screen.

Use a separate empty directory per kit. From the archive root run

~~~sh
arch=89
for case in pilot edge public
do
  mkdir "$case"
  tar xzf "kits/$case.tgz" -C "$case"
done
(cd pilot  && bash run.sh "$arch" 8 105457 >run.csv 2>test.log)
(cd edge   && bash run.sh "$arch" 8 106363 >run.csv 2>test.log)
(cd public && bash run.sh "$arch"          >run.csv 2>test.log)
~~~

Set arch to 86 or 89 for CUDA 12.8 with RDC and 120a for CUDA
13.4.59 whole-program compilation. An initial SM75 invocation
stopped at the pilot script's architecture check before compilation.
No pre-Ampere performance result is claimed. The public kit builds
the patched test and focused operator sources with minimal linkage
support, independently of the direct-kernel benchmark. The edge
timing compares the original and new template instantiations with
the same split map. It excludes host dispatch and synthetic input
production. The pilot used wider controls only on eligible shapes.
The repeat reuses the frozen seed and workload.

To apply the source and tests plus the proposal note, use
'git apply --check full.patch' then 'git apply full.patch' in a
clean checkout at 1bf0bcb3b. Individual patch files are also
provided for review.
