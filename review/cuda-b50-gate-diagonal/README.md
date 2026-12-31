# One-row BF16 shared gate

This package compares the shipping compact 16-warp path in NInferno commit 3489c3c434a427e42ebf7612daf90ad2152ae862 with a packing of the same sixteen K partitions. It targets short projections on native-BF16 builds without thread-block clusters. The prior [compact gate](https://github.com/Brontir/NInferno/pull/2165) already reduced only the live row. This change uses surplus rows inside each MMA before that reduction.

## Read the evidence offline

Run the following from the directory containing this file.

~~~bash
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
~~~

Python 3.9 or later and its standard library suffice. The script checks internal kit digests without extracting either kit. It checks every K-step and output-owner assignment at all 97 legal K lengths and T=1–4, then checks the recorded output counts, input digest, arm order, finite timings and completeness of each GPU's comparisons. It writes one CSV row per rival, shape and cache state. Summaries go to standard error. Checks against a physical GPU require running the kits separately.

## Repeat the GPU runs

Extract into two **different** empty directories. Use CUDA with nvcc and C++20. Use 86 for the RTX 3060 Ti and 3090, or 89 for the RTX 4060 Ti and 4070 Ti. The initial screen omitted the 3060 Ti.

~~~bash
mkdir screen-run proof-run
tar xzf kits/screen.tgz -C screen-run
tar xzf kits/proof.tgz -C proof-run
(cd screen-run && bash run.sh 89 11 > run.csv 2> test.log)
(cd proof-run && bash run.sh 89 9 > run.csv 2> test.log)
~~~

The confirmation script downloads one 8192-byte public range, rejects a full-file response and verifies the SHA-256 from the kit. For an offline test, supply the matching row as gate.f32 in proof-run. The [pinned GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf) contains an FP32 vector at bytes 13103712–13111903 named blk.0.ffn_gate_inp_shexp.weight. Every value is exactly representable in BF16. The kits contain source and digests only. Inputs other than that one gate row are synthetic.

The device kernel in proof/gate.cuh comes from the production source. The harness launches it directly under the applicable geometry. To check selection in a full build, run the existing test extended by this change.

~~~bash
NINFERNO_TEST_MOE_CASE='BF16 shared expert single-row gate' ./build/tests/ninferno_moe_test --part layers
~~~

The scoped tests were run on the listed GPUs. The full translation unit was compiled for SM89 and the integrated test source was syntax-checked locally. The complete engine test and serving benchmark are outside these results.

## How to read cells.csv

O is the existing compact 16-warp gate. Each screen trial compares O with B (two logical partitions per physical warp), C (four) or D (eight), when the token count fits. Only C at T=1–2 and B at T=3–4 survived selection. Z implements this fixed rule in the confirmation kit. The same choice applies across devices and K.

The screen covers four synthetic K values, BF16 random inputs and both cache states. The proof uses a new seed, the original Qwen4 gate row, a wider range of K values and independent alternatives.

| Workload | Values | Controls in addition to O |
| --- | --- | --- |
| qwen4-gate (pattern 5) | Original gate, synthetic BF16 input, K=2048 | Generic W16 (t) |
| arbitrary (pattern 2) | Synthetic BF16, K=1024, 1536, 1984, 2048, 2080, 3072 and 4096 | Generic W16 (t) |
| dyadic-menu (pattern 4) | Exactly summable products, K=1024, 2048 and 4096 | 18 noncluster register schedules (a through t excluding q and s), scalar V, 10 staged schedules (0–9) |

For non-dyadic inputs the original 16-way split and ascending addition are required. The wider menu changes reduction order, so its controls run on inputs for which the sums are exact. O and the packed kernel must agree byte for byte on every trial. Tests include strided inputs, nonzero row offsets, guard words, zero vectors and partial K turns. Direct CPU sums check dyadic results and provide a separate FP64 sanity check on the real row. No tolerance is used to compare old and new GPU bytes.

Each measured graph has 16 gate nodes. Warm reuses the same addresses. Rotating advances the input and weight addresses at each node and sweeps 128 MiB before a timed leg. Sweep time is excluded. Four legs alternate between ABBA and BAAB. Each arm's two observations are averaged per sample. before_us and after_us are medians of those averages. paired_speedup is the median of the within-sample ratios. selected identifies the retained arm. vs_best divides its paired ratio by the largest of 1 and the other controls' paired ratios in the same workload. Geometric means give equal weight to all measured cells. The menu establishes the strongest prior implementation in its own cells.

## Confirmation

| GPU | T4 before (µs) | T4 after (µs) | Real row GM | Real row minimum | Complete menu GM | All cells minimum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 Ti | 3.264 | 2.976 | 1.109× | 1.096× | 1.092× | 1.030× |
| RTX 3090 | 3.232 | 2.944 | 1.109× | 1.080× | 1.102× | 1.027× |
| RTX 4060 Ti | 2.656 | 2.464 | 1.097× | 1.078× | 1.087× | 1.012× |
| RTX 4070 Ti | 2.528 | 2.336 | 1.098× | 1.068× | 1.093× | 1.000× |

The table gives absolute times for four tokens, the original Qwen4 row and rotating addresses. Real row GM covers eight token and cache cells per GPU. These are isolated projection timings. The shared expert can overlap routed work, so the end-to-end benefit may be smaller or unmeasurable.

On the public gate, all 32 cells cleared 1.05×. The geometric mean was 1.103×, with 1.116× warm and 1.090× rotating. O remained the best prior control in all 96 dyadic menu comparisons. Across all 352 confirmation cells the mean was 1.094×. There were 351 median wins and one tie. Of the 22 cells under 1.05×, 21 were at K=2080, where a final turn has only one active K partition. One more was the warm 4096-column, four-token case on the RTX 4060 Ti. The tie was K=2080 and T=4 on the RTX 4070 Ti with rotating addresses.
