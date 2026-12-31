# Exact IQ2_S GateUp for 32- and 64-slot prompt jobs

The production launcher reached **1.349×** geometric mean speed over the fastest tested matching control in **84** real-weight cases. **84/84** cleared 5%. The slowest was 1.143×. Against the planner's original schedule alone the geometric mean was 1.413×. These are isolated kernel timings.

## Where the change applies

On c4a603922 the default converter selects GgmlFrag for the IQ2_S expert banks in Qwen3.6-35B-A3B UD-IQ3_XXS. Fragment-order W4A8 accepts Q4_0 and Q4_K only. The wide IQ2_S job here takes register MMA even in the fast profile. All 40 stored Qwen GateUp pairs are IQ2_S. The proof adds Gemma 4 26B A4B it and Inkling 2 Mini with the same quantization label, with 29/30 and 9/24 matching stored banks.

A 64-column tile holds 64 FP32 accumulators per lane and a two-visit weight ring. Keep the planner's jobs and use one 32-slot CTA per half, one 128-value visit, and the existing IQ2 Down staged selector table. The result keeps each k16 scale, FP32 update order, bias, activation and BF16 rounding. Short jobs already scheduled at 32 columns take one CTA. On a local sm89 build the original tile used 255 registers with 52/76 spill-store/load bytes and the new tile used 167 with zero spills. These are compiler statistics.

The guard selects only direct, single-subtile IQ2_S fragment GateUp with native BF16, full 64-row groups, K divisible by 256, row step 1 or 2 and schedule 4 or 5. Overflow of the doubled grid, other codecs, stages, layouts, relocated experts, narrower schedules and split K keep the original dispatch. The Down launcher uses a defaulted dependent schedule to defer an unused split-K scratch declaration. Local nvcc 13.4 otherwise diagnoses zero-sized scratch for WK=1. The Down tile and body are unchanged.

## Before and after

One real middle block per checkpoint, all experts, generated nonzero BF16 activations and top-eight routes. Values are median microseconds at 2,048 tokens with each bank's activation. Each adjacent speed is the geometric mean over seven prompt sizes for that bank. The last column is the worst of all 21 cells for the card.

| GPU | Qwen µs | GM | Gemma µs | GM | Inkling µs | GM | Overall | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 2092.0 → 1536.5 | 1.235× | 3608.6 → 2906.1 | 1.227× | 5030.4 → 3982.8 | 1.261× | 1.241× | 1.173× |
| RTX 4080 SUPER | 1447.4 → 1113.1 | 1.273× | 2240.5 → 1899.5 | 1.273× | 3153.9 → 2600.4 | 1.276× | 1.274× | 1.143× |
| RTX 5060 Ti | 3549.7 → 2140.2 | 1.504× | 5272.7 → 3659.1 | 1.452× | 7788.2 → 5066.1 | 1.516× | 1.490× | 1.378× |
| RTX 5070 Ti | 3489.8 → 2271.6 | 1.409× | 5345.9 → 3873.4 | 1.382× | 7583.7 → 5305.3 | 1.422× | 1.404× | 1.319× |

A runs the original schedule 4 at 32 slots or 5 at 64. W runs the other schedule and P uses schedule 3 at 8 columns on the same jobs. These are the compiled single-K-warp IQ2_S choices. Seven alternating ABBA/BAAB event quartets per comparison, on one-node CUDA graphs. Speed is the median paired A/B ratio divided by max(1, paired A/W, paired A/P) per cell. An alternate schedule beat A in 31/84 cells. Absolute medians show A and B.

## Long Qwen prompt

The 36,864-token case compares B with A and W. The final column is a conditional calculation for a 27% exposed kernel share, the opportunity reported on a different board in #2416. It is an upper estimate at that share if all the traced time uses the eligible path and the measured ratio holds. A trace of the actual served run is needed to determine exposure.

| GPU | A → B µs | A/B | vs best | Potential prompt time saved |
|---|---:|---:|---:|---:|
| RTX 3090 | 29067.8 → 25728.5 | 1.132× | 1.132× | 3.15% |
| RTX 4080 SUPER | 19224.6 → 16382.0 | 1.171× | 1.171× | 3.94% |
| RTX 5060 Ti | 44606.5 → 32153.4 | 1.388× | 1.388× | 7.54% |
| RTX 5070 Ti | 42943.1 → 33087.8 | 1.298× | 1.298× | 6.19% |

At speed S with a 27% share, the estimate is 27% × (1 − 1/S). To clear 0.3% at the smallest measured long-prompt speed would require at least 2.57% of the prompt exposed to this path.

## Adverse cases and correctness

* 92/92 secondary medians cleared 5%. Worst 1.064×. Uniform and balanced routes compare against A only. Long Qwen and synthetic K=512, 1024, 1536, 3072 and 4096 compare against A and W. 0 slower medians over all 176 B cells.
* The two pilot rounds retained the rejected controls. Four CTAs per SM fell to 0.822× on the RTX 5070 Ti at 4,096 tokens with balanced jobs. Staging activations and a plain SwiGLU epilogue did not consistently beat the simpler three-CTA choice.
* 964 full-output byte checks in confirmation including 368 against the new launcher, zero mismatches. Another 858 exploratory checks, zero mismatches. A scalar oracle samples decoded raw GGUF rows. Additional tests cover biased interleaved rows, schedule boundaries, guarded fallbacks and delayed PDL on SM90+.
* The proof invokes the checked-in helper and original generic templates in a focused fixture. The full patched IQ2_S translation unit compiled locally with nvcc 13.4 for sm89 and sm120a. The public MoE test extension passed MSVC syntax checking. Linked operator tests, generation quality and server timings remain unverified.

Reproduction materials include the source kits, public range manifests and hashes, raw logs, samples, header audit, offline verifier and regenerated cell medians. No model weights are included.
