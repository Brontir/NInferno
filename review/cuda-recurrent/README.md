# ReplaySSM fold experiments

Two distinct changes were screened on generated operands. Neither qualifies for a change to the default dispatch.

## Row topology and separate history work

The first prototype halved the per-step shuffle count by keeping a row in
eight lanes. A separate set of CTAs in the same grid updated rolling history
with vector loads and stores. The test corrected an earlier unsigned negate
in the synthetic decay initializer. The older data used overflowing gates and
must not serve as correctness evidence.

Both RTX 3090 and RTX 4090 passed 58/58 finite-state, exact state and history
checks with sampled FP64 error at most 0.000463. Against the faster median
of stock and the previous packed control, best geometric ratios at 1–4
accepted tokens were 1.0003× and 1.0025×. At 8–16 they were 1.0425× and
1.0055×. The projected benefit did not survive. No dispatch change.

## Store the row multiplier during verification

The verifier has computed the FP32 multiplier of the raw key when it updates
each row. Keeping it in place of each raw BF16 value removes the entire dot
product, warp reduction and normalization from the accepted-prefix pass.
The verifier has to store the extra bytes. The paired measurement includes
that work and a separate all-layer fold. The two graph replays are adjacent,
without intervening transformer work or projection overlap.

The first version failed the byte check with 234 differing 32-bit words on
RTX 3090 and 4090. Local nvcc 12.8.93 sm89 disassembly showed an FMUL plus
FADD shared between the coefficient store and recurrent update. Explicit
round-to-nearest multiply and FMA restored the intended fused subtraction.
The old and corrected cached fold instructions and the stock kernels were
identical. Only the cached producer changed. No accuracy limit was relaxed.

The corrected prototype passed all 42 shapes per board including side
columns, output bytes, state bytes, history, key and gate bytes, counters and
sampled FP64 checks. Each of the 40 timed cases ran eight trials in shuffled
and reversed order. The ratios below are geometric means of stock time
divided by the cached result with loop unroll four across shapes. The 30
layers of 16/32 heads and the 48 layers of 16/48 heads use FP16 state.

| Accepted tokens | RTX 4090 fold | RTX 4090 both | RTX 5090 fold | RTX 5090 both |
|---|---:|---:|---:|---:|
| 1–4 | 0.9857 | 0.9827 | 0.9602 | 1.0025 |
| 5–8 | 1.0490 | 0.9623 | 1.0605 | 0.9778 |
| 12–16 | 1.1042 | 1.0144 | 1.1347 | 1.0192 |
| 32, 48, 64 | 1.5478 | 1.1274 | 1.5626 | 1.0861 |

The last row assumed one sequence with the full width accepted. The first
three groups include multiple widths, chain or side cases and batch sizes.
A separate untimed side case used width 64 with 24 committed tokens. There
was no trace-weighted end-to-end inference measurement.

The shipping code admits up to 63 copied drafts plus the anchor on a single
request. The rule in src/models/qwen3_5/program/planning/side_drafts.h
estimates whether such a round pays before verification. The actual accepted
prefix at src/models/qwen3_5/program/prefill.cpp can be short or cancelled.
The multi-request copy window is capped at 16 columns per row.

The public GdnReplayFoldPlan requires raw records. An expanded private value
layout needs another 15 MiB for 30 layers, or 36 MiB for 48 layers, at 64
column capacity. The current frame reserves its maximum total column count
and has no guaranteed spare plane. Before pursuing production use, measure a
real copy-length distribution, test rejected prefixes at fixed 64 verification
columns and account for the memory-plan impact. No global performance claim.

## Reproduce the two screens

These are research harnesses for the follow-up on #2379. Use the existing data on a CPU with Python 3 and assertions enabled.

```sh
sha256sum --quiet -c SHA256SUMS
python3 row/rank.py row/RTX_3090/data.csv row/RTX_4090/data.csv
python3 coefficients/rank.py coefficients/RTX_4090/data.csv coefficients/RTX_5090/data.csv
```

On Linux with CUDA 12.8 use the following in a fresh copy. The row test used 86 on RTX 3090 or 89 on RTX 4090. The coefficient test used 89 on RTX 4090 or 120a on RTX 5090. Both use generated inputs. Full states and history are compared before timing. The coefficient screen replays the producer and consumer consecutively. There are no transformer blocks between them. The diagnostic applies explicit rounding in the producer.

```sh
mkdir row-replay coefficient-replay
tar xzf row/source.tgz -C row-replay
tar xzf coefficients/source.tgz -C coefficient-replay
(cd row-replay && bash run.sh 89 347221 10)
(cd coefficient-replay && bash run.sh 89 415789 8)
```
