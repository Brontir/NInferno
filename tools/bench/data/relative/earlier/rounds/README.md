# Rounds of the fit before

Archives of [the fit before the stored one](../../README.md).

The calls of the fit raced again, every launch timed
[as a model's round runs it](../../../../../../docs/maintainer/route-regret.md#a-launch-as-a-round-runs-it):
with nothing of it left in the caches, behind the kernel that writes its activations.
`fit_relative_selector.py --rounds` takes these times instead of those the same query has under
[`../races/`](../../README.md) or in `../../train.jsonl.gz`, which stay as they were raced.

| Archive | Calls | SHA-256 |
| --- | ---: | --- |
| 120-gb202-2b85.jsonl.gz | 22,112 | `92450e6dac786a86f93ec5bed7234dcf7e4592aa15d01f99d087b5c8466d08d9` |
| 120-gb203-2c05.jsonl.gz | 22,042 | `ccfc1afccfa225fabf9532cd426c96dcd85ab813b8e5095e7a2e2eefbf6550ef` |
| 75-tu102-1e07.jsonl.gz | 22,142 | `acd3fc5c0ea6ea4edcf56508f0ebac100376b912ee84f91e63f443e35d5b8523` |
| 86-ga102-2204.jsonl.gz | 21,907 | `e3eb0a611c57f4ae2db5d1c4ba24691abefb3484716cb17200cf068bf437c1bc` |
| 86-ga106-2504.jsonl.gz | 21,892 | `6cabf6f32f86d1ca1aa1de407efc2ac10ceab1680766acdd94063e6d81624392` |
| 89-ad102-2684.jsonl.gz | 22,087 | `03ebf473034bc55bbb7ddc053dd3342e6d5abd6ee7c24cefa3730f0d0df54939` |
| 89-ad103-2705.jsonl.gz | 22,042 | `adaefb3191eecaaecb4a4a236e6faa4ee10f27d564f1554cea9a1082f3186ad6` |
| 89-ad104-2782.jsonl.gz | 22,042 | `9a6d384d79c7ca3642f884579a875e48025db224bd47b6dfd0b12cc991ca519e` |

A row has the fields of a row of `../races/`, with `"protocol": "round"`. `calls` are the launches
of one timed row: 24 of a weight under 8 MiB, 2 of one over 256 MiB, 8 of any other, on the
weights of different layers. The routes of a call took turns, `samples` of them, and every turn
timed the row without the launch too: `times_us` is the median difference, for one launch. A route
whose turns lie more than 5 % apart was raced once more, and where the two races differ by more
than 5 % it is named in `unstable`.

- *Which routes.* The front of the earlier race (`tools/bench/race_front.py`): its eight fastest
  routes and the fastest of every other family. The fitter moves the time of a route further back
  by what a round added to its family (`as_in_a_round`).
- *Published checkpoints.* NVFP4, FP8, AWQ and GPTQ, MXFP4 and Q4_G64 had races of made-up shapes
  alone, and NVFP4 and FP8 under 16-bit activations alone. No fit had seen an int8 kernel on an NVFP4
  weight. The geometries of the published checkpoints of six models are here with their whole menu
  under AllowA8: 56 shapes of NVFP4 at 17 widths to 64 tokens, 42 shapes of FP8, AWQ and GPTQ, MXFP4
  and Q4_G64 at nine widths to 32. A call of 16-bit activations has a row of its own with the times
  its menu's routes have in that race: the register MMA is the same launch under both policies.
- *Which calls.* Those the board raced at up to 128 tokens with more than one route to choose from.
  The 216 calls of the made-up NVFP4 shapes over 16 tokens are not raced again: under 16-bit
  activations a wide call keeps its summation order, and the times under `../races/` order the few
  schedules that keep it. The heads no earlier race has are raced with their whole menu, to four tokens (at every
  width on the RTX 2080 Ti, which has no ring tile), but for those whose weight takes over 2 GiB.

What a round adds to a launch, in microseconds: the median of these times less the earlier ones,
of the routes within twice the time of the call's best.

| Kernel family | Code, KB | Tokens | 2080Ti | 3060 | 3090 | 4070Ti | 4070TiS | 4090 | 5070Ti | 5090 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ggml_mmq | 64 to 128 | 1 to 8 | +0.7 | -0.0 | +0.2 | +1.8 | +1.5 | +1.7 | -0.0 | -0.1 |
| ggml_mmq | 64 to 128 | 9 to 32 | +1.6 | -0.3 | +0.1 | +3.3 | +2.6 | +2.9 | +0.5 | +0.4 |
| ggml_mmq | over 128 | 1 to 8 | -0.3 | +0.4 | +1.0 | +2.2 | +1.9 | +1.7 | +0.0 | -0.0 |
| ggml_mmq | over 128 | 9 to 32 | +1.8 | +0.2 | +1.0 | +3.5 | +2.8 | +2.6 | +0.5 | +0.4 |
| ggml_vec | to 32 | 1 to 8 | +0.9 | +0.4 | +0.4 | +0.5 | +0.5 | +0.5 | +0.4 | +0.3 |
| ggml_vec | 32 to 64 | 1 to 8 | +0.7 | -0.3 | -0.0 | +0.8 | +0.8 | +0.6 | +0.3 | +0.3 |
| ggml_vec | 64 to 128 | 1 to 8 | -1.1 | +1.1 | +1.3 | +4.1 | +3.6 | +2.7 | +0.9 | +0.8 |
| r8 | to 32 | 1 to 8 | +0.7 | +0.2 | +0.2 | +0.3 | +0.3 | +0.2 | +0.0 | +0.0 |
| r8 | 32 to 64 | 1 to 8 | +1.2 | -0.1 | +0.1 | +0.4 | +0.4 | +0.3 | -0.1 | -0.2 |
| r8 | 64 to 128 | 1 to 8 | +3.7 | +0.3 | +1.3 | +3.3 | +3.5 | +3.3 | +0.7 | +0.5 |
| rmma, 16-bit activations | to 32 | 1 to 8 | +0.4 | +0.2 | +0.2 | +0.2 | +0.2 | +0.1 | -0.3 | -0.2 |
| rmma, 16-bit activations | to 32 | 9 to 32 | +0.2 | +0.2 | +0.1 | +0.5 | +0.4 | +0.3 | -0.0 | -0.1 |
| rmma, 16-bit activations | 32 to 64 | 1 to 8 | +1.1 | +0.1 | -0.0 | +0.5 | +0.2 | +0.2 | +0.1 | +0.1 |
| rmma, 16-bit activations | 32 to 64 | 9 to 32 | +0.6 | -0.3 | -0.9 | -0.2 | -0.8 | -0.8 | -1.2 | -1.7 |
| rmma, 16-bit activations | 64 to 128 | 1 to 8 | +3.2 |  |  |  |  |  |  |  |
| rmma, 16-bit activations | 64 to 128 | 9 to 32 | +8.4 |  |  |  |  |  | -0.3 |  |
| rmma, int8 | to 32 | 1 to 8 | +0.7 | +0.2 | +0.1 | +0.4 | +0.4 | +0.2 | +0.3 | +0.3 |
| rmma, int8 | to 32 | 9 to 32 | +0.5 | +0.1 | +0.1 | +0.7 | +0.7 | +0.4 | +0.4 | +0.3 |
| rmma, int8 | 32 to 64 | 1 to 8 | +1.0 | +0.0 | +0.3 | +0.3 | +0.4 | +0.3 | +0.6 | +1.1 |
| rmma, int8 | 32 to 64 | 9 to 32 | +0.8 | -0.6 | -0.4 | +0.5 | +0.5 | +0.3 | +0.3 | +0.3 |
| rmma, int8 | 64 to 128 | 1 to 8 | +4.3 | +0.6 |  |  |  | +0.5 | +1.2 | +2.0 |
| rmma, int8 | 64 to 128 | 9 to 32 | +6.0 | +0.7 | +0.0 | +0.7 | +0.7 | +0.4 | -0.4 | -0.8 |
| rmma, int8 | over 128 | 9 to 32 |  |  |  |  |  |  | -6.5 |  |
| w4a8 | to 32 | 9 to 32 | -1.4 | -0.5 | -1.2 | +1.6 | +1.5 | +0.9 | +0.4 | +0.3 |
| w4a8 | 32 to 64 | 9 to 32 | +0.4 | -0.5 | -0.7 | +1.6 | +1.6 | +1.0 | +0.1 | -0.2 |
| w4a8 | 64 to 128 | 9 to 32 |  |  |  |  |  |  | -0.9 | -0.0 |

A kernel of up to 64 KB of code pays 1.6 microseconds at most. Of the larger ones R8, the vector
and the matrix kernel pay 1.5 to 4 on Ada; the register MMA pays under one there and 3 to 8 on
Turing. On Blackwell a launch starts under the one before it, so a projection of two launches can
hide the first and costs less than in a row of its own.
