# Full sparse terminal CDF

Use a Linux checkout at the proposed commit with its base 4f786813b44c4d2a890b03721daef0129a9a54c7, Git, Python 3.10+ and CUDA 12.8 or later. Select the local GPU architecture in place of 89.

    python3 replay.py /path/to/checkout 89 17 5 > rerun.csv 2> replay.log
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay checks both source hashes. It extracts the base and proposed CUDA bodies into separate namespaces and compiles one executable. The stderr log includes one case line per distribution. The test stops on any incorrect proposed result, a nonzero stock error at support through 32 or a missing demonstration of the stock error at wider supports. Use seed 17 for the reference run. Other seeds can produce near-boundary FP32 rounding differences or fewer upper draws.

The recorded errors.csv contains the stderr counts for every GPU and distribution. The timing CSV contains individual repeats. The summary script groups equal cases and recomputes summary.csv. It does not depend on GPU access.

The benchmark uses two equal-logit BF16 columns of 131,072 tokens, one request, a single draft
slot, temperature one and seed 17. The stock partial kernel creates the tile lists. The
standalone audit exercises the complete sparse group finalizer, then captures every output as
lengths advance through 256 consecutive positions. A host PRNG computes the same uniforms.
Equal logits make the expected id an analytic floor of the draw scaled by the number of
eligible ranks, plus the first eligible rank. The harness checks counts, lengths, acceptance
and anchor consistency as well as that id.

The support grid covers 1, 5, 16, 20, 31, 32, 33, 40, 48, 63 and 64. Cases are
rows_batch_drafts_mode_support. Mode 0 has no live drafts and requests a bonus. Mode 1 rejects
a draft with disjoint proposal support. Mode 2 rejects a draft while subtracting fifteen
overlapping proposal probabilities of 1/16 each, leaving only ranks 15 and above. Mode 2
starts at support 16. The same test vectors repeat on every GPU.

Timing is diagnostic only. CUDA events bracket graphs of eight group launches after resetting
lengths, with five randomized ABBA or BAAB pairs per case. Times below are geometric means of
per-case median microseconds. The ratio is proposed time divided by stock time, so values
above one represent a cost. The benchmark excludes partial projection, upstream proposal
selection and end-to-end inference.
