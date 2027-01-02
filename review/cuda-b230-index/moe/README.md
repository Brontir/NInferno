# MoE verification after #2778

The baseline moved from 81784a18b6d77000548888f20103f237a53e0a9a to db862efbeede8ae8f0748396842a24928414847f.
The eight MoE changes remain distinct from the new launch paths.
Only #2810 shared a dispatch decision near the new token boundary.
The new paired branch still follows the one-row schedule checks and requires more than four tokens.
A context line in its original patch moved when the diagonal gate arrived.

## #2810 shared gate

This check uses the two host dispatchers for the paired proposal in 6f537f75e
and the updated master with their common device kernels compiled once.
The actual single-CTA schedule 19 comes from the product schedule table.
The harness supplies the device features used by this schedule.
The 1–4 token diagonal gate and odd numbers of 32-value K steps stay on
master's kernels in both dispatchers. Both are timed controls.

| Board or regime | Master us | Proposed us | Paired | Strict | >=1.05x | <1.0x | Floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 2.378 | 2.081 | 1.142x | 1.142x | 84/96 | 0 | 1.040x |
| RTX 3080 | 2.627 | 2.317 | 1.133x | 1.133x | 82/96 | 0 | 1.023x |
| RTX 4060 Ti | 1.859 | 1.637 | 1.136x | 1.135x | 82/96 | 0 | 1.037x |
| RTX 5080 | 1.972 | 1.763 | 1.119x | 1.118x | 52/96 | 0 | 1.007x |
| RTX 5090 | 1.983 | 1.765 | 1.123x | 1.122x | 60/96 | 0 | 1.009x |
| All changes | 2.145 | 1.897 | 1.131x | 1.130x | 360/480 | 0 | 1.007x |
| Complete rounds | 2.128 | 1.805 | 1.179x | 1.178x | 232/280 | 0 | 1.007x |
| Partial rounds | 2.169 | 2.033 | 1.067x | 1.066x | 128/200 | 0 | 1.023x |
| Diagonal controls | 1.614 | 1.614 | 1.000x | 0.999x | 0/225 | 139 | 0.992x |
| Odd step controls | 2.122 | 2.121 | 1.000x | 0.999x | 0/120 | 68 | 0.994x |

Weakest changed point on RTX 5080 at K=4096, T=31 measured 1.0069x.

On the 300 matching board/shape pairs the original confirmation measured 1.135x and this check measured 1.134x strict.

The original broader #2810 confirmation (1.082x strict on five boards)
remains the primary estimate. This boundary check intentionally includes all
seven complete-round widths among twelve changed widths. The original sweep
included seven among 49. The complete- and partial-round rows split the
same changed cases. original-overlap.csv extracts matching rows of the
original confirmation cells.csv by board model, K and token count. Hosts
and seeds can differ between checks.

Generated BF16 inputs, 15 K values between 1024 and 4096 and 11 timed
token counts spanning 1–32. Each board contributes 96 changed cases,
45 diagonal controls and 24 larger-token controls with odd step counts.
The output checks also cover every token count, asymmetric strides, a
nonzero weight-row offset, arbitrary input bits, guard bytes, an independent
FP64 dot product on exact dyadic inputs and the prefetch flag where available.
These are isolated kernel timings. No end-to-end throughput is inferred.

Each cell uses warmed 64-launch CUDA graphs, 13 alternating ABBA and BAAB
pairs, and seed 57269. A is master. R is an independent repeat of A.
D and F call the proposed dispatcher for changed and control cases respectively.
Paired is the median of the master/trial ratios using the mean of the two
event times on each side per sample. Strict takes the lower of this and
the smaller of the pooled A median and R median divided by the trial median.
The table reports geometric means. The floor is the minimum strict ratio.
See checks.json for device names and compiler versions.

From this directory, verify the archived measurements or repeat with a
clean master checkout at the pinned revision and an absolute path in repo.
Use 86, 89 or 120a to match the board.

~~~bash
sha256sum --quiet -c files.sha256
python3 summarize.py
python3 codegen.py
bash replay.sh 86 "$repo" > new.csv
python3 summarize.py new.csv
~~~

## Other MoE drafts

| PR | Effect of #2778 |
|---|---|
| #2782 | Slot lending and return still call lend_kernel. The added ballot applies only to prestaging. |
| #2803 and #2832 | The route and combine sources did not change. |
| #2806 | The new direct consumer requires a non-null prestage slot map. The priority path requires a null map. |
| #2816 and #2817 | Both mailbox paths require a mailbox. The new direct consumer requires the opposite. |
| #2831 | The CPU merge launch and device function did not change. |

We also compared the complete unpatched moe_stage.cu and moe_shared_gate.cu
objects across the two master revisions for SM86, SM89 and SM120a. CUDA
13.4.59 on Windows retained the same instruction words in every original
device function. The three stage additions are a direct consumer, a ballot
prestage planner and a BF16 padding helper. All new shared-gate functions
are diagonal variants. This is a local code-generation check. It makes no
timing claim for these additional functions.

The saved hashes cover the instruction words emitted by cuobjdump after
normalizing anonymous-namespace checksums in symbol names. To compare a
fresh pair, compile each translation unit separately at both revisions
with C++20, -O3, -DNDEBUG, -rdc=false, the target architecture, product
include paths and generated registry headers. Use the architecture defines
from replay.sh. Then run python3 codegen.py OLD.obj NEW.obj. The compiler,
toolchain and target can affect the hashes.
