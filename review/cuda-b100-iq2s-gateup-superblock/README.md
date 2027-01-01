Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

## IQ2_S fragment GateUp in wide prompts

Use the paired-index decoder already present for IQ2_S. A nonempty
32-column tile reads its last valid activation for unused columns
and still guards the corresponding stores. This removes per-load
null predicates inside the K loop. Unroll the two consecutive K128
visits of each K256 superblock.

### Scope and exactness

* Only the joined IQ2_S fragment GateUp specialization in
  'launch_iq_prompt_up' opts in. Keep decisions 384 and 444's
  schedules, job splitting, eligibility and original launch guard.
  Half, Down, IQ3, relocated banks, streaming and W4A8 keep their paths.
* A zero-count CTA exits before the replicated index is computed.
  Every other column uses a valid token in the current job. Matrix
  products never mix columns. The activation pointer for a real
  slot is non-null, and the original stores still require c < count.
  All HMMA inputs, scale products, FP32 updates and output rounding
  for live columns keep their order and representation.
* Decision 384 reports the IQ2_S tile on 36/40 trunk layers of
  Qwen3.6 35B-A3B UD-IQ3_XXS and 29 % of one prior RTX 5090 prompt.
  Decision 444 also lists nine IQ2_S layers in Inkling 2 Mini.
  With eight experts selected out of 256, the light-weight RMMA
  width policy uses 32 slots for 385–1,024 tokens and 64 above
  1,024 when that wide plan is selected. There is no model or
  device-name condition.

### Measured kernel times

Compared to 1bf0bcb3b with real GGUF weight banks and generated
activations and routing. Raw tensors are pinned by revision and
SHA-256. These are isolated GPU graph launches. Times in µs use
4,096 tokens with skewed jobs. Width columns give geometric means
across the recorded shapes and routing patterns. Minimum is across
both widths.

| Bank | GPU | Stock → proposed µs | Ratio | 32 slots | 64 slots | Minimum |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.6 | RTX 3070 | 5,328.9 → 4,940.3 | 1.078× | 1.063× | 1.074× | 1.058× |
| Qwen3.6 | RTX 3090 | 4,730.4 → 4,399.1 | 1.077× | 1.058× | 1.073× | 1.046× |
| Qwen3.6 | RTX 4080S | 2,237.4 → 2,072.6 | 1.080× | 1.064× | 1.076× | 1.058× |
| Qwen3.6 | RTX 5080 | 1,777.8 → 1,692.8 | 1.050× | 1.044× | 1.053× | 1.042× |
| Gemma 4 | RTX 3090 | 5,773.3 → 5,374.0 | 1.074× | 1.059× | 1.072× | 1.056× |
| Gemma 4 | RTX 4080S | 3,938.2 → 3,683.3 | 1.069× | 1.054× | 1.070× | 1.050× |
| Gemma 4 | RTX 5080 | 3,007.6 → 2,895.2 | 1.037× | 1.041× | 1.043× | 1.032× |
| Inkling 2 | RTX 3090 | 7,958.0 → 7,353.9 | 1.082× | 1.066× | 1.080× | 1.062× |
| Inkling 2 | RTX 4080S | 5,431.8 → 5,024.8 | 1.081× | 1.063× | 1.080× | 1.059× |
| Inkling 2 | RTX 5080 | 4,150.3 → 3,923.9 | 1.058× | 1.047× | 1.054× | 1.046× |

* Real banks, all widths combined, 92/108 ≥1.05×, 0 below parity, minimum 1.0317×.
* Real banks with 64 slots, 76/84 ≥1.05×, 0 below parity, minimum 1.0317×.
* Generated transfer shapes K512–4096, 27/36 ≥1.05×, 0 below parity, minimum 1.0396×.
* Projecting the observed T4096 skewed Qwen call gap over 36
  affected layers would save about 11.9 ms on 3090, 5.9 ms on
  4080 SUPER and 3.1 ms on 5080. Actual savings depend on routing,
  cache residency and layer timing. No end-to-end speed is claimed.

### Counterexamples and cost

* In the direct comparisons a half-pair factor conversion (J)
  reached about 1.084–1.089× on the Ampere/Ada Qwen banks, but
  1.034× on RTX 5080. The proposed common version (P) keeps the
  standard scale math. The nullable two-visit alternative (R) was
  close or slightly faster on some boards. It spilled 40/72 B on
  Ada and 40/88 B on SM120a, compared to P at 8/8 and 36/80 B
  respectively. The original had zero. Local instruction text
  grows for the two changed kernels. Review this tradeoff in
  served workloads before merging.
* The 3090 balanced T4096 samples showed a large time drift,
  from about 2.4 to 5.7 ms. All five paired blocks favored P,
  median 1.082×. That cell is retained, and the independent 3070
  used a new seed.
* Each timing uses five alternating ABBA/BAAB quartets. The
  estimators for the two times and the paired ratio are separate
  medians. The archive retains all arms, including slower ones.

### Checks

Every timed arm checks full BF16 output bytes and guard regions
against the previous kernel. The replay includes sampled scalar
dot products, invalid dispatches, half launches, partial tiles,
interleaved rows with bias and PDL dependency checks on SM120a.
The updated 'ninferno_moe_frag_test' adds one real column in each
successive group of eight. The publisher also ran the linked test
on RTX 4070 Ti and it passed. In focused disassembly builds, all ten
unaffected i-quant prompt specializations had byte-identical
machine instructions on SM86, SM89 and SM120a. See the attached
archive for checksums and commands.


## Reproduce the measurements

Run 'python3 -B verify.py' in the extracted archive to validate
SHA-256 hashes, tested cases, checks, exact comparisons and outcome
tables. See cells.csv for all medians, results.md for the grouped
stats, samples/ for per-quartet times and compiler output. To apply
the code, tests and proposal note, use 'git apply --check full.patch'
followed by 'git apply full.patch' at base 1bf0bcb3b. The final patch
changes only comments and clang-format spacing from the tested code.

The pilot and slot screen use generated IQ2_S blocks. The price
kit fetches public tensor ranges only when missing, and verifies
every whole tensor. No weights are distributed. Section 1 uses
Qwen3.6 35B-A3B UD-IQ3_XXS block 16 SwiGLU. Section 2 adds Gemma 4
26B-A4B-it UD-IQ3_XXS block 13 GeGLU and Inkling 2 Mini UD-IQ3_XXS
block 12 Situ. Section 3 sweeps generated transfer banks. All
launches use generated activations and top-eight expert job plans.
We reused the IQ2 prompt fixture, range readers and manifests
from the work behind decision 384.

~~~sh
arch=89
for case in pilot slots price audit
do
  mkdir "$case"
  tar xzf "kits/$case.tgz" -C "$case"
done
(cd pilot && bash run.sh "$arch" 5 38167 >run.csv 2>test.log)
(cd slots && bash run.sh "$arch" 5 38173 >run.csv 2>test.log)
(cd price && SECTION=1 bash run.sh "$arch" 5 38183 >run.csv 2>test.log)
(cd price && SECTION=2 bash run.sh "$arch" 5 38183 >mixed.csv 2>mixed.log)
(cd price && SECTION=3 bash run.sh "$arch" 5 38183 >bounds.csv 2>bounds.log)
(cd audit && python3 -B audit.py "$arch" >isa.csv)
~~~

For the extra 3070 run, use seed 38191 for Section 1. Kernel builds
use CUDA 12.8.93 with RDC on SM86/89, CUDA 13.4.59 whole-program
compilation on SM120a, and the 120a arch flag in the latter case.
The offline machine-code comparison used the matching Windows
toolkits and extracts each target's instruction encodings from
the corresponding CUDA objects. The audit uses focused launcher
translation units, not an entire linked binary. The linked CMake
test result on 4070 Ti was reported by the publisher outside this
archive.

The reference in all timing runs is the original Signs decoder
and kernel. The wider screening arms B through G in the pilot
compare Pairs, shared factors, exponent reconstruction, direct
factors, shared signs and signs plus factors. The slot screen
uses B and C as controls, H and I for valid slots, J and K for
paired factor construction with and without filling, L and M for
two-CTA launch bounds, and N and O for two visits. The final P is
N through the production launcher. In price, Q, R and S unroll J,
B and K respectively. Price P versus stock includes the actual
launcher acceptance check, while the other timed controls use the
same grid via direct template launches. See the frozen notes in
proposal.md, sproposal.md and qproposal.md.
