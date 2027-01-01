# Production R8 two-round replay

Download this directory and run python3 verify.py from the checkout.
The script restores the three-board audit and checksums in a temporary directory.
To inspect manually, unpack reports.tgz alongside the nine source archives in
a separate directory, then rename checksums.remote to files.sha256.
The wrapper in the checkout runs the same check in a temporary directory
without modifying this checkout. Its stdout is cells.csv.
The final kit is unified.tgz. The other kits include the discarded controls.
The summary below also covers the files restored by reports.tgz.


This is an isolated GateUp test with real weights and generated activation codes,
scales and top-eight assignments. It does not time inference, identify frequencies
in production or establish an end-to-end speedup. It preserves the fast path's
existing activation quantization. The A16 invariant route is outside its scope.

## What to read first

Use **unified.md** for the three-way comparison with the ordinary entry at
#2442, the paired entry at #2430, and the proposed launcher. **unified.csv**
also gives the controls and individual per-cell losses. Results in the other
tables belong to earlier screens. Mixing ratios across builds or seeds would
overstate the gains.

We started by attempting to overlap the second K round in direct IQ3_S,
then examined fragment-order IQ2_S and IQ3_XXS. **probe.md** records the
direct probe related to the rejected #2429. The 135 actual-bank cases include
a seven- and eight-CTA budget and four alternative load orders. The simplest
serial variant U reached just 1.007× versus the fastest control, with 59
losses. It is not part of this proposal. **frag.md** covers deferring the
permute D and gathering across lanes with one or two XOR patterns B and Q.
U, V, K and L repeat the choices with separate serial K packets. A is the
shipped entry on e7ff9926d, paired for IQ3_XXS and ordinary for IQ2_S.
P adds pairing for IQ2_S. The other arms use the architecture and width
rules of #2430. The independent byte-label check covers both gathers.

**confirm.md** records an unsuccessful attempt to reuse a single packet.
A paired IQ3_XXS spread run on 3090 lost 13% on average. Forcing eight CTAs
on top of the same approach cost substantially more. **cap.md** records
the promising seven- and eight-CTA launch bounds alone. These initial
screens under CUDA 12.8 used RDC, including on SM120. The first metadata
helper failed to compile under that version of nvcc. Its conditional
expression was replaced by an explicit compile-time branch before any
cap timings. The failed compile provided no timings.

**native.md** repeats the cap controls under full SM120a CUDA 13.4.59.
The native engine compiles mixtures as a whole program per translation
unit when NVFP4 is enabled, as set by ninferno_cuda_archive in
cmake/NInfernoTargets.cmake. On 5070 Ti and 5090 the prior IQ2_S kernel
already fit seven CTAs at 72 registers a thread. The cap saved only
2.3–2.6% on the 256-expert assignment pool and failed to clear 5% in
all 44 such IQ2_S cells. The earlier RDC gains should not be used for
a release decision. Scripts isolation.py and translation.py compare
the code of the capped research variant only.

**compact.md** separates the number of activation rows staged from the
number of sums in each of the two folds. X stages two rows, keeps both
four-slot reductions and issues the two complete K rounds serially. The
pilot on 5070 Ti and 5080 beat the faster prior on 132/132 IQ2_S cells,
106 at least 1.05×. The IQ3_XXS results had losses. Leave those alone.
**release.md** confirms X with the dynamic two-round launcher at NT8.
Despite the speedup over P the fixed variant W performed better across the
three boards. The release phase is a control for the final unified change.
**geometry.md** tests the extension through shorter calls and the value
of exposing the block counts to the compiler. One preliminary compile
wrote the shape into the argument before dispatch, which caused a 560-byte
local copy. Geometry keeps the argument read-only.

## Scope

- A is the ordinary IQ2_S fragment eight-slot R8 schedule from #2442
  at e114bd56f6fdef7ad8e03ede9ef2ccd31976c6ee. P on that format uses
  #2430 at e561bd5a7efbd38171ed4752e445e2f29cc27aa9. At these settings
  the two trees share the same kernel body. The latter selects the paired
  route at GateUp, schedule zero, five to eight planned slots and 32 lanes,
  with enough shared space for its table and activation staging. The cap,
  release and unified source diffs are relative to the latter tree.
- The model packs gate and up together on matching banks. Fast A8 decode
  uses the R8 entry where gate_up_r8_rule admits it and an earlier authority
  has not chosen another route. For K=2048, 256 experts, eight picks and
  the default R8 mean slot limit of 2.5, the heuristic admits widths up
  to T=80. The plan's eight slots and min(T,job_columns) select an NT8
  call only from T=5. A single stream verifying three or four tokens
  enters the ordinary four-slot job. The final patch can use its dedicated
  eight-slot kernel there while keeping the same job counts. Actual calls can differ because of the policy, tuning
  table, prefill profile, wide W4A8 route, relocation or offload.
- The proposed entry applies to SM120, direct complete row tiles only,
  K and activation leading dimension 2048, fragment layout and the
  128-thread four-warp GateUp from three slots. Other shapes keep the original dispatch.
  Physical eligibility does not guarantee every served round benefits.

## Workloads

All banks have K=2048, F=512, 256 experts, eight distinct experts per token.
Only specific weight tensors are downloaded by the scripts in each kit.
The compressed artifacts do not contain any checkpoint or compiler binaries.

| CSV format | Weight source | Layer |
|---|---|---|
| 0 | unsloth/Qwen4-35B-A3B-GGUF UD-IQ3_XXS, IQ3_XXS | 0 |
| 2 | same checkpoint, IQ3_S | 8 |
| 3 | unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_XS, IQ2_S | 24 |
| 4 | unsloth/Qwen3.6-35B-A3B-MTP-GGUF UD-IQ3_XXS, IQ2_S | 16 |

The Qwen4 revision is e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda.
The MTP revision is 5bc3e238d916f48a861bac2f8a1990a0e9b7e98d.
The input manifest gives the byte ranges, block type and SHA-256 per
tensor. The replay performs the packing to the paired fragment layout.

Each pool draws top-eight IDs from all 256, a subset of 48 or the
same eight experts. Jobs hold up to eight slots. Timings remap the
active experts to consecutive IDs, preserving the per-job counts and
token order. A CUDA graph rotates disjoint weight offsets until the bank
is exhausted, then reuses that graph. A wide case may fit only one
offset. This tests realistic tensor bytes but is not a guaranteed cold
cache benchmark. Do not assign production weights to these regimes.

For confirm and later, shuffle the arm order and time both forward and
reverse positions. Reverse that order for the next pair. Average the four
positions within a trial. Take the median of nine trials. The stronger
baseline is the median of each trial's faster A and P. The CSV also gives
median paired ratios, minimum and maximum single-trial ratios, and win
counts. Means across cells are geometric. The two early screens use
ABBA measurements of each arm against A and seven trials, so their CSV
files retain both the median times and paired-ratio controls.

All scheduled comparisons check complete BF16 output bytes against A,
with separate guards and differing fill patterns, before timing.
A CPU dot sample checks six positions per routed result with BF16
tolerance. The check pass includes nonconsecutive expert IDs, bias,
interleaved and concatenated rows and two activations. Confirm and later
exercise delayed device publication on PDL-capable devices. Timed graphs
use direct ready inputs. Additional uneven K and row controls are in
confirm, cap, native, compact, release and unified. A fallback equality check is
not evidence for the performance of a specialized kernel.

## Reproduce

Run the verifier with Python 3.10 or later. It checks all file digests,
the inner kit manifests, device logs, raw timings, trial ordering,
weight hashes and cell calculations. It reproduces CSVs and reports
without a network connection or GPU. The archive has a separate source
kit per phase and a samples directory with test.log and run.csv per GPU.

~~~sh
python3 verify.py
python3 record.py unified >check.csv
diff -u unified.csv check.csv
~~~

For a fresh Linux run use nvcc 13.4.59 with an SM120a GPU and internet
access to the named public tensors. The shell checks its inner manifest
before compiling. The scripts fetch and verify the data in place. If
replaying the other phases, always use a fresh extraction directory.

~~~sh
mkdir rerun
tar -xzf unified.tgz -C rerun
(cd rerun && bash run.sh 120a 9 90137 >run.csv 2>test.log)
~~~

| Kit | Compiler | Invocation after extraction |
|---|---|---|
| probe | 12.8.93 RDC | REAL=1 bash run.sh 120a 7 75379 |
| frag | 12.8.93 RDC | REAL=1 bash run.sh 120a 7 39703 |
| confirm | 12.8.93 RDC | bash run.sh 120a 9 23801 |
| cap | 12.8.93 RDC | bash run.sh 120a 9 42013 |
| native | 13.4.59 whole program | bash run.sh 120a 9 57839 |
| compact | 13.4.59 whole program | bash run.sh 120a 9 68329 |
| geometry | 13.4.59 whole program | bash run.sh 120a 9 81047 |
| release | 13.4.59 whole program | bash run.sh 120a 9 97643 |
| unified | 13.4.59 whole program | bash run.sh 120a 9 90137 |

For the first three kits substitute 86 or 89 for 120a when replaying
those device samples. The timing scripts print CSV to stdout and logs
to stderr. Timings vary with clocks and allocation. For a compiler-only
recheck, use git, nvcc and cuobjdump in a developer shell. The full audit
needs a local checkout with the two commits listed above.

~~~sh
python3 isolation_unified.py
python3 audit.py /path/to/checkout
~~~

A 5060 Ti compact run stopped at compiler setup and produced no valid
measurements. One 5070 Ti host did not start for the last phase. The first local build of unified linked against a missing
benchmark helper for the ordinary host path. Its namespace was corrected
before the recorded replays. The check compares a normal SM120a board's
BF16-capable stage-grid choice. It does not substitute a different kernel.

The full audit compares the two controls and final release branch
against the two complete production units. It compares all 229 prior
IQ2 entries from #2430 with those in the changed unit. One 29,056-byte
entry was added. The targeted isolation check covers four previous
eight-slot direct and relocated symbols for each of 86, 89 and 120a.

The included compiler logs used MSVC and CUDA 13.4.59 locally. They
are distinct from the Linux runtime measurements. The focused layer
test can also be run after applying the combined source and test patch
on #2430 using the repository test target.

~~~sh
NINFERNO_TEST_MOE_CASE='IQ2 two-scale gate pair' ./moe_test --part layers
~~~
