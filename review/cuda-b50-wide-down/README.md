# Wide W4A8 Down on Qwen4 expert banks

The paired epilogue keeps one lane's two adjacent results together. In
a whole 64 by 64 output tile it replaces 32 BF16 writes per thread
with 16 aligned pairs. It reads a row bias once per row instead of once
per m position. The new path preserves each dot product and the order
of its floating point operations. The timing scope is one grouped
Down call on a GPU with resident weights. The test does not measure
an entire layer, conversion time or model throughput.

[Summary of all tested formats and devices](summary.md) and
[per-arm measurements](cells.csv) include the initial Q4_K screen
and the subsequent comparison that changed the prefetch policy.

## Verify the saved results

Python 3.10 or later suffices. These commands do not fetch weights.

~~~sh
python3 verify.py --check
python3 verify.py > regenerated.csv
cmp cells.csv regenerated.csv
python3 summary.py > regenerated.md
cmp summary.md regenerated.md
~~~

The verifier checks each archive's file hashes, the raw tensor
digests recorded in each log, device and compiler, sample counts,
the complete case matrix, finite positive timings, and zero output
mismatches. Raw files are in `samples/<kit>/<gpu>/`. The 3,100
arm rows include controls. The main table uses 260 device, codec,
length and routing combinations. The repeated Q4_K experiment
replaces its first screen there. Both runs remain in the data.

## Reproduce the GPU run

The three source archives in `kits/` contain no weights. Each one
fetches only the pinned public tensor ranges over HTTPS and verifies
every chunk and the whole digest. Run each kit in its own empty
directory with Linux, CUDA 12.8.93, Python 3 and an appropriate host
C++ compiler. Use 86 for a 3090, 89 for a 4080 SUPER or 4090, and
120a for the 5070 Ti or 5080. To repeat the Ada runs, for example,

~~~sh
set -eu
for kit in wide iq4xs q4proof
do
    mkdir "$kit"
    tar -xzf "kits/$kit.tgz" -C "$kit"
    samples=7
    seed=17283
    if [ "$kit" = q4proof ]
    then
        samples=9
        seed=62073
    fi
    (cd "$kit" && bash run.sh 89 "$samples" "$seed" >run.csv 2>test.log)
done
~~~

The weights are from Qwen4 35B-A3B UD-IQ3_XXS, revision
`e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`. To check all 40
trunk layers without loading their data, use `python3 audit.py PATH`
with the first GGUF shard or its first 11,006,560 bytes. Alternatively
`python3 audit.py --public` reads that prefix from the pinned public
shard. The first shard's tensor table covers all the Down banks.

| fmt | Down format | Source layer | Trunk layers of this type |
|---:|---|---:|---|
| 0 | IQ3_S | 32 | 0–7, 32–39 |
| 1 | Q4_K in fragment order | 16 | 16–23 |
| 2 | Q4_K in published order | 16 | the same eight |
| 3 | IQ4_XS | 8 | 8–15, 24–31 |

The additional prediction layer 40 is excluded from trunk counts.
The table reports static coverage. Each format uses a single measured
weight bank. It does not imply a trace of 40 calls. The test constructs
fragment order for Q4_K by transposing each 64-byte half of the 128
code bytes in groups of four words. The other Q4_K case uses the
same underlying weights in their published order. Activations and
top-eight assignments are generated. Both layouts use the production
activation quantizer. The oracle independently reads the original
GGUF blocks and samples rows from both ends of jobs. All compared
outputs must agree with A byte for byte, including positions outside
the oracle sample. Different initial fills and boundary sentinels
check writes. The short correctness-only grids include FP32 and BF16
bias, while timings use no bias.

## Reach and competing schedules

With 256 experts and eight assignments per token, mean slots are
T / 32. For this shape, `wide_columns` in `src/ops/moe/moe.cpp`
returns 64 only above 32 slots, starting at T=1025. This assumes
the model's policy admits the grouped W4A8 Down stage and the
device can fit two full shared allocations. The paired launch also
requires whole output tiles, unit expert row step, a four-byte aligned
base, even output stride, a build from SM80 and a direct weight bank.
The tests deliberately force the 64-slot kernel for the small
correctness-only cases. Deployment preserves the existing planner.

| Arm | Operation |
|---|---|
| A | Production 64-slot Down kernel from 1283a480a |
| E | Same 64-slot decoder and prefetch distance, with paired stores |
| B | A with the opposite weight prefetch distance |
| F | B with paired stores, in the second Q4_K test |
| W, V | Native 32-slot grids, unrestricted or requesting two CTAs |
| P, Q, R | Native 16-slot grids, unrestricted or requesting four or three CTAs |

Each width repacks each expert into jobs of that width and launches
with its own `max_jobs` bound. These are separate job grids. The
`jobs64` column always describes the 64-slot assignments so the
same batch can be matched between arms. W and P restore the default
shared-memory carveout before launch, so V, Q and R cannot leave a
smaller allocation behind. This was fixed before the
first GPU timing. All 15 runs use the archived versions.

At 64 slots the existing flavor selects either mid-tile or late
decode. Only the Q4_K layouts fetch multiple blocks per read.
Their standard double lookahead together with late decode spills
on the measured builds. In the fragment test on SM89, E had
36 bytes of spill stores and 64 bytes of spill loads per thread.
F reduced those to 8 and 16 bytes. The paired launch keeps
double lookahead for mid-tile decode and uses single lookahead
for late decode. The same choice applies at all measured lengths.
The summary uses F on the late-decode builds (86 and 89), E on
the mid-tile build (120a), and E for both codebooks. No GPU name
or model is part of production dispatch. The first screen informed
this decision. The second Q4_K run reused these GPU families with
a new seed, so it is not an independent hardware holdout.

## Reading the numbers

Each recorded sample contains two A events and two events for the
other arm in ABBA or BAAB order. The ratio is the median of
`(a1 + a2) / (b1 + b2)` within each cell. The summary gives geometric
means of these ratios and, separately, of the median times. The
strongest control uses the largest normalized ratio among A, B,
W, V, P, Q and R for that same cell. The comparison to the other
paired alternative is separate in the Q4_K control table. Skew 0
samples experts uniformly. Skew 1 samples half the draws from the
first 64 experts and half from the whole bank. Skew 2 is balanced.

Every one of 260 real-weight cells of the chosen variants cleared
1.05 against the shipped 64-slot launch. Against the strongest
control 223 cleared 1.05 and 24 lost, all to W or V below T=2048.
At T=1025 the 32-slot controls won 15 of 20 comparisons. At T=2048
or above all 160 cleared 1.05. The planner threshold was not retuned.
Generated Q4_K tests at adjacent K include thinner gains at K=1536.

Timing variability is visible in the repeated A measurements.
The A drift column counts cells whose largest A median across
arms exceeded the smallest by more than 10%. This occurred in
37 of 52 final cells on the 3090 and five on the 4080 SUPER.
The maximum ratio across A medians was 1.316. Within a single
paired sample the largest A difference for the selected arms was
1.187. No clocks were locked or sampled here and no event was
discarded. Compare paired ratios within one run. Absolute numbers
across machines do not estimate relative GPU capability.

## What was compiled

The archives contain the stock decoders and the proposed paired
body. E launches `moe_w4a8_launch_tile` through a wrapper derived
from the same decoder, adding the pair tag. F directly instantiates
the same body with the other prefetch flag, the production launch
dimensions and the unchanged shared-memory request. A in the kits
is the original untagged instantiation. The final header checks
the tag with a dependent variable template so other shared-body
wrappers can use concrete codecs. The launches in the kits bypass
the model planner. Guard rejection cases exercise the same predicates.

To compare production code with those fixtures on a host with
`nvcc` and `cuobjdump`, provide clean checkouts of commit 1283a480a
and the proposed branch. The command compiles unlinked objects
and compares disassembled instructions without running the kernels.

~~~sh
python3 compile_sass.py /path/to/base /path/to/proposal 89
python3 compile_sass.py /path/to/base /path/to/proposal 120a
~~~

`sass89.csv` and `sass120a.csv` record the comparisons under Windows
CUDA 13.4.59 for the codebook, fragment and superblock translation
units. The flags match each kit's `build.sh` with compile-only mode
and the MSVC preprocessor switch. All original A, fallback A and
selected E or F instruction texts matched inside that toolchain.
Instruction hashes can differ across compiler versions. This check
does not establish that a linked build or CUDA 12.8.93 generated
the same text as CUDA 13.4.59.
