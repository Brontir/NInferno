# Replaying the grouped K8V4 measurements

Run python3 verify.py from this directory. It uses a temporary folder, checks all raw inputs and prints cells.csv.
For the original layout, extract runs.tgz to a fresh directory, copy kits/ alongside its contents,
and run python3 reproduce.py there. The instructions below refer to that extracted layout.
The original SHA256SUMS in the archive covers both the raw data and all six source kits.


The frozen baseline is d1fb79d5794354a6add65e5c34fb170f61522b75.
The same changed files and headers in this replay were checked against
280cc6def4c02469bb7ab1a3a7a26369eb8f0642 after #2451. No source under
test changed in that update. This packet contains the source kits and
all raw trials, including alternatives that did worse. No model weights
or service credentials are required.

## Offline verification

Use Python 3.10+ and sha256sum or an equivalent implementation.

```sh
sha256sum --quiet -c SHA256SUMS
python3 reproduce.py
```

reproduce.py checks all inner and outer digests, the exact arm identifiers,
expected dimensions, number and order-independent identity of samples,
kernel checks and sentinels. It rebuilds the two CSV tables and the
Markdown summary from the raw rows and checks byte equality. The CSV
files contain a row per work item and arm in screens.csv and a row per
work item with four arms side by side in cells.csv. The per-trial samples
are under samples/<phase>/<device> with the CUDA compiler output and checks.

## GPU replay

Use Linux with a suitable NVIDIA toolkit, CUDA-capable host compiler
and one GPU. Choose sm=86, 89 or 120a. CUDA 13.4.59 was used for local
compile and instruction checks. See each test.log for its actual target
and available compiler information. All releases here use -rdc=false.
The first two production holdouts use the same source kit.

```sh
mkdir confirm
tar -xzf kits/confirm.tgz -C confirm
cd confirm
sm=86
KIT_PART=1 bash run.sh "$sm" 8 95717 >run.csv 2>test.log
KIT_PART=2 bash run.sh "$sm" 8 95717 >other.csv 2>other.log
cd ..
```

The two runs differ only in shapes. To test the additional cases, use
a fresh directory for served.tgz, then bash run.sh "$sm" 8 97729.
To redo each initial screen, extract its archive into a fresh directory
and use the seed and sample count from the table.

| Phase | Archive | Samples | Seed | Workload |
|---|---|---:|---:|---|
| pilot | pilot.tgz | 9 | 92117 | E2M1 widening |
| split | split.tgz | 7 | 93149 | One or two score workers, eight or sixteen total warps |
| wave | wave.tgz | 10 | 94777 | Two or four score workers per tile |
| append | append.tgz | 8 | 93631 | Fused value encoding and plane assignment |
| confirm | confirm.tgz | 8 | 95717 | H16 KV2, T1, 2, 3, 4 and 8, including T4 batch four |
| other | confirm.tgz | 8 | 95717 | H24 KV4, H8 KV2 and H16 KV4, batches one and four |
| native | confirm.tgz | 8 | 95717 | Part 1 with CUDA 13.4.59 on SM86 |
| served | served.tgz | 8 | 97729 | Fixed 32768 envelope, B8 H16 KV2 and B4 H24 KV4 |

Each source kit includes prediction.md, written before its measurements.
Run each as bash run.sh "$sm" samples seed. Timers use CUDA events around
a graph containing multiple grouped kernel calls. A launch immediately
before each timed graph warms that arm. The graph reuses the same cache.
There is no explicit eviction, so short cases can measure hot data. The
final merge is executed in correctness checks only. The timings are
per kernel call and exclude tokenization, projections, routing, graph
construction, host dispatch and model serving.

## Controls

- pilot compares stock A against a two-PRMT magnitude lookup B and crossed
  E2M1 pairs C. The table alone failed the adoption threshold. No new
  V read codec ships. All 65,536 low words and their high complements
  are compared for every scale byte.
- split has A stock, B lookup only, C two producers, D both, E stock
  at 16 warps, F two producers at 16 warps, G F plus lookup. Keeping
  one producer per tile and increasing warps alone lost on Ampere.
- wave compares A stock, B two producers, C B plus lookup, D four
  producers, E D plus lookup. Producer count determines how a 64-key
  tile is divided, never the dot order. The 32-key T1 tile is retained.
  In both screens the Ada losses are why native FP8 keeps its score route.
- append uses A prior, B the standalone V writer, C the standalone K+V
  routine in one warp, D a K and a V warp per token in the same CTA.
  This changes the fused attention call, distinct from the separate
  CTA rows of standalone append in W3S35.
- confirm, other, native and served each have A unmodified prior body with renamed
  symbols, B new append alone, C new score schedule alone, D both. Native
  FP8 and other unselected shapes have identical score policies for A/C
  and B/D. Counting D against B on these shapes compares the policy
  to itself. No arm uses the pilot's E2M1 lookup. The launch in main.cu
  invokes the real selected schedule directly. It does not call the
  full engine or replay a served trace.

## Validation and scope

Inputs are generated BF16 Q, K, V, finite cache rows and shuffled pages,
using D256 geometry of the available grouped routes. Every candidate
is compared with A for all BF16 outputs and guards, float partials,
maxima, sums, scratch guards and all four mutable cache planes. The
holdout adds reverse table rows, padded and empty rows and extreme
V input bytes including zeros, subnormals, infinities and NaNs. The
standalone and earlier value writers are also compared on 2,097,152
groups per append and holdout binary, including all positive E4M3 scale
codes at FP4 midpoints and neighbors, signed zeros and random FP32 bits.

A trial time per arm is the geometric mean of its forward and reverse
measurements. The before/after times in cells.csv are medians, ratios are
medians of paired per-trial ratios, and group ratios are geometric means
of the cell ratios. Thus a rounded time quotient can differ from a ratio.
The save_us column is the median paired difference. The min_trial field
is the lowest single-trial D throughput relative to A, separate from a
cell median. A speed ratio above 1 is faster. Filters for summary rows
are explicit. Every cell, including losses, is in the two CSV files.

The append and score changes are sequential parts of one grouped kernel.
The fast K8V4 route uses fused append for T1–8 without side places.
The score change only applies when FP8 MMA is emulated on SM8x before
SM89, for at most two 16-row tiles. Invariant attention, parallel queries,
side places, cached-only calls, prompt and tiled attention keep their
launch schedules. Qwen3.6 MTP uses the H16/KV2 geometry. The actual
cache format must be K8V4. The Qwen4 QSA route does not use this kernel.

The folder named served contains a synthetic replay of call geometries.
The short_chat_20req rows with kv_chosen=k8v4 in the repository's
docs/performance/data/bench.jsonl motivated a separate check of H16/KV2
at B8 and H24/KV4 at B4 with a fixed 32768 envelope. These data do not
establish which calls are common across all deployments. The
observed.csv file lists those reference choices. Verify the records
against the pinned source with the command below. This packet contains
only kernel measurements.

```sh
python3 reach.py /path/to/clean/checkout
```

## Independent instruction checks

Run the following from the packet root after the confirm extraction above,
with a clean baseline checkout at the path given. audit.py compares the
entire standalone append translation unit's instruction words before and
after moving the shared helper. fullunit.py rebuilds the grouped translation
unit and compares cache-only kernel text sections for SM86. Both scripts
use the sources under confirm/ as the candidate overlay. Fullunit leaves
the two cubins in the current folder for inspection.

```sh
python3 audit.py /path/to/clean/checkout 86 89 120a
python3 fullunit.py /path/to/clean/checkout 86
```
