# Replaying the Qwen4 QSA score experiment

The candidate is the complete timed CUDA translation unit before the final build restriction. The draft uses its short path on the sm_120 build alone. Other builds keep the stock route. Their unrestricted measurements remain in this packet, including the regressions that motivated the restriction. The timed baseline comes from 3489c3c434a427e42ebf7612daf90ad2152ae862. This is a kernel microbenchmark with synthetic BF16 paged keys and FP32 queries in the production layout. It makes no claim about model throughput. The timings exclude top-512 selection. The checks include it.

## Reproduce the final run

Use Linux with a matching CUDA toolkit, a host C++20 compiler and one GPU. Measurements used nvcc 12.8.93. Substitute 86 for Ampere or 89 for Ada in the command. From the evidence directory run

~~~sh
python3 verify.py >cells.csv
python3 price.py >price.csv
python3 source_check.py /path/to/checkout-of-draft
python3 compare.py /path/to/checkout-of-draft kits/strict.tgz 86 89 120a
mkdir replay
tar -xzf kits/strict.tgz -C replay
cd replay
bash run.sh 120a 11 17837 >run.csv 2>test.log
tail -n 5 test.log
python3 ../sass_check.py ./qsa
~~~

Each kit checks its input file hashes. The compiler, graph capture and benchmark must all succeed. The optional source check needs a checkout containing the baseline commit. It verifies the baseline extraction, resolves the three new performance gates on the measured build and checks the resulting candidate source and timed dispatch for both final kits. The separate compare.py builds the actual index translation unit alone and checks the instruction encodings of every emitted score kernel against the stock source on sm_86 and sm_89 and against the timed source on sm_120a. Pass a subset of architectures if necessary. This check needs a toolkit supporting those targets, nvcc and cuobjdump, but no GPU. The optional disassembly script prints score-kernel instructions and compares the machine words of the two wide controls. It requires cuobjdump. No model files are needed.

For a new board, copy its two output files to a directory named samples/strict/BOARD and rerun verify.py. The independent machine repeat uses the same strict kit and seed in samples/repeat. Device names in the samples label measurements only.

## Reading the numbers

Each timing is microseconds per score launch. One CUDA event pair surrounds a graph with 2 to 64 score nodes. The 192 MiB BF16 bank supplies disjoint page ranges to successive nodes, except for the explicit warm controls. Small rotating working sets can still fit L2. A random table permutes the pages and sequence slots. The public checks include rows of unequal valid length, offsets, partial pages and zero-query ties. There are no transfer, allocation or CPU reference costs in the timed graph.

For every shape and trial we shuffle the arms, run them forward and backward, then average the two times for each arm. The first screen instead uses alternating ABBA and BAAB per variant. We take the fastest control average within each trial, then the median of the paired speedups over trials. The summary on stderr gives the geometric mean across equally weighted shapes, minima, losses and the number at or above 1.05. Time columns are geometric means of per-shape medians. Their quotient need not equal the paired speedup. The complete per-shape medians for every arm are on stdout.

The acceptance groups use 78 rotating cells for 1–2 rows and 234 for 3–8. Each spans batch 1, 3 and 4 and 13 key counts from 2,052 to 262,144. The 32 same-pool and 18 wide controls are separate. A wide control runs the old R=16 route twice and measures run-to-run noise, even where an alternate forced tile is faster.

The final F arm uses the exact production dispatch. A, B and C force original R=2, 8 and 16. D and E additionally instantiate old R=4 and 6 for a more demanding control. They are absent from production. The best-ABC and best-extended ratios keep every forced control, even ones that differ in last-place FP32 rounding on Blackwell. For correctness the reference is the original dispatched tile. The implementation preserves that tile's score bytes. It does not repair the original R=2 versus R=8 cross-width discrepancy.

The strict kit compares all score-buffer bytes including masked suffixes, plus sentinels. It launches the public selection API through a CUDA graph and checks every output word against a stable CPU top-512 selection on scores from the old dispatched tile, including the unfinished pool. In addition it checks sampled dots against independent FP64 accumulation of the BF16 products. The fixture uses caller-owned storage, CUDA device properties, the production Tensor and DType implementations, and a throwing stub for unused arena allocation. It does not exercise the server.

## Pricing a target verification pass

The main matrix uses full rows with a null validity vector in timed cases. The public checks include a non-null vector. The valid kit specifically times a target verification layout with non-null valid-column counts, full rows, and distinct keys and queries for ten score launches per CUDA graph. The final score buffer is reused. Every graph fills the selected key envelope. Run the same replay commands with kits/valid.tgz and bash run.sh 120a 21 22783. The price script reports medians of the paired differences times ten, both against the old dispatch and against all five controls. It includes every T=3/4 case from the primary, repeat and dedicated verification matrices.

These are isolated additive savings for the ten trunk attention layers in Qwen4-35B-A3B. MTP is excluded. No multiplier for the number of sequences is applied. Graphs with padded envelopes, ragged validity and other operations interleaved may differ. The figure of 21 microseconds corresponds to a hypothetical 7 ms round. Model residency, transfer and end-to-end generation were not tested.

## Earlier experiments and failures

| Kit | Samples | Seed | Arm key |
| --- | ---: | ---: | --- |
| pilot | 7 | 37771 | Each B–I paired with stock dispatch. B single stage, C/D/E page owner at 64/32/16 pools, F/I register keys, G/H register queries and keys. |
| next | 9 | 40653 | A–C shipped tiles. D page owner, E L2-only keys, F–J query vector and page-tail alternatives, K/L 128 pools. |
| diag | 9 | 40653 | A–E stock 2/8/16/4/6, F–I page owner 2/4/6/8. Cross-tile and same-tile diagnostics. |
| synced | 9 | 40653 | Same screen after adding an explicit synchronization after the pageable uploads. |
| freeze | 11 | 14431 | A–E as in diag, F proposed policy with explicit split contraction. Visible scores compared. |
| strict | 11 | 17837 | F retains the entire old score footprint. The first 72 ragged cases plus 64 added checks are outside timings. |

The next experiment stopped on the 5060 Ti before timing. The header-only CSV and failure log are included. The following diagnostic isolated a difference between two existing tile contractions and found no changes between same-size old and new tiles. Older pilot, next and diag screens had no explicit synchronization between setup on the default stream and the nonblocking test stream. Only the synchronized, full-workspace strict runs determine acceptance. The forecast documents inside each kit predate that phase's measurements.
