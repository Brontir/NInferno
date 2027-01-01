# Full attention on pages of 64 keys

The baseline is 67c01e1615794364271e4882c80ebf664e36d1f8. These kits measure individual gpt-oss attention calls with sinks and two other supported head ratios. The data are generated. No model or private files are needed.

## Offline replay

Use Python 3.10 or later with its standard library.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py >replay.csv
cmp cells.csv replay.csv
python3 -B summary.py >replay.md
cmp results.md replay.md
```

The replay checks kit hashes, the shared stock header, case coordinates, byte-match logs, cycle order, toolchain markers, control coverage, timing samples and machine-code comparisons. The recorded verification does not rerun CUDA. See results.md for the primary and held-out comparisons. The repeated 3090 remains separate to avoid giving it twice the weight. cells.csv also includes the unchanged chain and launches forced outside AUTO.

## Repeating on a GPU

Linux runs used CUDA 12.8.93 with RDC on sm_75, sm_86 and sm_89 and CUDA 13.4.59 without RDC on sm_120a. See run.sh and the exact invocations in runs.json as kit, board, cycles, seed and CUDA version. Each directory is self-contained after extraction. The optional Blackwell wrapper installs pinned public CUDA tools in the test directory.

```sh
mkdir work
tar -xzf kits/fixed.tgz -C work
bash work/run.sh 89 6 592601 >work/run.csv 2>work/test.log
cp cuda134/{new.sh,pins.json,setup.py} work/
(cd work && bash new.sh 120a 6 592601 >other.csv 2>other.log)
mkdir trial
tar -xzf kits/hold.tgz -C trial
bash trial/run.sh 75 6 592657 >trial/run.csv 2>trial/test.log
```

Use fixed also for repeat. The hold archive adds 75 to the list of accepted architectures in run.sh. Its CUDA sources are identical to fixed. In a Windows developer shell with the indicated nvcc on PATH, use a checkout containing the production change to compare its code sections with the fixed and applicable slab variants. The first command uses 12.8.93, the second 13.4.59. See windows.csv for 30 candidate comparisons and 27 comparisons with the pilot versions. They instantiate the live header with the same template parameters as the full-sum kernels. No GPU is required for these checks.

```sh
python -B words.py /path/to/checkout 75 86 89 >words12.csv
python -B words.py /path/to/checkout 120a >words13.csv
```

## Dispatch and measurement

The dense target in src/models/dense/target.cu passes per-head sink values. See gemma4/gemma4_attention.cpp, gemma4/launch.cu and gemma4/fp16_prompt.h under src/ops/softmax_attention. D64 full layers with sinks take the tall FP16-sum route when invariant routes are off. This does not change the route selected by --activations exact. It also leaves 128-key sliding layers alone. G8 is 64 query heads to eight KV heads. G4 and G16 are coverage at 32/8 and 64/4.

The binding forbids separate current-call storage and requires all visible keys to fit for full layers. Each tall tile starts at a multiple of 64, so it only needs one address. Its 256 rows cover 64, 32 or 16 absolute query positions. A complete block sits in one page, so all live queries see the preceding complete pages. The first and last partial query blocks and the last page still use per-element visibility tests. The plain BF16 variant keeps the original visibility vote. The persistent one-byte variant is unchanged.

The harness exercises the production cache writers and attention kernels directly. BF16 query, K and V inputs and per-head sinks are generated. The one-byte codec stores scaled INT8 on SM75/86 and E4M3FN on SM89/120a, as defined in fp8_row.cuh. The initial hypothesis about software widening E4M3 on SM86 was wrong. Mask flags are 1 for shuffled pages, 2 for a separate current call, 4 for block attention, 8 for three duplicated padding positions and 32 for BF16 storage. Cases with separate storage in the earliest pilots and block masks on D64 are kernel stress checks outside the serving contract. No such input contributes a timing. The final harness checks 36 additional coordinates per card including ragged starts and ends. It compares all BF16 outputs against the original 128-row kernel, checks finiteness and verifies untouched guard words.

CUDA events surround one graph replay after a warmup. The chain includes ticket clearing. Cache writes and allocation are outside the timer. Each cycle averages two samples for each arm, a shuffled order and the reverse. The baseline uses the eligible control with the lowest median. Ratios use the paired data per cycle. The greedy alternative takes the fastest stock arm separately in every cycle. Rows with selected equal to 1 use the AUTO schedule inferred from the stock tall_call formula, the observed SM count, default options and sufficient chain scratch where built. Only changed equal to 1 contributes to the primary summary. No forced launch changes dispatch. Sample totals give each coordinate one call, with no workload forecast.

## Trial history

1. test divided one-byte widening across more lanes by splitting planes and vector widths. Both attempts lost time.
2. peak kept half score pairs packed longer. Neither variant cleared the threshold.
3. slab separated page addressing from removing redundant mask votes. The plain BF16 kernel preferred addressing alone. Plain byte and chained BF16 preferred both. Chained byte regressed, so it retains the stock path.
4. proof was an intermediate implementation with a residual branch in row_at. It failed to reproduce the pilot improvement.
5. fixed matches the winning instructions, including an explicit row_at return. repeat and hold test the same resulting source. Every raw run, including the rejected alternatives, remains available.

Only the affected full-attention call was measured. Projections, the sliding layers, KV writes and other model work are outside these numbers.
