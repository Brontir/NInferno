# Replaying the BF16 DSA index scorer

The baseline is 19b8d718758e6b55b1252c43a250812dfc2e700d. These self-contained extracts run with generated BF16 queries, weights and index keys. The scorer, split decisions, top-k kernels and scratch tiling follow dsa_select. The experiments cover the Mistral 5 NemoChonk shape with four heads, plus eight-head coverage. No model or private files are needed.

## Offline validation

Use Python 3.10 or later with its standard library.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py >replay.csv
cmp cells.csv replay.csv
python3 -B summary.py >replay.md
cmp results.md replay.md
```

The replay validates hashes, the shared stock source, case coverage, exact byte-check logs and paired timing order. It recalculates launch coverage and timing cells without CUDA. A gain of 100 times the median before/after ratio minus 100 can differ slightly from the ratio of published medians. See results.md for the primary and repeat comparisons including all losses. The repeat on another 3090 remains separate.

## GPU runs

Linux runs used CUDA 12.8.93 with RDC on sm_86 and sm_89 and CUDA 13.4.59 with RDC off on sm_120a. Each runs.json entry records the kit, GPU, cycle count, seed and CUDA version. Use proof also for repeat. The optional Blackwell wrapper installs the pinned public toolchain in the test directory.

```sh
mkdir work
tar -xzf kits/proof.tgz -C work
bash work/run.sh 89 6 592853 >work/run.csv 2>work/test.log
cp cuda134/{new.sh,pins.json,setup.py} work/
(cd work && bash new.sh 120a 6 592853 >other.csv 2>other.log)
bash work/run.sh 86 9 592897 >repeat.csv 2>repeat.log
```

Use test with four cycles and seed 592769 for the initial screen. matrix used matrix loads with synchronous staging. pipe used asynchronous staging with scalar key fragments. pair combined both. Only pair advanced. The proof kit extracts the production template and renames the candidate so both kernels can run in one executable.

## Controls and exactness

For a 64-row query panel and H4 or H8, the key blocks advance in pages of 64 positions. The query tile stays in registers across the key pages. Asynchronous copies use the other shared tile, with zfill past the visible end. The first page always occupies the original K tile. A CTA barrier separates reading the original Q and writing the second page there. After each wait, another CTA barrier releases the preceding key tile. The flat-storage case still wraps individual slots if needed. No score or reduction order changes.

The first bit of mode selects shuffled pages. The second times only scoring over a full single scratch tile. Additional untimed checks use mode 4 for wrapped flat storage and 9 for zero head weights and paged storage. There are also calls with incomplete panels, short dispatch and a partial final page. Poisoned scratch is compared as raw FP32 words, including unused locations. For calls spanning more than one 128 MiB scratch tile, the score comparison covers the final overwritten image. Selection is compared for every column of each combined call, and checks include counts, ordering, causality and tail padding. The field unsplit in the raw files counts columns taking the full-size scorer. It is independent of the later top-k split decision.

The proof records only two arms for scorer-only timings. Combined timings use stock, candidate (only the new scorer), runs (the selector from #2538), and both. The runs arm operates exactly like stock on resident rows up to 8192, so the four-arm summary reports an additional subset for T4096 past 8192. One graph replay warms each arm before a timed replay. Each cycle averages two samples for each arm in a shuffled order and then the reverse. All repeated coordinates and slower alternatives are in cells.csv. Sample totals count one call per coordinate, without production traffic assumptions. No sparse attention, projections or whole-model latency is included.

## Compiled functions

A Windows developer shell with a checkout containing this change and nvcc on PATH can reproduce the machine-code checks without a GPU. Use nvcc 12.8.93 for the first command and 13.4.59 for the others.

```sh
python -B words.py /path/to/checkout 75 86 89 >words12.csv
python -B words.py /path/to/checkout 120a >words13.csv
python -B changes.py /path/to/checkout >changed.csv
```

The archived comparisons are in windows.csv. Both changed forms and their controls match the proof code exactly on all three timed architectures. SM75 was checked only at compile time. Forty of 46 fallback comparisons match. Six SM120a single-panel forms for H1, H2 and H4 differ in 39 instruction words in total with equal opcode counts. changes.csv lists the exact instructions, offsets and raw bytes. The affected instructions are integer address and predicate operations, constant loading, register clearing and shifts. No MMA or floating point operation differs. The checks do not assert identical execution times for these unmodified short forms.
