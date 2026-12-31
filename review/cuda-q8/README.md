# Q8 hyper-connection Up · review data only

The two changes are independent. Exact uses [the proposed Q8 packet](https://github.com/Brontir/NInferno/commit/39b6a4f56a6120f2e551a7d480c9753f6baa02eb) over #2386. Fast uses [the proposed single tile](https://github.com/Brontir/NInferno/commit/048759623a6ae8629aed0a22c19b16d08dd806cb) over e06a7eb41. Keep these measurements on the evidence branch.

## What was measured

The workload follows [the served-round trace](https://github.com/Brontir/NInferno/pull/2379#issuecomment-8257135330). We used eight matching sets of Q8_0 Up, merged Down and norm tensors from Qwen4 35B-A3B UD-IQ3_XXS, blocks 0, 1, 20 and 39. Activations and block outputs are generated. The graph reuses the sets over 83 positions without intervening transformer blocks. No new served-model or token-rate measurement is implied.

* [All comparisons](cells.csv) include controls and misses. Timing is in microseconds per projection or mix. Larger ratios are better. The speedup column is computed against the fastest existing control per cell, with extra unshipped MMA tile sizes included on exact. The two new exact packet geometries are both excluded from the control set. The raw arm named `other` is the alternative new geometry. For fast we select the better of stock and separate reduction where applicable.
* [Raw data](raw) retains the full arms and trial order. `native742` is the first pair of exact runs. `native743`, `native746` and `native747` are the independent exact repeats or extra boards and the fast confirmation. Repeated measurements on one GPU model are separate runs. Widths and cache conditions are correlated observations.
* Exact `xup` and `xchain` cover 3–16 columns with repeated and rotating addresses, 20 shuffled and reversed graph timings. Ratios divide cell medians. `publicq` checks the graph, selected launch, and output bytes on the public path. `xint` is a scoped operator suite. The two test logs retain result lines only. `holdq` uses generated weights and additional hidden sizes.
* Fast `fasttest` uses 24 runs per width in 12 shuffled and reversed pairs. Each pair is averaged before taking ratios. `up` includes any required extra reduction. `chain` includes the dependent Down and Up. T9–16 are unchanged. `chainf` is the earlier, rejected wider experiment. In particular its RTX 5090 isolated speedup reversed in the dependent graph. PDL keeps the existing code in the proposal. The black748 RTX 5090 run checks this unchanged control at all 16 widths and is excluded from the four-board speed measurements.
* Timing used Linux CUDA 12.8.93. Other compilers, other widths, other precisions and the entire model require separate checks. The exact warm 4090 T3 pair regressed twice. Fast T3–4 as a group missed 5%. See the drafts for per-board numbers and compiler checks.

## Recompute offline

Run in this directory with ordinary Python 3 and assertions enabled. This check needs no GPU. It verifies the trial order, basic oracle results, graph and scoped test outcomes and emits one row per primary comparison. It prints per-run summaries on stderr. Medians of paired ratios need not equal ratios of aggregate times.

```sh
sha256sum --quiet -c SHA256SUMS
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
```

## Reproduce with a GPU

Use a fresh scratch copy, Linux with CUDA 12.8 and either SM 86 or 89 for both tests. The manifest pins the public GGUF revision, byte ranges and per-range and aggregate SHA-256 digests. The download script requests just those ranges. The checkout contains no model bytes. Running the following downloads about 35 MiB of tensor data into the working directory.

```sh
set -eu
arch=89
python3 fetch_public.py
here=$PWD
for name in q8proof q8i q8hold q8real q8chain; do
  mkdir "$name"
  tar xzf "exact/$name.tgz" -C "$name"
done
bash q8proof/run.sh "$arch"
bash q8i/run.sh "$arch"
bash q8hold/run.sh "$arch"
bash q8real/run.sh "$arch" "$here"
bash q8chain/run.sh "$arch" "$here"

mkdir confirm
tar xzf fast/q8confirm.tgz -C confirm
(
  cd confirm
  ln -s ../up.q8 ../down.q8 ../norm.f32 .
  sha256sum --quiet -c model.sha256
  bash build.sh "$arch"
  ./up-"$arch" 286951 24 > data.csv 2> data.log
  python3 report.py data.csv > paired.csv
)
```

For source verification, unpack [the regeneration kit](exact/q8-review.tgz) separately. Run its `prepare.py` on commit 39b6a4f56a6120f2e551a7d480c9753f6baa02eb with LF checkouts. It verifies input digests. We checked that all five resulting code sets match the supplied kits file for file. The base revision named inside that kit was the earlier head of #2386 with the same operator source. [Fast confirmation](fast/q8confirm.tgz) includes the compiled-input source and the baseline in the same translation unit. [The earlier fast experiment](fast/q8real.tgz) is included to inspect the discarded design.
