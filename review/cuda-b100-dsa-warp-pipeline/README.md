# Replaying the BF16 DSA comparison

Use the checkout at commit 67c01e1615794364271e4882c80ebf664e36d1f8 with the DSA change applied for the optional compiler comparison. The kits are self-contained extracts. They do not download models. All measured coordinates, builds, seeds and repetition counts are in runs.json and cells.csv.

## Offline validation

Use Python 3.10 or later with its standard library.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py >replay.csv
cmp cells.csv replay.csv
python3 -B summary.py >replay.md
cmp results.md replay.md
```

The replay validates raw headers, case and arm coverage, byte-check logs, split geometry, timing order and file hashes. It checks that chain and proof used the same sparse source. It does not rerun CUDA. See results.md for the full selection table, including cases with little or no chain gain.

## Repeating on a GPU

Linux runs used CUDA 12.8.93 with RDC on sm_86 and sm_89 and CUDA 13.4.59 with RDC off on sm_120a. The kits contain the build flags in run.sh. Run from a fresh directory per kit. For the other two kits replace proof and its arguments with test 4 592531 or chain 4 592609. Use 86, 89 or 120a for the target. For Blackwell the optional wrapper installs only the pinned public toolchain into the test directory.

```sh
mkdir work
tar -xzf kits/proof.tgz -C work
bash work/run.sh 89 7 592583 >work/run.csv 2>work/test.log
cp cuda134/{new.sh,pins.json,setup.py} work/
(cd work && bash new.sh 120a 7 592583 >other.csv 2>other.log)
```

With a Windows developer shell and the indicated nvcc on PATH, compile without a GPU to compare the actual CUDA text sections. The compiler extracts the live DSA source, obtains the baseline with git show and compares each complete function body by SHA-256. Run the first command with CUDA 12.8.93 and the second with 13.4.59. The recorded comparisons are in windows.csv. No SM75 runtime was tested.

```sh
python -B words.py /path/to/checkout 75 86 89 >words12.csv
python -B words.py /path/to/checkout 120a >words13.csv
```

## What the numbers mean

The Mistral 5 NemoChonk default BF16 path uses one KV head, 16 query heads, D256 and at most 2048 selected keys. See src/models/nemotron_h/pass.cu and src/ops/dsa/dsa.cu. The baseline uses the shipped split count capped at 16 and the same merge as production. The comparison covers both head masks, all active queries, used FP32 partials and guards. Untimed checks include ragged and zero counts, partial final tiles, reversed batch mappings and odd output addresses. A zero mode means contiguous ring storage. Flags 1, 2, 4, 8 and 16 denote shuffled pages, recent positions, ragged counts, reversed bindings for two rows and odd output address. The ordinary synthetic position lists select one increasing position per bin.

The test kit screens early slot resolution (ahead), separate copy groups (split) and warp ownership of each value slice (private). The proof kit compares only stock and the final candidate on a fresh seed. Each graph is warmed before the shuffled forward and reversed replays. The medians use the mean for each arm within each pair of passes. Gains use the median paired ratio, which can differ from the ratio of the two published medians. Equal-case summaries are descriptive and carry no traffic weighting.

The chain kit generates BF16 query, key, value, index weights and index data for four index heads of dimension 128. It uses the actual score and top-k kernels including the stock tiling and split rules. It checks counts, order, causality and tail padding. The sparse-only runs reuse selected indices and the full runs recompute them on device. The select arm measures score and selection together. The measured chain starts at prepared index inputs and ends at attention output. Its duration need not equal the sum of separately timed stages. No projection, normalization, KV append or whole-model speed claim is included.
