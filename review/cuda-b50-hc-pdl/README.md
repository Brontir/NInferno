# Q8 Up while Down is running

The change is stacked on #2414 at e256e4c6c759f1806933b098b59a5d9f389d02b8.
The serial branch retains that decision. The new path uses the CUDA programmatic
dependent launch (PDL) attribute. A packet reads scale and code words only
before the dependency wait. Its input, residual and normalization values must
wait for Down. The CTA holds eight warps and stages a single group of eight
columns. The intended launch is T=5–8 and H/32 at most the device SM count.

## Offline verification

Run in this directory.

```sh
sha256sum -c SHA256SUMS
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
```

The verify script reads event samples, launch receipts, byte checks and the
weights receipt. See audit.log for the separate object audit. All compressed
kits contain source only. The public GGUF ranges have pinned sizes and hashes
in kits/manifest.json. Each of the 24 ranges and each assembled file is checked.

## GPU repetition

Use Linux with a compatible NVIDIA driver, nvcc 12.8, GNU binutils, Python 3
and an sm_120a target. Use new empty extraction directories. The two event
tests compare CUDA graphs. The dispatch check captures the actual production
Op, verifies the Up nodes and their grid dimensions, swaps in the old Up,
then checks the output bytes and scalar oracles. It supplies device features
and buffers in a focused fixture. The audit compiles the product translation
unit and runs the repository SASS audit with its allowed offsets. No served
requests are in this measurement.

```sh
(cd kits && python3 fetch_public.py)
for kit in upp658553 chain518 e518proof audit518; do
    mkdir "$kit"
    tar -xzf "kits/$kit.tgz" -C "$kit"
done
bash upp658553/run.sh 120a "$PWD/kits"
bash chain518/run.sh 120a "$PWD/kits"
bash e518proof/run.sh 120a
(cd audit518 && bash audit.sh)
```

## Runs and controls

| Folder | Kits | Seed | Trials per cell |
|---|---|---:|---:|
| screen | upp309571, chainp309571 | 309571 | 14 |
| confirm | upp891401, chain515, e515proof | 891401 | 24 |
| repeat | upp891401, chain515, e515proof, audit517 | 891401 | 24 |
| holdout | upp658553, chain518, e518proof, audit518 | 658553 | 22 |

The first selector limited the candidate to grids where a four-warp tile
would exceed the device SM count. It kept the 5090 on stock, even though
forcing eight warps was faster on that device. The final selector tests
the eight-warp grid alone. The holdout is the independent test of that
decision. The other folders retain the earlier test and its limitations.
The initial 5090 download failed. Only successful verified runs are included.

- Up uses 16 nodes. Chain uses 83 Down + Up pairs, with the appropriate
  cluster-fit check for Down and PDL enabled. Rows in the Up test time one
  projection and chain rows time one pair. This is a replay of eight
  distinct Qwen4 35B-A3B UD-IQ3_XXS tensor sets in separate buffers with
  generated activations. It does not model a complete decoder.
- Cold rotates weight addresses after a 192 MiB sweep. Warm runs a single
  address after priming. A pair of trials shuffles and reverses the order.
  Take medians for each arm, width and cache pattern, then an equal-weight
  geometric mean. Use 5–8 in holdout for the final decision. Widths 9–16
  remain forced comparisons only.
- Stock is the previous four-warp Up MMA. For Up, fastest_us is the smallest
  median among stock, the alternate MMA tiles, SIMT and wide. In chain the
  additional control is the same-width eight-warp MMA (except in screen).
  W4 and W8 force the serial packet with PDL enabled. P4 and P8 preload
  packed values. P8 is the proposed launch. Ratios above one favor P8.
- An initial local check on Windows could not demangle the anonymous
  namespaces with GNU naming. The Linux object audit uses the repository
  script with GNU c++filt, checks every kernel in this translation unit
  and allows only codes, scales and the row-addressing width for this path.
