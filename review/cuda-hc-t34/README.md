# Short fast Q8 mixer · follow-up to #2394

These trials target the reviewer’s three- and four-column cases. The fixture uses actual Qwen4 35B-A3B UD-IQ3_XXS weights and generated activations. Timing covers one Up node and the 83-mix graph. This is a finite comparison of eight additional reduction strategies. None qualified for promotion under [the screen criterion](proposal.md).

The new arms vary the rows handled per thread, partial staging and the number of resident warps. The reference per cell is the lower median of three controls. They are the route in #2394 at 048759623a6ae8629aed0a22c19b16d08dd806cb, the previous stock kernel, and the separate reduction. Widths 1–2 are guard cases. Halving the channels covered by a CTA doubles the number of CTAs that read the same Down partials. At T4 each CTA needs 64 KiB of main partials. The logical demand rises from 2 to 4 MiB, plus 1 KiB of inject rows read once and the separately read squares. This does not measure DRAM traffic.

[Raw timing and oracle logs](raw) cover all eleven arms. [The per-cell file](cells.csv) contains median times and median paired ratios, computed from twelve shuffled and reversed pairs. A value of 1.05 in vs_best means the new arm was 5% faster. Do not select the best individual timing across widths as a dispatch rule.

## Offline verification

```sh
sha256sum --quiet -c SHA256SUMS
python3 report.py raw/*/run.csv > rebuilt.csv
```

## Device replay

Run in a fresh copy. Choose 86 for Ampere or 89 for Ada with CUDA 12.8. The fetch downloads about 35 MiB of pinned tensor slices and verifies the hashes. No tensor bytes are in this directory.

```sh
arch=89
python3 fetch_public.py
mkdir trial
tar xzf hc8.tgz -C trial
(cd trial && ln -s ../up.q8 ../down.q8 ../norm.f32 . && bash run.sh "$arch" 414581 24 >run.csv 2>test.log)
python3 report.py trial/run.csv > trial/cells.csv
```
