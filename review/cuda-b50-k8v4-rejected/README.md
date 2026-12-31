## K8V4 follow-up against #2437, 6a3f5211a

I would keep #2437's existing 64-row parallel tile. Fresh synthetic
launcher tests on CUDA 12.8 include the merge. At 24/4, after 8,192
keys on a 5090, widening the CTA to 128 rows took **188.4 → 220.2**
µs at W256 and **361.0 → 377.9** at W512. Giving K and both V halves
three slots removed a barrier, yet the best 5090 arm gained only
2.9% across W256/512 × 8K/24K and lost 7.9% on 3090.

The wide variant also changed a padding byte on **both 3090 and
5070 Ti**. Shape 16/2, W513, 6,789 prior keys, valid columns 510,
shuffled pages, seed 83417. A vs C first differs at BF16 index
2,089,088 including a 128-element guard, exactly token 510's first
dimension. +0 became −0. It is the first inactive token. No active
difference was seen before it. This crosses a schedule boundary
from 513 swept rows on 3090 or 512 on 5070 Ti to zero on both.
The sweep scales an inactive row by zero and the merge rotates
its zero state. Keep a bitwise padded-column test for this boundary.

With 64 rows unchanged, permuting workers to avoid repeated V store
banks gained 2–3% overall. Sorting the short edge blocks too gained
6.9% on 4090, 3.7% on 5090 and 1.8% on 5070 Ti across those same
four long shapes, with a 7.9% loss elsewhere on 5070 Ti. No proposed
change clears the cross-device threshold cleanly.

## Reproduce

Run the supplied self-contained source tarballs on Linux with
CUDA 12.8, nvcc and g++. No checkpoints are needed.

```sh
sm=86  # 3090, or 89 for Ada and 120a for RTX 50
for kit in pilot slots order; do
    mkdir "$kit"
    tar -xzf "kits/$kit.tgz" -C "$kit"
    (cd "$kit" && bash run.sh "$sm" >run.csv 2>test.log) || tail -n 3 "$kit/test.log"
done
python3 stats.py samples/pilot samples/slots samples/order --target
```

Pilot runs the failing padded check before timing. The 3090 and
5070 Ti should stop with "FAIL heads=16 W=513 n=7302 arm=C
index=2089088 0 -0". Original checks remain strict. A 5090 selects
all-parallel already for this shape. Test geometry, seeds and capture
settings are in each main.cu. Source kits include checksums.

- Pilot compares A original to B bank permutation, C widened,
  D both, E widened with short-grid exception, F both with exception.
- Slots compares A original, B/C widened with short-grid exception
  before/after bank permutation, D/E with a third slot and either
  one or two value requests ahead, F/G D/E with bank permutation.
- Order compares A original, B bank permutation, C simple order,
  D both, E bank with sorted edges, F bank with early first fetch,
  G/H D/E with early fetch.

Each shape compares guarded BF16 outputs. Graph timing alternates
random permutations and their reverse in five trials. Tables show
median times and median paired ratios, then geometric means. Summary
lines show per arm geometric mean / minimum / count ≥5%. The target
slice is 24/4 heads, 256 and 512 new tokens after 8,192 or 24,576 keys.
Coefficients from different runs are descriptive. All timed comparisons
use a matching A arm from that run.


Use `python3 verify.py > fresh.csv` with Python 3.10+ and compare fresh.csv with cells.csv to verify the two expected failures and reconstruct the successful runs. Failed shapes contribute no timing rows.
