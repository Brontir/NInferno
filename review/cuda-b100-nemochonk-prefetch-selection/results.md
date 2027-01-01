# NemoChonk prefetch prediction

Every before time uses the faster control in each mirrored cycle. Summed times count one launch per cell. The 512-thread tight control retains the old CTA reduction and halves the thread count. The shipping control uses 1024 threads.

## Production code on held-out biases

| Population | Cases | >=5% | Median | Min | Max | Before us | After us | Sum gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E512 K6 | 96 | 96 | +67.31% | +32.51% | +109.84% | 404.74 | 246.29 | +64.34% |
| E512 K6 block 12 | 48 | 48 | +67.40% | +32.51% | +109.02% | 207.94 | 127.00 | +63.73% |
| E512 K6 block 37 | 48 | 48 | +67.31% | +32.55% | +109.84% | 196.80 | 119.29 | +64.98% |
| E512 other K | 60 | 60 | +62.19% | +6.12% | +179.46% | 282.25 | 163.66 | +72.46% |
| Fewer experts | 60 | 60 | +66.67% | +31.61% | +109.82% | 237.88 | 145.20 | +63.82% |
| All | 216 | 216 | +67.31% | +6.12% | +179.46% | 924.87 | 555.15 | +66.60% |
| RTX_2080_Ti E512 K6 | 16 | 16 | +36.35% | +32.51% | +38.68% | 78.90 | 57.98 | +36.09% |
| RTX_3090 E512 K6 | 16 | 16 | +79.85% | +67.24% | +83.33% | 76.62 | 43.30 | +76.98% |
| RTX_4060_Ti E512 K6 | 16 | 16 | +79.46% | +73.33% | +109.84% | 55.47 | 29.73 | +86.60% |
| RTX_4080S E512 K6 | 16 | 16 | +79.53% | +71.83% | +81.10% | 59.73 | 33.63 | +77.59% |
| RTX_5070_Ti E512 K6 | 16 | 16 | +66.04% | +61.40% | +67.31% | 90.98 | 55.17 | +64.91% |
| RTX_5080 E512 K6 | 16 | 16 | +63.81% | +57.14% | +65.00% | 43.04 | 26.49 | +62.50% |

## T1 per launch and maximum contribution

At most 28 next-layer predictions can occur. The estimated saving is 28 times the stock launch difference. The auxiliary stream can hide this time. No expert transfer, router projection or whole-model latency was measured.

| GPU | Stock us | Tight us | Candidate us | Gain over stock | Over fastest | 28 calls saved us |
|---|---:|---:|---:|---:|---:|---:|
| RTX_2080_Ti | 6.710 | 5.025 | 3.623 | +85.10% | +38.52% | 86.41 |
| RTX_3090 | 6.032 | 4.752 | 2.592 | +132.10% | +83.02% | 96.32 |
| RTX_4060_Ti | 4.048 | 3.232 | 1.792 | +125.89% | +80.09% | 63.17 |
| RTX_4080S | 4.608 | 3.648 | 2.032 | +126.38% | +79.53% | 72.13 |
| RTX_5070_Ti | 7.296 | 5.568 | 3.328 | +119.23% | +67.31% | 111.10 |
| RTX_5080 | 3.424 | 2.624 | 1.599 | +112.30% | +64.09% | 51.11 |

## Exploratory screen on block 4

| Population | Cases | >=5% | Median | Min | Max | Before us | After us | Sum gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| warp E512 K6 | 21 | 0 | -48.15% | -58.62% | -38.48% | 75.20 | 147.10 | -48.88% |
| warp other | 42 | 4 | -30.53% | -78.02% | +17.54% | 167.44 | 248.67 | -32.67% |
| stage128 E512 K6 | 21 | 14 | +20.11% | +0.00% | +30.49% | 75.20 | 63.90 | +17.68% |
| stage128 other | 42 | 34 | +39.54% | -39.39% | +82.03% | 167.44 | 120.93 | +38.46% |
| stage256 E512 K6 | 21 | 21 | +53.62% | +34.33% | +60.22% | 75.20 | 50.22 | +49.73% |
| stage256 other | 42 | 36 | +59.73% | -13.04% | +110.98% | 167.44 | 103.20 | +62.25% |
| stage512 E512 K6 | 21 | 21 | +76.23% | +59.26% | +82.82% | 75.20 | 43.31 | +73.62% |
| stage512 other | 42 | 42 | +73.57% | +13.82% | +128.81% | 167.44 | 93.31 | +79.44% |
