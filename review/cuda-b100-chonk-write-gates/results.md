# Three-stream residual gates

Every before time uses the faster stock kernel in each mirrored cycle. Summed times count one launch per cell. They give each tested shape one occurrence. Repeated launches leave the norm tree and FP32 stream update unchanged.

## Production code on public weights

| Population | Cases | >=5% | Median | Min | Max | Before us | After us | Sum gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All writes | 90 | 74 | +21.18% | -0.90% | +33.10% | 9155.73 | 9073.68 | +0.90% |
| T1 to T8 | 40 | 40 | +25.31% | +13.85% | +33.10% | 189.80 | 152.28 | +24.64% |
| T17 and T64 | 20 | 20 | +22.08% | +8.87% | +32.14% | 111.56 | 92.21 | +20.99% |
| T256 | 10 | 10 | +25.95% | +5.22% | +30.26% | 215.67 | 181.24 | +18.99% |
| T1024 | 10 | 4 | +1.25% | -0.60% | +20.00% | 1459.46 | 1440.00 | +1.35% |
| T4096 | 10 | 0 | -0.25% | -0.90% | +0.23% | 7179.25 | 7207.95 | -0.40% |
| Unchanged read-only | 40 | 0 | +0.00% | -0.56% | +0.56% | 3959.60 | 3962.83 | -0.08% |
| RTX_3090 | 18 | 14 | +15.45% | +0.00% | +25.76% | 1231.74 | 1213.54 | +1.50% |
| RTX_3090 T1 to T8 | 8 | 8 | +20.67% | +14.34% | +25.68% | 40.19 | 33.23 | +20.94% |
| RTX_4060_Ti | 18 | 14 | +16.10% | -0.83% | +26.21% | 3789.37 | 3793.20 | -0.10% |
| RTX_4060_Ti T1 to T8 | 8 | 8 | +20.23% | +15.43% | +25.27% | 28.38 | 23.54 | +20.59% |
| RTX_4080S | 18 | 16 | +16.68% | -0.36% | +26.42% | 1345.22 | 1327.44 | +1.34% |
| RTX_4080S T1 to T8 | 8 | 8 | +20.83% | +13.85% | +25.98% | 30.07 | 24.86 | +20.95% |
| RTX_5070_Ti | 18 | 14 | +27.66% | -0.90% | +33.10% | 1731.63 | 1708.83 | +1.33% |
| RTX_5070_Ti T1 to T8 | 8 | 8 | +29.48% | +25.35% | +33.10% | 61.61 | 47.66 | +29.27% |
| RTX_5080 | 18 | 16 | +26.64% | +0.00% | +32.61% | 1057.77 | 1030.67 | +2.63% |
| RTX_5080 T1 to T8 | 8 | 8 | +28.12% | +23.81% | +32.61% | 29.55 | 22.99 | +28.53% |

## T1 per launch and estimated residual contribution

NemoChonk 95B has 40 mixer and 32 feed-forward writes. A following shortcut needs two reads on 28 of these writes. The other 44 writes have a single read. Estimated time saved is 44 times the single-read difference plus 28 times the dual-read difference. Read-only prefetch calls and the initial read stay unchanged. These are isolated replay estimates, without stream overlap, other model operators, or generation timing.

| GPU | Single before us | After us | Paired speed | Dual before us | After us | Paired speed | 72 before us | 72 after us | Saved us |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX_3090 | 4.720 | 4.128 | +14.34% | 5.984 | 4.768 | +25.50% | 375.23 | 315.14 | 60.10 |
| RTX_4060_Ti | 3.248 | 2.800 | +15.52% | 4.032 | 3.232 | +24.75% | 255.81 | 213.70 | 42.11 |
| RTX_4080S | 3.360 | 2.880 | +16.69% | 4.192 | 3.340 | +25.89% | 265.22 | 220.23 | 44.99 |
| RTX_5070_Ti | 6.226 | 4.853 | +27.69% | 8.085 | 6.069 | +33.10% | 500.35 | 383.46 | 116.88 |
| RTX_5080 | 3.020 | 2.381 | +26.80% | 3.904 | 2.944 | +32.61% | 242.19 | 187.20 | 55.00 |

## Synthetic exploratory screen

| Population | Cases | >=5% | Median | Min | Max | Before us | After us | Sum gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gates writes | 42 | 33 | +14.67% | -0.33% | +26.83% | 3571.88 | 3526.40 | +1.29% |
| gates read-only | 18 | 10 | +5.27% | -5.56% | +12.96% | 1549.33 | 1545.75 | +0.23% |
| reduce writes | 42 | 0 | -0.94% | -4.39% | +1.45% | 3571.88 | 3581.96 | -0.28% |
| reduce read-only | 18 | 0 | -0.62% | -5.56% | +0.00% | 1549.33 | 1555.47 | -0.39% |
| both writes | 42 | 32 | +13.22% | -0.43% | +23.81% | 3571.88 | 3533.10 | +1.10% |
| both read-only | 18 | 5 | +0.98% | -5.56% | +9.38% | 1549.33 | 1548.43 | +0.06% |
