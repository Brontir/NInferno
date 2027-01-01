# Direct projected MoE routing

Stock includes the BF16-to-FP32 conversion and selection with a job plan. Each timing counts one route, except that PDL cells also time a common logits producer. See cells.csv for a selection-only control with widening done outside the timed interval, and for the direct-load alternative.

## First confirmation on held-out biases

| Population | Cases | >=5% | Median | Min | Max | Before us | After us | Sum gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E512 K10 | 144 | 144 | +21.73% | +13.07% | +78.95% | 914.39 | 741.15 | +23.37% |
| E512 K10 T1-4 | 48 | 48 | +38.21% | +20.45% | +78.95% | 277.31 | 201.74 | +37.46% |
| E512 K10 T5-8 | 48 | 48 | +16.79% | +13.70% | +26.67% | 305.12 | 257.91 | +18.30% |
| E512 K10 T9-12 | 48 | 48 | +17.41% | +13.07% | +23.53% | 331.96 | 281.50 | +17.93% |
| K8 control | 72 | 72 | +20.91% | +12.23% | +70.00% | 414.72 | 333.88 | +24.21% |
| Producer with PDL | 10 | 10 | +23.21% | +20.51% | +65.22% | 54.14 | 41.34 | +30.96% |
| All | 226 | 226 | +21.97% | +12.23% | +78.95% | 1383.26 | 1116.38 | +23.91% |
| RTX_2080_Ti E512 K10 | 24 | 24 | +17.97% | +16.68% | +39.14% | 236.40 | 194.34 | +21.65% |
| RTX_3090 E512 K10 | 24 | 24 | +16.25% | +14.81% | +46.03% | 176.06 | 146.21 | +20.42% |
| RTX_4060_Ti E512 K10 | 24 | 24 | +17.07% | +14.60% | +46.53% | 128.74 | 106.75 | +20.59% |
| RTX_4080S E512 K10 | 24 | 24 | +15.48% | +13.07% | +41.75% | 133.31 | 112.42 | +18.59% |
| RTX_5070_Ti E512 K10 | 24 | 24 | +26.24% | +20.00% | +78.95% | 117.63 | 88.58 | +32.80% |
| RTX_5080 E512 K10 | 24 | 24 | +25.00% | +18.97% | +75.00% | 122.24 | 92.86 | +31.64% |

| Control | Width | Cases | Median | Min | Max |
|---|---|---:|---:|---:|---:|
| FP32 already prepared | 1-4 | 48 | +14.79% | +1.52% | +47.37% |
| FP32 already prepared | 5-12 | 96 | +1.66% | -3.24% | +6.67% |
| direct BF16 load | 1-4 | 48 | +17.62% | +3.63% | +42.11% |
| direct BF16 load | 5-12 | 96 | +0.00% | -0.62% | +0.65% |

## T1 per launch and maximum contribution

NemoChonk has 28 expert calls. With every call eligible, the estimated saving is 28 times the stock launch difference. Stream overlap can hide this time. No expert transfer, router projection or whole-model latency was measured.

| GPU | Stock us | Ready us | Direct us | Candidate us | Gain over stock | Over ready | 28 calls saved us |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX_2080_Ti | 9.720 | 8.262 | 8.293 | 6.998 | +39.12% | +18.11% | 76.22 |
| RTX_3090 | 6.320 | 5.296 | 5.504 | 4.320 | +45.93% | +22.22% | 56.00 |
| RTX_4060_Ti | 4.544 | 3.744 | 3.936 | 3.120 | +46.39% | +20.50% | 39.87 |
| RTX_4080S | 4.816 | 4.016 | 4.224 | 3.408 | +41.33% | +17.83% | 39.42 |
| RTX_5070_Ti | 4.352 | 3.584 | 3.456 | 2.432 | +78.95% | +47.37% | 53.76 |
| RTX_5080 | 4.544 | 3.776 | 3.648 | 2.624 | +73.18% | +43.91% | 53.76 |

## Final confirmation after isolating the BF16 pointer

| Population | Cases | >=5% | Median | Min | Max | Before us | After us | Sum gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E512 K10 | 96 | 96 | +22.72% | +13.90% | +80.00% | 684.37 | 541.96 | +26.28% |
| E512 K10 T1-4 | 32 | 32 | +45.11% | +21.74% | +80.00% | 202.20 | 138.32 | +46.18% |
| E512 K10 T5-8 | 32 | 32 | +18.92% | +14.05% | +26.74% | 229.61 | 190.93 | +20.26% |
| E512 K10 T9-12 | 32 | 32 | +18.96% | +13.90% | +23.59% | 252.56 | 212.70 | +18.74% |
| K8 control | 48 | 48 | +22.69% | +13.55% | +68.29% | 319.71 | 252.18 | +26.78% |
| Producer with PDL | 10 | 10 | +22.91% | +18.21% | +64.88% | 82.24 | 63.22 | +30.08% |
| All | 154 | 154 | +22.72% | +13.55% | +80.00% | 1086.32 | 857.36 | +26.71% |
| RTX_3090 E512 K10 | 24 | 24 | +16.59% | +14.05% | +45.97% | 172.26 | 143.01 | +20.45% |
| RTX_4080S E512 K10 | 24 | 24 | +16.49% | +13.90% | +46.85% | 147.46 | 122.88 | +20.00% |
| RTX_5070_Ti E512 K10 | 24 | 24 | +25.01% | +20.55% | +80.00% | 246.53 | 186.62 | +32.10% |
| RTX_5080 E512 K10 | 24 | 24 | +25.97% | +20.00% | +78.95% | 118.13 | 89.45 | +32.07% |

| Control | Width | Cases | Median | Min | Max |
|---|---|---:|---:|---:|---:|
| FP32 already prepared | 1-4 | 32 | +20.03% | +0.73% | +47.52% |
| FP32 already prepared | 5-12 | 64 | +2.84% | -3.01% | +6.79% |
| direct BF16 load | 1-4 | 32 | +20.53% | +6.57% | +42.50% |
| direct BF16 load | 5-12 | 64 | +0.00% | -1.61% | +0.61% |

## T1 per launch and maximum contribution

NemoChonk has 28 expert calls. With every call eligible, the estimated saving is 28 times the stock launch difference. Stream overlap can hide this time. No expert transfer, router projection or whole-model latency was measured.

| GPU | Stock us | Ready us | Direct us | Candidate us | Gain over stock | Over ready | 28 calls saved us |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX_3090 | 6.176 | 5.152 | 5.344 | 4.224 | +45.84% | +21.60% | 54.66 |
| RTX_4080S | 5.200 | 4.288 | 4.528 | 3.552 | +46.40% | +20.27% | 46.14 |
| RTX_5070_Ti | 9.216 | 7.552 | 7.296 | 5.120 | +80.00% | +47.50% | 114.69 |
| RTX_5080 | 4.384 | 3.675 | 3.482 | 2.464 | +77.94% | +46.86% | 53.76 |

## Exploratory screen on block 4

| Population | Cases | >=5% | Median | Min | Max | Before us | After us | Sum gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| direct T1-4 | 30 | 30 | +16.95% | +13.56% | +26.92% | 167.26 | 141.73 | +18.02% |
| direct T5-16 | 30 | 30 | +16.57% | +14.42% | +24.27% | 228.16 | 195.01 | +17.00% |
| stage T1-4 | 30 | 30 | +17.49% | +9.38% | +26.92% | 167.26 | 142.82 | +17.12% |
| stage T5-16 | 30 | 11 | +3.20% | -1.11% | +20.59% | 228.16 | 218.62 | +4.36% |
| scores T1-4 | 30 | 29 | +26.66% | +3.70% | +63.64% | 167.26 | 131.55 | +27.15% |
| scores T5-16 | 30 | 1 | -15.14% | -23.55% | +10.02% | 228.16 | 262.50 | -13.08% |
| scores512 T1-4 | 30 | 30 | +38.72% | +22.22% | +71.43% | 167.26 | 119.49 | +39.98% |
| scores512 T5-16 | 30 | 4 | -13.23% | -23.64% | +13.89% | 228.16 | 253.82 | -10.11% |
