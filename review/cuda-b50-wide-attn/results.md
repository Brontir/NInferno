# Tall, one-byte prompt conversion and masks

Paired median throughput deltas vs stock. Each cell has the same weight. The last column counts cells at or above 5%.

| GPU | Cells | Median | Worst | Best | >=5% |
|---|---:|---:|---:|---:|---:|
| RTX_3090 | 28 | +7.98% | +3.00% | +8.64% | 25 |
| RTX_4080S | 35 | +9.80% | +3.63% | +10.88% | 34 |
| RTX_5070_Ti | 35 | +5.40% | +1.78% | +7.57% | 27 |
| RTX_5080 | 35 | +5.56% | +0.05% | +7.54% | 27 |
| All | 133 | +6.00% | +0.05% | +10.88% | 113 |

## 1024 tokens after 24576 keys

| GPU | Geometry | Stock us | Both us | Paired speed |
|---|---|---:|---:|---:|
| RTX_3090 | G4 control | 7484.42 | 6992.90 | +8.11% |
| RTX_3090 | Glimmer full | 7438.34 | 6848.51 | +8.60% |
| RTX_3090 | G16 standard scale | 7558.14 | 6960.13 | +8.59% |
| RTX_3090 | Glimmer W2048 | 652.80 | 600.83 | +8.56% |
| RTX_4080S | gpt-oss full | 5689.28 | 5130.24 | +10.88% |
| RTX_4080S | G4 control | 5411.84 | 4888.58 | +10.71% |
| RTX_4080S | Glimmer full | 5359.62 | 4854.78 | +10.37% |
| RTX_4080S | G16 standard scale | 5359.62 | 4854.82 | +10.38% |
| RTX_4080S | Glimmer W2048 | 473.15 | 430.88 | +9.80% |
| RTX_5070_Ti | gpt-oss full | 10966.02 | 10195.97 | +7.57% |
| RTX_5070_Ti | G4 control | 9034.05 | 8597.82 | +5.07% |
| RTX_5070_Ti | Glimmer full | 9091.07 | 8585.54 | +5.89% |
| RTX_5070_Ti | G16 standard scale | 9093.12 | 8585.50 | +5.91% |
| RTX_5070_Ti | Glimmer W2048 | 795.39 | 753.41 | +5.54% |
| RTX_5080 | gpt-oss full | 4528.13 | 4210.69 | +7.54% |
| RTX_5080 | G4 control | 4210.69 | 3997.70 | +5.33% |
| RTX_5080 | Glimmer full | 4263.94 | 4024.32 | +5.92% |
| RTX_5080 | G16 standard scale | 4261.89 | 4024.32 | +5.90% |
| RTX_5080 | Glimmer W2048 | 373.76 | 354.69 | +5.67% |

## Glimmer geometry, four attention calls

Estimate only. A four-layer block uses one full and three W2048 layers in the configuration fixture. Sum those four kernel medians. Omit projections, KV append, transfers, other operations and serving overhead.

| GPU | Tokens | Prior keys | Pages | Stock us | Both us | Estimated speed |
|---|---:|---:|---|---:|---:|---:|
| RTX_3090 | 1024 | 0 | no | 626.43 | 586.24 | +6.86% |
| RTX_3090 | 1024 | 24576 | no | 9396.74 | 8651.01 | +8.62% |
| RTX_3090 | 1024 | 32768 | yes | 12163.58 | 11222.78 | +8.38% |
| RTX_3090 | 1024 | 4096 | no | 3424.00 | 3160.58 | +8.33% |
| RTX_3090 | 257 | 0 | no | 110.59 | 105.47 | +4.85% |
| RTX_3090 | 512 | 8192 | no | 2223.36 | 2052.10 | +8.35% |
| RTX_3090 | 513 | 8121 | yes | 2223.87 | 2082.56 | +6.79% |
| RTX_4080S | 1024 | 0 | no | 441.10 | 405.41 | +8.80% |
| RTX_4080S | 1024 | 24576 | no | 6779.07 | 6147.42 | +10.27% |
| RTX_4080S | 1024 | 32768 | yes | 8607.21 | 7813.06 | +10.16% |
| RTX_4080S | 1024 | 4096 | no | 2393.33 | 2177.28 | +9.92% |
| RTX_4080S | 257 | 0 | no | 78.85 | 74.75 | +5.48% |
| RTX_4080S | 512 | 8192 | no | 1631.39 | 1483.52 | +9.97% |
| RTX_4080S | 513 | 8121 | yes | 1635.25 | 1499.14 | +9.08% |
| RTX_5070_Ti | 1024 | 0 | no | 843.78 | 804.06 | +4.94% |
| RTX_5070_Ti | 1024 | 24576 | no | 11477.25 | 10845.76 | +5.82% |
| RTX_5070_Ti | 1024 | 32768 | yes | 14568.70 | 13798.37 | +5.58% |
| RTX_5070_Ti | 1024 | 4096 | no | 4068.94 | 3851.65 | +5.64% |
| RTX_5070_Ti | 257 | 0 | no | 141.02 | 135.58 | +4.01% |
| RTX_5070_Ti | 512 | 8192 | no | 2749.95 | 2603.52 | +5.62% |
| RTX_5070_Ti | 513 | 8121 | yes | 2761.73 | 2632.70 | +4.90% |
| RTX_5080 | 1024 | 0 | no | 343.55 | 326.66 | +5.17% |
| RTX_5080 | 1024 | 24576 | no | 5385.22 | 5088.38 | +5.83% |
| RTX_5080 | 1024 | 32768 | yes | 6830.59 | 6469.22 | +5.59% |
| RTX_5080 | 1024 | 4096 | no | 1870.91 | 1770.14 | +5.69% |
| RTX_5080 | 257 | 0 | no | 66.05 | 65.54 | +0.78% |
| RTX_5080 | 512 | 8192 | no | 1276.99 | 1207.08 | +5.79% |
| RTX_5080 | 513 | 8121 | yes | 1280.00 | 1220.61 | +4.87% |

## Ablations and excluded narrow-window control

| GPU | Tile | Arm | Cells | Median | Worst | Best | >=5% |
|---|---:|---|---:|---:|---:|---:|---:|
| RTX_3090 | 64 | both | 28 | +7.98% | +3.00% | +8.64% | 25 |
| RTX_3090 | 64 | mask | 28 | +2.84% | -0.96% | +3.20% | 0 |
| RTX_3090 | 64 | packed | 28 | +4.78% | +4.04% | +5.48% | 11 |
| RTX_4080S | 64 | both | 35 | +9.80% | +3.63% | +10.88% | 34 |
| RTX_4080S | 64 | mask | 35 | +2.84% | -0.88% | +5.15% | 2 |
| RTX_4080S | 64 | packed | 35 | +6.87% | +5.09% | +7.88% | 35 |
| RTX_5070_Ti | 32 | both | 7 | +1.67% | +0.00% | +3.36% | 0 |
| RTX_5070_Ti | 32 | mask | 7 | +0.00% | -0.83% | +0.00% | 0 |
| RTX_5070_Ti | 32 | packed | 7 | +1.67% | -0.98% | +2.38% | 0 |
| RTX_5070_Ti | 64 | both | 35 | +5.40% | +1.78% | +7.57% | 27 |
| RTX_5070_Ti | 64 | mask | 35 | +1.74% | -1.45% | +5.21% | 3 |
| RTX_5070_Ti | 64 | packed | 35 | +3.06% | +1.39% | +6.15% | 3 |
| RTX_5080 | 32 | both | 7 | +1.06% | +0.00% | +1.25% | 0 |
| RTX_5080 | 32 | mask | 7 | +0.00% | -0.33% | +1.27% | 0 |
| RTX_5080 | 32 | packed | 7 | +1.06% | +0.00% | +3.52% | 0 |
| RTX_5080 | 64 | both | 35 | +5.56% | +0.05% | +7.54% | 27 |
| RTX_5080 | 64 | mask | 35 | +2.05% | -0.76% | +5.19% | 3 |
| RTX_5080 | 64 | packed | 35 | +3.07% | +0.00% | +4.35% | 0 |

## Early experiments

The first two screens also include different cache precisions, geometries and accumulation modes. Report all complete cells. The rejected tiles run failed before its last shapes. The safe runs failed before timing began. See the run logs for every failure.

| Sample | GPU | Arm | Cells | Median | Worst | Best | >=5% |
|---|---|---|---:|---:|---:|---:|---:|
| fused | RTX_5080 | hybrid | 25 | +3.30% | +0.00% | +5.66% | 3 |
| fused | RTX_5080 | scale | 25 | -3.23% | -5.19% | +0.34% | 0 |
| fused | RTX_5080 | together | 25 | -1.61% | -8.75% | +0.00% | 0 |
| fused | RTX_5080 | visible | 25 | +1.82% | +0.00% | +5.29% | 2 |
| span | RTX_3090 | lane | 36 | -0.42% | -6.17% | +3.95% | 0 |
| span | RTX_3090 | warp | 36 | +0.02% | -2.74% | +5.22% | 1 |
| span | RTX_4060_Ti | lane | 42 | +0.92% | -8.88% | +7.28% | 2 |
| span | RTX_4060_Ti | warp | 42 | +0.86% | -5.94% | +5.26% | 3 |
| span | RTX_4080S | lane | 42 | +0.13% | -7.77% | +4.35% | 0 |
| span | RTX_4080S | warp | 42 | +0.04% | -5.24% | +5.15% | 2 |
| span | RTX_5080 | lane | 48 | +0.00% | -6.65% | +12.84% | 5 |
| span | RTX_5080 | warp | 48 | +0.00% | -6.69% | +13.19% | 5 |
| tiles | RTX_3060 | cached | 18 | -3.04% | -5.59% | +0.15% | 0 |
| tiles | RTX_3060 | owned | 18 | -0.95% | -2.27% | +0.56% | 0 |
| tiles | RTX_3060 | reg | 18 | -2.95% | -5.35% | +0.26% | 0 |
| tiles | RTX_3090 | cached | 18 | -3.81% | -5.92% | +0.73% | 0 |
| tiles | RTX_3090 | owned | 18 | -0.64% | -2.05% | +0.52% | 0 |
| tiles | RTX_3090 | reg | 18 | -3.44% | -5.30% | +0.87% | 0 |
| tiles | RTX_4080S | cached | 21 | -2.21% | -4.78% | +1.39% | 0 |
| tiles | RTX_4080S | owned | 21 | -0.93% | -7.26% | +2.62% | 0 |
| tiles | RTX_4080S | reg | 21 | -1.94% | -4.39% | +1.73% | 0 |
| tiles | RTX_5080 | cached | 12 | -3.06% | -8.70% | +1.28% | 0 |
| tiles | RTX_5080 | owned | 12 | -1.50% | -7.50% | +1.16% | 0 |
| tiles | RTX_5080 | reg | 12 | -2.17% | -8.67% | +1.53% | 0 |
| trunk | RTX_3090 | hybrid | 15 | +4.75% | +3.98% | +5.66% | 6 |
| trunk | RTX_3090 | scale | 15 | -1.16% | -1.73% | -0.86% | 0 |
| trunk | RTX_3090 | together | 15 | +0.37% | -2.14% | +0.73% | 0 |
| trunk | RTX_3090 | visible | 15 | +2.04% | -0.95% | +3.10% | 0 |
| trunk | RTX_4060_Ti | hybrid | 20 | +6.12% | +4.48% | +7.33% | 18 |
| trunk | RTX_4060_Ti | scale | 20 | +0.30% | -2.83% | +0.47% | 0 |
| trunk | RTX_4060_Ti | together | 20 | +1.74% | -0.36% | +2.59% | 0 |
| trunk | RTX_4060_Ti | visible | 20 | +2.81% | +0.86% | +5.20% | 2 |
| trunk | RTX_4080S | hybrid | 20 | +6.39% | +4.49% | +7.32% | 17 |
| trunk | RTX_4080S | scale | 20 | +0.37% | -2.79% | +0.51% | 0 |
| trunk | RTX_4080S | together | 20 | +1.75% | -2.23% | +2.63% | 0 |
| trunk | RTX_4080S | visible | 20 | +2.44% | +0.44% | +5.17% | 2 |
