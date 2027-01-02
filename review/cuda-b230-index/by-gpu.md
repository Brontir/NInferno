# Primary measurements by GPU

224 of 226 measured PR and GPU pairs reached 1.05× on average. For 48 of 50 drafts every measured GPU reached this threshold. Individual shapes can still regress. [Before and after timings, case counts, slow cases and minimum ratios](by-gpu.csv).

Cells show the stricter statistic when the kit reports it and paired speedup otherwise. When several confirmation sweeps cover the same GPU, the cell takes a case-count weighted geometric mean of the published ratios. Source ratios are rounded. An empty cell has no primary timing on that card. Screening, controls, consumer benchmarks and extra runs are excluded. Values below 1.05× appear in bold.

## Pairs below 1.05×

| PR | GPU | Before µs | After µs | Ratio | Measure | ≥1.05× | Slower | Worst |
|---|---|---:|---:|---:|---|---:|---:|---:|
| [#2826](https://github.com/Brontir/NInferno/pull/2826) | RTX 4090 | 2.251 | 2.163 | 1.042× | paired | 31/134 | 0 | 1.000× |
| [#2833](https://github.com/Brontir/NInferno/pull/2833) | RTX 4090 | 4.865 | 4.612 | 1.042× | strict | 86/250 | 57 | 0.884× |

## All measured pairs

| PR | 2080 Ti | 3060 | 3070 | 3080 | 4060 Ti | 4070 Ti | 4090 | 5060 Ti | 5070 Ti | 5080 | 5090 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [#2782](https://github.com/Brontir/NInferno/pull/2782) |  | 1.942 |  |  | 1.917 |  |  |  |  | 2.000 |  |
| [#2783](https://github.com/Brontir/NInferno/pull/2783) | 1.198 |  |  | 1.213 |  | 1.211 |  |  |  | 1.271 | 1.231 |
| [#2784](https://github.com/Brontir/NInferno/pull/2784) | 1.099 |  |  | 1.111 |  | 1.099 |  |  |  | 1.109 | 1.108 |
| [#2785](https://github.com/Brontir/NInferno/pull/2785) |  | 1.187 |  | 1.135 | 1.157 |  |  |  | 1.216 | 1.184 |  |
| [#2786](https://github.com/Brontir/NInferno/pull/2786) |  |  | 1.058 |  |  | 1.072 | 1.085 |  |  |  | 1.077 |
| [#2787](https://github.com/Brontir/NInferno/pull/2787) |  |  | 1.164 | 1.137 | 1.172 |  |  |  |  | 1.110 | 1.093 |
| [#2788](https://github.com/Brontir/NInferno/pull/2788) |  |  | 1.096 | 1.082 | 1.198 |  |  |  |  | 1.201 | 1.058 |
| [#2789](https://github.com/Brontir/NInferno/pull/2789) |  |  |  |  | 1.231 |  |  |  | 1.211 | 1.185 |  |
| [#2790](https://github.com/Brontir/NInferno/pull/2790) |  |  |  |  |  |  |  | 1.351 | 1.346 | 1.333 | 1.310 |
| [#2791](https://github.com/Brontir/NInferno/pull/2791) |  |  |  | 1.298 | 1.308 |  | 1.306 |  |  | 1.408 | 1.379 |
| [#2792](https://github.com/Brontir/NInferno/pull/2792) |  |  |  | 1.058 | 1.052 |  | 1.057 |  |  | 1.075 | 1.077 |
| [#2793](https://github.com/Brontir/NInferno/pull/2793) |  | 3.876 |  |  | 3.518 |  |  |  | 2.603 |  |  |
| [#2794](https://github.com/Brontir/NInferno/pull/2794) |  |  | 1.502 | 1.447 | 1.508 |  |  |  |  | 1.580 | 1.910 |
| [#2795](https://github.com/Brontir/NInferno/pull/2795) |  |  | 1.082 | 1.088 |  | 1.092 |  |  | 1.077 |  | 1.117 |
| [#2796](https://github.com/Brontir/NInferno/pull/2796) |  |  |  | 1.801 |  | 1.806 |  |  | 1.447 |  |  |
| [#2798](https://github.com/Brontir/NInferno/pull/2798) |  | 1.164 | 1.134 | 1.135 | 1.125 |  |  |  |  | 1.149 | 1.140 |
| [#2799](https://github.com/Brontir/NInferno/pull/2799) |  | 1.243 |  |  |  | 1.293 |  |  |  | 1.321 |  |
| [#2800](https://github.com/Brontir/NInferno/pull/2800) |  | 1.873 |  |  |  | 2.172 |  |  |  | 2.180 |  |
| [#2801](https://github.com/Brontir/NInferno/pull/2801) |  | 1.685 |  |  |  | 1.542 |  |  |  | 1.453 |  |
| [#2802](https://github.com/Brontir/NInferno/pull/2802) |  | 1.722 | 1.557 | 1.454 |  |  |  |  |  | 1.295 | 1.108 |
| [#2803](https://github.com/Brontir/NInferno/pull/2803) |  |  |  | 1.419 | 1.314 |  |  |  | 1.320 |  | 1.386 |
| [#2805](https://github.com/Brontir/NInferno/pull/2805) |  | 1.316 | 1.335 | 1.329 | 1.393 |  |  |  |  | 1.426 | 1.382 |
| [#2806](https://github.com/Brontir/NInferno/pull/2806) |  |  | 1.501 |  | 1.472 |  |  |  | 1.338 |  |  |
| [#2807](https://github.com/Brontir/NInferno/pull/2807) |  |  |  | 1.180 | 1.181 |  |  |  |  | 1.086 | 1.115 |
| [#2808](https://github.com/Brontir/NInferno/pull/2808) |  |  |  | 1.197 | 1.228 |  |  |  |  | 1.194 | 1.114 |
| [#2810](https://github.com/Brontir/NInferno/pull/2810) |  | 1.094 |  | 1.085 | 1.082 |  |  |  |  | 1.069 | 1.078 |
| [#2811](https://github.com/Brontir/NInferno/pull/2811) |  | 1.123 | 1.093 | 1.120 | 1.244 | 1.232 |  |  | 1.258 | 1.244 | 1.187 |
| [#2812](https://github.com/Brontir/NInferno/pull/2812) |  | 1.092 | 1.090 | 1.087 |  |  |  |  |  |  |  |
| [#2813](https://github.com/Brontir/NInferno/pull/2813) |  |  | 1.366 |  |  | 1.287 |  |  | 1.315 | 1.268 | 1.187 |
| [#2814](https://github.com/Brontir/NInferno/pull/2814) |  |  |  | 1.101 | 1.089 |  |  |  |  | 1.102 | 1.076 |
| [#2815](https://github.com/Brontir/NInferno/pull/2815) |  |  |  |  | 1.181 |  |  |  | 1.269 | 1.255 |  |
| [#2816](https://github.com/Brontir/NInferno/pull/2816) |  | 1.557 |  | 1.520 | 1.478 |  |  |  |  | 1.407 |  |
| [#2817](https://github.com/Brontir/NInferno/pull/2817) |  | 1.369 |  | 1.401 | 1.172 |  |  |  |  | 1.514 |  |
| [#2818](https://github.com/Brontir/NInferno/pull/2818) |  | 1.280 | 1.352 |  | 1.406 |  |  |  | 1.182 | 1.139 |  |
| [#2819](https://github.com/Brontir/NInferno/pull/2819) |  |  |  | 1.052 |  | 1.080 | 1.065 |  |  |  | 1.081 |
| [#2820](https://github.com/Brontir/NInferno/pull/2820) |  | 1.774 | 1.808 | 1.924 | 1.970 | 1.980 | 2.053 |  | 2.392 | 2.391 | 2.456 |
| [#2821](https://github.com/Brontir/NInferno/pull/2821) |  | 1.850 |  |  |  |  | 1.478 |  | 1.928 |  | 1.388 |
| [#2822](https://github.com/Brontir/NInferno/pull/2822) |  |  |  |  | 1.215 | 1.207 | 1.229 |  |  |  |  |
| [#2823](https://github.com/Brontir/NInferno/pull/2823) |  | 1.421 |  | 1.416 | 1.402 |  |  |  |  |  | 1.582 |
| [#2824](https://github.com/Brontir/NInferno/pull/2824) |  |  |  | 1.074 | 1.091 |  | 1.092 |  |  | 1.104 | 1.097 |
| [#2825](https://github.com/Brontir/NInferno/pull/2825) |  |  |  | 1.119 | 1.116 |  | 1.123 |  |  | 1.104 | 1.102 |
| [#2826](https://github.com/Brontir/NInferno/pull/2826) |  | 1.069 | 1.076 | 1.065 | 1.102 | 1.081 | **1.042** |  | 1.124 | 1.109 | 1.076 |
| [#2827](https://github.com/Brontir/NInferno/pull/2827) |  | 1.144 |  | 1.134 | 1.130 |  |  |  |  | 1.188 |  |
| [#2828](https://github.com/Brontir/NInferno/pull/2828) |  |  |  | 1.483 | 1.938 |  |  |  |  | 1.386 | 1.144 |
| [#2829](https://github.com/Brontir/NInferno/pull/2829) |  |  |  | 1.301 | 1.612 |  |  |  |  | 1.311 | 1.108 |
| [#2830](https://github.com/Brontir/NInferno/pull/2830) |  | 1.258 |  | 1.320 | 1.381 |  | 1.090 |  |  | 1.135 | 1.080 |
| [#2831](https://github.com/Brontir/NInferno/pull/2831) |  | 1.261 |  | 1.360 |  | 1.395 |  |  |  | 1.312 | 1.325 |
| [#2832](https://github.com/Brontir/NInferno/pull/2832) |  |  |  | 1.259 | 1.261 |  |  |  |  | 1.163 | 1.153 |
| [#2833](https://github.com/Brontir/NInferno/pull/2833) |  | 1.125 |  |  |  |  | **1.042** |  | 1.185 |  | 1.087 |
| [#2834](https://github.com/Brontir/NInferno/pull/2834) |  | 1.199 |  | 1.190 |  | 1.171 |  |  |  | 1.135 | 1.139 |
