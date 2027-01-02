# GPU coverage of the primary set

The numbers are per-operation ratios from the confirmation grids. A dash means no confirmation in this row. It says nothing about support for this GPU. The per-card calculation follows each draft and is consistent with the case-weighted result in the [review index](README.md). [Download timings and sample counts](by-device.csv).

| Draft | 2080 Ti | 3060 | 3080 | 4060 Ti | 4070 Ti | 5060 Ti | 5070 Ti | 5080 | 5090 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [#2952](https://github.com/Brontir/NInferno/pull/2952) | 25.17× | 24.24× | – | 46.96× | – | – | – | – | 49.00× |
| [#2959](https://github.com/Brontir/NInferno/pull/2959) | – | – | 21.88× | 23.28× | – | – | – | 27.54× | – |
| [#2987](https://github.com/Brontir/NInferno/pull/2987) | 15.82× | – | 17.97× | 15.95× | – | – | – | 13.51× | 15.35× |
| [#2953](https://github.com/Brontir/NInferno/pull/2953) | 9.76× | 13.90× | – | 15.21× | – | – | – | – | 14.27× |
| [#2973](https://github.com/Brontir/NInferno/pull/2973) | – | 10.92× | 10.46× | 10.89× | – | – | – | 14.47× | 14.43× |
| [#2963](https://github.com/Brontir/NInferno/pull/2963) | 16.13× | – | 15.05× | 11.47× | – | – | – | 5.54× | 10.45× |
| [#2957](https://github.com/Brontir/NInferno/pull/2957) | – | 3.49× | 8.34× | 11.02× | – | – | – | 19.68× | 21.70× |
| [#2989](https://github.com/Brontir/NInferno/pull/2989) | – | 9.11× | 9.54× | 9.67× | 9.32× | – | – | 9.91× | 9.65× |
| [#2985](https://github.com/Brontir/NInferno/pull/2985) | – | 9.34× | 6.59× | 10.45× | – | – | – | 9.93× | 9.77× |
| [#2964](https://github.com/Brontir/NInferno/pull/2964) | 13.69× | – | 12.35× | 8.63× | – | – | – | 4.61× | 8.30× |
| [#2962](https://github.com/Brontir/NInferno/pull/2962) | – | 14.37× | – | 9.01× | – | – | – | 4.35× | 3.20× |
| [#2980](https://github.com/Brontir/NInferno/pull/2980) | – | 7.66× | 5.74× | 8.65× | – | – | – | 3.75× | – |
| [#2982](https://github.com/Brontir/NInferno/pull/2982) | – | 6.65× | 4.56× | 6.24× | – | – | – | 5.96× | 5.92× |
| [#2971](https://github.com/Brontir/NInferno/pull/2971) | 4.38× | 5.67× | 5.57× | 5.84× | 5.63× | – | – | 4.97× | 3.83× |
| [#2958](https://github.com/Brontir/NInferno/pull/2958) | – | – | – | 5.09× | – | – | – | 4.61× | 4.56× |
| [#2961](https://github.com/Brontir/NInferno/pull/2961) | – | 4.74× | 4.57× | – | – | – | – | 4.68× | 4.37× |
| [#2956](https://github.com/Brontir/NInferno/pull/2956) | – | 3.89× | – | 4.33× | – | – | – | 5.05× | 4.99× |
| [#2984](https://github.com/Brontir/NInferno/pull/2984) | 4.83× | – | – | 4.56× | – | – | – | 4.19× | 4.09× |
| [#2960](https://github.com/Brontir/NInferno/pull/2960) | – | 4.98× | 5.28× | – | – | – | – | 3.59× | 3.45× |
| [#2988](https://github.com/Brontir/NInferno/pull/2988) | – | 3.74× | – | 3.36× | – | – | – | 4.24× | 4.31× |
| [#2986](https://github.com/Brontir/NInferno/pull/2986) | – | – | – | – | – | 5.66× | 4.41× | 3.76× | 2.23× |
| [#2974](https://github.com/Brontir/NInferno/pull/2974) | – | 2.61× | 3.94× | 2.92× | – | – | – | 4.55× | 4.75× |
| [#2983](https://github.com/Brontir/NInferno/pull/2983) | – | – | 3.70× | 3.06× | 3.50× | – | – | 3.82× | 4.22× |
| [#2949](https://github.com/Brontir/NInferno/pull/2949) | – | – | 3.65× | 3.22× | 3.58× | – | – | 3.70× | 4.05× |
| [#2990](https://github.com/Brontir/NInferno/pull/2990) | – | 2.07× | – | 2.86× | – | – | – | 4.67× | 5.46× |
| **Drafts** | 7 | 16 | 16 | 22 | 4 | 1 | 1 | 23 | 23 |
| **Cases** | 1008 | 3191 | 3296 | 3771 | 690 | 88 | 88 | 4325 | 4469 |

Board coverage varies substantially. The two additional Blackwell variants were used for the materialized GDN path. A fast aggregate does not imply 3× on every GPU.
