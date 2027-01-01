# Mamba2 token-order scan replay

Each row is one GPU and one candidate. H64 G8, one sequence. Long means 256 tokens or more. The tails screening phase includes the General form. The expanded variants include the General kernel. Counts include cold and warm runs at every length of that geometry. Each case is the median of paired ratios. The comparison is measured current / candidate.

| Phase | GPU | Kernel | Long cold | Long warm | ≥1.05× | Below parity | Minimum |
|---|---|---|---:|---:|---:|---:|---:|
| pilot | RTX 3090 | v2 | 1.5606× | 1.5745× | 18/18 | 0/18 | 1.3133× |
| pilot | RTX 3090 | v4 | 1.5554× | 1.5753× | 18/18 | 0/18 | 1.2980× |
| pilot | RTX 3090 | pair | 1.6167× | 1.6373× | 18/18 | 0/18 | 1.2838× |
| pilot | RTX 3090 | packed | 1.6093× | 1.6211× | 18/18 | 0/18 | 1.2987× |
| pilot | RTX 4070 Ti | v2 | 1.5564× | 1.5734× | 18/18 | 0/18 | 1.2300× |
| pilot | RTX 4070 Ti | v4 | 1.5693× | 1.5838× | 18/18 | 0/18 | 1.1981× |
| pilot | RTX 4070 Ti | pair | 1.5370× | 1.5519× | 18/18 | 0/18 | 1.1972× |
| pilot | RTX 4070 Ti | packed | 1.5853× | 1.5987× | 18/18 | 0/18 | 1.1830× |
| pilot | RTX 5070 Ti | v2 | 1.5707× | 1.5887× | 18/18 | 0/18 | 1.2739× |
| pilot | RTX 5070 Ti | v4 | 1.6778× | 1.6981× | 18/18 | 0/18 | 1.3283× |
| pilot | RTX 5070 Ti | pair | 1.5914× | 1.6049× | 18/18 | 0/18 | 1.2776× |
| pilot | RTX 5070 Ti | packed | 1.5772× | 1.5985× | 18/18 | 0/18 | 1.2735× |
| pilot | RTX 5080 | v2 | 1.5769× | 1.5906× | 18/18 | 0/18 | 1.2135× |
| pilot | RTX 5080 | v4 | 1.6842× | 1.6991× | 18/18 | 0/18 | 1.3664× |
| pilot | RTX 5080 | pair | 1.5915× | 1.6047× | 18/18 | 0/18 | 1.1978× |
| pilot | RTX 5080 | packed | 1.5842× | 1.6003× | 18/18 | 0/18 | 1.1893× |
| tails | RTX 3090 | aligned | 0.9986× | 0.9982× | 0/32 | 15/32 | 0.9820× |
| tails | RTX 3090 | v4 | 1.5032× | 1.5154× | 32/32 | 0/32 | 1.0677× |
| tails | RTX 3090 | packed | 1.4765× | 1.4860× | 31/32 | 0/32 | 1.0445× |
| tails | RTX 3090 | padded | 1.4778× | 1.4919× | 32/32 | 0/32 | 1.0606× |
| tails | RTX 4070 Ti | aligned | 0.9978× | 0.9980× | 0/32 | 17/32 | 0.9867× |
| tails | RTX 4070 Ti | v4 | 1.4549× | 1.4694× | 31/32 | 0/32 | 1.0351× |
| tails | RTX 4070 Ti | packed | 1.4502× | 1.4612× | 30/32 | 0/32 | 1.0376× |
| tails | RTX 4070 Ti | padded | 1.4487× | 1.4610× | 31/32 | 0/32 | 1.0492× |
| tails | RTX 4080S | aligned | 0.9985× | 0.9984× | 0/32 | 15/32 | 0.9682× |
| tails | RTX 4080S | v4 | 1.5041× | 1.5209× | 31/32 | 0/32 | 1.0244× |
| tails | RTX 4080S | packed | 1.4661× | 1.4815× | 30/32 | 0/32 | 1.0438× |
| tails | RTX 4080S | padded | 1.4667× | 1.4816× | 30/32 | 0/32 | 1.0021× |
| tails | RTX 5070 Ti | aligned | 1.0000× | 0.9999× | 0/32 | 20/32 | 0.9932× |
| tails | RTX 5070 Ti | v4 | 1.6058× | 1.6571× | 32/32 | 0/32 | 1.2483× |
| tails | RTX 5070 Ti | packed | 1.4455× | 1.4537× | 32/32 | 0/32 | 1.0848× |
| tails | RTX 5070 Ti | padded | 1.4458× | 1.4536× | 32/32 | 0/32 | 1.0792× |
| tails | RTX 5080 | aligned | 0.9998× | 0.9994× | 0/32 | 10/32 | 0.9848× |
| tails | RTX 5080 | v4 | 1.6077× | 1.6861× | 32/32 | 0/32 | 1.1967× |
| tails | RTX 5080 | packed | 1.4384× | 1.4506× | 31/32 | 0/32 | 1.0013× |
| tails | RTX 5080 | padded | 1.4359× | 1.4493× | 31/32 | 1/32 | 0.9921× |
| expanded | RTX 3090 | ship | 1.5109× | 1.5169× | 38/40 | 0/40 | 1.0391× |
| expanded | RTX 4070 Ti | ship | 1.4917× | 1.5005× | 38/40 | 0/40 | 1.0377× |
| expanded | RTX 4080S | ship | 1.5060× | 1.5187× | 35/40 | 1/40 | 0.9559× |
| vector | RTX 3090 | ship | 1.5265× | 1.5349× | 39/40 | 0/40 | 1.0488× |
| vector | RTX 4070 Ti | ship | 1.4938× | 1.5032× | 40/40 | 0/40 | 1.0580× |
| vector | RTX 4080S | ship | 1.5256× | 1.5405× | 38/40 | 0/40 | 1.0000× |
