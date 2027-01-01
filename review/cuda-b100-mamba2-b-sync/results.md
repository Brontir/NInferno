# Mamba2 scan replay

Each row is one GPU and one candidate. H64 G8, one sequence. Long means 256 tokens or more. Counts include cold and warm runs at every length of that geometry. Each case is the median of paired ratios. The comparison is measured current / candidate.

| Phase | GPU | Kernel | Long cold | Long warm | ≥1.05× | Below parity | Minimum |
|---|---|---|---:|---:|---:|---:|---:|
| held | RTX 3090 | ship | 1.2030× | 1.2081× | 23/24 | 0/24 | 1.0452× |
| held | RTX 4070 Ti | ship | 1.1423× | 1.1838× | 23/24 | 1/24 | 0.9718× |
| held | RTX 4080S | ship | 1.1784× | 1.2032× | 22/24 | 1/24 | 0.9527× |
| held | RTX 5070 Ti CUDA 12.8 | ship | 1.1386× | 1.1472× | 22/24 | 1/24 | 0.9471× |
| held | RTX 5070 Ti CUDA 13.4 | ship | 1.2116× | 1.2203× | 24/24 | 0/24 | 1.0719× |
| held | RTX 5080 CUDA 12.8 | ship | 1.1104× | 1.1744× | 19/24 | 1/24 | 0.9901× |
| held | RTX 5080 CUDA 13.4 | ship | 1.1828× | 1.2157× | 24/24 | 0/24 | 1.0947× |
