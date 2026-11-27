# NInferno against ik_llama.cpp

[ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) `b945c312` · [all comparisons](../README.md)

Every comparison with this engine: NInferno's ratio over it per measurement (above 1 NInferno is faster, **bold** slower). Inputs identical within a row ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.35 (1.08–2.41) · 23/23 | ×1.22 (1.05–1.74) · 23/23 | ×1.19 (1.06–1.46) · 20/20 | ×2.51 (1.69–3.71) · 20/20 | ×3.76 (2.28–5.20) · 17/17 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×2.09 (1.43–3.64) · 16/16 | ×1.74 (1.38–2.26) · 16/16 | ×1.91 (1.42–2.40) · 16/16 | – | – |

| GPU | Model | Weights | Speculation | KV | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.47 | ×1.14 | ×1.15 | ×2.22 | ×3.05 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.76 | ×1.54 | ×1.63 |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×2.41 | ×1.74 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.50 | ×1.26 | ×1.26 | ×2.83 | ×3.95 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×2.46 | ×1.89 | ×1.98 |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.83 | ×1.43 | ×1.46 | ×3.71 | ×5.20 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×3.10 | ×2.26 | ×2.40 |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.23 | ×1.15 | ×1.18 | ×2.46 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.59 | ×1.38 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.29 | ×1.13 | ×1.14 | ×2.25 | ×3.16 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.84 | ×1.75 | ×1.76 |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.48 | ×1.22 | ×1.27 | ×2.94 | ×4.03 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×2.20 | ×1.97 | ×2.13 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.45 | ×1.10 | ×1.12 | ×1.83 | ×2.42 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.79 | ×1.38 | ×1.42 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×2.12 | ×1.43 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.59 | ×1.20 | ×1.21 | ×2.19 | ×2.98 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×2.87 | ×1.70 | ×1.79 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.88 | ×1.29 | ×1.33 | ×2.79 | ×3.82 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×3.64 | ×2.00 | ×2.21 |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.22 | ×1.29 | ×1.21 | ×2.25 |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.32 | ×1.18 | ×1.13 | ×1.69 | ×2.28 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.85 | ×1.40 | ×1.53 |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.53 | ×1.14 | ×1.18 | ×2.06 | ×2.73 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×2.27 | ×1.62 | ×1.73 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.21 | ×1.05 | ×1.06 | ×2.36 | ×3.13 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.23 | ×1.16 | ×1.17 | ×2.67 | ×3.76 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.73 | ×1.83 | ×1.92 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.35 | ×1.27 | ×1.30 | ×3.17 | ×4.34 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×2.03 | ×2.10 | ×2.26 |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.08 | ×1.27 | ×1.30 | ×2.79 |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.14 | ×1.10 | ×1.12 | ×2.41 | ×3.37 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.43 | ×1.74 | ×1.89 |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.22 | ×1.13 | ×1.17 | ×2.73 | ×3.80 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.57 | ×1.93 | ×2.19 |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.14 | ×1.23 | ×1.20 | ×2.55 | ×3.76 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×2.15 | ×1.60 | ×1.90 |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.18 | ×1.32 | ×1.29 | ×2.99 | ×4.27 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×2.59 | ×1.71 | ×2.16 |  |  |

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>

<details><summary>Server flags of every row</summary>

```
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk f16 -ctv f16 --jinja --spec-type mtp:n_max=3,n_min=3,p_min=0.0
-ngl 999 -fa on -b 2048 -ub 2048 -np 4 -c 32768 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 65536 -ctk f16 -ctv f16 --jinja
```

</details>
