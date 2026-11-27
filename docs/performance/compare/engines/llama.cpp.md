# NInferno against llama.cpp

[llama.cpp](https://github.com/ggml-org/llama.cpp) `v1.1.0` · [all comparisons](../README.md)

Every comparison with this engine: NInferno's ratio over it per measurement (above 1 NInferno is faster, **bold** slower). Inputs identical within a row ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.11 (0.36–1.41) · 28/31 | ×1.21 (1.03–1.69) · 31/31 | ×1.15 (1.04–1.86) · 28/28 | ×1.40 (1.14–1.97) · 27/27 | ×1.59 (1.14–2.58) · 21/21 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.20 (0.38–1.51) · 20/22 | ×1.48 (0.77–1.78) · 20/22 | ×1.46 (1.16–1.80) · 22/22 | ×1.56 (1.09–2.43) · 22/22 | ×2.00 (0.54–3.08) · 18/20 |

| GPU | Model | Weights | Speculation | KV | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.14 | ×1.16 | ×1.09 | ×1.20 | ×1.23 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.22 | ×1.17 | ×1.24 | ×1.33 | ×1.62 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×1.41 | ×1.36 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.11 | ×1.16 | ×1.15 | ×1.70 | ×2.11 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.28 | ×1.64 | ×1.66 | ×2.07 | ×2.45 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.22 | ×1.28 | ×1.30 | ×1.93 | ×2.52 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.46 | ×1.78 | ×1.80 | ×2.43 | ×3.08 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.16 | ×1.11 | ×1.13 | ×1.46 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.21 | ×1.34 | ×1.38 | ×1.23 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.21 | ×1.41 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.08 | ×1.10 | ×1.10 | ×1.37 | ×1.46 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.19 | ×1.53 | ×1.45 | ×1.63 | ×1.91 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.15 | ×1.21 | ×1.23 | ×1.67 | ×2.02 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.29 | ×1.66 | ×1.61 | ×1.88 | ×2.06 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.15 | ×1.07 | ×1.09 | ×1.20 | ×1.59 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.20 | ×1.17 | ×1.25 | ×1.35 | ×1.58 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×1.30 | ×1.34 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.18 | ×1.15 | ×1.17 | ×1.46 | ×1.95 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.36 | ×1.60 | ×1.55 | ×1.87 | ×2.05 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.25 | ×1.22 | ×1.26 | ×1.68 | ×1.95 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.51 | ×1.74 | ×1.75 | ×2.16 | ×2.43 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.13 | ×1.21 | ×1.15 | ×1.39 |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.26 | ×1.30 | ×1.36 | ×1.44 |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.11 | ×1.07 | ×1.07 | ×1.25 | ×1.30 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.20 | ×1.48 | ×1.36 | ×1.48 | ×2.03 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.21 | ×1.13 | ×1.15 | ×1.39 | ×1.50 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.33 | ×1.62 | ×1.51 | ×1.73 | ×1.88 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.14 | ×1.05 | ×1.06 | ×1.20 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.09 | ×1.05 | ×1.06 | ×1.14 | ×1.49 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.18 | ×1.24 | ×1.31 | ×1.39 | ×1.58 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.14 | ×1.10 | ×1.11 | ×1.28 | ×1.34 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.24 | ×1.54 | ×1.42 | ×1.58 | ×2.24 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.08 | ×1.03 | ×1.04 | ×1.16 | ×1.14 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.12 | ×1.13 | ×1.16 | ×1.09 |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.04 | ×1.34 | ×1.13 | ×1.40 | ×1.49 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.13 | ×1.52 | ×1.43 | ×1.54 | ×1.97 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.07 | ×1.55 | ×1.27 | ×1.62 | ×1.77 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.18 | ×1.71 | ×1.62 | ×1.58 | ×2.14 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.05 | ×1.13 | ×1.15 | ×1.74 |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.05 | ×1.07 | ×1.09 | ×1.19 | ×1.56 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.12 | ×1.23 | ×1.31 | ×1.22 | ×1.52 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.06 | ×1.50 | ×1.16 | ×1.35 | ×1.50 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.16 | ×1.27 | ×1.40 | ×1.22 | ×1.70 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.04 | ×1.69 | ×1.86 | ×1.97 |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.09 | ×1.10 | ×1.17 | ×1.60 | ×2.44 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.18 | ×1.35 | ×1.66 | ×1.61 | ×2.20 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.06 | ×1.44 | ×1.23 | ×1.77 | ×2.58 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.18 | ×1.48 | ×1.73 | ×1.90 | ×2.22 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | **×0.46** | ×1.39 | ×1.15 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | **×0.44** | ×1.33 | ×1.11 | ×1.38 | ×1.65 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | **×0.49** | **×0.91** | ×1.52 | ×1.27 | **×0.54** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | **×0.36** | ×1.44 | ×1.13 | ×1.64 | ×1.72 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | **×0.38** | **×0.77** | ×1.46 | ×1.25 | **×0.59** |

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>

<details><summary>Server flags of every row</summary>

```
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk bf16 -ctv bf16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk bf16 -ctv bf16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk f16 -ctv f16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 2048 -ub 2048 -np 4 -c 32768 -ctk bf16 -ctv bf16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 4 -c 32768 -ctk bf16 -ctv bf16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 2048 -ub 2048 -np 4 -c 32768 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 4 -c 32768 -ctk f16 -ctv f16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 65536 -ctk bf16 -ctv bf16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 65536 -ctk bf16 -ctv bf16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 65536 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 65536 -ctk f16 -ctv f16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
```

</details>
