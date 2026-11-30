# NInferno against NInferno int8

[NInferno int8](https://github.com/Brontir/NInferno/blob/master/docs/cli.md) `f48e9962` · [all comparisons](../README.md)

Every comparison with this engine: NInferno's ratio over it per measurement (above 1 NInferno is faster, **bold** slower). Inputs identical within a row ([rules](../README.md)).

| Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---:|---:|---:|---:|---:|
| off | **×1.00** (0.57–2.31) · 40/115 | **×1.00** (0.99–1.08) · 34/115 | ×1.00 (0.99–1.10) · 37/115 | **×1.00** (0.98–1.06) · 29/100 | **×1.00** (0.98–1.05) · 46/100 |
| off, long answers | – | – | ×1.00 (0.99–1.02) · 28/75 | **×1.00** (1.00–1.00) · 15/71 | **×1.00** (0.99–1.01) · 27/71 |
| mtp ×3 | **×1.00** (0.99–2.29) · 32/89 | **×1.00** (0.95–1.06) · 24/89 | **×1.00** (0.98–1.06) · 30/89 | ×1.00 (0.95–1.18) · 41/78 | ×1.00 (0.96–1.60) · 47/78 |

| GPU | Model | Weights | Speculation | KV | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | off | 16 | ×2.10 | ×1.00 | ×1.00 | ×1.01 | ×1.02 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | 16 | ×2.09 | ×1.01 | ×1.01 | ×1.18 | ×1.35 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | **×0.99** | ×1.00 | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | **×1.00** | **×1.00** | ×1.00 | **×1.00** | **×0.99** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | AWQ | off | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | ×1.00 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | NVFP4 | off | 16 | ×1.41 | ×1.08 | ×1.10 | ×1.03 | **×1.00** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | NVFP4 | mtp ×3 | 16 | ×1.40 | **×1.00** | ×1.01 | **×0.95** | **×0.97** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | **×1.00** | ×1.00 | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off, long answers | 16 |  |  | ×1.00 | ×1.00 | ×1.00 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | 16 | ×1.00 | ×1.00 | ×1.00 | ×1.01 | ×1.01 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | ×2.31 | ×1.01 | ×1.01 | ×1.01 | ×1.01 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×2.29 | **×0.95** | ×1.01 | ×1.07 | ×1.60 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | ×1.01 | ×1.00 | ×1.00 | ×1.00 | **×1.00** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.00 | **×1.00** | **×1.00** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | **×1.00** | ×1.00 | **×1.00** | **×0.99** | **×0.99** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.00 | **×1.00** | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | ×1.00 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | **×1.00** | ×1.00 | **×1.00** | ×1.00 | **×1.00** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | **×0.99** | **×1.00** | **×1.00** | ×1.00 | **×1.00** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×0.99** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | **×0.99** | **×1.00** | **×1.00** | ×1.00 | ×1.01 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.00 | **×1.00** | ×1.00 | **×1.00** | **×1.00** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.02 | ×1.00 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.01 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | ×1.00 | ×1.00 | ×1.00 | ×1.00 | **×1.00** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.00 | **×1.00** | **×1.00** |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | **×0.99** | **×1.00** | **×1.00** | **×1.00** | ×1.01 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.00 | ×1.00 | **×1.00** |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.00 | ×1.00 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | **×1.00** | **×1.00** | **×0.99** | ×1.00 | **×1.00** |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | ×2.14 | ×1.02 | ×1.03 | ×1.02 | ×1.02 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×2.13 | **×0.98** | ×1.02 | ×1.01 | ×1.34 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | **×1.00** | ×1.00 | ×1.00 | **×1.00** | **×1.00** |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | **×1.00** | **×1.00** | ×1.00 | **×1.00** | **×1.00** |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.00 | ×1.01 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.00 | ×1.00 | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | **×1.00** | ×1.00 | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | **×1.00** |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.00 | ×1.00 | **×1.00** | ×1.00 | ×1.01 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.00 | ×1.00 | **×1.00** | **×1.00** | **×1.00** |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | **×0.98** |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | **×1.00** | **×1.00** | ×1.00 | **×1.00** | **×1.00** |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | **×0.99** | **×1.00** | **×1.00** | **×1.00** | ×1.01 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | **×1.00** | ×1.00 | ×1.00 | **×1.00** | **×1.00** |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | **×1.00** | **×1.00** | ×1.00 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.00 | ×1.00 | ×1.00 | **×0.99** | ×1.00 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | **×1.00** | **×1.00** | ×1.00 | ×1.00 | **×1.00** |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | **×1.00** | **×1.00** | ×1.00 | **×1.00** | **×1.00** |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.00 | **×1.00** | ×1.00 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.01 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | off | 16 | ×1.00 | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | ×1.01 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.00 | **×1.00** | ×1.00 | **×1.00** | ×1.00 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.00 | ×1.00 | **×1.00** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | **×1.00** | ×1.00 | **×1.00** | **×1.00** | ×1.01 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.00 | ×1.00 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off, long answers | 16 |  |  | ×1.00 | **×1.00** | ×1.00 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.00 | **×1.00** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.00 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×1.00 | ×1.00 | ×1.01 | ×1.00 | ×1.01 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | **×1.00** | ×1.00 | ×1.00 | ×1.00 | **×1.00** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | **×1.00** | **×1.00** | ×1.00 | **×1.00** | ×1.00 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.00 | **×1.00** | ×1.00 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.00 | **×1.00** | **×1.00** | ×1.01 | ×1.01 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×0.99** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | **×0.98** | ×1.00 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.00 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.00 | ×1.00 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.02 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | **×1.00** | ×1.00 | ×1.00 | **×1.00** | ×1.00 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | **×1.00** | **×1.00** | ×1.00 | **×0.99** | **×1.00** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.00 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | **×1.00** | ×1.00 | **×1.00** | **×1.00** | ×1.01 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | ×1.00 | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | **×1.00** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | **×1.00** | ×1.00 | ×1.01 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.01 | ×1.01 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | **×1.00** | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.00 | ×1.00 | ×1.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.00 | ×1.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 16 |  |  | **×1.00** | ×1.00 | **×1.00** |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.06 | ×1.05 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×1.00 | ×1.06 | ×1.06 | **×0.99** | ×1.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | **×1.00** | **×1.00** | ×1.00 | **×1.00** | **×1.00** |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.00 | ×1.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | **×1.00** | ×1.00 | **×1.00** |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.00 | ×1.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | **×1.00** | ×1.00 | ×1.00 | ×1.00 | **×1.00** |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.00 | **×1.00** | **×1.00** |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.00 | ×1.00 | **×1.00** | ×1.00 | ×1.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | **×1.00** | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.00 | **×1.00** | ×1.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.00 | ×1.00 | **×1.00** | ×1.00 | **×1.00** |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.00 | ×1.00 | ×1.00 | ×1.00 | **×1.00** |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.00 | ×1.00 | **×1.00** |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×1.00 | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.00 | **×1.00** | ×1.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | **×0.99** |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.00 | ×1.00 | ×1.00 | ×1.00 | **×1.00** |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.00 | ×1.00 | **×1.00** |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.00 | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | **×1.00** | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.00 | ×1.00 | **×1.00** |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.00 | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | **×1.00** | **×1.00** | ×1.00 | ×1.00 | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.00 | **×1.00** | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | 16 | **×1.00** | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | 16 | **×1.00** | ×1.00 | ×1.00 | **×1.00** | ×1.02 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×1.00 | **×1.00** | ×1.00 | **×1.00** | **×0.99** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.00 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.00 | **×1.00** | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | **×1.00** | ×1.00 | **×1.00** | ×1.00 | ×1.01 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.00 | **×1.00** | ×1.00 | **×1.00** | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.00 | ×1.00 | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | **×1.00** | ×1.00 | ×1.00 | ×1.00 | **×0.99** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | **×1.00** | ×1.00 | ×1.00 | **×1.00** | ×1.00 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.00 | ×1.00 | ×1.00 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | **×1.00** | ×1.00 | ×1.00 | ×1.01 | **×0.96** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | **×1.00** | ×1.00 | ×1.00 | **×1.00** | ×1.00 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.00 | ×1.00 | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | **×1.00** | **×1.00** | ×1.00 | ×1.00 | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.00 | ×1.00 | ×1.00 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | **×1.00** | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | **×1.00** | ×1.00 | ×1.00 | ×1.00 | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.00 | ×1.00 | ×1.00 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | **×1.00** | ×1.00 | **×1.00** | ×1.00 | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | ×1.00 | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | **×1.00** | **×1.00** | ×1.00 | **×1.00** | ×1.00 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | **×1.00** | **×1.00** | ×1.00 | **×1.00** | **×0.99** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | off | 16 | ×1.01 | ×1.02 | ×1.02 | **×0.99** | **×0.99** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | 16 | ×1.00 | **×0.99** | **×0.98** | ×1.00 | **×1.00** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | **×1.00** | ×1.00 | ×1.00 | **×1.00** | **×1.00** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.00 | **×1.00** | ×1.00 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.01 | ×1.02 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×1.00 | **×1.00** | ×1.00 | ×1.00 | ×1.00 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off, long answers | 16 |  |  | ×1.00 | **×1.00** | ×1.00 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | 16 | ×1.00 | ×1.00 | ×1.00 | **×0.99** | ×1.01 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | ×1.00 | ×1.02 | ×1.02 | **×0.98** | **×0.98** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×1.01 | **×0.99** | **×1.00** | ×1.00 | **×0.99** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | ×1.00 | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.00 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.00 | **×1.00** | ×1.00 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | **×0.99** | **×1.00** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.00 | ×1.00 | **×1.00** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.00 | **×0.99** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.00 | **×1.00** | **×1.00** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.02 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.00 | **×1.00** | **×1.00** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.00 | **×0.99** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | **×1.00** | **×1.00** | ×1.00 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | **×1.00** | **×1.00** | ×1.00 | **×1.00** | **×0.99** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.00 | **×1.00** | ×1.00 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | **×1.00** | **×1.00** | ×1.00 | **×1.00** | **×1.00** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | **×1.00** | ×1.00 | ×1.00 | **×1.00** | ×1.00 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | **×0.99** | **×1.00** | **×1.00** | **×1.00** | **×0.99** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.00 | **×1.00** | **×1.00** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | **×1.00** | **×1.00** | ×1.00 | **×1.00** | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | **×0.99** | **×0.99** | **×0.99** | **×1.00** | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | **×0.99** | **×1.00** | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | **×1.00** | ×1.00 | ×1.00 | **×1.00** | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 16 |  |  | **×1.00** | ×1.00 | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | ×1.00 | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×1.00 | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | ×1.00 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.00 | **×1.00** | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.01 | ×1.00 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.00 | **×1.00** | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.00 | ×1.00 | **×1.00** | ×1.01 | ×1.00 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | ×1.00 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.00 | ×1.00 | ×1.00 | ×1.00 | ×1.01 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | **×1.00** | ×1.00 | **×1.00** | ×1.00 | ×1.00 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.00 | **×1.00** | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | ×1.01 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.00 | **×1.00** | **×1.00** | **×1.00** | ×1.00 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | ×1.01 | **×0.97** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.00 | ×1.00 | ×1.00 | ×1.00 | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.00 | ×1.00 | ×1.00 | **×0.99** | ×1.01 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | ×1.00 | **×1.00** | ×1.00 | ×1.00 | ×1.00 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.00 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.00 | **×1.00** | **×1.00** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | **×0.99** | **×1.00** | **×1.00** | **×0.99** | **×0.98** |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | **×0.99** | **×0.99** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×1.00 | **×1.00** | **×1.00** | ×1.00 | ×1.02 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | **×1.00** | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×1.00** |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | **×0.99** | **×1.00** | **×0.99** | **×1.00** | **×1.00** |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | ×1.00 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.00 | **×1.00** | **×1.00** |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.00 | ×1.00 | **×1.00** | ×1.01 | ×1.00 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | **×1.00** | **×1.00** | ×1.00 | **×1.00** | ×1.00 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.00 | ×1.00 | ×1.01 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.00 | ×1.00 | **×1.00** | ×1.00 | **×0.99** |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.00 | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.00 | ×1.00 | ×1.00 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 |  |  |  | **×1.00** | **×0.99** |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.00 | ×1.00 | ×1.00 | ×1.00 | ×1.00 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.00 | ×1.00 | ×1.01 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | ×1.01 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.00 | ×1.00 | ×1.00 | **×1.00** | ×1.00 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.00 | ×1.00 | ×1.00 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.00 | **×1.00** | ×1.00 | ×1.00 | ×1.01 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | **×1.00** | **×1.00** | **×1.00** | **×1.00** | **×1.00** |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | **×0.99** | **×0.99** | **×0.99** | **×1.00** | **×0.99** |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | **×1.00** | **×1.00** | **×0.99** |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** | **×0.99** | **×1.00** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | off | 16 | **×0.99** | ×1.00 | ×1.00 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | 16 | **×0.99** | ×1.00 | **×0.99** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | **×0.99** | ×1.00 | **×0.99** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.02 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | **×0.99** | **×1.00** | ×1.00 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | AWQ | off | 16 | **×0.57** | **×1.00** | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | NVFP4 | off | 16 | **×0.99** | **×1.00** | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | NVFP4 | mtp ×3 | 16 | **×0.99** | **×1.00** | ×1.00 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | **×1.00** | **×1.00** | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | 16 | **×1.00** | ×1.00 | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | **×1.00** | ×1.00 | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | **×0.99** | ×1.00 | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | **×0.99** | ×1.00 | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | **×0.99** | **×1.00** | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.00 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | **×0.99** | **×1.00** | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | **×1.00** | ×1.00 | ×1.00 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.00 | **×1.00** | ×1.00 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | **×1.00** | **×1.00** | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | **×0.99** | **×1.00** | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | **×1.00** | ×1.00 | ×1.00 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.00 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | **×1.00** | ×1.00 | ×1.00 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | **×1.00** | **×1.00** | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.00 | ×1.00 | ×1.00 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | **×1.00** | ×1.00 | ×1.00 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | **×1.00** | **×1.00** | **×1.00** |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.00 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | **×1.00** | **×1.00** | **×1.00** |  |  |

<sub>Measured 2026-11-28 – 2026-11-30 · [methodology](../../methodology.md)</sub>

<details><summary>Server flags of every row</summary>

```
--quant Q4_K_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant Q4_K_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q4_K_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q4_K_M --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant Q4_K_M --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q4_K_M --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q4_K_S --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant Q4_K_S --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q4_K_S --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q4_K_S --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant Q4_K_S --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q4_K_S --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q6_K --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant Q6_K --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q6_K --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q6_K --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant Q6_K --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q6_K --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q8_0 --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant Q8_0 --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q8_0 --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q8_0 --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant Q8_0 --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant Q8_0 --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-IQ2_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant UD-IQ2_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-IQ2_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-IQ2_M --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant UD-IQ2_M --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-IQ2_M --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-IQ2_XXS --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant UD-IQ2_XXS --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-IQ2_XXS --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-IQ3_XXS --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant UD-IQ3_XXS --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-IQ3_XXS --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-IQ3_XXS --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant UD-IQ3_XXS --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-IQ3_XXS --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-Q4_K_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant UD-Q4_K_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-Q4_K_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-Q4_K_M --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant UD-Q4_K_M --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-Q4_K_M --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-Q4_K_XL --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant UD-Q4_K_XL --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-Q4_K_XL --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-Q4_K_XL --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--quant UD-Q4_K_XL --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--quant UD-Q4_K_XL --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--recipe qwen3_5_published --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--recipe qwen3_5_published --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--recipe qwen3_5_published --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
--recipe qwen3_5_published --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations int8
--recipe qwen3_5_published --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations int8
--recipe qwen3_5_published --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations int8
```

</details>
