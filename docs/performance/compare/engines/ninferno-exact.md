# NInferno against NInferno exact

[NInferno exact](https://github.com/Brontir/NInferno/blob/master/docs/cli.md) `f48e9962` · [all comparisons](../README.md)

Every comparison with this engine: NInferno's ratio over it per measurement (above 1 NInferno is faster, **bold** slower). Inputs identical within a row ([rules](../README.md)).

| Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---:|---:|---:|---:|---:|
| off | ×2.73 (0.40–12.56) · 134/135 | ×2.09 (1.03–15.66) · 135/135 | ×1.15 (1.01–6.68) · 135/135 | ×1.13 (1.01–4.48) · 114/114 | ×1.12 (1.00–3.44) · 111/111 |
| off, long answers | – | – | ×1.18 (1.03–5.04) · 61/61 | ×1.17 (1.02–4.54) · 59/59 | ×1.15 (1.03–3.52) · 56/56 |
| mtp ×3 | ×3.30 (1.72–5.77) · 45/45 | ×1.13 (1.02–3.19) · 45/45 | ×1.15 (1.01–4.63) · 45/45 | ×1.48 (0.90–4.32) · 35/39 | ×1.56 (0.72–2.20) · 32/39 |

| GPU | Model | Weights | Speculation | KV | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | off | 16 | ×3.04 | ×1.06 | ×1.08 | ×1.06 | ×1.07 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | 16 | ×3.04 | ×1.05 | ×1.08 | ×1.11 | ×1.15 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×3.74 | ×1.13 | ×1.15 | ×1.14 | ×1.10 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.16 | ×1.15 | ×1.11 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×3.75 | ×1.07 | ×1.14 | ×1.67 | ×1.76 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | AWQ | off | 16 | ×2.32 | ×1.18 | ×1.19 | ×1.13 | ×1.08 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | NVFP4 | off | 16 | ×2.56 | ×1.35 | ×1.38 | ×1.18 | ×1.09 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | NVFP4 | mtp ×3 | 16 | ×2.55 | ×1.15 | ×1.18 | ×1.34 | ×1.30 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×2.60 | ×1.25 | ×1.27 | ×1.21 | ×1.16 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off, long answers | 16 |  |  | ×1.27 | ×1.22 | ×1.16 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | 16 | ×2.60 | ×1.19 | ×1.24 | ×1.66 | ×1.69 |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | NVFP4 | off | 16 | ×2.73 | ×2.35 | ×1.12 |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | ×2.73 | ×2.50 | ×1.10 | ×1.24 |  |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off, long answers | 16 |  |  | ×1.11 | ×1.26 |  |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | NVFP4 | off | 16 | ×2.11 | ×4.87 | ×1.83 | ×1.89 | ×2.08 |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | 16 | ×2.06 | ×4.20 | ×1.19 | ×1.38 | ×1.51 |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.20 | ×1.40 | ×1.54 |
| [RTX 5090](../gpus/rtx5090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×2.33 | ×3.13 | ×1.15 | ×1.14 | ×1.19 |
| [RTX 5090](../gpus/rtx5090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.15 | ×1.16 | ×1.22 |
| [RTX 5090](../gpus/rtx5090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | MXFP4 | off | 16 | ×2.36 | ×2.66 | ×1.10 | ×1.13 | ×1.17 |
| [RTX 5090](../gpus/rtx5090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | ×3.35 | ×2.38 | ×1.19 | ×1.39 | ×1.47 |
| [RTX 5090](../gpus/rtx5090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.19 | ×1.40 | ×1.48 |
| [RTX 5090](../gpus/rtx5090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVFP4 | off | 16 | ×1.48 | ×3.41 | ×1.02 | ×1.06 | ×1.07 |
| [RTX 5090](../gpus/rtx5090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL | off | 16 | ×2.30 | ×3.20 | ×1.09 | ×1.10 | ×1.06 |
| [RTX 5090](../gpus/rtx5090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.09 | ×1.10 | ×1.07 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | ×3.22 | ×1.06 | ×1.09 | ×1.07 | ×1.06 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×3.21 | ×1.05 | ×1.08 | ×1.05 | ×1.01 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | ×2.84 | ×1.15 | ×1.19 | ×1.08 | ×1.08 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×3.45 | ×1.19 | ×1.23 | ×1.22 | ×1.17 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.24 | ×1.23 | ×1.17 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×3.44 | ×1.13 | ×1.20 | ×1.75 | ×1.66 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | ×2.80 | ×1.13 | ×1.19 | ×1.16 | ×1.13 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×3.32 | ×1.19 | ×1.25 | ×1.24 | ×1.18 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.26 | ×1.24 | ×1.20 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×3.31 | ×1.16 | ×1.21 | ×1.68 | ×1.59 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3-8B](../models/qwen3-8b.md) | AWQ | off | 16 | ×2.15 | ×6.53 | ×1.12 | ×1.37 | ×1.63 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3-8B](../models/qwen3-8b.md) | FP8 | off | 16 | ×1.59 | ×5.04 | ×1.06 | ×1.24 | ×1.42 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×2.48 | ×6.60 | ×1.22 | ×1.50 | ×1.70 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.23 | ×1.52 | ×1.73 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×4.08 | ×1.40 | ×1.47 | ×1.41 | ×1.23 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.47 | ×1.42 | ×1.24 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | 16 | ×4.09 | ×1.30 | ×1.35 | ×1.81 | ×1.95 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×2.56 | ×1.11 | ×1.15 | ×1.18 | ×1.11 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.17 | ×1.18 | ×1.12 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | 16 | ×2.57 | ×1.13 | ×1.16 | ×1.91 | ×1.90 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×1.95 | ×3.25 | ×1.25 | ×1.39 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.26 | ×1.40 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×2.63 | ×2.18 | ×1.11 | ×1.10 | ×1.09 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.11 | ×1.10 | ×1.11 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | MXFP4 | off | 16 | ×2.60 | ×1.88 | ×1.07 | ×1.09 | ×1.11 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | ×3.76 | ×2.09 | ×1.33 | ×1.31 | ×1.30 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.33 | ×1.32 | ×1.30 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | ×3.12 | ×1.05 | ×1.06 | ×1.05 | ×1.04 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×3.12 | ×1.06 | ×1.05 | ×1.14 | ×1.09 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | ×2.95 | ×1.09 | ×1.11 | ×1.04 | ×1.04 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×3.89 | ×1.10 | ×1.13 | ×1.11 | ×1.10 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.13 | ×1.12 | ×1.11 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×3.88 | ×1.09 | ×1.10 | ×1.85 | ×1.82 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | ×2.97 | ×1.12 | ×1.17 | ×1.07 | ×1.06 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×3.61 | ×1.16 | ×1.22 | ×1.21 | ×1.13 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.23 | ×1.22 | ×1.15 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×3.61 | ×1.14 | ×1.17 | ×1.81 | ×1.76 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | AWQ | off | 16 | ×2.34 | ×3.80 | ×1.07 | ×1.21 | ×1.36 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | FP8 | off | 16 | ×1.44 | ×3.01 | ×1.03 | ×1.12 | ×1.22 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×2.86 | ×3.88 | ×1.13 | ×1.26 | ×1.37 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.14 | ×1.28 | ×1.40 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | off | 16 | ×1.81 | ×1.26 | ×1.29 | ×1.03 | ×1.06 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | 16 | ×1.82 | ×1.02 | ×1.04 | **×0.93** | **×0.81** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×3.73 | ×1.15 | ×1.18 | ×1.15 | ×1.12 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.18 | ×1.15 | ×1.13 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×3.73 | ×1.12 | ×1.18 | ×1.42 | ×1.56 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×2.38 | ×1.11 | ×1.17 | ×1.10 | ×1.15 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off, long answers | 16 |  |  | ×1.18 | ×1.11 | ×1.16 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | 16 | ×2.36 | ×1.07 | ×1.15 | ×1.48 | ×1.56 |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | ×2.58 | ×2.01 | ×1.13 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off, long answers | 16 |  |  | ×1.13 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | NVFP4 | off | 16 | ×1.47 | ×3.25 | ×1.13 | ×1.29 | ×1.35 |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | 16 | ×1.87 | ×3.13 | ×1.12 | ×1.24 | ×1.33 |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.13 | ×1.25 | ×1.35 |
| [RTX 4090](../gpus/rtx4090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×2.01 | ×2.40 | ×1.10 | ×1.07 | ×1.10 |
| [RTX 4090](../gpus/rtx4090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.10 | ×1.07 | ×1.11 |
| [RTX 4090](../gpus/rtx4090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | MXFP4 | off | 16 | ×2.38 | ×2.10 | ×1.11 | ×1.10 | ×1.13 |
| [RTX 4090](../gpus/rtx4090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | ×3.37 | ×1.91 | ×1.09 | ×1.22 | ×1.32 |
| [RTX 4090](../gpus/rtx4090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.10 | ×1.22 | ×1.33 |
| [RTX 4090](../gpus/rtx4090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVFP4 | off | 16 | ×1.42 | ×2.70 | ×1.03 | ×1.03 | ×1.05 |
| [RTX 4090](../gpus/rtx4090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off | 16 | ×2.15 | ×2.58 | ×1.03 | ×1.03 | ×1.04 |
| [RTX 4090](../gpus/rtx4090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.03 | ×1.04 | ×1.04 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | ×2.14 | ×1.10 | ×1.14 | ×1.02 | ×1.01 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×2.15 | ×1.05 | ×1.03 | **×0.90** | **×0.72** |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | ×2.75 | ×1.11 | ×1.14 | ×1.06 | ×1.06 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×3.47 | ×1.15 | ×1.19 | ×1.14 | ×1.10 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.19 | ×1.15 | ×1.11 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×3.45 | ×1.08 | ×1.15 | ×1.35 | ×1.33 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | ×2.78 | ×1.10 | ×1.17 | ×1.08 | ×1.07 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×3.31 | ×1.14 | ×1.21 | ×1.14 | ×1.11 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.21 | ×1.15 | ×1.12 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×3.29 | ×1.07 | ×1.15 | ×1.40 | ×1.38 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3-8B](../models/qwen3-8b.md) | AWQ | off | 16 | ×2.11 | ×4.48 | ×1.07 | ×1.24 | ×1.41 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3-8B](../models/qwen3-8b.md) | FP8 | off | 16 | ×1.36 | ×3.41 | ×1.03 | ×1.14 | ×1.25 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×2.44 | ×4.62 | ×1.17 | ×1.32 | ×1.45 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.18 | ×1.34 | ×1.49 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×3.07 | ×1.46 | ×1.55 | ×1.44 | ×1.25 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.55 | ×1.45 | ×1.27 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×2.54 | ×1.12 | ×1.19 | ×1.22 | ×1.18 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.20 | ×1.23 | ×1.18 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | ×2.01 | ×1.11 | ×1.12 | ×1.03 | ×1.03 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×2.03 | ×1.06 | ×1.02 | **×0.92** | **×0.84** |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | ×2.79 | ×1.08 | ×1.09 | ×1.03 | ×1.04 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×3.43 | ×1.11 | ×1.13 | ×1.11 | ×1.08 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.13 | ×1.12 | ×1.10 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×3.41 | ×1.09 | ×1.10 | ×1.38 | ×1.41 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | ×2.86 | ×1.07 | ×1.10 | ×1.05 | ×1.05 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×3.30 | ×1.11 | ×1.14 | ×1.10 | ×1.07 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.15 | ×1.10 | ×1.08 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×3.27 | ×1.09 | ×1.09 | ×1.39 | ×1.41 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | AWQ | off | 16 | ×2.15 | ×2.62 | ×1.04 | ×1.12 | ×1.23 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | FP8 | off | 16 |  |  |  | ×1.06 | ×1.12 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×2.55 | ×2.69 | ×1.12 | ×1.21 | ×1.27 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.13 | ×1.23 | ×1.28 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×3.29 | ×1.17 | ×1.19 | ×1.15 | ×1.15 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.20 | ×1.16 | ×1.17 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | 16 | ×3.30 | ×1.13 | ×1.15 | ×1.48 | ×1.53 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×2.26 | ×1.09 | ×1.11 | ×1.09 | ×1.12 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.11 | ×1.09 | ×1.12 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | 16 | ×2.26 | ×1.09 | ×1.08 | ×1.56 | ×1.70 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×1.71 | ×1.80 | ×1.11 | ×1.13 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.11 | ×1.13 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×2.02 | ×1.34 | ×1.03 | ×1.02 | ×1.02 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.03 | ×1.02 | ×1.03 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | MXFP4 | off | 16 | ×2.37 | ×1.26 | ×1.03 | ×1.02 | ×1.03 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | ×2.92 | ×1.38 | ×1.10 | ×1.14 | ×1.13 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.11 | ×1.14 | ×1.14 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | ×1.96 | ×1.03 | ×1.03 | ×1.01 | ×1.00 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×1.97 | ×1.07 | ×1.01 | **×0.97** | **×0.94** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | ×2.71 | ×1.03 | ×1.03 | ×1.02 | ×1.02 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×3.35 | ×1.05 | ×1.06 | ×1.04 | ×1.03 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.06 | ×1.05 | ×1.05 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×3.35 | ×1.03 | ×1.04 | ×1.41 | ×1.37 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | ×2.79 | ×1.04 | ×1.05 | ×1.02 | ×1.02 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×3.12 | ×1.07 | ×1.09 | ×1.06 | ×1.03 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.09 | ×1.07 | ×1.04 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×3.11 | ×1.03 | ×1.05 | ×1.36 | ×1.35 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | AWQ | off | 16 | ×2.09 | ×1.77 | ×1.01 | ×1.06 | ×1.11 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | FP8 | off | 16 | ×1.57 | ×1.54 | ×1.01 | ×1.03 | ×1.06 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×2.53 | ×1.81 | ×1.05 | ×1.08 | ×1.12 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.05 | ×1.09 | ×1.14 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | off | 16 | ×1.72 | ×1.18 | ×1.14 | ×1.02 | ×1.06 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | 16 | ×1.72 | ×1.07 | ×1.03 | ×1.16 | **×0.92** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×3.76 | ×1.23 | ×1.20 | ×1.15 | ×1.08 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.20 | ×1.17 | ×1.11 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×3.76 | ×1.20 | ×1.15 | ×1.73 | ×1.79 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×2.54 | ×1.18 | ×1.21 | ×1.18 | ×1.12 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off, long answers | 16 |  |  | ×1.22 | ×1.18 | ×1.13 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | 16 | ×2.50 | ×1.15 | ×1.18 | ×1.90 | ×1.91 |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | ×2.33 | ×2.24 | ×1.11 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off, long answers | 16 |  |  | ×1.12 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | NVFP4 | off | 16 | ×1.36 | ×3.64 | ×1.14 | ×1.23 | ×1.34 |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | 16 | ×1.87 | ×3.64 | ×1.18 | ×1.29 | ×1.32 |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.19 | ×1.31 | ×1.34 |
| [RTX 3090](../gpus/rtx3090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.97 | ×2.68 | ×1.17 | ×1.19 | ×1.13 |
| [RTX 3090](../gpus/rtx3090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.17 | ×1.17 | ×1.14 |
| [RTX 3090](../gpus/rtx3090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | MXFP4 | off | 16 | ×2.01 | ×2.33 | ×1.12 | ×1.17 | ×1.12 |
| [RTX 3090](../gpus/rtx3090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | ×3.31 | ×2.21 | ×1.25 | ×1.23 | ×1.32 |
| [RTX 3090](../gpus/rtx3090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.26 | ×1.24 | ×1.34 |
| [RTX 3090](../gpus/rtx3090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVFP4 | off | 16 | ×1.50 | ×2.85 | ×1.01 | ×1.03 | ×1.04 |
| [RTX 3090](../gpus/rtx3090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off | 16 | ×1.86 | ×2.84 | ×1.06 | ×1.07 | ×1.07 |
| [RTX 3090](../gpus/rtx3090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.06 | ×1.08 | ×1.08 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | ×1.80 | ×1.18 | ×1.12 | ×1.03 | ×1.03 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×1.83 | ×1.13 | ×1.03 | ×1.13 | **×0.77** |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | ×2.73 | ×1.17 | ×1.12 | ×1.07 | ×1.07 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×3.45 | ×1.25 | ×1.21 | ×1.12 | ×1.11 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.21 | ×1.13 | ×1.12 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×3.44 | ×1.16 | ×1.10 | ×1.69 | ×1.62 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | ×3.00 | ×1.26 | ×1.19 | ×1.09 | ×1.08 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×3.45 | ×1.28 | ×1.20 | ×1.13 | ×1.10 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.21 | ×1.14 | ×1.12 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×3.48 | ×1.22 | ×1.12 | ×1.51 | ×1.50 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3-8B](../models/qwen3-8b.md) | AWQ | off | 16 | ×2.02 | ×5.35 | ×1.10 | ×1.26 | ×1.47 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3-8B](../models/qwen3-8b.md) | FP8 | off | 16 | ×1.50 | ×4.05 | ×1.03 | ×1.17 | ×1.31 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×2.42 | ×5.51 | ×1.19 | ×1.31 | ×1.49 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.20 | ×1.34 | ×1.53 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×3.32 | ×1.82 | ×1.78 | ×1.64 | ×1.22 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.78 | ×1.65 | ×1.24 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×2.86 | ×1.26 | ×1.13 | ×1.16 | ×1.11 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.13 | ×1.17 | ×1.11 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | ×1.73 | ×1.17 | ×1.08 | ×1.01 | ×1.01 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×1.73 | ×1.14 | ×1.01 | ×1.21 | **×0.90** |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | ×2.85 | ×1.16 | ×1.06 | ×1.03 | ×1.03 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×3.80 | ×1.22 | ×1.13 | ×1.04 | ×1.04 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.13 | ×1.06 | ×1.07 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×3.78 | ×1.14 | ×1.05 | ×1.92 | ×1.80 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | ×3.11 | ×1.25 | ×1.10 | ×1.04 | ×1.03 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×3.82 | ×1.25 | ×1.08 | ×1.05 | ×1.06 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.09 | ×1.06 | ×1.07 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×3.79 | ×1.21 | ×1.05 | ×1.66 | ×1.69 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3-8B](../models/qwen3-8b.md) | AWQ | off | 16 | ×2.11 | ×2.66 | ×1.04 | ×1.10 | ×1.18 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3-8B](../models/qwen3-8b.md) | FP8 | off | 16 |  |  |  | ×1.06 | ×1.10 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×2.69 | ×2.76 | ×1.13 | ×1.11 | ×1.20 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.13 | ×1.13 | ×1.23 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×3.67 | ×2.07 | ×2.10 | ×1.51 | ×1.22 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×2.11 | ×1.54 | ×1.25 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | ×3.59 | ×2.48 | ×2.57 | ×2.04 | ×1.28 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×3.60 | ×1.77 | ×1.88 | ×1.88 | ×2.20 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | ×4.06 | ×2.42 | ×2.50 | ×2.17 | ×1.30 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×3.45 | ×1.37 | ×1.28 | ×1.17 | ×1.16 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.28 | ×1.19 | ×1.19 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×3.42 | ×1.17 | ×1.17 | ×2.14 | ×1.80 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | ×4.31 | ×2.37 | ×2.47 | ×2.04 | ×1.27 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×3.24 | ×1.47 | ×1.35 | ×1.25 | ×1.22 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.36 | ×1.26 | ×1.23 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×3.26 | ×1.23 | ×1.24 | ×2.06 | ×1.73 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | AWQ | off | 16 |  |  |  | ×2.55 | ×1.63 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×2.35 | ×7.13 | ×1.32 | ×1.53 | ×1.81 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.33 | ×1.57 | ×1.86 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | off | 16 | ×5.60 | ×3.85 | ×3.40 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | NVFP4 | mtp ×3 | 16 | ×5.64 | ×2.29 | ×2.59 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×5.78 | ×5.41 | ×4.78 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×5.77 | ×2.95 | ×3.74 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | AWQ | off | 16 | ×1.47 | ×2.82 | ×2.31 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | NVFP4 | off | 16 | ×2.31 | ×2.61 | ×2.13 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | NVFP4 | mtp ×3 | 16 | ×2.32 | ×1.85 | ×1.97 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×3.17 | ×3.63 | ×3.09 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | 16 | ×3.19 | ×2.16 | ×2.65 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | NVFP4 | off | 16 | ×8.01 | ×6.69 | ×4.93 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | ×9.03 | ×7.83 | ×6.19 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | NVFP4 | off | 16 | ×2.67 | ×7.68 | ×3.40 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | 16 | ×4.59 | ×7.96 | ×3.60 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×4.89 | ×6.68 | ×2.99 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | MXFP4 | off | 16 | ×4.77 | ×5.42 | ×2.29 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | ×12.56 | ×8.55 | ×6.68 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVFP4 | off | 16 | **×0.40** | ×3.04 | ×1.31 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL | off | 16 | ×5.61 | ×6.17 | ×2.93 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | off | 16 | ×5.14 | ×5.06 | ×4.32 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | NVFP4 | mtp ×3 | 16 | ×4.96 | ×2.53 | ×3.19 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | AWQ | off | 16 | ×5.15 | ×5.53 | ×4.78 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×5.80 | ×6.28 | ×5.53 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×5.61 | ×3.19 | ×4.63 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | AWQ | off | 16 | ×3.86 | ×5.60 | ×4.48 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×4.04 | ×6.17 | ×5.01 | ×4.48 | ×3.44 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×5.04 | ×4.54 | ×3.52 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×3.93 | ×2.65 | ×4.18 | ×4.32 | ×1.59 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3-8B](../models/qwen3-8b.md) | AWQ | off | 16 | ×6.28 | ×15.36 | ×4.93 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3-8B](../models/qwen3-8b.md) | FP8 | off | 16 | ×5.96 | ×6.61 | ×1.47 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×7.20 | ×15.66 | ×5.67 |  |  |

<sub>Measured 2026-11-28 – 2026-11-30 · [methodology](../../methodology.md)</sub>

<details><summary>Server flags of every row</summary>

```
--quant MXFP4 --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--quant MXFP4 --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant MXFP4 --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant Q4_K_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--quant Q4_K_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant Q4_K_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant Q4_K_M --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--quant Q4_K_M --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant Q4_K_M --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant UD-IQ2_XXS --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--quant UD-IQ2_XXS --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant UD-IQ2_XXS --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant UD-IQ3_XXS --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--quant UD-IQ3_XXS --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant UD-IQ3_XXS --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant UD-IQ3_XXS --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--quant UD-IQ3_XXS --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant UD-IQ3_XXS --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant UD-Q4_K_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--quant UD-Q4_K_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant UD-Q4_K_M --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant UD-Q4_K_M --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--quant UD-Q4_K_M --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant UD-Q4_K_M --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant UD-Q4_K_XL --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--quant UD-Q4_K_XL --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant UD-Q4_K_XL --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant UD-Q4_K_XL --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--quant UD-Q4_K_XL --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant UD-Q4_K_XL --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
--quant q4_0 --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--quant q4_0 --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--recipe dense_published --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--recipe dense_published --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--recipe dense_published --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
--recipe gemma4_published --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--recipe gemma4_published --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--recipe gemma4_published --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
--recipe moe_published --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--recipe moe_published --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--recipe moe_published --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
--recipe qwen3_5_published --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--recipe qwen3_5_published --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--recipe qwen3_5_published --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
--recipe qwen3_5_published --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048 --activations exact
--recipe qwen3_5_published --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048 --activations exact
--recipe qwen3_5_published --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048 --activations exact
```

</details>
