# NInferno against ik_llama.cpp

[ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) `b945c312` · [all comparisons](../README.md)

Every comparison with this engine: NInferno's ratio over it per measurement (above 1 NInferno is faster, **bold** slower). Inputs identical within a row ([rules](../README.md)).

| Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---:|---:|---:|---:|---:|
| off | ×1.28 (0.97–11.09) · 128/131 | ×1.18 (0.96–6.69) · 130/131 | ×1.15 (1.02–1.76) · 106/106 | ×2.20 (1.17–4.03) · 104/104 | ×3.03 (1.21–5.20) · 91/91 |
| off, KV 4 bits | ×1.08 (0.91–1.47) · 12/18 | ×1.28 (1.13–1.87) · 18/18 | ×1.19 (1.08–1.83) · 17/17 | ×2.50 (1.80–3.09) · 17/17 | ×3.23 (2.41–4.52) · 16/16 |
| off, KV 8 bits | ×1.24 (0.84–2.78) · 22/24 | ×1.26 (1.07–1.98) · 24/24 | ×1.19 (1.07–1.83) · 22/22 | ×2.41 (1.31–3.10) · 20/20 | ×3.16 (1.56–4.59) · 19/19 |
| off, context 2048 | – | – | – | – | ×2.40 (1.48–2.89) · 6/6 |
| off, context 8192 | – | – | ×1.37 (1.13–1.80) · 4/4 | – | – |
| mtp ×3 | ×1.77 (1.19–3.64) · 77/77 | ×1.65 (0.92–2.51) · 75/77 | ×1.74 (1.24–3.20) · 72/72 | – | – |
| mtp ×3, context 8192 | – | – | ×1.28 (1.26–1.65) · 3/3 | – | – |

| GPU | Model | Weights | Speculation | KV | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.44 | ×1.19 | ×1.22 | ×2.61 | ×3.26 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 | ×1.80 | ×2.05 | ×2.05 |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.35 | ×1.27 |  | ×3.03 | ×3.54 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.37 | ×1.20 | ×1.24 | ×2.69 | ×3.33 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.67 | ×1.76 | ×1.79 |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.47 | ×1.14 | ×1.15 | ×2.22 | ×3.05 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.76 | ×1.54 | ×1.63 |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×2.16 | ×1.74 | ×1.69 | ×4.03 | ×4.59 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×2.04 | ×1.65 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | 16 | ×3.06 | ×2.51 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×2.41 | ×1.74 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | 16 | ×3.63 | ×2.43 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×3.14 | ×1.80 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×2.71 | ×1.74 | ×1.76 |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | 16 | ×2.96 | ×1.59 | ×1.58 | ×2.15 |  |
| [RTX 5090](../gpus/rtx5090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×2.25 | ×1.35 | ×1.31 | ×1.80 | ×2.13 |
| [RTX 5090](../gpus/rtx5090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | ×1.07 | ×1.17 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | ×1.12 | ×1.18 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.50 | ×1.26 | ×1.26 | ×2.83 | ×3.95 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.49 | ×1.33 | ×1.27 | ×2.92 | ×4.15 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | ×1.39 | ×1.36 | ×1.28 | ×2.87 | ×4.13 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×2.46 | ×1.89 | ×1.98 |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.52 | ×1.27 | ×1.28 | ×2.91 | ×4.00 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×2.52 | ×1.99 | ×2.05 |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.42 | ×1.19 | ×1.19 | ×2.46 | ×3.49 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×2.26 | ×1.73 | ×1.75 |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.44 | ×1.18 | ×1.17 | ×2.14 | ×2.88 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×2.38 | ×1.60 | ×1.58 |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.33 | ×1.20 | ×1.21 | ×3.01 | ×3.87 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×2.18 | ×1.96 | ×2.03 |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.47 | ×1.25 | ×1.25 | ×2.74 | ×3.87 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×2.42 | ×1.86 | ×1.95 |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.83 | ×1.43 | ×1.46 | ×3.71 | ×5.20 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×3.10 | ×2.26 | ×2.40 |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.38 | ×1.15 | ×1.17 | ×1.96 | ×2.38 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.29 | ×1.11 | ×1.13 |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.11 | ×1.27 | ×1.33 | ×2.71 | ×2.97 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.23 | ×1.15 | ×1.18 | ×2.46 | ×2.89 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 8 | ×1.24 | ×1.16 | ×1.19 | ×2.54 | ×3.04 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 4 | ×1.17 | ×1.19 | ×1.19 | ×2.50 | ×3.06 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3, context 8192 | 16 |  |  | ×1.65 |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.63 | ×1.42 | ×1.47 | ×2.85 | ×3.07 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.59 | ×1.38 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 8 | ×1.65 | ×1.52 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 4 | ×1.47 | ×1.55 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, context 8192 | 16 |  |  | ×1.44 |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.69 | ×1.21 | ×1.18 | ×1.51 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 8 | ×1.56 | ×1.47 | ×1.21 | ×1.55 | ×1.79 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | ×1.17 | ×1.20 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 8 | ×1.15 | ×1.18 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.29 | ×1.13 | ×1.14 | ×2.25 | ×3.16 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.31 | ×1.21 | ×1.15 | ×2.33 | ×3.29 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | ×1.23 | ×1.23 | ×1.16 | ×2.33 | ×3.30 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.84 | ×1.75 | ×1.76 |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.29 | ×1.12 | ×1.13 | ×2.23 | ×3.15 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.86 | ×1.68 | ×1.79 |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.27 | ×1.09 | ×1.10 | ×1.96 | ×2.64 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.76 | ×1.45 | ×1.52 |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.29 | ×1.09 | ×1.10 | ×1.98 | ×2.70 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×1.83 | ×1.35 | ×1.39 |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.13 | ×1.14 | ×1.17 | ×2.35 | ×2.96 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.60 | ×1.68 | ×1.84 |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.27 | ×1.12 | ×1.14 | ×2.17 | ×3.00 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.81 | ×1.62 | ×1.69 |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.48 | ×1.22 | ×1.27 | ×2.94 | ×4.03 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 8 | ×1.52 | ×1.36 | ×1.29 | ×3.10 | ×4.10 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 4 | ×1.37 | ×1.41 | ×1.29 | ×3.09 | ×4.16 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×2.20 | ×1.97 | ×2.13 |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.17 | ×1.07 | ×1.10 | ×1.66 | ×2.11 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 8 | ×1.10 | ×1.13 | ×1.13 | ×1.73 | ×2.19 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.44 | ×1.11 | ×1.12 | ×2.10 | ×2.67 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 | ×1.89 | ×1.68 | ×1.70 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.37 | ×1.16 | ×1.18 | ×2.68 | ×2.92 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.37 | ×1.11 | ×1.12 | ×2.21 | ×2.72 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.77 | ×1.56 | ×1.58 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.45 | ×1.10 | ×1.12 | ×1.83 | ×2.42 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.79 | ×1.38 | ×1.42 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.97 | ×1.52 | ×1.59 |  | ×4.09 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.92 | ×1.44 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | 16 | ×3.31 | ×2.24 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×2.12 | ×1.43 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×2.72 | ×1.49 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×2.44 | ×1.44 |  | ×1.94 |  |
| [RTX 4090](../gpus/rtx4090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.87 | ×1.25 | ×1.18 | ×1.50 | ×1.77 |
| [RTX 4090](../gpus/rtx4090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | ×1.12 | ×1.12 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | ×1.15 | ×1.14 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.59 | ×1.20 | ×1.21 | ×2.19 | ×2.98 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.60 | ×1.24 | ×1.23 | ×2.25 | ×3.16 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | ×1.34 | ×1.27 | ×1.23 | ×2.28 | ×3.16 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×2.87 | ×1.70 | ×1.79 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.61 | ×1.21 | ×1.23 | ×2.23 | ×3.09 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×2.93 | ×1.78 | ×1.76 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.51 | ×1.17 | ×1.17 | ×1.99 | ×2.51 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×2.69 | ×1.52 | ×1.56 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.50 | ×1.14 | ×1.14 | ×1.78 | ×2.31 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×2.74 | ×1.44 | ×1.47 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.47 | ×1.25 | ×1.27 | ×2.60 | ×3.34 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×2.66 | ×1.82 | ×2.00 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.56 | ×1.19 | ×1.19 | ×2.13 | ×2.87 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×2.82 | ×1.65 | ×1.69 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.88 | ×1.29 | ×1.33 | ×2.79 | ×3.82 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×3.64 | ×2.00 | ×2.21 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.43 | ×1.10 | ×1.12 | ×1.57 | ×1.86 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.22 | ×1.29 | ×1.21 | ×2.25 | ×2.43 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 8 | ×1.24 | ×1.12 | ×1.14 |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 4 | ×1.07 | ×1.16 | ×1.15 | ×2.41 | ×2.69 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.32 | ×1.18 | ×1.13 | ×1.69 | ×2.28 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.33 | ×1.12 | ×1.10 | ×1.79 | ×2.41 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | ×1.12 | ×1.14 | ×1.10 | ×1.80 | ×2.41 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.85 | ×1.40 | ×1.53 |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.31 | ×1.09 | ×1.09 | ×1.75 | ×2.30 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.86 | ×1.45 | ×1.51 |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.26 | ×1.06 | ×1.07 | ×1.61 | ×2.07 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.76 | ×1.26 | ×1.31 |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.32 | ×1.06 | ×1.06 | ×1.79 |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3, context 8192 | 16 |  |  | ×1.28 |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.20 | ×1.08 | ×1.09 | ×1.99 | ×2.45 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.69 | ×1.54 | ×1.66 |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.30 | ×1.07 | ×1.08 | ×1.68 | ×2.18 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.82 | ×1.32 | ×1.43 |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.53 | ×1.14 | ×1.18 | ×2.06 | ×2.73 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 8 | ×1.58 | ×1.21 | ×1.19 | ×2.20 | ×2.99 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 4 | ×1.18 | ×1.26 | ×1.19 | ×2.19 | ×3.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×2.27 | ×1.62 | ×1.73 |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.14 | ×1.20 | ×1.09 | ×1.28 | ×1.48 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 8 | ×1.06 | ×1.07 | ×1.07 | ×1.31 | ×1.56 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.21 | ×1.05 | ×1.06 | ×1.88 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.16 | ×1.07 | ×1.10 | ×2.18 | ×2.44 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.16 | ×1.05 | ×1.06 | ×1.92 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.31 | ×1.44 | ×1.35 |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.49 | ×1.18 | ×1.23 | ×2.11 | ×2.39 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.44 | ×1.16 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.21 | ×1.07 | ×1.05 | ×1.26 | ×1.49 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | ×1.07 | ×1.07 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.26 | ×1.06 | ×1.07 | ×1.73 | ×2.36 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.29 | ×1.10 | ×1.08 | ×1.80 | ×2.51 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | ×1.10 | ×1.13 | ×1.08 | ×1.80 | ×2.52 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.69 | ×1.33 | ×1.39 |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.28 | ×1.06 | ×1.07 | ×1.60 | ×2.22 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.72 | ×1.33 | ×1.43 |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.22 | ×1.05 | ×1.05 | ×1.75 | ×2.35 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.61 | ×1.23 | ×1.26 |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.26 | ×1.04 | ×1.04 | ×1.73 | ×2.29 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×1.68 | ×1.23 | ×1.24 |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.15 | ×1.07 | ×1.08 | ×1.81 | ×2.26 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.53 | ×1.39 | ×1.58 |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.25 | ×1.06 | ×1.06 | ×1.71 | ×2.33 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.68 | ×1.23 | ×1.39 |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.37 | ×1.10 | ×1.11 | ×1.85 | ×2.40 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.95 | ×1.42 | ×1.57 |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.10 | ×1.03 | ×1.03 | ×1.17 | ×1.44 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.21 | ×1.24 | ×1.28 | ×2.57 | ×3.04 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 | ×1.39 | ×1.89 | ×1.81 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.16 | ×1.55 | ×1.64 | ×2.68 | ×3.07 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.18 | ×1.33 | ×1.38 | ×2.68 | ×3.04 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.34 | ×1.74 | ×1.77 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.21 | ×1.05 | ×1.06 | ×2.36 | ×3.13 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.37 | ×1.65 | ×1.65 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.46 | ×1.41 | ×1.44 | ×3.11 | ×3.55 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.42 | ×1.39 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.93 | ×2.13 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×1.62 | ×1.36 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×1.69 | ×1.47 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×1.54 | ×1.41 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off, context 8192 | 16 |  |  | ×1.30 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.39 | ×1.17 | ×1.13 | ×1.50 | ×1.67 |
| [RTX 3090](../gpus/rtx3090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | ×1.02 | ×1.27 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | ×1.10 | ×1.15 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.23 | ×1.16 | ×1.17 | ×2.67 | ×3.76 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.25 | ×1.28 | ×1.19 | ×2.76 | ×3.93 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | ×1.05 | ×1.30 | ×1.19 | ×2.72 | ×3.93 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.73 | ×1.83 | ×1.92 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.25 | ×1.18 | ×1.20 | ×2.75 | ×3.79 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.77 | ×1.92 | ×2.05 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.22 | ×1.08 | ×1.08 | ×2.39 | ×3.38 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.69 | ×1.61 | ×1.62 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.19 | ×1.11 | ×1.11 | ×2.14 | ×2.93 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×1.67 | ×1.34 | ×1.42 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.11 | ×1.31 | ×1.35 | ×2.84 | ×3.33 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.55 | ×1.90 | ×2.03 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.22 | ×1.16 | ×1.17 | ×2.64 | ×3.73 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.71 | ×1.75 | ×1.87 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.35 | ×1.27 | ×1.30 | ×3.17 | ×4.34 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×2.03 | ×2.10 | ×2.26 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.10 | ×1.07 | ×1.09 | ×1.88 | ×2.36 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.08 | ×1.27 | ×1.30 | ×2.79 | ×2.71 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 8 | ×1.10 | ×1.33 | ×1.31 |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 4 | **×0.94** | ×1.38 | ×1.32 | ×2.89 | ×2.89 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.14 | ×1.10 | ×1.12 | ×2.41 | ×3.37 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.17 | ×1.24 | ×1.13 | ×2.50 | ×3.56 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | **×0.97** | ×1.27 | ×1.13 | ×2.49 | ×3.61 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.43 | ×1.74 | ×1.89 |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.15 | ×1.10 | ×1.11 | ×2.41 | ×3.42 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.44 | ×1.87 | ×1.97 |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.12 | ×1.12 | ×1.13 | ×2.23 | ×3.13 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.39 | ×1.50 | ×1.61 |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | **×1.00** | ×1.05 | ×1.05 | ×1.84 |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3, context 8192 | 16 |  |  | ×1.26 |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.02 | ×1.04 | ×1.04 | ×2.50 | ×2.85 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.27 | ×1.75 | ×1.94 |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.12 | ×1.10 | ×1.11 | ×2.40 | ×3.38 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.40 | ×1.69 | ×1.84 |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.22 | ×1.13 | ×1.17 | ×2.73 | ×3.80 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 8 | ×1.27 | ×1.35 | ×1.19 | ×2.89 | ×4.13 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 4 | **×0.95** | ×1.40 | ×1.19 | ×2.87 | ×4.13 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.57 | ×1.93 | ×2.19 |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.03 | ×1.03 | ×1.06 | ×1.78 | ×2.31 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 8 | **×0.97** | ×1.14 | ×1.09 | ×1.82 | ×2.42 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, context 8192 | 16 |  |  | ×1.80 |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 8 | ×1.06 | ×1.98 | ×1.83 | ×2.97 |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 4 | **×0.97** | ×1.87 | ×1.83 | ×2.96 |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.14 | ×1.23 | ×1.20 | ×2.55 | ×3.76 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.14 | ×1.53 | ×1.21 | ×2.59 | ×3.92 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | **×0.95** | ×1.42 | ×1.20 | ×2.56 | ×3.88 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×2.15 | ×1.60 | ×1.90 |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.13 | ×1.25 | ×1.21 | ×2.60 | ×3.88 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×2.16 | ×1.71 | ×1.96 |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.08 | ×1.19 | ×1.15 | ×2.16 |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×2.03 | ×1.35 | ×1.52 |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, context 8192 | 16 |  |  | ×1.13 |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.07 | ×1.54 | ×1.57 | ×2.74 | ×3.46 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.99 | ×1.67 | ×2.02 |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.11 | ×1.21 | ×1.18 | ×2.48 | ×3.67 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×2.11 | ×1.54 | ×1.82 |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.18 | ×1.32 | ×1.29 | ×2.99 | ×4.27 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 8 | ×1.20 | ×1.79 | ×1.31 | ×3.09 | ×4.59 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 4 | **×0.91** | ×1.61 | ×1.29 | ×3.07 | ×4.52 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×2.59 | ×1.71 | ×2.16 |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | **×0.97** | **×0.96** | ×1.10 | ×1.69 | ×2.36 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 8 | **×0.84** | ×1.42 | ×1.13 | ×1.72 | ×2.42 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.19 | ×1.23 | ×1.14 | ×2.11 | ×2.01 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 | ×1.24 | ×2.23 | ×3.20 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.18 | ×1.12 | ×1.02 | ×1.93 | ×2.58 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.29 | ×1.05 | ×1.31 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×1.02 | ×1.27 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | 16 | ×1.21 | ×1.13 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×8.26 | ×6.69 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | 16 | ×11.09 | ×5.88 | ×1.32 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.56 | ×1.38 | ×1.04 | ×1.17 | ×1.21 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | ×2.71 | ×1.03 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.16 | ×1.16 | ×1.12 | ×2.53 | ×3.10 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×2.78 | ×1.71 | ×1.17 | ×2.64 | ×3.27 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | ×1.01 | ×1.16 | ×1.09 | ×2.48 | ×3.10 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.38 | ×1.09 | ×1.68 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.16 | ×1.18 | ×1.13 | ×2.64 | ×3.18 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.43 | ×1.11 | ×1.82 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.16 | ×1.21 | ×1.17 | ×2.17 | ×3.03 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.33 | ×1.01 | ×1.40 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.09 | ×1.13 | ×1.09 | ×2.12 | ×3.03 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×1.36 | **×0.92** | ×1.29 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.16 | ×1.26 | ×1.21 | ×2.71 | ×2.92 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.34 | ×1.02 | ×1.70 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.16 | ×1.15 | ×1.10 | ×2.47 | ×3.06 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.38 | ×1.06 | ×1.57 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | **×0.98** | ×1.23 | ×1.15 | ×2.94 | ×3.42 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.19 | **×0.95** | ×1.77 |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×3.00 | ×1.09 | ×1.04 | ×1.61 | ×1.76 |

<sub>Measured 2026-11-27 – 2026-11-30 · [methodology](../../methodology.md)</sub>

<details><summary>Server flags of every row</summary>

```
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk f16 -ctv f16 --jinja --spec-type mtp:n_max=3,n_min=3,p_min=0.0
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk q4_0 -ctv q4_0 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk q8_0 -ctv q8_0 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 8192 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 8192 -ctk f16 -ctv f16 --jinja --spec-type mtp:n_max=3,n_min=3,p_min=0.0
-ngl 999 -fa on -b 2048 -ub 2048 -np 4 -c 32768 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 4 -c 32768 -ctk q4_0 -ctv q4_0 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 4 -c 32768 -ctk q8_0 -ctv q8_0 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 16384 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 65536 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 65536 -ctk q4_0 -ctv q4_0 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 65536 -ctk q8_0 -ctv q8_0 --jinja
-ngl 999 -fa on -b 512 -ub 512 -np 1 -c 32768 -ctk f16 -ctv f16 --jinja --spec-type mtp:n_max=3,n_min=3,p_min=0.0
```

</details>
