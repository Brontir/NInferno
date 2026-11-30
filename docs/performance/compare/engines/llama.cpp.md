# NInferno against llama.cpp

[llama.cpp](https://github.com/ggml-org/llama.cpp) `v1.1.0` · [all comparisons](../README.md)

Every comparison with this engine: NInferno's ratio over it per measurement (above 1 NInferno is faster, **bold** slower). Inputs identical within a row ([rules](../README.md)).

| Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---:|---:|---:|---:|---:|
| off | ×1.09 (0.36–1.41) · 126/149 | ×1.12 (0.86–1.69) · 144/149 | ×1.13 (1.01–1.86) · 149/149 | ×1.32 (0.93–1.97) · 143/146 | ×1.51 (0.93–2.58) · 128/130 |
| off, KV 4 bits | **×0.95** (0.38–1.15) · 7/20 | ×1.24 (0.94–1.82) · 19/20 | ×1.18 (1.07–1.84) · 20/20 | ×1.47 (1.19–1.92) · 20/20 | ×1.68 (1.32–2.47) · 20/20 |
| off, KV 8 bits | ×1.13 (0.89–1.34) · 25/27 | ×1.22 (1.01–1.91) · 27/27 | ×1.16 (1.05–1.85) · 27/27 | ×1.42 (1.10–1.93) · 27/27 | ×1.64 (1.09–2.52) · 25/25 |
| off, batch 512 | – | – | – | – | ×1.25 (1.01–1.45) · 4/4 |
| off, context 2048 | – | – | – | – | ×1.61 (1.32–2.27) · 10/10 |
| off, context 8192 | – | – | ×1.18 (1.01–1.80) · 16/16 | – | – |
| off, long answers | – | – | ×1.12 (1.01–1.82) · 149/149 | ×1.32 (0.93–1.93) · 144/146 | ×1.55 (0.99–2.52) · 129/130 |
| off, long answers, KV 4 bits | – | – | ×1.18 (1.07–1.83) · 20/20 | ×1.46 (1.19–1.91) · 20/20 | ×1.60 (1.21–2.49) · 20/20 |
| off, long answers, KV 8 bits | – | – | ×1.16 (1.06–1.84) · 27/27 | ×1.42 (1.09–1.92) · 27/27 | ×1.57 (1.27–2.75) · 25/25 |
| off, long answers, batch 512 | – | – | – | – | ×1.17 (1.02–1.72) · 4/4 |
| off, long answers, context 2048 | – | – | – | – | ×1.48 (1.04–2.16) · 10/10 |
| off, long answers, context 8192 | – | – | ×1.17 (1.01–1.80) · 16/16 | – | – |
| mtp ×3 | ×1.18 (0.38–1.61) · 75/86 | ×1.34 (0.73–1.78) · 76/86 | ×1.42 (1.11–1.87) · 86/86 | ×1.45 (0.74–2.43) · 85/87 | ×1.79 (0.39–3.08) · 66/76 |
| mtp ×3, batch 512 | – | – | – | – | ×1.80 (1.59–2.18) · 5/5 |
| mtp ×3, context 2048 | – | – | ×1.31 · 1/1 | – | ×1.49 (1.20–1.91) · 9/9 |
| mtp ×3, context 8192 | – | – | ×1.40 (1.19–1.65) · 8/8 | – | – |

| GPU | Model | Weights | Speculation | KV | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.17 | ×1.10 | ×1.13 | ×1.38 | ×1.64 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off, long answers | 16 |  |  | ×1.12 | ×1.38 | ×1.64 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 | ×1.22 | ×1.41 | ×1.42 | ×1.45 | ×1.67 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.14 | ×1.14 | ×1.18 | ×1.54 | ×1.80 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.16 | ×1.54 | ×1.80 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.16 | ×1.12 | ×1.15 | ×1.42 | ×1.42 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.15 | ×1.42 | ×1.67 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.21 | ×1.36 | ×1.42 | ×1.39 | ×1.92 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.14 | ×1.16 | ×1.09 | ×1.20 | ×1.23 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.08 | ×1.20 | ×1.21 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.22 | ×1.17 | ×1.24 | ×1.33 | ×1.62 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.29 | ×1.40 | ×1.43 | ×1.87 | ×2.00 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.43 | ×1.87 | ×1.79 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.27 | ×1.41 | ×1.44 | ×1.80 | ×1.71 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.43 | ×1.83 | ×1.73 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.47 | ×1.72 | ×1.87 | ×2.00 | ×2.26 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×1.41 | ×1.36 | ×1.39 | ×1.81 | ×1.98 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off, long answers | 16 |  |  | ×1.43 | ×1.80 | ×1.77 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | 16 | ×1.61 | ×1.73 | ×1.87 | ×1.87 | ×1.96 |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | ×1.21 | ×1.17 | ×1.12 | ×1.26 |  |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off, long answers, context 8192 | 16 |  |  | ×1.11 | ×1.25 |  |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×1.34 | ×1.66 | ×1.65 | ×1.66 | ×1.73 |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off, long answers | 16 |  |  | ×1.66 | ×1.70 | ×1.99 |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×1.25 | ×1.62 | ×1.60 | ×1.49 | ×1.70 |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.61 | ×1.50 | ×1.72 |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | 16 | ×1.32 | ×1.51 | ×1.47 | ×1.53 | ×1.89 |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.47 | ×1.53 | ×1.84 |
| [RTX 5090](../gpus/rtx5090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.29 | ×1.27 | ×1.26 | ×1.42 | ×1.52 |
| [RTX 5090](../gpus/rtx5090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.25 | ×1.42 | ×1.71 |
| [RTX 5090](../gpus/rtx5090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | **×1.00** | ×1.04 | ×1.03 | ×1.16 | ×1.14 |
| [RTX 5090](../gpus/rtx5090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.02 | ×1.17 | ×1.14 |
| [RTX 5090](../gpus/rtx5090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | ×1.02 | ×1.10 | ×1.07 | ×1.14 | ×1.44 |
| [RTX 5090](../gpus/rtx5090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.07 | ×1.13 | ×1.10 |
| [RTX 5090](../gpus/rtx5090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off | 16 | ×1.07 | ×1.25 | ×1.29 | ×1.46 | ×1.58 |
| [RTX 5090](../gpus/rtx5090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.32 | ×1.45 | ×1.58 |
| [RTX 5090](../gpus/rtx5090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL | off | 16 | ×1.08 | ×1.24 | ×1.29 | ×1.42 | ×1.41 |
| [RTX 5090](../gpus/rtx5090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL | off, long answers, context 8192 | 16 |  |  | ×1.27 | ×1.41 | ×1.55 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.11 | ×1.16 | ×1.15 | ×1.70 | ×2.11 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.14 | ×1.19 | ×1.18 | ×1.74 | ×2.20 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | ×1.07 | ×1.23 | ×1.18 | ×1.73 | ×1.86 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.16 | ×1.68 | ×1.77 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.19 | ×1.75 | ×2.19 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.19 | ×1.74 | ×2.49 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.28 | ×1.64 | ×1.66 | ×2.07 | ×2.45 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.14 | ×1.16 | ×1.17 | ×1.68 | ×1.75 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.17 | ×1.71 | ×2.03 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.31 | ×1.57 | ×1.65 | ×1.99 | ×2.54 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.08 | ×1.10 | ×1.09 | ×1.54 | ×1.72 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.10 | ×1.55 | ×1.72 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.22 | ×1.46 | ×1.52 | ×1.98 | ×2.51 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.07 | ×1.11 | ×1.12 | ×1.29 | ×1.38 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.11 | ×1.28 | ×1.70 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×1.22 | ×1.33 | ×1.34 | ×1.46 | ×1.82 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.15 | ×1.05 | ×1.07 | ×1.78 | ×1.92 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.08 | ×1.77 | ×2.10 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.30 | ×1.54 | ×1.69 | ×1.91 | ×2.27 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.10 | ×1.13 | ×1.14 | ×1.63 | ×2.03 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.15 | ×1.65 | ×2.03 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.26 | ×1.53 | ×1.62 | ×1.92 | ×2.05 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.22 | ×1.28 | ×1.30 | ×1.93 | ×2.52 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.30 | ×1.86 | ×2.48 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.46 | ×1.78 | ×1.80 | ×2.43 | ×3.08 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.15 | ×1.10 | ×1.10 | ×1.24 | ×1.60 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.10 | ×1.25 | ×1.62 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.18 | ×1.07 | ×1.08 | ×1.33 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off, long answers | 16 |  |  | ×1.09 | ×1.33 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 | ×1.23 | ×1.29 | ×1.39 | ×1.30 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.05 | ×1.17 | ×1.20 | ×1.54 | ×1.51 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.20 | ×1.54 | ×1.50 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.16 | ×1.11 | ×1.13 | ×1.46 | ×1.34 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 8 | ×1.18 | ×1.20 | ×1.13 | ×1.47 | ×1.67 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 4 | ×1.13 | ×1.25 | ×1.13 | ×1.47 | ×1.43 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.12 | ×1.41 | ×1.57 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 8 |  |  | ×1.13 | ×1.47 | ×1.66 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 4 |  |  | ×1.13 | ×1.47 | ×1.41 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.21 | ×1.34 | ×1.38 | ×1.23 | ×1.49 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.20 | ×1.36 | ×1.41 | ×1.44 | ×1.31 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.42 | ×1.45 | ×1.55 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.21 | ×1.41 | ×1.44 | ×1.47 | ×1.61 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 8 | ×1.27 | ×1.64 | ×1.51 | ×1.53 | ×1.63 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 4 | ×1.15 | ×1.70 | ×1.50 | ×1.57 | ×1.62 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.46 | ×1.50 | ×1.67 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 8 |  |  | ×1.51 | ×1.54 | ×1.47 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 4 |  |  | ×1.49 | ×1.54 | ×1.66 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.33 | ×1.56 | ×1.61 | ×1.53 | ×1.68 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3, batch 512 | 16 |  |  |  |  | ×1.63 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×1.16 | ×1.40 | ×1.32 | ×1.30 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, batch 512 | 16 |  |  |  |  | ×1.24 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 8 | ×1.17 | ×1.63 | ×1.38 | ×1.35 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers, context 8192 | 16 |  |  | ×1.33 | ×1.29 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers, batch 512 | 16 |  |  |  |  | ×1.23 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers | 8 |  |  | ×1.39 | ×1.35 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.22 | ×1.18 | ×1.17 | ×1.22 | ×1.51 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 8 | ×1.20 | ×1.45 | ×1.22 | ×1.26 | ×1.53 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.17 | ×1.23 | ×1.39 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 8 |  |  | ×1.21 | ×1.27 | ×1.57 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | ×1.15 | ×1.12 | ×1.08 | ×1.21 | ×1.32 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 8 | ×1.14 | ×1.16 | ×1.06 | ×1.21 | ×1.09 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.05 | ×1.19 | ×1.06 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off, long answers | 8 |  |  | ×1.06 | ×1.21 | ×1.35 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.08 | ×1.10 | ×1.10 | ×1.37 | ×1.46 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.12 | ×1.16 | ×1.12 | ×1.39 | ×1.46 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | ×1.06 | ×1.20 | ×1.12 | ×1.40 | ×1.84 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.10 | ×1.34 | ×1.41 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.12 | ×1.38 | ×1.78 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.12 | ×1.39 | ×1.55 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.19 | ×1.53 | ×1.45 | ×1.63 | ×1.91 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.08 | ×1.08 | ×1.09 | ×1.32 | ×1.66 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.09 | ×1.32 | ×1.65 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.19 | ×1.34 | ×1.44 | ×1.62 | ×2.05 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.07 | ×1.05 | ×1.05 | ×1.26 | ×1.33 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.05 | ×1.27 | ×1.85 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.17 | ×1.25 | ×1.33 | ×1.49 | ×1.79 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.04 | ×1.07 | ×1.06 | ×1.14 | ×1.49 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.07 | ×1.15 | ×1.49 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×1.15 | ×1.21 | ×1.27 | ×1.34 | ×1.53 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.10 | ×1.09 | ×1.10 | ×1.44 | ×1.71 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.11 | ×1.42 | ×1.54 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.20 | ×1.36 | ×1.56 | ×1.45 | ×2.24 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.06 | ×1.09 | ×1.09 | ×1.31 | ×1.38 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.10 | ×1.30 | ×1.65 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.16 | ×1.30 | ×1.37 | ×1.58 | ×1.91 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.15 | ×1.21 | ×1.23 | ×1.67 | ×2.02 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 8 | ×1.21 | ×1.32 | ×1.27 | ×1.67 | ×2.11 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 4 | ×1.10 | ×1.40 | ×1.28 | ×1.65 | ×1.74 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.23 | ×1.58 | ×1.95 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 8 |  |  | ×1.28 | ×1.65 | ×2.10 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 4 |  |  | ×1.29 | ×1.67 | ×1.75 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.29 | ×1.66 | ×1.61 | ×1.88 | ×2.06 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.05 | ×1.06 | ×1.07 | ×1.13 | ×1.16 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 8 | ×1.03 | ×1.32 | ×1.10 | ×1.17 | ×1.53 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.07 | ×1.14 | ×1.42 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 8 |  |  | ×1.10 | ×1.18 | ×1.52 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.16 | ×1.08 | ×1.09 | ×1.28 | ×1.66 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off, long answers | 16 |  |  | ×1.09 | ×1.28 | ×1.35 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 | ×1.24 | ×1.26 | ×1.33 | ×1.41 | ×1.77 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.15 | ×1.12 | ×1.14 | ×1.50 | ×1.43 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.14 | ×1.50 | ×1.69 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.15 | ×1.08 | ×1.09 | ×1.32 | ×1.35 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.09 | ×1.32 | ×1.35 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.22 | ×1.30 | ×1.30 | ×1.33 | ×1.43 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.15 | ×1.07 | ×1.09 | ×1.20 | ×1.59 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.08 | ×1.19 | ×1.57 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.20 | ×1.17 | ×1.25 | ×1.35 | ×1.58 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.27 | ×1.44 | ×1.49 | ×1.67 | ×2.11 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.52 | ×1.70 | ×1.80 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.26 | ×1.41 | ×1.47 | ×1.61 | ×2.01 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.49 | ×1.61 | ×1.72 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.46 | ×1.67 | ×1.78 | ×1.98 | ×2.39 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×1.30 | ×1.34 | ×1.40 | ×1.52 | ×2.04 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off, long answers | 16 |  |  | ×1.39 | ×1.51 | ×2.07 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | 16 | ×1.52 | ×1.54 | ×1.65 | ×1.77 | ×1.91 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3, batch 512 | 16 |  |  |  |  | ×2.18 |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | ×1.12 | ×1.14 | ×1.08 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off, long answers, context 8192 | 16 |  |  | ×1.08 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×1.24 | ×1.51 | ×1.47 | ×1.49 | ×1.85 |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off, long answers | 16 |  |  | ×1.47 | ×1.50 | ×1.87 |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×1.18 | ×1.47 | ×1.42 | ×1.51 | ×1.56 |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.41 | ×1.51 | ×1.84 |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | 16 | ×1.22 | ×1.37 | ×1.31 | ×1.35 | ×1.92 |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off, long answers, context 8192 | 16 |  |  | ×1.31 | ×1.35 | ×1.72 |
| [RTX 4090](../gpus/rtx4090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.36 | ×1.19 | ×1.19 | ×1.26 | ×1.66 |
| [RTX 4090](../gpus/rtx4090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.19 | ×1.25 | ×1.40 |
| [RTX 4090](../gpus/rtx4090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | ×1.07 | ×1.05 | ×1.02 | ×1.10 | ×1.45 |
| [RTX 4090](../gpus/rtx4090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.02 | ×1.10 | ×1.46 |
| [RTX 4090](../gpus/rtx4090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | ×1.06 | ×1.09 | ×1.07 | ×1.12 | ×1.48 |
| [RTX 4090](../gpus/rtx4090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.07 | ×1.12 | ×1.48 |
| [RTX 4090](../gpus/rtx4090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off | 16 | ×1.15 | ×1.18 | ×1.20 | ×1.38 | ×1.59 |
| [RTX 4090](../gpus/rtx4090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off, long answers, context 8192 | 16 |  |  | ×1.20 | ×1.39 | ×1.60 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.18 | ×1.15 | ×1.17 | ×1.46 | ×1.95 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.20 | ×1.19 | ×1.19 | ×1.51 | ×2.05 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | ×1.02 | ×1.22 | ×1.19 | ×1.51 | ×2.05 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.16 | ×1.45 | ×1.61 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.19 | ×1.51 | ×2.05 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.19 | ×1.51 | ×2.36 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.36 | ×1.60 | ×1.55 | ×1.87 | ×2.05 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.20 | ×1.16 | ×1.18 | ×1.47 | ×1.98 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.18 | ×1.47 | ×1.66 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.38 | ×1.50 | ×1.57 | ×1.97 | ×2.31 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.11 | ×1.12 | ×1.13 | ×1.37 | ×1.41 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.13 | ×1.37 | ×1.70 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.28 | ×1.36 | ×1.41 | ×1.65 | ×1.73 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.10 | ×1.11 | ×1.12 | ×1.23 | ×1.36 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.11 | ×1.23 | ×1.36 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×1.28 | ×1.26 | ×1.33 | ×1.25 | ×1.97 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.21 | ×1.18 | ×1.21 | ×1.63 | ×1.82 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.21 | ×1.63 | ×2.11 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.38 | ×1.58 | ×1.73 | ×1.75 | ×2.48 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.16 | ×1.14 | ×1.15 | ×1.42 | ×1.89 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.15 | ×1.42 | ×1.88 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.34 | ×1.42 | ×1.50 | ×1.76 | ×2.32 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.25 | ×1.22 | ×1.26 | ×1.68 | ×1.95 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.27 | ×1.67 | ×1.93 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.51 | ×1.74 | ×1.75 | ×2.16 | ×2.43 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.19 | ×1.06 | ×1.10 | ×1.22 | ×1.61 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.10 | ×1.22 | ×1.29 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.13 | ×1.21 | ×1.15 | ×1.39 | ×1.55 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 8 | ×1.15 | ×1.17 | ×1.13 | ×1.47 | ×1.48 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 4 | **×1.00** | ×1.23 | ×1.13 | ×1.49 | ×1.47 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.13 | ×1.41 | ×1.33 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 8 |  |  | ×1.12 | ×1.47 | ×1.47 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 4 |  |  | ×1.13 | ×1.48 | ×1.93 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.26 | ×1.30 | ×1.36 | ×1.44 | ×1.68 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 8 | ×1.34 | ×1.43 | ×1.40 | ×1.42 | ×1.44 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 4 | ×1.08 | ×1.56 | ×1.41 | ×1.43 | ×1.45 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers, context 8192 | 16 |  |  | ×1.35 | ×1.43 | ×1.45 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 8 |  |  | ×1.40 | ×1.42 | ×1.70 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 4 |  |  | ×1.42 | ×1.43 | ×1.46 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.11 | ×1.07 | ×1.07 | ×1.25 | ×1.30 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.14 | ×1.10 | ×1.09 | ×1.29 | ×1.66 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | **×0.96** | ×1.14 | ×1.09 | ×1.29 | ×1.95 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.09 | ×1.24 | ×1.57 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.09 | ×1.29 | ×1.35 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.09 | ×1.29 | ×1.35 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.20 | ×1.48 | ×1.36 | ×1.48 | ×2.03 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.12 | ×1.08 | ×1.08 | ×1.27 | ×1.57 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.08 | ×1.27 | ×1.57 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.22 | ×1.33 | ×1.41 | ×1.48 | ×1.91 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.05 | ×1.05 | ×1.05 | ×1.17 | ×1.51 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.05 | ×1.18 | ×1.52 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.14 | ×1.19 | ×1.28 | ×1.42 | ×1.64 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.11 | ×1.06 | ×1.06 | ×1.11 | ×1.20 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.06 | ×1.12 | ×1.20 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×1.21 | ×1.24 | ×1.21 | ×1.14 | ×1.36 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3, batch 512 | 16 |  |  |  |  | ×1.59 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.15 | ×1.06 | ×1.07 | ×1.34 | ×1.87 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.07 | ×1.34 | ×1.40 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.25 | ×1.36 | ×1.49 | ×1.59 | ×1.82 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.10 | ×1.06 | ×1.07 | ×1.21 | ×1.25 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.07 | ×1.22 | ×1.27 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.20 | ×1.25 | ×1.33 | ×1.45 | ×1.90 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.21 | ×1.13 | ×1.15 | ×1.39 | ×1.50 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 8 | ×1.27 | ×1.19 | ×1.18 | ×1.47 | ×2.21 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 4 | **×0.96** | ×1.25 | ×1.18 | ×1.46 | ×1.94 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.16 | ×1.36 | ×1.72 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 8 |  |  | ×1.18 | ×1.46 | ×1.57 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 4 |  |  | ×1.19 | ×1.46 | ×1.59 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.33 | ×1.62 | ×1.51 | ×1.73 | ×1.88 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.03 | ×1.14 | ×1.06 | ×1.11 | ×1.41 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 8 | ×1.00 | ×1.19 | ×1.05 | ×1.14 | ×1.49 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.05 | ×1.11 | ×1.41 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 8 |  |  | ×1.06 | ×1.15 | ×1.48 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.13 | ×1.05 | ×1.05 | ×1.15 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off, long answers | 16 |  |  | ×1.05 | ×1.16 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 | ×1.18 | ×1.19 | ×1.21 | ×1.13 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.13 | ×1.07 | ×1.08 | ×1.37 | ×1.42 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.08 | ×1.36 | ×1.42 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.14 | ×1.05 | ×1.06 | ×1.20 | ×1.63 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.06 | ×1.19 | ×1.62 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.18 | ×1.17 | ×1.21 | ×1.11 | ×1.44 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.24 | ×1.24 | ×1.29 | ×1.24 | ×1.47 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.29 | ×1.24 | ×1.29 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.22 | ×1.23 | ×1.27 | ×1.25 | ×1.54 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.27 | ×1.25 | ×1.37 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.29 | ×1.38 | ×1.44 | ×1.29 | ×1.34 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×1.22 | ×1.26 | ×1.16 |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off, long answers | 16 |  |  | ×1.15 |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×1.12 | ×1.24 | ×1.14 | ×1.13 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, batch 512 | 16 |  |  |  |  | ×1.27 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers, context 8192 | 16 |  |  | ×1.14 | ×1.13 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers, batch 512 | 16 |  |  |  |  | ×1.10 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.27 | ×1.08 | ×1.06 | ×1.13 | ×1.27 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.08 | ×1.13 | ×1.41 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | ×1.02 | ×1.04 | ×1.01 | ×1.05 | **×0.99** |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.01 | ×1.05 | ×1.00 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.09 | ×1.05 | ×1.06 | ×1.14 | ×1.49 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.11 | ×1.09 | ×1.07 | ×1.18 | ×1.27 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | **×0.95** | ×1.12 | ×1.07 | ×1.19 | ×1.58 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.06 | ×1.14 | ×1.48 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.07 | ×1.19 | ×1.27 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.07 | ×1.19 | ×1.58 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.18 | ×1.24 | ×1.31 | ×1.39 | ×1.58 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.09 | ×1.06 | ×1.06 | ×1.16 | ×1.50 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.06 | ×1.16 | ×1.21 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.17 | ×1.26 | ×1.34 | ×1.40 | ×1.44 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.03 | ×1.05 | ×1.05 | ×1.10 | ×1.45 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.05 | ×1.10 | ×1.15 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.10 | ×1.16 | ×1.20 | ×1.31 | ×1.37 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.06 | ×1.04 | ×1.04 | ×1.07 | ×1.41 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.04 | ×1.07 | ×1.41 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×1.14 | ×1.16 | ×1.21 | ×1.25 | ×1.28 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.12 | ×1.06 | ×1.07 | ×1.22 | ×1.57 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.07 | ×1.22 | ×1.32 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.21 | ×1.33 | ×1.44 | ×1.35 | ×1.94 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.07 | ×1.05 | ×1.05 | ×1.13 | ×1.75 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.05 | ×1.13 | ×1.47 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.15 | ×1.20 | ×1.32 | ×1.35 | ×1.73 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.14 | ×1.10 | ×1.11 | ×1.28 | ×1.34 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.11 | ×1.25 | ×1.30 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.24 | ×1.54 | ×1.42 | ×1.58 | ×2.24 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.03 | ×1.03 | ×1.03 | ×1.05 | ×1.07 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.03 | ×1.05 | ×1.07 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.07 | ×1.20 | ×1.23 | ×1.45 | ×1.34 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off, long answers | 16 |  |  | ×1.22 | ×1.45 | ×1.60 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 | ×1.11 | ×1.40 | ×1.41 | ×1.03 | ×1.58 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.05 | ×1.38 | ×1.45 | ×1.55 | ×1.58 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.44 | ×1.55 | ×1.57 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.07 | ×1.26 | ×1.29 | ×1.51 | ×1.67 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.29 | ×1.51 | ×1.43 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.10 | ×1.34 | ×1.45 | ×1.14 | ×1.43 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.08 | ×1.03 | ×1.04 | ×1.16 | ×1.14 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.04 | ×1.15 | ×1.42 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.12 | ×1.13 | ×1.16 | ×1.09 | ×1.51 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.11 | ×1.37 | ×1.42 | ×1.45 | ×1.65 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.43 | ×1.45 | ×1.46 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.09 | ×1.39 | ×1.43 | ×1.43 | ×1.50 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.42 | ×1.43 | ×1.96 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | mtp ×3 | 16 | ×1.18 | ×1.47 | ×1.55 | ×1.57 | ×1.56 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×1.19 | ×1.27 | ×1.30 | ×1.43 | ×1.47 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off, long answers | 16 |  |  | ×1.29 | ×1.44 | ×1.51 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | 16 | ×1.30 | ×1.45 | ×1.52 | ×1.48 | ×1.57 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3, batch 512 | 16 |  |  |  |  | ×1.80 |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | **×0.98** | ×1.13 | ×1.06 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off, long answers, context 8192 | 16 |  |  | ×1.07 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×1.08 | ×1.60 | ×1.55 | ×1.39 | ×1.50 |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off, long answers | 16 |  |  | ×1.55 | ×1.41 | ×1.78 |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×1.04 | ×1.49 | ×1.43 | ×1.22 | ×1.29 |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.42 | ×1.24 | ×1.31 |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | 16 | ×1.13 | ×1.48 | ×1.46 | ×1.24 | ×1.48 |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off, long answers, context 8192 | 16 |  |  | ×1.42 | ×1.24 | ×1.28 |
| [RTX 3090](../gpus/rtx3090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.14 | ×1.17 | ×1.16 | ×1.19 | ×1.44 |
| [RTX 3090](../gpus/rtx3090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.15 | ×1.20 | ×1.44 |
| [RTX 3090](../gpus/rtx3090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | **×0.98** | ×1.13 | ×1.14 | ×1.41 | ×1.12 |
| [RTX 3090](../gpus/rtx3090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.14 | ×1.41 | ×1.35 |
| [RTX 3090](../gpus/rtx3090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | ×1.01 | ×1.06 | ×1.07 | **×0.95** | **×0.93** |
| [RTX 3090](../gpus/rtx3090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.06 | **×0.95** | ×1.23 |
| [RTX 3090](../gpus/rtx3090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off | 16 | ×1.05 | ×1.12 | ×1.16 | ×1.30 | ×1.50 |
| [RTX 3090](../gpus/rtx3090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off, long answers, context 8192 | 16 |  |  | ×1.14 | ×1.31 | ×1.51 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.04 | ×1.34 | ×1.13 | ×1.40 | ×1.49 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.06 | ×1.21 | ×1.15 | ×1.43 | ×1.87 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | **×0.90** | ×1.25 | ×1.15 | ×1.43 | ×1.87 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.13 | ×1.37 | ×1.45 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.15 | ×1.43 | ×1.85 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.15 | ×1.43 | ×1.57 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.13 | ×1.52 | ×1.43 | ×1.54 | ×1.97 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.06 | ×1.14 | ×1.16 | ×1.42 | ×1.49 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.16 | ×1.43 | ×2.06 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.15 | ×1.43 | ×1.49 | ×1.47 | ×1.87 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.01 | ×1.03 | ×1.03 | ×1.30 | ×1.67 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.03 | ×1.31 | ×1.40 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.10 | ×1.29 | ×1.32 | ×1.51 | ×1.63 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.01 | ×1.10 | ×1.10 | ×1.20 | ×1.61 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.10 | ×1.20 | ×1.29 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | ×1.09 | ×1.23 | ×1.30 | ×1.23 | ×1.52 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.03 | ×1.26 | ×1.31 | ×1.65 | ×1.85 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.30 | ×1.66 | ×1.86 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.12 | ×1.54 | ×1.67 | ×1.35 | ×1.78 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.04 | ×1.11 | ×1.12 | ×1.34 | ×1.73 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.13 | ×1.36 | ×1.43 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.12 | ×1.40 | ×1.37 | ×1.34 | ×1.80 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.07 | ×1.55 | ×1.27 | ×1.62 | ×1.77 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.25 | ×1.59 | ×2.08 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.18 | ×1.71 | ×1.62 | ×1.58 | ×2.14 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.00 | ×1.05 | ×1.08 | ×1.14 | ×1.47 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.08 | ×1.13 | ×1.13 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.05 | ×1.13 | ×1.15 | ×1.74 | ×1.83 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 8 | ×1.07 | ×1.30 | ×1.16 | ×1.79 | ×1.77 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 4 | **×0.91** | ×1.36 | ×1.16 | ×1.79 | ×1.60 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.14 | ×1.71 | ×1.51 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 8 |  |  | ×1.15 | ×1.79 | ×1.77 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 4 |  |  | ×1.16 | ×1.79 | ×1.77 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.10 | ×1.24 | ×1.26 | ×1.18 | ×1.32 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 8 | ×1.15 | ×1.51 | ×1.28 | ×1.18 | ×1.33 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 4 | **×0.92** | ×1.63 | ×1.30 | ×1.19 | ×1.35 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers, context 8192 | 16 |  |  | ×1.26 | ×1.20 | ×1.19 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 8 |  |  | ×1.28 | ×1.20 | ×1.37 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 4 |  |  | ×1.29 | ×1.21 | ×1.21 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.05 | ×1.07 | ×1.09 | ×1.19 | ×1.56 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.07 | ×1.17 | ×1.09 | ×1.23 | ×1.64 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | **×0.89** | ×1.23 | ×1.09 | ×1.23 | ×1.32 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.08 | ×1.19 | ×1.54 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.09 | ×1.23 | ×1.63 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.10 | ×1.23 | ×1.32 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.12 | ×1.23 | ×1.31 | ×1.22 | ×1.52 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.05 | ×1.08 | ×1.09 | ×1.19 | ×1.55 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.09 | ×1.19 | ×1.26 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.12 | ×1.27 | ×1.33 | ×1.17 | ×1.32 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | **×0.99** | ×1.06 | ×1.06 | ×1.21 | ×1.50 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.06 | ×1.21 | ×1.50 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.06 | ×1.18 | ×1.28 | ×1.32 | ×1.71 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | **×0.92** | ×1.05 | ×1.05 | ×1.08 | ×1.43 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.05 | ×1.08 | ×1.43 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | **×0.98** | ×1.16 | ×1.19 | ×1.27 | ×1.20 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3, batch 512 | 16 |  |  |  |  | ×1.82 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.03 | ×1.02 | ×1.03 | ×1.50 | ×1.65 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.03 | ×1.50 | ×1.65 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.11 | ×1.42 | ×1.56 | ×1.12 | ×1.53 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.02 | ×1.07 | ×1.07 | ×1.18 | ×1.23 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.08 | ×1.17 | ×1.23 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.09 | ×1.22 | ×1.29 | ×1.17 | ×1.32 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.06 | ×1.50 | ×1.16 | ×1.35 | ×1.50 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 8 | ×1.13 | ×1.29 | ×1.17 | ×1.41 | ×1.93 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 4 | **×0.85** | ×1.39 | ×1.17 | ×1.41 | ×1.57 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.15 | ×1.32 | ×1.74 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 8 |  |  | ×1.17 | ×1.42 | ×1.57 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 4 |  |  | ×1.17 | ×1.42 | ×1.58 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.16 | ×1.27 | ×1.40 | ×1.22 | ×1.70 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | **×0.96** | ×1.02 | ×1.05 | ×1.04 | ×1.36 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 8 | **×0.92** | ×1.44 | ×1.08 | ×1.10 | ×1.46 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.05 | ×1.03 | ×1.04 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 8 |  |  | ×1.07 | ×1.09 | ×1.46 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.04 | ×1.69 | ×1.86 | ×1.97 | ×1.96 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 8 | ×1.04 | ×1.91 | ×1.85 | ×1.93 |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 4 | **×0.94** | ×1.82 | ×1.84 | ×1.92 | ×1.97 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers, context 8192 | 16 |  |  | ×1.80 | ×1.93 | ×2.16 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 8 |  |  | ×1.84 | ×1.92 |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 4 |  |  | ×1.83 | ×1.91 | ×1.97 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.09 | ×1.10 | ×1.17 | ×1.60 | ×2.44 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.08 | ×1.22 | ×1.19 | ×1.61 | ×2.26 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | **×0.90** | ×1.16 | ×1.18 | ×1.59 | ×2.24 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.16 | ×1.56 | ×2.15 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.18 | ×1.60 | ×2.48 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.18 | ×1.59 | ×2.45 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | ×1.18 | ×1.35 | ×1.66 | ×1.61 | ×2.20 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.06 | ×1.11 | ×1.18 | ×1.61 | ×2.47 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.17 | ×1.60 | ×2.44 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | ×1.17 | ×1.38 | ×1.65 | ×1.63 | ×1.76 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.01 | ×1.07 | ×1.12 | ×1.38 | ×2.12 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.12 | ×1.38 | ×1.88 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | ×1.10 | ×1.19 | ×1.44 | ×1.59 | ×1.68 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | **×0.77** | ×1.08 | ×1.12 | ×1.27 | ×1.72 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, batch 512 | 16 |  |  |  |  | ×1.45 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers, context 8192 | 16 |  |  | ×1.11 | ×1.27 | ×1.71 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers, batch 512 | 16 |  |  |  |  | ×1.72 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3, context 2048 | 16 |  |  | ×1.31 | ×1.55 | ×1.52 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.05 | ×1.44 | ×1.59 | ×1.78 | ×2.06 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.57 | ×1.77 | ×2.28 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | ×1.15 | ×1.44 | ×1.79 | ×1.48 | ×1.82 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.04 | ×1.09 | ×1.15 | ×1.49 | ×2.05 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.14 | ×1.49 | ×2.04 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | ×1.13 | ×1.28 | ×1.55 | ×1.59 | ×1.90 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.06 | ×1.44 | ×1.23 | ×1.77 | ×2.58 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 8 | ×1.10 | ×1.31 | ×1.27 | ×1.84 | ×2.52 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 4 | **×0.84** | ×1.21 | ×1.26 | ×1.82 | ×2.47 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.23 | ×1.77 | ×2.52 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 8 |  |  | ×1.26 | ×1.84 | ×2.75 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 4 |  |  | ×1.26 | ×1.81 | ×2.45 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | ×1.18 | ×1.48 | ×1.73 | ×1.90 | ×2.22 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | **×0.97** | **×0.86** | ×1.10 | ×1.42 | ×2.27 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 8 | **×0.89** | ×1.01 | ×1.11 | ×1.42 | ×2.33 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.09 | ×1.37 | ×2.04 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 8 |  |  | ×1.11 | ×1.41 | ×2.10 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | **×0.47** | ×1.17 | ×1.11 | ×1.21 | ×1.12 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off, long answers | 16 |  |  | ×1.09 | ×1.21 | **×0.99** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 | **×0.47** | **×0.84** | ×1.21 | **×0.74** | **×0.42** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | **×0.46** | ×1.39 | ×1.15 | ×1.18 | ×1.42 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.02 | ×1.08 | ×1.38 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | mtp ×3 | 16 | **×0.47** | **×0.82** | ×1.11 | ×1.02 | **×0.39** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | **×0.45** | ×1.10 | ×1.10 | ×1.11 | ×1.16 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off, long answers | 16 |  |  | ×1.09 | ×1.11 | ×1.16 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | mtp ×3 | 16 | **×0.48** | **×0.79** | ×1.12 | **×0.99** | **×0.78** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | **×0.94** | **×0.96** | ×1.01 | **×0.93** |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off, batch 512 | 16 |  |  |  |  | ×1.01 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off, long answers, context 8192 | 16 |  |  | ×1.01 | **×0.93** |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off, long answers, batch 512 | 16 |  |  |  |  | ×1.02 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | **×0.69** | ×1.14 | ×1.23 | ×1.09 | ×1.11 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off, long answers | 16 |  |  | ×1.23 | ×1.08 | ×1.12 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | 16 | **×0.95** | ×1.12 | ×1.23 | ×1.03 | ×1.02 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.22 | ×1.04 | ×1.15 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.05 | ×1.08 | ×1.14 | **×0.99** | ×1.03 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.15 | ×1.01 | ×1.05 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | **×0.95** | **×0.98** | ×1.05 | ×1.21 | ×1.35 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.05 | ×1.22 | ×1.36 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL | off | 16 | ×1.06 | **×0.97** | ×1.08 | ×1.11 | ×1.16 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL | off, long answers, context 8192 | 16 |  |  | ×1.09 | ×1.11 | ×1.15 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | **×0.44** | ×1.33 | ×1.11 | ×1.38 | ×1.65 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.05 | ×1.38 | ×1.16 | ×1.44 | ×1.51 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | **×0.38** | **×0.94** | ×1.08 | ×1.34 | ×1.42 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.11 | ×1.36 | ×1.58 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.16 | ×1.44 | ×1.52 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.08 | ×1.35 | ×1.61 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | mtp ×3 | 16 | **×0.49** | **×0.91** | ×1.52 | ×1.27 | **×0.54** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | **×0.44** | ×1.14 | ×1.13 | ×1.44 | ×1.44 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.14 | ×1.43 | ×1.84 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | mtp ×3 | 16 | **×0.48** | **×0.79** | ×1.48 | ×1.22 | **×0.53** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | **×0.43** | ×1.13 | ×1.12 | ×1.11 | ×1.36 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.12 | ×1.11 | ×1.57 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | mtp ×3 | 16 | **×0.43** | **×0.73** | ×1.15 | ×1.30 | **×0.64** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | **×0.43** | ×1.12 | ×1.11 | ×1.20 | ×1.59 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.12 | ×1.19 | ×1.31 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | mtp ×3 | 16 | **×0.47** | **×0.76** | ×1.23 | ×1.52 | **×0.73** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | **×0.46** | ×1.19 | ×1.18 | ×1.58 | ×1.48 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.18 | ×1.58 | ×1.67 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | mtp ×3 | 16 | **×0.46** | **×0.79** | ×1.47 | ×1.13 | **×0.58** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | **×0.44** | ×1.10 | ×1.09 | ×1.31 | ×1.37 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.09 | ×1.31 | ×1.36 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | mtp ×3 | 16 | **×0.46** | **×0.78** | ×1.30 | ×1.20 | **×0.59** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | **×0.36** | ×1.44 | ×1.13 | ×1.64 | ×1.72 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.11 | ×1.61 | ×1.69 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | mtp ×3 | 16 | **×0.38** | **×0.77** | ×1.46 | ×1.25 | **×0.59** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | **×0.77** | **×0.94** | ×1.05 | ×1.17 | ×1.17 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.06 | ×1.16 | ×1.55 |

<sub>Measured 2026-11-27 – 2026-11-30 · [methodology](../../methodology.md)</sub>

<details><summary>Server flags of every row</summary>

```
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 2048 -ctk f16 -ctv f16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk bf16 -ctv bf16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk bf16 -ctv bf16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk f16 -ctv f16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk q4_0 -ctv q4_0 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 32768 -ctk q8_0 -ctv q8_0 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 8192 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 1 -c 8192 -ctk f16 -ctv f16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 2048 -ub 2048 -np 4 -c 32768 -ctk bf16 -ctv bf16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 4 -c 32768 -ctk bf16 -ctv bf16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 2048 -ub 2048 -np 4 -c 32768 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 4 -c 32768 -ctk f16 -ctv f16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 2048 -ub 2048 -np 4 -c 32768 -ctk q4_0 -ctv q4_0 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 4 -c 32768 -ctk q8_0 -ctv q8_0 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 16384 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 16384 -ctk f16 -ctv f16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 65536 -ctk bf16 -ctv bf16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 65536 -ctk bf16 -ctv bf16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 65536 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 65536 -ctk f16 -ctv f16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 65536 -ctk q4_0 -ctv q4_0 --jinja
-ngl 999 -fa on -b 2048 -ub 2048 -np 8 -c 65536 -ctk q8_0 -ctv q8_0 --jinja
-ngl 999 -fa on -b 512 -ub 512 -np 1 -c 32768 -ctk f16 -ctv f16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
-ngl 999 -fa on -b 512 -ub 512 -np 8 -c 65536 -ctk f16 -ctv f16 --jinja
-ngl 999 -fa on -b 512 -ub 512 -np 8 -c 65536 -ctk f16 -ctv f16 --jinja --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 3
```

</details>
