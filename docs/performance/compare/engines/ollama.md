# NInferno against Ollama

[Ollama](https://github.com/ollama/ollama) `0.40.18` · [all comparisons](../README.md)

Every comparison with this engine: NInferno's ratio over it per measurement (above 1 NInferno is faster, **bold** slower). Inputs identical within a row ([rules](../README.md)).

| Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---:|---:|---:|---:|---:|
| off | ×1.09 (0.38–1.72) · 128/148 | ×1.12 (0.86–2.13) · 143/148 | – | – | – |
| off, KV 4 bits | **×0.96** (0.40–1.17) · 8/20 | ×1.25 (0.95–1.84) · 19/20 | – | – | – |
| off, KV 8 bits | ×1.13 (0.89–1.39) · 25/27 | ×1.23 (1.00–1.93) · 26/27 | – | – | – |
| off, long answers | – | – | ×1.13 (1.01–2.21) · 141/141 | ×1.96 (0.93–7.15) · 135/137 | ×2.45 (1.05–10.62) · 123/123 |
| off, long answers, KV 4 bits | – | – | ×1.19 (1.08–1.84) · 17/17 | ×2.17 (1.36–5.20) · 18/18 | ×2.86 (1.64–7.66) · 15/15 |
| off, long answers, KV 8 bits | – | – | ×1.18 (1.06–1.84) · 27/27 | ×1.96 (1.22–5.22) · 22/22 | ×2.62 (1.37–7.61) · 19/19 |
| off, long answers, context 8192 | – | – | ×1.25 (1.02–1.80) · 13/13 | – | – |

| GPU | Model | Weights | Speculation | KV | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.18 | ×1.11 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off, long answers | 16 |  |  | ×1.14 | ×2.12 | ×2.35 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.16 | ×1.16 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  |  |  | ×3.30 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.17 | ×1.12 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.16 | ×2.95 | ×3.71 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.13 | ×1.08 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.09 | ×2.80 | ×3.88 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.32 | ×1.44 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.50 | ×3.85 | ×4.69 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.31 | ×1.44 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.48 | ×4.22 | ×5.01 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×1.39 | ×1.38 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off, long answers | 16 |  |  | ×1.43 | ×4.01 | ×5.05 |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | ×1.19 | ×1.18 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off, long answers, context 8192 | 16 |  |  | ×1.16 | ×1.56 |  |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×1.49 | ×1.71 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off, long answers | 16 |  |  | ×1.71 | ×3.66 | ×4.42 |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×1.34 | ×1.64 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.62 | ×3.81 | ×4.89 |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | 16 | ×1.40 | ×1.52 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.49 | ×2.95 | ×3.78 |
| [RTX 5090](../gpus/rtx5090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.32 | ×1.29 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.29 | ×2.32 | ×3.12 |
| [RTX 5090](../gpus/rtx5090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | ×1.02 | ×1.06 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.05 | ×1.35 | ×1.71 |
| [RTX 5090](../gpus/rtx5090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | ×1.00 | ×1.10 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.08 | ×1.32 | ×1.71 |
| [RTX 5090](../gpus/rtx5090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off | 16 | ×1.11 | ×1.26 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.29 | ×3.47 | ×4.37 |
| [RTX 5090](../gpus/rtx5090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL | off | 16 | ×1.09 | ×1.25 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL | off, long answers, context 8192 | 16 |  |  | ×1.43 | ×2.51 | ×2.94 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.14 | ×1.16 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.16 | ×1.20 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | ×1.09 | ×1.24 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.17 | ×5.00 |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.19 | ×5.22 | ×7.61 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.20 | ×5.20 | ×7.66 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.16 | ×1.17 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.18 | ×4.39 | ×6.52 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.09 | ×1.11 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.11 | ×3.71 | ×5.41 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.08 | ×1.13 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  |  | ×1.96 | ×2.77 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.18 | ×1.07 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.08 | ×5.09 | ×6.90 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.12 | ×1.15 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.15 | ×5.39 | ×7.45 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.24 | ×1.28 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.32 | ×7.15 | ×10.62 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.14 | ×1.10 |  |  |  |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.11 | ×3.62 | ×5.20 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.18 | ×1.07 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off, long answers | 16 |  |  | ×1.08 | ×1.74 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.06 | ×1.19 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.23 | ×2.22 | ×2.50 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.15 | ×1.09 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 8 | ×1.18 | ×1.22 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 4 | ×1.13 | ×1.26 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.11 | ×2.26 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 8 |  |  | ×1.13 | ×2.39 | ×2.62 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 4 |  |  | ×1.13 | ×2.38 | ×2.84 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.21 | ×1.38 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.45 | ×2.62 | ×2.95 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.23 | ×1.44 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 8 | ×1.30 | ×1.68 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 4 | ×1.17 | ×1.73 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.50 | ×3.08 | ×3.88 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 8 |  |  | ×1.56 | ×3.14 | ×3.55 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 4 |  |  | ×1.53 | ×3.10 | ×3.44 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×1.72 | ×2.13 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off, long answers | 16 |  |  | ×2.21 |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×1.20 | ×1.42 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 8 | ×1.22 | ×1.67 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers, context 8192 | 16 |  |  | ×1.80 | ×2.74 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers | 8 |  |  | ×1.42 | ×2.92 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.23 | ×1.21 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 8 | ×1.22 | ×1.49 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.21 | ×1.76 | ×2.19 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 8 |  |  | ×1.25 | ×1.53 | ×1.90 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | ×1.13 | ×1.09 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 8 | ×1.15 | ×1.18 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.06 | ×1.29 | ×1.21 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off, long answers | 8 |  |  | ×1.08 | ×1.22 | ×1.37 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.08 | ×1.10 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.12 | ×1.17 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | ×1.06 | ×1.20 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.11 | ×3.21 | ×4.40 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.13 |  | ×4.59 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.13 | ×3.35 | ×5.05 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.09 | ×1.10 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.10 | ×2.71 | ×4.04 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.07 | ×1.06 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.06 | ×2.31 | ×3.14 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.05 | ×1.08 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.08 |  | ×2.06 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.11 | ×1.11 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.11 | ×3.25 | ×4.50 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.06 | ×1.10 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.10 | ×3.38 | ×4.96 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.16 | ×1.22 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 8 | ×1.22 | ×1.35 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 4 | ×1.11 | ×1.41 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.25 | ×4.66 | ×6.66 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 8 |  |  | ×1.28 | ×4.91 | ×7.28 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 4 |  |  | ×1.28 | ×5.00 | ×6.69 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.05 | ×1.06 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 8 | ×1.05 | ×1.35 |  |  |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.08 | ×2.46 | ×3.49 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 8 |  |  | ×1.11 | ×2.53 | ×3.64 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.17 | ×1.08 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off, long answers | 16 |  |  | ×1.09 | ×1.71 | ×1.96 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.16 | ×1.12 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.14 | ×2.28 | ×2.65 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.17 | ×1.08 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.10 | ×2.23 | ×2.93 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.14 | ×1.07 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.08 | ×2.09 | ×3.20 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.29 | ×1.45 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.53 | ×2.90 | ×3.80 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.28 | ×1.41 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.47 | ×2.95 | ×3.64 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×1.35 | ×1.36 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off, long answers | 16 |  |  | ×1.42 | ×2.63 | ×3.78 |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | ×1.13 | ×1.15 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off, long answers, context 8192 | 16 |  |  | ×1.11 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×1.35 | ×1.52 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off, long answers | 16 |  |  | ×1.48 | ×2.47 | ×2.96 |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×1.26 | ×1.47 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.42 | ×2.90 | ×3.45 |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | 16 | ×1.28 | ×1.37 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off, long answers, context 8192 | 16 |  |  | ×1.45 | ×2.06 | ×2.96 |
| [RTX 4090](../gpus/rtx4090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.38 | ×1.19 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.19 | ×1.74 | ×2.43 |
| [RTX 4090](../gpus/rtx4090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | ×1.08 | ×1.05 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.03 | ×1.26 | ×1.70 |
| [RTX 4090](../gpus/rtx4090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | ×1.07 | ×1.09 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.07 | ×1.26 | ×1.72 |
| [RTX 4090](../gpus/rtx4090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off | 16 | ×1.20 | ×1.18 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off, long answers, context 8192 | 16 |  |  | ×1.42 | ×2.46 | ×2.89 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.20 | ×1.16 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.22 | ×1.20 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | ×1.03 | ×1.23 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.17 | ×3.19 | ×4.38 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.19 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.19 | ×3.39 |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.21 | ×1.16 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.19 | ×2.80 | ×3.91 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.13 | ×1.13 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.14 | ×2.39 | ×3.17 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.12 | ×1.11 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.12 | ×1.64 |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.23 | ×1.19 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.21 | ×3.59 | ×4.82 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.18 | ×1.15 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.16 | ×3.38 | ×4.98 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.27 | ×1.22 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.27 | ×4.38 | ×6.56 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.19 | ×1.06 |  |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.10 | ×2.74 | ×3.93 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.13 | ×1.09 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 8 | ×1.16 | ×1.18 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 4 | ×1.00 | ×1.24 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.11 | ×1.73 |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 8 |  |  | ×1.13 |  | ×2.21 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 4 |  |  | ×1.13 | ×1.89 | ×2.21 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 8 | ×1.39 | ×1.52 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 4 | ×1.12 | ×1.63 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 8 |  |  | ×1.49 |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 4 |  |  | ×1.48 | ×2.23 |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.12 | ×1.07 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.15 | ×1.12 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | **×0.97** | ×1.14 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.08 | ×1.98 |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.10 | ×2.10 |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.10 | ×2.11 |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.13 | ×1.08 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.09 | ×1.86 | ×2.74 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.06 | ×1.06 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.06 | ×1.61 | ×1.91 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.12 | ×1.06 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.06 |  | ×1.81 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.16 | ×1.07 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.08 | ×2.21 | ×2.96 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.11 | ×1.07 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.08 | ×2.09 | ×2.92 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.21 | ×1.13 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 8 | ×1.28 | ×1.21 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 4 | **×0.97** | ×1.26 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.16 | ×2.64 | ×3.41 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 8 |  |  | ×1.19 | ×2.83 | ×4.00 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 4 |  |  | ×1.19 | ×2.82 | ×3.75 |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.04 | ×1.03 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 8 | ×1.02 | ×1.16 |  |  |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.04 | ×1.79 |  |
| [RTX 4070 Ti](../gpus/rtx4070ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 8 |  |  | ×1.06 | ×1.82 | ×2.53 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.14 | ×1.05 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off, long answers | 16 |  |  | ×1.06 | ×1.27 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.14 | ×1.07 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.08 | ×1.58 | ×1.89 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.13 | ×1.05 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.06 | ×1.44 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.26 | ×1.25 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.30 | ×1.59 | ×2.11 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.23 | ×1.24 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.28 | ×1.66 | ×2.05 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×1.38 | ×1.42 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off, long answers | 16 |  |  | ×1.36 |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×1.14 | ×1.24 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers, context 8192 | 16 |  |  | ×1.25 | ×1.52 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.28 | ×1.08 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.07 | ×1.27 | ×1.63 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | ×1.03 | ×1.04 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.01 | ×1.10 | ×1.07 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.09 | ×1.06 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.12 | ×1.10 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | **×0.95** | ×1.13 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.06 | ×1.59 | ×1.81 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.08 | ×1.66 | ×2.08 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.08 |  | ×2.10 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.10 | ×1.06 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.07 | ×1.51 | ×1.80 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.04 | ×1.05 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.05 | ×1.35 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.07 | ×1.04 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  |  |  | ×1.57 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.13 | ×1.07 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.08 | ×1.75 | ×2.17 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.08 | ×1.06 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.06 | ×1.63 | ×2.01 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.15 | ×1.10 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.12 | ×2.01 | ×2.49 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | ×1.04 | ×1.03 |  |  |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.03 | ×1.45 | ×1.71 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | ×1.08 | ×1.20 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off, long answers | 16 |  |  | ×1.24 | ×1.70 | ×1.68 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.05 | ×1.39 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  |  | ×1.92 | ×2.23 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off | 16 | ×1.07 | ×1.26 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.30 | ×2.03 | ×2.33 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | ×1.06 | ×1.03 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.04 | ×1.72 | ×1.96 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 16 | ×1.12 | ×1.41 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.45 | ×2.07 | ×2.33 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off | 16 | ×1.12 | ×1.41 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.45 | ×2.23 | ×2.74 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | ×1.18 | ×1.28 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off, long answers | 16 |  |  | ×1.31 | ×2.23 | ×2.82 |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | **×0.96** | ×1.13 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off, long answers, context 8192 | 16 |  |  | ×1.09 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×1.12 | ×1.62 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off, long answers | 16 |  |  | ×1.58 | ×2.09 | ×2.57 |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off | 16 | ×1.08 | ×1.51 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.46 | ×2.01 | ×2.67 |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | 16 | ×1.14 | ×1.48 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off, long answers, context 8192 | 16 |  |  | ×1.56 | ×1.68 | ×2.10 |
| [RTX 3090](../gpus/rtx3090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.14 | ×1.16 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.17 | ×1.29 | ×1.46 |
| [RTX 3090](../gpus/rtx3090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off | 16 | **×0.98** | ×1.13 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-IQ3_XXS | off, long answers | 16 |  |  | ×1.15 | ×1.42 | ×1.35 |
| [RTX 3090](../gpus/rtx3090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | ×1.00 | ×1.06 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.07 | **×0.96** | ×1.25 |
| [RTX 3090](../gpus/rtx3090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off | 16 | ×1.07 | ×1.12 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS | off, long answers, context 8192 | 16 |  |  | ×1.28 | ×1.77 | ×2.14 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.05 | ×1.12 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.07 | ×1.22 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | **×0.90** | ×1.26 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  |  | ×2.54 |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.16 | ×2.66 | ×3.75 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  |  |  | ×3.80 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.07 | ×1.15 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.18 | ×2.31 |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.02 | ×1.03 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.04 | ×1.94 | ×2.45 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | ×1.01 | ×1.10 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.11 | ×1.49 | ×2.04 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.04 | ×1.27 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.32 | ×2.84 | ×3.23 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.05 | ×1.12 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.14 | ×2.63 | ×3.83 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.07 | ×1.23 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.28 | ×3.43 | ×5.28 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | **×1.00** | ×1.05 |  |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.09 | ×2.10 | ×2.97 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.04 | ×1.12 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 8 | ×1.07 | ×1.32 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 4 | **×0.91** | ×1.38 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  | ×1.14 | ×1.88 |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 8 |  |  | ×1.16 | ×1.98 | ×1.96 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 4 |  |  | ×1.16 | ×1.99 | ×1.81 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 8 | ×1.18 | ×1.55 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off | 4 | **×0.92** | ×1.65 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 8 |  |  | ×1.32 | ×1.61 |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ2_XXS | off, long answers | 4 |  |  | ×1.30 | ×1.57 |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.04 | ×1.08 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.08 | ×1.18 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | **×0.90** | ×1.24 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.09 | ×1.71 | ×2.39 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.10 |  | ×2.54 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  |  | ×1.80 | ×2.51 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.06 | ×1.08 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.10 | ×1.57 | ×2.18 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.00 | ×1.06 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.07 | ×1.51 | ×1.97 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | **×0.93** | ×1.05 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  | ×1.06 |  | ×2.03 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.03 | ×1.03 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.03 | ×2.01 | ×2.32 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.03 | ×1.07 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.08 | ×1.76 | ×2.42 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.07 | ×1.13 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 8 | ×1.13 | ×1.30 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 4 | **×0.85** | ×1.40 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.16 | ×2.18 | ×3.30 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 8 |  |  | ×1.18 | ×2.35 | ×3.14 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 4 |  |  | ×1.18 | ×2.31 | ×3.36 |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | **×0.95** | ×1.03 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 8 | **×0.93** | ×1.41 |  |  |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.05 | ×1.48 |  |
| [RTX 3060](../gpus/rtx3060.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 8 |  |  | ×1.08 | ×1.53 | ×2.41 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 16 | ×1.02 | ×1.66 |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 8 | ×1.04 | ×1.93 |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off | 4 | **×0.94** | ×1.84 |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 16 |  |  |  | ×2.53 |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 8 |  |  | ×1.84 | ×1.94 |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ2_XXS | off, long answers | 4 |  |  | ×1.84 | ×1.93 | ×1.99 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | ×1.06 | ×1.10 |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.09 | ×1.23 |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | **×0.90** | ×1.17 |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.17 | ×1.56 | ×2.18 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.19 | ×1.67 |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  |  | ×1.64 |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | ×1.07 | ×1.12 |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.19 | ×1.62 | ×2.26 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | ×1.01 | ×1.08 |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.12 | ×1.40 | ×2.16 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | **×0.88** | ×1.26 |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers, context 8192 | 16 |  |  | ×1.13 | ×1.56 |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | ×1.06 | ×1.45 |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.59 | ×1.80 | ×2.33 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | ×1.04 | ×1.09 |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.15 | ×1.51 | ×2.31 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | ×1.06 | ×1.12 |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 8 | ×1.11 | ×1.33 |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 4 | **×0.84** | ×1.23 |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.23 | ×1.76 | ×2.57 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 8 |  |  | ×1.28 | ×1.93 | ×2.91 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 4 |  |  | ×1.27 | ×1.91 | ×2.86 |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | **×0.95** | **×0.86** |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 8 | **×0.89** | **×1.00** |  |  |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.09 | ×1.61 |  |
| [RTX 2080 Ti](../gpus/rtx2080ti.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 8 |  |  | ×1.11 | ×1.64 |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | **×0.49** | ×1.17 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off, long answers | 16 |  |  | ×1.11 | ×1.22 | ×1.13 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off | 16 | **×0.47** | ×1.09 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.04 | ×1.10 | ×1.38 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off | 16 | **×0.46** | ×1.12 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | off, long answers | 16 |  |  | ×1.12 | ×1.12 | ×1.18 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | ×1.05 | **×0.96** |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off, long answers, context 8192 | 16 |  |  | ×1.02 | **×0.93** |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | **×0.77** | ×1.16 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off, long answers | 16 |  |  | ×1.25 | ×1.09 | ×1.13 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off | 16 | ×1.09 | ×1.14 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B-A4B-it-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.26 | ×1.04 | ×1.16 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off | 16 | ×1.07 | ×1.09 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [gpt-oss-20b](../models/gpt-oss-20b.md) | gpt-oss-20b-MXFP4 | off, long answers | 16 |  |  | ×1.16 | ×1.01 | ×1.05 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off | 16 | **×0.97** | **×0.98** |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Muse Glimmer 30B](../models/muse-glimmer-30b.md) | Muse-Glimmer-30B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.06 | ×1.22 | ×1.17 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL | off | 16 | ×1.08 | **×0.98** |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL | off, long answers, context 8192 | 16 |  |  | ×1.11 | ×1.13 | ×1.17 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 16 | **×0.46** | ×1.12 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 8 | ×1.11 | ×1.40 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off | 4 | **×0.40** | **×0.95** |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 16 |  |  | ×1.12 | ×1.37 | ×1.61 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 8 |  |  | ×1.18 | ×1.47 | ×1.53 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | off, long answers | 4 |  |  | ×1.10 | ×1.36 | ×1.64 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off | 16 | **×0.46** | ×1.15 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | off, long answers | 16 |  |  | ×1.15 | ×1.46 | ×1.46 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off | 16 | **×0.45** | ×1.13 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | off, long answers | 16 |  |  | ×1.13 |  | ×1.59 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off | 16 | **×0.45** | ×1.13 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | off, long answers | 16 |  |  |  |  | ×1.61 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off | 16 | **×0.48** | ×1.20 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | off, long answers | 16 |  |  | ×1.20 | ×1.59 | ×1.49 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off | 16 | **×0.46** | ×1.11 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-9B](../models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | off, long answers | 16 |  |  | ×1.10 | ×1.32 | ×1.38 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off | 16 | **×0.38** | ×1.15 |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.5-4B](../models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | off, long answers | 16 |  |  | ×1.13 | ×1.62 | ×1.71 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off | 16 | **×0.81** | **×0.95** |  |  |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3-8B](../models/qwen3-8b.md) | Qwen3-8B-Q4_K_M | off, long answers | 16 |  |  | ×1.07 | ×1.17 | ×1.17 |

<sub>Measured 2026-11-27 – 2026-11-30 · [methodology](../../methodology.md)</sub>

<details><summary>Server flags of every row</summary>

```
OLLAMA_HOST=127.0.0.1:8080 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=f16 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 num_batch=2048
OLLAMA_HOST=127.0.0.1:8080 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q4_0 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 num_batch=2048
OLLAMA_HOST=127.0.0.1:8080 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 num_batch=2048
OLLAMA_HOST=127.0.0.1:8080 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=f16 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 num_batch=2048
OLLAMA_HOST=127.0.0.1:8080 OLLAMA_NUM_PARALLEL=4 OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=f16 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 num_batch=2048
OLLAMA_HOST=127.0.0.1:8080 OLLAMA_NUM_PARALLEL=4 OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q4_0 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 num_batch=2048
OLLAMA_HOST=127.0.0.1:8080 OLLAMA_NUM_PARALLEL=4 OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 num_batch=2048
OLLAMA_HOST=127.0.0.1:8080 OLLAMA_NUM_PARALLEL=8 OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=f16 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 num_batch=2048
OLLAMA_HOST=127.0.0.1:8080 OLLAMA_NUM_PARALLEL=8 OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q4_0 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 num_batch=2048
OLLAMA_HOST=127.0.0.1:8080 OLLAMA_NUM_PARALLEL=8 OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 num_batch=2048
```

</details>
