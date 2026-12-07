# Out of the box: NInferno drafting against other engines without speculation

[All comparisons](README.md) · the project README's first table. NInferno serves with speculative decoding by default (`--spec auto`); llama.cpp, ik_llama.cpp, Ollama, vLLM and SGLang do not draft unless set up to, while ninfer-all's and NInfer's docs start their servers drafting. Each pair below puts NInferno's drafting row beside another engine's row as that engine starts by default: without speculation, or (ninfer-all, NInfer) drafting with the same method and depth; everything else is the same.

- A pair counts only when both engines ran one GPU, one weights file (the same sha256, or the same pinned repository revision for vLLM and SGLang), the same prompts, 16-bit KV cache, 2048-token prefill batch and context, every answer 512 tokens; NInferno drafting with MTP ×3 (DFlash ×7 where NInferno has no MTP ×3 row). Its default `--spec auto` picks the drafter and depth per card and load; at 4 to 8 streams it runs about 8–12 % below MTP ×3 on RTX 30 cards and about 3 % below on an RTX 4090 (#1412, one model). The other engine without speculation (ninfer-all, whose docs start it drafting, with the same method and depth).
- NInferno's row is chosen by method, never by speed: MTP ×3 where measured, else DFlash ×7, else DFlash2 ×7. Its default `--spec auto` drafts with the method and depth tuned per GPU; these rows keep the comparison's fixed depth.
- The other engine's prompt token counts are NInferno's and every answer it wrote is 512 tokens long, as NInferno's.
- Ratio = NInferno's tokens per second over the other engine's: above 1 NInferno is faster; **bold**, slower. Prefill includes NInferno's drafter.
- Other rules: [all comparisons](README.md).

1272 pairs.

## Summary

Each cell: the median ratio over all pairs of that measurement, the lowest and highest, and how many NInferno wins of all.

| Against | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---:|---:|---:|---:|---:|
| [llama.cpp](engines/llama.cpp.md) | ×1.08 (0.34–1.40) · 72/86 | ×2.37 (1.18–3.12) · 86/86 | ×2.22 (1.69–2.67) · 86/86 | ×2.08 (0.98–3.01) · 86/87 | ×2.24 (0.55–3.32) · 73/83 |
| [llama.cpp](engines/llama.cpp.md), long answers | – | – | ×2.34 · 1/1 | ×2.16 · 1/1 | ×2.09 · 1/1 |
| [ik_llama.cpp](engines/ik_llama.cpp.md) | ×1.25 (0.95–2.39) · 84/86 | ×2.41 (1.13–3.18) · 86/86 | ×2.27 (1.98–2.84) · 77/77 | ×3.46 (1.71–5.78) · 76/76 | ×4.42 (1.02–6.80) · 70/70 |
| [Ollama](engines/ollama.md) | ×1.08 (0.37–1.38) · 74/86 | ×2.37 (1.06–2.87) · 86/86 | – | – | – |
| [Ollama](engines/ollama.md), long answers | – | – | ×2.34 · 1/1 | ×4.82 · 1/1 | ×5.97 · 1/1 |
| [vLLM](engines/vllm.md) | ×1.11 (0.57–3.67) · 22/29 | ×2.31 (1.20–3.21) · 29/29 | ×2.25 (1.15–2.86) · 29/29 | ×1.53 (0.61–2.32) · 27/28 | ×1.37 (0.62–2.14) · 25/28 |
| [SGLang](engines/sglang.md) | ×1.10 (0.57–11.12) · 15/20 | ×2.22 (1.59–4.50) · 20/20 | ×2.19 (1.66–4.32) · 20/20 | ×1.58 (1.15–7.22) · 23/23 | ×1.42 (1.01–10.85) · 23/23 |
| [ninfer-all](engines/ninfer-all.md) | **×0.95** (0.52–0.96) · 0/4 | ×1.04 (0.81–1.08) · 3/4 | ×1.03 (1.03–1.07) · 4/4 | ×1.01 (0.61–1.03) · 3/6 | **×0.93** (0.30–0.99) · 0/4 |

## Every pair

| GPU | Model | Weights | Measurement | NInferno speculation | NInferno | Against | Its speculation | Other | Ratio |
|---|---|---|---|---|---:|---|---|---:|---:|
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 4,281 | [llama.cpp](engines/llama.cpp.md) | off | 3,680 | ×1.16 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 4,281 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,989 | ×1.43 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 4,281 | [Ollama](engines/ollama.md) | off | 3,656 | ×1.17 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 4,281 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 4,475 | **×0.96** |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 256 | [llama.cpp](engines/llama.cpp.md) | off | 89.6 | ×2.86 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 256 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 82.9 | ×3.09 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 256 | [Ollama](engines/ollama.md) | off | 89.2 | ×2.87 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 256 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 237 | ×1.08 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 251 | [llama.cpp](engines/llama.cpp.md) | off | 95.3 | ×2.63 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 251 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 88.1 | ×2.84 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 251 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 235 | ×1.07 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 603 | [llama.cpp](engines/llama.cpp.md) | off | 276 | ×2.19 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 603 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 146 | ×4.12 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 603 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 604 | **×1.00** |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=8 | mtp ×3 | 851 | [llama.cpp](engines/llama.cpp.md) | off | 317 | ×2.69 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=8 | mtp ×3 | 851 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 160 | ×5.32 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=8 | mtp ×3 | 851 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 861 | **×0.99** |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | Prefill 24K | mtp ×3 | 6,062 | [vLLM](engines/vllm.md) | off | 10,602 | **×0.57** |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | Prefill 24K | mtp ×3 | 6,062 | [SGLang](engines/sglang.md) | off | 10,263 | **×0.59** |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | Decode @24K | mtp ×3 | 199 | [vLLM](engines/vllm.md) | off | 70.0 | ×2.84 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | Decode @24K | mtp ×3 | 199 | [SGLang](engines/sglang.md) | off | 70.7 | ×2.81 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | C=1 | mtp ×3 | 190 | [vLLM](engines/vllm.md) | off | 74.0 | ×2.57 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | C=1 | mtp ×3 | 190 | [SGLang](engines/sglang.md) | off | 75.8 | ×2.51 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | C=4 | mtp ×3 | 616 | [vLLM](engines/vllm.md) | off | 267 | ×2.30 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | C=4 | mtp ×3 | 616 | [SGLang](engines/sglang.md) | off | 190 | ×3.25 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | C=8 | mtp ×3 | 883 | [vLLM](engines/vllm.md) | off | 449 | ×1.97 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | C=8 | mtp ×3 | 883 | [SGLang](engines/sglang.md) | off | 191 | ×4.63 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 4,208 | [llama.cpp](engines/llama.cpp.md) | off | 3,649 | ×1.15 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 4,208 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 3,094 | ×1.36 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 4,208 | [Ollama](engines/ollama.md) | off | 3,621 | ×1.16 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 261 | [llama.cpp](engines/llama.cpp.md) | off | 94.5 | ×2.76 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 261 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 87.5 | ×2.98 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 261 | [Ollama](engines/ollama.md) | off | 93.7 | ×2.78 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=1 | mtp ×3 | 258 | [llama.cpp](engines/llama.cpp.md) | off | 101 | ×2.56 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=1 | mtp ×3 | 258 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 93.0 | ×2.77 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=4 | mtp ×3 | 600 | [llama.cpp](engines/llama.cpp.md) | off | 281 | ×2.13 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=4 | mtp ×3 | 600 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 148 | ×4.04 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=8 | mtp ×3 | 837 | [llama.cpp](engines/llama.cpp.md) | off | 376 | ×2.22 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=8 | mtp ×3 | 837 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 160 | ×5.23 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 4,210 | [llama.cpp](engines/llama.cpp.md) | off | 3,705 | ×1.14 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 4,210 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,876 | ×1.46 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 4,210 | [Ollama](engines/ollama.md) | off | 3,714 | ×1.13 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 202 | [llama.cpp](engines/llama.cpp.md) | off | 67.8 | ×2.98 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 202 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 69.2 | ×2.92 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 202 | [Ollama](engines/ollama.md) | off | 72.8 | ×2.78 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=1 | mtp ×3 | 204 | [llama.cpp](engines/llama.cpp.md) | off | 77.0 | ×2.65 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=1 | mtp ×3 | 204 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 72.8 | ×2.81 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=4 | mtp ×3 | 567 | [llama.cpp](engines/llama.cpp.md) | off | 252 | ×2.25 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=4 | mtp ×3 | 567 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 136 | ×4.17 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=8 | mtp ×3 | 844 | [llama.cpp](engines/llama.cpp.md) | off | 368 | ×2.30 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=8 | mtp ×3 | 844 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 149 | ×5.67 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | Prefill 24K | mtp ×3 | 10,401 | [vLLM](engines/vllm.md) | off | 8,121 | ×1.28 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | Prefill 24K | mtp ×3 | 10,401 | [SGLang](engines/sglang.md) | off | 8,394 | ×1.24 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | Decode @24K | mtp ×3 | 184 | [vLLM](engines/vllm.md) | off | 68.2 | ×2.69 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | Decode @24K | mtp ×3 | 184 | [SGLang](engines/sglang.md) | off | 40.8 | ×4.50 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | C=1 | mtp ×3 | 180 | [vLLM](engines/vllm.md) | off | 69.5 | ×2.59 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | C=1 | mtp ×3 | 180 | [SGLang](engines/sglang.md) | off | 41.7 | ×4.32 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | C=4 | mtp ×3 | 601 | [vLLM](engines/vllm.md) | off | 259 | ×2.32 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | C=4 | mtp ×3 | 601 | [SGLang](engines/sglang.md) | off | 83.2 | ×7.22 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | C=8 | mtp ×3 | 905 | [vLLM](engines/vllm.md) | off | 423 | ×2.14 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | NVFP4 | C=8 | mtp ×3 | 905 | [SGLang](engines/sglang.md) | off | 83.4 | ×10.85 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | Prefill 24K | dflash ×7 | 18,876 | [vLLM](engines/vllm.md) | off | 17,983 | ×1.05 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | Prefill 24K | dflash ×7 | 18,876 | [SGLang](engines/sglang.md) | off | 22,311 | **×0.85** |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | Decode @24K | dflash ×7 | 474 | [vLLM](engines/vllm.md) | off | 205 | ×2.31 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | Decode @24K | dflash ×7 | 474 | [SGLang](engines/sglang.md) | off | 231 | ×2.05 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | C=1 | dflash ×7 | 503 | [vLLM](engines/vllm.md) | off | 213 | ×2.36 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | C=1 | dflash ×7 | 503 | [SGLang](engines/sglang.md) | off | 250 | ×2.01 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | C=4 | dflash ×7 | 951 | [vLLM](engines/vllm.md) | off | 651 | ×1.46 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | C=4 | dflash ×7 | 951 | [SGLang](engines/sglang.md) | off | 826 | ×1.15 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | C=8 | dflash ×7 | 1,277 | [vLLM](engines/vllm.md) | off | 935 | ×1.37 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | AWQ | C=8 | dflash ×7 | 1,277 | [SGLang](engines/sglang.md) | off | 995 | ×1.28 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | Prefill 24K | mtp ×3 | 23,861 | [vLLM](engines/vllm.md) | off | 20,097 | ×1.19 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | Decode @24K | mtp ×3 | 645 | [vLLM](engines/vllm.md) | off | 270 | ×2.38 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | C=1 | mtp ×3 | 683 | [vLLM](engines/vllm.md) | off | 285 | ×2.39 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | C=4 | mtp ×3 | 1,312 | [vLLM](engines/vllm.md) | off | 820 | ×1.60 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | NVFP4 | C=8 | mtp ×3 | 1,574 | [vLLM](engines/vllm.md) | off | 1,111 | ×1.42 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 17,030 | [llama.cpp](engines/llama.cpp.md) | off | 13,586 | ×1.25 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 17,030 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 8,454 | ×2.01 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 17,030 | [Ollama](engines/ollama.md) | off | 13,190 | ×1.29 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 635 | [llama.cpp](engines/llama.cpp.md) | off | 242 | ×2.62 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 635 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 207 | ×3.07 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 635 | [Ollama](engines/ollama.md) | off | 238 | ×2.67 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=1 | mtp ×3 | 685 | [llama.cpp](engines/llama.cpp.md) | off | 260 | ×2.63 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=4 | mtp ×3 | 1,344 | [llama.cpp](engines/llama.cpp.md) | off | 585 | ×2.30 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=8 | mtp ×3 | 1,631 | [llama.cpp](engines/llama.cpp.md) | off | 750 | ×2.17 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Prefill 24K | mtp ×3 | 20,884 | [llama.cpp](engines/llama.cpp.md) | off | 14,899 | ×1.40 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Prefill 24K | mtp ×3 | 20,884 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 8,720 | ×2.39 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Prefill 24K | mtp ×3 | 20,884 | [Ollama](engines/ollama.md) | off | 15,122 | ×1.38 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Decode @24K | mtp ×3 | 625 | [llama.cpp](engines/llama.cpp.md) | off | 252 | ×2.48 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Decode @24K | mtp ×3 | 625 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 197 | ×3.18 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Decode @24K | mtp ×3 | 625 | [Ollama](engines/ollama.md) | off | 247 | ×2.53 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=1 | mtp ×3 | 691 | [llama.cpp](engines/llama.cpp.md) | off | 269 | ×2.57 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=1 long answers | mtp ×3 | 612 | [llama.cpp](engines/llama.cpp.md) | off | 262 | ×2.34 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=1 long answers | mtp ×3 | 612 | [Ollama](engines/ollama.md) | off | 262 | ×2.34 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=4 | mtp ×3 | 1,285 | [llama.cpp](engines/llama.cpp.md) | off | 543 | ×2.37 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=4 long answers | mtp ×3 | 1,203 | [llama.cpp](engines/llama.cpp.md) | off | 557 | ×2.16 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=4 long answers | mtp ×3 | 1,203 | [Ollama](engines/ollama.md) | off | 250 | ×4.82 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=8 | mtp ×3 | 1,607 | [llama.cpp](engines/llama.cpp.md) | off | 631 | ×2.55 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=8 long answers | mtp ×3 | 1,526 | [llama.cpp](engines/llama.cpp.md) | off | 729 | ×2.09 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=8 long answers | mtp ×3 | 1,526 | [Ollama](engines/ollama.md) | off | 256 | ×5.97 |
| [RTX 5090](gpus/rtx5090.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | NVFP4 | Prefill 24K | mtp ×3 | 5,053 | [vLLM](engines/vllm.md) | off | 5,919 | **×0.85** |
| [RTX 5090](gpus/rtx5090.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | NVFP4 | Decode @24K | mtp ×3 | 179 | [vLLM](engines/vllm.md) | off | 55.8 | ×3.21 |
| [RTX 5090](gpus/rtx5090.md) | [Gemma 4 31B](models/gemma-4-31b-it.md) | NVFP4 | C=1 | mtp ×3 | 194 | [vLLM](engines/vllm.md) | off | 67.9 | ×2.86 |
| [RTX 5090](gpus/rtx5090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | Prefill 24K | mtp ×3 | 31,198 | [vLLM](engines/vllm.md) | off | 23,199 | ×1.34 |
| [RTX 5090](gpus/rtx5090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | Decode @24K | mtp ×3 | 514 | [vLLM](engines/vllm.md) | off | 199 | ×2.59 |
| [RTX 5090](gpus/rtx5090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | C=1 | mtp ×3 | 572 | [vLLM](engines/vllm.md) | off | 228 | ×2.50 |
| [RTX 5090](gpus/rtx5090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | C=4 | mtp ×3 | 1,203 | [vLLM](engines/vllm.md) | off | 655 | ×1.84 |
| [RTX 5090](gpus/rtx5090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | C=8 | mtp ×3 | 1,601 | [vLLM](engines/vllm.md) | off | 980 | ×1.63 |
| [RTX 5090](gpus/rtx5090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | Prefill 24K | dflash ×7 | 23,889 | [vLLM](engines/vllm.md) | off | 20,092 | ×1.19 |
| [RTX 5090](gpus/rtx5090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | Prefill 24K | dflash ×7 | 23,889 | [SGLang](engines/sglang.md) | off | 28,078 | **×0.85** |
| [RTX 5090](gpus/rtx5090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | Decode @24K | dflash ×7 | 373 | [vLLM](engines/vllm.md) | off | 267 | ×1.40 |
| [RTX 5090](gpus/rtx5090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | Decode @24K | dflash ×7 | 373 | [SGLang](engines/sglang.md) | off | 205 | ×1.81 |
| [RTX 5090](gpus/rtx5090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=1 | dflash ×7 | 465 | [vLLM](engines/vllm.md) | off | 286 | ×1.62 |
| [RTX 5090](gpus/rtx5090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=1 | dflash ×7 | 465 | [SGLang](engines/sglang.md) | off | 265 | ×1.75 |
| [RTX 5090](gpus/rtx5090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=4 | dflash ×7 | 1,061 | [vLLM](engines/vllm.md) | off | 687 | ×1.54 |
| [RTX 5090](gpus/rtx5090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=4 | dflash ×7 | 1,061 | [SGLang](engines/sglang.md) | off | 606 | ×1.75 |
| [RTX 5090](gpus/rtx5090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=8 | dflash ×7 | 1,353 | [vLLM](engines/vllm.md) | off | 991 | ×1.37 |
| [RTX 5090](gpus/rtx5090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=8 | dflash ×7 | 1,353 | [SGLang](engines/sglang.md) | off | 809 | ×1.67 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | Prefill 24K | mtp ×3 | 22,640 | [vLLM](engines/vllm.md) | off | 36,105 | **×0.63** |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | Prefill 24K | mtp ×3 | 22,640 | [SGLang](engines/sglang.md) | off | 34,587 | **×0.65** |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | Decode @24K | mtp ×3 | 393 | [vLLM](engines/vllm.md) | off | 176 | ×2.23 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | Decode @24K | mtp ×3 | 393 | [SGLang](engines/sglang.md) | off | 191 | ×2.06 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=1 | mtp ×3 | 424 | [vLLM](engines/vllm.md) | off | 189 | ×2.25 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=1 | mtp ×3 | 424 | [SGLang](engines/sglang.md) | off | 209 | ×2.02 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=4 | mtp ×3 | 1,243 | [vLLM](engines/vllm.md) | off | 740 | ×1.68 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=4 | mtp ×3 | 1,243 | [SGLang](engines/sglang.md) | off | 792 | ×1.57 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=8 | mtp ×3 | 1,694 | [vLLM](engines/vllm.md) | off | 1,194 | ×1.42 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=8 | mtp ×3 | 1,694 | [SGLang](engines/sglang.md) | off | 1,255 | ×1.35 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Prefill 24K | dflash ×7 | 13,200 | [vLLM](engines/vllm.md) | off | 12,846 | ×1.03 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Prefill 24K | dflash ×7 | 13,200 | [SGLang](engines/sglang.md) | off | 12,767 | ×1.03 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Decode @24K | dflash ×7 | 460 | [vLLM](engines/vllm.md) | off | 189 | ×2.43 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Decode @24K | dflash ×7 | 460 | [SGLang](engines/sglang.md) | off | 193 | ×2.38 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=1 | dflash ×7 | 518 | [vLLM](engines/vllm.md) | off | 204 | ×2.53 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=1 | dflash ×7 | 518 | [SGLang](engines/sglang.md) | off | 213 | ×2.44 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=4 | dflash ×7 | 1,119 | [vLLM](engines/vllm.md) | off | 753 | ×1.49 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=4 | dflash ×7 | 1,119 | [SGLang](engines/sglang.md) | off | 735 | ×1.52 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=8 | dflash ×7 | 1,518 | [vLLM](engines/vllm.md) | off | 1,277 | ×1.19 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=8 | dflash ×7 | 1,518 | [SGLang](engines/sglang.md) | off | 1,243 | ×1.22 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 13,464 | [llama.cpp](engines/llama.cpp.md) | off | 12,204 | ×1.10 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 13,464 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 9,092 | ×1.48 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 13,464 | [Ollama](engines/ollama.md) | off | 11,890 | ×1.13 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 487 | [llama.cpp](engines/llama.cpp.md) | off | 198 | ×2.45 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 487 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 182 | ×2.67 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 487 | [Ollama](engines/ollama.md) | off | 198 | ×2.46 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 515 | [llama.cpp](engines/llama.cpp.md) | off | 220 | ×2.34 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 515 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 200 | ×2.57 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 1,542 | [llama.cpp](engines/llama.cpp.md) | off | 555 | ×2.78 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 1,542 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 333 | ×4.63 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 2,013 | [llama.cpp](engines/llama.cpp.md) | off | 671 | ×3.00 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 2,013 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 358 | ×5.62 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 14,078 | [llama.cpp](engines/llama.cpp.md) | off | 12,443 | ×1.13 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 14,078 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 9,377 | ×1.50 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 14,078 | [Ollama](engines/ollama.md) | off | 12,229 | ×1.15 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 518 | [llama.cpp](engines/llama.cpp.md) | off | 207 | ×2.50 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 518 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 190 | ×2.73 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 518 | [Ollama](engines/ollama.md) | off | 206 | ×2.52 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 541 | [llama.cpp](engines/llama.cpp.md) | off | 228 | ×2.37 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 541 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 209 | ×2.59 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 1,578 | [llama.cpp](engines/llama.cpp.md) | off | 590 | ×2.67 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 1,578 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 341 | ×4.62 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 2,147 | [llama.cpp](engines/llama.cpp.md) | off | 838 | ×2.56 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 2,147 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 366 | ×5.87 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 11,558 | [llama.cpp](engines/llama.cpp.md) | off | 10,807 | ×1.07 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 11,558 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 8,233 | ×1.40 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 11,558 | [Ollama](engines/ollama.md) | off | 10,684 | ×1.08 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 421 | [llama.cpp](engines/llama.cpp.md) | off | 170 | ×2.48 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 421 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 156 | ×2.69 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 421 | [Ollama](engines/ollama.md) | off | 169 | ×2.49 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 427 | [llama.cpp](engines/llama.cpp.md) | off | 184 | ×2.32 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 427 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 169 | ×2.53 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 1,350 | [llama.cpp](engines/llama.cpp.md) | off | 486 | ×2.78 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 1,350 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 305 | ×4.43 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 1,785 | [llama.cpp](engines/llama.cpp.md) | off | 691 | ×2.58 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 1,785 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 340 | ×5.24 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 13,571 | [llama.cpp](engines/llama.cpp.md) | off | 12,857 | ×1.06 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 13,571 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 9,489 | ×1.43 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 13,571 | [Ollama](engines/ollama.md) | off | 12,663 | ×1.07 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 361 | [llama.cpp](engines/llama.cpp.md) | off | 145 | ×2.48 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 361 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 137 | ×2.63 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 361 | [Ollama](engines/ollama.md) | off | 143 | ×2.53 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 356 | [llama.cpp](engines/llama.cpp.md) | off | 155 | ×2.30 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 356 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 147 | ×2.43 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 986 | [llama.cpp](engines/llama.cpp.md) | off | 490 | ×2.01 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 986 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 295 | ×3.34 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=8 | mtp ×3 | 1,503 | [llama.cpp](engines/llama.cpp.md) | off | 712 | ×2.11 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=8 | mtp ×3 | 1,503 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 342 | ×4.39 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 12,315 | [llama.cpp](engines/llama.cpp.md) | off | 10,874 | ×1.13 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 12,315 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 9,337 | ×1.32 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 12,315 | [Ollama](engines/ollama.md) | off | 10,560 | ×1.17 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 510 | [llama.cpp](engines/llama.cpp.md) | off | 249 | ×2.05 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 510 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 219 | ×2.33 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 510 | [Ollama](engines/ollama.md) | off | 245 | ×2.08 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 546 | [llama.cpp](engines/llama.cpp.md) | off | 278 | ×1.96 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 546 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 246 | ×2.22 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 1,365 | [llama.cpp](engines/llama.cpp.md) | off | 602 | ×2.27 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 1,365 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 357 | ×3.82 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 1,760 | [llama.cpp](engines/llama.cpp.md) | off | 770 | ×2.28 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 1,760 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 383 | ×4.60 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 13,280 | [llama.cpp](engines/llama.cpp.md) | off | 12,129 | ×1.09 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 13,280 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 9,099 | ×1.46 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 13,280 | [Ollama](engines/ollama.md) | off | 11,994 | ×1.11 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 475 | [llama.cpp](engines/llama.cpp.md) | off | 195 | ×2.44 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 475 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 177 | ×2.68 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 475 | [Ollama](engines/ollama.md) | off | 192 | ×2.47 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 498 | [llama.cpp](engines/llama.cpp.md) | off | 212 | ×2.34 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 498 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 194 | ×2.56 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 1,443 | [llama.cpp](engines/llama.cpp.md) | off | 554 | ×2.60 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 1,443 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 330 | ×4.38 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 1,935 | [llama.cpp](engines/llama.cpp.md) | off | 675 | ×2.86 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 1,935 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 355 | ×5.45 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 21,398 | [vLLM](engines/vllm.md) | off | 20,866 | ×1.03 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 21,398 | [SGLang](engines/sglang.md) | off | 20,700 | ×1.03 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 664 | [vLLM](engines/vllm.md) | off | 270 | ×2.46 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 664 | [SGLang](engines/sglang.md) | off | 269 | ×2.47 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 747 | [vLLM](engines/vllm.md) | off | 303 | ×2.47 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 747 | [SGLang](engines/sglang.md) | off | 308 | ×2.43 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 1,684 | [vLLM](engines/vllm.md) | off | 1,115 | ×1.51 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 1,684 | [SGLang](engines/sglang.md) | off | 1,058 | ×1.59 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 2,241 | [vLLM](engines/vllm.md) | off | 1,775 | ×1.26 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 2,241 | [SGLang](engines/sglang.md) | off | 1,661 | ×1.35 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 21,106 | [llama.cpp](engines/llama.cpp.md) | off | 17,485 | ×1.21 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 21,106 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 11,640 | ×1.81 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 21,106 | [Ollama](engines/ollama.md) | off | 17,157 | ×1.23 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 718 | [llama.cpp](engines/llama.cpp.md) | off | 276 | ×2.60 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 718 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 248 | ×2.89 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 718 | [Ollama](engines/ollama.md) | off | 276 | ×2.60 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 785 | [llama.cpp](engines/llama.cpp.md) | off | 318 | ×2.47 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 785 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 284 | ×2.77 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 2,287 | [llama.cpp](engines/llama.cpp.md) | off | 759 | ×3.01 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 2,287 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 396 | ×5.78 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 2,901 | [llama.cpp](engines/llama.cpp.md) | off | 880 | ×3.29 |
| [RTX 5090](gpus/rtx5090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 2,901 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 426 | ×6.80 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 2,129 | [llama.cpp](engines/llama.cpp.md) | off | 1,821 | ×1.17 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 2,129 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,661 | ×1.28 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 2,129 | [Ollama](engines/ollama.md) | off | 1,818 | ×1.17 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 138 | [llama.cpp](engines/llama.cpp.md) | off | 51.1 | ×2.70 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 138 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 49.4 | ×2.79 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 138 | [Ollama](engines/ollama.md) | off | 51.0 | ×2.70 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 142 | [llama.cpp](engines/llama.cpp.md) | off | 55.6 | ×2.55 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 142 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 53.1 | ×2.67 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 332 | [llama.cpp](engines/llama.cpp.md) | off | 160 | ×2.08 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 332 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 325 | ×1.02 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 2,047 | [llama.cpp](engines/llama.cpp.md) | off | 1,762 | ×1.16 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 2,047 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,666 | ×1.23 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 2,047 | [Ollama](engines/ollama.md) | off | 1,783 | ×1.15 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 146 | [llama.cpp](engines/llama.cpp.md) | off | 53.3 | ×2.73 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 146 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 51.2 | ×2.85 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 146 | [Ollama](engines/ollama.md) | off | 53.9 | ×2.71 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=1 | mtp ×3 | 145 | [llama.cpp](engines/llama.cpp.md) | off | 57.8 | ×2.51 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=1 | mtp ×3 | 145 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 55.2 | ×2.63 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=4 | mtp ×3 | 325 | [llama.cpp](engines/llama.cpp.md) | off | 154 | ×2.10 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=4 | mtp ×3 | 325 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 91.5 | ×3.55 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 8,711 | [llama.cpp](engines/llama.cpp.md) | off | 7,230 | ×1.20 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 8,711 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 5,505 | ×1.58 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 8,711 | [Ollama](engines/ollama.md) | off | 7,148 | ×1.22 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 401 | [llama.cpp](engines/llama.cpp.md) | off | 163 | ×2.47 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 401 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 165 | ×2.43 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 401 | [Ollama](engines/ollama.md) | off | 159 | ×2.53 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=1 | mtp ×3 | 434 | [llama.cpp](engines/llama.cpp.md) | off | 178 | ×2.44 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=4 | mtp ×3 | 751 | [llama.cpp](engines/llama.cpp.md) | off | 428 | ×1.75 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=8 | mtp ×3 | 912 | [llama.cpp](engines/llama.cpp.md) | off | 463 | ×1.97 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | Prefill 24K | mtp ×3 | 10,315 | [vLLM](engines/vllm.md) | off | 17,998 | **×0.57** |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | Prefill 24K | mtp ×3 | 10,315 | [SGLang](engines/sglang.md) | off | 17,971 | **×0.57** |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | Decode @24K | mtp ×3 | 221 | [vLLM](engines/vllm.md) | off | 109 | ×2.03 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | Decode @24K | mtp ×3 | 221 | [SGLang](engines/sglang.md) | off | 111 | ×1.99 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=1 | mtp ×3 | 233 | [vLLM](engines/vllm.md) | off | 119 | ×1.95 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=1 | mtp ×3 | 233 | [SGLang](engines/sglang.md) | off | 123 | ×1.89 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=4 | mtp ×3 | 736 | [vLLM](engines/vllm.md) | off | 462 | ×1.59 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=4 | mtp ×3 | 736 | [SGLang](engines/sglang.md) | off | 465 | ×1.58 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=8 | mtp ×3 | 1,012 | [vLLM](engines/vllm.md) | off | 738 | ×1.37 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=8 | mtp ×3 | 1,012 | [SGLang](engines/sglang.md) | off | 747 | ×1.36 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Prefill 24K | dflash ×7 | 6,642 | [vLLM](engines/vllm.md) | off | 5,570 | ×1.19 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Prefill 24K | dflash ×7 | 6,642 | [SGLang](engines/sglang.md) | off | 5,536 | ×1.20 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Decode @24K | dflash ×7 | 253 | [vLLM](engines/vllm.md) | off | 108 | ×2.34 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Decode @24K | dflash ×7 | 253 | [SGLang](engines/sglang.md) | off | 109 | ×2.32 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=1 | dflash ×7 | 293 | [vLLM](engines/vllm.md) | off | 119 | ×2.47 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=1 | dflash ×7 | 293 | [SGLang](engines/sglang.md) | off | 121 | ×2.42 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=4 | dflash ×7 | 691 | [vLLM](engines/vllm.md) | off | 446 | ×1.55 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=4 | dflash ×7 | 691 | [SGLang](engines/sglang.md) | off | 439 | ×1.57 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=8 | dflash ×7 | 995 | [vLLM](engines/vllm.md) | off | 727 | ×1.37 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=8 | dflash ×7 | 995 | [SGLang](engines/sglang.md) | off | 728 | ×1.37 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 6,607 | [llama.cpp](engines/llama.cpp.md) | off | 6,141 | ×1.08 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 6,607 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 5,146 | ×1.28 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 6,607 | [Ollama](engines/ollama.md) | off | 6,131 | ×1.08 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 280 | [llama.cpp](engines/llama.cpp.md) | off | 117 | ×2.40 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 280 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 113 | ×2.47 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 280 | [Ollama](engines/ollama.md) | off | 116 | ×2.41 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 289 | [llama.cpp](engines/llama.cpp.md) | off | 130 | ×2.23 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 289 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 125 | ×2.31 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 862 | [llama.cpp](engines/llama.cpp.md) | off | 374 | ×2.30 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 862 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 227 | ×3.80 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 1,195 | [llama.cpp](engines/llama.cpp.md) | off | 532 | ×2.25 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 1,195 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 247 | ×4.84 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 6,844 | [llama.cpp](engines/llama.cpp.md) | off | 6,382 | ×1.07 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 6,844 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 5,352 | ×1.28 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 6,844 | [Ollama](engines/ollama.md) | off | 6,321 | ×1.08 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 286 | [llama.cpp](engines/llama.cpp.md) | off | 123 | ×2.32 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 286 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 119 | ×2.40 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 286 | [Ollama](engines/ollama.md) | off | 121 | ×2.36 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 303 | [llama.cpp](engines/llama.cpp.md) | off | 138 | ×2.20 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 303 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 132 | ×2.29 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 906 | [llama.cpp](engines/llama.cpp.md) | off | 404 | ×2.24 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 906 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 238 | ×3.80 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 1,264 | [llama.cpp](engines/llama.cpp.md) | off | 487 | ×2.59 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 1,264 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 257 | ×4.92 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 5,752 | [llama.cpp](engines/llama.cpp.md) | off | 5,418 | ×1.06 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 5,752 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 4,554 | ×1.26 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 5,752 | [Ollama](engines/ollama.md) | off | 5,408 | ×1.06 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 224 | [llama.cpp](engines/llama.cpp.md) | off | 96.5 | ×2.32 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 224 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 93.0 | ×2.41 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 224 | [Ollama](engines/ollama.md) | off | 95.7 | ×2.34 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 234 | [llama.cpp](engines/llama.cpp.md) | off | 105 | ×2.22 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 234 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 101 | ×2.32 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 731 | [llama.cpp](engines/llama.cpp.md) | off | 312 | ×2.34 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 731 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 201 | ×3.63 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 1,028 | [llama.cpp](engines/llama.cpp.md) | off | 460 | ×2.24 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 1,028 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 232 | ×4.42 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 6,978 | [llama.cpp](engines/llama.cpp.md) | off | 6,737 | ×1.04 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 6,978 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 5,440 | ×1.28 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 6,978 | [Ollama](engines/ollama.md) | off | 6,697 | ×1.04 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 196 | [llama.cpp](engines/llama.cpp.md) | off | 81.2 | ×2.41 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 196 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 79.3 | ×2.47 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 196 | [Ollama](engines/ollama.md) | off | 80.3 | ×2.44 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 196 | [llama.cpp](engines/llama.cpp.md) | off | 87.8 | ×2.24 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 196 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 85.1 | ×2.31 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 605 | [llama.cpp](engines/llama.cpp.md) | off | 297 | ×2.03 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 605 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 171 | ×3.54 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=8 | mtp ×3 | 892 | [llama.cpp](engines/llama.cpp.md) | off | 353 | ×2.52 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=8 | mtp ×3 | 892 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 195 | ×4.57 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 5,952 | [llama.cpp](engines/llama.cpp.md) | off | 5,490 | ×1.08 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 5,952 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 5,368 | ×1.11 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 5,952 | [Ollama](engines/ollama.md) | off | 5,460 | ×1.09 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 293 | [llama.cpp](engines/llama.cpp.md) | off | 148 | ×1.98 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 293 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 142 | ×2.07 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 293 | [Ollama](engines/ollama.md) | off | 146 | ×2.00 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 325 | [llama.cpp](engines/llama.cpp.md) | off | 170 | ×1.91 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 325 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 161 | ×2.02 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 750 | [llama.cpp](engines/llama.cpp.md) | off | 409 | ×1.83 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 750 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 252 | ×2.98 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 1,056 | [llama.cpp](engines/llama.cpp.md) | off | 480 | ×2.20 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 1,056 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 277 | ×3.82 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 6,477 | [llama.cpp](engines/llama.cpp.md) | off | 6,180 | ×1.05 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 6,477 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 5,153 | ×1.26 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 6,477 | [Ollama](engines/ollama.md) | off | 6,158 | ×1.05 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 266 | [llama.cpp](engines/llama.cpp.md) | off | 113 | ×2.36 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 266 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 109 | ×2.43 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 266 | [Ollama](engines/ollama.md) | off | 112 | ×2.38 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 276 | [llama.cpp](engines/llama.cpp.md) | off | 125 | ×2.21 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 276 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 120 | ×2.29 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 798 | [llama.cpp](engines/llama.cpp.md) | off | 370 | ×2.16 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 798 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 224 | ×3.57 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 1,138 | [llama.cpp](engines/llama.cpp.md) | off | 540 | ×2.11 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 1,138 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 249 | ×4.57 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 10,623 | [vLLM](engines/vllm.md) | off | 9,310 | ×1.14 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 10,623 | [SGLang](engines/sglang.md) | off | 9,189 | ×1.16 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 377 | [vLLM](engines/vllm.md) | off | 165 | ×2.29 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 377 | [SGLang](engines/sglang.md) | off | 170 | ×2.22 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 418 | [vLLM](engines/vllm.md) | off | 190 | ×2.20 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 418 | [SGLang](engines/sglang.md) | off | 199 | ×2.10 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 971 | [vLLM](engines/vllm.md) | off | 713 | ×1.36 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 971 | [SGLang](engines/sglang.md) | off | 712 | ×1.36 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 1,275 | [vLLM](engines/vllm.md) | off | 1,116 | ×1.14 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 1,275 | [SGLang](engines/sglang.md) | off | 1,123 | ×1.14 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 10,690 | [llama.cpp](engines/llama.cpp.md) | off | 9,373 | ×1.14 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 10,690 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 7,254 | ×1.47 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 10,690 | [Ollama](engines/ollama.md) | off | 9,289 | ×1.15 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 425 | [llama.cpp](engines/llama.cpp.md) | off | 170 | ×2.50 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 425 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 168 | ×2.53 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 425 | [Ollama](engines/ollama.md) | off | 168 | ×2.54 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 473 | [llama.cpp](engines/llama.cpp.md) | off | 201 | ×2.36 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 473 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 195 | ×2.42 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 1,297 | [llama.cpp](engines/llama.cpp.md) | off | 519 | ×2.50 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 1,297 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 295 | ×4.40 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 1,739 | [llama.cpp](engines/llama.cpp.md) | off | 616 | ×2.83 |
| [RTX 5070 Ti](gpus/rtx5070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 1,739 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 309 | ×5.63 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 3,402 | [llama.cpp](engines/llama.cpp.md) | off | 2,938 | ×1.16 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 3,402 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,378 | ×1.43 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 3,402 | [Ollama](engines/ollama.md) | off | 2,913 | ×1.17 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 3,402 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 3,576 | **×0.95** |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 156 | [llama.cpp](engines/llama.cpp.md) | off | 57.7 | ×2.70 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 156 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 55.9 | ×2.79 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 156 | [Ollama](engines/ollama.md) | off | 57.4 | ×2.71 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 156 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 155 | ×1.01 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 160 | [llama.cpp](engines/llama.cpp.md) | off | 62.7 | ×2.55 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 160 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 60.9 | ×2.62 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 160 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 155 | ×1.03 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 384 | [llama.cpp](engines/llama.cpp.md) | off | 187 | ×2.05 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 384 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 115 | ×3.35 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 384 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 376 | ×1.02 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=8 | mtp ×3 | 518 | [llama.cpp](engines/llama.cpp.md) | off | 207 | ×2.50 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=8 | mtp ×3 | 518 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 129 | ×4.01 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=8 | mtp ×3 | 518 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 556 | **×0.93** |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 3,344 | [llama.cpp](engines/llama.cpp.md) | off | 2,918 | ×1.15 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 3,344 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,447 | ×1.37 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 3,344 | [Ollama](engines/ollama.md) | off | 2,871 | ×1.16 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 170 | [llama.cpp](engines/llama.cpp.md) | off | 61.8 | ×2.76 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 170 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 59.8 | ×2.85 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 170 | [Ollama](engines/ollama.md) | off | 61.5 | ×2.77 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=1 | mtp ×3 | 170 | [llama.cpp](engines/llama.cpp.md) | off | 67.7 | ×2.51 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=1 | mtp ×3 | 170 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 65.7 | ×2.59 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=4 | mtp ×3 | 387 | [llama.cpp](engines/llama.cpp.md) | off | 197 | ×1.97 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=4 | mtp ×3 | 387 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 117 | ×3.30 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=8 | mtp ×3 | 513 | [llama.cpp](engines/llama.cpp.md) | off | 263 | ×1.95 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=8 | mtp ×3 | 513 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 131 | ×3.92 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 3,359 | [llama.cpp](engines/llama.cpp.md) | off | 2,928 | ×1.15 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 3,359 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,328 | ×1.44 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 3,359 | [Ollama](engines/ollama.md) | off | 2,964 | ×1.13 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 123 | [llama.cpp](engines/llama.cpp.md) | off | 44.5 | ×2.76 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 123 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 43.5 | ×2.82 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 123 | [Ollama](engines/ollama.md) | off | 44.5 | ×2.76 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=1 | mtp ×3 | 126 | [llama.cpp](engines/llama.cpp.md) | off | 47.3 | ×2.67 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=1 | mtp ×3 | 126 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 46.0 | ×2.75 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=4 | mtp ×3 | 368 | [llama.cpp](engines/llama.cpp.md) | off | 153 | ×2.41 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=4 | mtp ×3 | 368 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 99.8 | ×3.69 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=8 | mtp ×3 | 565 | [llama.cpp](engines/llama.cpp.md) | off | 176 | ×3.21 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=8 | mtp ×3 | 565 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 116 | ×4.89 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 13,981 | [llama.cpp](engines/llama.cpp.md) | off | 11,270 | ×1.24 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 13,981 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 7,369 | ×1.90 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 13,981 | [Ollama](engines/ollama.md) | off | 11,052 | ×1.27 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 453 | [llama.cpp](engines/llama.cpp.md) | off | 175 | ×2.58 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 453 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 171 | ×2.65 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 453 | [Ollama](engines/ollama.md) | off | 174 | ×2.60 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=1 | mtp ×3 | 486 | [llama.cpp](engines/llama.cpp.md) | off | 192 | ×2.53 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=4 | mtp ×3 | 973 | [llama.cpp](engines/llama.cpp.md) | off | 432 | ×2.25 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=8 | mtp ×3 | 1,269 | [llama.cpp](engines/llama.cpp.md) | off | 448 | ×2.83 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Prefill 24K | mtp ×3 | 15,542 | [llama.cpp](engines/llama.cpp.md) | off | 12,124 | ×1.28 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Prefill 24K | mtp ×3 | 15,542 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 7,421 | ×2.09 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Prefill 24K | mtp ×3 | 15,542 | [Ollama](engines/ollama.md) | off | 11,694 | ×1.33 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Decode @24K | mtp ×3 | 402 | [llama.cpp](engines/llama.cpp.md) | off | 170 | ×2.37 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Decode @24K | mtp ×3 | 402 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 159 | ×2.53 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Decode @24K | mtp ×3 | 402 | [Ollama](engines/ollama.md) | off | 167 | ×2.41 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=1 | mtp ×3 | 446 | [llama.cpp](engines/llama.cpp.md) | off | 184 | ×2.42 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=4 | mtp ×3 | 866 | [llama.cpp](engines/llama.cpp.md) | off | 386 | ×2.25 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=8 | mtp ×3 | 1,137 | [llama.cpp](engines/llama.cpp.md) | off | 400 | ×2.84 |
| [RTX 4090](gpus/rtx4090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | Prefill 24K | mtp ×3 | 11,439 | [vLLM](engines/vllm.md) | off | 10,037 | ×1.14 |
| [RTX 4090](gpus/rtx4090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | Decode @24K | mtp ×3 | 361 | [vLLM](engines/vllm.md) | off | 148 | ×2.45 |
| [RTX 4090](gpus/rtx4090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | C=1 | mtp ×3 | 413 | [vLLM](engines/vllm.md) | off | 192 | ×2.15 |
| [RTX 4090](gpus/rtx4090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | C=4 | mtp ×3 | 892 | [vLLM](engines/vllm.md) | off | 501 | ×1.78 |
| [RTX 4090](gpus/rtx4090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | C=8 | mtp ×3 | 1,132 | [vLLM](engines/vllm.md) | off | 721 | ×1.57 |
| [RTX 4090](gpus/rtx4090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | Prefill 24K | dflash ×7 | 15,928 | [vLLM](engines/vllm.md) | off | 12,567 | ×1.27 |
| [RTX 4090](gpus/rtx4090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | Prefill 24K | dflash ×7 | 15,928 | [SGLang](engines/sglang.md) | off | 1,436 | ×11.09 |
| [RTX 4090](gpus/rtx4090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | Decode @24K | dflash ×7 | 230 | [vLLM](engines/vllm.md) | off | 174 | ×1.32 |
| [RTX 4090](gpus/rtx4090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | Decode @24K | dflash ×7 | 230 | [SGLang](engines/sglang.md) | off | 144 | ×1.59 |
| [RTX 4090](gpus/rtx4090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=1 | dflash ×7 | 277 | [vLLM](engines/vllm.md) | off | 200 | ×1.39 |
| [RTX 4090](gpus/rtx4090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=1 | dflash ×7 | 277 | [SGLang](engines/sglang.md) | off | 166 | ×1.66 |
| [RTX 4090](gpus/rtx4090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=4 | dflash ×7 | 649 | [vLLM](engines/vllm.md) | off | 460 | ×1.41 |
| [RTX 4090](gpus/rtx4090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=4 | dflash ×7 | 649 | [SGLang](engines/sglang.md) | off | 311 | ×2.09 |
| [RTX 4090](gpus/rtx4090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=8 | dflash ×7 | 855 | [vLLM](engines/vllm.md) | off | 640 | ×1.34 |
| [RTX 4090](gpus/rtx4090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=8 | dflash ×7 | 855 | [SGLang](engines/sglang.md) | off | 425 | ×2.01 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | Prefill 24K | mtp ×3 | 8,300 | [vLLM](engines/vllm.md) | off | 9,376 | **×0.89** |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | Decode @24K | mtp ×3 | 236 | [vLLM](engines/vllm.md) | off | 114 | ×2.07 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=1 | mtp ×3 | 243 | [vLLM](engines/vllm.md) | off | 125 | ×1.95 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=4 | mtp ×3 | 715 | [vLLM](engines/vllm.md) | off | 469 | ×1.52 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=8 | mtp ×3 | 833 | [vLLM](engines/vllm.md) | off | 747 | ×1.11 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Prefill 24K | dflash ×7 | 10,324 | [vLLM](engines/vllm.md) | off | 9,394 | ×1.10 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Prefill 24K | dflash ×7 | 10,324 | [SGLang](engines/sglang.md) | off | 9,617 | ×1.07 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Decode @24K | dflash ×7 | 284 | [vLLM](engines/vllm.md) | off | 119 | ×2.39 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Decode @24K | dflash ×7 | 284 | [SGLang](engines/sglang.md) | off | 124 | ×2.29 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=1 | dflash ×7 | 313 | [vLLM](engines/vllm.md) | off | 131 | ×2.40 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=1 | dflash ×7 | 313 | [SGLang](engines/sglang.md) | off | 137 | ×2.28 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=4 | dflash ×7 | 788 | [vLLM](engines/vllm.md) | off | 479 | ×1.64 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=4 | dflash ×7 | 788 | [SGLang](engines/sglang.md) | off | 479 | ×1.65 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=8 | dflash ×7 | 1,142 | [vLLM](engines/vllm.md) | off | 776 | ×1.47 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=8 | dflash ×7 | 1,142 | [SGLang](engines/sglang.md) | off | 780 | ×1.46 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 11,252 | [llama.cpp](engines/llama.cpp.md) | off | 9,626 | ×1.17 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 11,252 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 7,154 | ×1.57 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 11,252 | [Ollama](engines/ollama.md) | off | 9,528 | ×1.18 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 308 | [llama.cpp](engines/llama.cpp.md) | off | 126 | ×2.44 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 308 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 121 | ×2.54 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 308 | [Ollama](engines/ollama.md) | off | 126 | ×2.44 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 329 | [llama.cpp](engines/llama.cpp.md) | off | 140 | ×2.36 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 329 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 135 | ×2.44 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 977 | [llama.cpp](engines/llama.cpp.md) | off | 385 | ×2.54 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 977 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 257 | ×3.80 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 1,358 | [llama.cpp](engines/llama.cpp.md) | off | 439 | ×3.09 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 1,358 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 286 | ×4.74 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 11,564 | [llama.cpp](engines/llama.cpp.md) | off | 9,767 | ×1.18 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 11,564 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 7,275 | ×1.59 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 11,564 | [Ollama](engines/ollama.md) | off | 9,634 | ×1.20 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 329 | [llama.cpp](engines/llama.cpp.md) | off | 131 | ×2.50 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 329 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 126 | ×2.61 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 329 | [Ollama](engines/ollama.md) | off | 132 | ×2.50 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 340 | [llama.cpp](engines/llama.cpp.md) | off | 146 | ×2.33 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 340 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 141 | ×2.42 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 1,034 | [llama.cpp](engines/llama.cpp.md) | off | 403 | ×2.57 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 1,034 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 267 | ×3.87 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 1,522 | [llama.cpp](engines/llama.cpp.md) | off | 458 | ×3.32 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 1,522 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 294 | ×5.18 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 10,113 | [llama.cpp](engines/llama.cpp.md) | off | 9,170 | ×1.10 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 10,113 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 6,748 | ×1.50 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 10,113 | [Ollama](engines/ollama.md) | off | 9,042 | ×1.12 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 260 | [llama.cpp](engines/llama.cpp.md) | off | 105 | ×2.47 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 260 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 102 | ×2.56 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 260 | [Ollama](engines/ollama.md) | off | 105 | ×2.48 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 267 | [llama.cpp](engines/llama.cpp.md) | off | 115 | ×2.32 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 267 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 110 | ×2.41 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 807 | [llama.cpp](engines/llama.cpp.md) | off | 332 | ×2.43 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 807 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 228 | ×3.54 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 1,076 | [llama.cpp](engines/llama.cpp.md) | off | 464 | ×2.32 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 1,076 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 261 | ×4.13 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 11,109 | [llama.cpp](engines/llama.cpp.md) | off | 10,209 | ×1.09 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 11,109 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 7,499 | ×1.48 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 11,109 | [Ollama](engines/ollama.md) | off | 10,076 | ×1.10 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 217 | [llama.cpp](engines/llama.cpp.md) | off | 87.8 | ×2.47 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 217 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 85.7 | ×2.54 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 217 | [Ollama](engines/ollama.md) | off | 87.3 | ×2.49 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 219 | [llama.cpp](engines/llama.cpp.md) | off | 93.8 | ×2.33 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 219 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 92.0 | ×2.38 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 521 | [llama.cpp](engines/llama.cpp.md) | off | 304 | ×1.71 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 521 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 210 | ×2.48 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=8 | mtp ×3 | 858 | [llama.cpp](engines/llama.cpp.md) | off | 428 | ×2.01 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=8 | mtp ×3 | 858 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 252 | ×3.41 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 10,557 | [llama.cpp](engines/llama.cpp.md) | off | 8,835 | ×1.19 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 10,557 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 7,285 | ×1.45 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 10,557 | [Ollama](engines/ollama.md) | off | 8,705 | ×1.21 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 361 | [llama.cpp](engines/llama.cpp.md) | off | 161 | ×2.25 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 361 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 152 | ×2.37 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 361 | [Ollama](engines/ollama.md) | off | 159 | ×2.27 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 401 | [llama.cpp](engines/llama.cpp.md) | off | 183 | ×2.20 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 401 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 174 | ×2.31 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 902 | [llama.cpp](engines/llama.cpp.md) | off | 458 | ×1.97 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 902 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 287 | ×3.14 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 1,229 | [llama.cpp](engines/llama.cpp.md) | off | 582 | ×2.11 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 1,229 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 317 | ×3.87 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 11,087 | [llama.cpp](engines/llama.cpp.md) | off | 9,636 | ×1.15 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 11,087 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 7,205 | ×1.54 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 11,087 | [Ollama](engines/ollama.md) | off | 9,513 | ×1.17 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 295 | [llama.cpp](engines/llama.cpp.md) | off | 123 | ×2.41 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 295 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 117 | ×2.52 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 295 | [Ollama](engines/ollama.md) | off | 121 | ×2.43 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 309 | [llama.cpp](engines/llama.cpp.md) | off | 135 | ×2.29 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 309 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 130 | ×2.39 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 926 | [llama.cpp](engines/llama.cpp.md) | off | 378 | ×2.45 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 926 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 252 | ×3.67 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 1,306 | [llama.cpp](engines/llama.cpp.md) | off | 431 | ×3.03 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 1,306 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 283 | ×4.61 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 16,684 | [vLLM](engines/vllm.md) | off | 15,051 | ×1.11 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 16,684 | [SGLang](engines/sglang.md) | off | 15,690 | ×1.06 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 427 | [vLLM](engines/vllm.md) | off | 184 | ×2.31 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 427 | [SGLang](engines/sglang.md) | off | 187 | ×2.28 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 475 | [vLLM](engines/vllm.md) | off | 213 | ×2.23 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 475 | [SGLang](engines/sglang.md) | off | 219 | ×2.17 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 1,140 | [vLLM](engines/vllm.md) | off | 754 | ×1.51 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 1,140 | [SGLang](engines/sglang.md) | off | 733 | ×1.55 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 1,590 | [vLLM](engines/vllm.md) | off | 1,173 | ×1.36 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 1,590 | [SGLang](engines/sglang.md) | off | 1,125 | ×1.41 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 17,164 | [llama.cpp](engines/llama.cpp.md) | off | 13,942 | ×1.23 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 17,164 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 9,247 | ×1.86 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 17,164 | [Ollama](engines/ollama.md) | off | 13,681 | ×1.25 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 454 | [llama.cpp](engines/llama.cpp.md) | off | 185 | ×2.46 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 454 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 175 | ×2.60 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 454 | [Ollama](engines/ollama.md) | off | 185 | ×2.46 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 514 | [llama.cpp](engines/llama.cpp.md) | off | 215 | ×2.39 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 514 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 204 | ×2.52 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 1,434 | [llama.cpp](engines/llama.cpp.md) | off | 532 | ×2.70 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 1,434 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 320 | ×4.47 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 1,919 | [llama.cpp](engines/llama.cpp.md) | off | 684 | ×2.80 |
| [RTX 4090](gpus/rtx4090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 1,919 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 349 | ×5.50 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=4 | dflash ×7 | 400 | [SGLang](engines/sglang.md) | off | 142 | ×2.83 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=8 | dflash ×7 | 605 | [SGLang](engines/sglang.md) | off | 142 | ×4.28 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 5,436 | [llama.cpp](engines/llama.cpp.md) | off | 4,935 | ×1.10 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 5,436 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 4,177 | ×1.30 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 5,436 | [Ollama](engines/ollama.md) | off | 4,920 | ×1.10 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 168 | [llama.cpp](engines/llama.cpp.md) | off | 70.9 | ×2.36 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 168 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 64.0 | ×2.62 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 168 | [Ollama](engines/ollama.md) | off | 70.7 | ×2.37 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 174 | [llama.cpp](engines/llama.cpp.md) | off | 79.6 | ×2.18 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 174 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 75.4 | ×2.30 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 521 | [llama.cpp](engines/llama.cpp.md) | off | 243 | ×2.15 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 521 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 179 | ×2.91 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 794 | [llama.cpp](engines/llama.cpp.md) | off | 352 | ×2.25 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 794 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 201 | ×3.95 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 5,587 | [llama.cpp](engines/llama.cpp.md) | off | 5,034 | ×1.11 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 5,587 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 4,303 | ×1.30 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 5,587 | [Ollama](engines/ollama.md) | off | 4,980 | ×1.12 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 176 | [llama.cpp](engines/llama.cpp.md) | off | 73.9 | ×2.38 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 176 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 73.2 | ×2.40 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 176 | [Ollama](engines/ollama.md) | off | 73.7 | ×2.39 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 185 | [llama.cpp](engines/llama.cpp.md) | off | 83.2 | ×2.22 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 185 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 82.5 | ×2.24 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 539 | [llama.cpp](engines/llama.cpp.md) | off | 255 | ×2.12 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 539 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 184 | ×2.93 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 815 | [llama.cpp](engines/llama.cpp.md) | off | 307 | ×2.66 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 815 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 210 | ×3.89 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 4,949 | [llama.cpp](engines/llama.cpp.md) | off | 4,763 | ×1.04 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 4,949 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 3,961 | ×1.25 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 4,949 | [Ollama](engines/ollama.md) | off | 4,726 | ×1.05 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 135 | [llama.cpp](engines/llama.cpp.md) | off | 58.0 | ×2.32 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 135 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 57.4 | ×2.35 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 135 | [Ollama](engines/ollama.md) | off | 57.7 | ×2.33 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 141 | [llama.cpp](engines/llama.cpp.md) | off | 63.5 | ×2.22 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 141 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 62.8 | ×2.24 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 450 | [llama.cpp](engines/llama.cpp.md) | off | 202 | ×2.23 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 450 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 148 | ×3.05 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 669 | [llama.cpp](engines/llama.cpp.md) | off | 245 | ×2.73 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 669 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 179 | ×3.74 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 5,882 | [llama.cpp](engines/llama.cpp.md) | off | 5,346 | ×1.10 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 5,882 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 4,490 | ×1.31 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 5,882 | [Ollama](engines/ollama.md) | off | 5,301 | ×1.11 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 119 | [llama.cpp](engines/llama.cpp.md) | off | 47.5 | ×2.51 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 119 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 47.2 | ×2.52 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 119 | [Ollama](engines/ollama.md) | off | 47.3 | ×2.52 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 114 | [llama.cpp](engines/llama.cpp.md) | off | 51.1 | ×2.23 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 114 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 50.9 | ×2.24 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 322 | [llama.cpp](engines/llama.cpp.md) | off | 177 | ×1.81 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 322 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 110 | ×2.92 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=8 | mtp ×3 | 492 | [llama.cpp](engines/llama.cpp.md) | off | 267 | ×1.84 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 5,147 | [llama.cpp](engines/llama.cpp.md) | off | 4,507 | ×1.14 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 5,147 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 4,323 | ×1.19 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 5,147 | [Ollama](engines/ollama.md) | off | 4,482 | ×1.15 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 204 | [llama.cpp](engines/llama.cpp.md) | off | 94.5 | ×2.15 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 204 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 92.4 | ×2.20 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 204 | [Ollama](engines/ollama.md) | off | 93.4 | ×2.18 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 223 | [llama.cpp](engines/llama.cpp.md) | off | 110 | ×2.02 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 223 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 108 | ×2.07 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 551 | [llama.cpp](engines/llama.cpp.md) | off | 306 | ×1.80 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 551 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 207 | ×2.66 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 734 | [llama.cpp](engines/llama.cpp.md) | off | 305 | ×2.40 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 734 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 233 | ×3.15 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 5,443 | [llama.cpp](engines/llama.cpp.md) | off | 4,984 | ×1.09 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 5,443 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 4,240 | ×1.28 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 5,443 | [Ollama](engines/ollama.md) | off | 4,945 | ×1.10 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 156 | [llama.cpp](engines/llama.cpp.md) | off | 68.2 | ×2.29 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 156 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 67.5 | ×2.32 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 156 | [Ollama](engines/ollama.md) | off | 67.8 | ×2.31 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 168 | [llama.cpp](engines/llama.cpp.md) | off | 76.0 | ×2.21 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 168 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 75.1 | ×2.24 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 504 | [llama.cpp](engines/llama.cpp.md) | off | 237 | ×2.13 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 504 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 171 | ×2.95 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 766 | [llama.cpp](engines/llama.cpp.md) | off | 347 | ×2.20 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 766 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 200 | ×3.84 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 8,825 | [vLLM](engines/vllm.md) | off | 7,361 | ×1.20 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 8,825 | [SGLang](engines/sglang.md) | off | 7,479 | ×1.18 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 234 | [vLLM](engines/vllm.md) | off | 104 | ×2.25 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 234 | [SGLang](engines/sglang.md) | off | 105 | ×2.22 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 278 | [vLLM](engines/vllm.md) | off | 122 | ×2.28 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 278 | [SGLang](engines/sglang.md) | off | 126 | ×2.22 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 744 | [vLLM](engines/vllm.md) | off | 430 | ×1.73 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 744 | [SGLang](engines/sglang.md) | off | 432 | ×1.72 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 1,002 | [vLLM](engines/vllm.md) | off | 666 | ×1.50 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 1,002 | [SGLang](engines/sglang.md) | off | 665 | ×1.51 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 8,983 | [llama.cpp](engines/llama.cpp.md) | off | 7,532 | ×1.19 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 8,983 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 5,958 | ×1.51 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 8,983 | [Ollama](engines/ollama.md) | off | 7,481 | ×1.20 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 255 | [llama.cpp](engines/llama.cpp.md) | off | 109 | ×2.35 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 255 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 108 | ×2.37 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 255 | [Ollama](engines/ollama.md) | off | 108 | ×2.36 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 287 | [llama.cpp](engines/llama.cpp.md) | off | 131 | ×2.20 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 287 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 127 | ×2.26 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 833 | [llama.cpp](engines/llama.cpp.md) | off | 359 | ×2.32 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 833 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 243 | ×3.43 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 1,205 | [llama.cpp](engines/llama.cpp.md) | off | 495 | ×2.43 |
| [RTX 4070 Ti](gpus/rtx4070ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 1,205 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 272 | ×4.43 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 957 | [llama.cpp](engines/llama.cpp.md) | off | 848 | ×1.13 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 957 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 797 | ×1.20 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 957 | [Ollama](engines/ollama.md) | off | 842 | ×1.14 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 51.0 | [llama.cpp](engines/llama.cpp.md) | off | 19.1 | ×2.67 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 51.0 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 19.1 | ×2.68 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 51.0 | [Ollama](engines/ollama.md) | off | 19.1 | ×2.68 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 51.8 | [llama.cpp](engines/llama.cpp.md) | off | 21.1 | ×2.45 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 51.8 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 21.0 | ×2.46 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 133 | [llama.cpp](engines/llama.cpp.md) | off | 67.2 | ×1.98 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 133 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 41.1 | ×3.24 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 133 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 130 | ×1.03 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 942 | [llama.cpp](engines/llama.cpp.md) | off | 826 | ×1.14 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 942 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 809 | ×1.16 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 942 | [Ollama](engines/ollama.md) | off | 835 | ×1.13 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 53.7 | [llama.cpp](engines/llama.cpp.md) | off | 20.7 | ×2.59 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 53.7 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 20.8 | ×2.58 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 53.7 | [Ollama](engines/ollama.md) | off | 20.7 | ×2.59 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=1 | mtp ×3 | 55.1 | [llama.cpp](engines/llama.cpp.md) | off | 23.1 | ×2.38 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=1 | mtp ×3 | 55.1 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 23.1 | ×2.38 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=4 | mtp ×3 | 137 | [llama.cpp](engines/llama.cpp.md) | off | 70.4 | ×1.95 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=4 | mtp ×3 | 137 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 43.9 | ×3.13 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=8 | mtp ×3 | 200 | [llama.cpp](engines/llama.cpp.md) | off | 78.8 | ×2.53 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 4,203 | [llama.cpp](engines/llama.cpp.md) | off | 3,487 | ×1.21 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 4,203 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,942 | ×1.43 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 4,203 | [Ollama](engines/ollama.md) | off | 3,453 | ×1.22 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 169 | [llama.cpp](engines/llama.cpp.md) | off | 74.1 | ×2.28 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 169 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 78.6 | ×2.15 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 169 | [Ollama](engines/ollama.md) | off | 73.7 | ×2.30 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=1 | mtp ×3 | 185 | [llama.cpp](engines/llama.cpp.md) | off | 84.0 | ×2.20 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=4 | mtp ×3 | 341 | [llama.cpp](engines/llama.cpp.md) | off | 206 | ×1.65 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=8 | mtp ×3 | 450 | [llama.cpp](engines/llama.cpp.md) | off | 220 | ×2.05 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=4 | dflash ×7 | 201 | [SGLang](engines/sglang.md) | off | 138 | ×1.46 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=8 | dflash ×7 | 276 | [SGLang](engines/sglang.md) | off | 139 | ×1.99 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | Prefill 24K | mtp ×3 | 2,389 | [vLLM](engines/vllm.md) | off | 2,585 | **×0.92** |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | Decode @24K | mtp ×3 | 82.2 | [vLLM](engines/vllm.md) | off | 38.3 | ×2.15 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=1 | mtp ×3 | 84.4 | [vLLM](engines/vllm.md) | off | 42.5 | ×1.99 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=4 | mtp ×3 | 260 | [vLLM](engines/vllm.md) | off | 160 | ×1.63 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=8 | mtp ×3 | 371 | [vLLM](engines/vllm.md) | off | 253 | ×1.46 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Prefill 24K | dflash ×7 | 3,045 | [vLLM](engines/vllm.md) | off | 2,596 | ×1.17 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Prefill 24K | dflash ×7 | 3,045 | [SGLang](engines/sglang.md) | off | 2,591 | ×1.18 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Decode @24K | dflash ×7 | 95.2 | [vLLM](engines/vllm.md) | off | 38.9 | ×2.45 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Decode @24K | dflash ×7 | 95.2 | [SGLang](engines/sglang.md) | off | 38.9 | ×2.45 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=1 | dflash ×7 | 107 | [vLLM](engines/vllm.md) | off | 43.3 | ×2.48 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=1 | dflash ×7 | 107 | [SGLang](engines/sglang.md) | off | 43.4 | ×2.47 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=4 | dflash ×7 | 316 | [vLLM](engines/vllm.md) | off | 160 | ×1.97 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=4 | dflash ×7 | 316 | [SGLang](engines/sglang.md) | off | 160 | ×1.97 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=8 | dflash ×7 | 460 | [vLLM](engines/vllm.md) | off | 256 | ×1.79 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=8 | dflash ×7 | 460 | [SGLang](engines/sglang.md) | off | 256 | ×1.80 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 3,106 | [llama.cpp](engines/llama.cpp.md) | off | 2,866 | ×1.08 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 3,106 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,479 | ×1.25 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 3,106 | [Ollama](engines/ollama.md) | off | 2,879 | ×1.08 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 98.9 | [llama.cpp](engines/llama.cpp.md) | off | 42.5 | ×2.33 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 98.9 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 42.2 | ×2.34 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 98.9 | [Ollama](engines/ollama.md) | off | 42.3 | ×2.34 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 104 | [llama.cpp](engines/llama.cpp.md) | off | 47.8 | ×2.18 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 104 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 47.5 | ×2.20 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 329 | [llama.cpp](engines/llama.cpp.md) | off | 157 | ×2.10 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 329 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 104 | ×3.18 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 481 | [llama.cpp](engines/llama.cpp.md) | off | 186 | ×2.58 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 481 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 118 | ×4.09 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 3,177 | [llama.cpp](engines/llama.cpp.md) | off | 2,950 | ×1.08 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 3,177 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,508 | ×1.27 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 3,177 | [Ollama](engines/ollama.md) | off | 2,926 | ×1.09 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 101 | [llama.cpp](engines/llama.cpp.md) | off | 44.5 | ×2.28 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 101 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 44.1 | ×2.30 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 101 | [Ollama](engines/ollama.md) | off | 44.2 | ×2.29 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 110 | [llama.cpp](engines/llama.cpp.md) | off | 50.3 | ×2.20 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 110 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 49.9 | ×2.21 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 340 | [llama.cpp](engines/llama.cpp.md) | off | 164 | ×2.08 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 340 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 118 | ×2.88 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 496 | [llama.cpp](engines/llama.cpp.md) | off | 195 | ×2.55 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 496 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 132 | ×3.77 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 2,792 | [llama.cpp](engines/llama.cpp.md) | off | 2,747 | ×1.02 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 2,792 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,317 | ×1.21 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 2,792 | [Ollama](engines/ollama.md) | off | 2,721 | ×1.03 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 80.8 | [llama.cpp](engines/llama.cpp.md) | off | 34.4 | ×2.35 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 80.8 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 34.2 | ×2.37 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 80.8 | [Ollama](engines/ollama.md) | off | 34.3 | ×2.36 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 83.0 | [llama.cpp](engines/llama.cpp.md) | off | 37.8 | ×2.20 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 83.0 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 37.5 | ×2.21 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 276 | [llama.cpp](engines/llama.cpp.md) | off | 128 | ×2.16 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 276 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 80.7 | ×3.42 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 399 | [llama.cpp](engines/llama.cpp.md) | off | 153 | ×2.60 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 399 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 94.3 | ×4.23 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 3,268 | [llama.cpp](engines/llama.cpp.md) | off | 3,121 | ×1.05 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 3,268 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,625 | ×1.24 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 3,268 | [Ollama](engines/ollama.md) | off | 3,093 | ×1.06 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 67.8 | [llama.cpp](engines/llama.cpp.md) | off | 28.0 | ×2.42 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 67.8 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 27.9 | ×2.43 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 67.8 | [Ollama](engines/ollama.md) | off | 27.9 | ×2.43 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 67.1 | [llama.cpp](engines/llama.cpp.md) | off | 30.2 | ×2.22 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 67.1 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 30.1 | ×2.23 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 219 | [llama.cpp](engines/llama.cpp.md) | off | 108 | ×2.04 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 219 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 66.8 | ×3.29 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=8 | mtp ×3 | 314 | [llama.cpp](engines/llama.cpp.md) | off | 129 | ×2.44 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=8 | mtp ×3 | 314 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 79.3 | ×3.96 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 2,920 | [llama.cpp](engines/llama.cpp.md) | off | 2,635 | ×1.11 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 2,920 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,571 | ×1.14 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 2,920 | [Ollama](engines/ollama.md) | off | 2,612 | ×1.12 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 121 | [llama.cpp](engines/llama.cpp.md) | off | 57.3 | ×2.12 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 121 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 56.8 | ×2.14 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 121 | [Ollama](engines/ollama.md) | off | 57.0 | ×2.13 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 136 | [llama.cpp](engines/llama.cpp.md) | off | 67.5 | ×2.02 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 136 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 67.0 | ×2.03 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 341 | [llama.cpp](engines/llama.cpp.md) | off | 202 | ×1.69 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 341 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 136 | ×2.50 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 461 | [llama.cpp](engines/llama.cpp.md) | off | 224 | ×2.06 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 461 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 155 | ×2.98 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 3,091 | [llama.cpp](engines/llama.cpp.md) | off | 2,907 | ×1.06 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 3,091 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,484 | ×1.24 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 3,091 | [Ollama](engines/ollama.md) | off | 2,881 | ×1.07 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 92.0 | [llama.cpp](engines/llama.cpp.md) | off | 40.7 | ×2.26 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 92.0 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 40.5 | ×2.27 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 92.0 | [Ollama](engines/ollama.md) | off | 40.5 | ×2.27 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 101 | [llama.cpp](engines/llama.cpp.md) | off | 45.6 | ×2.22 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 101 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 45.3 | ×2.24 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 314 | [llama.cpp](engines/llama.cpp.md) | off | 151 | ×2.08 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 314 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 99.6 | ×3.16 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 463 | [llama.cpp](engines/llama.cpp.md) | off | 151 | ×3.06 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 463 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 114 | ×4.06 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 4,970 | [vLLM](engines/vllm.md) | off | 4,272 | ×1.16 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 4,970 | [SGLang](engines/sglang.md) | off | 4,293 | ×1.16 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 146 | [vLLM](engines/vllm.md) | off | 62.5 | ×2.34 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 146 | [SGLang](engines/sglang.md) | off | 62.9 | ×2.32 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 170 | [vLLM](engines/vllm.md) | off | 74.5 | ×2.28 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 170 | [SGLang](engines/sglang.md) | off | 75.7 | ×2.24 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 444 | [vLLM](engines/vllm.md) | off | 265 | ×1.68 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 444 | [SGLang](engines/sglang.md) | off | 266 | ×1.67 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 632 | [vLLM](engines/vllm.md) | off | 408 | ×1.55 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 632 | [SGLang](engines/sglang.md) | off | 409 | ×1.54 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 5,041 | [llama.cpp](engines/llama.cpp.md) | off | 4,468 | ×1.13 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 5,041 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 3,711 | ×1.36 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 5,041 | [Ollama](engines/ollama.md) | off | 4,431 | ×1.14 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 152 | [llama.cpp](engines/llama.cpp.md) | off | 66.6 | ×2.29 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 152 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 66.7 | ×2.28 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 152 | [Ollama](engines/ollama.md) | off | 66.7 | ×2.28 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 177 | [llama.cpp](engines/llama.cpp.md) | off | 81.2 | ×2.18 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 177 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 81.1 | ×2.18 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 512 | [llama.cpp](engines/llama.cpp.md) | off | 239 | ×2.14 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 512 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 165 | ×3.10 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 728 | [llama.cpp](engines/llama.cpp.md) | off | 336 | ×2.17 |
| [RTX 4060 Ti 16 GB](gpus/rtx4060ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 728 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 187 | ×3.88 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 1,552 | [llama.cpp](engines/llama.cpp.md) | off | 1,456 | ×1.07 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 1,552 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,285 | ×1.21 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 1,552 | [Ollama](engines/ollama.md) | off | 1,447 | ×1.07 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 1,552 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 1,620 | **×0.96** |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 123 | [llama.cpp](engines/llama.cpp.md) | off | 44.9 | ×2.74 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 123 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 43.4 | ×2.83 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 123 | [Ollama](engines/ollama.md) | off | 44.7 | ×2.75 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 123 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 114 | ×1.08 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 119 | [llama.cpp](engines/llama.cpp.md) | off | 47.7 | ×2.50 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 119 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 45.9 | ×2.60 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 119 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 116 | ×1.03 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 231 | [llama.cpp](engines/llama.cpp.md) | off | 127 | ×1.82 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 231 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 71.5 | ×3.23 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 231 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 260 | **×0.89** |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=8 | mtp ×3 | 338 | [llama.cpp](engines/llama.cpp.md) | off | 178 | ×1.90 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=8 | mtp ×3 | 338 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 78.6 | ×4.30 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=8 | mtp ×3 | 338 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 367 | **×0.92** |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 1,535 | [llama.cpp](engines/llama.cpp.md) | off | 1,448 | ×1.06 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 1,535 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,310 | ×1.17 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 1,535 | [Ollama](engines/ollama.md) | off | 1,445 | ×1.06 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 122 | [llama.cpp](engines/llama.cpp.md) | off | 46.2 | ×2.64 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 122 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 43.8 | ×2.79 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 122 | [Ollama](engines/ollama.md) | off | 46.1 | ×2.64 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=1 | mtp ×3 | 124 | [llama.cpp](engines/llama.cpp.md) | off | 49.2 | ×2.53 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=1 | mtp ×3 | 124 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 46.3 | ×2.69 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=4 | mtp ×3 | 254 | [llama.cpp](engines/llama.cpp.md) | off | 126 | ×2.01 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=4 | mtp ×3 | 254 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 71.3 | ×3.56 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=8 | mtp ×3 | 349 | [llama.cpp](engines/llama.cpp.md) | off | 146 | ×2.39 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-IQ3_XXS | C=8 | mtp ×3 | 349 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 79.9 | ×4.36 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 1,561 | [llama.cpp](engines/llama.cpp.md) | off | 1,449 | ×1.08 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 1,561 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,288 | ×1.21 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 1,561 | [Ollama](engines/ollama.md) | off | 1,473 | ×1.06 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 106 | [llama.cpp](engines/llama.cpp.md) | off | 39.9 | ×2.65 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 106 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 39.3 | ×2.70 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 106 | [Ollama](engines/ollama.md) | off | 39.9 | ×2.65 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=1 | mtp ×3 | 104 | [llama.cpp](engines/llama.cpp.md) | off | 42.3 | ×2.45 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=1 | mtp ×3 | 104 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 41.3 | ×2.50 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=4 | mtp ×3 | 262 | [llama.cpp](engines/llama.cpp.md) | off | 132 | ×1.98 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=4 | mtp ×3 | 262 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 65.1 | ×4.02 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=8 | mtp ×3 | 389 | [llama.cpp](engines/llama.cpp.md) | off | 194 | ×2.00 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=8 | mtp ×3 | 389 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 70.7 | ×5.50 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 6,409 | [llama.cpp](engines/llama.cpp.md) | off | 5,892 | ×1.09 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 6,409 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 4,545 | ×1.41 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Prefill 24K | mtp ×3 | 6,409 | [Ollama](engines/ollama.md) | off | 5,770 | ×1.11 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 337 | [llama.cpp](engines/llama.cpp.md) | off | 142 | ×2.37 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 337 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 142 | ×2.38 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | Decode @24K | mtp ×3 | 337 | [Ollama](engines/ollama.md) | off | 140 | ×2.41 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=1 | mtp ×3 | 349 | [llama.cpp](engines/llama.cpp.md) | off | 152 | ×2.29 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=4 | mtp ×3 | 640 | [llama.cpp](engines/llama.cpp.md) | off | 345 | ×1.86 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-IQ3_XXS | C=8 | mtp ×3 | 769 | [llama.cpp](engines/llama.cpp.md) | off | 396 | ×1.94 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Prefill 24K | mtp ×3 | 7,510 | [llama.cpp](engines/llama.cpp.md) | off | 6,360 | ×1.18 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Prefill 24K | mtp ×3 | 7,510 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 4,672 | ×1.61 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Prefill 24K | mtp ×3 | 7,510 | [Ollama](engines/ollama.md) | off | 6,413 | ×1.17 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Decode @24K | mtp ×3 | 337 | [llama.cpp](engines/llama.cpp.md) | off | 148 | ×2.27 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Decode @24K | mtp ×3 | 337 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 139 | ×2.43 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Decode @24K | mtp ×3 | 337 | [Ollama](engines/ollama.md) | off | 148 | ×2.28 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=1 | mtp ×3 | 355 | [llama.cpp](engines/llama.cpp.md) | off | 159 | ×2.24 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=4 | mtp ×3 | 647 | [llama.cpp](engines/llama.cpp.md) | off | 344 | ×1.88 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=8 | mtp ×3 | 799 | [llama.cpp](engines/llama.cpp.md) | off | 415 | ×1.92 |
| [RTX 3090](gpus/rtx3090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | Prefill 24K | mtp ×3 | 4,909 | [vLLM](engines/vllm.md) | off | 4,699 | ×1.04 |
| [RTX 3090](gpus/rtx3090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | Decode @24K | mtp ×3 | 285 | [vLLM](engines/vllm.md) | off | 120 | ×2.36 |
| [RTX 3090](gpus/rtx3090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | C=1 | mtp ×3 | 312 | [vLLM](engines/vllm.md) | off | 162 | ×1.92 |
| [RTX 3090](gpus/rtx3090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | C=4 | mtp ×3 | 648 | [vLLM](engines/vllm.md) | off | 450 | ×1.44 |
| [RTX 3090](gpus/rtx3090.md) | [Gemma 4 26B-A4B](models/gemma-4-26b-a4b-it.md) | NVFP4 | C=8 | mtp ×3 | 801 | [vLLM](engines/vllm.md) | off | 628 | ×1.28 |
| [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | Prefill 24K | dflash ×7 | 7,347 | [vLLM](engines/vllm.md) | off | 5,884 | ×1.25 |
| [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | Prefill 24K | dflash ×7 | 7,347 | [SGLang](engines/sglang.md) | off | 661 | ×11.12 |
| [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | Decode @24K | dflash ×7 | 180 | [vLLM](engines/vllm.md) | off | 150 | ×1.20 |
| [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | Decode @24K | dflash ×7 | 180 | [SGLang](engines/sglang.md) | off | 110 | ×1.64 |
| [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=1 | dflash ×7 | 208 | [vLLM](engines/vllm.md) | off | 174 | ×1.20 |
| [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=1 | dflash ×7 | 208 | [SGLang](engines/sglang.md) | off | 125 | ×1.67 |
| [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=4 | dflash ×7 | 434 | [vLLM](engines/vllm.md) | off | 400 | ×1.08 |
| [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=4 | dflash ×7 | 434 | [SGLang](engines/sglang.md) | off | 278 | ×1.56 |
| [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=8 | dflash ×7 | 543 | [vLLM](engines/vllm.md) | off | 560 | **×0.97** |
| [RTX 3090](gpus/rtx3090.md) | [gpt-oss-20b](models/gpt-oss-20b.md) | MXFP4 | C=8 | dflash ×7 | 543 | [SGLang](engines/sglang.md) | off | 381 | ×1.42 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | Prefill 24K | mtp ×3 | 3,382 | [vLLM](engines/vllm.md) | off | 4,325 | **×0.78** |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | Decode @24K | mtp ×3 | 204 | [vLLM](engines/vllm.md) | off | 99.9 | ×2.04 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=1 | mtp ×3 | 207 | [vLLM](engines/vllm.md) | off | 109 | ×1.89 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=4 | mtp ×3 | 581 | [vLLM](engines/vllm.md) | off | 415 | ×1.40 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | NVFP4 | C=8 | mtp ×3 | 570 | [vLLM](engines/vllm.md) | off | 657 | **×0.87** |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Prefill 24K | dflash ×7 | 4,729 | [vLLM](engines/vllm.md) | off | 4,327 | ×1.09 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Prefill 24K | dflash ×7 | 4,729 | [SGLang](engines/sglang.md) | off | 4,265 | ×1.11 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Decode @24K | dflash ×7 | 237 | [vLLM](engines/vllm.md) | off | 106 | ×2.24 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | Decode @24K | dflash ×7 | 237 | [SGLang](engines/sglang.md) | off | 111 | ×2.13 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=1 | dflash ×7 | 274 | [vLLM](engines/vllm.md) | off | 116 | ×2.35 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=1 | dflash ×7 | 274 | [SGLang](engines/sglang.md) | off | 123 | ×2.23 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=4 | dflash ×7 | 537 | [vLLM](engines/vllm.md) | off | 427 | ×1.26 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=4 | dflash ×7 | 537 | [SGLang](engines/sglang.md) | off | 441 | ×1.22 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=8 | dflash ×7 | 796 | [vLLM](engines/vllm.md) | off | 689 | ×1.15 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=8 | dflash ×7 | 796 | [SGLang](engines/sglang.md) | off | 708 | ×1.12 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 4,911 | [llama.cpp](engines/llama.cpp.md) | off | 4,763 | ×1.03 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 4,911 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 4,016 | ×1.22 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 4,911 | [Ollama](engines/ollama.md) | off | 4,739 | ×1.04 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 263 | [llama.cpp](engines/llama.cpp.md) | off | 95.2 | ×2.76 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 263 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 110 | ×2.40 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 263 | [Ollama](engines/ollama.md) | off | 113 | ×2.33 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 265 | [llama.cpp](engines/llama.cpp.md) | off | 124 | ×2.13 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 265 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 120 | ×2.21 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 681 | [llama.cpp](engines/llama.cpp.md) | off | 338 | ×2.02 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 681 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 178 | ×3.84 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 960 | [llama.cpp](engines/llama.cpp.md) | off | 482 | ×1.99 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 960 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 192 | ×5.01 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 5,064 | [llama.cpp](engines/llama.cpp.md) | off | 4,822 | ×1.05 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 5,064 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 4,074 | ×1.24 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 5,064 | [Ollama](engines/ollama.md) | off | 4,778 | ×1.06 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 281 | [llama.cpp](engines/llama.cpp.md) | off | 118 | ×2.37 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 281 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 114 | ×2.46 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 281 | [Ollama](engines/ollama.md) | off | 117 | ×2.40 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 285 | [llama.cpp](engines/llama.cpp.md) | off | 130 | ×2.19 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 285 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 126 | ×2.27 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 692 | [llama.cpp](engines/llama.cpp.md) | off | 355 | ×1.95 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 692 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 184 | ×3.77 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 988 | [llama.cpp](engines/llama.cpp.md) | off | 506 | ×1.95 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 988 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 200 | ×4.95 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 4,541 | [llama.cpp](engines/llama.cpp.md) | off | 4,515 | ×1.01 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 4,541 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 3,751 | ×1.21 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 4,541 | [Ollama](engines/ollama.md) | off | 4,475 | ×1.01 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 222 | [llama.cpp](engines/llama.cpp.md) | off | 95.9 | ×2.31 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 222 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 91.0 | ×2.44 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 222 | [Ollama](engines/ollama.md) | off | 95.3 | ×2.33 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 219 | [llama.cpp](engines/llama.cpp.md) | off | 103 | ×2.11 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 219 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 98.1 | ×2.23 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 641 | [llama.cpp](engines/llama.cpp.md) | off | 290 | ×2.21 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 641 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 158 | ×4.06 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 857 | [llama.cpp](engines/llama.cpp.md) | off | 350 | ×2.45 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 857 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 173 | ×4.95 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 5,074 | [llama.cpp](engines/llama.cpp.md) | off | 5,090 | **×1.00** |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 5,074 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 4,289 | ×1.18 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 5,074 | [Ollama](engines/ollama.md) | off | 5,054 | ×1.00 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 193 | [llama.cpp](engines/llama.cpp.md) | off | 80.3 | ×2.41 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 193 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 79.2 | ×2.44 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 193 | [Ollama](engines/ollama.md) | off | 79.9 | ×2.42 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 194 | [llama.cpp](engines/llama.cpp.md) | off | 86.1 | ×2.25 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 194 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 84.8 | ×2.29 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 508 | [llama.cpp](engines/llama.cpp.md) | off | 278 | ×1.83 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 508 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 157 | ×3.24 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=8 | mtp ×3 | 705 | [llama.cpp](engines/llama.cpp.md) | off | 320 | ×2.21 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=8 | mtp ×3 | 705 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 175 | ×4.02 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 4,547 | [llama.cpp](engines/llama.cpp.md) | off | 4,446 | ×1.02 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 4,547 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 4,123 | ×1.10 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 4,547 | [Ollama](engines/ollama.md) | off | 4,422 | ×1.03 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 281 | [llama.cpp](engines/llama.cpp.md) | off | 126 | ×2.23 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 281 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 121 | ×2.32 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 281 | [Ollama](engines/ollama.md) | off | 125 | ×2.25 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 296 | [llama.cpp](engines/llama.cpp.md) | off | 138 | ×2.14 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 296 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 134 | ×2.21 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 581 | [llama.cpp](engines/llama.cpp.md) | off | 334 | ×1.74 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 581 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 194 | ×3.00 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 812 | [llama.cpp](engines/llama.cpp.md) | off | 381 | ×2.13 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 812 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 212 | ×3.83 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 4,874 | [llama.cpp](engines/llama.cpp.md) | off | 4,742 | ×1.03 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 4,874 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 4,032 | ×1.21 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 4,874 | [Ollama](engines/ollama.md) | off | 4,655 | ×1.05 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 255 | [llama.cpp](engines/llama.cpp.md) | off | 110 | ×2.32 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 255 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 106 | ×2.41 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 255 | [Ollama](engines/ollama.md) | off | 109 | ×2.34 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 257 | [llama.cpp](engines/llama.cpp.md) | off | 120 | ×2.14 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 257 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 116 | ×2.22 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 651 | [llama.cpp](engines/llama.cpp.md) | off | 336 | ×1.94 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 651 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 171 | ×3.82 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 926 | [llama.cpp](engines/llama.cpp.md) | off | 397 | ×2.33 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 926 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 184 | ×5.03 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 7,826 | [vLLM](engines/vllm.md) | off | 7,119 | ×1.10 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 7,826 | [SGLang](engines/sglang.md) | off | 7,238 | ×1.08 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 345 | [vLLM](engines/vllm.md) | off | 160 | ×2.15 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 345 | [SGLang](engines/sglang.md) | off | 166 | ×2.08 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 400 | [vLLM](engines/vllm.md) | off | 186 | ×2.15 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 400 | [SGLang](engines/sglang.md) | off | 193 | ×2.07 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 868 | [vLLM](engines/vllm.md) | off | 665 | ×1.30 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 868 | [SGLang](engines/sglang.md) | off | 677 | ×1.28 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 1,050 | [vLLM](engines/vllm.md) | off | 1,029 | ×1.02 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 1,050 | [SGLang](engines/sglang.md) | off | 1,037 | ×1.01 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 7,818 | [llama.cpp](engines/llama.cpp.md) | off | 7,344 | ×1.06 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 7,818 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 5,788 | ×1.35 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 7,818 | [Ollama](engines/ollama.md) | off | 7,301 | ×1.07 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 394 | [llama.cpp](engines/llama.cpp.md) | off | 126 | ×3.12 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 394 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 155 | ×2.54 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 394 | [Ollama](engines/ollama.md) | off | 160 | ×2.46 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 422 | [llama.cpp](engines/llama.cpp.md) | off | 183 | ×2.31 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 422 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 178 | ×2.37 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 983 | [llama.cpp](engines/llama.cpp.md) | off | 467 | ×2.11 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 983 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 239 | ×4.11 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 1,364 | [llama.cpp](engines/llama.cpp.md) | off | 629 | ×2.17 |
| [RTX 3090](gpus/rtx3090.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 1,364 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 257 | ×5.30 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=4 | dflash ×7 | 259 | [SGLang](engines/sglang.md) | off | 101 | ×2.56 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | AWQ | C=8 | dflash ×7 | 353 | [SGLang](engines/sglang.md) | off | 101 | ×3.49 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 1,917 | [llama.cpp](engines/llama.cpp.md) | off | 1,849 | ×1.04 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 1,917 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,690 | ×1.13 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 1,917 | [Ollama](engines/ollama.md) | off | 1,859 | ×1.03 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 114 | [llama.cpp](engines/llama.cpp.md) | off | 50.8 | ×2.24 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 114 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 49.4 | ×2.30 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 114 | [Ollama](engines/ollama.md) | off | 50.6 | ×2.24 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 119 | [llama.cpp](engines/llama.cpp.md) | off | 56.5 | ×2.11 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 119 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 54.8 | ×2.18 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 307 | [llama.cpp](engines/llama.cpp.md) | off | 172 | ×1.79 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 307 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 85.0 | ×3.61 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 424 | [llama.cpp](engines/llama.cpp.md) | off | 202 | ×2.10 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 424 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 93.4 | ×4.54 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 1,976 | [llama.cpp](engines/llama.cpp.md) | off | 1,899 | ×1.04 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 1,976 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,737 | ×1.14 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 1,976 | [Ollama](engines/ollama.md) | off | 1,886 | ×1.05 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 120 | [llama.cpp](engines/llama.cpp.md) | off | 52.9 | ×2.26 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 120 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 52.0 | ×2.30 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 120 | [Ollama](engines/ollama.md) | off | 52.7 | ×2.27 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 125 | [llama.cpp](engines/llama.cpp.md) | off | 59.4 | ×2.10 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 125 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 58.2 | ×2.15 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 308 | [llama.cpp](engines/llama.cpp.md) | off | 180 | ×1.71 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 308 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 89.2 | ×3.45 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 431 | [llama.cpp](engines/llama.cpp.md) | off | 212 | ×2.03 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 431 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 96.6 | ×4.47 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 1,763 | [llama.cpp](engines/llama.cpp.md) | off | 1,786 | **×0.99** |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 1,763 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,586 | ×1.11 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 1,763 | [Ollama](engines/ollama.md) | off | 1,771 | **×1.00** |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 94.6 | [llama.cpp](engines/llama.cpp.md) | off | 41.5 | ×2.28 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 94.6 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 39.2 | ×2.41 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 94.6 | [Ollama](engines/ollama.md) | off | 41.4 | ×2.28 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 98.8 | [llama.cpp](engines/llama.cpp.md) | off | 45.4 | ×2.18 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 98.8 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 42.5 | ×2.32 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 280 | [llama.cpp](engines/llama.cpp.md) | off | 136 | ×2.05 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 280 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 74.0 | ×3.78 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 368 | [llama.cpp](engines/llama.cpp.md) | off | 170 | ×2.17 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 368 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 81.4 | ×4.52 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 1,850 | [llama.cpp](engines/llama.cpp.md) | off | 2,035 | **×0.91** |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 1,850 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,868 | **×0.99** |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 1,850 | [Ollama](engines/ollama.md) | off | 2,012 | **×0.92** |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 81.8 | [llama.cpp](engines/llama.cpp.md) | off | 34.1 | ×2.40 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 81.8 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 34.1 | ×2.40 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 81.8 | [Ollama](engines/ollama.md) | off | 34.0 | ×2.40 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 79.7 | [llama.cpp](engines/llama.cpp.md) | off | 36.8 | ×2.17 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 79.7 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 36.7 | ×2.17 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 245 | [llama.cpp](engines/llama.cpp.md) | off | 126 | ×1.94 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 245 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 74.4 | ×3.29 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=8 | mtp ×3 | 329 | [llama.cpp](engines/llama.cpp.md) | off | 149 | ×2.21 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 1,767 | [llama.cpp](engines/llama.cpp.md) | off | 1,733 | ×1.02 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 1,767 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,748 | ×1.01 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 1,767 | [Ollama](engines/ollama.md) | off | 1,726 | ×1.02 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 120 | [llama.cpp](engines/llama.cpp.md) | off | 56.4 | ×2.13 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 120 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 55.6 | ×2.16 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 120 | [Ollama](engines/ollama.md) | off | 56.1 | ×2.14 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 131 | [llama.cpp](engines/llama.cpp.md) | off | 63.1 | ×2.08 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 131 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 62.1 | ×2.12 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 249 | [llama.cpp](engines/llama.cpp.md) | off | 158 | ×1.57 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 249 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 95.0 | ×2.62 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 344 | [llama.cpp](engines/llama.cpp.md) | off | 181 | ×1.90 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 344 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 105 | ×3.27 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 1,904 | [llama.cpp](engines/llama.cpp.md) | off | 1,875 | ×1.02 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 1,904 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,713 | ×1.11 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 1,904 | [Ollama](engines/ollama.md) | off | 1,863 | ×1.02 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 111 | [llama.cpp](engines/llama.cpp.md) | off | 48.8 | ×2.27 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 111 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 47.6 | ×2.33 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 111 | [Ollama](engines/ollama.md) | off | 48.7 | ×2.28 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 115 | [llama.cpp](engines/llama.cpp.md) | off | 54.3 | ×2.12 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 115 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 52.7 | ×2.18 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 293 | [llama.cpp](engines/llama.cpp.md) | off | 167 | ×1.76 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 293 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 81.7 | ×3.58 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 410 | [llama.cpp](engines/llama.cpp.md) | off | 243 | ×1.69 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 410 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 88.4 | ×4.64 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 2,914 | [vLLM](engines/vllm.md) | off | 2,579 | ×1.13 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 2,914 | [SGLang](engines/sglang.md) | off | 2,626 | ×1.11 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 151 | [vLLM](engines/vllm.md) | off | 71.0 | ×2.13 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 151 | [SGLang](engines/sglang.md) | off | 75.1 | ×2.02 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 181 | [vLLM](engines/vllm.md) | off | 85.3 | ×2.12 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 181 | [SGLang](engines/sglang.md) | off | 89.7 | ×2.02 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 387 | [vLLM](engines/vllm.md) | off | 306 | ×1.26 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 387 | [SGLang](engines/sglang.md) | off | 316 | ×1.22 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 521 | [vLLM](engines/vllm.md) | off | 471 | ×1.11 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 521 | [SGLang](engines/sglang.md) | off | 485 | ×1.07 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 3,085 | [llama.cpp](engines/llama.cpp.md) | off | 2,923 | ×1.06 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 3,085 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,561 | ×1.20 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 3,085 | [Ollama](engines/ollama.md) | off | 2,903 | ×1.06 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 172 | [llama.cpp](engines/llama.cpp.md) | off | 56.6 | ×3.05 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 172 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 74.8 | ×2.30 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 172 | [Ollama](engines/ollama.md) | off | 75.0 | ×2.30 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 195 | [llama.cpp](engines/llama.cpp.md) | off | 88.8 | ×2.20 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 195 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 88.0 | ×2.22 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 431 | [llama.cpp](engines/llama.cpp.md) | off | 250 | ×1.72 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 431 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 124 | ×3.47 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 609 | [llama.cpp](engines/llama.cpp.md) | off | 340 | ×1.79 |
| [RTX 3060](gpus/rtx3060.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 609 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 134 | ×4.55 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 2,296 | [llama.cpp](engines/llama.cpp.md) | off | 2,138 | ×1.07 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 2,296 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,039 | ×1.13 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 2,296 | [Ollama](engines/ollama.md) | off | 2,201 | ×1.04 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 149 | [llama.cpp](engines/llama.cpp.md) | off | 73.7 | ×2.02 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 149 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 65.8 | ×2.26 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 149 | [Ollama](engines/ollama.md) | off | 73.9 | ×2.01 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 178 | [llama.cpp](engines/llama.cpp.md) | off | 80.8 | ×2.20 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 178 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 78.6 | ×2.26 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 430 | [llama.cpp](engines/llama.cpp.md) | off | 191 | ×2.25 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 430 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 120 | ×3.59 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 546 | [llama.cpp](engines/llama.cpp.md) | off | 190 | ×2.87 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 546 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 123 | ×4.42 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 2,352 | [llama.cpp](engines/llama.cpp.md) | off | 2,224 | ×1.06 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 2,352 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,097 | ×1.12 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 2,352 | [Ollama](engines/ollama.md) | off | 2,207 | ×1.07 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 161 | [llama.cpp](engines/llama.cpp.md) | off | 77.3 | ×2.09 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 161 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 68.6 | ×2.35 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 161 | [Ollama](engines/ollama.md) | off | 76.6 | ×2.11 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 185 | [llama.cpp](engines/llama.cpp.md) | off | 84.8 | ×2.18 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 185 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 82.6 | ×2.24 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 451 | [llama.cpp](engines/llama.cpp.md) | off | 204 | ×2.21 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 451 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 126 | ×3.58 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 572 | [llama.cpp](engines/llama.cpp.md) | off | 201 | ×2.84 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 572 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 128 | ×4.45 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 2,171 | [llama.cpp](engines/llama.cpp.md) | off | 2,174 | **×1.00** |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 2,171 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,022 | ×1.07 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 2,171 | [Ollama](engines/ollama.md) | off | 2,167 | ×1.00 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 127 | [llama.cpp](engines/llama.cpp.md) | off | 62.2 | ×2.03 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 127 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 56.1 | ×2.26 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 127 | [Ollama](engines/ollama.md) | off | 61.9 | ×2.05 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 144 | [llama.cpp](engines/llama.cpp.md) | off | 67.1 | ×2.15 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 144 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 65.1 | ×2.22 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 394 | [llama.cpp](engines/llama.cpp.md) | off | 174 | ×2.26 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 394 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 111 | ×3.55 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 514 | [llama.cpp](engines/llama.cpp.md) | off | 179 | ×2.86 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 375 | [llama.cpp](engines/llama.cpp.md) | off | 176 | ×2.13 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 2,104 | [llama.cpp](engines/llama.cpp.md) | off | 2,026 | ×1.04 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 2,104 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,983 | ×1.06 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 2,104 | [Ollama](engines/ollama.md) | off | 2,016 | ×1.04 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 141 | [llama.cpp](engines/llama.cpp.md) | off | 64.8 | ×2.18 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 141 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 60.5 | ×2.34 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 141 | [Ollama](engines/ollama.md) | off | 64.3 | ×2.20 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 169 | [llama.cpp](engines/llama.cpp.md) | off | 69.6 | ×2.42 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 169 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 70.3 | ×2.40 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 338 | [llama.cpp](engines/llama.cpp.md) | off | 172 | ×1.96 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 338 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 112 | ×3.02 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 415 | [llama.cpp](engines/llama.cpp.md) | off | 198 | ×2.09 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 415 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 118 | ×3.52 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 2,275 | [llama.cpp](engines/llama.cpp.md) | off | 2,214 | ×1.03 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 2,275 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,075 | ×1.10 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 2,275 | [Ollama](engines/ollama.md) | off | 2,204 | ×1.03 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 147 | [llama.cpp](engines/llama.cpp.md) | off | 71.8 | ×2.04 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 147 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 64.2 | ×2.29 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 147 | [Ollama](engines/ollama.md) | off | 71.2 | ×2.06 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 171 | [llama.cpp](engines/llama.cpp.md) | off | 78.2 | ×2.18 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 171 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 76.2 | ×2.24 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 424 | [llama.cpp](engines/llama.cpp.md) | off | 196 | ×2.17 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 424 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 118 | ×3.60 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 530 | [llama.cpp](engines/llama.cpp.md) | off | 216 | ×2.45 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 530 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 120 | ×4.41 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Prefill 24K | dflash ×7 | 2,777 | [vLLM](engines/vllm.md) | off | 756 | ×3.67 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | Decode @24K | dflash ×7 | 121 | [vLLM](engines/vllm.md) | off | 62.5 | ×1.94 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=1 | dflash ×7 | 140 | [vLLM](engines/vllm.md) | off | 123 | ×1.15 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=4 | dflash ×7 | 266 | [vLLM](engines/vllm.md) | off | 436 | **×0.61** |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | AWQ | C=8 | dflash ×7 | 407 | [vLLM](engines/vllm.md) | off | 653 | **×0.62** |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 3,456 | [llama.cpp](engines/llama.cpp.md) | off | 3,270 | ×1.06 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 3,456 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 2,931 | ×1.18 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 3,456 | [Ollama](engines/ollama.md) | off | 3,267 | ×1.06 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 210 | [llama.cpp](engines/llama.cpp.md) | off | 82.6 | ×2.55 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 210 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 89.9 | ×2.34 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 210 | [Ollama](engines/ollama.md) | off | 106 | ×1.98 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 273 | [llama.cpp](engines/llama.cpp.md) | off | 121 | ×2.25 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 273 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 116 | ×2.36 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 632 | [llama.cpp](engines/llama.cpp.md) | off | 275 | ×2.30 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 632 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 162 | ×3.90 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 788 | [llama.cpp](engines/llama.cpp.md) | off | 279 | ×2.83 |
| [RTX 2080 Ti](gpus/rtx2080ti.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 788 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 168 | ×4.69 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 398 | [llama.cpp](engines/llama.cpp.md) | off | 877 | **×0.45** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 398 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 344 | ×1.16 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 398 | [Ollama](engines/ollama.md) | off | 844 | **×0.47** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Prefill 24K | mtp ×3 | 398 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 770 | **×0.52** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 45.6 | [llama.cpp](engines/llama.cpp.md) | off | 27.3 | ×1.67 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 45.6 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 26.0 | ×1.75 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 45.6 | [Ollama](engines/ollama.md) | off | 27.4 | ×1.66 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | Decode @24K | mtp ×3 | 45.6 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 56.5 | **×0.81** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 64.9 | [llama.cpp](engines/llama.cpp.md) | off | 30.1 | ×2.16 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 64.9 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 29.2 | ×2.22 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=1 | mtp ×3 | 64.9 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 62.9 | ×1.03 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 78.3 | [llama.cpp](engines/llama.cpp.md) | off | 79.7 | **×0.98** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 78.3 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 45.8 | ×1.71 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=4 | mtp ×3 | 78.3 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 128 | **×0.61** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=8 | mtp ×3 | 50.9 | [llama.cpp](engines/llama.cpp.md) | off | 89.2 | **×0.57** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=8 | mtp ×3 | 50.9 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 49.6 | ×1.02 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | C=8 | mtp ×3 | 50.9 | [ninfer-all](engines/ninfer-all.md) | mtp ×3 | 168 | **×0.30** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 412 | [llama.cpp](engines/llama.cpp.md) | off | 895 | **×0.46** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 412 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 348 | ×1.18 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 412 | [Ollama](engines/ollama.md) | off | 881 | **×0.47** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 41.9 | [llama.cpp](engines/llama.cpp.md) | off | 20.1 | ×2.08 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 41.9 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 24.8 | ×1.69 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 41.9 | [Ollama](engines/ollama.md) | off | 25.6 | ×1.63 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=1 | mtp ×3 | 57.9 | [llama.cpp](engines/llama.cpp.md) | off | 25.0 | ×2.31 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=1 | mtp ×3 | 57.9 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 28.1 | ×2.06 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=4 | mtp ×3 | 115 | [llama.cpp](engines/llama.cpp.md) | off | 72.7 | ×1.58 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=4 | mtp ×3 | 115 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 44.6 | ×2.57 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=8 | mtp ×3 | 50.5 | [llama.cpp](engines/llama.cpp.md) | off | 85.2 | **×0.59** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.8-27B](models/qwen3.8-27b.md) | Qwen3.8-27B-UD-Q4_K_XL | C=8 | mtp ×3 | 50.5 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 46.9 | ×1.08 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Prefill 24K | mtp ×3 | 1,361 | [llama.cpp](engines/llama.cpp.md) | off | 3,029 | **×0.45** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Prefill 24K | mtp ×3 | 1,361 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,339 | ×1.02 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Prefill 24K | mtp ×3 | 1,361 | [Ollama](engines/ollama.md) | off | 2,931 | **×0.46** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Decode @24K | mtp ×3 | 114 | [llama.cpp](engines/llama.cpp.md) | off | 90.5 | ×1.26 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Decode @24K | mtp ×3 | 114 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 78.1 | ×1.45 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | Decode @24K | mtp ×3 | 114 | [Ollama](engines/ollama.md) | off | 89.1 | ×1.27 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=1 | mtp ×3 | 163 | [llama.cpp](engines/llama.cpp.md) | off | 96.4 | ×1.69 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=4 | mtp ×3 | 245 | [llama.cpp](engines/llama.cpp.md) | off | 218 | ×1.12 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md) | Qwen3.6-35B-A3B-UD-Q4_K_M | C=8 | mtp ×3 | 219 | [llama.cpp](engines/llama.cpp.md) | off | 246 | **×0.89** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 1,235 | [llama.cpp](engines/llama.cpp.md) | off | 2,939 | **×0.42** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 1,235 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,109 | ×1.11 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Prefill 24K | mtp ×3 | 1,235 | [Ollama](engines/ollama.md) | off | 2,782 | **×0.44** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 97.5 | [llama.cpp](engines/llama.cpp.md) | off | 62.7 | ×1.56 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 97.5 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 71.4 | ×1.37 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | Decode @24K | mtp ×3 | 97.5 | [Ollama](engines/ollama.md) | off | 74.0 | ×1.32 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 165 | [llama.cpp](engines/llama.cpp.md) | off | 80.7 | ×2.05 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=1 | mtp ×3 | 165 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 80.4 | ×2.06 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 312 | [llama.cpp](engines/llama.cpp.md) | off | 215 | ×1.45 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=4 | mtp ×3 | 312 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 118 | ×2.66 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 168 | [llama.cpp](engines/llama.cpp.md) | off | 233 | **×0.72** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_M | C=8 | mtp ×3 | 168 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 124 | ×1.35 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 1,287 | [llama.cpp](engines/llama.cpp.md) | off | 2,937 | **×0.44** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 1,287 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,112 | ×1.16 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Prefill 24K | mtp ×3 | 1,287 | [Ollama](engines/ollama.md) | off | 2,789 | **×0.46** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 100 | [llama.cpp](engines/llama.cpp.md) | off | 77.8 | ×1.29 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 100 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 75.1 | ×1.33 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | Decode @24K | mtp ×3 | 100 | [Ollama](engines/ollama.md) | off | 76.9 | ×1.30 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 180 | [llama.cpp](engines/llama.cpp.md) | off | 85.4 | ×2.11 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=1 | mtp ×3 | 180 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 85.2 | ×2.11 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 323 | [llama.cpp](engines/llama.cpp.md) | off | 224 | ×1.44 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=4 | mtp ×3 | 323 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 123 | ×2.63 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 175 | [llama.cpp](engines/llama.cpp.md) | off | 286 | **×0.61** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q4_K_S | C=8 | mtp ×3 | 175 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 130 | ×1.35 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 1,196 | [llama.cpp](engines/llama.cpp.md) | off | 2,988 | **×0.40** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 1,196 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,109 | ×1.08 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Prefill 24K | mtp ×3 | 1,196 | [Ollama](engines/ollama.md) | off | 2,835 | **×0.42** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 85.7 | [llama.cpp](engines/llama.cpp.md) | off | 62.9 | ×1.36 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 85.7 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 58.3 | ×1.47 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | Decode @24K | mtp ×3 | 85.7 | [Ollama](engines/ollama.md) | off | 62.4 | ×1.37 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 129 | [llama.cpp](engines/llama.cpp.md) | off | 67.5 | ×1.90 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=1 | mtp ×3 | 129 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 64.3 | ×2.00 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 325 | [llama.cpp](engines/llama.cpp.md) | off | 201 | ×1.62 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=4 | mtp ×3 | 325 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 103 | ×3.17 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 174 | [llama.cpp](engines/llama.cpp.md) | off | 250 | **×0.70** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q6_K | C=8 | mtp ×3 | 174 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 112 | ×1.55 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 1,301 | [llama.cpp](engines/llama.cpp.md) | off | 3,015 | **×0.43** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 1,301 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,188 | ×1.10 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Prefill 24K | mtp ×3 | 1,301 | [Ollama](engines/ollama.md) | off | 2,859 | **×0.45** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 84.2 | [llama.cpp](engines/llama.cpp.md) | off | 55.7 | ×1.51 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 84.2 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 55.2 | ×1.52 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | Decode @24K | mtp ×3 | 84.2 | [Ollama](engines/ollama.md) | off | 55.4 | ×1.52 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 129 | [llama.cpp](engines/llama.cpp.md) | off | 59.4 | ×2.17 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=1 | mtp ×3 | 129 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 60.6 | ×2.13 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 347 | [llama.cpp](engines/llama.cpp.md) | off | 191 | ×1.82 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=4 | mtp ×3 | 347 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 108 | ×3.22 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=8 | mtp ×3 | 192 | [llama.cpp](engines/llama.cpp.md) | off | 217 | **×0.88** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-Q8_0 | C=8 | mtp ×3 | 192 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 114 | ×1.69 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 1,198 | [llama.cpp](engines/llama.cpp.md) | off | 2,829 | **×0.42** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 1,198 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,113 | ×1.08 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Prefill 24K | mtp ×3 | 1,198 | [Ollama](engines/ollama.md) | off | 2,696 | **×0.44** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 93.1 | [llama.cpp](engines/llama.cpp.md) | off | 78.7 | ×1.18 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 93.1 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 74.1 | ×1.26 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | Decode @24K | mtp ×3 | 93.1 | [Ollama](engines/ollama.md) | off | 77.8 | ×1.20 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 168 | [llama.cpp](engines/llama.cpp.md) | off | 85.9 | ×1.95 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=1 | mtp ×3 | 168 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 84.0 | ×2.00 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 254 | [llama.cpp](engines/llama.cpp.md) | off | 210 | ×1.21 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=4 | mtp ×3 | 254 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 123 | ×2.07 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 142 | [llama.cpp](engines/llama.cpp.md) | off | 260 | **×0.55** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-IQ2_M | C=8 | mtp ×3 | 142 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 132 | ×1.08 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 1,243 | [llama.cpp](engines/llama.cpp.md) | off | 2,948 | **×0.42** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 1,243 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,116 | ×1.11 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Prefill 24K | mtp ×3 | 1,243 | [Ollama](engines/ollama.md) | off | 2,803 | **×0.44** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 94.7 | [llama.cpp](engines/llama.cpp.md) | off | 72.1 | ×1.31 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 94.7 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 68.8 | ×1.38 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | Decode @24K | mtp ×3 | 94.7 | [Ollama](engines/ollama.md) | off | 71.3 | ×1.33 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 154 | [llama.cpp](engines/llama.cpp.md) | off | 78.4 | ×1.96 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=1 | mtp ×3 | 154 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 77.4 | ×1.98 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 301 | [llama.cpp](engines/llama.cpp.md) | off | 215 | ×1.40 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=4 | mtp ×3 | 301 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 114 | ×2.65 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 163 | [llama.cpp](engines/llama.cpp.md) | off | 269 | **×0.61** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-9B](models/qwen3.5-9b.md) | Qwen3.5-9B-UD-Q4_K_XL | C=8 | mtp ×3 | 163 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 120 | ×1.36 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 1,499 | [llama.cpp](engines/llama.cpp.md) | off | 4,350 | **×0.34** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 1,499 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 1,579 | **×0.95** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Prefill 24K | mtp ×3 | 1,499 | [Ollama](engines/ollama.md) | off | 4,077 | **×0.37** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 111 | [llama.cpp](engines/llama.cpp.md) | off | 83.3 | ×1.33 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 111 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 97.8 | ×1.13 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | Decode @24K | mtp ×3 | 111 | [Ollama](engines/ollama.md) | off | 105 | ×1.06 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 236 | [llama.cpp](engines/llama.cpp.md) | off | 119 | ×1.99 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=1 | mtp ×3 | 236 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 116 | ×2.03 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 423 | [llama.cpp](engines/llama.cpp.md) | off | 277 | ×1.53 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=4 | mtp ×3 | 423 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 154 | ×2.74 |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 246 | [llama.cpp](engines/llama.cpp.md) | off | 324 | **×0.76** |
| [Quadro GV100](gpus/quadro-gv100.md) | [Qwen3.5-4B](models/qwen3.5-4b.md) | Qwen3.5-4B-Q4_K_M | C=8 | mtp ×3 | 246 | [ik_llama.cpp](engines/ik_llama.cpp.md) | off | 163 | ×1.51 |
