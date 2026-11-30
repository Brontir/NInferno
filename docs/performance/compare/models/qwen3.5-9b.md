# Qwen3.5-9B: NInferno against other engines

[`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) · [all comparisons](../README.md) · [NInferno with this model](../../models/qwen3.5-9b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×3.22 (1.73–5.80) · 27/27 | ×1.15 (1.03–6.28) · 27/27 | ×1.13 (1.03–5.53) · 27/27 | ×1.06 (1.01–2.17) · 24/24 | ×1.05 (1.00–1.30) · 24/24 |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×1.16 (1.06–1.28) · 8/8 | ×1.13 (1.05–1.23) · 8/8 | ×1.11 (1.05–1.19) · 8/8 |
| [NInferno exact](../engines/ninferno-exact.md) | mtp ×3 | ×3.42 (1.73–5.61) · 18/18 | ×1.11 (1.03–3.19) · 18/18 | ×1.09 (1.01–4.63) · 18/18 | ×1.36 (0.90–2.14) · 13/16 | ×1.35 (0.72–2.20) · 11/16 |
| [NInferno int8](../engines/ninferno-int8.md) | off | **×1.00** (0.99–2.31) · 27/72 | ×1.00 (1.00–1.02) · 20/72 | ×1.00 (1.00–1.03) · 20/72 | **×1.00** (0.98–1.06) · 18/64 | **×1.00** (0.98–1.05) · 28/64 |
| [NInferno int8](../engines/ninferno-int8.md) | off, long answers | – | – | ×1.00 (1.00–1.00) · 17/50 | **×1.00** (1.00–1.00) · 7/48 | **×1.00** (0.99–1.01) · 19/48 |
| [NInferno int8](../engines/ninferno-int8.md) | mtp ×3 | **×1.00** (0.99–2.29) · 26/62 | **×1.00** (0.95–1.06) · 17/62 | **×1.00** (0.99–1.06) · 20/62 | ×1.00 (0.98–1.07) · 32/56 | ×1.00 (0.96–1.60) · 34/56 |
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.06 (0.43–1.21) · 45/54 | ×1.09 (1.02–1.44) · 54/54 | ×1.10 (1.03–1.59) · 54/54 | ×1.31 (1.07–1.78) · 54/54 | ×1.57 (1.20–2.47) · 53/53 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 4 bits | **×0.95** (0.38–1.07) · 3/9 | ×1.20 (0.94–1.25) · 8/9 | ×1.12 (1.07–1.19) · 9/9 | ×1.40 (1.19–1.73) · 9/9 | ×1.86 (1.32–2.24) · 9/9 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 8 bits | ×1.11 (1.05–1.20) · 9/9 | ×1.19 (1.09–1.38) · 9/9 | ×1.15 (1.07–1.19) · 9/9 | ×1.43 (1.18–1.74) · 9/9 | ×1.66 (1.27–2.26) · 9/9 |
| [llama.cpp](../engines/llama.cpp.md) | off, batch 512 | – | – | – | – | ×1.45 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 2048 | – | – | – | – | ×1.72 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 8192 | – | – | ×1.11 · 1/1 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.10 (1.03–1.57) · 54/54 | ×1.32 (1.07–1.77) · 54/54 | ×1.57 (1.15–2.44) · 53/53 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 4 bits | – | – | ×1.12 (1.07–1.19) · 9/9 | ×1.39 (1.19–1.74) · 9/9 | ×1.58 (1.32–2.49) · 9/9 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 8 bits | – | – | ×1.15 (1.07–1.19) · 9/9 | ×1.43 (1.19–1.75) · 9/9 | ×1.78 (1.27–2.48) · 9/9 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, batch 512 | – | – | – | – | ×1.72 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 2048 | – | – | – | – | ×1.71 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 8192 | – | – | ×1.11 · 1/1 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.16 (0.43–1.38) · 46/53 | ×1.30 (0.73–1.64) · 47/53 | ×1.41 (1.15–1.79) · 53/53 | ×1.46 (1.12–2.07) · 54/54 | ×1.80 (0.53–2.54) · 45/51 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, batch 512 | – | – | – | – | ×1.71 (1.59–1.82) · 2/2 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, context 2048 | – | – | ×1.31 · 1/1 | – | ×1.36 (1.20–1.52) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, context 8192 | – | – | ×1.21 (1.19–1.31) · 3/3 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.25 (1.00–1.61) · 52/53 | ×1.14 (1.04–1.54) · 53/53 | ×1.13 (1.04–1.57) · 53/53 | ×2.23 (1.60–3.01) · 53/53 | ×3.05 (2.07–4.00) · 50/50 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 4 bits | ×1.10 (0.95–1.39) · 7/9 | ×1.27 (1.13–1.42) · 9/9 | ×1.16 (1.08–1.28) · 9/9 | ×2.48 (1.80–2.87) · 9/9 | ×3.30 (2.41–4.13) · 9/9 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 8 bits | ×1.31 (1.14–2.78) · 9/9 | ×1.24 (1.10–1.71) · 9/9 | ×1.17 (1.08–1.27) · 9/9 | ×2.50 (1.79–2.92) · 9/9 | ×3.29 (2.41–4.15) · 9/9 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, context 8192 | – | – | ×1.13 · 1/1 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×1.76 (1.27–2.93) · 51/51 | ×1.60 (0.92–1.99) · 50/51 | ×1.69 (1.24–2.05) · 51/51 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3, context 8192 | – | – | ×1.27 (1.26–1.28) · 2/2 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.07 (0.45–1.23) · 46/54 | ×1.10 (1.03–1.45) · 54/54 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 4 bits | **×0.95** (0.40–1.09) · 3/9 | ×1.20 (0.95–1.26) · 8/9 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 8 bits | ×1.12 (1.07–1.22) · 9/9 | ×1.20 (1.10–1.40) · 9/9 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.11 (1.03–1.59) · 50/50 | ×1.95 (1.32–5.39) · 48/48 | ×2.33 (1.38–7.45) · 47/47 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 4 bits | – | – | ×1.12 (1.08–1.20) · 6/6 | ×2.11 (1.36–5.20) · 7/7 | ×3.15 (1.64–7.66) · 6/6 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 8 bits | – | – | ×1.16 (1.08–1.19) · 9/9 | ×1.88 (1.47–5.22) · 6/6 | ×3.15 (1.53–7.61) · 6/6 |
| [Ollama](../engines/ollama.md) | off, long answers, context 8192 | – | – | ×1.13 · 1/1 | – | – |
| [vLLM](../engines/vllm.md) | off | **×1.00** (0.58–1.23) · 5/10 | ×1.05 (0.99–1.14) · 9/10 | ×1.05 (0.98–1.16) · 9/10 | **×0.98** (0.91–1.10) · 2/10 | **×0.96** (0.90–1.07) · 1/10 |
| [vLLM](../engines/vllm.md) | off, KV 8 bits | ×1.24 (0.70–1.31) · 4/5 | ×1.04 (0.99–1.10) · 4/5 | ×1.05 (0.99–1.13) · 4/5 | ×1.00 (1.00–1.07) · 3/5 | **×0.99** (0.97–1.02) · 1/5 |
| [vLLM](../engines/vllm.md) | off, context 8192 | – | – | ×1.04 (1.02–1.10) · 3/3 | – | – |
| [vLLM](../engines/vllm.md) | dflash ×7 | **×0.98** (0.67–1.13) · 3/6 | ×2.45 (2.33–3.17) · 6/6 | ×1.21 (1.09–1.29) · 6/6 | **×0.81** (0.54–2.12) · 2/8 | **×0.81** (0.67–2.60) · 1/7 |
| [vLLM](../engines/vllm.md) | mtp ×3 | **×0.82** (0.66–0.97) · 0/5 | ×2.13 (1.72–2.57) · 5/5 | ×1.47 (1.35–1.53) · 5/5 | ×1.23 (1.06–1.30) · 5/5 | **×1.00** (0.74–1.21) · 2/5 |
| [vLLM](../engines/vllm.md) | mtp ×3, context 8192 | – | – | ×1.44 (1.35–1.53) · 4/4 | – | – |
| [SGLang](../engines/sglang.md) | off | ×1.11 (0.58–1.24) · 5/7 | ×1.01 (0.99–1.08) · 5/7 | ×1.01 (0.98–1.08) · 4/7 | **×0.99** (0.96–1.79) · 4/9 | **×0.96** (0.93–2.80) · 4/9 |
| [SGLang](../engines/sglang.md) | off, KV 8 bits | ×1.24 (0.71–1.34) · 5/6 | ×1.01 (0.99–1.10) · 3/6 | ×1.01 (0.99–1.09) · 3/6 | ×1.02 (0.99–1.84) · 5/6 | **×1.00** (0.97–2.94) · 3/6 |
| [SGLang](../engines/sglang.md) | off, context 2048 | – | – | **×0.99** (0.98–1.00) · 0/2 | ×1.78 (1.78–1.79) · 2/2 | ×2.79 (2.77–2.81) · 2/2 |
| [SGLang](../engines/sglang.md) | off, context 8192 | – | – | **×0.98** (0.98–0.99) · 0/2 | – | – |
| [SGLang](../engines/sglang.md) | dflash ×7 | ×1.08 (0.67–1.13) · 3/4 | ×1.25 (1.12–1.32) · 4/4 | ×1.27 (1.23–1.32) · 4/4 | **×0.95** (0.87–1.09) · 1/4 | ×1.13 (0.90–1.42) · 3/4 |
| [SGLang](../engines/sglang.md) | mtp ×3 | **×0.71** (0.67–0.75) · 0/2 | ×1.42 (1.41–1.42) · 2/2 | ×1.54 (1.51–1.56) · 2/2 | ×3.17 (1.39–4.96) · 2/2 | ×4.02 (1.22–6.82) · 2/2 |

## [RTX 5090](../gpus/rtx5090.md)

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 23,028 | 7,142 ×3.22 | 9,983 ×2.31 | 36,105 **×0.64** | 34,587 **×0.67** |
| Decode @24K | 201 | 190 ×1.06 | 200 ×1.01 | 176 ×1.14 | 191 ×1.06 |
| C=1 | 218 | 201 ×1.09 | 216 ×1.01 | 189 ×1.16 | 209 ×1.04 |
| C=4 | 815 | 762 ×1.07 | 805 ×1.01 | 740 ×1.10 | 792 ×1.03 |
| C=8 | 1,282 | 1,213 ×1.06 | 1,264 ×1.01 | 1,194 ×1.07 | 1,255 ×1.02 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 22,640 | 7,052 ×3.21 | 9,894 ×2.29 | 32,066 **×0.71** | 30,050 **×0.75** |
| Decode @24K | 393 | 374 ×1.05 | 414 **×0.95** | 153 ×2.57 | 277 ×1.42 |
| C=1 | 424 | 393 ×1.08 | 420 ×1.01 | 278 ×1.52 | 272 ×1.56 |
| C=4 | 1,243 | 1,178 ×1.05 | 1,160 ×1.07 | 1,012 ×1.23 | 897 ×1.39 |
| C=8 | 1,694 | 1,676 ×1.01 | 1,061 ×1.60 | 1,701 **×1.00** | 1,385 ×1.22 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 21,869 | 32,797 **×0.67** | 32,489 **×0.67** |
| Decode @24K | 477 | 151 ×3.17 | 361 ×1.32 |
| C=1 | 494 | 382 ×1.29 | 384 ×1.29 |
| C=4 | 1,062 | 1,337 **×0.79** | 1,165 **×0.91** |
| C=8 | 1,465 | 2,122 **×0.69** | 1,625 **×0.90** |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 13,674 | 4,823 ×2.84 | 13,542 ×1.01 | 12,846 ×1.06 | 12,767 ×1.07 |
| Decode @24K | 209 | 182 ×1.15 | 209 ×1.00 | 189 ×1.11 | 193 ×1.08 |
| C=1 | 229 | 193 ×1.19 | 229 ×1.00 | 204 ×1.12 | 213 ×1.08 |
| C=4 | 789 | 730 ×1.08 | 788 ×1.00 | 753 ×1.05 | 735 ×1.07 |
| C=8 | 1,254 | 1,159 ×1.08 | 1,259 **×1.00** | 1,277 **×0.98** | 1,243 ×1.01 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 14,138 | 12,075 ×1.17 | 12,279 ×1.15 |
| Decode @24K | 220 | 200 ×1.10 | 201 ×1.10 |
| C=1 | 230 | 205 ×1.13 | 212 ×1.09 |
| C=4 | 812 | 758 ×1.07 | 733 ×1.11 |
| C=8 | 1,309 | 1,283 ×1.02 | 1,233 ×1.06 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 13,200 | 12,438 ×1.06 | 12,447 ×1.06 |
| Decode @24K | 460 | 159 ×2.89 | 366 ×1.26 |
| C=1 | 518 | 417 ×1.24 | 392 ×1.32 |
| C=4 | 1,119 | 1,377 **×0.81** | 1,129 **×0.99** |
| C=8 | 1,518 | 1,863 **×0.81** | 1,461 ×1.04 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 13,595 | 3,942 ×3.45 | 13,631 **×1.00** | 12,204 ×1.11 | 9,092 ×1.50 | 11,890 ×1.14 |
| Decode @24K | 230 | 193 ×1.19 | 230 **×1.00** | 198 ×1.16 | 182 ×1.26 | 198 ×1.16 |
| C=1 | 253 | 206 ×1.23 | 253 **×1.00** | 220 ×1.15 | 200 ×1.26 |  |
| C=1 long answers | 253 | 205 ×1.24 | 253 ×1.00 | 217 ×1.16 |  | 216 ×1.17 |
| C=4 | 944 | 773 ×1.22 | 944 **×1.00** | 555 ×1.70 | 333 ×2.83 |  |
| C=4 long answers | 941 | 766 ×1.23 | 942 **×1.00** | 560 ×1.68 |  | 188 ×5.00 |
| C=8 | 1,414 | 1,212 ×1.17 | 1,410 ×1.00 | 671 ×2.11 | 358 ×3.95 |  |
| C=8 long answers | 1,409 | 1,199 ×1.17 | 1,412 **×1.00** | 795 ×1.77 |  |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 14,206 | 12,462 ×1.14 | 9,545 ×1.49 | 12,265 ×1.16 |
| Decode @24K | 242 | 202 ×1.19 | 181 ×1.33 | 201 ×1.20 |
| C=1 | 254 | 215 ×1.18 | 200 ×1.27 |  |
| C=1 long answers | 254 | 214 ×1.19 |  | 213 ×1.19 |
| C=4 | 970 | 558 ×1.74 | 332 ×2.92 |  |
| C=4 long answers | 967 | 552 ×1.75 |  | 185 ×5.22 |
| C=8 | 1,481 | 673 ×2.20 | 357 ×4.15 |  |
| C=8 long answers | 1,472 | 672 ×2.19 |  | 193 ×7.61 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 13,632 | 12,742 ×1.07 | 9,779 ×1.39 | 12,564 ×1.09 |
| Decode @24K | 248 | 201 ×1.23 | 182 ×1.36 | 200 ×1.24 |
| C=1 | 254 | 216 ×1.18 | 200 ×1.28 |  |
| C=1 long answers | 254 | 214 ×1.19 |  | 212 ×1.20 |
| C=4 | 968 | 561 ×1.73 | 337 ×2.87 |  |
| C=4 long answers | 965 | 555 ×1.74 |  | 186 ×5.20 |
| C=8 | 1,480 | 795 ×1.86 | 358 ×4.13 |  |
| C=8 long answers | 1,477 | 593 ×2.49 |  | 193 ×7.66 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 13,464 | 3,913 ×3.44 | 13,498 **×1.00** | 10,505 ×1.28 | 5,469 ×2.46 |
| Decode @24K | 487 | 430 ×1.13 | 486 ×1.00 | 298 ×1.64 | 258 ×1.89 |
| C=1 | 515 | 428 ×1.20 | 515 **×1.00** | 310 ×1.66 | 260 ×1.98 |
| C=4 | 1,542 | 881 ×1.75 | 1,553 **×0.99** | 745 ×2.07 |  |
| C=8 | 2,013 | 1,216 ×1.66 | 2,032 **×0.99** | 823 ×2.45 |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 14,210 | 14,206 ×1.00 | 12,443 ×1.14 | 9,377 ×1.52 | 12,229 ×1.16 |
| Decode @24K | 240 | 241 **×1.00** | 207 ×1.16 | 190 ×1.27 | 206 ×1.17 |
| C=1 | 267 | 267 **×1.00** | 228 ×1.17 | 209 ×1.28 |  |
| C=1 long answers | 266 | 266 **×1.00** | 228 ×1.17 |  | 225 ×1.18 |
| C=4 | 994 | 994 **×1.00** | 590 ×1.68 | 341 ×2.91 |  |
| C=4 long answers | 992 | 992 **×1.00** | 578 ×1.71 |  | 226 ×4.39 |
| C=8 | 1,465 | 1,465 ×1.00 | 838 ×1.75 | 366 ×4.00 |  |
| C=8 long answers | 1,460 | 1,455 ×1.00 | 718 ×2.03 |  | 224 ×6.52 |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 14,078 | 14,057 ×1.00 | 10,767 ×1.31 | 5,596 ×2.52 |
| Decode @24K | 518 | 518 ×1.00 | 331 ×1.57 | 260 ×1.99 |
| C=1 | 541 | 541 ×1.00 | 328 ×1.65 | 264 ×2.05 |
| C=4 | 1,578 | 1,582 **×1.00** | 795 ×1.99 |  |
| C=8 | 2,147 | 2,146 ×1.00 | 844 ×2.54 |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 11,678 | 11,709 **×1.00** | 10,807 ×1.08 | 8,233 ×1.42 | 10,684 ×1.09 |
| Decode @24K | 187 | 187 **×1.00** | 170 ×1.10 | 156 ×1.19 | 169 ×1.11 |
| C=1 | 202 | 202 **×1.00** | 184 ×1.09 | 169 ×1.19 |  |
| C=1 long answers | 202 | 202 **×1.00** | 183 ×1.10 |  | 182 ×1.11 |
| C=4 | 750 | 750 **×1.00** | 486 ×1.54 | 305 ×2.46 |  |
| C=4 long answers | 748 | 749 **×1.00** | 483 ×1.55 |  | 202 ×3.71 |
| C=8 | 1,188 | 1,188 **×1.00** | 691 ×1.72 | 340 ×3.49 |  |
| C=8 long answers | 1,182 | 1,184 **×1.00** | 687 ×1.72 |  | 219 ×5.41 |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 11,558 | 11,611 **×1.00** | 9,472 ×1.22 | 5,109 ×2.26 |
| Decode @24K | 421 | 421 ×1.00 | 289 ×1.46 | 244 ×1.73 |
| C=1 | 427 | 428 **×1.00** | 281 ×1.52 | 244 ×1.75 |
| C=4 | 1,350 | 1,350 ×1.00 | 682 ×1.98 |  |
| C=8 | 1,785 | 1,791 **×1.00** | 711 ×2.51 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 13,704 | 13,822 **×0.99** | 12,857 ×1.07 | 9,489 ×1.44 | 12,663 ×1.08 |
| Decode @24K | 161 | 161 **×1.00** | 145 ×1.11 | 137 ×1.18 | 143 ×1.13 |
| C=1 | 172 | 172 **×1.00** | 155 ×1.12 | 147 ×1.17 |  |
| C=1 long answers | 172 | 172 **×1.00** | 155 ×1.11 |  |  |
| C=4 | 631 | 631 ×1.00 | 490 ×1.29 | 295 ×2.14 |  |
| C=4 long answers | 630 | 630 **×1.00** | 492 ×1.28 |  | 321 ×1.96 |
| C=8 | 985 | 986 **×1.00** | 712 ×1.38 | 342 ×2.88 |  |
| C=8 long answers | 979 | 985 **×0.99** | 576 ×1.70 |  | 354 ×2.77 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 13,571 | 13,651 **×0.99** | 11,095 ×1.22 | 5,713 ×2.38 |
| Decode @24K | 361 | 361 **×1.00** | 271 ×1.33 | 226 ×1.60 |
| C=1 | 356 | 356 **×1.00** | 265 ×1.34 | 225 ×1.58 |
| C=4 | 986 | 984 ×1.00 | 676 ×1.46 |  |
| C=8 | 1,503 | 1,493 ×1.01 | 826 ×1.82 |  |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 12,452 | 12,420 ×1.00 | 10,874 ×1.15 | 9,337 ×1.33 | 10,560 ×1.18 |
| Decode @24K | 263 | 263 **×1.00** | 249 ×1.05 | 219 ×1.20 | 245 ×1.07 |
| C=1 | 297 | 297 ×1.00 | 278 ×1.07 | 246 ×1.21 |  |
| C=1 long answers | 296 | 296 **×1.00** | 274 ×1.08 |  | 273 ×1.08 |
| C=4 | 1,074 | 1,076 **×1.00** | 602 ×1.78 | 357 ×3.01 |  |
| C=4 long answers | 1,071 | 1,072 **×1.00** | 607 ×1.77 |  | 210 ×5.09 |
| C=8 | 1,482 | 1,489 **×1.00** | 770 ×1.92 | 383 ×3.87 |  |
| C=8 long answers | 1,475 | 1,482 **×1.00** | 701 ×2.10 |  | 214 ×6.90 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 12,315 | 12,361 **×1.00** | 9,508 ×1.30 | 5,637 ×2.18 |
| Decode @24K | 510 | 510 **×1.00** | 331 ×1.54 | 260 ×1.96 |
| C=1 | 546 | 547 **×1.00** | 324 ×1.69 | 269 ×2.03 |
| C=4 | 1,365 | 1,341 ×1.02 | 716 ×1.91 |  |
| C=8 | 1,760 | 1,753 ×1.00 | 775 ×2.27 |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 13,392 | 13,444 **×1.00** | 12,129 ×1.10 | 9,099 ×1.47 | 11,994 ×1.12 |
| Decode @24K | 221 | 221 **×1.00** | 195 ×1.13 | 177 ×1.25 | 192 ×1.15 |
| C=1 | 242 | 243 **×1.00** | 212 ×1.14 | 194 ×1.25 |  |
| C=1 long answers | 242 | 242 **×1.00** | 211 ×1.15 |  | 210 ×1.15 |
| C=4 | 903 | 904 **×1.00** | 554 ×1.63 | 330 ×2.74 |  |
| C=4 long answers | 902 | 902 **×1.00** | 547 ×1.65 |  | 167 ×5.39 |
| C=8 | 1,373 | 1,375 **×1.00** | 675 ×2.03 | 355 ×3.87 |  |
| C=8 long answers | 1,368 | 1,367 ×1.00 | 673 ×2.03 |  | 184 ×7.45 |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 13,280 | 13,311 **×1.00** | 10,521 ×1.26 | 5,481 ×2.42 |
| Decode @24K | 475 | 475 **×1.00** | 309 ×1.53 | 255 ×1.86 |
| C=1 | 498 | 498 **×1.00** | 307 ×1.62 | 255 ×1.95 |
| C=4 | 1,443 | 1,444 **×1.00** | 750 ×1.92 |  |
| C=8 | 1,935 | 1,911 ×1.01 | 944 ×2.05 |  |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 10,467 | 3,356 ×3.12 | 4,882 ×2.14 | 17,998 **×0.58** | 17,971 **×0.58** |
| Decode @24K | 110 | 105 ×1.05 | 107 ×1.02 | 109 ×1.01 | 111 **×0.99** |
| C=1 | 120 | 114 ×1.06 | 117 ×1.03 | 119 ×1.01 | 123 **×0.98** |
| C=4 | 445 | 424 ×1.05 | 436 ×1.02 | 462 **×0.96** | 465 **×0.96** |
| C=8 | 700 | 675 ×1.04 | 689 ×1.02 | 738 **×0.95** | 747 **×0.94** |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 11,369 | 16,209 **×0.70** | 16,092 **×0.71** |
| Decode @24K | 116 | 115 ×1.01 | 116 **×1.00** |
| C=1 | 121 | 119 ×1.02 | 123 **×0.99** |
| C=4 | 459 | 460 **×1.00** | 464 **×0.99** |
| C=8 | 733 | 742 **×0.99** | 746 **×0.98** |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 10,315 | 3,306 ×3.12 | 4,844 ×2.13 | 15,665 **×0.66** | 15,365 **×0.67** |
| Decode @24K | 221 | 208 ×1.06 | 226 **×0.98** | 105 ×2.10 | 156 ×1.41 |
| C=1 | 233 | 221 ×1.05 | 228 ×1.02 | 158 ×1.47 | 154 ×1.51 |
| C=4 | 736 | 646 ×1.14 | 731 ×1.01 | 580 ×1.27 | 148 ×4.96 |
| C=8 | 1,012 | 928 ×1.09 | 756 ×1.34 | 905 ×1.12 | 148 ×6.82 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 233 | 157 ×1.48 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 6,856 | 2,325 ×2.95 | 6,863 **×1.00** | 5,570 ×1.23 | 5,536 ×1.24 |
| Decode @24K | 113 | 104 ×1.09 | 113 ×1.00 | 108 ×1.04 | 109 ×1.03 |
| C=1 | 125 | 112 ×1.11 | 125 ×1.00 | 119 ×1.05 | 121 ×1.03 |
| C=4 | 437 | 418 ×1.04 | 437 **×1.00** | 446 **×0.98** | 439 **×0.99** |
| C=8 | 696 | 667 ×1.04 | 698 **×1.00** | 727 **×0.96** | 728 **×0.96** |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 7,144 | 5,448 ×1.31 | 5,334 ×1.34 |
| Decode @24K | 119 | 114 ×1.04 | 115 ×1.04 |
| C=1 | 125 | 119 ×1.05 | 121 ×1.03 |
| C=4 | 449 | 449 ×1.00 | 437 ×1.03 |
| C=8 | 724 | 733 **×0.99** | 731 **×0.99** |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 6,647 | 1,710 ×3.89 | 6,666 **×1.00** | 6,141 ×1.08 | 5,146 ×1.29 | 6,131 ×1.08 |
| Decode @24K | 128 | 116 ×1.10 | 128 **×1.00** | 117 ×1.10 | 113 ×1.13 | 116 ×1.10 |
| C=1 | 143 | 126 ×1.13 | 143 ×1.00 | 130 ×1.10 | 125 ×1.14 |  |
| C=1 long answers | 143 | 126 ×1.13 | 143 **×1.00** | 130 ×1.10 |  | 129 ×1.11 |
| C=4 | 512 | 462 ×1.11 | 512 **×1.00** | 374 ×1.37 | 227 ×2.25 |  |
| C=4 long answers | 511 | 456 ×1.12 | 511 **×1.00** | 382 ×1.34 |  | 159 ×3.21 |
| C=8 | 780 | 712 ×1.10 | 780 **×1.00** | 532 ×1.46 | 247 ×3.16 |  |
| C=8 long answers | 778 | 700 ×1.11 | 780 **×1.00** | 551 ×1.41 |  | 177 ×4.40 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,941 | 6,208 ×1.12 | 5,303 ×1.31 | 6,184 ×1.12 |
| Decode @24K | 136 | 117 ×1.16 | 113 ×1.21 | 116 ×1.17 |
| C=1 | 144 | 129 ×1.12 | 125 ×1.15 |  |
| C=1 long answers | 144 | 128 ×1.12 |  | 127 ×1.13 |
| C=4 | 529 | 380 ×1.39 | 227 ×2.33 |  |
| C=4 long answers | 528 | 382 ×1.38 |  |  |
| C=8 | 820 | 560 ×1.46 | 249 ×3.29 |  |
| C=8 long answers | 817 | 458 ×1.78 |  | 178 ×4.59 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,616 | 6,252 ×1.06 | 5,372 ×1.23 | 6,252 ×1.06 |
| Decode @24K | 140 | 116 ×1.20 | 113 ×1.23 | 116 ×1.20 |
| C=1 | 144 | 129 ×1.12 | 125 ×1.16 |  |
| C=1 long answers | 144 | 128 ×1.12 |  | 127 ×1.13 |
| C=4 | 529 | 378 ×1.40 | 227 ×2.33 |  |
| C=4 long answers | 528 | 379 ×1.39 |  | 158 ×3.35 |
| C=8 | 818 | 444 ×1.84 | 248 ×3.30 |  |
| C=8 long answers | 818 | 527 ×1.55 |  | 162 ×5.05 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 6,607 | 1,704 ×3.88 | 6,611 **×1.00** | 5,540 ×1.19 | 3,588 ×1.84 |
| Decode @24K | 280 | 258 ×1.09 | 280 **×1.00** | 183 ×1.53 | 160 ×1.75 |
| C=1 | 289 | 263 ×1.10 | 289 **×1.00** | 199 ×1.45 | 165 ×1.76 |
| C=4 | 862 | 465 ×1.85 | 861 ×1.00 | 529 ×1.63 |  |
| C=8 | 1,195 | 658 ×1.82 | 1,188 ×1.01 | 624 ×1.91 |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 6,906 | 6,899 ×1.00 | 6,382 ×1.08 | 5,352 ×1.29 | 6,321 ×1.09 |
| Decode @24K | 133 | 133 ×1.00 | 123 ×1.08 | 119 ×1.12 | 121 ×1.10 |
| C=1 | 150 | 150 **×1.00** | 138 ×1.09 | 132 ×1.13 |  |
| C=1 long answers | 150 | 150 **×1.00** | 137 ×1.09 |  | 136 ×1.10 |
| C=4 | 532 | 532 **×1.00** | 404 ×1.32 | 238 ×2.23 |  |
| C=4 long answers | 530 | 531 **×1.00** | 401 ×1.32 |  | 196 ×2.71 |
| C=8 | 808 | 807 ×1.00 | 487 ×1.66 | 257 ×3.15 |  |
| C=8 long answers | 805 | 803 ×1.00 | 488 ×1.65 |  | 199 ×4.04 |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,844 | 6,845 **×1.00** | 5,747 ×1.19 | 3,670 ×1.86 |
| Decode @24K | 286 | 286 ×1.00 | 213 ×1.34 | 171 ×1.68 |
| C=1 | 303 | 303 **×1.00** | 210 ×1.44 | 169 ×1.79 |
| C=4 | 906 | 906 **×1.00** | 558 ×1.62 |  |
| C=8 | 1,264 | 1,260 ×1.00 | 617 ×2.05 |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,785 | 5,784 ×1.00 | 5,418 ×1.07 | 4,554 ×1.27 | 5,408 ×1.07 |
| Decode @24K | 101 | 101 ×1.00 | 96.5 ×1.05 | 93.0 ×1.09 | 95.7 ×1.06 |
| C=1 | 111 | 111 ×1.00 | 105 ×1.05 | 101 ×1.10 |  |
| C=1 long answers | 110 | 110 **×1.00** | 105 ×1.05 |  | 104 ×1.06 |
| C=4 | 395 | 395 **×1.00** | 312 ×1.26 | 201 ×1.96 |  |
| C=4 long answers | 394 | 394 **×1.00** | 311 ×1.27 |  | 170 ×2.31 |
| C=8 | 613 | 614 **×1.00** | 460 ×1.33 | 232 ×2.64 |  |
| C=8 long answers | 612 | 612 ×1.00 | 331 ×1.85 |  | 195 ×3.14 |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,752 | 5,744 ×1.00 | 4,925 ×1.17 | 3,270 ×1.76 |
| Decode @24K | 224 | 224 ×1.00 | 180 ×1.25 | 154 ×1.45 |
| C=1 | 234 | 234 **×1.00** | 177 ×1.33 | 155 ×1.52 |
| C=4 | 731 | 730 ×1.00 | 490 ×1.49 |  |
| C=8 | 1,028 | 1,018 ×1.01 | 574 ×1.79 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 7,036 | 7,033 ×1.00 | 6,737 ×1.04 | 5,440 ×1.29 | 6,697 ×1.05 |
| Decode @24K | 86.8 | 86.8 ×1.00 | 81.2 ×1.07 | 79.3 ×1.09 | 80.3 ×1.08 |
| C=1 | 93.3 | 93.3 **×1.00** | 87.8 ×1.06 | 85.1 ×1.10 |  |
| C=1 long answers | 93.2 | 93.3 **×1.00** | 87.4 ×1.07 |  | 86.4 ×1.08 |
| C=4 | 339 | 339 **×1.00** | 297 ×1.14 | 171 ×1.98 |  |
| C=4 long answers | 338 | 338 **×1.00** | 294 ×1.15 |  |  |
| C=8 | 526 | 527 **×1.00** | 353 ×1.49 | 195 ×2.70 |  |
| C=8 long answers | 526 | 525 ×1.00 | 353 ×1.49 |  | 255 ×2.06 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,978 | 6,977 ×1.00 | 6,085 ×1.15 | 3,814 ×1.83 |
| Decode @24K | 196 | 196 ×1.00 | 161 ×1.21 | 145 ×1.35 |
| C=1 | 196 | 196 ×1.00 | 155 ×1.27 | 141 ×1.39 |
| C=4 | 605 | 607 **×1.00** | 450 ×1.34 |  |
| C=8 | 892 | 914 **×0.98** | 582 ×1.53 |  |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 6,043 | 6,054 **×1.00** | 5,490 ×1.10 | 5,368 ×1.13 | 5,460 ×1.11 |
| Decode @24K | 162 | 162 **×1.00** | 148 ×1.09 | 142 ×1.14 | 146 ×1.11 |
| C=1 | 187 | 187 ×1.00 | 170 ×1.10 | 161 ×1.17 |  |
| C=1 long answers | 187 | 187 **×1.00** | 168 ×1.11 |  | 168 ×1.11 |
| C=4 | 590 | 590 **×1.00** | 409 ×1.44 | 252 ×2.35 |  |
| C=4 long answers | 588 | 588 **×1.00** | 413 ×1.42 |  | 181 ×3.25 |
| C=8 | 819 | 822 **×1.00** | 480 ×1.71 | 277 ×2.96 |  |
| C=8 long answers | 818 | 818 **×1.00** | 533 ×1.54 |  | 182 ×4.50 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,952 | 5,984 **×0.99** | 4,951 ×1.20 | 3,728 ×1.60 |
| Decode @24K | 293 | 293 **×1.00** | 215 ×1.36 | 174 ×1.68 |
| C=1 | 325 | 326 **×1.00** | 208 ×1.56 | 176 ×1.84 |
| C=4 | 750 | 752 **×1.00** | 516 ×1.45 |  |
| C=8 | 1,056 | 1,050 ×1.01 | 471 ×2.24 |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 6,524 | 6,531 **×1.00** | 6,180 ×1.06 | 5,153 ×1.27 | 6,158 ×1.06 |
| Decode @24K | 123 | 123 ×1.00 | 113 ×1.09 | 109 ×1.12 | 112 ×1.10 |
| C=1 | 137 | 137 ×1.00 | 125 ×1.09 | 120 ×1.14 |  |
| C=1 long answers | 137 | 137 **×1.00** | 125 ×1.10 |  | 124 ×1.10 |
| C=4 | 485 | 485 **×1.00** | 370 ×1.31 | 224 ×2.17 |  |
| C=4 long answers | 484 | 484 **×1.00** | 373 ×1.30 |  | 143 ×3.38 |
| C=8 | 748 | 749 **×1.00** | 540 ×1.38 | 249 ×3.00 |  |
| C=8 long answers | 745 | 744 ×1.00 | 450 ×1.65 |  | 150 ×4.96 |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,477 | 6,472 ×1.00 | 5,587 ×1.16 | 3,585 ×1.81 |
| Decode @24K | 266 | 266 ×1.00 | 204 ×1.30 | 164 ×1.62 |
| C=1 | 276 | 276 ×1.00 | 201 ×1.37 | 163 ×1.69 |
| C=4 | 798 | 802 **×0.99** | 504 ×1.58 |  |
| C=8 | 1,138 | 1,138 ×1.00 | 597 ×1.91 |  |

## [RTX 4090](../gpus/rtx4090.md)

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 8,369 | 3,913 ×2.14 | 8,373 **×1.00** | 9,376 **×0.89** |
| Decode @24K | 124 | 113 ×1.10 | 125 **×1.00** | 114 ×1.09 |
| C=1 | 137 | 120 ×1.14 | 137 **×1.00** | 125 ×1.09 |
| C=4 | 447 | 437 ×1.02 | 447 **×1.00** | 469 **×0.95** |
| C=8 | 700 | 690 ×1.01 | 696 ×1.00 | 747 **×0.94** |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 137 | 125 ×1.10 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 8,300 | 3,857 ×2.15 | 8,286 ×1.00 | 8,973 **×0.92** |
| Decode @24K | 236 | 226 ×1.05 | 235 ×1.00 | 111 ×2.13 |
| C=1 | 243 | 237 ×1.03 | 242 ×1.01 | 174 ×1.40 |
| C=4 | 715 | 794 **×0.90** | 712 ×1.00 | 613 ×1.17 |
| C=8 | 833 | 1,159 **×0.72** | 820 ×1.01 | 944 **×0.88** |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 244 | 174 ×1.40 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| Prefill 24K | 8,150 | 9,104 **×0.90** |
| Decode @24K | 288 | 123 ×2.33 |
| C=1 | 288 | 243 ×1.19 |
| C=4 | 529 | 806 **×0.66** |
| C=8 | 851 | 1,118 **×0.76** |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 10,671 | 3,885 ×2.75 | 10,696 **×1.00** | 9,394 ×1.14 | 9,617 ×1.11 |
| Decode @24K | 126 | 113 ×1.11 | 126 ×1.00 | 119 ×1.05 | 124 ×1.01 |
| C=1 | 138 | 121 ×1.14 | 138 ×1.00 | 131 ×1.06 | 137 ×1.01 |
| C=4 | 464 | 437 ×1.06 | 464 ×1.00 | 479 **×0.97** | 479 **×0.97** |
| C=8 | 722 | 681 ×1.06 | 723 **×1.00** | 776 **×0.93** | 780 **×0.93** |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 11,084 | 8,967 ×1.24 | 9,323 ×1.19 |
| Decode @24K | 133 | 126 ×1.05 | 130 ×1.02 |
| C=1 | 139 | 132 ×1.06 | 137 ×1.02 |
| C=4 | 481 | 482 **×1.00** | 478 ×1.01 |
| C=8 | 755 | 780 **×0.97** | 780 **×0.97** |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 10,324 | 9,131 ×1.13 | 9,368 ×1.10 |
| Decode @24K | 284 | 121 ×2.35 | 230 ×1.24 |
| C=1 | 313 | 257 ×1.22 | 248 ×1.26 |
| C=4 | 788 | 813 **×0.97** | 724 ×1.09 |
| C=8 | 1,142 | 1,215 **×0.94** | 803 ×1.42 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 11,400 | 3,283 ×3.47 | 11,421 **×1.00** | 9,626 ×1.18 | 7,154 ×1.59 | 9,528 ×1.20 |
| Decode @24K | 146 | 127 ×1.15 | 146 **×1.00** | 126 ×1.15 | 121 ×1.20 | 126 ×1.16 |
| C=1 | 163 | 137 ×1.19 | 163 ×1.00 | 140 ×1.17 | 135 ×1.21 |  |
| C=1 long answers | 163 | 137 ×1.19 | 163 ×1.00 | 140 ×1.16 |  | 139 ×1.17 |
| C=4 | 563 | 494 ×1.14 | 563 **×1.00** | 385 ×1.46 | 257 ×2.19 |  |
| C=4 long answers | 562 | 490 ×1.15 | 562 **×1.00** | 388 ×1.45 |  | 177 ×3.19 |
| C=8 | 854 | 774 ×1.10 | 851 ×1.00 | 439 ×1.95 | 286 ×2.98 |  |
| C=8 long answers | 851 | 764 ×1.11 | 849 ×1.00 | 530 ×1.61 |  | 194 ×4.38 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 11,911 | 9,888 ×1.20 | 7,462 ×1.60 | 9,777 ×1.22 |
| Decode @24K | 155 | 130 ×1.19 | 125 ×1.24 | 129 ×1.20 |
| C=1 | 164 | 138 ×1.19 | 134 ×1.23 |  |
| C=1 long answers | 164 | 138 ×1.19 |  | 137 ×1.19 |
| C=4 | 585 | 387 ×1.51 | 261 ×2.25 |  |
| C=4 long answers | 584 | 388 ×1.51 |  |  |
| C=8 | 901 | 440 ×2.05 | 285 ×3.16 |  |
| C=8 long answers | 900 | 439 ×2.05 |  |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 10,275 | 10,090 ×1.02 | 7,663 ×1.34 | 9,991 ×1.03 |
| Decode @24K | 159 | 130 ×1.22 | 125 ×1.27 | 129 ×1.23 |
| C=1 | 164 | 138 ×1.19 | 134 ×1.23 |  |
| C=1 long answers | 164 | 137 ×1.19 |  | 137 ×1.19 |
| C=4 | 584 | 387 ×1.51 | 256 ×2.28 |  |
| C=4 long answers | 584 | 386 ×1.51 |  | 172 ×3.39 |
| C=8 | 901 | 440 ×2.05 | 285 ×3.16 |  |
| C=8 long answers | 896 | 380 ×2.36 |  |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 11,252 | 3,261 ×3.45 | 11,236 ×1.00 | 8,262 ×1.36 | 3,921 ×2.87 |
| Decode @24K | 308 | 285 ×1.08 | 308 **×1.00** | 193 ×1.60 | 181 ×1.70 |
| C=1 | 329 | 285 ×1.15 | 329 **×1.00** | 212 ×1.55 | 184 ×1.79 |
| C=4 | 977 | 725 ×1.35 | 971 ×1.01 | 523 ×1.87 |  |
| C=8 | 1,358 | 1,021 ×1.33 | 1,350 ×1.01 | 661 ×2.05 |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 11,690 | 11,704 **×1.00** | 9,767 ×1.20 | 7,275 ×1.61 | 9,634 ×1.21 |
| Decode @24K | 153 | 153 **×1.00** | 131 ×1.16 | 126 ×1.21 | 132 ×1.16 |
| C=1 | 172 | 172 **×1.00** | 146 ×1.18 | 141 ×1.23 |  |
| C=1 long answers | 172 | 172 **×1.00** | 146 ×1.18 |  | 145 ×1.19 |
| C=4 | 595 | 595 **×1.00** | 403 ×1.47 | 267 ×2.23 |  |
| C=4 long answers | 594 | 594 **×1.00** | 403 ×1.47 |  | 212 ×2.80 |
| C=8 | 907 | 911 **×0.99** | 458 ×1.98 | 294 ×3.09 |  |
| C=8 long answers | 907 | 909 **×1.00** | 547 ×1.66 |  | 232 ×3.91 |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 11,564 | 11,582 **×1.00** | 8,355 ×1.38 | 3,949 ×2.93 |
| Decode @24K | 329 | 330 **×1.00** | 219 ×1.50 | 185 ×1.78 |
| C=1 | 340 | 341 **×1.00** | 216 ×1.57 | 193 ×1.76 |
| C=4 | 1,034 | 1,053 **×0.98** | 526 ×1.97 |  |
| C=8 | 1,522 | 1,517 ×1.00 | 659 ×2.31 |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 10,212 | 10,237 **×1.00** | 9,170 ×1.11 | 6,748 ×1.51 | 9,042 ×1.13 |
| Decode @24K | 118 | 118 **×1.00** | 105 ×1.12 | 102 ×1.17 | 105 ×1.13 |
| C=1 | 129 | 129 **×1.00** | 115 ×1.13 | 110 ×1.17 |  |
| C=1 long answers | 129 | 129 **×1.00** | 114 ×1.13 |  | 113 ×1.14 |
| C=4 | 455 | 455 **×1.00** | 332 ×1.37 | 228 ×1.99 |  |
| C=4 long answers | 454 | 454 **×1.00** | 333 ×1.37 |  | 190 ×2.39 |
| C=8 | 656 | 655 ×1.00 | 464 ×1.41 | 261 ×2.51 |  |
| C=8 long answers | 653 | 654 **×1.00** | 385 ×1.70 |  | 206 ×3.17 |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 10,113 | 10,143 **×1.00** | 7,908 ×1.28 | 3,765 ×2.69 |
| Decode @24K | 260 | 260 **×1.00** | 191 ×1.36 | 171 ×1.52 |
| C=1 | 267 | 267 **×1.00** | 190 ×1.41 | 171 ×1.56 |
| C=4 | 807 | 803 ×1.00 | 489 ×1.65 |  |
| C=8 | 1,076 | 1,076 ×1.00 | 621 ×1.73 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 11,252 | 11,280 **×1.00** | 10,209 ×1.10 | 7,499 ×1.50 | 10,076 ×1.12 |
| Decode @24K | 97.3 | 97.4 **×1.00** | 87.8 ×1.11 | 85.7 ×1.14 | 87.3 ×1.11 |
| C=1 | 105 | 105 **×1.00** | 93.8 ×1.12 | 92.0 ×1.14 |  |
| C=1 long answers | 105 | 105 **×1.00** | 93.9 ×1.11 |  | 93.2 ×1.12 |
| C=4 | 375 | 375 **×1.00** | 304 ×1.23 | 210 ×1.78 |  |
| C=4 long answers | 375 | 375 **×1.00** | 304 ×1.23 |  | 229 ×1.64 |
| C=8 | 581 | 581 **×1.00** | 428 ×1.36 | 252 ×2.31 |  |
| C=8 long answers | 580 | 581 **×1.00** | 427 ×1.36 |  |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 11,109 | 11,153 **×1.00** | 8,686 ×1.28 | 4,053 ×2.74 |
| Decode @24K | 217 | 217 **×1.00** | 172 ×1.26 | 151 ×1.44 |
| C=1 | 219 | 219 **×1.00** | 164 ×1.33 | 149 ×1.47 |
| C=4 | 521 | 522 **×1.00** | 418 ×1.25 |  |
| C=8 | 858 | 845 ×1.02 | 435 ×1.97 |  |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 10,692 | 10,713 **×1.00** | 8,835 ×1.21 | 7,285 ×1.47 | 8,705 ×1.23 |
| Decode @24K | 190 | 190 ×1.00 | 161 ×1.18 | 152 ×1.25 | 159 ×1.19 |
| C=1 | 220 | 220 ×1.00 | 183 ×1.21 | 174 ×1.27 |  |
| C=1 long answers | 220 | 220 **×1.00** | 182 ×1.21 |  | 182 ×1.21 |
| C=4 | 746 | 746 **×1.00** | 458 ×1.63 | 287 ×2.60 |  |
| C=4 long answers | 745 | 746 **×1.00** | 457 ×1.63 |  | 207 ×3.59 |
| C=8 | 1,060 | 1,057 ×1.00 | 582 ×1.82 | 317 ×3.34 |  |
| C=8 long answers | 1,056 | 1,061 **×1.00** | 501 ×2.11 |  | 219 ×4.82 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 10,557 | 10,596 **×1.00** | 7,672 ×1.38 | 3,971 ×2.66 |
| Decode @24K | 361 | 362 **×1.00** | 228 ×1.58 | 198 ×1.82 |
| C=1 | 401 | 401 ×1.00 | 232 ×1.73 | 201 ×2.00 |
| C=4 | 902 | 911 **×0.99** | 515 ×1.75 |  |
| C=8 | 1,229 | 1,232 **×1.00** | 495 ×2.48 |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 11,220 | 11,235 **×1.00** | 9,636 ×1.16 | 7,205 ×1.56 | 9,513 ×1.18 |
| Decode @24K | 139 | 139 **×1.00** | 123 ×1.14 | 117 ×1.19 | 121 ×1.15 |
| C=1 | 155 | 155 **×1.00** | 135 ×1.15 | 130 ×1.19 |  |
| C=1 long answers | 155 | 155 **×1.00** | 134 ×1.15 |  | 133 ×1.16 |
| C=4 | 536 | 537 **×1.00** | 378 ×1.42 | 252 ×2.13 |  |
| C=4 long answers | 536 | 536 **×1.00** | 377 ×1.42 |  | 158 ×3.38 |
| C=8 | 813 | 810 ×1.00 | 431 ×1.89 | 283 ×2.87 |  |
| C=8 long answers | 811 | 811 **×1.00** | 430 ×1.88 |  | 163 ×4.98 |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 11,087 | 11,114 **×1.00** | 8,255 ×1.34 | 3,927 ×2.82 |
| Decode @24K | 295 | 295 ×1.00 | 208 ×1.42 | 179 ×1.65 |
| C=1 | 309 | 309 **×1.00** | 205 ×1.50 | 183 ×1.69 |
| C=4 | 926 | 926 **×1.00** | 524 ×1.76 |  |
| C=8 | 1,306 | 1,297 ×1.01 | 562 ×2.32 |  |

## [RTX 4070 Ti](../gpus/rtx4070ti.md)

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,295 | 2,139 ×2.01 | 4,301 **×1.00** |
| Decode @24K | 66.7 | 60.4 ×1.11 | 66.8 **×1.00** |
| C=1 | 73.9 | 66.0 ×1.12 | 74.0 **×1.00** |
| C=4 | 252 | 245 ×1.03 | 238 ×1.06 |
| C=8 | 399 | 386 ×1.03 | 380 ×1.05 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,267 | 2,106 ×2.03 | 4,267 ×1.00 |
| Decode @24K | 130 | 123 ×1.06 | 123 ×1.06 |
| C=1 | 136 | 133 ×1.02 | 129 ×1.06 |
| C=4 | 396 | 429 **×0.92** | 399 **×0.99** |
| C=8 | 528 | 626 **×0.84** | 527 ×1.00 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,590 | 2,004 ×2.79 | 5,593 **×1.00** |  |
| Decode @24K | 65.8 | 60.9 ×1.08 | 65.9 **×1.00** |  |
| C=1 | 72.9 | 66.7 ×1.09 | 72.9 ×1.00 |  |
| C=4 | 252 | 244 ×1.03 | 252 **×1.00** | 142 ×1.78 |
| C=8 | 397 | 380 ×1.04 | 398 **×1.00** | 142 ×2.80 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [SGLang](../engines/sglang.md) |
|---|---:|---:|
| C=1 (context 8192) | 72.8 | 74.0 **×0.98** |
| C=1 (context 2048) | 72.8 | 73.0 **×1.00** |
| C=4 (context 2048) | 252 | 142 ×1.78 |
| C=8 (context 2048) | 397 | 141 ×2.81 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 8 bits

| Measurement | NInferno | [SGLang](../engines/sglang.md) |
|---|---:|---:|
| Prefill 24K | 5,808 | 4,429 ×1.31 |
| Decode @24K | 69.7 | 69.8 **×1.00** |
| C=1 | 73.4 | 74.0 **×0.99** |
| C=4 | 260 | 141 ×1.84 |
| C=8 | 415 | 141 ×2.94 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 5,495 | 1,603 ×3.43 | 5,506 **×1.00** | 4,935 ×1.11 | 4,177 ×1.32 | 4,920 ×1.12 |
| Decode @24K | 75.8 | 68.4 ×1.11 | 75.8 **×1.00** | 70.9 ×1.07 | 64.0 ×1.18 | 70.7 ×1.07 |
| C=1 | 85.3 | 75.7 ×1.13 | 85.3 **×1.00** | 79.6 ×1.07 | 75.4 ×1.13 |  |
| C=1 long answers | 85.3 | 75.5 ×1.13 | 85.3 **×1.00** | 78.2 ×1.09 |  | 78.8 ×1.08 |
| C=4 | 302 | 271 ×1.11 | 302 ×1.00 | 243 ×1.25 | 179 ×1.69 |  |
| C=4 long answers | 302 | 269 ×1.12 | 302 ×1.00 | 244 ×1.24 |  | 152 ×1.98 |
| C=8 | 457 | 422 ×1.08 | 456 ×1.00 | 352 ×1.30 | 201 ×2.28 |  |
| C=8 long answers | 456 | 415 ×1.10 | 456 **×1.00** | 291 ×1.57 |  |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,717 | 5,011 ×1.14 | 4,302 ×1.33 | 4,963 ×1.15 |
| Decode @24K | 80.9 | 73.3 ×1.10 | 72.4 ×1.12 | 72.6 ×1.12 |
| C=1 | 86.2 | 79.1 ×1.09 | 78.2 ×1.10 |  |
| C=1 long answers | 86.1 | 78.9 ×1.09 |  | 78.5 ×1.10 |
| C=4 | 314 | 243 ×1.29 | 175 ×1.79 |  |
| C=4 long answers | 313 | 244 ×1.29 |  | 149 ×2.10 |
| C=8 | 484 | 291 ×1.66 | 201 ×2.41 |  |
| C=8 long answers | 484 | 359 ×1.35 |  |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,855 | 5,060 **×0.96** | 4,352 ×1.12 | 5,017 **×0.97** |
| Decode @24K | 83.3 | 73.3 ×1.14 | 72.8 ×1.14 | 72.9 ×1.14 |
| C=1 | 86.1 | 78.8 ×1.09 | 78.1 ×1.10 |  |
| C=1 long answers | 86.1 | 78.7 ×1.09 |  | 78.5 ×1.10 |
| C=4 | 313 | 243 ×1.29 | 174 ×1.80 |  |
| C=4 long answers | 313 | 243 ×1.29 |  | 149 ×2.11 |
| C=8 | 484 | 248 ×1.95 | 201 ×2.41 |  |
| C=8 long answers | 482 | 358 ×1.35 |  |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,436 | 1,595 ×3.41 | 5,448 **×1.00** | 4,514 ×1.20 | 2,943 ×1.85 |
| Decode @24K | 168 | 153 ×1.09 | 168 **×1.00** | 113 ×1.48 | 120 ×1.40 |
| C=1 | 174 | 157 ×1.10 | 174 **×1.00** | 128 ×1.36 | 113 ×1.53 |
| C=4 | 521 | 377 ×1.38 | 521 ×1.00 | 352 ×1.48 |  |
| C=8 | 794 | 561 ×1.41 | 791 ×1.00 | 392 ×2.03 |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,645 | 5,649 **×1.00** | 5,034 ×1.12 | 4,303 ×1.31 | 4,980 ×1.13 |
| Decode @24K | 79.5 | 79.5 ×1.00 | 73.9 ×1.08 | 73.2 ×1.09 | 73.7 ×1.08 |
| C=1 | 90.0 | 90.0 ×1.00 | 83.2 ×1.08 | 82.5 ×1.09 |  |
| C=1 long answers | 90.0 | 90.0 ×1.00 | 83.2 ×1.08 |  | 82.6 ×1.09 |
| C=4 | 322 | 322 ×1.00 | 255 ×1.27 | 184 ×1.75 |  |
| C=4 long answers | 322 | 322 **×1.00** | 254 ×1.27 |  | 173 ×1.86 |
| C=8 | 482 | 482 **×1.00** | 307 ×1.57 | 210 ×2.30 |  |
| C=8 long answers | 480 | 481 **×1.00** | 305 ×1.57 |  | 175 ×2.74 |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,587 | 5,581 ×1.00 | 4,586 ×1.22 | 3,006 ×1.86 |
| Decode @24K | 176 | 176 ×1.00 | 133 ×1.33 | 121 ×1.45 |
| C=1 | 185 | 185 **×1.00** | 131 ×1.41 | 123 ×1.51 |
| C=4 | 539 | 538 ×1.00 | 364 ×1.48 |  |
| C=8 | 815 | 812 ×1.00 | 427 ×1.91 |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,997 | 4,997 **×1.00** | 4,763 ×1.05 | 3,961 ×1.26 | 4,726 ×1.06 |
| Decode @24K | 61.0 | 61.0 ×1.00 | 58.0 ×1.05 | 57.4 ×1.06 | 57.7 ×1.06 |
| C=1 | 66.9 | 66.9 ×1.00 | 63.5 ×1.05 | 62.8 ×1.07 |  |
| C=1 long answers | 66.9 | 66.9 ×1.00 | 63.4 ×1.05 |  | 63.1 ×1.06 |
| C=4 | 237 | 237 ×1.00 | 202 ×1.17 | 148 ×1.61 |  |
| C=4 long answers | 237 | 237 **×1.00** | 202 ×1.18 |  | 147 ×1.61 |
| C=8 | 370 | 370 ×1.00 | 245 ×1.51 | 179 ×2.07 |  |
| C=8 long answers | 370 | 370 ×1.00 | 244 ×1.52 |  | 193 ×1.91 |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,949 | 4,949 ×1.00 | 4,340 ×1.14 | 2,818 ×1.76 |
| Decode @24K | 135 | 135 ×1.00 | 113 ×1.19 | 107 ×1.26 |
| C=1 | 141 | 141 **×1.00** | 110 ×1.28 | 107 ×1.31 |
| C=4 | 450 | 448 ×1.00 | 318 ×1.42 |  |
| C=8 | 669 | 671 **×1.00** | 409 ×1.64 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,946 | 5,938 ×1.00 | 5,346 ×1.11 | 4,490 ×1.32 | 5,301 ×1.12 |
| Decode @24K | 50.1 | 50.1 ×1.00 | 47.5 ×1.06 | 47.2 ×1.06 | 47.3 ×1.06 |
| C=1 | 54.0 | 54.0 ×1.00 | 51.1 ×1.06 | 50.9 ×1.06 |  |
| C=1 long answers | 54.0 | 54.0 ×1.00 | 51.1 ×1.06 |  | 50.9 ×1.06 |
| C=4 | 197 | 197 ×1.00 | 177 ×1.11 | 110 ×1.79 |  |
| C=4 long answers | 197 | 197 ×1.00 | 177 ×1.12 |  |  |
| C=8 | 319 | 320 **×1.00** | 267 ×1.20 |  |  |
| C=8 long answers | 318 | 320 **×1.00** | 266 ×1.20 |  | 176 ×1.81 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 114 | 93.8 ×1.21 | 88.7 ×1.28 |
| C=8 (context 2048) | 493 | 363 ×1.36 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 5,882 | 5,876 ×1.00 | 4,866 ×1.21 |
| Decode @24K | 119 | 119 ×1.00 | 96.1 ×1.24 |
| C=1 | 114 | 114 ×1.00 | 93.9 ×1.21 |
| C=4 | 322 | 322 ×1.00 | 282 ×1.14 |
| C=8 | 492 | 490 ×1.00 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 490 | 308 ×1.59 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,198 | 5,198 **×1.00** | 4,507 ×1.15 | 4,323 ×1.20 | 4,482 ×1.16 |
| Decode @24K | 100 | 100 **×1.00** | 94.5 ×1.06 | 92.4 ×1.08 | 93.4 ×1.07 |
| C=1 | 118 | 118 **×1.00** | 110 ×1.07 | 108 ×1.09 |  |
| C=1 long answers | 118 | 118 ×1.00 | 110 ×1.07 |  | 109 ×1.08 |
| C=4 | 411 | 411 **×1.00** | 306 ×1.34 | 207 ×1.99 |  |
| C=4 long answers | 410 | 410 **×1.00** | 306 ×1.34 |  | 185 ×2.21 |
| C=8 | 572 | 572 **×1.00** | 305 ×1.87 | 233 ×2.45 |  |
| C=8 long answers | 572 | 572 ×1.00 | 409 ×1.40 |  | 193 ×2.96 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,147 | 5,144 ×1.00 | 4,101 ×1.25 | 3,054 ×1.69 |
| Decode @24K | 204 | 203 ×1.00 | 149 ×1.36 | 132 ×1.54 |
| C=1 | 223 | 223 ×1.00 | 150 ×1.49 | 135 ×1.66 |
| C=4 | 551 | 551 **×1.00** | 346 ×1.59 |  |
| C=8 | 734 | 739 **×0.99** | 404 ×1.82 |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,507 | 5,505 ×1.00 | 4,984 ×1.10 | 4,240 ×1.30 | 4,945 ×1.11 |
| Decode @24K | 72.5 | 72.5 ×1.00 | 68.2 ×1.06 | 67.5 ×1.07 | 67.8 ×1.07 |
| C=1 | 81.2 | 81.2 ×1.00 | 76.0 ×1.07 | 75.1 ×1.08 |  |
| C=1 long answers | 81.1 | 81.1 ×1.00 | 76.0 ×1.07 |  | 75.4 ×1.08 |
| C=4 | 287 | 287 ×1.00 | 237 ×1.21 | 171 ×1.68 |  |
| C=4 long answers | 287 | 286 ×1.00 | 235 ×1.22 |  | 137 ×2.09 |
| C=8 | 436 | 437 **×1.00** | 347 ×1.25 | 200 ×2.18 |  |
| C=8 long answers | 436 | 436 **×1.00** | 345 ×1.27 |  | 150 ×2.92 |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,443 | 5,441 ×1.00 | 4,537 ×1.20 | 2,984 ×1.82 |
| Decode @24K | 156 | 156 ×1.00 | 125 ×1.25 | 119 ×1.32 |
| C=1 | 168 | 168 ×1.00 | 126 ×1.33 | 117 ×1.43 |
| C=4 | 504 | 503 ×1.00 | 348 ×1.45 |  |
| C=8 | 766 | 766 ×1.00 | 403 ×1.90 |  |

## [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md)

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,406 | 1,226 ×1.96 | 2,404 ×1.00 | 2,585 **×0.93** |
| Decode @24K | 39.2 | 38.2 ×1.03 | 39.2 ×1.00 | 38.3 ×1.02 |
| C=1 | 43.6 | 42.4 ×1.03 | 43.6 ×1.00 | 42.5 ×1.03 |
| C=4 | 158 | 157 ×1.01 | 158 **×1.00** | 160 **×0.99** |
| C=8 | 249 | 248 ×1.00 | 249 **×1.00** | 253 **×0.98** |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 43.6 | 42.5 ×1.02 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,389 | 1,212 ×1.97 | 2,386 ×1.00 | 2,457 **×0.97** |
| Decode @24K | 82.2 | 77.0 ×1.07 | 82.3 **×1.00** | 47.8 ×1.72 |
| C=1 | 84.4 | 83.8 ×1.01 | 84.4 ×1.00 | 55.3 ×1.53 |
| C=4 | 260 | 268 **×0.97** | 260 **×1.00** | 200 ×1.30 |
| C=8 | 371 | 393 **×0.94** | 374 **×0.99** | 307 ×1.21 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 84.4 | 55.3 ×1.53 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=4 | 254 | 146 ×1.74 |
| C=8 | 375 | 145 ×2.60 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,140 | 1,158 ×2.71 | 3,139 ×1.00 | 2,596 ×1.21 | 2,591 ×1.21 |
| Decode @24K | 38.3 | 37.2 ×1.03 | 38.3 ×1.00 | 38.9 **×0.99** | 38.9 **×0.99** |
| C=1 | 42.5 | 41.2 ×1.03 | 42.5 ×1.00 | 43.3 **×0.98** | 43.4 **×0.98** |
| C=4 | 156 | 153 ×1.02 | 156 **×1.00** | 160 **×0.98** | 160 **×0.98** |
| C=8 | 245 | 240 ×1.02 | 245 **×1.00** | 256 **×0.96** | 256 **×0.96** |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,245 | 2,568 ×1.26 | 2,518 ×1.29 |
| Decode @24K | 40.6 | 41.1 **×0.99** | 41.0 **×0.99** |
| C=1 | 42.9 | 43.3 **×0.99** | 43.4 **×0.99** |
| C=4 | 161 | 160 ×1.00 | 160 ×1.00 |
| C=8 | 257 | 257 **×1.00** | 256 ×1.00 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=4 | 316 | 149 ×2.12 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 3,130 | 934 ×3.35 | 3,140 **×1.00** | 2,866 ×1.09 | 2,479 ×1.26 | 2,879 ×1.09 |
| Decode @24K | 44.8 | 42.6 ×1.05 | 44.8 **×1.00** | 42.5 ×1.05 | 42.2 ×1.06 | 42.3 ×1.06 |
| C=1 | 50.6 | 47.9 ×1.06 | 50.6 **×1.00** | 47.8 ×1.06 | 47.5 ×1.07 |  |
| C=1 long answers | 50.5 | 47.7 ×1.06 | 50.5 ×1.00 | 47.8 ×1.06 |  | 47.5 ×1.06 |
| C=4 | 179 | 173 ×1.04 | 179 **×1.00** | 157 ×1.14 | 104 ×1.73 |  |
| C=4 long answers | 179 | 171 ×1.05 | 179 **×1.00** | 157 ×1.14 |  | 112 ×1.59 |
| C=8 | 277 | 269 ×1.03 | 277 ×1.00 | 186 ×1.49 | 118 ×2.36 |  |
| C=8 long answers | 277 | 264 ×1.05 | 278 **×1.00** | 187 ×1.48 |  | 153 ×1.81 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,236 | 2,908 ×1.11 | 2,505 ×1.29 | 2,886 ×1.12 |
| Decode @24K | 47.9 | 44.0 ×1.09 | 43.6 ×1.10 | 43.6 ×1.10 |
| C=1 | 51.1 | 47.6 ×1.07 | 47.2 ×1.08 |  |
| C=1 long answers | 51.1 | 47.6 ×1.07 |  | 47.4 ×1.08 |
| C=4 | 186 | 157 ×1.18 | 104 ×1.80 |  |
| C=4 long answers | 186 | 157 ×1.19 |  | 112 ×1.66 |
| C=8 | 294 | 232 ×1.27 | 117 ×2.51 |  |
| C=8 long answers | 295 | 232 ×1.27 |  | 141 ×2.08 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,776 | 2,928 **×0.95** | 2,528 ×1.10 | 2,910 **×0.95** |
| Decode @24K | 49.4 | 44.1 ×1.12 | 43.9 ×1.13 | 43.8 ×1.13 |
| C=1 | 51.1 | 47.6 ×1.07 | 47.2 ×1.08 |  |
| C=1 long answers | 51.1 | 47.5 ×1.07 |  | 47.4 ×1.08 |
| C=4 | 186 | 157 ×1.19 | 104 ×1.80 |  |
| C=4 long answers | 186 | 157 ×1.19 |  |  |
| C=8 | 295 | 187 ×1.58 | 117 ×2.52 |  |
| C=8 long answers | 295 | 186 ×1.58 |  | 140 ×2.10 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,106 | 928 ×3.35 | 3,111 **×1.00** | 2,639 ×1.18 | 1,835 ×1.69 |
| Decode @24K | 98.9 | 95.9 ×1.03 | 98.9 ×1.00 | 79.5 ×1.24 | 74.2 ×1.33 |
| C=1 | 104 | 100 ×1.04 | 104 **×1.00** | 79.7 ×1.31 | 75.1 ×1.39 |
| C=4 | 329 | 234 ×1.41 | 328 ×1.00 | 238 ×1.39 |  |
| C=8 | 481 | 351 ×1.37 | 474 ×1.01 | 304 ×1.58 |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,205 | 3,205 ×1.00 | 2,950 ×1.09 | 2,508 ×1.28 | 2,926 ×1.10 |
| Decode @24K | 46.9 | 46.9 **×1.00** | 44.5 ×1.06 | 44.1 ×1.06 | 44.2 ×1.06 |
| C=1 | 53.4 | 53.4 ×1.00 | 50.3 ×1.06 | 49.9 ×1.07 |  |
| C=1 long answers | 53.3 | 53.3 ×1.00 | 50.2 ×1.06 |  | 49.9 ×1.07 |
| C=4 | 189 | 189 **×1.00** | 164 ×1.16 | 118 ×1.60 |  |
| C=4 long answers | 189 | 189 ×1.00 | 163 ×1.16 |  | 125 ×1.51 |
| C=8 | 292 | 293 **×1.00** | 195 ×1.50 | 132 ×2.22 |  |
| C=8 long answers | 291 | 292 **×1.00** | 240 ×1.21 |  | 162 ×1.80 |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,177 | 3,177 **×1.00** | 2,714 ×1.17 | 1,851 ×1.72 |
| Decode @24K | 101 | 101 ×1.00 | 80.3 ×1.26 | 76.3 ×1.33 |
| C=1 | 110 | 110 ×1.00 | 82.3 ×1.34 | 77.1 ×1.43 |
| C=4 | 340 | 340 ×1.00 | 242 ×1.40 |  |
| C=8 | 496 | 501 **×0.99** | 344 ×1.44 |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,823 | 2,829 **×1.00** | 2,747 ×1.03 | 2,317 ×1.22 | 2,721 ×1.04 |
| Decode @24K | 36.0 | 35.9 ×1.00 | 34.4 ×1.05 | 34.2 ×1.05 | 34.3 ×1.05 |
| C=1 | 39.6 | 39.6 ×1.00 | 37.8 ×1.05 | 37.5 ×1.05 |  |
| C=1 long answers | 39.5 | 39.5 ×1.00 | 37.8 ×1.05 |  | 37.7 ×1.05 |
| C=4 | 141 | 141 **×1.00** | 128 ×1.10 | 80.7 ×1.75 |  |
| C=4 long answers | 141 | 141 ×1.00 | 128 ×1.10 |  | 104 ×1.35 |
| C=8 | 222 | 221 ×1.00 | 153 ×1.45 | 94.3 ×2.35 |  |
| C=8 long answers | 221 | 221 ×1.00 | 192 ×1.15 |  |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,792 | 2,803 **×1.00** | 2,537 ×1.10 | 1,735 ×1.61 |
| Decode @24K | 80.8 | 80.8 ×1.00 | 69.7 ×1.16 | 65.6 ×1.23 |
| C=1 | 83.0 | 83.0 ×1.00 | 69.1 ×1.20 | 66.1 ×1.26 |
| C=4 | 276 | 272 ×1.01 | 211 ×1.31 |  |
| C=8 | 399 | 414 **×0.96** | 291 ×1.37 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,300 | 3,307 **×1.00** | 3,121 ×1.06 | 2,625 ×1.26 | 3,093 ×1.07 |
| Decode @24K | 29.1 | 29.1 ×1.00 | 28.0 ×1.04 | 27.9 ×1.04 | 27.9 ×1.04 |
| C=1 | 31.4 | 31.4 ×1.00 | 30.2 ×1.04 | 30.1 ×1.04 |  |
| C=1 long answers | 31.3 | 31.3 ×1.00 | 30.2 ×1.04 |  |  |
| C=4 | 115 | 115 **×1.00** | 108 ×1.07 | 66.8 ×1.73 |  |
| C=4 long answers | 115 | 115 ×1.00 | 108 ×1.07 |  |  |
| C=8 | 181 | 181 ×1.00 | 129 ×1.41 | 79.3 ×2.29 |  |
| C=8 long answers | 181 | 181 **×1.00** | 128 ×1.41 |  | 115 ×1.57 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,268 | 3,279 **×1.00** | 2,871 ×1.14 | 1,941 ×1.68 |
| Decode @24K | 67.8 | 67.8 **×1.00** | 58.5 ×1.16 | 55.0 ×1.23 |
| C=1 | 67.1 | 67.1 ×1.00 | 55.5 ×1.21 | 54.0 ×1.24 |
| C=4 | 219 | 219 ×1.00 | 175 ×1.25 |  |
| C=8 | 314 | 314 **×1.00** | 246 ×1.28 |  |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,945 | 2,941 ×1.00 | 2,635 ×1.12 | 2,571 ×1.15 | 2,612 ×1.13 |
| Decode @24K | 61.0 | 61.0 ×1.00 | 57.3 ×1.06 | 56.8 ×1.07 | 57.0 ×1.07 |
| C=1 | 72.4 | 72.4 ×1.00 | 67.5 ×1.07 | 67.0 ×1.08 |  |
| C=1 long answers | 72.3 | 72.3 ×1.00 | 67.4 ×1.07 |  | 66.9 ×1.08 |
| C=4 | 246 | 247 **×1.00** | 202 ×1.22 | 136 ×1.81 |  |
| C=4 long answers | 246 | 246 ×1.00 | 201 ×1.22 |  | 140 ×1.75 |
| C=8 | 351 | 352 **×1.00** | 224 ×1.57 | 155 ×2.26 |  |
| C=8 long answers | 351 | 349 ×1.00 | 266 ×1.32 |  | 162 ×2.17 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,920 | 2,922 **×1.00** | 2,418 ×1.21 | 1,905 ×1.53 |
| Decode @24K | 121 | 121 ×1.00 | 91.3 ×1.33 | 87.1 ×1.39 |
| C=1 | 136 | 136 ×1.00 | 94.4 ×1.44 | 86.2 ×1.58 |
| C=4 | 341 | 340 ×1.00 | 252 ×1.35 |  |
| C=8 | 461 | 461 ×1.00 | 238 ×1.94 |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,115 | 3,126 **×1.00** | 2,907 ×1.07 | 2,484 ×1.25 | 2,881 ×1.08 |
| Decode @24K | 42.8 | 42.8 ×1.00 | 40.7 ×1.05 | 40.5 ×1.06 | 40.5 ×1.06 |
| C=1 | 48.1 | 48.1 ×1.00 | 45.6 ×1.05 | 45.3 ×1.06 |  |
| C=1 long answers | 48.0 | 48.0 ×1.00 | 45.5 ×1.05 |  | 45.3 ×1.06 |
| C=4 | 170 | 170 ×1.00 | 151 ×1.13 | 99.6 ×1.71 |  |
| C=4 long answers | 170 | 170 ×1.00 | 150 ×1.13 |  | 104 ×1.63 |
| C=8 | 265 | 265 **×1.00** | 151 ×1.75 | 114 ×2.33 |  |
| C=8 long answers | 264 | 263 ×1.00 | 180 ×1.47 |  | 132 ×2.01 |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,091 | 3,096 **×1.00** | 2,679 ×1.15 | 1,836 ×1.68 |
| Decode @24K | 92.0 | 92.0 ×1.00 | 76.4 ×1.20 | 74.7 ×1.23 |
| C=1 | 101 | 101 **×1.00** | 77.0 ×1.32 | 72.8 ×1.39 |
| C=4 | 314 | 314 ×1.00 | 233 ×1.35 |  |
| C=8 | 463 | 463 **×1.00** | 268 ×1.73 |  |

## [RTX 3090](../gpus/rtx3090.md)

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,393 | 1,888 ×1.80 | 3,382 ×1.00 | 4,325 **×0.78** |
| Decode @24K | 105 | 89.0 ×1.18 | 103 ×1.02 | 99.9 ×1.05 |
| C=1 | 114 | 101 ×1.12 | 111 ×1.02 | 109 ×1.04 |
| C=4 | 378 | 367 ×1.03 | 387 **×0.98** | 415 **×0.91** |
| C=8 | 589 | 573 ×1.03 | 599 **×0.98** | 657 **×0.90** |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 114 | 109 ×1.04 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,382 | 1,851 ×1.83 | 3,362 ×1.01 | 4,136 **×0.82** |
| Decode @24K | 204 | 181 ×1.13 | 206 **×0.99** | 89.0 ×2.29 |
| C=1 | 207 | 200 ×1.03 | 207 **×1.00** | 153 ×1.35 |
| C=4 | 581 | 514 ×1.13 | 579 ×1.00 | 548 ×1.06 |
| C=8 | 570 | 736 **×0.77** | 576 **×0.99** | 771 **×0.74** |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 207 | 153 ×1.35 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| Prefill 24K | 3,333 | 4,228 **×0.79** |
| Decode @24K | 233 | 91.8 ×2.54 |
| C=1 | 235 | 216 ×1.09 |
| C=4 | 344 | 632 **×0.54** |
| C=8 | 518 | 778 **×0.67** |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,849 | 1,779 ×2.73 | 4,830 ×1.00 | 4,327 ×1.12 | 4,265 ×1.14 |
| Decode @24K | 112 | 95.0 ×1.17 | 111 ×1.00 | 106 ×1.05 | 111 ×1.00 |
| C=1 | 122 | 108 ×1.12 | 122 ×1.00 | 116 ×1.05 | 123 **×0.99** |
| C=4 | 423 | 394 ×1.07 | 423 ×1.00 | 427 **×0.99** | 441 **×0.96** |
| C=8 | 658 | 613 ×1.07 | 657 ×1.00 | 689 **×0.96** | 708 **×0.93** |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,729 | 4,217 ×1.12 | 4,181 ×1.13 |
| Decode @24K | 237 | 99.9 ×2.37 | 211 ×1.12 |
| C=1 | 274 | 228 ×1.20 | 223 ×1.23 |
| C=4 | 537 | 665 **×0.81** | 619 **×0.87** |
| C=8 | 796 | 803 **×0.99** | 651 ×1.22 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 4,953 | 1,437 ×3.45 | 4,963 **×1.00** | 4,763 ×1.04 | 4,016 ×1.23 | 4,739 ×1.05 |
| Decode @24K | 127 | 102 ×1.25 | 127 **×1.00** | 95.2 ×1.34 | 110 ×1.16 | 113 ×1.12 |
| C=1 | 141 | 117 ×1.21 | 141 **×1.00** | 124 ×1.13 | 120 ×1.17 |  |
| C=1 long answers | 141 | 116 ×1.21 | 141 ×1.00 | 125 ×1.13 |  |  |
| C=4 | 474 | 422 ×1.12 | 474 **×1.00** | 338 ×1.40 | 178 ×2.67 |  |
| C=4 long answers | 472 | 417 ×1.13 | 473 **×1.00** | 344 ×1.37 |  | 186 ×2.54 |
| C=8 | 720 | 651 ×1.11 | 718 ×1.00 | 482 ×1.49 | 192 ×3.76 |  |
| C=8 long answers | 717 | 638 ×1.12 | 717 ×1.00 | 494 ×1.45 |  |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,116 | 4,805 ×1.06 | 4,090 ×1.25 | 4,773 ×1.07 |
| Decode @24K | 135 | 112 ×1.21 | 105 ×1.28 | 110 ×1.22 |
| C=1 | 142 | 124 ×1.15 | 119 ×1.19 |  |
| C=1 long answers | 142 | 124 ×1.15 |  | 122 ×1.16 |
| C=4 | 489 | 343 ×1.43 | 177 ×2.76 |  |
| C=4 long answers | 487 | 341 ×1.43 |  | 183 ×2.66 |
| C=8 | 751 | 401 ×1.87 | 191 ×3.93 |  |
| C=8 long answers | 748 | 404 ×1.85 |  | 199 ×3.75 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,337 | 4,841 **×0.90** | 4,143 ×1.05 | 4,825 **×0.90** |
| Decode @24K | 138 | 110 ×1.25 | 106 ×1.30 | 109 ×1.26 |
| C=1 | 142 | 123 ×1.15 | 119 ×1.19 |  |
| C=1 long answers | 142 | 123 ×1.15 |  |  |
| C=4 | 488 | 341 ×1.43 | 179 ×2.72 |  |
| C=4 long answers | 487 | 340 ×1.43 |  |  |
| C=8 | 751 | 403 ×1.87 | 191 ×3.93 |  |
| C=8 long answers | 746 | 475 ×1.57 |  | 197 ×3.80 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,911 | 1,428 ×3.44 | 4,920 **×1.00** | 4,352 ×1.13 | 2,843 ×1.73 |
| Decode @24K | 263 | 227 ×1.16 | 263 **×1.00** | 173 ×1.52 | 144 ×1.83 |
| C=1 | 265 | 242 ×1.10 | 265 **×1.00** | 185 ×1.43 | 138 ×1.92 |
| C=4 | 681 | 404 ×1.69 | 686 **×0.99** | 442 ×1.54 |  |
| C=8 | 960 | 593 ×1.62 | 965 **×1.00** | 486 ×1.97 |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,102 | 5,111 **×1.00** | 4,822 ×1.06 | 4,074 ×1.25 | 4,778 ×1.07 |
| Decode @24K | 135 | 135 **×1.00** | 118 ×1.14 | 114 ×1.18 | 117 ×1.15 |
| C=1 | 151 | 151 **×1.00** | 130 ×1.16 | 126 ×1.20 |  |
| C=1 long answers | 151 | 151 ×1.00 | 130 ×1.16 |  | 128 ×1.18 |
| C=4 | 504 | 505 **×1.00** | 355 ×1.42 | 184 ×2.75 |  |
| C=4 long answers | 503 | 503 ×1.00 | 352 ×1.43 |  | 217 ×2.31 |
| C=8 | 756 | 757 **×1.00** | 506 ×1.49 | 200 ×3.79 |  |
| C=8 long answers | 751 | 752 **×1.00** | 365 ×2.06 |  |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,064 | 5,070 **×1.00** | 4,409 ×1.15 | 2,865 ×1.77 |
| Decode @24K | 281 | 281 **×1.00** | 196 ×1.43 | 146 ×1.92 |
| C=1 | 285 | 285 **×1.00** | 192 ×1.49 | 139 ×2.05 |
| C=4 | 692 | 691 ×1.00 | 471 ×1.47 |  |
| C=8 | 988 | 998 **×0.99** | 529 ×1.87 |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,576 | 4,586 **×1.00** | 4,515 ×1.01 | 3,751 ×1.22 | 4,475 ×1.02 |
| Decode @24K | 98.5 | 98.6 **×1.00** | 95.9 ×1.03 | 91.0 ×1.08 | 95.3 ×1.03 |
| C=1 | 106 | 106 **×1.00** | 103 ×1.03 | 98.1 ×1.08 |  |
| C=1 long answers | 106 | 106 ×1.00 | 103 ×1.03 |  | 102 ×1.04 |
| C=4 | 378 | 378 **×1.00** | 290 ×1.30 | 158 ×2.39 |  |
| C=4 long answers | 377 | 377 **×1.00** | 288 ×1.31 |  | 194 ×1.94 |
| C=8 | 585 | 587 **×1.00** | 350 ×1.67 | 173 ×3.38 |  |
| C=8 long answers | 584 | 585 **×1.00** | 416 ×1.40 |  | 239 ×2.45 |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,541 | 4,564 **×1.00** | 4,142 ×1.10 | 2,689 ×1.69 |
| Decode @24K | 222 | 222 **×1.00** | 171 ×1.29 | 138 ×1.61 |
| C=1 | 219 | 219 **×1.00** | 166 ×1.32 | 135 ×1.62 |
| C=4 | 641 | 643 **×1.00** | 425 ×1.51 |  |
| C=8 | 857 | 840 ×1.02 | 527 ×1.63 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,119 | 5,128 **×1.00** | 5,090 ×1.01 | 4,289 ×1.19 | 5,054 ×1.01 |
| Decode @24K | 88.0 | 88.0 **×1.00** | 80.3 ×1.10 | 79.2 ×1.11 | 79.9 ×1.10 |
| C=1 | 94.4 | 94.4 **×1.00** | 86.1 ×1.10 | 84.8 ×1.11 |  |
| C=1 long answers | 94.4 | 94.4 ×1.00 | 86.2 ×1.10 |  | 84.9 ×1.11 |
| C=4 | 335 | 336 **×1.00** | 278 ×1.20 | 157 ×2.14 |  |
| C=4 long answers | 335 | 335 **×1.00** | 280 ×1.20 |  | 225 ×1.49 |
| C=8 | 514 | 514 **×1.00** | 320 ×1.61 | 175 ×2.93 |  |
| C=8 long answers | 512 | 513 **×1.00** | 397 ×1.29 |  | 251 ×2.04 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,074 | 5,081 **×1.00** | 4,647 ×1.09 | 3,035 ×1.67 |
| Decode @24K | 193 | 193 **×1.00** | 157 ×1.23 | 144 ×1.34 |
| C=1 | 194 | 194 **×1.00** | 149 ×1.30 | 137 ×1.42 |
| C=4 | 508 | 507 ×1.00 | 413 ×1.23 |  |
| C=8 | 705 | 712 **×0.99** | 465 ×1.52 |  |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,588 | 4,603 **×1.00** | 4,446 ×1.03 | 4,123 ×1.11 | 4,422 ×1.04 |
| Decode @24K | 159 | 159 **×1.00** | 126 ×1.26 | 121 ×1.31 | 125 ×1.27 |
| C=1 | 181 | 181 **×1.00** | 138 ×1.31 | 134 ×1.35 |  |
| C=1 long answers | 181 | 181 **×1.00** | 139 ×1.30 |  | 137 ×1.32 |
| C=4 | 552 | 553 **×1.00** | 334 ×1.65 | 194 ×2.84 |  |
| C=4 long answers | 552 | 552 **×1.00** | 333 ×1.66 |  | 194 ×2.84 |
| C=8 | 706 | 707 **×1.00** | 381 ×1.85 | 212 ×3.33 |  |
| C=8 long answers | 704 | 702 ×1.00 | 379 ×1.86 |  | 218 ×3.23 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,547 | 4,551 **×1.00** | 4,058 ×1.12 | 2,930 ×1.55 |
| Decode @24K | 281 | 281 **×1.00** | 182 ×1.54 | 148 ×1.90 |
| C=1 | 296 | 295 ×1.00 | 177 ×1.67 | 146 ×2.03 |
| C=4 | 581 | 583 **×1.00** | 432 ×1.35 |  |
| C=8 | 812 | 824 **×0.99** | 455 ×1.78 |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,910 | 4,920 **×1.00** | 4,742 ×1.04 | 4,032 ×1.22 | 4,655 ×1.05 |
| Decode @24K | 123 | 123 **×1.00** | 110 ×1.11 | 106 ×1.16 | 109 ×1.12 |
| C=1 | 135 | 135 **×1.00** | 120 ×1.12 | 116 ×1.17 |  |
| C=1 long answers | 135 | 135 ×1.00 | 120 ×1.13 |  | 119 ×1.14 |
| C=4 | 451 | 452 **×1.00** | 336 ×1.34 | 171 ×2.64 |  |
| C=4 long answers | 450 | 450 **×1.00** | 332 ×1.36 |  | 171 ×2.63 |
| C=8 | 686 | 688 **×1.00** | 397 ×1.73 | 184 ×3.73 |  |
| C=8 long answers | 686 | 685 ×1.00 | 479 ×1.43 |  | 179 ×3.83 |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,874 | 4,885 **×1.00** | 4,347 ×1.12 | 2,856 ×1.71 |
| Decode @24K | 255 | 255 **×1.00** | 182 ×1.40 | 146 ×1.75 |
| C=1 | 257 | 257 ×1.00 | 187 ×1.37 | 138 ×1.87 |
| C=4 | 651 | 653 **×1.00** | 484 ×1.34 |  |
| C=8 | 926 | 927 **×1.00** | 514 ×1.80 |  |

## [RTX 3060](../gpus/rtx3060.md)

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,209 | 698 ×1.73 | 1,207 ×1.00 |
| Decode @24K | 45.1 | 38.6 ×1.17 | 45.1 ×1.00 |
| C=1 | 49.5 | 45.8 ×1.08 | 49.5 ×1.00 |
| C=4 | 168 | 167 ×1.01 | 168 ×1.00 |
| C=8 | 261 | 259 ×1.01 | 260 ×1.00 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,200 | 693 ×1.73 | 1,198 ×1.00 |
| Decode @24K | 88.8 | 77.8 ×1.14 | 88.9 **×1.00** |
| C=1 | 91.3 | 90.5 ×1.01 | 91.3 **×1.00** |
| C=4 | 264 | 218 ×1.21 | 266 **×1.00** |
| C=8 | 275 | 305 **×0.90** | 275 **×1.00** |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,807 | 633 ×2.85 | 1,803 ×1.00 |  |
| Decode @24K | 46.6 | 40.2 ×1.16 | 46.6 ×1.00 |  |
| C=1 | 51.4 | 48.4 ×1.06 | 51.4 ×1.00 |  |
| C=4 | 180 | 175 ×1.03 | 180 **×1.00** | 101 ×1.79 |
| C=8 | 280 | 273 ×1.03 | 280 ×1.00 | 101 ×2.77 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [SGLang](../engines/sglang.md) |
|---|---:|---:|
| C=1 (context 8192) | 51.5 | 52.2 **×0.99** |
| C=1 (context 2048) | 51.4 | 52.2 **×0.98** |
| C=4 (context 2048) | 180 | 101 ×1.79 |
| C=8 (context 2048) | 280 | 101 ×2.77 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 1,932 | 509 ×3.80 | 1,938 **×1.00** | 1,849 ×1.05 | 1,690 ×1.14 | 1,859 ×1.04 |
| Decode @24K | 54.5 | 44.7 ×1.22 | 54.6 **×1.00** | 50.8 ×1.07 | 49.4 ×1.10 | 50.6 ×1.08 |
| C=1 | 61.3 | 54.5 ×1.13 | 61.3 **×1.00** | 56.5 ×1.09 | 54.8 ×1.12 |  |
| C=1 long answers | 61.2 | 54.1 ×1.13 | 61.2 ×1.00 | 56.5 ×1.08 |  | 56.3 ×1.09 |
| C=4 | 205 | 196 ×1.04 | 205 **×1.00** | 172 ×1.19 | 85.0 ×2.41 |  |
| C=4 long answers | 204 | 193 ×1.06 | 204 **×1.00** | 172 ×1.19 |  | 120 ×1.71 |
| C=8 | 315 | 301 ×1.04 | 315 **×1.00** | 202 ×1.56 | 93.4 ×3.37 |  |
| C=8 long answers | 314 | 294 ×1.07 | 314 **×1.00** | 203 ×1.54 |  | 131 ×2.39 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,001 | 1,864 ×1.07 | 1,708 ×1.17 | 1,854 ×1.08 |
| Decode @24K | 58.0 | 49.4 ×1.17 | 46.6 ×1.24 | 49.0 ×1.18 |
| C=1 | 61.8 | 56.4 ×1.09 | 54.6 ×1.13 |  |
| C=1 long answers | 61.7 | 56.4 ×1.09 |  | 56.1 ×1.10 |
| C=4 | 212 | 172 ×1.23 | 84.8 ×2.50 |  |
| C=4 long answers | 211 | 171 ×1.23 |  |  |
| C=8 | 332 | 203 ×1.64 | 93.1 ×3.56 |  |
| C=8 long answers | 329 | 202 ×1.63 |  | 130 ×2.54 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,668 | 1,868 **×0.89** | 1,711 **×0.97** | 1,859 **×0.90** |
| Decode @24K | 59.8 | 48.7 ×1.23 | 47.1 ×1.27 | 48.1 ×1.24 |
| C=1 | 61.7 | 56.4 ×1.09 | 54.5 ×1.13 |  |
| C=1 long answers | 61.7 | 56.3 ×1.10 |  |  |
| C=4 | 211 | 171 ×1.23 | 84.7 ×2.49 |  |
| C=4 long answers | 210 | 171 ×1.23 |  | 117 ×1.80 |
| C=8 | 331 | 250 ×1.32 | 91.7 ×3.61 |  |
| C=8 long answers | 327 | 248 ×1.32 |  | 131 ×2.51 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,917 | 507 ×3.78 | 1,925 **×1.00** | 1,705 ×1.12 | 1,341 ×1.43 |
| Decode @24K | 114 | 99.2 ×1.14 | 114 **×1.00** | 92.1 ×1.23 | 65.4 ×1.74 |
| C=1 | 119 | 113 ×1.05 | 119 **×1.00** | 91.0 ×1.31 | 63.3 ×1.89 |
| C=4 | 307 | 160 ×1.92 | 305 ×1.01 | 252 ×1.22 |  |
| C=8 | 424 | 236 ×1.80 | 422 ×1.00 | 278 ×1.52 |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,996 | 1,990 ×1.00 | 1,899 ×1.05 | 1,737 ×1.15 | 1,886 ×1.06 |
| Decode @24K | 57.2 | 57.2 ×1.00 | 52.9 ×1.08 | 52.0 ×1.10 | 52.7 ×1.08 |
| C=1 | 64.7 | 64.7 ×1.00 | 59.4 ×1.09 | 58.2 ×1.11 |  |
| C=1 long answers | 64.6 | 64.6 ×1.00 | 59.2 ×1.09 |  | 58.9 ×1.10 |
| C=4 | 215 | 215 **×1.00** | 180 ×1.19 | 89.2 ×2.41 |  |
| C=4 long answers | 214 | 214 **×1.00** | 180 ×1.19 |  | 136 ×1.57 |
| C=8 | 330 | 330 **×1.00** | 212 ×1.55 | 96.6 ×3.42 |  |
| C=8 long answers | 328 | 328 **×1.00** | 260 ×1.26 |  | 150 ×2.18 |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,976 | 1,974 ×1.00 | 1,759 ×1.12 | 1,374 ×1.44 |
| Decode @24K | 120 | 120 ×1.00 | 94.2 ×1.27 | 63.9 ×1.87 |
| C=1 | 125 | 125 **×1.00** | 94.1 ×1.33 | 63.3 ×1.97 |
| C=4 | 308 | 305 ×1.01 | 262 ×1.17 |  |
| C=8 | 431 | 430 ×1.00 | 327 ×1.32 |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,774 | 1,771 ×1.00 | 1,786 **×0.99** | 1,586 ×1.12 | 1,771 ×1.00 |
| Decode @24K | 44.0 | 44.0 ×1.00 | 41.5 ×1.06 | 39.2 ×1.12 | 41.4 ×1.06 |
| C=1 | 48.2 | 48.2 ×1.00 | 45.4 ×1.06 | 42.5 ×1.13 |  |
| C=1 long answers | 48.1 | 48.2 **×1.00** | 45.3 ×1.06 |  | 45.1 ×1.07 |
| C=4 | 165 | 165 **×1.00** | 136 ×1.21 | 74.0 ×2.23 |  |
| C=4 long answers | 165 | 165 **×1.00** | 136 ×1.21 |  | 109 ×1.51 |
| C=8 | 255 | 254 ×1.00 | 170 ×1.50 | 81.4 ×3.13 |  |
| C=8 long answers | 254 | 254 **×1.00** | 169 ×1.50 |  | 129 ×1.97 |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,763 | 1,757 ×1.00 | 1,658 ×1.06 | 1,272 ×1.39 |
| Decode @24K | 94.6 | 94.5 ×1.00 | 79.9 ×1.18 | 63.2 ×1.50 |
| C=1 | 98.8 | 98.7 ×1.00 | 77.0 ×1.28 | 61.2 ×1.61 |
| C=4 | 280 | 280 ×1.00 | 211 ×1.32 |  |
| C=8 | 368 | 365 ×1.01 | 215 ×1.71 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,863 | 1,864 **×1.00** | 2,035 **×0.92** | 1,868 **×1.00** | 2,012 **×0.93** |
| Decode @24K | 35.9 | 35.9 ×1.00 | 34.1 ×1.05 | 34.1 ×1.05 | 34.0 ×1.05 |
| C=1 | 38.6 | 38.7 **×1.00** | 36.8 ×1.05 | 36.7 ×1.05 |  |
| C=1 long answers | 38.6 | 38.6 ×1.00 | 36.7 ×1.05 |  | 36.5 ×1.06 |
| C=4 | 137 | 137 ×1.00 | 126 ×1.08 | 74.4 ×1.84 |  |
| C=4 long answers | 137 | 137 **×1.00** | 126 ×1.08 |  |  |
| C=8 | 213 | 213 ×1.00 | 149 ×1.43 |  |  |
| C=8 long answers | 213 | 213 **×1.00** | 148 ×1.43 |  | 105 ×2.03 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 79.7 | 67.2 ×1.19 | 63.3 ×1.26 |
| C=8 (context 2048) | 326 | 273 ×1.20 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,850 | 1,848 ×1.00 | 1,883 **×0.98** |
| Decode @24K | 81.8 | 81.8 ×1.00 | 70.3 ×1.16 |
| C=1 | 79.7 | 79.7 ×1.00 | 67.1 ×1.19 |
| C=4 | 245 | 246 **×1.00** | 193 ×1.27 |
| C=8 | 329 | 326 ×1.01 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 325 | 179 ×1.82 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,785 | 1,784 ×1.00 | 1,733 ×1.03 | 1,748 ×1.02 | 1,726 ×1.03 |
| Decode @24K | 57.6 | 57.6 **×1.00** | 56.4 ×1.02 | 55.6 ×1.04 | 56.1 ×1.03 |
| C=1 | 64.9 | 65.0 **×1.00** | 63.1 ×1.03 | 62.1 ×1.04 |  |
| C=1 long answers | 64.5 | 64.7 **×1.00** | 62.9 ×1.03 |  | 62.5 ×1.03 |
| C=4 | 237 | 238 **×1.00** | 158 ×1.50 | 95.0 ×2.50 |  |
| C=4 long answers | 236 | 236 **×1.00** | 158 ×1.50 |  | 117 ×2.01 |
| C=8 | 299 | 299 ×1.00 | 181 ×1.65 | 105 ×2.85 |  |
| C=8 long answers | 298 | 299 **×1.00** | 180 ×1.65 |  | 128 ×2.32 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,767 | 1,770 **×1.00** | 1,595 ×1.11 | 1,394 ×1.27 |
| Decode @24K | 120 | 120 **×1.00** | 84.7 ×1.42 | 68.6 ×1.75 |
| C=1 | 131 | 132 **×1.00** | 84.4 ×1.56 | 67.6 ×1.94 |
| C=4 | 249 | 247 ×1.01 | 222 ×1.12 |  |
| C=8 | 344 | 353 **×0.97** | 224 ×1.53 |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,916 | 1,916 ×1.00 | 1,875 ×1.02 | 1,713 ×1.12 | 1,863 ×1.03 |
| Decode @24K | 52.2 | 52.2 ×1.00 | 48.8 ×1.07 | 47.6 ×1.10 | 48.7 ×1.07 |
| C=1 | 58.3 | 58.3 ×1.00 | 54.3 ×1.07 | 52.7 ×1.11 |  |
| C=1 long answers | 58.3 | 58.3 **×1.00** | 54.2 ×1.08 |  | 53.9 ×1.08 |
| C=4 | 196 | 196 ×1.00 | 167 ×1.18 | 81.7 ×2.40 |  |
| C=4 long answers | 195 | 195 **×1.00** | 166 ×1.17 |  | 111 ×1.76 |
| C=8 | 298 | 299 **×1.00** | 243 ×1.23 | 88.4 ×3.38 |  |
| C=8 long answers | 298 | 298 **×1.00** | 242 ×1.23 |  | 123 ×2.42 |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,904 | 1,900 ×1.00 | 1,740 ×1.09 | 1,358 ×1.40 |
| Decode @24K | 111 | 111 ×1.00 | 90.5 ×1.22 | 65.5 ×1.69 |
| C=1 | 115 | 115 ×1.00 | 89.0 ×1.29 | 62.4 ×1.84 |
| C=4 | 293 | 295 **×0.99** | 251 ×1.17 |  |
| C=8 | 410 | 405 ×1.01 | 310 ×1.32 |  |

## [RTX 2080 Ti](../gpus/rtx2080ti.md)

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,181 | 329 ×3.59 | 1,185 **×1.00** |
| Decode @24K | 68.6 | 27.6 ×2.48 | 68.6 **×1.00** |
| C=1 | 77.4 | 30.1 ×2.57 | 77.5 **×1.00** |
| C=4 | 232 | 114 ×2.04 | 232 **×1.00** |
| C=8 | 228 | 178 ×1.28 | 228 **×1.00** |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,174 | 326 ×3.60 | 1,172 ×1.00 |
| Decode @24K | 113 | 64.0 ×1.77 | 113 **×1.00** |
| C=1 | 126 | 67.1 ×1.88 | 126 **×1.00** |
| C=4 | 192 | 102 ×1.88 | 192 ×1.00 |
| C=8 | 326 | 148 ×2.20 | 320 ×1.02 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,699 | 418 ×4.06 | 1,700 **×1.00** |
| Decode @24K | 71.9 | 29.6 ×2.42 | 71.9 ×1.00 |
| C=1 | 81.8 | 32.7 ×2.50 | 81.8 ×1.00 |
| C=4 | 268 | 123 ×2.17 | 267 ×1.00 |
| C=8 | 255 | 196 ×1.30 | 254 ×1.00 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 2,329 | 675 ×3.45 | 2,339 **×1.00** | 2,138 ×1.09 | 2,039 ×1.14 | 2,201 ×1.06 |
| Decode @24K | 81.2 | 59.2 ×1.37 | 81.3 **×1.00** | 73.7 ×1.10 | 65.8 ×1.23 | 73.9 ×1.10 |
| C=1 | 94.2 | 73.8 ×1.28 | 94.4 **×1.00** | 80.8 ×1.17 | 78.6 ×1.20 |  |
| C=1 long answers | 93.9 | 73.2 ×1.28 | 94.0 **×1.00** | 81.0 ×1.16 |  | 80.5 ×1.17 |
| C=4 | 305 | 261 ×1.17 | 307 **×1.00** | 191 ×1.60 | 120 ×2.55 |  |
| C=4 long answers | 304 | 257 ×1.19 | 305 **×1.00** | 195 ×1.56 |  | 195 ×1.56 |
| C=8 | 465 | 401 ×1.16 | 466 **×1.00** | 190 ×2.44 | 123 ×3.76 |  |
| C=8 long answers | 462 | 389 ×1.19 | 463 **×1.00** | 214 ×2.15 |  | 212 ×2.18 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,413 | 2,239 ×1.08 | 2,123 ×1.14 | 2,224 ×1.09 |
| Decode @24K | 87.6 | 71.8 ×1.22 | 57.3 ×1.53 | 70.9 ×1.23 |
| C=1 | 95.6 | 80.6 ×1.19 | 79.3 ×1.21 |  |
| C=1 long answers | 95.3 | 80.6 ×1.18 |  | 79.8 ×1.19 |
| C=4 | 317 | 197 ×1.61 | 122 ×2.59 |  |
| C=4 long answers | 315 | 197 ×1.60 |  | 189 ×1.67 |
| C=8 | 487 | 216 ×2.26 | 124 ×3.92 |  |
| C=8 long answers | 483 | 195 ×2.48 |  |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,016 | 2,242 **×0.90** | 2,132 **×0.95** | 2,243 **×0.90** |
| Decode @24K | 82.6 | 71.2 ×1.16 | 58.2 ×1.42 | 70.3 ×1.17 |
| C=1 | 94.7 | 80.1 ×1.18 | 79.0 ×1.20 |  |
| C=1 long answers | 94.5 | 80.2 ×1.18 |  |  |
| C=4 | 313 | 196 ×1.59 | 122 ×2.56 |  |
| C=4 long answers | 312 | 196 ×1.59 |  | 190 ×1.64 |
| C=8 | 483 | 215 ×2.24 | 124 ×3.88 |  |
| C=8 long answers | 479 | 195 ×2.45 |  |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,296 | 671 ×3.42 | 2,313 **×0.99** | 1,949 ×1.18 | 1,069 ×2.15 |
| Decode @24K | 149 | 128 ×1.17 | 149 **×1.00** | 110 ×1.35 | 93.0 ×1.60 |
| C=1 | 178 | 151 ×1.17 | 179 **×0.99** | 107 ×1.66 | 93.5 ×1.90 |
| C=4 | 430 | 201 ×2.14 | 432 **×1.00** | 266 ×1.61 |  |
| C=8 | 546 | 304 ×1.80 | 549 **×1.00** | 248 ×2.20 |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,368 | 2,364 ×1.00 | 2,224 ×1.06 | 2,097 ×1.13 | 2,207 ×1.07 |
| Decode @24K | 85.5 | 85.5 ×1.00 | 77.3 ×1.11 | 68.6 ×1.25 | 76.6 ×1.12 |
| C=1 | 100 | 100 ×1.00 | 84.8 ×1.18 | 82.6 ×1.21 |  |
| C=1 long answers | 99.7 | 99.5 ×1.00 | 84.8 ×1.17 |  | 83.9 ×1.19 |
| C=4 | 327 | 327 **×1.00** | 204 ×1.61 | 126 ×2.60 |  |
| C=4 long answers | 325 | 325 **×1.00** | 203 ×1.60 |  | 200 ×1.62 |
| C=8 | 498 | 497 ×1.00 | 201 ×2.47 | 128 ×3.88 |  |
| C=8 long answers | 490 | 492 **×1.00** | 201 ×2.44 |  | 217 ×2.26 |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,352 | 2,349 ×1.00 | 2,016 ×1.17 | 1,089 ×2.16 |
| Decode @24K | 161 | 161 ×1.00 | 117 ×1.38 | 94.2 ×1.71 |
| C=1 | 185 | 185 **×1.00** | 112 ×1.65 | 94.3 ×1.96 |
| C=4 | 451 | 448 ×1.01 | 277 ×1.63 |  |
| C=8 | 572 | 572 ×1.00 | 325 ×1.76 |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,192 | 2,193 **×1.00** | 2,174 ×1.01 | 2,022 ×1.08 | 2,167 ×1.01 |
| Decode @24K | 66.7 | 66.7 **×1.00** | 62.2 ×1.07 | 56.1 ×1.19 | 61.9 ×1.08 |
| C=1 | 75.1 | 75.1 ×1.00 | 67.1 ×1.12 | 65.1 ×1.15 |  |
| C=1 long answers | 74.9 | 74.8 ×1.00 | 67.1 ×1.12 |  | 66.6 ×1.12 |
| C=4 | 240 | 240 **×1.00** | 174 ×1.38 | 111 ×2.16 |  |
| C=4 long answers | 240 | 239 ×1.00 | 174 ×1.38 |  | 172 ×1.40 |
| C=8 | 380 | 378 ×1.00 | 179 ×2.12 |  |  |
| C=8 long answers | 378 | 375 ×1.01 | 200 ×1.88 |  | 175 ×2.16 |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,171 | 2,169 ×1.00 | 1,980 ×1.10 | 1,067 ×2.03 |
| Decode @24K | 127 | 127 ×1.00 | 106 ×1.19 | 93.8 ×1.35 |
| C=1 | 144 | 144 **×1.00** | 100 ×1.44 | 95.1 ×1.52 |
| C=4 | 394 | 393 ×1.00 | 248 ×1.59 |  |
| C=8 | 514 | 517 **×0.99** | 305 ×1.68 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| C=1 (context 8192) | 62.0 | 56.1 ×1.11 | 55.0 ×1.13 |  |
| C=1 long answers (context 8192) | 62.0 | 56.0 ×1.11 |  | 55.0 ×1.13 |
| C=8 (context 2048) | 316 | 184 ×1.72 |  |  |
| C=8 long answers (context 2048) | 314 | 184 ×1.71 |  |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,858 | 1,854 ×1.00 | 2,405 **×0.77** | 2,103 **×0.88** |
| Decode @24K | 56.7 | 56.7 ×1.00 | 52.6 ×1.08 | 45.2 ×1.26 |
| C=1 | 62.7 | 62.7 ×1.00 | 56.0 ×1.12 |  |
| C=1 long answers | 62.6 | 62.6 ×1.00 | 56.1 ×1.12 | 46.9 ×1.34 |
| C=4 | 224 | 224 ×1.00 | 176 ×1.27 |  |
| C=4 long answers | 224 | 224 ×1.00 | 176 ×1.27 | 143 ×1.56 |
| C=8 | 318 | 317 ×1.00 |  |  |
| C=8 long answers | 316 | 315 ×1.00 |  |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 319 | 219 ×1.45 |
| C=8 long answers | 317 | 184 ×1.72 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 125 | 95.5 ×1.31 |
| C=1 (context 2048) | 125 | 95.5 ×1.31 |
| C=8 (context 2048) | 396 | 261 ×1.52 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|
| C=4 | 375 | 376 **×1.00** | 242 ×1.55 |
| C=8 | 467 | 470 **×0.99** |  |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,130 | 2,128 ×1.00 | 2,026 ×1.05 | 1,983 ×1.07 | 2,016 ×1.06 |
| Decode @24K | 93.4 | 93.4 ×1.00 | 64.8 ×1.44 | 60.5 ×1.54 | 64.3 ×1.45 |
| C=1 | 110 | 110 ×1.00 | 69.6 ×1.59 | 70.3 ×1.57 |  |
| C=1 long answers | 110 | 110 ×1.00 | 69.9 ×1.57 |  | 69.2 ×1.59 |
| C=4 | 306 | 306 ×1.00 | 172 ×1.78 | 112 ×2.74 |  |
| C=4 long answers | 305 | 305 ×1.00 | 172 ×1.77 |  | 169 ×1.80 |
| C=8 | 409 | 409 ×1.00 | 198 ×2.06 | 118 ×3.46 |  |
| C=8 long answers | 406 | 404 ×1.01 | 178 ×2.28 |  | 174 ×2.33 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,104 | 2,105 **×1.00** | 1,831 ×1.15 | 1,057 ×1.99 |
| Decode @24K | 141 | 142 **×1.00** | 98.3 ×1.44 | 84.6 ×1.67 |
| C=1 | 169 | 169 **×1.00** | 94.4 ×1.79 | 83.5 ×2.02 |
| C=4 | 338 | 338 **×1.00** | 229 ×1.48 |  |
| C=8 | 415 | 410 ×1.01 | 228 ×1.82 |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,293 | 2,293 ×1.00 | 2,214 ×1.04 | 2,075 ×1.11 | 2,204 ×1.04 |
| Decode @24K | 77.9 | 77.9 ×1.00 | 71.8 ×1.09 | 64.2 ×1.21 | 71.2 ×1.09 |
| C=1 | 89.8 | 89.8 ×1.00 | 78.2 ×1.15 | 76.2 ×1.18 |  |
| C=1 long answers | 89.5 | 89.4 ×1.00 | 78.3 ×1.14 |  | 77.5 ×1.15 |
| C=4 | 292 | 293 **×1.00** | 196 ×1.49 | 118 ×2.48 |  |
| C=4 long answers | 291 | 291 ×1.00 | 195 ×1.49 |  | 192 ×1.51 |
| C=8 | 442 | 442 ×1.00 | 216 ×2.05 | 120 ×3.67 |  |
| C=8 long answers | 439 | 438 ×1.00 | 216 ×2.04 |  | 190 ×2.31 |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,275 | 2,269 ×1.00 | 2,011 ×1.13 | 1,080 ×2.11 |
| Decode @24K | 147 | 147 **×1.00** | 114 ×1.28 | 95.1 ×1.54 |
| C=1 | 171 | 171 ×1.00 | 110 ×1.55 | 93.6 ×1.82 |
| C=4 | 424 | 422 ×1.00 | 267 ×1.59 |  |
| C=8 | 530 | 527 ×1.01 | 279 ×1.90 |  |

## [Quadro GV100](../gpus/quadro-gv100.md)

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,282 | 249 ×5.14 | 1,287 **×1.00** |
| Decode @24K | 71.1 | 14.1 ×5.06 | 71.1 ×1.00 |
| C=1 | 75.6 | 17.5 ×4.32 | 75.7 **×1.00** |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,205 | 243 ×4.96 | 1,213 **×0.99** |
| Decode @24K | 81.1 | 32.1 ×2.53 | 81.0 ×1.00 |
| C=1 | 124 | 38.8 ×3.19 | 124 **×1.00** |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,300 | 253 ×5.15 | 1,308 **×0.99** |
| Decode @24K | 76.5 | 13.8 ×5.53 | 76.5 ×1.00 |
| C=1 | 82.1 | 17.2 ×4.78 | 82.1 **×1.00** |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 1,284 | 221 ×5.80 | 1,294 **×0.99** | 2,939 **×0.44** | 1,109 ×1.16 | 2,782 **×0.46** |
| Decode @24K | 83.2 | 13.2 ×6.28 | 83.3 **×1.00** | 62.7 ×1.33 | 71.4 ×1.16 | 74.0 ×1.12 |
| C=1 | 89.7 | 16.2 ×5.53 | 89.9 **×1.00** | 80.7 ×1.11 | 80.4 ×1.12 |  |
| C=1 long answers | 90.0 |  | 89.6 ×1.00 | 81.1 ×1.11 |  | 80.0 ×1.12 |
| C=4 | 297 |  |  | 215 ×1.38 | 118 ×2.53 |  |
| C=4 long answers | 298 |  |  | 219 ×1.36 |  | 217 ×1.37 |
| C=8 | 386 |  |  | 233 ×1.65 | 124 ×3.10 |  |
| C=8 long answers | 384 |  |  | 242 ×1.58 |  | 239 ×1.61 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,102 | 2,952 ×1.05 | 1,116 ×2.78 | 2,804 ×1.11 |
| Decode @24K | 89.1 | 64.5 ×1.38 | 52.2 ×1.71 | 63.9 ×1.40 |
| C=1 | 92.6 | 79.8 ×1.16 | 79.0 ×1.17 |  |
| C=1 long answers | 92.5 | 79.8 ×1.16 |  | 78.5 ×1.18 |
| C=4 | 310 | 215 ×1.44 | 117 ×2.64 |  |
| C=4 long answers | 310 | 214 ×1.44 |  | 211 ×1.47 |
| C=8 | 404 | 267 ×1.51 | 123 ×3.27 |  |
| C=8 long answers | 404 | 266 ×1.52 |  | 265 ×1.53 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,131 | 2,970 **×0.38** | 1,120 ×1.01 | 2,814 **×0.40** |
| Decode @24K | 56.8 | 60.4 **×0.94** | 49.0 ×1.16 | 59.8 **×0.95** |
| C=1 | 86.2 | 79.9 ×1.08 | 78.9 ×1.09 |  |
| C=1 long answers | 86.3 | 79.7 ×1.08 |  | 78.4 ×1.10 |
| C=4 | 289 | 216 ×1.34 | 117 ×2.48 |  |
| C=4 long answers | 289 | 214 ×1.35 |  | 212 ×1.36 |
| C=8 | 381 | 268 ×1.42 | 123 ×3.10 |  |
| C=8 long answers | 381 | 237 ×1.61 |  | 233 ×1.64 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,235 | 220 ×5.61 | 1,242 **×0.99** | 2,530 **×0.49** | 898 ×1.38 |
| Decode @24K | 97.5 | 30.6 ×3.19 | 97.6 **×1.00** | 107 **×0.91** | 89.1 ×1.09 |
| C=1 | 165 | 35.7 ×4.63 | 165 **×1.00** | 109 ×1.52 | 98.2 ×1.68 |
| C=4 | 312 |  |  | 246 ×1.27 |  |
| C=8 | 168 |  |  | 310 **×0.54** |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,290 | 1,294 **×1.00** | 2,937 **×0.44** | 1,112 ×1.16 | 2,789 **×0.46** |
| Decode @24K | 88.8 | 88.5 ×1.00 | 77.8 ×1.14 | 75.1 ×1.18 | 76.9 ×1.15 |
| C=1 | 96.6 | 96.5 ×1.00 | 85.4 ×1.13 | 85.2 ×1.13 |  |
| C=1 long answers | 96.3 |  | 84.9 ×1.14 |  | 83.7 ×1.15 |
| C=4 | 324 |  | 224 ×1.44 | 123 ×2.64 |  |
| C=4 long answers | 324 |  | 226 ×1.43 |  | 222 ×1.46 |
| C=8 | 412 |  | 286 ×1.44 | 130 ×3.18 |  |
| C=8 long answers | 410 |  | 223 ×1.84 |  | 281 ×1.46 |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,287 | 1,285 ×1.00 | 2,694 **×0.48** | 901 ×1.43 |
| Decode @24K | 100 | 100 **×1.00** | 126 **×0.79** | 90.0 ×1.11 |
| C=1 | 180 | 180 ×1.00 | 122 ×1.48 | 98.7 ×1.82 |
| C=4 | 323 |  | 265 ×1.22 |  |
| C=8 | 175 |  | 327 **×0.53** |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,290 | 1,296 **×1.00** | 2,988 **×0.43** | 1,109 ×1.16 | 2,835 **×0.45** |
| Decode @24K | 70.8 | 70.9 **×1.00** | 62.9 ×1.13 | 58.3 ×1.21 | 62.4 ×1.13 |
| C=1 | 75.5 | 75.5 **×1.00** | 67.5 ×1.12 | 64.3 ×1.17 |  |
| C=1 long answers | 75.5 |  | 67.3 ×1.12 |  | 66.8 ×1.13 |
| C=4 | 222 |  | 201 ×1.11 | 103 ×2.17 |  |
| C=4 long answers | 222 |  | 201 ×1.11 |  |  |
| C=8 | 341 |  | 250 ×1.36 | 112 ×3.03 |  |
| C=8 long answers | 341 |  | 217 ×1.57 |  | 214 ×1.59 |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,196 | 1,203 **×0.99** | 2,757 **×0.43** | 899 ×1.33 |
| Decode @24K | 85.7 | 85.7 **×1.00** | 117 **×0.73** | 84.8 ×1.01 |
| C=1 | 129 | 129 **×1.00** | 112 ×1.15 | 91.6 ×1.40 |
| C=4 | 325 |  | 251 ×1.30 |  |
| C=8 | 174 |  | 274 **×0.64** |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,300 | 1,303 **×1.00** | 3,015 **×0.43** | 1,188 ×1.09 | 2,859 **×0.45** |
| Decode @24K | 62.5 | 62.5 ×1.00 | 55.7 ×1.12 | 55.2 ×1.13 | 55.4 ×1.13 |
| C=1 | 66.1 | 66.1 ×1.00 | 59.4 ×1.11 | 60.6 ×1.09 |  |
| C=1 long answers | 66.0 | 65.9 ×1.00 | 59.2 ×1.12 |  |  |
| C=4 | 229 |  | 191 ×1.20 | 108 ×2.12 |  |
| C=4 long answers | 229 |  | 192 ×1.19 |  |  |
| C=8 | 345 |  | 217 ×1.59 | 114 ×3.03 |  |
| C=8 long answers | 344 |  | 262 ×1.31 |  | 213 ×1.61 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,301 | 1,301 **×1.00** | 2,768 **×0.47** | 957 ×1.36 |
| Decode @24K | 84.2 | 84.2 ×1.00 | 111 **×0.76** | 91.7 **×0.92** |
| C=1 | 129 | 129 ×1.00 | 105 ×1.23 | 99.9 ×1.29 |
| C=4 | 347 |  | 229 ×1.52 |  |
| C=8 | 192 |  | 261 **×0.73** |  |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,289 | 1,289 **×1.00** | 2,829 **×0.46** | 1,113 ×1.16 | 2,696 **×0.48** |
| Decode @24K | 93.4 | 93.4 **×1.00** | 78.7 ×1.19 | 74.1 ×1.26 | 77.8 ×1.20 |
| C=1 | 101 | 102 **×1.00** | 85.9 ×1.18 | 84.0 ×1.21 |  |
| C=1 long answers | 101 |  | 86.1 ×1.18 |  | 84.7 ×1.20 |
| C=4 | 332 |  | 210 ×1.58 | 123 ×2.71 |  |
| C=4 long answers | 332 |  | 210 ×1.58 |  | 208 ×1.59 |
| C=8 | 385 |  | 260 ×1.48 | 132 ×2.92 |  |
| C=8 long answers | 384 |  | 231 ×1.67 |  | 257 ×1.49 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,198 | 1,198 **×1.00** | 2,613 **×0.46** | 896 ×1.34 |
| Decode @24K | 93.1 | 93.2 **×1.00** | 118 **×0.79** | 91.1 ×1.02 |
| C=1 | 168 | 168 **×1.00** | 114 ×1.47 | 98.3 ×1.70 |
| C=4 | 254 |  | 226 ×1.13 |  |
| C=8 | 142 |  | 247 **×0.58** |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,297 | 1,297 ×1.00 | 2,948 **×0.44** | 1,116 ×1.16 | 2,803 **×0.46** |
| Decode @24K | 79.3 | 79.3 ×1.00 | 72.1 ×1.10 | 68.8 ×1.15 | 71.3 ×1.11 |
| C=1 | 85.1 | 84.9 ×1.00 | 78.4 ×1.09 | 77.4 ×1.10 |  |
| C=1 long answers | 85.0 |  | 78.0 ×1.09 |  | 77.1 ×1.10 |
| C=4 | 280 |  | 215 ×1.31 | 114 ×2.47 |  |
| C=4 long answers | 280 |  | 215 ×1.31 |  | 213 ×1.32 |
| C=8 | 367 |  | 269 ×1.37 | 120 ×3.06 |  |
| C=8 long answers | 366 |  | 268 ×1.36 |  | 265 ×1.38 |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,243 | 1,246 **×1.00** | 2,702 **×0.46** | 899 ×1.38 |
| Decode @24K | 94.7 | 94.8 **×1.00** | 121 **×0.78** | 89.0 ×1.06 |
| C=1 | 154 | 154 **×1.00** | 118 ×1.30 | 98.0 ×1.57 |
| C=4 | 301 |  | 250 ×1.20 |  |
| C=8 | 163 |  | 276 **×0.59** |  |

## Not comparable

Measured, but left out of the comparison:

- Quadro GV100, Qwen3.5-9B-Q6_K, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Quadro GV100, Qwen3.5-9B-Q8_0, speculation off, C=1 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Quadro GV100, Qwen3.5-9B-Q8_0, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 2080 Ti, Qwen3.5-9B-Q4_K_M, speculation off, C=1 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 2080 Ti, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 2080 Ti, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 3060, Qwen3.5-9B-Q4_K_M, speculation off, C=1 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 3060, Qwen3.5-9B-Q4_K_M, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 3060, Qwen3.5-9B-Q8_0, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 3090, Qwen3.5-9B-Q4_K_M, speculation off, C=1 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 3090, Qwen3.5-9B-Q4_K_M, speculation off, C=1 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 3090, Qwen3.5-9B-Q4_K_M, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 3090, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 3090, Qwen3.5-9B-Q4_K_S, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 4060 Ti 16 GB, Qwen3.5-9B-Q4_K_M, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 4060 Ti 16 GB, Qwen3.5-9B-Q6_K, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 4060 Ti 16 GB, Qwen3.5-9B-Q8_0, speculation off, C=1 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 4060 Ti 16 GB, Qwen3.5-9B-Q8_0, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 4070 Ti, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 4070 Ti, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 4070 Ti, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 4070 Ti, Qwen3.5-9B-Q8_0, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 4090, Qwen3.5-9B-Q4_K_M, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 4090, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 4090, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 4090, Qwen3.5-9B-Q8_0, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 5070 Ti, Qwen3.5-9B-Q4_K_M, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 5070 Ti, Qwen3.5-9B-Q8_0, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 5090, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 5090, Qwen3.5-9B-Q8_0, speculation off, C=1 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.

<sub>Measured 2026-11-27 – 2026-11-30 · [methodology](../../methodology.md)</sub>
