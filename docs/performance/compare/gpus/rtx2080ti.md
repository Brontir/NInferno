# RTX 2080 Ti: NInferno against other engines

TU102, sm_75, 11 GB · [all comparisons](../README.md) · [NInferno on this GPU](../../gpus/rtx2080ti.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×3.59 (2.35–4.31) · 7/7 | ×2.37 (1.37–7.13) · 7/7 | ×2.10 (1.28–2.57) · 7/7 | ×1.79 (1.17–2.55) · 8/8 | ×1.27 (1.16–1.81) · 8/8 |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×1.35 (1.28–2.11) · 4/4 | ×1.40 (1.19–1.57) · 4/4 | ×1.24 (1.19–1.86) · 4/4 |
| [NInferno exact](../engines/ninferno-exact.md) | mtp ×3 | ×3.42 (3.26–3.60) · 3/3 | ×1.23 (1.17–1.77) · 3/3 | ×1.24 (1.17–1.88) · 3/3 | ×2.06 (1.88–2.14) · 3/3 | ×1.80 (1.73–2.20) · 3/3 |
| [NInferno int8](../engines/ninferno-int8.md) | off | **×1.00** (0.99–1.00) · 4/11 | **×1.00** (0.99–1.00) · 4/11 | ×1.00 (0.99–1.00) · 4/11 | **×1.00** (1.00–1.00) · 3/11 | ×1.00 (0.99–1.00) · 6/11 |
| [NInferno int8](../engines/ninferno-int8.md) | off, long answers | – | – | ×1.00 (1.00–1.00) · 5/8 | **×1.00** (1.00–1.00) · 4/8 | ×1.00 (0.99–1.01) · 4/8 |
| [NInferno int8](../engines/ninferno-int8.md) | mtp ×3 | ×1.00 (0.99–1.00) · 4/7 | **×1.00** (1.00–1.00) · 2/7 | **×1.00** (0.99–1.00) · 1/7 | ×1.00 (0.99–1.01) · 4/8 | **×1.00** (0.99–1.02) · 4/8 |
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.04 (0.77–1.09) · 7/9 | ×1.10 (0.86–1.69) · 8/9 | ×1.17 (1.10–1.86) · 9/9 | ×1.60 (1.27–1.97) · 9/9 | ×2.28 (2.05–2.58) · 6/6 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 4 bits | **×0.90** (0.84–0.94) · 0/3 | ×1.21 (1.16–1.82) · 3/3 | ×1.26 (1.18–1.84) · 3/3 | ×1.82 (1.59–1.92) · 3/3 | ×2.24 (1.97–2.47) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 8 bits | ×1.06 (0.89–1.10) · 3/4 | ×1.26 (1.01–1.91) · 4/4 | ×1.23 (1.11–1.85) · 4/4 | ×1.72 (1.42–1.93) · 4/4 | ×2.33 (2.26–2.52) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, batch 512 | – | – | – | – | ×1.45 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 2048 | – | – | – | – | ×1.96 (1.72–2.27) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 8192 | – | – | ×1.45 (1.11–1.80) · 2/2 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.16 (1.09–1.82) · 9/9 | ×1.56 (1.27–1.93) · 9/9 | ×2.21 (1.88–2.52) · 6/6 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 4 bits | – | – | ×1.26 (1.18–1.83) · 3/3 | ×1.81 (1.59–1.91) · 3/3 | ×2.45 (1.97–2.45) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 8 bits | – | – | ×1.22 (1.11–1.84) · 4/4 | ×1.72 (1.41–1.92) · 4/4 | ×2.48 (2.10–2.75) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, batch 512 | – | – | – | – | ×1.72 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 2048 | – | – | – | – | ×2.04 (1.71–2.16) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 8192 | – | – | ×1.45 (1.11–1.80) · 2/2 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.16 (1.10–1.18) · 6/6 | ×1.36 (1.19–1.48) · 6/6 | ×1.66 (1.44–1.79) · 6/6 | ×1.59 (1.48–1.90) · 7/7 | ×1.86 (1.68–2.22) · 6/6 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, context 2048 | – | – | ×1.31 · 1/1 | – | ×1.52 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, context 8192 | – | – | ×1.31 · 1/1 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.11 (0.97–1.18) · 6/7 | ×1.23 (0.96–1.54) · 6/7 | ×1.20 (1.10–1.57) · 7/7 | ×2.55 (1.69–2.99) · 7/7 | ×3.76 (3.46–4.27) · 5/5 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 4 bits | **×0.95** (0.91–0.97) · 0/3 | ×1.61 (1.42–1.87) · 3/3 | ×1.29 (1.20–1.83) · 3/3 | ×2.96 (2.56–3.07) · 3/3 | ×4.20 (3.88–4.52) · 2/2 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 8 bits | ×1.10 (0.84–1.20) · 3/4 | ×1.66 (1.42–1.98) · 4/4 | ×1.26 (1.13–1.83) · 4/4 | ×2.78 (1.72–3.09) · 4/4 | ×3.92 (2.42–4.59) · 3/3 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, context 2048 | – | – | – | – | ×2.36 · 1/1 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, context 8192 | – | – | ×1.46 (1.13–1.80) · 2/2 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×2.13 (1.99–2.59) · 6/6 | ×1.64 (1.35–1.71) · 6/6 | ×1.93 (1.52–2.16) · 6/6 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.04 (0.88–1.07) · 7/9 | ×1.12 (0.86–1.66) · 8/9 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 4 bits | **×0.90** (0.84–0.94) · 0/3 | ×1.23 (1.17–1.84) · 3/3 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 8 bits | ×1.06 (0.89–1.11) · 3/4 | ×1.28 (1.00–1.93) · 3/4 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.18 (1.09–1.59) · 8/8 | ×1.61 (1.40–2.53) · 9/9 | ×2.28 (2.16–2.57) · 6/6 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 4 bits | – | – | ×1.56 (1.27–1.84) · 2/2 | ×1.91 (1.64–1.93) · 3/3 | ×2.43 (1.99–2.86) · 2/2 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 8 bits | – | – | ×1.24 (1.11–1.84) · 4/4 | ×1.80 (1.64–1.94) · 4/4 | ×2.91 · 1/1 |
| [Ollama](../engines/ollama.md) | off, long answers, context 8192 | – | – | ×1.13 · 1/1 | – | – |
| [vLLM](../engines/vllm.md) | off | ×3.77 · 1/1 | ×1.75 · 1/1 | ×1.09 · 1/1 | **×0.95** (0.94–0.96) · 0/2 | **×0.60** (0.58–0.62) · 0/2 |
| [vLLM](../engines/vllm.md) | off, context 2048 | – | – | ×1.10 · 1/1 | – | – |
| [vLLM](../engines/vllm.md) | off, context 8192 | – | – | ×1.09 (1.08–1.10) · 2/2 | – | – |

## [Qwen3.8-27B](../models/qwen3.8-27b.md)

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 46.1 | 25.6 ×1.80 | 25.6 ×1.80 |
| C=1 long answers (context 8192) | 45.8 | 25.5 ×1.80 |  |
| C=8 (context 2048) | 143 | 72.9 ×1.96 |  |
| C=8 long answers (context 2048) | 141 | 65.4 ×2.16 |  |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 663 | 181 ×3.67 | 668 **×0.99** | 637 ×1.04 | 650 ×1.02 |
| Decode @24K | 40.3 | 19.4 ×2.07 | 40.6 **×0.99** | 23.8 ×1.69 | 24.3 ×1.66 |
| C=1 | 46.4 | 22.1 ×2.10 | 46.5 **×1.00** | 25.0 ×1.86 |  |
| C=1 long answers | 46.2 | 21.9 ×2.11 | 46.3 **×1.00** | 25.3 ×1.82 |  |
| C=4 | 119 | 78.3 ×1.51 | 119 **×1.00** | 60.1 ×1.97 |  |
| C=4 long answers | 118 | 76.8 ×1.54 | 118 **×1.00** | 61.2 ×1.93 | 46.7 ×2.53 |
| C=8 | 144 | 119 ×1.22 | 144 **×1.00** |  |  |
| C=8 long answers | 143 | 114 ×1.25 | 143 **×1.00** |  |  |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 683 | 659 ×1.04 | 641 ×1.06 | 657 ×1.04 |
| Decode @24K | 43.6 | 22.9 ×1.91 | 22.0 ×1.98 | 22.6 ×1.93 |
| C=1 | 47.3 | 25.6 ×1.85 | 25.8 ×1.83 |  |
| C=1 long answers | 46.8 | 25.5 ×1.84 |  | 25.4 ×1.84 |
| C=4 | 119 | 61.6 ×1.93 | 40.0 ×2.97 |  |
| C=4 long answers | 118 | 61.6 ×1.92 |  | 60.8 ×1.94 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 619 | 662 **×0.94** | 641 **×0.97** | 657 **×0.94** |
| Decode @24K | 41.3 | 22.7 ×1.82 | 22.1 ×1.87 | 22.4 ×1.84 |
| C=1 | 46.9 | 25.5 ×1.84 | 25.6 ×1.83 |  |
| C=1 long answers | 46.5 | 25.5 ×1.83 |  | 25.3 ×1.84 |
| C=4 | 118 | 61.7 ×1.92 | 39.9 ×2.96 |  |
| C=4 long answers | 118 | 61.4 ×1.91 |  | 60.9 ×1.93 |
| C=8 | 143 | 72.7 ×1.97 |  |  |
| C=8 long answers | 142 | 72.5 ×1.97 |  | 71.6 ×1.99 |

## [Qwen3.5-9B](../models/qwen3.5-9b.md)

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

## [Qwen3.5-4B](../models/qwen3.5-4b.md)

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,852 | 662 ×4.31 | 2,857 **×1.00** | 756 ×3.77 |
| Decode @24K | 109 | 46.0 ×2.37 | 109 **×1.00** | 62.5 ×1.75 |
| C=1 | 134 | 54.2 ×2.47 | 134 **×1.00** | 123 ×1.09 |
| C=4 | 411 | 201 ×2.04 | 411 **×1.00** | 436 **×0.94** |
| C=8 | 402 | 317 ×1.27 | 402 **×1.00** | 653 **×0.62** |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 133 | 123 ×1.08 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 3,459 | 1,068 ×3.24 | 3,502 **×0.99** | 3,270 ×1.06 | 2,931 ×1.18 | 3,267 ×1.06 |
| Decode @24K | 119 | 80.8 ×1.47 | 120 **×0.99** | 82.6 ×1.44 | 89.9 ×1.32 | 106 ×1.12 |
| C=1 | 150 | 111 ×1.35 | 151 **×0.99** | 121 ×1.23 | 116 ×1.29 |  |
| C=1 long answers | 150 | 110 ×1.36 | 150 **×1.00** | 122 ×1.23 |  | 121 ×1.23 |
| C=4 | 485 | 387 ×1.25 | 488 **×1.00** | 275 ×1.77 | 162 ×2.99 |  |
| C=4 long answers | 484 | 383 ×1.26 | 485 **×1.00** | 273 ×1.77 |  | 275 ×1.76 |
| C=8 | 719 | 589 ×1.22 | 726 **×0.99** | 279 ×2.58 | 168 ×4.27 |  |
| C=8 long answers | 711 | 576 ×1.23 | 721 **×0.99** | 282 ×2.52 |  | 276 ×2.57 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,683 | 3,345 ×1.10 | 3,079 ×1.20 | 3,319 ×1.11 |
| Decode @24K | 134 | 103 ×1.31 | 75.0 ×1.79 | 101 ×1.33 |
| C=1 | 154 | 121 ×1.27 | 118 ×1.31 |  |
| C=1 long answers | 153 | 121 ×1.26 |  | 120 ×1.28 |
| C=4 | 513 | 278 ×1.84 | 166 ×3.09 |  |
| C=4 long answers | 511 | 278 ×1.84 |  | 264 ×1.93 |
| C=8 | 782 | 311 ×2.52 | 170 ×4.59 |  |
| C=8 long answers | 773 | 282 ×2.75 |  | 266 ×2.91 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,842 | 3,382 **×0.84** | 3,132 **×0.91** | 3,381 **×0.84** |
| Decode @24K | 123 | 102 ×1.21 | 76.7 ×1.61 | 100 ×1.23 |
| C=1 | 151 | 120 ×1.26 | 117 ×1.29 |  |
| C=1 long answers | 151 | 120 ×1.26 |  | 119 ×1.27 |
| C=4 | 506 | 278 ×1.82 | 165 ×3.07 |  |
| C=4 long answers | 504 | 278 ×1.81 |  | 263 ×1.91 |
| C=8 | 767 | 311 ×2.47 | 170 ×4.52 |  |
| C=8 long answers | 760 | 310 ×2.45 |  | 265 ×2.86 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,456 | 1,062 ×3.26 | 3,467 **×1.00** | 2,936 ×1.18 | 1,335 ×2.59 |
| Decode @24K | 210 | 172 ×1.23 | 211 **×1.00** | 142 ×1.48 | 123 ×1.71 |
| C=1 | 273 | 220 ×1.24 | 274 **×1.00** | 158 ×1.73 | 126 ×2.16 |
| C=4 | 632 | 307 ×2.06 | 638 **×0.99** | 334 ×1.90 |  |
| C=8 | 788 | 457 ×1.73 | 792 **×1.00** | 354 ×2.22 |  |

## [Qwen3-8B](../models/qwen3-8b.md)

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 97.4 | 88.4 ×1.10 |
| C=1 (context 2048) | 97.5 | 88.6 ×1.10 |

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|
| C=4 | 296 | 116 ×2.55 | 309 **×0.96** |
| C=8 | 271 | 166 ×1.63 | 465 **×0.58** |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,571 | 670 ×2.35 | 1,627 **×0.97** | 1,627 **×0.97** | 1,645 **×0.95** |
| Decode @24K | 51.8 | 7.3 ×7.13 | 60.1 **×0.86** | 53.8 **×0.96** | 60.3 **×0.86** |
| C=1 | 99.8 | 75.8 ×1.32 | 91.0 ×1.10 | 90.4 ×1.10 |  |
| C=1 long answers | 99.9 | 75.1 ×1.33 | 91.5 ×1.09 |  | 91.4 ×1.09 |
| C=4 | 318 | 207 ×1.53 | 224 ×1.42 | 188 ×1.69 |  |
| C=4 long answers | 316 | 202 ×1.57 | 230 ×1.37 |  | 196 ×1.61 |
| C=8 | 490 | 270 ×1.81 |  |  |  |
| C=8 long answers | 486 | 261 ×1.86 |  |  |  |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=8 (context 2048) | 490 | 216 ×2.27 | 207 ×2.36 |
| C=8 long answers (context 2048) | 484 | 238 ×2.04 |  |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,529 | 1,727 **×0.89** | 1,816 **×0.84** | 1,712 **×0.89** |
| Decode @24K | 48.8 | 48.4 ×1.01 | 34.3 ×1.42 | 48.9 **×1.00** |
| C=1 | 99.8 | 89.7 ×1.11 | 87.9 ×1.13 |  |
| C=1 long answers | 99.6 | 89.9 ×1.11 |  | 89.6 ×1.11 |
| C=4 | 317 | 224 ×1.42 | 185 ×1.72 |  |
| C=4 long answers | 315 | 223 ×1.41 |  | 192 ×1.64 |
| C=8 | 488 | 210 ×2.33 | 201 ×2.42 |  |
| C=8 long answers | 483 | 230 ×2.10 |  |  |

## Not comparable

Measured, but left out of the comparison:

- Qwen3.5-9B, Qwen3.5-9B-Q4_K_M, speculation off, C=1 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.5-9B, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.5-9B, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.8-27B, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=1 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.8-27B, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=1 long answers (context 8192): Ollama wrote other than 512 tokens in 1 of 20 answers.

<sub>Measured 2026-11-27 – 2026-11-29 · [methodology](../../methodology.md)</sub>
