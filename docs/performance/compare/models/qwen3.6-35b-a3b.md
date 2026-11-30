# Qwen3.6-35B-A3B: NInferno against other engines

[`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) · [all comparisons](../README.md) · [NInferno with this model](../../models/qwen3.6-35b-a3b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×2.54 (1.47–3.17) · 12/12 | ×1.22 (1.09–3.63) · 12/12 | ×1.20 (1.11–3.09) · 12/12 | ×1.18 (1.09–1.22) · 9/9 | ×1.12 (1.08–1.18) · 9/9 |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×1.18 (1.11–1.27) · 7/7 | ×1.18 (1.09–1.23) · 7/7 | ×1.13 (1.11–1.18) · 7/7 |
| [NInferno exact](../engines/ninferno-exact.md) | mtp ×3 | ×2.53 (2.26–3.19) · 8/8 | ×1.15 (1.07–2.16) · 8/8 | ×1.18 (1.08–2.65) · 8/8 | ×1.61 (1.34–1.91) · 6/6 | ×1.70 (1.30–1.91) · 6/6 |
| [NInferno int8](../engines/ninferno-int8.md) | off | **×1.00** (0.57–1.41) · 4/12 | **×1.00** (1.00–1.08) · 5/12 | **×1.00** (0.99–1.10) · 4/12 | ×1.00 (1.00–1.03) · 5/9 | ×1.00 (1.00–1.00) · 5/9 |
| [NInferno int8](../engines/ninferno-int8.md) | off, long answers | – | – | **×1.00** (1.00–1.00) · 3/7 | **×1.00** (1.00–1.00) · 3/7 | ×1.00 (1.00–1.00) · 4/7 |
| [NInferno int8](../engines/ninferno-int8.md) | mtp ×3 | **×1.00** (0.99–1.40) · 3/8 | **×1.00** (1.00–1.00) · 4/8 | ×1.00 (1.00–1.01) · 5/8 | **×1.00** (0.95–1.01) · 2/6 | ×1.00 (0.97–1.02) · 4/6 |
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.23 (0.45–1.41) · 15/16 | ×1.36 (1.10–1.44) · 16/16 | ×1.40 (1.10–1.49) · 16/16 | ×1.45 (1.11–1.87) · 16/16 | ×1.63 (1.16–2.11) · 14/14 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 4 bits | ×1.08 (0.92–1.15) · 2/3 | ×1.63 (1.56–1.70) · 3/3 | ×1.41 (1.30–1.50) · 3/3 | ×1.43 (1.19–1.57) · 3/3 | ×1.45 (1.35–1.62) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 8 bits | ×1.27 (1.15–1.34) · 3/3 | ×1.51 (1.43–1.64) · 3/3 | ×1.40 (1.28–1.51) · 3/3 | ×1.42 (1.18–1.53) · 3/3 | ×1.44 (1.33–1.63) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 2048 | – | – | – | – | ×1.50 (1.32–1.68) · 2/2 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 8192 | – | – | ×1.31 (1.26–1.36) · 2/2 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.42 (1.09–1.52) · 16/16 | ×1.45 (1.11–1.87) · 16/16 | ×1.70 (1.16–2.07) · 14/14 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 4 bits | – | – | ×1.42 (1.29–1.49) · 3/3 | ×1.43 (1.21–1.54) · 3/3 | ×1.46 (1.21–1.66) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 8 bits | – | – | ×1.40 (1.28–1.51) · 3/3 | ×1.42 (1.20–1.54) · 3/3 | ×1.47 (1.37–1.70) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 2048 | – | – | – | – | ×1.32 (1.19–1.45) · 2/2 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 8192 | – | – | ×1.30 (1.26–1.35) · 2/2 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.33 (0.48–1.61) · 8/9 | ×1.54 (0.79–1.73) · 8/9 | ×1.60 (1.12–1.87) · 9/9 | ×1.57 (0.99–2.00) · 8/9 | ×1.96 (0.78–2.39) · 4/5 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, batch 512 | – | – | – | – | ×1.80 (1.63–2.18) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, context 2048 | – | – | – | – | ×1.63 (1.34–1.91) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, context 8192 | – | – | ×1.56 (1.43–1.65) · 4/4 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.63 (1.02–2.41) · 14/14 | ×1.42 (1.16–1.74) · 14/14 | ×1.47 (1.23–1.69) · 5/5 | ×2.98 (2.11–4.03) · 4/4 | ×3.55 (2.39–4.59) · 5/5 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 4 bits | ×1.47 · 1/1 | ×1.55 · 1/1 | – | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 8 bits | ×1.65 · 1/1 | ×1.52 · 1/1 | – | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×3.06 (1.21–3.63) · 5/5 | ×2.24 (1.13–2.51) · 5/5 | – | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.24 (0.46–1.39) · 13/14 | ×1.40 (1.12–1.45) · 14/14 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 4 bits | ×1.12 (0.92–1.17) · 2/3 | ×1.65 (1.63–1.73) · 3/3 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 8 bits | ×1.30 (1.18–1.39) · 3/3 | ×1.55 (1.52–1.68) · 3/3 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.45 (1.12–1.53) · 14/14 | ×2.63 (1.12–4.22) · 14/14 | ×3.29 (1.18–5.05) · 14/14 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 4 bits | – | – | ×1.48 (1.30–1.53) · 3/3 | ×2.23 (1.57–3.10) · 3/3 | ×3.44 · 1/1 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 8 bits | – | – | ×1.49 (1.32–1.56) · 3/3 | ×2.37 (1.61–3.14) · 2/2 | ×3.55 · 1/1 |
| [vLLM](../engines/vllm.md) | off | ×1.14 (1.07–1.20) · 2/2 | ×1.36 (1.26–1.46) · 2/2 | ×1.41 (1.28–1.53) · 2/2 | ×1.24 (1.22–1.27) · 2/2 | ×1.15 (1.13–1.18) · 2/2 |
| [vLLM](../engines/vllm.md) | off, context 8192 | – | – | ×1.49 · 1/1 | – | – |
| [vLLM](../engines/vllm.md) | dflash ×7 | ×1.11 (1.06–1.17) · 2/2 | ×2.99 (2.96–3.02) · 2/2 | ×1.21 (1.11–1.31) · 2/2 | ×1.13 (0.82–1.43) · 1/2 | ×2.20 (1.23–3.16) · 2/2 |
| [vLLM](../engines/vllm.md) | mtp ×3 | ×1.26 · 1/1 | ×3.93 · 1/1 | ×1.32 · 1/1 | ×1.07 · 1/1 | **×0.90** · 0/1 |
| [vLLM](../engines/vllm.md) | mtp ×3, context 8192 | – | – | ×1.30 · 1/1 | – | – |
| [SGLang](../engines/sglang.md) | off | **×0.86** · 0/1 | ×1.12 · 1/1 | ×1.09 · 1/1 | **×0.96** · 0/1 | ×1.06 · 1/1 |

## [RTX 5090](../gpus/rtx5090.md)

**AWQ** ([`cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 19,289 | 8,320 ×2.32 | 19,215 ×1.00 | 17,983 ×1.07 | 22,311 **×0.86** |
| Decode @24K | 258 | 217 ×1.18 | 257 ×1.00 | 205 ×1.26 | 231 ×1.12 |
| C=1 | 273 | 230 ×1.19 | 273 ×1.00 | 213 ×1.28 | 250 ×1.09 |
| C=4 | 793 | 702 ×1.13 | 793 **×1.00** | 651 ×1.22 | 826 **×0.96** |
| C=8 | 1,057 | 978 ×1.08 | 1,055 ×1.00 | 935 ×1.13 | 995 ×1.06 |

**AWQ** ([`cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| Prefill 24K | 18,876 | 17,816 ×1.06 |
| Decode @24K | 474 | 157 ×3.02 |
| C=1 | 503 | 385 ×1.31 |
| C=4 | 951 | 664 ×1.43 |
| C=8 | 1,277 | 404 ×3.16 |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 24,141 | 9,419 ×2.56 | 17,109 ×1.41 | 20,097 ×1.20 |
| Decode @24K | 395 | 293 ×1.35 | 366 ×1.08 | 270 ×1.46 |
| C=1 | 437 | 318 ×1.38 | 399 ×1.10 | 285 ×1.53 |
| C=4 | 1,038 | 883 ×1.18 | 1,010 ×1.03 | 820 ×1.27 |
| C=8 | 1,308 | 1,195 ×1.09 | 1,313 **×1.00** | 1,111 ×1.18 |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 436 | 293 ×1.49 |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 23,861 | 9,347 ×2.55 | 17,016 ×1.40 | 18,885 ×1.26 |
| Decode @24K | 645 | 562 ×1.15 | 648 **×1.00** | 164 ×3.93 |
| C=1 | 683 | 578 ×1.18 | 675 ×1.01 | 516 ×1.32 |
| C=4 | 1,312 | 981 ×1.34 | 1,388 **×0.95** | 1,228 ×1.07 |
| C=8 | 1,574 | 1,206 ×1.30 | 1,625 **×0.97** | 1,744 **×0.90** |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 683 | 524 ×1.30 |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| Prefill 24K | 23,437 | 20,060 ×1.17 |
| Decode @24K | 509 | 172 ×2.96 |
| C=1 | 580 | 522 ×1.11 |
| C=4 | 1,072 | 1,309 **×0.82** |
| C=8 | 1,409 | 1,142 ×1.23 |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 18,633 | 14,402 ×1.29 | 8,616 ×2.16 | 14,070 ×1.32 |
| Decode @24K | 372 | 266 ×1.40 | 214 ×1.74 | 258 ×1.44 |
| C=1 | 412 | 288 ×1.43 | 244 ×1.69 |  |
| C=1 long answers | 410 | 287 ×1.43 |  | 273 ×1.50 |
| C=4 | 1,157 | 618 ×1.87 | 287 ×4.03 |  |
| C=4 long answers | 1,166 | 622 ×1.87 |  | 302 ×3.85 |
| C=8 | 1,402 | 699 ×2.00 | 305 ×4.59 |  |
| C=8 long answers | 1,432 | 802 ×1.79 |  | 305 ×4.69 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 17,236 | 13,586 ×1.27 | 8,454 ×2.04 | 13,190 ×1.31 |
| Decode @24K | 341 | 242 ×1.41 | 207 ×1.65 | 238 ×1.44 |
| C=1 | 373 | 260 ×1.44 |  |  |
| C=1 long answers | 373 | 260 ×1.43 |  | 252 ×1.48 |
| C=4 | 1,053 | 585 ×1.80 |  |  |
| C=4 long answers | 1,066 | 581 ×1.83 |  | 252 ×4.22 |
| C=8 | 1,280 | 750 ×1.71 |  |  |
| C=8 long answers | 1,308 | 757 ×1.73 |  | 261 ×5.01 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 17,030 | 11,604 ×1.47 | 5,562 ×3.06 |
| Decode @24K | 635 | 368 ×1.72 | 253 ×2.51 |
| C=1 | 685 | 367 ×1.87 |  |
| C=4 | 1,344 | 671 ×2.00 |  |
| C=8 | 1,631 | 721 ×2.26 |  |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 20,979 | 8,083 ×2.60 | 20,985 **×1.00** | 14,899 ×1.41 | 8,720 ×2.41 | 15,122 ×1.39 |
| Decode @24K | 341 | 272 ×1.25 | 341 ×1.00 | 252 ×1.36 | 197 ×1.74 | 247 ×1.38 |
| C=1 | 375 | 296 ×1.27 | 375 **×1.00** | 269 ×1.39 |  |  |
| C=1 long answers | 374 | 294 ×1.27 | 374 ×1.00 | 262 ×1.43 |  | 262 ×1.43 |
| C=4 | 986 | 813 ×1.21 | 986 **×1.00** | 543 ×1.81 |  |  |
| C=4 long answers | 1,001 | 821 ×1.22 | 1,001 ×1.00 | 557 ×1.80 |  | 250 ×4.01 |
| C=8 | 1,252 | 1,083 ×1.16 | 1,250 ×1.00 | 631 ×1.98 |  |  |
| C=8 long answers | 1,291 | 1,109 ×1.16 | 1,288 ×1.00 | 729 ×1.77 |  | 256 ×5.05 |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 20,884 | 8,020 ×2.60 | 20,868 ×1.00 | 12,962 ×1.61 | 5,748 ×3.63 |
| Decode @24K | 625 | 526 ×1.19 | 625 ×1.00 | 361 ×1.73 | 257 ×2.43 |
| C=1 | 691 | 557 ×1.24 | 690 ×1.00 | 371 ×1.87 |  |
| C=4 | 1,285 | 776 ×1.66 | 1,278 ×1.01 | 686 ×1.87 |  |
| C=8 | 1,607 | 951 ×1.69 | 1,599 ×1.01 | 821 ×1.96 |  |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 9,331 | 7,756 ×1.20 | 5,731 ×1.63 | 7,705 ×1.21 |
| Decode @24K | 251 | 185 ×1.36 | 177 ×1.42 | 182 ×1.38 |
| C=1 | 290 | 206 ×1.41 | 197 ×1.47 |  |
| C=1 long answers | 289 | 204 ×1.42 |  | 199 ×1.45 |
| C=4 | 679 | 472 ×1.44 | 238 ×2.85 |  |
| C=4 long answers | 688 | 475 ×1.45 |  | 262 ×2.62 |
| C=8 | 781 | 595 ×1.31 | 254 ×3.07 |  |
| C=8 long answers | 800 | 515 ×1.55 |  | 271 ×2.95 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 8,770 | 3,420 ×2.56 | 8,776 **×1.00** | 7,230 ×1.21 | 5,505 ×1.59 | 7,148 ×1.23 |
| Decode @24K | 229 | 206 ×1.11 | 229 **×1.00** | 163 ×1.41 | 165 ×1.38 | 159 ×1.44 |
| C=1 | 257 | 224 ×1.15 | 260 **×0.99** | 178 ×1.44 |  |  |
| C=1 long answers | 259 | 222 ×1.17 | 259 **×1.00** | 177 ×1.46 |  | 172 ×1.50 |
| C=4 | 630 | 533 ×1.18 | 630 ×1.00 | 428 ×1.47 |  |  |
| C=4 long answers | 636 | 539 ×1.18 | 637 **×1.00** | 425 ×1.50 |  | 207 ×3.08 |
| C=8 | 746 | 670 ×1.11 | 748 **×1.00** | 463 ×1.61 |  |  |
| C=8 long answers | 777 | 692 ×1.12 | 776 ×1.00 | 465 ×1.67 |  | 200 ×3.88 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 9,351 | 7,339 ×1.27 | 5,671 ×1.65 | 7,214 ×1.30 |
| Decode @24K | 247 | 151 ×1.64 | 163 ×1.52 | 147 ×1.68 |
| C=1 | 264 | 175 ×1.51 |  |  |
| C=1 long answers | 263 | 174 ×1.51 |  | 169 ×1.56 |
| C=4 | 654 | 426 ×1.53 |  |  |
| C=4 long answers | 662 | 430 ×1.54 |  | 211 ×3.14 |
| C=8 | 746 | 459 ×1.63 |  |  |
| C=8 long answers | 778 | 529 ×1.47 |  | 219 ×3.55 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 8,466 | 7,381 ×1.15 | 5,742 ×1.47 | 7,263 ×1.17 |
| Decode @24K | 254 | 150 ×1.70 | 165 ×1.55 | 147 ×1.73 |
| C=1 | 263 | 175 ×1.50 |  |  |
| C=1 long answers | 262 | 176 ×1.49 |  | 171 ×1.53 |
| C=4 | 653 | 417 ×1.57 |  |  |
| C=4 long answers | 662 | 429 ×1.54 |  | 214 ×3.10 |
| C=8 | 749 | 462 ×1.62 |  |  |
| C=8 long answers | 774 | 465 ×1.66 |  | 225 ×3.44 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 8,711 | 3,390 ×2.57 | 8,717 **×1.00** | 6,561 ×1.33 |
| Decode @24K | 401 | 356 ×1.13 | 402 **×1.00** | 258 ×1.56 |
| C=1 | 434 | 374 ×1.16 | 434 **×1.00** | 270 ×1.60 |
| C=4 | 751 | 393 ×1.91 | 751 **×1.00** | 492 ×1.53 |
| C=8 | 912 | 479 ×1.90 | 908 ×1.00 |  |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 433 | 269 ×1.61 |
| C=8 (context 2048) | 871 | 519 ×1.68 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 912 | 561 ×1.63 |

## [RTX 4090](../gpus/rtx4090.md)

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 14,906 | 11,719 ×1.27 | 7,553 ×1.97 | 11,520 ×1.29 |
| Decode @24K | 276 | 192 ×1.44 | 181 ×1.52 | 190 ×1.45 |
| C=1 | 321 | 215 ×1.49 | 201 ×1.59 |  |
| C=1 long answers | 320 | 211 ×1.52 |  | 210 ×1.53 |
| C=4 | 786 | 469 ×1.67 |  |  |
| C=4 long answers | 794 | 466 ×1.70 |  | 274 ×2.90 |
| C=8 | 1,003 | 476 ×2.11 | 245 ×4.09 |  |
| C=8 long answers | 1,025 | 570 ×1.80 |  | 270 ×3.80 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 14,148 | 11,270 ×1.26 | 7,369 ×1.92 | 11,052 ×1.28 |
| Decode @24K | 246 | 175 ×1.41 | 171 ×1.44 | 174 ×1.41 |
| C=1 | 282 | 192 ×1.47 |  |  |
| C=1 long answers | 281 | 189 ×1.49 |  | 191 ×1.47 |
| C=4 | 694 | 432 ×1.61 |  |  |
| C=4 long answers | 702 | 435 ×1.61 |  | 238 ×2.95 |
| C=8 | 899 | 448 ×2.01 |  |  |
| C=8 long answers | 917 | 533 ×1.72 |  | 252 ×3.64 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 13,981 | 9,599 ×1.46 | 4,221 ×3.31 |
| Decode @24K | 453 | 272 ×1.67 | 203 ×2.24 |
| C=1 | 486 | 274 ×1.78 |  |
| C=4 | 973 | 491 ×1.98 |  |
| C=8 | 1,269 | 531 ×2.39 |  |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 15,752 | 6,614 ×2.38 | 15,788 **×1.00** | 12,124 ×1.30 | 7,421 ×2.12 | 11,694 ×1.35 |
| Decode @24K | 227 | 204 ×1.11 | 227 **×1.00** | 170 ×1.34 | 159 ×1.43 | 167 ×1.36 |
| C=1 | 258 | 219 ×1.17 | 258 **×1.00** | 184 ×1.40 |  |  |
| C=1 long answers | 258 | 219 ×1.18 | 257 ×1.00 | 185 ×1.39 |  | 182 ×1.42 |
| C=4 | 585 | 530 ×1.10 | 584 ×1.00 | 386 ×1.52 |  |  |
| C=4 long answers | 593 | 536 ×1.11 | 593 **×1.00** | 393 ×1.51 |  | 226 ×2.63 |
| C=8 | 817 | 712 ×1.15 | 816 ×1.00 | 400 ×2.04 |  |  |
| C=8 long answers | 847 | 731 ×1.16 | 847 ×1.00 | 408 ×2.07 |  | 224 ×3.78 |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 15,542 | 6,591 ×2.36 | 15,585 **×1.00** | 10,242 ×1.52 |
| Decode @24K | 402 | 378 ×1.07 | 403 **×1.00** | 262 ×1.54 |
| C=1 | 446 | 388 ×1.15 | 447 **×1.00** | 269 ×1.66 |
| C=4 | 866 | 583 ×1.48 | 864 ×1.00 | 488 ×1.77 |
| C=8 | 1,137 | 729 ×1.56 | 1,142 **×1.00** |  |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 445 | 271 ×1.65 |
| C=8 (context 2048) | 1,100 | 576 ×1.91 |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 1,139 | 522 ×2.18 |

## [RTX 4070 Ti](../gpus/rtx4070ti.md)

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,565 | 2,973 ×2.54 | 7,567 **×1.00** | 6,027 ×1.26 |
| Decode @24K | 166 | 148 ×1.12 | 166 **×1.00** | 128 ×1.30 |
| C=1 | 199 | 167 ×1.19 | 199 **×1.00** | 146 ×1.36 |
| C=1 long answers | 199 | 166 ×1.20 | 199 **×1.00** | 146 ×1.36 |
| C=4 | 481 | 393 ×1.22 | 481 ×1.00 | 335 ×1.44 |
| C=4 long answers | 487 | 397 ×1.23 | 486 ×1.00 | 341 ×1.43 |
| C=8 | 608 | 513 ×1.18 | 606 ×1.00 |  |
| C=8 long answers | 623 | 527 ×1.18 | 623 **×1.00** |  |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 199 | 146 ×1.36 |
| C=1 long answers (context 8192) | 199 | 147 ×1.35 |
| C=8 (context 2048) | 609 | 363 ×1.68 |
| C=8 long answers (context 2048) | 624 | 430 ×1.45 |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 8,109 | 6,065 ×1.34 | 5,842 ×1.39 |
| Decode @24K | 180 | 126 ×1.43 | 119 ×1.52 |
| C=1 | 204 | 145 ×1.40 |  |
| C=1 long answers | 203 | 145 ×1.40 | 136 ×1.49 |
| C=4 | 478 | 337 ×1.42 |  |
| C=4 long answers | 482 | 340 ×1.42 |  |
| C=8 | 604 | 420 ×1.44 |  |
| C=8 long answers | 620 | 365 ×1.70 |  |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 6,588 | 6,124 ×1.08 | 5,879 ×1.12 |
| Decode @24K | 194 | 124 ×1.56 | 119 ×1.63 |
| C=1 | 204 | 145 ×1.41 |  |
| C=1 long answers | 204 | 144 ×1.42 | 138 ×1.48 |
| C=4 | 483 | 338 ×1.43 |  |
| C=4 long answers | 487 | 340 ×1.43 | 219 ×2.23 |
| C=8 | 610 | 420 ×1.45 |  |
| C=8 long answers | 624 | 429 ×1.46 |  |

## [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md)

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,519 | 3,636 ×1.24 | 3,028 ×1.49 | 3,585 ×1.26 |
| Decode @24K | 104 | 83.5 ×1.24 | 87.7 ×1.18 | 83.0 ×1.25 |
| C=1 | 125 | 96.8 ×1.29 | 102 ×1.23 |  |
| C=1 long answers | 124 | 96.8 ×1.29 |  | 95.5 ×1.30 |
| C=4 | 292 | 235 ×1.24 | 139 ×2.11 |  |
| C=4 long answers | 294 | 237 ×1.24 |  | 185 ×1.59 |
| C=8 | 356 | 243 ×1.47 | 149 ×2.39 |  |
| C=8 long answers | 363 | 282 ×1.29 |  | 172 ×2.11 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 4,238 | 1,875 ×2.26 | 4,237 ×1.00 | 3,487 ×1.22 | 2,942 ×1.44 | 3,453 ×1.23 |
| Decode @24K | 91.2 | 83.9 ×1.09 | 91.2 ×1.00 | 74.1 ×1.23 | 78.6 ×1.16 | 73.7 ×1.24 |
| C=1 | 107 | 96.0 ×1.11 | 107 ×1.00 | 84.0 ×1.27 |  |  |
| C=1 long answers | 106 | 95.7 ×1.11 | 106 **×1.00** | 83.8 ×1.27 |  | 83.3 ×1.28 |
| C=4 | 258 | 236 ×1.09 | 258 **×1.00** | 206 ×1.25 |  |  |
| C=4 long answers | 261 | 239 ×1.09 | 261 **×1.00** | 209 ×1.25 |  | 157 ×1.66 |
| C=8 | 339 | 303 ×1.12 | 340 **×1.00** | 220 ×1.54 |  |  |
| C=8 long answers | 347 | 311 ×1.12 | 348 **×1.00** | 254 ×1.37 |  | 169 ×2.05 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 185 | 129 ×1.43 |
| C=8 (context 2048) | 427 | 319 ×1.34 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,203 | 1,857 ×2.26 | 4,205 **×1.00** | 3,260 ×1.29 |
| Decode @24K | 169 | 155 ×1.09 | 169 ×1.00 | 122 ×1.38 |
| C=1 | 185 | 172 ×1.08 | 185 ×1.00 | 129 ×1.44 |
| C=4 | 341 | 219 ×1.56 | 341 **×1.00** | 264 ×1.29 |
| C=8 | 450 | 265 ×1.70 | 443 ×1.02 |  |

## [RTX 3090](../gpus/rtx3090.md)

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,809 | 6,138 ×1.11 | 4,678 ×1.46 | 6,080 ×1.12 |
| Decode @24K | 215 | 156 ×1.37 | 152 ×1.41 | 153 ×1.41 |
| C=1 | 239 | 169 ×1.42 | 166 ×1.44 |  |
| C=1 long answers | 239 | 167 ×1.43 |  | 164 ×1.45 |
| C=4 | 539 | 371 ×1.45 | 174 ×3.11 |  |
| C=4 long answers | 545 | 376 ×1.45 |  | 263 ×2.07 |
| C=8 | 650 | 395 ×1.65 | 183 ×3.55 |  |
| C=8 long answers | 667 | 458 ×1.46 |  | 287 ×2.33 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,450 | 5,892 ×1.09 | 4,545 ×1.42 | 5,770 ×1.12 |
| Decode @24K | 198 | 142 ×1.39 | 142 ×1.39 | 140 ×1.41 |
| C=1 | 217 | 152 ×1.43 |  |  |
| C=1 long answers | 217 | 153 ×1.42 |  | 149 ×1.45 |
| C=4 | 492 | 345 ×1.43 |  |  |
| C=4 long answers | 500 | 350 ×1.43 |  | 224 ×2.23 |
| C=8 | 594 | 396 ×1.50 |  |  |
| C=8 long answers | 617 | 314 ×1.96 |  | 225 ×2.74 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 6,409 | 5,427 ×1.18 | 3,322 ×1.93 |
| Decode @24K | 337 | 230 ×1.47 | 158 ×2.13 |
| C=1 | 349 | 225 ×1.55 |  |
| C=4 | 640 | 407 ×1.57 |  |
| C=8 | 769 | 494 ×1.56 |  |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 7,582 | 2,989 ×2.54 | 7,563 ×1.00 | 6,360 ×1.19 | 4,672 ×1.62 | 6,413 ×1.18 |
| Decode @24K | 189 | 159 ×1.18 | 189 **×1.00** | 148 ×1.27 | 139 ×1.36 | 148 ×1.28 |
| C=1 | 207 | 171 ×1.21 | 207 ×1.00 | 159 ×1.30 |  |  |
| C=1 long answers | 207 | 170 ×1.22 | 207 ×1.00 | 160 ×1.29 |  | 158 ×1.31 |
| C=4 | 491 | 418 ×1.18 | 491 ×1.00 | 344 ×1.43 |  |  |
| C=4 long answers | 499 | 422 ×1.18 | 499 **×1.00** | 346 ×1.44 |  | 224 ×2.23 |
| C=8 | 612 | 549 ×1.12 | 611 ×1.00 | 415 ×1.47 |  |  |
| C=8 long answers | 634 | 562 ×1.13 | 634 ×1.00 | 420 ×1.51 |  | 225 ×2.82 |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 356 | 236 ×1.51 |
| C=8 (context 2048) | 778 | 494 ×1.57 |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,510 | 3,000 ×2.50 | 7,507 ×1.00 | 5,796 ×1.30 |
| Decode @24K | 337 | 293 ×1.15 | 337 ×1.00 | 232 ×1.45 |
| C=1 | 355 | 301 ×1.18 | 355 ×1.00 | 234 ×1.52 |
| C=4 | 647 | 341 ×1.90 | 655 **×0.99** | 437 ×1.48 |
| C=8 | 799 | 419 ×1.91 | 794 ×1.01 |  |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 796 | 441 ×1.80 |

## [RTX 3060](../gpus/rtx3060.md)

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,714 | 949 ×2.86 | 2,721 **×1.00** | 2,457 ×1.10 |
| Decode @24K | 99.8 | 79.3 ×1.26 | 99.7 ×1.00 | 80.3 ×1.24 |
| C=1 | 113 | 100 ×1.13 | 113 ×1.00 | 89.2 ×1.27 |
| C=1 long answers | 113 | 99.4 ×1.13 | 113 **×1.00** | 89.8 ×1.26 |
| C=4 | 237 | 203 ×1.16 | 237 **×1.00** | 200 ×1.18 |
| C=4 long answers | 241 | 206 ×1.17 | 240 ×1.00 | 201 ×1.20 |
| C=8 | 274 | 247 ×1.11 | 275 **×1.00** |  |
| C=8 long answers | 283 | 255 ×1.11 | 284 **×1.00** |  |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 113 | 89.6 ×1.26 |
| C=1 long answers (context 8192) | 112 | 89.5 ×1.26 |
| C=8 (context 2048) | 274 | 208 ×1.32 |
| C=8 long answers (context 2048) | 283 | 238 ×1.19 |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,866 | 2,483 ×1.15 | 2,432 ×1.18 |
| Decode @24K | 106 | 70.5 ×1.51 | 68.4 ×1.55 |
| C=1 | 114 | 89.2 ×1.28 |  |
| C=1 long answers | 114 | 89.0 ×1.28 | 86.5 ×1.32 |
| C=4 | 236 | 199 ×1.18 |  |
| C=4 long answers | 239 | 198 ×1.20 | 148 ×1.61 |
| C=8 | 274 | 205 ×1.33 |  |
| C=8 long answers | 282 | 206 ×1.37 |  |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,283 | 2,491 **×0.92** | 2,470 **×0.92** |
| Decode @24K | 112 | 68.6 ×1.63 | 67.8 ×1.65 |
| C=1 | 115 | 88.6 ×1.30 |  |
| C=1 long answers | 115 | 89.0 ×1.29 | 88.1 ×1.30 |
| C=4 | 237 | 200 ×1.19 |  |
| C=4 long answers | 240 | 199 ×1.21 | 153 ×1.57 |
| C=8 | 276 | 205 ×1.35 |  |
| C=8 long answers | 284 | 234 ×1.21 |  |

## [Quadro GV100](../gpus/quadro-gv100.md)

**AWQ** ([`cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 656 | 446 ×1.47 | 1,154 **×0.57** |
| Decode @24K | 81.8 | 29.0 ×2.82 | 81.8 **×1.00** |
| C=1 | 84.7 | 36.7 ×2.31 | 84.8 **×1.00** |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,009 | 437 ×2.31 | 1,019 **×0.99** |
| Decode @24K | 70.4 | 26.9 ×2.61 | 70.4 **×1.00** |
| C=1 | 72.0 | 33.8 ×2.13 | 72.0 **×1.00** |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,007 | 434 ×2.32 | 1,014 **×0.99** |
| Decode @24K | 93.5 | 50.4 ×1.85 | 93.5 **×1.00** |
| C=1 | 117 | 59.1 ×1.97 | 117 ×1.00 |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 1,363 | 429 ×3.17 | 1,367 **×1.00** | 3,029 **×0.45** | 1,339 ×1.02 | 2,931 **×0.46** |
| Decode @24K | 99.5 | 27.4 ×3.63 | 99.6 **×1.00** | 90.5 ×1.10 | 78.1 ×1.27 | 89.1 ×1.12 |
| C=1 | 106 | 34.1 ×3.09 | 106 **×1.00** | 96.4 ×1.10 |  |  |
| C=1 long answers | 105 |  |  | 96.4 ×1.09 |  | 94.4 ×1.12 |
| C=4 | 242 |  |  | 218 ×1.11 |  |  |
| C=4 long answers | 243 |  |  | 220 ×1.11 |  | 217 ×1.12 |
| C=8 | 285 |  |  | 246 ×1.16 |  |  |
| C=8 long answers | 287 |  |  | 248 ×1.16 |  | 244 ×1.18 |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,361 | 426 ×3.19 | 1,364 **×1.00** | 2,819 **×0.48** | 1,121 ×1.21 |
| Decode @24K | 114 | 52.6 ×2.16 | 113 ×1.00 | 145 **×0.79** | 101 ×1.13 |
| C=1 | 163 | 61.4 ×2.65 | 163 **×1.00** | 145 ×1.12 |  |
| C=4 | 245 |  |  | 249 **×0.99** |  |
| C=8 | 219 |  |  | 280 **×0.78** |  |

## Not comparable

Measured, but left out of the comparison:

- Quadro GV100, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation mtp ×3, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Quadro GV100, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Quadro GV100, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Quadro GV100, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 3090, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation mtp ×3, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 3090, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 3090, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 3090, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 3090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation mtp ×3, C=1 (context 8192): ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 3090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 3090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 4060 Ti 16 GB, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation mtp ×3, C=1 (context 8192): ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 4060 Ti 16 GB, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 4060 Ti 16 GB, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 4090, Qwen3.6-35B-A3B-UD-IQ2_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 4090, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation mtp ×3, C=1: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 4090, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 4090, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 4090, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 4090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 4090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 5070 Ti, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 5070 Ti, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 5070 Ti, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 5070 Ti, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 5070 Ti, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 5070 Ti, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 5070 Ti, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 5090, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation mtp ×3, C=1: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 5090, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 5090, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 5090, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 5090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation mtp ×3, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 5090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 5090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- RTX 5090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.

<sub>Measured 2026-11-27 – 2026-11-30 · [methodology](../../methodology.md)</sub>
