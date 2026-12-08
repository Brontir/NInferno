# Qwen3.6-35B-A3B on the RTX 5090

[RTX 5090](../../gpus/rtx5090.md) · [Qwen3.6-35B-A3B](../../models/qwen3.6-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 685 tok/s:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters
```

8 concurrent chats, 1,647 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-Q4_K_M | dflash ×3 | auto (int8) | fast | 24,095 | 642 | 685 | 1,320 | 1,647 | 2026-12-08 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-Q4_K_M | dflash ×7 | auto (int8) | fast | 23,991 | 621 | 655 | 1,181 | 1,352 | 2026-12-07 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-Q4_K_M | off | auto (int8) | fast | 24,386 | 374 | 394 | 1,055 | 1,355 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**AWQ** ([`cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 19,289 | 8,320 ×2.32 | 19,215 ×1.00 | 17,983 ×1.07 | 22,311 **×0.86** |
| Decode @24K | 258 | 217 ×1.18 | 257 ×1.00 | 205 ×1.26 | 231 ×1.12 |
| C=1 | 273 | 230 ×1.19 | 273 ×1.00 | 213 ×1.28 | 250 ×1.09 |
| C=4 | 793 | 702 ×1.13 | 793 **×1.00** | 651 ×1.22 | 826 **×0.96** |
| C=8 | 1,057 | 978 ×1.08 | 1,055 ×1.00 | 935 ×1.13 | 995 ×1.06 |

**AWQ** ([`cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| Prefill 24K | 18,876 | 17,816 ×1.06 |
| Decode @24K | 474 | 157 ×3.02 |
| C=1 | 503 | 385 ×1.31 |
| C=4 | 951 | 664 ×1.43 |
| C=8 | 1,277 | 404 ×3.16 |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 24,141 | 9,419 ×2.56 | 17,109 ×1.41 | 20,097 ×1.20 |
| Decode @24K | 395 | 293 ×1.35 | 366 ×1.08 | 270 ×1.46 |
| C=1 | 437 | 318 ×1.38 | 399 ×1.10 | 285 ×1.53 |
| C=4 | 1,038 | 883 ×1.18 | 1,010 ×1.03 | 820 ×1.27 |
| C=8 | 1,308 | 1,195 ×1.09 | 1,313 **×1.00** | 1,111 ×1.18 |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 436 | 293 ×1.49 |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 23,861 | 9,347 ×2.55 | 17,016 ×1.40 | 18,885 ×1.26 |
| Decode @24K | 645 | 562 ×1.15 | 648 **×1.00** | 164 ×3.93 |
| C=1 | 683 | 578 ×1.18 | 675 ×1.01 | 516 ×1.32 |
| C=4 | 1,312 | 981 ×1.34 | 1,388 **×0.95** | 1,228 ×1.07 |
| C=8 | 1,574 | 1,206 ×1.30 | 1,625 **×0.97** | 1,744 **×0.90** |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 683 | 524 ×1.30 |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| Prefill 24K | 23,437 | 20,060 ×1.17 |
| Decode @24K | 509 | 172 ×2.96 |
| C=1 | 580 | 522 ×1.11 |
| C=4 | 1,072 | 1,309 **×0.82** |
| C=8 | 1,409 | 1,142 ×1.23 |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 17,030 | 11,604 ×1.47 | 5,562 ×3.06 |
| Decode @24K | 635 | 368 ×1.72 | 253 ×2.51 |
| C=1 | 685 | 367 ×1.87 |  |
| C=4 | 1,344 | 671 ×2.00 |  |
| C=8 | 1,631 | 721 ×2.26 |  |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 20,884 | 8,020 ×2.60 | 20,868 ×1.00 | 12,962 ×1.61 | 5,748 ×3.63 |
| Decode @24K | 625 | 526 ×1.19 | 625 ×1.00 | 361 ×1.73 | 257 ×2.43 |
| C=1 | 691 | 557 ×1.24 | 690 ×1.00 | 371 ×1.87 |  |
| C=4 | 1,285 | 776 ×1.66 | 1,278 ×1.01 | 686 ×1.87 |  |
| C=8 | 1,607 | 951 ×1.69 | 1,599 ×1.01 | 821 ×1.96 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx5090.md).

## Measurement

- NVIDIA GeForce RTX 5090: driver 615.71.09, power limit 575 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec dflash --draft-tokens 7 
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec dflash --draft-tokens 7 
--max-context 32768 --max-concurrency 8 --spec none
```
