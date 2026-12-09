# Qwen3.5-9B on the RTX 4070 Ti

[RTX 4070 Ti](../../gpus/rtx4070ti.md) · [Qwen3.5-9B](../../models/qwen3.5-9b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 173 tok/s:

```bash
ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 594 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.5-9B-GGUF` Q4_K_M | dflash ×7 | auto (bf16/int8) | fast | 5,339 | 166 | 173 | 428 | 594 | 2026-12-07 |
| `unsloth/Qwen3.5-9B-GGUF` Q4_K_M | off | auto (int8) | fast | 5,699 | 81.8 | 86.9 | 283 | 394 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,295 | 2,139 ×2.01 | 4,301 **×1.00** |
| Decode @24K | 66.7 | 60.4 ×1.11 | 66.8 **×1.00** |
| C=1 | 73.9 | 66.0 ×1.12 | 74.0 **×1.00** |
| C=4 | 252 | 245 ×1.03 | 238 ×1.06 |
| C=8 | 399 | 386 ×1.03 | 380 ×1.05 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,267 | 2,106 ×2.03 | 4,267 ×1.00 |
| Decode @24K | 130 | 123 ×1.06 | 123 ×1.06 |
| C=1 | 136 | 133 ×1.02 | 129 ×1.06 |
| C=4 | 396 | 429 **×0.92** | 399 **×0.99** |
| C=8 | 528 | 626 **×0.84** | 527 ×1.00 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,590 | 2,004 ×2.79 | 5,593 **×1.00** |  |
| Decode @24K | 65.8 | 60.9 ×1.08 | 65.9 **×1.00** |  |
| C=1 | 72.9 | 66.7 ×1.09 | 72.9 ×1.00 |  |
| C=4 | 252 | 244 ×1.03 | 252 **×1.00** | 142 ×1.78 |
| C=8 | 397 | 380 ×1.04 | 398 **×1.00** | 142 ×2.80 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|
| C=1 (context 8192) | 72.8 | 74.0 **×0.98** |
| C=1 (context 2048) | 72.8 | 73.0 **×1.00** |
| C=4 (context 2048) | 252 | 142 ×1.78 |
| C=8 (context 2048) | 397 | 141 ×2.81 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 8 bits

| Measurement | NInferno | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|
| Prefill 24K | 5,808 | 4,429 ×1.31 |
| Decode @24K | 69.7 | 69.8 **×1.00** |
| C=1 | 73.4 | 74.0 **×0.99** |
| C=4 | 260 | 141 ×1.84 |
| C=8 | 415 | 141 ×2.94 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,436 | 1,595 ×3.41 | 5,448 **×1.00** | 4,514 ×1.20 | 2,943 ×1.85 |
| Decode @24K | 168 | 153 ×1.09 | 168 **×1.00** | 113 ×1.48 | 120 ×1.40 |
| C=1 | 174 | 157 ×1.10 | 174 **×1.00** | 128 ×1.36 | 113 ×1.53 |
| C=4 | 521 | 377 ×1.38 | 521 ×1.00 | 352 ×1.48 |  |
| C=8 | 794 | 561 ×1.41 | 791 ×1.00 | 392 ×2.03 |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,587 | 5,581 ×1.00 | 4,586 ×1.22 | 3,006 ×1.86 |
| Decode @24K | 176 | 176 ×1.00 | 133 ×1.33 | 121 ×1.45 |
| C=1 | 185 | 185 **×1.00** | 131 ×1.41 | 123 ×1.51 |
| C=4 | 539 | 538 ×1.00 | 364 ×1.48 |  |
| C=8 | 815 | 812 ×1.00 | 427 ×1.91 |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,949 | 4,949 ×1.00 | 4,340 ×1.14 | 2,818 ×1.76 |
| Decode @24K | 135 | 135 ×1.00 | 113 ×1.19 | 107 ×1.26 |
| C=1 | 141 | 141 **×1.00** | 110 ×1.28 | 107 ×1.31 |
| C=4 | 450 | 448 ×1.00 | 318 ×1.42 |  |
| C=8 | 669 | 671 **×1.00** | 409 ×1.64 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 114 | 93.8 ×1.21 | 88.7 ×1.28 |
| C=8 (context 2048) | 493 | 363 ×1.36 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 5,882 | 5,876 ×1.00 | 4,866 ×1.21 |
| Decode @24K | 119 | 119 ×1.00 | 96.1 ×1.24 |
| C=1 | 114 | 114 ×1.00 | 93.9 ×1.21 |
| C=4 | 322 | 322 ×1.00 | 282 ×1.14 |
| C=8 | 492 | 490 ×1.00 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 490 | 308 ×1.59 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,147 | 5,144 ×1.00 | 4,101 ×1.25 | 3,054 ×1.69 |
| Decode @24K | 204 | 203 ×1.00 | 149 ×1.36 | 132 ×1.54 |
| C=1 | 223 | 223 ×1.00 | 150 ×1.49 | 135 ×1.66 |
| C=4 | 551 | 551 **×1.00** | 346 ×1.59 |  |
| C=8 | 734 | 739 **×0.99** | 404 ×1.82 |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,443 | 5,441 ×1.00 | 4,537 ×1.20 | 2,984 ×1.82 |
| Decode @24K | 156 | 156 ×1.00 | 125 ×1.25 | 119 ×1.32 |
| C=1 | 168 | 168 ×1.00 | 126 ×1.33 | 117 ×1.43 |
| C=4 | 504 | 503 ×1.00 | 348 ×1.45 |  |
| C=8 | 766 | 766 ×1.00 | 403 ×1.90 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4070ti.md).

## Measurement

- NVIDIA GeForce RTX 4070 Ti: driver 615.71.09, power limit 285 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec none
```
