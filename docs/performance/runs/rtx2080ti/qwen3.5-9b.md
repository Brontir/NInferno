# Qwen3.5-9B on the RTX 2080 Ti

[RTX 2080 Ti](../../gpus/rtx2080ti.md) · [Qwen3.5-9B](../../models/qwen3.5-9b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 165 tok/s:

```bash
ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 397 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.5-9B-GGUF` Q4_K_M | dflash ×7 | auto | fast | 2,127 | 151 | 165 | 279 | 189‡ | 2026-11-08 |
| `unsloth/Qwen3.5-9B-GGUF` Q4_K_M | off | auto | fast | 2,363 | 87.0 | 95.0 | 279 | 397 | 2026-11-08 |

‡ explicit --spec dflash bypasses the load table; on this 11 GB card eight contexts do not fit beside the drafter (KV pool 88,704 of 262,144 tokens), so requests wait for space; --spec auto serves plain here

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,181 | 329 ×3.59 | 1,185 **×1.00** |
| Decode @24K | 68.6 | 27.6 ×2.48 | 68.6 **×1.00** |
| C=1 | 77.4 | 30.1 ×2.57 | 77.5 **×1.00** |
| C=4 | 232 | 114 ×2.04 | 232 **×1.00** |
| C=8 | 228 | 178 ×1.28 | 228 **×1.00** |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,174 | 326 ×3.60 | 1,172 ×1.00 |
| Decode @24K | 113 | 64.0 ×1.77 | 113 **×1.00** |
| C=1 | 126 | 67.1 ×1.88 | 126 **×1.00** |
| C=4 | 192 | 102 ×1.88 | 192 ×1.00 |
| C=8 | 326 | 148 ×2.20 | 320 ×1.02 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,699 | 418 ×4.06 | 1,700 **×1.00** |
| Decode @24K | 71.9 | 29.6 ×2.42 | 71.9 ×1.00 |
| C=1 | 81.8 | 32.7 ×2.50 | 81.8 ×1.00 |
| C=4 | 268 | 123 ×2.17 | 267 ×1.00 |
| C=8 | 255 | 196 ×1.30 | 254 ×1.00 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,296 | 671 ×3.42 | 2,313 **×0.99** | 1,949 ×1.18 | 1,069 ×2.15 |
| Decode @24K | 149 | 128 ×1.17 | 149 **×1.00** | 110 ×1.35 | 93.0 ×1.60 |
| C=1 | 178 | 151 ×1.17 | 179 **×0.99** | 107 ×1.66 | 93.5 ×1.90 |
| C=4 | 430 | 201 ×2.14 | 432 **×1.00** | 266 ×1.61 |  |
| C=8 | 546 | 304 ×1.80 | 549 **×1.00** | 248 ×2.20 |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,352 | 2,349 ×1.00 | 2,016 ×1.17 | 1,089 ×2.16 |
| Decode @24K | 161 | 161 ×1.00 | 117 ×1.38 | 94.2 ×1.71 |
| C=1 | 185 | 185 **×1.00** | 112 ×1.65 | 94.3 ×1.96 |
| C=4 | 451 | 448 ×1.01 | 277 ×1.63 |  |
| C=8 | 572 | 572 ×1.00 | 325 ×1.76 |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,171 | 2,169 ×1.00 | 1,980 ×1.10 | 1,067 ×2.03 |
| Decode @24K | 127 | 127 ×1.00 | 106 ×1.19 | 93.8 ×1.35 |
| C=1 | 144 | 144 **×1.00** | 100 ×1.44 | 95.1 ×1.52 |
| C=4 | 394 | 393 ×1.00 | 248 ×1.59 |  |
| C=8 | 514 | 517 **×0.99** | 305 ×1.68 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| C=1 (context 8192) | 62.0 | 56.1 ×1.11 | 55.0 ×1.13 |  |
| C=1 long answers (context 8192) | 62.0 | 56.0 ×1.11 |  | 55.0 ×1.13 |
| C=8 (context 2048) | 316 | 184 ×1.72 |  |  |
| C=8 long answers (context 2048) | 314 | 184 ×1.71 |  |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 319 | 219 ×1.45 |
| C=8 long answers | 317 | 184 ×1.72 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 125 | 95.5 ×1.31 |
| C=1 (context 2048) | 125 | 95.5 ×1.31 |
| C=8 (context 2048) | 396 | 261 ×1.52 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|---:|
| C=4 | 375 | 376 **×1.00** | 242 ×1.55 |
| C=8 | 467 | 470 **×0.99** |  |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,104 | 2,105 **×1.00** | 1,831 ×1.15 | 1,057 ×1.99 |
| Decode @24K | 141 | 142 **×1.00** | 98.3 ×1.44 | 84.6 ×1.67 |
| C=1 | 169 | 169 **×1.00** | 94.4 ×1.79 | 83.5 ×2.02 |
| C=4 | 338 | 338 **×1.00** | 229 ×1.48 |  |
| C=8 | 415 | 410 ×1.01 | 228 ×1.82 |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,275 | 2,269 ×1.00 | 2,011 ×1.13 | 1,080 ×2.11 |
| Decode @24K | 147 | 147 **×1.00** | 114 ×1.28 | 95.1 ×1.54 |
| C=1 | 171 | 171 ×1.00 | 110 ×1.55 | 93.6 ×1.82 |
| C=4 | 424 | 422 ×1.00 | 267 ×1.59 |  |
| C=8 | 530 | 527 ×1.01 | 279 ×1.90 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx2080ti.md).

## Measurement

- NVIDIA GeForce RTX 2080 Ti: driver 615.71.09, power limit 260 W.
- NInferno 0.1.0.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none 
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec none 
--max-context 32768 --max-concurrency 8 --spec dflash --draft-tokens 7 
--max-context 32768 --max-concurrency 8 --spec none 
```
