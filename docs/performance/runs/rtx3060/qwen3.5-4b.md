# Qwen3.5-4B on the RTX 3060

[RTX 3060](../../gpus/rtx3060.md) · [Qwen3.5-4B](../../models/qwen3.5-4b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 193 tok/s:

```bash
ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 447 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.5-4B-GGUF` Q4_K_M | dflash ×7 | auto (int8) | fast | 3,181 | 177 | 193 | 384 | 444 | 2026-12-07 |
| `unsloth/Qwen3.5-4B-GGUF` Q4_K_M | off | auto (int8) | fast | 3,258 | 94.2 | 105 | 296 | 447 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,977 | 958 ×3.11 | 2,972 ×1.00 | 2,579 ×1.15 | 2,626 ×1.13 |
| Decode @24K | 75.9 | 60.8 ×1.25 | 75.9 **×1.00** | 71.0 ×1.07 | 75.1 ×1.01 |
| C=1 | 89.9 | 81.8 ×1.10 | 89.9 ×1.00 | 85.3 ×1.05 | 89.7 ×1.00 |
| C=4 | 295 | 284 ×1.04 | 295 ×1.00 | 306 **×0.96** | 316 **×0.93** |
| C=8 | 447 | 433 ×1.03 | 447 ×1.00 | 471 **×0.95** | 485 **×0.92** |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,914 | 2,514 ×1.16 | 2,580 ×1.13 |
| Decode @24K | 151 | 74.8 ×2.02 | 128 ×1.18 |
| C=1 | 181 | 151 ×1.20 | 152 ×1.19 |
| C=4 | 387 | 395 **×0.98** | 264 ×1.47 |
| C=8 | 521 | 469 ×1.11 | 270 ×1.93 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 3,112 | 814 ×3.82 | 3,120 **×1.00** | 2,923 ×1.06 | 2,561 ×1.22 | 2,903 ×1.07 |
| Decode @24K | 84.8 | 67.8 ×1.25 | 84.9 **×1.00** | 56.6 ×1.50 | 74.8 ×1.13 | 75.0 ×1.13 |
| C=1 | 103 | 94.6 ×1.08 | 103 **×1.00** | 88.8 ×1.16 | 88.0 ×1.17 |  |
| C=1 long answers | 103 | 94.1 ×1.09 | 103 ×1.00 | 89.2 ×1.15 |  | 88.4 ×1.16 |
| C=4 | 339 | 323 ×1.05 | 339 **×1.00** | 250 ×1.35 | 124 ×2.73 |  |
| C=4 long answers | 338 | 317 ×1.06 | 338 **×1.00** | 256 ×1.32 |  | 155 ×2.18 |
| C=8 | 508 | 481 ×1.06 | 508 ×1.00 | 340 ×1.50 | 134 ×3.80 |  |
| C=8 long answers | 504 | 470 ×1.07 | 506 **×1.00** | 290 ×1.74 |  | 153 ×3.30 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,293 | 2,927 ×1.13 | 2,595 ×1.27 | 2,909 ×1.13 |
| Decode @24K | 93.6 | 72.6 ×1.29 | 69.2 ×1.35 | 71.7 ×1.30 |
| C=1 | 104 | 89.0 ×1.17 | 87.6 ×1.19 |  |
| C=1 long answers | 104 | 89.1 ×1.17 |  | 88.1 ×1.18 |
| C=4 | 359 | 254 ×1.41 | 124 ×2.89 |  |
| C=4 long answers | 357 | 253 ×1.42 |  | 152 ×2.35 |
| C=8 | 551 | 286 ×1.93 | 133 ×4.13 |  |
| C=8 long answers | 549 | 350 ×1.57 |  | 175 ×3.14 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,487 | 2,940 **×0.85** | 2,617 **×0.95** | 2,932 **×0.85** |
| Decode @24K | 98.5 | 71.1 ×1.39 | 70.2 ×1.40 | 70.2 ×1.40 |
| C=1 | 104 | 88.9 ×1.17 | 87.3 ×1.19 |  |
| C=1 long answers | 104 | 88.7 ×1.17 |  | 88.1 ×1.18 |
| C=4 | 357 | 254 ×1.41 | 124 ×2.87 |  |
| C=4 long answers | 356 | 252 ×1.42 |  | 154 ×2.31 |
| C=8 | 551 | 352 ×1.57 | 134 ×4.13 |  |
| C=8 long answers | 548 | 347 ×1.58 |  | 163 ×3.36 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,085 | 813 ×3.79 | 3,106 **×0.99** | 2,660 ×1.16 | 1,964 ×1.57 |
| Decode @24K | 172 | 143 ×1.21 | 173 **×1.00** | 136 ×1.27 | 89.3 ×1.93 |
| C=1 | 195 | 185 ×1.05 | 196 **×1.00** | 140 ×1.40 | 89.1 ×2.19 |
| C=4 | 431 | 259 ×1.66 | 433 **×0.99** | 352 ×1.22 |  |
| C=8 | 609 | 361 ×1.69 | 625 **×0.98** | 359 ×1.70 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx3060.md).

## Measurement

- NVIDIA GeForce RTX 3060: driver 615.71.09, power limit 170 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 8 --spec none
```
