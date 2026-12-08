# Qwen3.6-35B-A3B on the RTX 3090

[RTX 3090](../../gpus/rtx3090.md) · [Qwen3.6-35B-A3B](../../models/qwen3.6-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 349 tok/s:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters
```

8 concurrent chats, 767 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-Q4_K_M | dflash ×3 | auto (int8) | fast | 6,698 | 322 | 349 | 643 | 767 | 2026-12-07 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-Q4_K_M | dflash ×7 | auto (int8) | fast | 6,727 | 312 | 322 | 553 | 547 | 2026-12-07 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-Q4_K_M | off | auto (int8) | fast | 6,806 | 214 | 230 | 528 | 630 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 6,409 | 5,427 ×1.18 | 3,322 ×1.93 |
| Decode @24K | 337 | 230 ×1.47 | 158 ×2.13 |
| C=1 | 349 | 225 ×1.55 |  |
| C=4 | 640 | 407 ×1.57 |  |
| C=8 | 769 | 494 ×1.56 |  |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 356 | 236 ×1.51 |
| C=8 (context 2048) | 778 | 494 ×1.57 |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,510 | 3,000 ×2.50 | 7,507 ×1.00 | 5,796 ×1.30 |
| Decode @24K | 337 | 293 ×1.15 | 337 ×1.00 | 232 ×1.45 |
| C=1 | 355 | 301 ×1.18 | 355 ×1.00 | 234 ×1.52 |
| C=4 | 647 | 341 ×1.90 | 655 **×0.99** | 437 ×1.48 |
| C=8 | 799 | 419 ×1.91 | 794 ×1.01 |  |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 796 | 441 ×1.80 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx3090.md).

## Measurement

- NVIDIA GeForce RTX 3090: driver 615.71.09, power limit 390 W.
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
