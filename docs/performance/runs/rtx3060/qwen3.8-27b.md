# Qwen3.8-27B on the RTX 3060

[RTX 3060](../../gpus/rtx3060.md) · [Qwen3.8-27B](../../models/qwen3.8-27b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 49.6 tok/s:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters
```

8 concurrent chats, 103 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---|
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ2_XXS | dflash2 ×7 | auto (int8) | fast | 577 | 50.9 | 49.6‡ | – | 2026-12-07 |
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ2_XXS | off | auto (int8) | fast | – | – | – | 103 | 2026-12-07 |

‡ DFlash2 accepts ~30 % of drafts on UD-IQ2_XXS here ([#1367](https://github.com/Brontir/NInferno/issues/1367))

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 570 | 172 ×3.32 | 573 **×0.99** | 544 ×1.05 | 527 ×1.08 | 550 ×1.04 |
| Decode @24K | 25.6 | 14.1 ×1.82 | 25.7 **×0.99** | 22.5 ×1.13 | 20.1 ×1.27 | 22.8 ×1.12 |
| C=1 | 28.3 | 15.9 ×1.78 | 28.5 **×0.99** | 24.5 ×1.15 | 21.7 ×1.30 |  |
| C=1 long answers | 28.3 | 15.8 ×1.78 | 28.4 **×0.99** | 24.8 ×1.14 |  | 24.7 ×1.14 |
| C=4 | 94.5 | 57.6 ×1.64 | 94.9 **×1.00** | 54.4 ×1.74 | 33.9 ×2.79 |  |
| C=4 long answers | 94.0 | 56.8 ×1.65 | 94.1 **×1.00** | 54.9 ×1.71 |  | 50.0 ×1.88 |
| C=8 | 108 | 88.4 ×1.22 | 109 **×1.00** |  |  |  |
| C=8 long answers | 108 | 86.5 ×1.24 | 108 **×1.00** |  |  |  |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=8 (context 2048) | 104 | 56.5 ×1.83 | 38.3 ×2.71 |
| C=8 long answers (context 2048) | 103 | 67.9 ×1.51 |  |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 588 | 551 ×1.07 | 532 ×1.10 | 550 ×1.07 |
| Decode @24K | 27.1 | 20.8 ×1.30 | 20.4 ×1.33 | 20.6 ×1.32 |
| C=1 | 28.6 | 24.8 ×1.16 | 21.8 ×1.31 |  |
| C=1 long answers | 28.6 | 24.8 ×1.15 |  | 24.7 ×1.16 |
| C=4 | 98.8 | 55.2 ×1.79 |  |  |
| C=4 long answers | 98.1 | 55.0 ×1.79 |  | 49.6 ×1.98 |
| C=8 | 109 | 61.6 ×1.77 |  |  |
| C=8 long answers | 108 | 61.3 ×1.77 |  | 55.2 ×1.96 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 504 | 553 **×0.91** | 534 **×0.94** | 551 **×0.91** |
| Decode @24K | 27.9 | 20.6 ×1.36 | 20.2 ×1.38 | 20.3 ×1.38 |
| C=1 | 28.7 | 24.8 ×1.16 | 21.8 ×1.32 |  |
| C=1 long answers | 28.6 | 24.8 ×1.16 |  | 24.7 ×1.16 |
| C=4 | 98.7 | 55.1 ×1.79 | 34.1 ×2.89 |  |
| C=4 long answers | 98.3 | 54.9 ×1.79 |  | 49.4 ×1.99 |
| C=8 | 109 | 68.0 ×1.60 | 37.7 ×2.89 |  |
| C=8 long answers | 108 | 61.3 ×1.77 |  | 59.9 ×1.81 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx3060.md).

## Measurement

- NVIDIA GeForce RTX 3060: driver 615.71.09, power limit 170 W.
- NInferno 0f2804439.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 8
```
