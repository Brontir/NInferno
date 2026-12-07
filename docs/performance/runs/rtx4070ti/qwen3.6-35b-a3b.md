# Qwen3.6-35B-A3B on the RTX 4070 Ti

[RTX 4070 Ti](../../gpus/rtx4070ti.md) · [Qwen3.6-35B-A3B](../../models/qwen3.6-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 215 tok/s:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ2_XXS --spec none
```

8 concurrent chats, 626 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---|
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-IQ2_XXS | off | auto (int8) | fast | 8,720 | 191 | 215 | 626 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 199 | 146 ×1.36 |
| C=1 long answers (context 8192) | 199 | 147 ×1.35 |
| C=8 (context 2048) | 609 | 363 ×1.68 |
| C=8 long answers (context 2048) | 624 | 430 ×1.45 |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 6,588 | 6,124 ×1.08 | 5,879 ×1.12 |
| Decode @24K | 194 | 124 ×1.56 | 119 ×1.63 |
| C=1 | 204 | 145 ×1.41 |  |
| C=1 long answers | 204 | 144 ×1.42 | 138 ×1.48 |
| C=4 | 483 | 338 ×1.43 |  |
| C=4 long answers | 487 | 340 ×1.43 | 219 ×2.23 |
| C=8 | 610 | 420 ×1.45 |  |
| C=8 long answers | 624 | 429 ×1.46 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4070ti.md).

## Measurement

- NVIDIA GeForce RTX 4070 Ti: driver 615.71.09, power limit 285 W.
- NInferno 0f2804439.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 8
```
