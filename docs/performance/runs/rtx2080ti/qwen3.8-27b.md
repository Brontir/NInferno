# Qwen3.8-27B on the RTX 2080 Ti

[RTX 2080 Ti](../../gpus/rtx2080ti.md) · [Qwen3.8-27B](../../models/qwen3.8-27b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 52.1 tok/s:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters --spec dflash2 --draft-tokens 7
```

8 concurrent chats, 133 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ2_XXS | dflash2 ×7 | auto | fast | 644 | 56.5 | 52.1 | – | – | 2026-10-19 |
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ2_XXS | off | auto | fast | 674 | 43.3 | 48.3 | 113 | 133 | 2026-11-08 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 46.1 | 25.6 ×1.80 | 25.6 ×1.80 |
| C=1 long answers (context 8192) | 45.8 | 25.5 ×1.80 |  |
| C=8 (context 2048) | 143 | 72.9 ×1.96 |  |
| C=8 long answers (context 2048) | 141 | 65.4 ×2.16 |  |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 683 | 659 ×1.04 | 641 ×1.06 | 657 ×1.04 |
| Decode @24K | 43.6 | 22.9 ×1.91 | 22.0 ×1.98 | 22.6 ×1.93 |
| C=1 | 47.3 | 25.6 ×1.85 | 25.8 ×1.83 |  |
| C=1 long answers | 46.8 | 25.5 ×1.84 |  | 25.4 ×1.84 |
| C=4 | 119 | 61.6 ×1.93 | 40.0 ×2.97 |  |
| C=4 long answers | 118 | 61.6 ×1.92 |  | 60.8 ×1.94 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 619 | 662 **×0.94** | 641 **×0.97** | 657 **×0.94** |
| Decode @24K | 41.3 | 22.7 ×1.82 | 22.1 ×1.87 | 22.4 ×1.84 |
| C=1 | 46.9 | 25.5 ×1.84 | 25.6 ×1.83 |  |
| C=1 long answers | 46.5 | 25.5 ×1.83 |  | 25.3 ×1.84 |
| C=4 | 118 | 61.7 ×1.92 | 39.9 ×2.96 |  |
| C=4 long answers | 118 | 61.4 ×1.91 |  | 60.9 ×1.93 |
| C=8 | 143 | 72.7 ×1.97 |  |  |
| C=8 long answers | 142 | 72.5 ×1.97 |  | 71.6 ×1.99 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx2080ti.md).

## Measurement

- NVIDIA GeForce RTX 2080 Ti: driver 580.178.04, CUDA 13.0, power limit 240 W.
- NVIDIA GeForce RTX 2080 Ti: driver 615.71.09, power limit 260 W.
- NInferno 0.1.0.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none 
--max-context 32768 --max-concurrency 4 --spec none 
--max-context 32768 --max-concurrency 8 --spec none 
```
