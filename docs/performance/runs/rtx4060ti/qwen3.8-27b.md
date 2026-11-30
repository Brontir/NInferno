# Qwen3.8-27B on the RTX 4060 Ti 16 GB

[RTX 4060 Ti 16 GB](../../gpus/rtx4060ti.md) · [Qwen3.8-27B](../../models/qwen3.8-27b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 49.0 tok/s:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash2 --draft-tokens 7
```

8 concurrent chats, 115 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | dflash2 ×7 | auto | fast | 869 | 47.5 | 49.0 | – | – | 2026-10-19 |
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | off | auto | fast | 981 | 24.6 | 25.6 | 79.7 | 115 | 2026-11-08 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 962 | 848 ×1.13 | 797 ×1.21 | 842 ×1.14 | 1,011 **×0.95** |
| Decode @24K | 20.0 | 19.1 ×1.05 | 19.1 ×1.05 | 19.1 ×1.05 | 19.7 ×1.02 |
| C=1 | 22.2 | 21.1 ×1.05 | 21.0 ×1.06 |  | 22.0 ×1.01 |
| C=1 long answers | 22.2 | 21.1 ×1.05 |  | 21.1 ×1.06 |  |
| C=4 | 77.4 | 67.2 ×1.15 | 41.1 ×1.88 |  | 77.8 **×0.99** |
| C=4 long answers | 77.3 | 66.9 ×1.16 |  | 61.0 ×1.27 |  |
| C=8 | 121 |  |  |  | 111 ×1.09 |

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|
| Prefill 24K | 957 | 815 ×1.18 |  |
| Decode @24K | 51.0 | 42.7 ×1.19 |  |
| C=1 | 51.8 | 43.0 ×1.21 |  |
| C=4 | 133 | 118 ×1.13 | 130 ×1.03 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 947 | 839 ×1.13 | 814 ×1.16 | 834 ×1.14 |
| Decode @24K | 29.2 | 27.4 ×1.07 | 27.2 ×1.07 | 27.3 ×1.07 |
| C=1 | 34.3 | 31.7 ×1.08 | 31.2 ×1.10 |  |
| C=1 long answers | 34.2 | 31.7 ×1.08 |  | 31.6 ×1.08 |
| C=4 | 115 | 84.1 ×1.37 | 52.7 ×2.18 |  |
| C=4 long answers | 114 | 84.0 ×1.36 |  | 72.6 ×1.58 |
| C=8 | 145 | 102 ×1.42 | 59.2 ×2.44 |  |
| C=8 long answers | 144 | 102 ×1.42 |  | 76.3 ×1.89 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 942 | 286 ×3.29 | 946 **×1.00** | 826 ×1.14 | 809 ×1.16 | 835 ×1.13 |
| Decode @24K | 21.8 | 18.6 ×1.17 | 21.9 **×1.00** | 20.7 ×1.05 | 20.8 ×1.05 | 20.7 ×1.05 |
| C=1 | 24.5 | 20.6 ×1.19 | 24.5 ×1.00 | 23.1 ×1.06 | 23.1 ×1.06 |  |
| C=1 long answers | 24.5 | 20.5 ×1.20 | 24.5 ×1.00 | 23.1 ×1.06 |  | 23.1 ×1.06 |
| C=4 | 84.4 | 73.2 ×1.15 | 84.4 ×1.00 | 70.4 ×1.20 | 43.9 ×1.92 |  |
| C=4 long answers | 84.2 | 72.4 ×1.16 | 84.2 **×1.00** | 70.8 ×1.19 |  | 58.6 ×1.44 |
| C=8 | 129 | 112 ×1.15 | 129 **×1.00** | 78.8 ×1.63 |  |  |
| C=8 long answers | 129 | 110 ×1.17 | 129 **×1.00** | 79.2 ×1.62 |  |  |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 942 | 285 ×3.30 | 943 **×1.00** | 795 ×1.18 | 722 ×1.31 |
| Decode @24K | 53.7 | 47.6 ×1.13 | 53.7 ×1.00 | 45.8 ×1.17 | 37.2 ×1.44 |
| C=1 | 55.1 | 48.0 ×1.15 | 55.1 ×1.00 | 45.6 ×1.21 | 40.8 ×1.35 |
| C=4 | 137 | 92.7 ×1.48 | 137 ×1.00 | 124 ×1.11 |  |
| C=8 | 200 | 130 ×1.53 | 199 ×1.00 |  |  |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=8 (context 2048) | 190 | 132 ×1.44 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4060ti.md).

## Measurement

- NVIDIA GeForce RTX 4060 Ti: driver 570.211.01, CUDA 12.8, power limit 165 W.
- NVIDIA GeForce RTX 4060 Ti: driver 615.71.09, power limit 165 W.
- NInferno 0.1.0.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none 
--max-context 32768 --max-concurrency 4 --spec none 
--max-context 32768 --max-concurrency 8 --spec none 
```
