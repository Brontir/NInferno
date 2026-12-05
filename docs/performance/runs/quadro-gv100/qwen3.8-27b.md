# Qwen3.8-27B on the Quadro GV100

[Quadro GV100](../../gpus/quadro-gv100.md) · [Qwen3.8-27B](../../models/qwen3.8-27b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 54.3 tok/s:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3
```

8 concurrent chats, 108 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | dflash2 ×7 | auto (int8) | fast | 803 | 50.6 | 51.0 | – | – | 2026-12-04 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | mtp ×3 | auto (int8) | fast | 823 | 61.1 | 54.3 | 97.1 | – | 2026-12-04 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | mtp ×5 | auto (int8) | fast | 823 | 59.9 | 53.1 | 77.2 | 108 | 2026-12-04 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | off | auto (int8) | fast | 825 | 30.1 | 29.9 | 77.2 | 107 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 410 | 877 **×0.47** | 344 ×1.19 | 844 **×0.49** | 780 **×0.53** |
| Decode @24K | 31.9 | 27.3 ×1.17 | 26.0 ×1.23 | 27.4 ×1.17 | 31.9 ×1.00 |
| C=1 | 33.4 | 30.1 ×1.11 | 29.2 ×1.14 |  | 35.4 **×0.94** |
| C=1 long answers | 33.4 | 30.6 ×1.09 |  | 30.1 ×1.11 |  |
| C=4 | 96.8 | 79.7 ×1.21 | 45.8 ×2.11 |  | 95.8 ×1.01 |
| C=4 long answers | 96.7 | 79.8 ×1.21 |  | 79.3 ×1.22 |  |
| C=8 | 100.0 | 89.2 ×1.12 | 49.6 ×2.01 |  | 117 **×0.85** |
| C=8 long answers | 99.9 | 101 **×0.99** |  | 88.7 ×1.13 |  |

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 398 | 848 **×0.47** | 320 ×1.24 | 770 **×0.52** |
| Decode @24K | 45.6 | 54.2 **×0.84** | 20.5 ×2.23 | 56.5 **×0.81** |
| C=1 | 64.9 | 53.8 ×1.21 | 20.3 ×3.20 | 62.9 ×1.03 |
| C=4 | 78.3 | 105 **×0.74** |  | 128 **×0.61** |
| C=8 | 50.9 | 120 **×0.42** |  | 168 **×0.30** |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 414 | 73.9 ×5.60 | 417 **×0.99** |
| Decode @24K | 19.7 | 5.1 ×3.85 | 19.7 ×1.00 |
| C=1 | 20.2 | 5.9 ×3.40 | 20.1 ×1.00 |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 401 | 71.0 ×5.64 | 405 **×0.99** |
| Decode @24K | 33.1 | 14.4 ×2.29 | 33.0 ×1.00 |
| C=1 | 39.1 | 15.1 ×2.59 | 39.6 **×0.99** |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 410 | 71.0 ×5.78 | 413 **×0.99** | 895 **×0.46** | 348 ×1.18 | 881 **×0.47** |
| Decode @24K | 27.9 | 5.2 ×5.41 | 27.9 ×1.00 | 20.1 ×1.39 | 24.8 ×1.12 | 25.6 ×1.09 |
| C=1 | 28.7 | 6.0 ×4.78 | 29.0 **×0.99** | 25.0 ×1.15 | 28.1 ×1.02 |  |
| C=1 long answers | 29.0 |  | 28.4 ×1.02 | 28.3 ×1.02 |  | 28.0 ×1.04 |
| C=4 | 85.9 |  |  | 72.7 ×1.18 | 44.6 ×1.93 |  |
| C=4 long answers | 85.8 |  |  | 79.5 ×1.08 |  | 78.2 ×1.10 |
| C=8 | 121 |  |  | 85.2 ×1.42 | 46.9 ×2.58 |  |
| C=8 long answers | 121 |  |  | 87.5 ×1.38 |  | 87.8 ×1.38 |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 412 | 71.3 ×5.77 | 415 **×0.99** | 869 **×0.47** | 320 ×1.29 |
| Decode @24K | 41.9 | 14.2 ×2.95 | 41.9 **×1.00** | 51.0 **×0.82** | 39.8 ×1.05 |
| C=1 | 57.9 | 15.5 ×3.74 | 57.9 ×1.00 | 52.3 ×1.11 | 44.3 ×1.31 |
| C=4 | 115 |  |  | 113 ×1.02 |  |
| C=8 | 50.5 |  |  | 130 **×0.39** |  |

All engines on this GPU: [comparisons](../../compare/gpus/quadro-gv100.md).

## Measurement

- Quadro GV100: driver 580.178.04, CUDA 13.0, power limit 250 W.
- NInferno 0.1.0-beta.2.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec dflash2 --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec none
```
