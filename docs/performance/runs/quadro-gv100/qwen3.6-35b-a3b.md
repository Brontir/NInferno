# Qwen3.6-35B-A3B on the Quadro GV100

[Quadro GV100](../../gpus/quadro-gv100.md) · [Qwen3.6-35B-A3B](../../models/qwen3.6-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 135 tok/s:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters
```

8 concurrent chats, 300 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---|
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-Q4_K_M | dflash ×3 | auto (int8) | fast | 2,841 | 116 | 135 | 300 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**AWQ** ([`cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 656 | 446 ×1.47 | 1,154 **×0.57** |
| Decode @24K | 81.8 | 29.0 ×2.82 | 81.8 **×1.00** |
| C=1 | 84.7 | 36.7 ×2.31 | 84.8 **×1.00** |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,009 | 437 ×2.31 | 1,019 **×0.99** |
| Decode @24K | 70.4 | 26.9 ×2.61 | 70.4 **×1.00** |
| C=1 | 72.0 | 33.8 ×2.13 | 72.0 **×1.00** |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,007 | 434 ×2.32 | 1,014 **×0.99** |
| Decode @24K | 93.5 | 50.4 ×1.85 | 93.5 **×1.00** |
| C=1 | 117 | 59.1 ×1.97 | 117 ×1.00 |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 1,363 | 429 ×3.17 | 1,367 **×1.00** | 3,029 **×0.45** | 1,339 ×1.02 | 2,931 **×0.46** |
| Decode @24K | 99.5 | 27.4 ×3.63 | 99.6 **×1.00** | 90.5 ×1.10 | 78.1 ×1.27 | 89.1 ×1.12 |
| C=1 | 106 | 34.1 ×3.09 | 106 **×1.00** | 96.4 ×1.10 |  |  |
| C=1 long answers | 105 |  |  | 96.4 ×1.09 |  | 94.4 ×1.12 |
| C=4 | 242 |  |  | 218 ×1.11 |  |  |
| C=4 long answers | 243 |  |  | 220 ×1.11 |  | 217 ×1.12 |
| C=8 | 285 |  |  | 246 ×1.16 |  |  |
| C=8 long answers | 287 |  |  | 248 ×1.16 |  | 244 ×1.18 |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,361 | 426 ×3.19 | 1,364 **×1.00** | 2,819 **×0.48** | 1,121 ×1.21 |
| Decode @24K | 114 | 52.6 ×2.16 | 113 ×1.00 | 145 **×0.79** | 101 ×1.13 |
| C=1 | 163 | 61.4 ×2.65 | 163 **×1.00** | 145 ×1.12 |  |
| C=4 | 245 |  |  | 249 **×0.99** |  |
| C=8 | 219 |  |  | 280 **×0.78** |  |

All engines on this GPU: [comparisons](../../compare/gpus/quadro-gv100.md).

## Measurement

- Quadro GV100: driver 580.178.04, CUDA 13.0, power limit 250 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 8
```
