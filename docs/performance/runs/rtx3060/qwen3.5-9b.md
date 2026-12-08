# Qwen3.5-9B on the RTX 3060

[RTX 3060](../../gpus/rtx3060.md) · [Qwen3.5-9B](../../models/qwen3.5-9b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 117 tok/s:

```bash
ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 329 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.5-9B-GGUF` Q4_K_M | dflash ×7 | auto (int8) | fast | 1,916 | 119 | 117 | 250 | 329 | 2026-12-07 |
| `unsloth/Qwen3.5-9B-GGUF` Q4_K_M | off | auto (int8) | fast | 1,976 | 57.7 | 61.4 | 191 | 273 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,209 | 698 ×1.73 | 1,207 ×1.00 |
| Decode @24K | 45.1 | 38.6 ×1.17 | 45.1 ×1.00 |
| C=1 | 49.5 | 45.8 ×1.08 | 49.5 ×1.00 |
| C=4 | 168 | 167 ×1.01 | 168 ×1.00 |
| C=8 | 261 | 259 ×1.01 | 260 ×1.00 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,200 | 693 ×1.73 | 1,198 ×1.00 |
| Decode @24K | 88.8 | 77.8 ×1.14 | 88.9 **×1.00** |
| C=1 | 91.3 | 90.5 ×1.01 | 91.3 **×1.00** |
| C=4 | 264 | 218 ×1.21 | 266 **×1.00** |
| C=8 | 275 | 305 **×0.90** | 275 **×1.00** |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,807 | 633 ×2.85 | 1,803 ×1.00 |  |
| Decode @24K | 46.6 | 40.2 ×1.16 | 46.6 ×1.00 |  |
| C=1 | 51.4 | 48.4 ×1.06 | 51.4 ×1.00 |  |
| C=4 | 180 | 175 ×1.03 | 180 **×1.00** | 101 ×1.79 |
| C=8 | 280 | 273 ×1.03 | 280 ×1.00 | 101 ×2.77 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|
| C=1 (context 8192) | 51.5 | 52.2 **×0.99** |
| C=1 (context 2048) | 51.4 | 52.2 **×0.98** |
| C=4 (context 2048) | 180 | 101 ×1.79 |
| C=8 (context 2048) | 280 | 101 ×2.77 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 1,932 | 509 ×3.80 | 1,938 **×1.00** | 1,849 ×1.05 | 1,690 ×1.14 | 1,859 ×1.04 |
| Decode @24K | 54.5 | 44.7 ×1.22 | 54.6 **×1.00** | 50.8 ×1.07 | 49.4 ×1.10 | 50.6 ×1.08 |
| C=1 | 61.3 | 54.5 ×1.13 | 61.3 **×1.00** | 56.5 ×1.09 | 54.8 ×1.12 |  |
| C=1 long answers | 61.2 | 54.1 ×1.13 | 61.2 ×1.00 | 56.5 ×1.08 |  | 56.3 ×1.09 |
| C=4 | 205 | 196 ×1.04 | 205 **×1.00** | 172 ×1.19 | 85.0 ×2.41 |  |
| C=4 long answers | 204 | 193 ×1.06 | 204 **×1.00** | 172 ×1.19 |  | 120 ×1.71 |
| C=8 | 315 | 301 ×1.04 | 315 **×1.00** | 202 ×1.56 | 93.4 ×3.37 |  |
| C=8 long answers | 314 | 294 ×1.07 | 314 **×1.00** | 203 ×1.54 |  | 131 ×2.39 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,001 | 1,864 ×1.07 | 1,708 ×1.17 | 1,854 ×1.08 |
| Decode @24K | 58.0 | 49.4 ×1.17 | 46.6 ×1.24 | 49.0 ×1.18 |
| C=1 | 61.8 | 56.4 ×1.09 | 54.6 ×1.13 |  |
| C=1 long answers | 61.7 | 56.4 ×1.09 |  | 56.1 ×1.10 |
| C=4 | 212 | 172 ×1.23 | 84.8 ×2.50 |  |
| C=4 long answers | 211 | 171 ×1.23 |  |  |
| C=8 | 332 | 203 ×1.64 | 93.1 ×3.56 |  |
| C=8 long answers | 329 | 202 ×1.63 |  | 130 ×2.54 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,668 | 1,868 **×0.89** | 1,711 **×0.97** | 1,859 **×0.90** |
| Decode @24K | 59.8 | 48.7 ×1.23 | 47.1 ×1.27 | 48.1 ×1.24 |
| C=1 | 61.7 | 56.4 ×1.09 | 54.5 ×1.13 |  |
| C=1 long answers | 61.7 | 56.3 ×1.10 |  |  |
| C=4 | 211 | 171 ×1.23 | 84.7 ×2.49 |  |
| C=4 long answers | 210 | 171 ×1.23 |  | 117 ×1.80 |
| C=8 | 331 | 250 ×1.32 | 91.7 ×3.61 |  |
| C=8 long answers | 327 | 248 ×1.32 |  | 131 ×2.51 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,917 | 507 ×3.78 | 1,925 **×1.00** | 1,705 ×1.12 | 1,341 ×1.43 |
| Decode @24K | 114 | 99.2 ×1.14 | 114 **×1.00** | 92.1 ×1.23 | 65.4 ×1.74 |
| C=1 | 119 | 113 ×1.05 | 119 **×1.00** | 91.0 ×1.31 | 63.3 ×1.89 |
| C=4 | 307 | 160 ×1.92 | 305 ×1.01 | 252 ×1.22 |  |
| C=8 | 424 | 236 ×1.80 | 422 ×1.00 | 278 ×1.52 |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,996 | 1,990 ×1.00 | 1,899 ×1.05 | 1,737 ×1.15 | 1,886 ×1.06 |
| Decode @24K | 57.2 | 57.2 ×1.00 | 52.9 ×1.08 | 52.0 ×1.10 | 52.7 ×1.08 |
| C=1 | 64.7 | 64.7 ×1.00 | 59.4 ×1.09 | 58.2 ×1.11 |  |
| C=1 long answers | 64.6 | 64.6 ×1.00 | 59.2 ×1.09 |  | 58.9 ×1.10 |
| C=4 | 215 | 215 **×1.00** | 180 ×1.19 | 89.2 ×2.41 |  |
| C=4 long answers | 214 | 214 **×1.00** | 180 ×1.19 |  | 136 ×1.57 |
| C=8 | 330 | 330 **×1.00** | 212 ×1.55 | 96.6 ×3.42 |  |
| C=8 long answers | 328 | 328 **×1.00** | 260 ×1.26 |  | 150 ×2.18 |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,976 | 1,974 ×1.00 | 1,759 ×1.12 | 1,374 ×1.44 |
| Decode @24K | 120 | 120 ×1.00 | 94.2 ×1.27 | 63.9 ×1.87 |
| C=1 | 125 | 125 **×1.00** | 94.1 ×1.33 | 63.3 ×1.97 |
| C=4 | 308 | 305 ×1.01 | 262 ×1.17 |  |
| C=8 | 431 | 430 ×1.00 | 327 ×1.32 |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,774 | 1,771 ×1.00 | 1,786 **×0.99** | 1,586 ×1.12 | 1,771 ×1.00 |
| Decode @24K | 44.0 | 44.0 ×1.00 | 41.5 ×1.06 | 39.2 ×1.12 | 41.4 ×1.06 |
| C=1 | 48.2 | 48.2 ×1.00 | 45.4 ×1.06 | 42.5 ×1.13 |  |
| C=1 long answers | 48.1 | 48.2 **×1.00** | 45.3 ×1.06 |  | 45.1 ×1.07 |
| C=4 | 165 | 165 **×1.00** | 136 ×1.21 | 74.0 ×2.23 |  |
| C=4 long answers | 165 | 165 **×1.00** | 136 ×1.21 |  | 109 ×1.51 |
| C=8 | 255 | 254 ×1.00 | 170 ×1.50 | 81.4 ×3.13 |  |
| C=8 long answers | 254 | 254 **×1.00** | 169 ×1.50 |  | 129 ×1.97 |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,763 | 1,757 ×1.00 | 1,658 ×1.06 | 1,272 ×1.39 |
| Decode @24K | 94.6 | 94.5 ×1.00 | 79.9 ×1.18 | 63.2 ×1.50 |
| C=1 | 98.8 | 98.7 ×1.00 | 77.0 ×1.28 | 61.2 ×1.61 |
| C=4 | 280 | 280 ×1.00 | 211 ×1.32 |  |
| C=8 | 368 | 365 ×1.01 | 215 ×1.71 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,863 | 1,864 **×1.00** | 2,035 **×0.92** | 1,868 **×1.00** | 2,012 **×0.93** |
| Decode @24K | 35.9 | 35.9 ×1.00 | 34.1 ×1.05 | 34.1 ×1.05 | 34.0 ×1.05 |
| C=1 | 38.6 | 38.7 **×1.00** | 36.8 ×1.05 | 36.7 ×1.05 |  |
| C=1 long answers | 38.6 | 38.6 ×1.00 | 36.7 ×1.05 |  | 36.5 ×1.06 |
| C=4 | 137 | 137 ×1.00 | 126 ×1.08 | 74.4 ×1.84 |  |
| C=4 long answers | 137 | 137 **×1.00** | 126 ×1.08 |  |  |
| C=8 | 213 | 213 ×1.00 | 149 ×1.43 |  |  |
| C=8 long answers | 213 | 213 **×1.00** | 148 ×1.43 |  | 105 ×2.03 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 79.7 | 67.2 ×1.19 | 63.3 ×1.26 |
| C=8 (context 2048) | 326 | 273 ×1.20 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,850 | 1,848 ×1.00 | 1,883 **×0.98** |
| Decode @24K | 81.8 | 81.8 ×1.00 | 70.3 ×1.16 |
| C=1 | 79.7 | 79.7 ×1.00 | 67.1 ×1.19 |
| C=4 | 245 | 246 **×1.00** | 193 ×1.27 |
| C=8 | 329 | 326 ×1.01 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 325 | 179 ×1.82 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,785 | 1,784 ×1.00 | 1,733 ×1.03 | 1,748 ×1.02 | 1,726 ×1.03 |
| Decode @24K | 57.6 | 57.6 **×1.00** | 56.4 ×1.02 | 55.6 ×1.04 | 56.1 ×1.03 |
| C=1 | 64.9 | 65.0 **×1.00** | 63.1 ×1.03 | 62.1 ×1.04 |  |
| C=1 long answers | 64.5 | 64.7 **×1.00** | 62.9 ×1.03 |  | 62.5 ×1.03 |
| C=4 | 237 | 238 **×1.00** | 158 ×1.50 | 95.0 ×2.50 |  |
| C=4 long answers | 236 | 236 **×1.00** | 158 ×1.50 |  | 117 ×2.01 |
| C=8 | 299 | 299 ×1.00 | 181 ×1.65 | 105 ×2.85 |  |
| C=8 long answers | 298 | 299 **×1.00** | 180 ×1.65 |  | 128 ×2.32 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,767 | 1,770 **×1.00** | 1,595 ×1.11 | 1,394 ×1.27 |
| Decode @24K | 120 | 120 **×1.00** | 84.7 ×1.42 | 68.6 ×1.75 |
| C=1 | 131 | 132 **×1.00** | 84.4 ×1.56 | 67.6 ×1.94 |
| C=4 | 249 | 247 ×1.01 | 222 ×1.12 |  |
| C=8 | 344 | 353 **×0.97** | 224 ×1.53 |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,916 | 1,916 ×1.00 | 1,875 ×1.02 | 1,713 ×1.12 | 1,863 ×1.03 |
| Decode @24K | 52.2 | 52.2 ×1.00 | 48.8 ×1.07 | 47.6 ×1.10 | 48.7 ×1.07 |
| C=1 | 58.3 | 58.3 ×1.00 | 54.3 ×1.07 | 52.7 ×1.11 |  |
| C=1 long answers | 58.3 | 58.3 **×1.00** | 54.2 ×1.08 |  | 53.9 ×1.08 |
| C=4 | 196 | 196 ×1.00 | 167 ×1.18 | 81.7 ×2.40 |  |
| C=4 long answers | 195 | 195 **×1.00** | 166 ×1.17 |  | 111 ×1.76 |
| C=8 | 298 | 299 **×1.00** | 243 ×1.23 | 88.4 ×3.38 |  |
| C=8 long answers | 298 | 298 **×1.00** | 242 ×1.23 |  | 123 ×2.42 |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,904 | 1,900 ×1.00 | 1,740 ×1.09 | 1,358 ×1.40 |
| Decode @24K | 111 | 111 ×1.00 | 90.5 ×1.22 | 65.5 ×1.69 |
| C=1 | 115 | 115 ×1.00 | 89.0 ×1.29 | 62.4 ×1.84 |
| C=4 | 293 | 295 **×0.99** | 251 ×1.17 |  |
| C=8 | 410 | 405 ×1.01 | 310 ×1.32 |  |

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
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec none
```
