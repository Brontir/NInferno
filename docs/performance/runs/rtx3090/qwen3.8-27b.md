# Qwen3.8-27B on the RTX 3090

[RTX 3090](../../gpus/rtx3090.md) · [Qwen3.8-27B](../../models/qwen3.8-27b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 104 tok/s:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7
```

8 concurrent chats, 304 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | dflash2 ×7 | auto (int8) | fast | 1,567 | 108 | 104 | 217 | – | 2026-12-04 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | mtp ×3 | auto (int8) | fast | 1,585 | 107 | 93.9 | 207 | 304 | 2026-12-04 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | mtp ×5 | auto (int8) | fast | 1,589 | 113 | 91.7 | 206 | 281 | 2026-12-04 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | off | auto (int8) | fast | 1,597 | 45.5 | 45.9 | 137 | 203 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,558 | 1,456 ×1.07 | 1,285 ×1.21 | 1,447 ×1.08 | 1,643 **×0.95** |
| Decode @24K | 53.8 | 44.9 ×1.20 | 43.4 ×1.24 | 44.7 ×1.20 | 51.2 ×1.05 |
| C=1 | 58.6 | 47.7 ×1.23 | 45.9 ×1.28 |  | 59.2 **×0.99** |
| C=1 long answers | 58.7 | 48.0 ×1.22 |  | 47.4 ×1.24 |  |
| C=4 | 183 | 127 ×1.45 | 71.5 ×2.57 |  | 179 ×1.03 |
| C=4 long answers | 183 | 127 ×1.45 |  | 108 ×1.70 |  |
| C=8 | 239 | 178 ×1.34 | 78.6 ×3.04 |  | 220 ×1.08 |
| C=8 long answers | 239 | 150 ×1.60 |  | 142 ×1.68 |  |

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,552 | 1,398 ×1.11 | 1,117 ×1.39 | 1,620 **×0.96** |
| Decode @24K | 123 | 87.7 ×1.40 | 65.1 ×1.89 | 114 ×1.08 |
| C=1 | 119 | 84.5 ×1.41 | 66.0 ×1.81 | 116 ×1.03 |
| C=4 | 231 | 224 ×1.03 |  | 260 **×0.89** |
| C=8 | 338 | 214 ×1.58 |  | 367 **×0.92** |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 997 | 580 ×1.72 | 992 ×1.01 |
| Decode @24K | 38.0 | 32.3 ×1.18 | 37.3 ×1.02 |
| C=1 | 40.3 | 35.3 ×1.14 | 39.4 ×1.02 |
| C=4 | 134 | 131 ×1.02 | 135 **×0.99** |
| C=8 | 214 | 203 ×1.06 | 218 **×0.99** |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 994 | 578 ×1.72 | 991 ×1.00 |
| Decode @24K | 91.3 | 85.2 ×1.07 | 92.1 **×0.99** |
| C=1 | 86.8 | 84.3 ×1.03 | 88.4 **×0.98** |
| C=4 | 248 | 214 ×1.16 | 247 ×1.00 |
| C=8 | 276 | 300 **×0.92** | 276 **×1.00** |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,523 | 1,448 ×1.05 | 1,313 ×1.16 | 1,444 ×1.05 |
| Decode @24K | 74.8 | 54.1 ×1.38 | 48.3 ×1.55 | 54.0 ×1.39 |
| C=1 | 84.2 | 58.2 ×1.45 | 51.3 ×1.64 |  |
| C=1 long answers | 84.0 | 58.2 ×1.44 |  |  |
| C=4 | 205 | 132 ×1.55 | 76.5 ×2.68 |  |
| C=4 long answers | 205 | 132 ×1.55 |  | 106 ×1.92 |
| C=8 | 260 | 165 ×1.58 | 84.7 ×3.07 |  |
| C=8 long answers | 258 | 164 ×1.57 |  | 116 ×2.23 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,542 | 1,448 ×1.07 | 1,310 ×1.18 | 1,445 ×1.07 |
| Decode @24K | 58.1 | 46.2 ×1.26 | 43.8 ×1.33 | 46.1 ×1.26 |
| C=1 | 63.7 | 49.2 ×1.29 | 46.3 ×1.38 |  |
| C=1 long answers | 63.6 | 49.4 ×1.29 |  | 48.9 ×1.30 |
| C=4 | 191 | 126 ×1.51 | 71.3 ×2.68 |  |
| C=4 long answers | 190 | 126 ×1.51 |  | 93.5 ×2.03 |
| C=8 | 243 | 146 ×1.67 | 79.9 ×3.04 |  |
| C=8 long answers | 241 | 169 ×1.43 |  | 104 ×2.33 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,535 | 1,390 ×1.10 | 1,149 ×1.34 |
| Decode @24K | 122 | 90.7 ×1.34 | 70.0 ×1.74 |
| C=1 | 124 | 85.4 ×1.45 | 70.3 ×1.77 |
| C=4 | 254 | 223 ×1.14 |  |
| C=8 | 349 | 244 ×1.43 |  |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 1,564 | 416 ×3.76 | 1,568 **×1.00** | 1,449 ×1.08 | 1,288 ×1.21 | 1,473 ×1.06 |
| Decode @24K | 41.2 | 33.6 ×1.23 | 41.2 ×1.00 | 39.9 ×1.03 | 39.3 ×1.05 | 39.9 ×1.03 |
| C=1 | 44.0 | 36.8 ×1.20 | 44.0 ×1.00 | 42.3 ×1.04 | 41.3 ×1.06 |  |
| C=1 long answers | 44.0 | 36.6 ×1.20 | 44.0 ×1.00 | 42.5 ×1.04 |  | 42.2 ×1.04 |
| C=4 | 154 | 133 ×1.15 | 154 **×1.00** | 132 ×1.16 | 65.1 ×2.36 |  |
| C=4 long answers | 153 | 131 ×1.17 | 153 **×1.00** | 133 ×1.15 |  | 89.1 ×1.72 |
| C=8 | 222 | 205 ×1.08 | 222 **×1.00** | 194 ×1.14 | 70.7 ×3.13 |  |
| C=8 long answers | 222 | 200 ×1.11 | 221 ×1.00 | 156 ×1.42 |  | 113 ×1.96 |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,561 | 416 ×3.76 | 1,563 **×1.00** | 1,393 ×1.12 | 1,141 ×1.37 |
| Decode @24K | 106 | 88.5 ×1.20 | 106 **×1.00** | 93.6 ×1.13 | 64.0 ×1.65 |
| C=1 | 104 | 89.6 ×1.15 | 104 **×1.00** | 89.0 ×1.16 | 62.7 ×1.65 |
| C=4 | 262 | 152 ×1.73 | 259 ×1.01 | 241 ×1.09 |  |
| C=8 | 389 | 217 ×1.79 | 383 ×1.02 | 257 ×1.51 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx3090.md).

## Measurement

- NVIDIA GeForce RTX 3090: driver 615.71.09, power limit 390 W.
- NInferno 0.1.0-beta.1, 0.1.0-beta.2-rc.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec dflash2 --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec dflash2 --draft-tokens 7
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 8 --spec none
```
