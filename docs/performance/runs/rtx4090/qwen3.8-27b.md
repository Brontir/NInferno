# Qwen3.8-27B on the RTX 4090

[RTX 4090](../../gpus/rtx4090.md) · [Qwen3.8-27B](../../models/qwen3.8-27b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 135 tok/s:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7
```

8 concurrent chats, 419 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | dflash2 ×7 | auto (bf16) | exact | 882 | 122 | 112 | – | – | 2026-12-03 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | dflash2 ×7 | auto (bf16/k8v4) | fast | 3,296 | 135 | 135 | 275 | – | 2026-12-04 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | mtp ×3 | auto (int8) | exact | – | – | – | – | 291 | 2026-12-02 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | mtp ×3 | auto (bf16/int8) | fast | 3,329 | 121 | 115 | 301 | 419 | 2026-12-04 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | mtp ×5 | auto (int8) | exact | – | – | – | – | 291 | 2026-12-03 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | mtp ×5 | auto (int8) | fast | – | – | – | 298 | 414 | 2026-12-04 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | off | auto (bf16/int8) | fast | 3,345 | 50.1 | 52.5 | 164 | 258 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,420 | 2,938 ×1.16 | 2,378 ×1.44 | 2,913 ×1.17 | 3,639 **×0.94** |
| Decode @24K | 62.1 | 57.7 ×1.08 | 55.9 ×1.11 | 57.4 ×1.08 | 62.3 **×1.00** |
| C=1 | 68.2 | 62.7 ×1.09 | 60.9 ×1.12 |  | 69.1 **×0.99** |
| C=1 long answers | 68.1 | 62.7 ×1.09 |  | 62.3 ×1.09 |  |
| C=4 | 241 | 187 ×1.28 | 115 ×2.10 |  | 237 ×1.02 |
| C=4 long answers | 240 | 187 ×1.28 |  | 141 ×1.71 |  |
| C=8 | 345 | 207 ×1.66 | 129 ×2.67 |  | 342 ×1.01 |
| C=8 long answers | 344 | 255 ×1.35 |  | 176 ×1.96 |  |

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,402 | 2,740 ×1.24 | 1,803 ×1.89 | 3,576 **×0.95** |
| Decode @24K | 156 | 124 ×1.26 | 92.9 ×1.68 | 155 ×1.01 |
| C=1 | 160 | 120 ×1.33 | 93.9 ×1.70 | 155 ×1.03 |
| C=4 | 384 | 272 ×1.41 |  | 376 ×1.02 |
| C=8 | 518 | 293 ×1.77 |  | 556 **×0.93** |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,072 | 1,143 ×1.81 | 2,069 ×1.00 |
| Decode @24K | 44.7 | 35.6 ×1.26 | 44.7 ×1.00 |
| C=1 | 47.6 | 37.0 ×1.29 | 47.6 ×1.00 |
| C=4 | 147 | 143 ×1.03 | 147 ×1.00 |
| C=8 | 240 | 228 ×1.06 | 240 ×1.00 |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,063 | 1,133 ×1.82 | 2,060 ×1.00 |
| Decode @24K | 101 | 98.1 ×1.02 | 101 ×1.00 |
| C=1 | 97.0 | 93.4 ×1.04 | 97.0 ×1.00 |
| C=4 | 285 | 305 **×0.93** | 285 **×1.00** |
| C=8 | 371 | 457 **×0.81** | 368 ×1.01 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,341 | 2,912 ×1.15 | 2,433 ×1.37 | 2,885 ×1.16 |
| Decode @24K | 86.6 | 77.6 ×1.12 | 74.8 ×1.16 | 77.2 ×1.12 |
| C=1 | 98.9 | 87.0 ×1.14 | 84.1 ×1.18 |  |
| C=1 long answers | 98.8 | 87.0 ×1.14 |  | 86.4 ×1.14 |
| C=4 | 341 | 227 ×1.50 | 127 ×2.68 |  |
| C=4 long answers | 340 | 227 ×1.50 |  | 149 ×2.28 |
| C=8 | 410 | 288 ×1.43 | 140 ×2.92 |  |
| C=8 long answers | 409 | 241 ×1.69 |  | 154 ×2.65 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,360 | 2,918 ×1.15 | 2,447 ×1.37 | 2,871 ×1.17 |
| Decode @24K | 66.5 | 61.8 ×1.08 | 59.8 ×1.11 | 61.5 ×1.08 |
| C=1 | 73.6 | 67.7 ×1.09 | 65.7 ×1.12 |  |
| C=1 long answers | 73.6 | 67.7 ×1.09 |  | 67.0 ×1.10 |
| C=4 | 259 | 197 ×1.32 | 117 ×2.21 |  |
| C=4 long answers | 258 | 196 ×1.32 |  | 116 ×2.23 |
| C=8 | 356 | 263 ×1.35 | 131 ×2.72 |  |
| C=8 long answers | 356 | 263 ×1.35 |  | 122 ×2.93 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,344 | 2,747 ×1.22 | 1,895 ×1.77 |
| Decode @24K | 170 | 131 ×1.30 | 109 ×1.56 |
| C=1 | 170 | 130 ×1.30 | 108 ×1.58 |
| C=4 | 387 | 291 ×1.33 |  |
| C=8 | 513 | 360 ×1.43 |  |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 3,374 | 904 ×3.73 | 3,372 ×1.00 | 2,928 ×1.15 | 2,328 ×1.45 | 2,964 ×1.14 |
| Decode @24K | 47.8 | 41.5 ×1.15 | 47.8 **×1.00** | 44.5 ×1.07 | 43.5 ×1.10 | 44.5 ×1.07 |
| C=1 | 51.3 | 43.6 ×1.18 | 51.3 ×1.00 | 47.3 ×1.09 | 46.0 ×1.12 |  |
| C=1 long answers | 51.3 | 43.4 ×1.18 | 51.3 ×1.00 | 47.5 ×1.08 |  | 47.4 ×1.08 |
| C=4 | 182 | 159 ×1.15 | 183 **×1.00** | 153 ×1.20 | 99.8 ×1.83 |  |
| C=4 long answers | 182 | 158 ×1.15 | 182 ×1.00 | 153 ×1.19 |  | 87.0 ×2.09 |
| C=8 | 280 | 249 ×1.12 | 279 ×1.00 | 176 ×1.59 | 116 ×2.42 |  |
| C=8 long answers | 279 | 247 ×1.13 | 279 **×1.00** | 177 ×1.57 |  | 87.3 ×3.20 |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,359 | 901 ×3.73 | 3,364 **×1.00** | 2,796 ×1.20 | 1,872 ×1.79 |
| Decode @24K | 123 | 110 ×1.12 | 123 ×1.00 | 105 ×1.17 | 88.7 ×1.38 |
| C=1 | 126 | 107 ×1.18 | 126 **×1.00** | 101 ×1.25 | 89.0 ×1.42 |
| C=4 | 368 | 260 ×1.42 | 370 **×1.00** | 272 ×1.35 |  |
| C=8 | 565 | 362 ×1.56 | 559 ×1.01 | 358 ×1.58 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4090.md).

## Quality

What each `--activations` mode gives: its speed (the fastest setting measured in it), perplexity (lower is better) on `ninferno-ppl-1m-v1/quick`, and how far it moves the next-token distribution from `exact`: mean KL divergence and the share of positions with the same top token.

| Weights | Mode | One stream tok/s | Prefill tok/s | Perplexity | KL from exact | Same top token | Measured |
|---|---|---:|---:|---:|---:|---:|---|
| UD-Q4_K_XL | exact | 112 | 882 | 4.2663 | reference |  | 2026-10-20 |
| UD-Q4_K_XL | fast = int8 | 135 | 3,345 | 4.2675 | 0.00256 | 98.02 % | 2026-10-20 |

**fast = int8**: on these weights `fast` already runs 8-bit activations, so `int8` takes the same kernels and gives the same numbers.


## Measurement

- NVIDIA GeForce RTX 4090: driver 615.71.09, power limit 450 W.
- NInferno 0.1.0-beta.1, 0.1.0-beta.2-rc.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --activations exact
--max-context 32768 --max-concurrency 1 --spec dflash2 --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --activations exact
--max-context 32768 --max-concurrency 8 --activations exact --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 8 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 8 --spec none
```
