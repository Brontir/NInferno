# Qwen3.8-27B on the RTX 5090

[RTX 5090](../../gpus/rtx5090.md) · [Qwen3.8-27B](../../models/qwen3.8-27b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 216 tok/s:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7
```

8 concurrent chats, 649 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | dflash2 ×7 | auto (int8) | fast | 4,184 | 224 | 216 | 511 | 649 | 2026-12-04 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | mtp ×3 | auto (int8) | fast | 4,217 | 214 | 186 | 455 | – | 2026-12-04 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | mtp ×5 | auto (int8) | fast | 4,218 | 212 | 192 | 456 | 609 | 2026-12-02 |
| `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | off | auto (int8) | fast | 4,283 | 86.2 | 86.9 | 272 | 413 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,300 | 3,680 ×1.17 | 2,989 ×1.44 | 3,656 ×1.18 | 4,537 **×0.95** |
| Decode @24K | 98.7 | 89.6 ×1.10 | 82.9 ×1.19 | 89.2 ×1.11 | 94.5 ×1.04 |
| C=1 | 107 | 95.3 ×1.13 | 88.1 ×1.22 |  | 105 ×1.02 |
| C=1 long answers | 107 | 95.8 ×1.12 |  | 94.5 ×1.14 |  |
| C=4 | 382 | 276 ×1.38 | 146 ×2.61 |  | 366 ×1.04 |
| C=4 long answers | 381 | 276 ×1.38 |  | 180 ×2.12 |  |
| C=8 | 521 | 317 ×1.64 | 160 ×3.26 |  | 474 ×1.10 |
| C=8 long answers | 517 | 315 ×1.64 |  | 220 ×2.35 |  |

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,281 | 3,503 ×1.22 | 2,383 ×1.80 | 4,475 **×0.96** |
| Decode @24K | 256 | 182 ×1.41 | 125 ×2.05 | 237 ×1.08 |
| C=1 | 251 | 177 ×1.42 | 122 ×2.05 | 235 ×1.07 |
| C=4 | 603 | 416 ×1.45 |  | 604 **×1.00** |
| C=8 | 851 | 510 ×1.67 |  | 861 **×0.99** |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 6,102 | 2,008 ×3.04 | 2,907 ×2.10 | 10,602 **×0.58** | 10,263 **×0.59** |
| Decode @24K | 77.3 | 73.0 ×1.06 | 77.3 ×1.00 | 70.0 ×1.10 | 70.7 ×1.09 |
| C=1 | 82.4 | 76.3 ×1.08 | 82.2 ×1.00 | 74.0 ×1.11 | 75.8 ×1.09 |
| C=4 | 304 | 286 ×1.06 | 301 ×1.01 | 267 ×1.14 | 190 ×1.60 |
| C=8 | 481 | 452 ×1.07 | 473 ×1.02 | 449 ×1.07 | 191 ×2.52 |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,062 | 1,995 ×3.04 | 2,897 ×2.09 | 9,886 **×0.61** |
| Decode @24K | 199 | 189 ×1.05 | 196 ×1.01 | 83.4 ×2.39 |
| C=1 | 190 | 177 ×1.08 | 189 ×1.01 | 166 ×1.15 |
| C=4 | 616 | 554 ×1.11 | 522 ×1.18 | 613 ×1.00 |
| C=8 | 883 | 769 ×1.15 | 655 ×1.35 | 707 ×1.25 |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 190 | 165 ×1.15 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,201 | 3,684 ×1.14 | 3,105 ×1.35 | 3,625 ×1.16 |
| Decode @24K | 129 | 114 ×1.14 | 102 ×1.27 | 112 ×1.16 |
| C=1 | 146 | 124 ×1.18 |  |  |
| C=1 long answers | 145 | 125 ×1.16 |  |  |
| C=4 | 474 | 307 ×1.54 | 156 ×3.03 |  |
| C=4 long answers | 472 | 306 ×1.54 |  |  |
| C=8 | 598 | 332 ×1.80 | 169 ×3.54 |  |
| C=8 long answers | 594 | 330 ×1.80 |  | 180 ×3.30 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,228 | 3,649 ×1.16 | 3,094 ×1.37 | 3,621 ×1.17 |
| Decode @24K | 105 | 94.5 ×1.12 | 87.5 ×1.20 | 93.7 ×1.12 |
| C=1 | 115 | 101 ×1.15 | 93.0 ×1.24 |  |
| C=1 long answers | 115 | 101 ×1.15 |  | 99.8 ×1.16 |
| C=4 | 399 | 281 ×1.42 | 148 ×2.69 |  |
| C=4 long answers | 398 | 280 ×1.42 |  | 135 ×2.95 |
| C=8 | 534 | 376 ×1.42 | 160 ×3.33 |  |
| C=8 long answers | 528 | 315 ×1.67 |  | 142 ×3.71 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,208 | 3,468 ×1.21 | 2,513 ×1.67 |
| Decode @24K | 261 | 191 ×1.36 | 148 ×1.76 |
| C=1 | 258 | 182 ×1.42 | 144 ×1.79 |
| C=4 | 600 | 432 ×1.39 |  |
| C=8 | 837 | 436 ×1.92 |  |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 4,216 | 1,126 ×3.74 | 4,241 **×0.99** | 3,705 ×1.14 | 2,876 ×1.47 | 3,714 ×1.13 |
| Decode @24K | 78.6 | 69.6 ×1.13 | 78.6 ×1.00 | 67.8 ×1.16 | 69.2 ×1.14 | 72.8 ×1.08 |
| C=1 | 83.9 | 72.9 ×1.15 | 83.9 **×1.00** | 77.0 ×1.09 | 72.8 ×1.15 |  |
| C=1 long answers | 83.8 | 72.6 ×1.16 | 83.8 **×1.00** | 77.6 ×1.08 |  | 76.7 ×1.09 |
| C=4 | 302 | 266 ×1.14 | 303 **×1.00** | 252 ×1.20 | 136 ×2.22 |  |
| C=4 long answers | 302 | 263 ×1.15 | 302 **×1.00** | 252 ×1.20 |  | 108 ×2.80 |
| C=8 | 453 | 413 ×1.10 | 452 ×1.00 | 368 ×1.23 | 149 ×3.05 |  |
| C=8 long answers | 451 | 407 ×1.11 | 451 **×1.00** | 372 ×1.21 |  | 116 ×3.88 |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,210 | 1,123 ×3.75 | 4,215 **×1.00** | 3,451 ×1.22 | 2,397 ×1.76 |
| Decode @24K | 202 | 188 ×1.07 | 202 **×1.00** | 173 ×1.17 | 131 ×1.54 |
| C=1 | 204 | 180 ×1.14 | 204 ×1.00 | 164 ×1.24 | 125 ×1.63 |
| C=4 | 567 | 340 ×1.67 | 569 **×1.00** | 428 ×1.33 |  |
| C=8 | 844 | 478 ×1.76 | 849 **×0.99** | 519 ×1.62 |  |

**NVFP4** ([`unsloth/Qwen3.8-27B-NVFP4`](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 10,527 | 8,121 ×1.30 | 8,394 ×1.25 |
| Decode @24K | 72.8 | 68.2 ×1.07 | 40.8 ×1.78 |
| C=1 | 77.2 | 69.5 ×1.11 | 41.7 ×1.85 |
| C=4 | 286 | 259 ×1.11 | 83.2 ×3.44 |
| C=8 | 453 | 423 ×1.07 | 83.4 ×5.43 |

**NVFP4** ([`unsloth/Qwen3.8-27B-NVFP4`](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| Prefill 24K | 10,401 | 7,739 ×1.34 |
| Decode @24K | 184 | 162 ×1.13 |
| C=1 | 180 | 151 ×1.19 |
| C=4 | 601 | 407 ×1.48 |
| C=8 | 905 | 422 ×2.14 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx5090.md).

## Measurement

- NVIDIA GeForce RTX 5090: driver 615.71.09, power limit 575 W.
- NInferno 0.1.0-beta.1, 0.1.0-beta.2-rc.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec dflash2 --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 5
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 5 
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec mtp --draft-tokens 5 
--max-context 32768 --max-concurrency 8 --spec none
```
