# Qwen3.8-27B: NInferno against other engines

[`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) · [all comparisons](../README.md) · [NInferno with this model](../../models/qwen3.8-27b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×3.67 (1.72–5.78) · 13/13 | ×1.26 (1.06–5.41) · 13/13 | ×1.29 (1.08–4.78) · 13/13 | ×1.15 (1.02–1.64) · 11/11 | ×1.12 (1.06–1.25) · 11/11 |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×1.34 (1.16–2.11) · 8/8 | ×1.29 (1.15–1.65) · 8/8 | ×1.21 (1.11–1.27) · 8/8 |
| [NInferno exact](../engines/ninferno-exact.md) | mtp ×3 | ×3.74 (1.72–5.77) · 10/10 | ×1.12 (1.02–2.95) · 10/10 | ×1.15 (1.03–3.74) · 10/10 | ×1.45 (0.93–1.81) · 7/8 | ×1.55 (0.81–1.95) · 6/8 |
| [NInferno int8](../engines/ninferno-int8.md) | off | **×1.00** (0.99–2.10) · 4/13 | ×1.00 (0.99–1.02) · 4/13 | ×1.00 (0.99–1.02) · 6/13 | **×1.00** (0.99–1.01) · 3/11 | **×1.00** (0.99–1.02) · 5/11 |
| [NInferno int8](../engines/ninferno-int8.md) | off, long answers | – | – | ×1.00 (0.99–1.02) · 2/9 | **×1.00** (1.00–1.00) · 3/8 | **×1.00** (1.00–1.00) · 2/8 |
| [NInferno int8](../engines/ninferno-int8.md) | mtp ×3 | **×1.00** (0.99–2.09) · 3/10 | **×1.00** (0.99–1.01) · 3/10 | **×1.00** (0.98–1.01) · 4/10 | ×1.00 (1.00–1.18) · 5/8 | ×1.01 (0.99–1.35) · 6/8 |
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.13 (0.46–1.18) · 21/23 | ×1.12 (1.03–1.69) · 23/23 | ×1.13 (1.04–1.86) · 23/23 | ×1.38 (1.15–1.97) · 23/23 | ×1.43 (1.12–1.80) · 17/17 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 4 bits | **×0.97** (0.91–1.13) · 1/4 | ×1.30 (1.23–1.82) · 4/4 | ×1.14 (1.13–1.84) · 4/4 | ×1.64 (1.47–1.92) · 4/4 | ×1.54 (1.43–1.97) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 8 bits | ×1.11 (1.04–1.18) · 4/4 | ×1.25 (1.17–1.91) · 4/4 | ×1.14 (1.13–1.85) · 4/4 | ×1.63 (1.47–1.93) · 4/4 | ×1.67 (1.48–1.77) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 2048 | – | – | – | – | ×1.69 (1.34–1.96) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 8192 | – | – | ×1.80 · 1/1 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.12 (1.02–1.82) · 23/23 | ×1.38 (1.08–1.93) · 23/23 | ×1.50 (0.99–1.80) · 16/17 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 4 bits | – | – | ×1.14 (1.13–1.83) · 4/4 | ×1.64 (1.47–1.91) · 4/4 | ×1.85 (1.41–1.97) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 8 bits | – | – | ×1.14 (1.12–1.84) · 4/4 | ×1.63 (1.47–1.92) · 4/4 | ×1.66 (1.47–1.77) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 2048 | – | – | – | – | ×1.54 (1.33–2.16) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 8192 | – | – | ×1.80 · 1/1 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.20 (0.47–1.24) · 13/15 | ×1.26 (0.82–1.41) · 13/15 | ×1.30 (1.11–1.45) · 15/15 | ×1.23 (0.74–1.45) · 14/15 | ×1.58 (0.39–1.92) · 9/11 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, context 2048 | – | – | – | – | ×1.47 (1.44–1.49) · 2/2 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, context 8192 | – | – | ×1.36 · 1/1 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.22 (1.08–1.47) · 22/22 | ×1.16 (1.05–1.55) · 22/22 | ×1.15 (1.02–1.64) · 21/21 | ×2.36 (1.83–3.03) · 21/21 | ×3.00 (2.01–3.54) · 16/16 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 4 bits | ×1.02 (0.94–1.17) · 2/4 | ×1.28 (1.16–1.87) · 4/4 | ×1.25 (1.15–1.83) · 4/4 | ×2.70 (2.41–2.96) · 4/4 | ×2.89 (2.69–3.06) · 3/3 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 8 bits | ×1.17 (1.06–1.24) · 4/4 | ×1.25 (1.12–1.98) · 4/4 | ×1.25 (1.14–1.83) · 4/4 | ×2.76 (2.54–2.97) · 2/2 | ×3.04 · 1/1 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, context 2048 | – | – | – | – | ×2.71 (2.43–2.89) · 3/3 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, context 8192 | – | – | ×1.80 · 1/1 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×1.53 (1.24–1.89) · 12/12 | ×1.67 (1.05–2.23) · 12/12 | ×1.68 (1.31–3.20) · 12/12 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3, context 8192 | – | – | ×1.65 · 1/1 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.13 (0.47–1.18) · 21/23 | ×1.09 (1.03–1.66) · 23/23 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 4 bits | **×0.97** (0.91–1.13) · 2/4 | ×1.32 (1.24–1.84) · 4/4 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 8 bits | ×1.12 (1.04–1.18) · 4/4 | ×1.27 (1.18–1.93) · 4/4 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.10 (1.04–1.30) · 20/20 | ×1.90 (1.10–2.95) · 22/22 | ×2.34 (1.13–3.88) · 16/16 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 4 bits | – | – | ×1.15 (1.13–1.84) · 4/4 | ×1.96 (1.89–2.38) · 4/4 | ×2.10 (1.81–2.84) · 4/4 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 8 bits | – | – | ×1.15 (1.13–1.84) · 4/4 | ×1.98 (1.94–2.39) · 3/3 | ×2.21 (1.96–2.62) · 3/3 |
| [vLLM](../engines/vllm.md) | off | **×0.94** (0.58–1.30) · 1/2 | ×1.09 (1.07–1.10) · 2/2 | ×1.11 (1.11–1.11) · 2/2 | ×1.12 (1.11–1.14) · 2/2 | ×1.07 (1.07–1.07) · 2/2 |
| [vLLM](../engines/vllm.md) | mtp ×3 | **×0.98** (0.61–1.34) · 1/2 | ×1.76 (1.13–2.39) · 2/2 | ×1.17 (1.15–1.19) · 2/2 | ×1.24 (1.00–1.48) · 2/2 | ×1.70 (1.25–2.14) · 2/2 |
| [vLLM](../engines/vllm.md) | mtp ×3, context 8192 | – | – | ×1.15 · 1/1 | – | – |
| [SGLang](../engines/sglang.md) | off | **×0.92** (0.59–1.25) · 1/2 | ×1.44 (1.09–1.78) · 2/2 | ×1.47 (1.09–1.85) · 2/2 | ×2.52 (1.60–3.44) · 2/2 | ×3.98 (2.52–5.43) · 2/2 |
| [ninfer-all](../engines/ninfer-all.md) | off | **×0.95** (0.53–0.98) · 0/6 | ×1.03 (1.00–1.05) · 5/6 | **×1.00** (0.94–1.02) · 3/6 | ×1.01 (0.99–1.04) · 5/6 | ×1.08 (0.85–1.11) · 5/6 |
| [ninfer-all](../engines/ninfer-all.md) | mtp ×3 | **×0.95** (0.52–0.96) · 0/4 | ×1.04 (0.81–1.08) · 3/4 | ×1.03 (1.03–1.07) · 4/4 | ×1.01 (0.61–1.03) · 3/6 | **×0.93** (0.30–0.99) · 0/4 |

## [RTX 5090](../gpus/rtx5090.md)

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,281 | 3,503 ×1.22 | 2,383 ×1.80 | 4,475 **×0.96** |
| Decode @24K | 256 | 182 ×1.41 | 125 ×2.05 | 237 ×1.08 |
| C=1 | 251 | 177 ×1.42 | 122 ×2.05 | 235 ×1.07 |
| C=4 | 603 | 416 ×1.45 |  | 604 **×1.00** |
| C=8 | 851 | 510 ×1.67 |  | 861 **×0.99** |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 6,102 | 2,008 ×3.04 | 2,907 ×2.10 | 10,602 **×0.58** | 10,263 **×0.59** |
| Decode @24K | 77.3 | 73.0 ×1.06 | 77.3 ×1.00 | 70.0 ×1.10 | 70.7 ×1.09 |
| C=1 | 82.4 | 76.3 ×1.08 | 82.2 ×1.00 | 74.0 ×1.11 | 75.8 ×1.09 |
| C=4 | 304 | 286 ×1.06 | 301 ×1.01 | 267 ×1.14 | 190 ×1.60 |
| C=8 | 481 | 452 ×1.07 | 473 ×1.02 | 449 ×1.07 | 191 ×2.52 |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,062 | 1,995 ×3.04 | 2,897 ×2.09 | 9,886 **×0.61** |
| Decode @24K | 199 | 189 ×1.05 | 196 ×1.01 | 83.4 ×2.39 |
| C=1 | 190 | 177 ×1.08 | 189 ×1.01 | 166 ×1.15 |
| C=4 | 616 | 554 ×1.11 | 522 ×1.18 | 613 ×1.00 |
| C=8 | 883 | 769 ×1.15 | 655 ×1.35 | 707 ×1.25 |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 190 | 165 ×1.15 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,208 | 3,468 ×1.21 | 2,513 ×1.67 |
| Decode @24K | 261 | 191 ×1.36 | 148 ×1.76 |
| C=1 | 258 | 182 ×1.42 | 144 ×1.79 |
| C=4 | 600 | 432 ×1.39 |  |
| C=8 | 837 | 436 ×1.92 |  |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,210 | 1,123 ×3.75 | 4,215 **×1.00** | 3,451 ×1.22 | 2,397 ×1.76 |
| Decode @24K | 202 | 188 ×1.07 | 202 **×1.00** | 173 ×1.17 | 131 ×1.54 |
| C=1 | 204 | 180 ×1.14 | 204 ×1.00 | 164 ×1.24 | 125 ×1.63 |
| C=4 | 567 | 340 ×1.67 | 569 **×1.00** | 428 ×1.33 |  |
| C=8 | 844 | 478 ×1.76 | 849 **×0.99** | 519 ×1.62 |  |

**NVFP4** ([`unsloth/Qwen3.8-27B-NVFP4`](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 10,527 | 8,121 ×1.30 | 8,394 ×1.25 |
| Decode @24K | 72.8 | 68.2 ×1.07 | 40.8 ×1.78 |
| C=1 | 77.2 | 69.5 ×1.11 | 41.7 ×1.85 |
| C=4 | 286 | 259 ×1.11 | 83.2 ×3.44 |
| C=8 | 453 | 423 ×1.07 | 83.4 ×5.43 |

**NVFP4** ([`unsloth/Qwen3.8-27B-NVFP4`](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| Prefill 24K | 10,401 | 7,739 ×1.34 |
| Decode @24K | 184 | 162 ×1.13 |
| C=1 | 180 | 151 ×1.19 |
| C=4 | 601 | 407 ×1.48 |
| C=8 | 905 | 422 ×2.14 |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,140 | 1,821 ×1.18 | 1,661 ×1.29 | 1,818 ×1.18 | 2,174 **×0.98** |
| Decode @24K | 54.6 | 51.1 ×1.07 | 49.4 ×1.11 | 51.0 ×1.07 | 52.5 ×1.04 |
| C=1 | 59.9 | 55.6 ×1.08 | 53.1 ×1.13 |  | 59.4 ×1.01 |
| C=1 long answers | 59.8 | 54.8 ×1.09 |  | 55.4 ×1.08 |  |
| C=4 | 213 | 160 ×1.33 |  |  | 210 ×1.01 |
| C=4 long answers | 211 | 159 ×1.33 |  | 122 ×1.74 |  |
| C=8 | 294 |  |  |  | 264 ×1.11 |

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,129 | 1,736 ×1.23 |  |
| Decode @24K | 138 | 107 ×1.29 |  |
| C=1 | 142 | 102 ×1.39 |  |
| C=4 | 332 | 255 ×1.30 | 325 ×1.02 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,886 | 1,789 ×1.05 | 1,705 ×1.11 | 1,781 ×1.06 |
| Decode @24K | 77.0 | 66.0 ×1.17 | 60.8 ×1.27 | 64.5 ×1.19 |
| C=1 | 88.3 | 73.6 ×1.20 | 66.6 ×1.33 |  |
| C=1 long answers | 88.1 | 73.5 ×1.20 |  | 71.6 ×1.23 |
| C=4 | 270 | 175 ×1.54 | 99.8 ×2.71 |  |
| C=4 long answers | 269 | 175 ×1.54 |  | 121 ×2.22 |
| C=8 | 321 | 213 ×1.51 | 108 ×2.97 |  |
| C=8 long answers | 319 | 213 ×1.50 |  | 128 ×2.50 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 2,047 | 502 ×4.08 | 2,056 **×1.00** | 1,762 ×1.16 | 1,666 ×1.23 | 1,783 ×1.15 |
| Decode @24K | 59.0 | 42.0 ×1.40 | 59.0 **×1.00** | 53.3 ×1.11 | 51.2 ×1.15 | 53.9 ×1.09 |
| C=1 | 65.2 | 44.5 ×1.47 | 65.2 **×1.00** | 57.8 ×1.13 | 55.2 ×1.18 |  |
| C=1 long answers | 65.1 | 44.3 ×1.47 | 65.1 ×1.00 | 58.3 ×1.12 |  | 58.5 ×1.11 |
| C=4 | 225 | 160 ×1.41 | 226 **×1.00** | 154 ×1.46 | 91.5 ×2.46 |  |
| C=4 long answers | 225 | 158 ×1.42 | 224 ×1.00 | 159 ×1.41 |  | 99.1 ×2.26 |
| C=8 | 302 | 245 ×1.23 | 303 **×1.00** |  |  |  |
| C=8 long answers | 300 | 241 ×1.24 | 301 **×1.00** |  |  |  |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=8 (context 2048) | 289 | 216 ×1.34 | 100 ×2.89 |
| C=8 long answers (context 2048) | 287 | 183 ×1.57 |  |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,127 | 1,801 ×1.18 | 1,722 ×1.24 | 1,795 ×1.18 |
| Decode @24K | 62.8 | 52.2 ×1.20 | 53.9 ×1.16 | 51.5 ×1.22 |
| C=1 | 66.2 | 58.7 ×1.13 | 55.8 ×1.19 |  |
| C=1 long answers | 66.0 | 58.6 ×1.13 |  | 58.2 ×1.13 |
| C=4 | 236 | 160 ×1.47 | 92.6 ×2.54 |  |
| C=4 long answers | 234 | 159 ×1.47 |  | 98.2 ×2.39 |
| C=8 | 305 | 182 ×1.67 | 100 ×3.04 |  |
| C=8 long answers | 303 | 182 ×1.66 |  | 115 ×2.62 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,037 | 1,806 ×1.13 | 1,735 ×1.17 | 1,804 ×1.13 |
| Decode @24K | 64.4 | 51.6 ×1.25 | 54.3 ×1.19 | 51.3 ×1.26 |
| C=1 | 66.1 | 58.6 ×1.13 | 55.6 ×1.19 |  |
| C=1 long answers | 66.0 | 58.5 ×1.13 |  | 58.2 ×1.13 |
| C=4 | 235 | 160 ×1.47 | 94.1 ×2.50 |  |
| C=4 long answers | 234 | 159 ×1.47 |  | 98.3 ×2.38 |
| C=8 | 305 | 214 ×1.43 | 99.8 ×3.06 |  |
| C=8 long answers | 302 | 213 ×1.41 |  | 106 ×2.84 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 145 | 106 ×1.36 | 87.5 ×1.65 |
| C=8 (context 2048) | 445 | 299 ×1.49 |  |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,047 | 501 ×4.09 | 2,054 **×1.00** | 1,689 ×1.21 |
| Decode @24K | 146 | 112 ×1.30 | 146 **×1.00** | 109 ×1.34 |
| C=1 | 145 | 107 ×1.35 | 145 **×1.00** | 105 ×1.38 |
| C=4 | 325 | 179 ×1.81 | 324 ×1.00 | 263 ×1.23 |
| C=8 | 468 | 240 ×1.95 | 466 ×1.00 |  |

## [RTX 4090](../gpus/rtx4090.md)

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,402 | 2,740 ×1.24 | 1,803 ×1.89 | 3,576 **×0.95** |
| Decode @24K | 156 | 124 ×1.26 | 92.9 ×1.68 | 155 ×1.01 |
| C=1 | 160 | 120 ×1.33 | 93.9 ×1.70 | 155 ×1.03 |
| C=4 | 384 | 272 ×1.41 |  | 376 ×1.02 |
| C=8 | 518 | 293 ×1.77 |  | 556 **×0.93** |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,072 | 1,143 ×1.81 | 2,069 ×1.00 |
| Decode @24K | 44.7 | 35.6 ×1.26 | 44.7 ×1.00 |
| C=1 | 47.6 | 37.0 ×1.29 | 47.6 ×1.00 |
| C=4 | 147 | 143 ×1.03 | 147 ×1.00 |
| C=8 | 240 | 228 ×1.06 | 240 ×1.00 |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,063 | 1,133 ×1.82 | 2,060 ×1.00 |
| Decode @24K | 101 | 98.1 ×1.02 | 101 ×1.00 |
| C=1 | 97.0 | 93.4 ×1.04 | 97.0 ×1.00 |
| C=4 | 285 | 305 **×0.93** | 285 **×1.00** |
| C=8 | 371 | 457 **×0.81** | 368 ×1.01 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,344 | 2,747 ×1.22 | 1,895 ×1.77 |
| Decode @24K | 170 | 131 ×1.30 | 109 ×1.56 |
| C=1 | 170 | 130 ×1.30 | 108 ×1.58 |
| C=4 | 387 | 291 ×1.33 |  |
| C=8 | 513 | 360 ×1.43 |  |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,359 | 901 ×3.73 | 3,364 **×1.00** | 2,796 ×1.20 | 1,872 ×1.79 |
| Decode @24K | 123 | 110 ×1.12 | 123 ×1.00 | 105 ×1.17 | 88.7 ×1.38 |
| C=1 | 126 | 107 ×1.18 | 126 **×1.00** | 101 ×1.25 | 89.0 ×1.42 |
| C=4 | 368 | 260 ×1.42 | 370 **×1.00** | 272 ×1.35 |  |
| C=8 | 565 | 362 ×1.56 | 559 ×1.01 | 358 ×1.58 |  |

## [RTX 4070 Ti](../gpus/rtx4070ti.md)

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 1,658 | 540 ×3.07 | 1,662 **×1.00** | 1,473 ×1.13 | 1,357 ×1.22 | 1,468 ×1.13 |
| Decode @24K | 48.7 | 33.4 ×1.46 | 48.7 ×1.00 | 40.4 ×1.21 | 37.8 ×1.29 | 44.7 ×1.09 |
| C=1 | 56.9 | 36.7 ×1.55 | 56.9 ×1.00 | 49.6 ×1.15 | 47.0 ×1.21 |  |
| C=1 long answers | 56.8 | 36.6 ×1.55 | 56.8 ×1.00 | 50.2 ×1.13 |  | 51.2 ×1.11 |
| C=4 | 189 | 132 ×1.44 | 189 ×1.00 | 136 ×1.39 | 84.3 ×2.25 |  |
| C=4 long answers | 189 | 130 ×1.45 | 189 ×1.00 | 134 ×1.41 |  | 109 ×1.73 |
| C=8 | 252 | 202 ×1.25 | 252 ×1.00 |  |  |  |
| C=8 long answers | 251 | 198 ×1.27 | 251 ×1.00 |  |  |  |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=8 (context 2048) | 229 | 148 ×1.55 | 94.3 ×2.43 |
| C=8 long answers (context 2048) | 227 | 171 ×1.33 |  |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,716 | 1,486 ×1.15 | 1,385 ×1.24 | 1,476 ×1.16 |
| Decode @24K | 53.3 | 45.4 ×1.17 | 47.4 ×1.12 | 45.0 ×1.18 |
| C=1 | 58.0 | 51.5 ×1.13 | 50.6 ×1.14 |  |
| C=1 long answers | 57.9 | 51.5 ×1.12 |  | 51.1 ×1.13 |
| C=4 | 202 | 138 ×1.47 |  |  |
| C=4 long answers | 202 | 137 ×1.47 |  |  |
| C=8 | 254 | 171 ×1.48 |  |  |
| C=8 long answers | 253 | 172 ×1.47 |  | 114 ×2.21 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,492 | 1,495 **×1.00** | 1,399 ×1.07 | 1,485 ×1.00 |
| Decode @24K | 55.4 | 45.0 ×1.23 | 47.7 ×1.16 | 44.7 ×1.24 |
| C=1 | 57.9 | 51.3 ×1.13 | 50.5 ×1.15 |  |
| C=1 long answers | 57.8 | 51.2 ×1.13 |  | 51.1 ×1.13 |
| C=4 | 204 | 137 ×1.49 | 84.9 ×2.41 |  |
| C=4 long answers | 204 | 137 ×1.48 |  | 108 ×1.89 |
| C=8 | 253 | 173 ×1.47 | 94.2 ×2.69 |  |
| C=8 long answers | 253 | 131 ×1.93 |  | 114 ×2.21 |

## [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md)

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 962 | 848 ×1.13 | 797 ×1.21 | 842 ×1.14 | 1,011 **×0.95** |
| Decode @24K | 20.0 | 19.1 ×1.05 | 19.1 ×1.05 | 19.1 ×1.05 | 19.7 ×1.02 |
| C=1 | 22.2 | 21.1 ×1.05 | 21.0 ×1.06 |  | 22.0 ×1.01 |
| C=1 long answers | 22.2 | 21.1 ×1.05 |  | 21.1 ×1.06 |  |
| C=4 | 77.4 | 67.2 ×1.15 | 41.1 ×1.88 |  | 77.8 **×0.99** |
| C=4 long answers | 77.3 | 66.9 ×1.16 |  | 61.0 ×1.27 |  |
| C=8 | 121 |  |  |  | 111 ×1.09 |

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|
| Prefill 24K | 957 | 815 ×1.18 |  |
| Decode @24K | 51.0 | 42.7 ×1.19 |  |
| C=1 | 51.8 | 43.0 ×1.21 |  |
| C=4 | 133 | 118 ×1.13 | 130 ×1.03 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 942 | 285 ×3.30 | 943 **×1.00** | 795 ×1.18 | 722 ×1.31 |
| Decode @24K | 53.7 | 47.6 ×1.13 | 53.7 ×1.00 | 45.8 ×1.17 | 37.2 ×1.44 |
| C=1 | 55.1 | 48.0 ×1.15 | 55.1 ×1.00 | 45.6 ×1.21 | 40.8 ×1.35 |
| C=4 | 137 | 92.7 ×1.48 | 137 ×1.00 | 124 ×1.11 |  |
| C=8 | 200 | 130 ×1.53 | 199 ×1.00 |  |  |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 (context 2048) | 190 | 132 ×1.44 |

## [RTX 3090](../gpus/rtx3090.md)

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,552 | 1,398 ×1.11 | 1,117 ×1.39 | 1,620 **×0.96** |
| Decode @24K | 123 | 87.7 ×1.40 | 65.1 ×1.89 | 114 ×1.08 |
| C=1 | 119 | 84.5 ×1.41 | 66.0 ×1.81 | 116 ×1.03 |
| C=4 | 231 | 224 ×1.03 |  | 260 **×0.89** |
| C=8 | 338 | 214 ×1.58 |  | 367 **×0.92** |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 997 | 580 ×1.72 | 992 ×1.01 |
| Decode @24K | 38.0 | 32.3 ×1.18 | 37.3 ×1.02 |
| C=1 | 40.3 | 35.3 ×1.14 | 39.4 ×1.02 |
| C=4 | 134 | 131 ×1.02 | 135 **×0.99** |
| C=8 | 214 | 203 ×1.06 | 218 **×0.99** |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 994 | 578 ×1.72 | 991 ×1.00 |
| Decode @24K | 91.3 | 85.2 ×1.07 | 92.1 **×0.99** |
| C=1 | 86.8 | 84.3 ×1.03 | 88.4 **×0.98** |
| C=4 | 248 | 214 ×1.16 | 247 ×1.00 |
| C=8 | 276 | 300 **×0.92** | 276 **×1.00** |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,535 | 1,390 ×1.10 | 1,149 ×1.34 |
| Decode @24K | 122 | 90.7 ×1.34 | 70.0 ×1.74 |
| C=1 | 124 | 85.4 ×1.45 | 70.3 ×1.77 |
| C=4 | 254 | 223 ×1.14 |  |
| C=8 | 349 | 244 ×1.43 |  |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,561 | 416 ×3.76 | 1,563 **×1.00** | 1,393 ×1.12 | 1,141 ×1.37 |
| Decode @24K | 106 | 88.5 ×1.20 | 106 **×1.00** | 93.6 ×1.13 | 64.0 ×1.65 |
| C=1 | 104 | 89.6 ×1.15 | 104 **×1.00** | 89.0 ×1.16 | 62.7 ×1.65 |
| C=4 | 262 | 152 ×1.73 | 259 ×1.01 | 241 ×1.09 |  |
| C=8 | 389 | 217 ×1.79 | 383 ×1.02 | 257 ×1.51 |  |

## [RTX 3060](../gpus/rtx3060.md)

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=8 (context 2048) | 104 | 56.5 ×1.83 | 38.3 ×2.71 |
| C=8 long answers (context 2048) | 103 | 67.9 ×1.51 |  |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 504 | 553 **×0.91** | 534 **×0.94** | 551 **×0.91** |
| Decode @24K | 27.9 | 20.6 ×1.36 | 20.2 ×1.38 | 20.3 ×1.38 |
| C=1 | 28.7 | 24.8 ×1.16 | 21.8 ×1.32 |  |
| C=1 long answers | 28.6 | 24.8 ×1.16 |  | 24.7 ×1.16 |
| C=4 | 98.7 | 55.1 ×1.79 | 34.1 ×2.89 |  |
| C=4 long answers | 98.3 | 54.9 ×1.79 |  | 49.4 ×1.99 |
| C=8 | 109 | 68.0 ×1.60 | 37.7 ×2.89 |  |
| C=8 long answers | 108 | 61.3 ×1.77 |  | 59.9 ×1.81 |

## [RTX 2080 Ti](../gpus/rtx2080ti.md)

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 46.1 | 25.6 ×1.80 | 25.6 ×1.80 |
| C=1 long answers (context 8192) | 45.8 | 25.5 ×1.80 |  |
| C=8 (context 2048) | 143 | 72.9 ×1.96 |  |
| C=8 long answers (context 2048) | 141 | 65.4 ×2.16 |  |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 683 | 659 ×1.04 | 641 ×1.06 | 657 ×1.04 |
| Decode @24K | 43.6 | 22.9 ×1.91 | 22.0 ×1.98 | 22.6 ×1.93 |
| C=1 | 47.3 | 25.6 ×1.85 | 25.8 ×1.83 |  |
| C=1 long answers | 46.8 | 25.5 ×1.84 |  | 25.4 ×1.84 |
| C=4 | 119 | 61.6 ×1.93 | 40.0 ×2.97 |  |
| C=4 long answers | 118 | 61.6 ×1.92 |  | 60.8 ×1.94 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 619 | 662 **×0.94** | 641 **×0.97** | 657 **×0.94** |
| Decode @24K | 41.3 | 22.7 ×1.82 | 22.1 ×1.87 | 22.4 ×1.84 |
| C=1 | 46.9 | 25.5 ×1.84 | 25.6 ×1.83 |  |
| C=1 long answers | 46.5 | 25.5 ×1.83 |  | 25.3 ×1.84 |
| C=4 | 118 | 61.7 ×1.92 | 39.9 ×2.96 |  |
| C=4 long answers | 118 | 61.4 ×1.91 |  | 60.9 ×1.93 |
| C=8 | 143 | 72.7 ×1.97 |  |  |
| C=8 long answers | 142 | 72.5 ×1.97 |  | 71.6 ×1.99 |

## [Quadro GV100](../gpus/quadro-gv100.md)

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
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

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 398 | 848 **×0.47** | 320 ×1.24 | 770 **×0.52** |
| Decode @24K | 45.6 | 54.2 **×0.84** | 20.5 ×2.23 | 56.5 **×0.81** |
| C=1 | 64.9 | 53.8 ×1.21 | 20.3 ×3.20 | 62.9 ×1.03 |
| C=4 | 78.3 | 105 **×0.74** |  | 128 **×0.61** |
| C=8 | 50.9 | 120 **×0.42** |  | 168 **×0.30** |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 414 | 73.9 ×5.60 | 417 **×0.99** |
| Decode @24K | 19.7 | 5.1 ×3.85 | 19.7 ×1.00 |
| C=1 | 20.2 | 5.9 ×3.40 | 20.1 ×1.00 |

**NVFP4** ([`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 401 | 71.0 ×5.64 | 405 **×0.99** |
| Decode @24K | 33.1 | 14.4 ×2.29 | 33.0 ×1.00 |
| C=1 | 39.1 | 15.1 ×2.59 | 39.6 **×0.99** |

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 412 | 71.3 ×5.77 | 415 **×0.99** | 869 **×0.47** | 320 ×1.29 |
| Decode @24K | 41.9 | 14.2 ×2.95 | 41.9 **×1.00** | 51.0 **×0.82** | 39.8 ×1.05 |
| C=1 | 57.9 | 15.5 ×3.74 | 57.9 ×1.00 | 52.3 ×1.11 | 44.3 ×1.31 |
| C=4 | 115 |  |  | 113 ×1.02 |  |
| C=8 | 50.5 |  |  | 130 **×0.39** |  |

## Not comparable

Measured, but left out of the comparison:

- RTX 2080 Ti, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=1 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 2080 Ti, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=1 long answers (context 8192): Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 3060, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 3090, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=1 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 4070 Ti, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 4070 Ti, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 5090, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- RTX 5090, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=1 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- RTX 5090, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.

## Same weight width, different formats

A looser comparison: NInferno on one weights file against engines on another file of the same model and nominal width (a GGUF Q4 against AWQ 4-bit or NVFP4), everything else as above. The formats differ in what they keep, so these numbers also measure the format.

| GPU | Width | Speculation | Measurement | Engine and weights: tok/s |
|---|---:|---|---|---|
| RTX 5090 | 4 | dflash2 ×7 | Prefill 24K | NInferno NVFP4 10,294; NInfer qwen3_8_27b_nvfp4.ninfer 10,803 |
| RTX 5090 | 4 | dflash2 ×7 | Decode @24K | NInferno NVFP4 206; NInfer qwen3_8_27b_nvfp4.ninfer 203 |
| RTX 5090 | 4 | dflash2 ×7 | C=1 long answers | NInferno NVFP4 190; NInfer qwen3_8_27b_nvfp4.ninfer 191 |
| RTX 5090 | 4 | dflash2 ×7 | C=4 long answers | NInferno NVFP4 604; NInfer qwen3_8_27b_nvfp4.ninfer 590 |
| RTX 5090 | 4 | dflash2 ×7 | C=8 long answers | NInferno NVFP4 845; NInfer qwen3_8_27b_nvfp4.ninfer 888 |
| RTX 5090 | 4 | mtp ×3 | C=1 long answers | NInferno NVFP4 161; NInfer qwen3_8_27b_nvfp4.ninfer 153 |
| RTX 5090 | 4 | mtp ×3 | C=4 long answers | NInferno NVFP4 550; NInfer qwen3_8_27b_nvfp4.ninfer 513 |
| RTX 5090 | 4 | mtp ×3 | C=8 long answers | NInferno NVFP4 836; NInfer qwen3_8_27b_nvfp4.ninfer 821 |

<sub>Measured 2026-11-27 – 2026-11-30 · [methodology](../../methodology.md)</sub>
