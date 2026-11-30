# RTX 4060 Ti 16 GB: NInferno against other engines

AD106, sm_89, 16 GB · [all comparisons](../README.md) · [NInferno on this GPU](../../gpus/rtx4060ti.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×2.45 (1.57–3.35) · 14/14 | ×1.22 (1.03–1.81) · 14/14 | ×1.05 (1.01–1.19) · 14/14 | ×1.05 (1.01–1.15) · 14/14 | ×1.03 (1.00–1.15) · 13/13 |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×1.10 (1.03–1.20) · 8/8 | ×1.09 (1.02–1.16) · 8/8 | ×1.12 (1.03–1.17) · 7/7 |
| [NInferno exact](../engines/ninferno-exact.md) | mtp ×3 | ×3.11 (1.97–3.35) · 5/5 | ×1.07 (1.03–1.13) · 5/5 | ×1.05 (1.01–1.15) · 5/5 | ×1.41 (0.97–1.56) · 4/5 | ×1.37 (0.94–1.70) · 4/5 |
| [NInferno int8](../engines/ninferno-int8.md) | off | **×1.00** (1.00–1.00) · 6/12 | ×1.00 (1.00–1.00) · 3/12 | ×1.00 (1.00–1.00) · 3/12 | **×1.00** (1.00–1.00) · 2/12 | **×1.00** (1.00–1.00) · 5/12 |
| [NInferno int8](../engines/ninferno-int8.md) | off, long answers | – | – | ×1.00 (1.00–1.00) · 2/9 | ×1.00 (1.00–1.00) · 1/9 | **×1.00** (1.00–1.00) · 3/9 |
| [NInferno int8](../engines/ninferno-int8.md) | mtp ×3 | **×1.00** (1.00–1.00) · 1/10 | ×1.00 (1.00–1.00) · 1/10 | ×1.00 (1.00–1.00) · 4/10 | ×1.00 (1.00–1.01) · 7/10 | **×1.00** (0.96–1.02) · 4/10 |
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.12 (1.02–1.27) · 17/17 | ×1.06 (1.03–1.26) · 17/17 | ×1.06 (1.01–1.29) · 17/17 | ×1.15 (1.05–1.37) · 16/16 | ×1.46 (0.99–1.75) · 13/14 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 4 bits | **×0.95** · 0/1 | ×1.12 · 1/1 | ×1.07 · 1/1 | ×1.19 · 1/1 | ×1.58 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 8 bits | ×1.11 · 1/1 | ×1.09 · 1/1 | ×1.07 · 1/1 | ×1.18 · 1/1 | ×1.27 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, batch 512 | – | – | – | – | ×1.27 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 8192 | – | – | ×1.14 · 1/1 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.06 (1.01–1.29) · 17/17 | ×1.15 (1.05–1.36) · 16/16 | ×1.34 (1.00–1.62) · 14/14 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 4 bits | – | – | ×1.07 · 1/1 | ×1.19 · 1/1 | ×1.58 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 8 bits | – | – | ×1.07 · 1/1 | ×1.19 · 1/1 | ×1.27 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, batch 512 | – | – | – | – | ×1.10 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 8192 | – | – | ×1.14 · 1/1 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.18 (1.10–1.29) · 10/10 | ×1.22 (1.16–1.54) · 10/10 | ×1.31 (1.20–1.44) · 10/10 | ×1.33 (1.11–1.58) · 10/10 | ×1.58 (1.28–2.24) · 7/7 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, context 2048 | – | – | – | – | ×1.39 (1.34–1.44) · 2/2 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, context 8192 | – | – | ×1.43 · 1/1 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.22 (1.07–1.49) · 15/15 | ×1.06 (1.03–1.18) · 15/15 | ×1.06 (1.03–1.23) · 13/13 | ×1.75 (1.17–2.18) · 13/13 | ×2.33 (1.44–2.44) · 11/11 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 4 bits | ×1.10 · 1/1 | ×1.13 · 1/1 | ×1.08 · 1/1 | ×1.80 · 1/1 | ×2.52 · 1/1 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 8 bits | ×1.29 · 1/1 | ×1.10 · 1/1 | ×1.08 · 1/1 | ×1.80 · 1/1 | ×2.51 · 1/1 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×1.68 (1.31–1.95) · 8/8 | ×1.33 (1.23–1.44) · 8/8 | ×1.39 (1.24–1.58) · 8/8 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.13 (1.03–1.38) · 17/17 | ×1.06 (1.03–1.42) · 17/17 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 4 bits | **×0.95** · 0/1 | ×1.13 · 1/1 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 8 bits | ×1.12 · 1/1 | ×1.10 · 1/1 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.07 (1.01–1.36) · 16/16 | ×1.52 (1.10–2.01) · 15/15 | ×1.85 (1.07–2.49) · 12/12 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 4 bits | – | – | ×1.08 · 1/1 | – | ×2.10 · 1/1 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 8 bits | – | – | ×1.08 · 1/1 | ×1.66 · 1/1 | ×2.08 · 1/1 |
| [Ollama](../engines/ollama.md) | off, long answers, context 8192 | – | – | ×1.25 · 1/1 | – | – |
| [vLLM](../engines/vllm.md) | off | ×1.16 (0.93–1.21) · 3/4 | ×1.01 (0.99–1.02) · 3/4 | ×1.01 (0.98–1.03) · 3/4 | **×0.98** (0.98–0.99) · 0/5 | **×0.97** (0.96–0.98) · 0/5 |
| [vLLM](../engines/vllm.md) | off, KV 8 bits | ×1.26 · 1/1 | **×0.99** · 0/1 | **×0.99** · 0/1 | ×1.00 · 1/1 | **×1.00** · 0/1 |
| [vLLM](../engines/vllm.md) | off, context 2048 | – | – | **×1.00** · 0/1 | – | – |
| [vLLM](../engines/vllm.md) | off, context 8192 | – | – | ×1.01 (1.00–1.02) · 2/2 | – | – |
| [vLLM](../engines/vllm.md) | dflash ×7 | ×1.20 · 1/1 | ×1.75 · 1/1 | ×1.25 · 1/1 | ×1.74 (1.13–2.12) · 3/3 | ×1.90 (1.21–2.60) · 2/2 |
| [vLLM](../engines/vllm.md) | mtp ×3 | **×0.97** · 0/1 | ×1.72 · 1/1 | ×1.53 · 1/1 | ×1.30 · 1/1 | ×1.21 · 1/1 |
| [vLLM](../engines/vllm.md) | mtp ×3, context 8192 | – | – | ×1.53 · 1/1 | – | – |
| [SGLang](../engines/sglang.md) | off | ×1.15 (0.57–1.21) · 3/4 | **×1.00** (0.99–1.01) · 2/4 | **×1.00** (0.98–1.01) · 2/4 | **×0.99** (0.98–1.14) · 1/5 | **×0.97** (0.96–1.53) · 1/5 |
| [SGLang](../engines/sglang.md) | off, KV 8 bits | ×1.29 · 1/1 | **×0.99** · 0/1 | **×0.99** · 0/1 | ×1.00 · 1/1 | ×1.00 · 1/1 |
| [SGLang](../engines/sglang.md) | off, context 2048 | – | – | ×1.05 (1.00–1.10) · 2/2 | ×1.14 · 1/1 | ×1.53 · 1/1 |
| [SGLang](../engines/sglang.md) | off, context 8192 | – | – | ×1.06 (1.01–1.10) · 2/2 | – | – |
| [SGLang](../engines/sglang.md) | dflash ×7 | ×1.18 · 1/1 | ×1.30 · 1/1 | ×1.33 · 1/1 | ×1.23 · 1/1 | ×1.54 · 1/1 |
| [ninfer-all](../engines/ninfer-all.md) | off | ×1.05 (0.95–1.16) · 1/2 | ×1.02 (1.02–1.02) · 2/2 | ×1.04 (1.01–1.07) · 2/2 | **×0.99** · 0/1 | ×1.09 · 1/1 |
| [ninfer-all](../engines/ninfer-all.md) | mtp ×3 | – | – | – | ×1.03 · 1/1 | – |

## [Qwen3.8-27B](../models/qwen3.8-27b.md)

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

## [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md)

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,519 | 3,636 ×1.24 | 3,028 ×1.49 | 3,585 ×1.26 |
| Decode @24K | 104 | 83.5 ×1.24 | 87.7 ×1.18 | 83.0 ×1.25 |
| C=1 | 125 | 96.8 ×1.29 | 102 ×1.23 |  |
| C=1 long answers | 124 | 96.8 ×1.29 |  | 95.5 ×1.30 |
| C=4 | 292 | 235 ×1.24 | 139 ×2.11 |  |
| C=4 long answers | 294 | 237 ×1.24 |  | 185 ×1.59 |
| C=8 | 356 | 243 ×1.47 | 149 ×2.39 |  |
| C=8 long answers | 363 | 282 ×1.29 |  | 172 ×2.11 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 4,238 | 1,875 ×2.26 | 4,237 ×1.00 | 3,487 ×1.22 | 2,942 ×1.44 | 3,453 ×1.23 |
| Decode @24K | 91.2 | 83.9 ×1.09 | 91.2 ×1.00 | 74.1 ×1.23 | 78.6 ×1.16 | 73.7 ×1.24 |
| C=1 | 107 | 96.0 ×1.11 | 107 ×1.00 | 84.0 ×1.27 |  |  |
| C=1 long answers | 106 | 95.7 ×1.11 | 106 **×1.00** | 83.8 ×1.27 |  | 83.3 ×1.28 |
| C=4 | 258 | 236 ×1.09 | 258 **×1.00** | 206 ×1.25 |  |  |
| C=4 long answers | 261 | 239 ×1.09 | 261 **×1.00** | 209 ×1.25 |  | 157 ×1.66 |
| C=8 | 339 | 303 ×1.12 | 340 **×1.00** | 220 ×1.54 |  |  |
| C=8 long answers | 347 | 311 ×1.12 | 348 **×1.00** | 254 ×1.37 |  | 169 ×2.05 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 185 | 129 ×1.43 |
| C=8 (context 2048) | 427 | 319 ×1.34 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,203 | 1,857 ×2.26 | 4,205 **×1.00** | 3,260 ×1.29 |
| Decode @24K | 169 | 155 ×1.09 | 169 ×1.00 | 122 ×1.38 |
| C=1 | 185 | 172 ×1.08 | 185 ×1.00 | 129 ×1.44 |
| C=4 | 341 | 219 ×1.56 | 341 **×1.00** | 264 ×1.29 |
| C=8 | 450 | 265 ×1.70 | 443 ×1.02 |  |

## [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md)

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,012 | 3,287 ×1.22 | 2,898 ×1.38 | 3,472 ×1.16 |
| Decode @24K | 84.1 | 66.9 ×1.26 | 59.1 ×1.42 | 82.7 ×1.02 |
| C=1 | 102 | 88.0 ×1.16 |  | 95.1 ×1.07 |
| C=1 long answers | 101 | 88.1 ×1.15 | 74.7 ×1.36 |  |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 92.3 | 81.0 ×1.14 |  |
| C=1 long answers (context 8192) | 92.1 | 80.8 ×1.14 | 73.5 ×1.25 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,515 | 2,057 ×1.71 | 3,149 ×1.12 | 3,092 ×1.14 |
| Decode @24K | 77.5 | 43.1 ×1.80 | 62.6 ×1.24 | 62.3 ×1.24 |
| C=1 | 92.3 | 83.5 ×1.11 | 81.1 ×1.14 |  |
| C=1 long answers | 92.1 | 83.2 ×1.11 | 80.8 ×1.14 | 80.2 ×1.15 |
| C=4 | 221 | 196 ×1.13 | 195 ×1.13 |  |
| C=4 long answers | 221 | 195 ×1.13 | 196 ×1.13 | 146 ×1.52 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 273 | 215 ×1.27 |
| C=8 long answers | 275 | 250 ×1.10 |

## [gpt-oss-20b](../models/gpt-oss-20b.md)

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,925 | 2,434 ×2.02 | 3,872 ×1.27 | 4,078 ×1.21 | 3,840 ×1.28 |
| Decode @24K | 83.3 | 62.0 ×1.34 | 77.2 ×1.08 | 77.9 ×1.07 | 76.9 ×1.08 |
| C=1 | 97.1 | 94.3 ×1.03 | 91.6 ×1.06 | 92.2 ×1.05 |  |
| C=1 long answers | 97.1 | 94.2 ×1.03 | 90.2 ×1.08 |  | 90.6 ×1.07 |
| C=4 | 188 | 183 ×1.02 | 166 ×1.13 | 149 ×1.26 |  |
| C=4 long answers | 195 | 192 ×1.02 | 173 ×1.13 |  | 154 ×1.27 |
| C=8 | 245 | 239 ×1.02 | 193 ×1.27 | 165 ×1.49 |  |
| C=8 long answers | 261 | 253 ×1.03 | 186 ×1.41 |  | 161 ×1.63 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,690 | 1,977 ×2.37 |  |
| Decode @24K | 62.0 | 49.2 ×1.26 |  |
| C=1 | 69.2 | 67.5 ×1.03 |  |
| C=4 | 157 | 153 ×1.02 | 138 ×1.14 |
| C=8 | 212 | 206 ×1.03 | 139 ×1.53 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [SGLang](../engines/sglang.md) |
|---|---:|---:|
| C=1 (context 8192) | 69.2 | 62.7 ×1.10 |
| C=1 (context 2048) | 69.2 | 62.7 ×1.10 |
| C=4 (context 2048) | 157 | 139 ×1.14 |
| C=8 (context 2048) | 214 | 140 ×1.53 |

## [Muse Glimmer 30B](../models/muse-glimmer-30b.md)

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 950 | 325 ×2.92 | 928 ×1.02 | 886 ×1.07 | 922 ×1.03 |
| Decode @24K | 21.2 | 15.4 ×1.38 | 20.4 ×1.04 | 19.9 ×1.07 | 20.4 ×1.04 |
| C=1 | 21.6 | 19.5 ×1.10 | 21.4 ×1.01 |  |  |
| C=1 long answers | 21.6 | 19.5 ×1.11 | 21.3 ×1.01 |  | 21.3 ×1.01 |
| C=4 | 80.0 | 70.3 ×1.14 | 76.1 ×1.05 |  |  |
| C=4 long answers | 79.9 | 70.1 ×1.14 | 76.1 ×1.05 |  | 73.0 ×1.10 |
| C=8 | 122 | 108 ×1.13 | 123 **×0.99** |  |  |
| C=8 long answers | 122 | 107 ×1.14 | 122 ×1.00 |  | 114 ×1.07 |

## [Qwen3.5-9B](../models/qwen3.5-9b.md)

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,406 | 1,226 ×1.96 | 2,404 ×1.00 | 2,585 **×0.93** |
| Decode @24K | 39.2 | 38.2 ×1.03 | 39.2 ×1.00 | 38.3 ×1.02 |
| C=1 | 43.6 | 42.4 ×1.03 | 43.6 ×1.00 | 42.5 ×1.03 |
| C=4 | 158 | 157 ×1.01 | 158 **×1.00** | 160 **×0.99** |
| C=8 | 249 | 248 ×1.00 | 249 **×1.00** | 253 **×0.98** |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 43.6 | 42.5 ×1.02 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,389 | 1,212 ×1.97 | 2,386 ×1.00 | 2,457 **×0.97** |
| Decode @24K | 82.2 | 77.0 ×1.07 | 82.3 **×1.00** | 47.8 ×1.72 |
| C=1 | 84.4 | 83.8 ×1.01 | 84.4 ×1.00 | 55.3 ×1.53 |
| C=4 | 260 | 268 **×0.97** | 260 **×1.00** | 200 ×1.30 |
| C=8 | 371 | 393 **×0.94** | 374 **×0.99** | 307 ×1.21 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 84.4 | 55.3 ×1.53 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=4 | 254 | 146 ×1.74 |
| C=8 | 375 | 145 ×2.60 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,140 | 1,158 ×2.71 | 3,139 ×1.00 | 2,596 ×1.21 | 2,591 ×1.21 |
| Decode @24K | 38.3 | 37.2 ×1.03 | 38.3 ×1.00 | 38.9 **×0.99** | 38.9 **×0.99** |
| C=1 | 42.5 | 41.2 ×1.03 | 42.5 ×1.00 | 43.3 **×0.98** | 43.4 **×0.98** |
| C=4 | 156 | 153 ×1.02 | 156 **×1.00** | 160 **×0.98** | 160 **×0.98** |
| C=8 | 245 | 240 ×1.02 | 245 **×1.00** | 256 **×0.96** | 256 **×0.96** |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,245 | 2,568 ×1.26 | 2,518 ×1.29 |
| Decode @24K | 40.6 | 41.1 **×0.99** | 41.0 **×0.99** |
| C=1 | 42.9 | 43.3 **×0.99** | 43.4 **×0.99** |
| C=4 | 161 | 160 ×1.00 | 160 ×1.00 |
| C=8 | 257 | 257 **×1.00** | 256 ×1.00 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) |
|---|---:|---:|
| C=4 | 316 | 149 ×2.12 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 3,130 | 934 ×3.35 | 3,140 **×1.00** | 2,866 ×1.09 | 2,479 ×1.26 | 2,879 ×1.09 |
| Decode @24K | 44.8 | 42.6 ×1.05 | 44.8 **×1.00** | 42.5 ×1.05 | 42.2 ×1.06 | 42.3 ×1.06 |
| C=1 | 50.6 | 47.9 ×1.06 | 50.6 **×1.00** | 47.8 ×1.06 | 47.5 ×1.07 |  |
| C=1 long answers | 50.5 | 47.7 ×1.06 | 50.5 ×1.00 | 47.8 ×1.06 |  | 47.5 ×1.06 |
| C=4 | 179 | 173 ×1.04 | 179 **×1.00** | 157 ×1.14 | 104 ×1.73 |  |
| C=4 long answers | 179 | 171 ×1.05 | 179 **×1.00** | 157 ×1.14 |  | 112 ×1.59 |
| C=8 | 277 | 269 ×1.03 | 277 ×1.00 | 186 ×1.49 | 118 ×2.36 |  |
| C=8 long answers | 277 | 264 ×1.05 | 278 **×1.00** | 187 ×1.48 |  | 153 ×1.81 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,236 | 2,908 ×1.11 | 2,505 ×1.29 | 2,886 ×1.12 |
| Decode @24K | 47.9 | 44.0 ×1.09 | 43.6 ×1.10 | 43.6 ×1.10 |
| C=1 | 51.1 | 47.6 ×1.07 | 47.2 ×1.08 |  |
| C=1 long answers | 51.1 | 47.6 ×1.07 |  | 47.4 ×1.08 |
| C=4 | 186 | 157 ×1.18 | 104 ×1.80 |  |
| C=4 long answers | 186 | 157 ×1.19 |  | 112 ×1.66 |
| C=8 | 294 | 232 ×1.27 | 117 ×2.51 |  |
| C=8 long answers | 295 | 232 ×1.27 |  | 141 ×2.08 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,776 | 2,928 **×0.95** | 2,528 ×1.10 | 2,910 **×0.95** |
| Decode @24K | 49.4 | 44.1 ×1.12 | 43.9 ×1.13 | 43.8 ×1.13 |
| C=1 | 51.1 | 47.6 ×1.07 | 47.2 ×1.08 |  |
| C=1 long answers | 51.1 | 47.5 ×1.07 |  | 47.4 ×1.08 |
| C=4 | 186 | 157 ×1.19 | 104 ×1.80 |  |
| C=4 long answers | 186 | 157 ×1.19 |  |  |
| C=8 | 295 | 187 ×1.58 | 117 ×2.52 |  |
| C=8 long answers | 295 | 186 ×1.58 |  | 140 ×2.10 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,106 | 928 ×3.35 | 3,111 **×1.00** | 2,639 ×1.18 | 1,835 ×1.69 |
| Decode @24K | 98.9 | 95.9 ×1.03 | 98.9 ×1.00 | 79.5 ×1.24 | 74.2 ×1.33 |
| C=1 | 104 | 100 ×1.04 | 104 **×1.00** | 79.7 ×1.31 | 75.1 ×1.39 |
| C=4 | 329 | 234 ×1.41 | 328 ×1.00 | 238 ×1.39 |  |
| C=8 | 481 | 351 ×1.37 | 474 ×1.01 | 304 ×1.58 |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,205 | 3,205 ×1.00 | 2,950 ×1.09 | 2,508 ×1.28 | 2,926 ×1.10 |
| Decode @24K | 46.9 | 46.9 **×1.00** | 44.5 ×1.06 | 44.1 ×1.06 | 44.2 ×1.06 |
| C=1 | 53.4 | 53.4 ×1.00 | 50.3 ×1.06 | 49.9 ×1.07 |  |
| C=1 long answers | 53.3 | 53.3 ×1.00 | 50.2 ×1.06 |  | 49.9 ×1.07 |
| C=4 | 189 | 189 **×1.00** | 164 ×1.16 | 118 ×1.60 |  |
| C=4 long answers | 189 | 189 ×1.00 | 163 ×1.16 |  | 125 ×1.51 |
| C=8 | 292 | 293 **×1.00** | 195 ×1.50 | 132 ×2.22 |  |
| C=8 long answers | 291 | 292 **×1.00** | 240 ×1.21 |  | 162 ×1.80 |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,177 | 3,177 **×1.00** | 2,714 ×1.17 | 1,851 ×1.72 |
| Decode @24K | 101 | 101 ×1.00 | 80.3 ×1.26 | 76.3 ×1.33 |
| C=1 | 110 | 110 ×1.00 | 82.3 ×1.34 | 77.1 ×1.43 |
| C=4 | 340 | 340 ×1.00 | 242 ×1.40 |  |
| C=8 | 496 | 501 **×0.99** | 344 ×1.44 |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,823 | 2,829 **×1.00** | 2,747 ×1.03 | 2,317 ×1.22 | 2,721 ×1.04 |
| Decode @24K | 36.0 | 35.9 ×1.00 | 34.4 ×1.05 | 34.2 ×1.05 | 34.3 ×1.05 |
| C=1 | 39.6 | 39.6 ×1.00 | 37.8 ×1.05 | 37.5 ×1.05 |  |
| C=1 long answers | 39.5 | 39.5 ×1.00 | 37.8 ×1.05 |  | 37.7 ×1.05 |
| C=4 | 141 | 141 **×1.00** | 128 ×1.10 | 80.7 ×1.75 |  |
| C=4 long answers | 141 | 141 ×1.00 | 128 ×1.10 |  | 104 ×1.35 |
| C=8 | 222 | 221 ×1.00 | 153 ×1.45 | 94.3 ×2.35 |  |
| C=8 long answers | 221 | 221 ×1.00 | 192 ×1.15 |  |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,792 | 2,803 **×1.00** | 2,537 ×1.10 | 1,735 ×1.61 |
| Decode @24K | 80.8 | 80.8 ×1.00 | 69.7 ×1.16 | 65.6 ×1.23 |
| C=1 | 83.0 | 83.0 ×1.00 | 69.1 ×1.20 | 66.1 ×1.26 |
| C=4 | 276 | 272 ×1.01 | 211 ×1.31 |  |
| C=8 | 399 | 414 **×0.96** | 291 ×1.37 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,300 | 3,307 **×1.00** | 3,121 ×1.06 | 2,625 ×1.26 | 3,093 ×1.07 |
| Decode @24K | 29.1 | 29.1 ×1.00 | 28.0 ×1.04 | 27.9 ×1.04 | 27.9 ×1.04 |
| C=1 | 31.4 | 31.4 ×1.00 | 30.2 ×1.04 | 30.1 ×1.04 |  |
| C=1 long answers | 31.3 | 31.3 ×1.00 | 30.2 ×1.04 |  |  |
| C=4 | 115 | 115 **×1.00** | 108 ×1.07 | 66.8 ×1.73 |  |
| C=4 long answers | 115 | 115 ×1.00 | 108 ×1.07 |  |  |
| C=8 | 181 | 181 ×1.00 | 129 ×1.41 | 79.3 ×2.29 |  |
| C=8 long answers | 181 | 181 **×1.00** | 128 ×1.41 |  | 115 ×1.57 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,268 | 3,279 **×1.00** | 2,871 ×1.14 | 1,941 ×1.68 |
| Decode @24K | 67.8 | 67.8 **×1.00** | 58.5 ×1.16 | 55.0 ×1.23 |
| C=1 | 67.1 | 67.1 ×1.00 | 55.5 ×1.21 | 54.0 ×1.24 |
| C=4 | 219 | 219 ×1.00 | 175 ×1.25 |  |
| C=8 | 314 | 314 **×1.00** | 246 ×1.28 |  |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,945 | 2,941 ×1.00 | 2,635 ×1.12 | 2,571 ×1.15 | 2,612 ×1.13 |
| Decode @24K | 61.0 | 61.0 ×1.00 | 57.3 ×1.06 | 56.8 ×1.07 | 57.0 ×1.07 |
| C=1 | 72.4 | 72.4 ×1.00 | 67.5 ×1.07 | 67.0 ×1.08 |  |
| C=1 long answers | 72.3 | 72.3 ×1.00 | 67.4 ×1.07 |  | 66.9 ×1.08 |
| C=4 | 246 | 247 **×1.00** | 202 ×1.22 | 136 ×1.81 |  |
| C=4 long answers | 246 | 246 ×1.00 | 201 ×1.22 |  | 140 ×1.75 |
| C=8 | 351 | 352 **×1.00** | 224 ×1.57 | 155 ×2.26 |  |
| C=8 long answers | 351 | 349 ×1.00 | 266 ×1.32 |  | 162 ×2.17 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,920 | 2,922 **×1.00** | 2,418 ×1.21 | 1,905 ×1.53 |
| Decode @24K | 121 | 121 ×1.00 | 91.3 ×1.33 | 87.1 ×1.39 |
| C=1 | 136 | 136 ×1.00 | 94.4 ×1.44 | 86.2 ×1.58 |
| C=4 | 341 | 340 ×1.00 | 252 ×1.35 |  |
| C=8 | 461 | 461 ×1.00 | 238 ×1.94 |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,115 | 3,126 **×1.00** | 2,907 ×1.07 | 2,484 ×1.25 | 2,881 ×1.08 |
| Decode @24K | 42.8 | 42.8 ×1.00 | 40.7 ×1.05 | 40.5 ×1.06 | 40.5 ×1.06 |
| C=1 | 48.1 | 48.1 ×1.00 | 45.6 ×1.05 | 45.3 ×1.06 |  |
| C=1 long answers | 48.0 | 48.0 ×1.00 | 45.5 ×1.05 |  | 45.3 ×1.06 |
| C=4 | 170 | 170 ×1.00 | 151 ×1.13 | 99.6 ×1.71 |  |
| C=4 long answers | 170 | 170 ×1.00 | 150 ×1.13 |  | 104 ×1.63 |
| C=8 | 265 | 265 **×1.00** | 151 ×1.75 | 114 ×2.33 |  |
| C=8 long answers | 264 | 263 ×1.00 | 180 ×1.47 |  | 132 ×2.01 |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,091 | 3,096 **×1.00** | 2,679 ×1.15 | 1,836 ×1.68 |
| Decode @24K | 92.0 | 92.0 ×1.00 | 76.4 ×1.20 | 74.7 ×1.23 |
| C=1 | 101 | 101 **×1.00** | 77.0 ×1.32 | 72.8 ×1.39 |
| C=4 | 314 | 314 ×1.00 | 233 ×1.35 |  |
| C=8 | 463 | 463 **×1.00** | 268 ×1.73 |  |

## [Qwen3.5-4B](../models/qwen3.5-4b.md)

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,104 | 1,830 ×2.79 | 5,093 ×1.00 | 4,272 ×1.19 | 4,293 ×1.19 |
| Decode @24K | 62.6 | 60.0 ×1.04 | 62.6 ×1.00 | 62.5 ×1.00 | 62.9 **×0.99** |
| C=1 | 74.8 | 71.2 ×1.05 | 74.8 ×1.00 | 74.5 ×1.00 | 75.7 **×0.99** |
| C=4 | 259 | 253 ×1.02 | 259 ×1.00 | 265 **×0.98** | 266 **×0.98** |
| C=8 | 398 | 390 ×1.02 | 398 ×1.00 | 408 **×0.97** | 409 **×0.97** |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,970 | 4,136 ×1.20 | 4,208 ×1.18 |
| Decode @24K | 146 | 83.7 ×1.75 | 113 ×1.30 |
| C=1 | 170 | 135 ×1.25 | 128 ×1.33 |
| C=4 | 444 | 393 ×1.13 | 362 ×1.23 |
| C=8 | 632 | 524 ×1.21 | 410 ×1.54 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 5,078 | 1,628 ×3.12 | 5,093 **×1.00** | 4,468 ×1.14 | 3,711 ×1.37 | 4,431 ×1.15 |
| Decode @24K | 73.1 | 68.3 ×1.07 | 73.1 **×1.00** | 66.6 ×1.10 | 66.7 ×1.10 | 66.7 ×1.10 |
| C=1 | 90.2 | 83.1 ×1.09 | 90.2 ×1.00 | 81.2 ×1.11 | 81.1 ×1.11 |  |
| C=1 long answers | 90.2 | 82.9 ×1.09 | 90.2 **×1.00** | 80.9 ×1.11 |  | 80.6 ×1.12 |
| C=4 | 306 | 289 ×1.06 | 306 **×1.00** | 239 ×1.28 | 165 ×1.85 |  |
| C=4 long answers | 306 | 286 ×1.07 | 306 **×1.00** | 244 ×1.25 |  | 152 ×2.01 |
| C=8 | 449 | 435 ×1.03 | 448 ×1.00 | 336 ×1.34 | 187 ×2.40 |  |
| C=8 long answers | 448 | 431 ×1.04 | 448 **×1.00** | 344 ×1.30 |  | 180 ×2.49 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,041 | 1,622 ×3.11 | 5,047 **×1.00** | 4,077 ×1.24 | 2,590 ×1.95 |
| Decode @24K | 152 | 148 ×1.03 | 153 **×1.00** | 98.9 ×1.54 | 108 ×1.42 |
| C=1 | 177 | 168 ×1.05 | 177 ×1.00 | 125 ×1.42 | 113 ×1.57 |
| C=4 | 512 | 376 ×1.36 | 514 **×1.00** | 325 ×1.58 |  |
| C=8 | 728 | 537 ×1.35 | 736 **×0.99** | 325 ×2.24 |  |

## [Qwen3-8B](../models/qwen3-8b.md)

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,251 | 1,075 ×2.09 | 2,012 ×1.12 | 2,025 ×1.11 |
| Decode @24K | 32.6 | 18.4 ×1.77 | 32.2 ×1.01 | 32.4 ×1.01 |
| C=1 | 53.4 | 52.7 ×1.01 | 52.5 ×1.02 | 52.8 ×1.01 |
| C=4 | 201 | 190 ×1.06 | 203 **×0.99** | 203 **×0.99** |
| C=8 | 323 | 292 ×1.11 | 330 **×0.98** | 328 **×0.98** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,506 | 957 ×1.57 |  | 2,652 **×0.57** |
| Decode @24K | 22.9 | 14.9 ×1.54 |  | 22.9 ×1.00 |
| C=1 | 31.6 | 31.4 ×1.01 |  | 31.5 ×1.00 |
| C=4 | 121 | 117 ×1.03 | 124 **×0.98** | 123 **×0.99** |
| C=8 | 195 | 184 ×1.06 | 203 **×0.96** | 202 **×0.97** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 31.6 | 31.6 ×1.00 | 31.5 ×1.01 |
| C=1 (context 2048) | 31.6 | 31.6 **×1.00** | 31.4 ×1.00 |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,235 | 883 ×2.53 | 2,168 ×1.03 | 2,036 ×1.10 | 2,145 ×1.04 |
| Decode @24K | 33.4 | 18.5 ×1.81 | 32.5 ×1.03 | 32.5 ×1.03 | 32.4 ×1.03 |
| C=1 | 55.4 | 52.8 ×1.05 | 53.9 ×1.03 | 53.6 ×1.03 |  |
| C=1 long answers | 55.4 | 52.6 ×1.05 | 53.9 ×1.03 |  | 53.6 ×1.03 |
| C=4 | 202 | 187 ×1.08 | 192 ×1.05 | 173 ×1.17 |  |
| C=4 long answers | 201 | 184 ×1.09 | 192 ×1.05 |  | 139 ×1.45 |
| C=8 | 319 | 285 ×1.12 | 298 ×1.07 | 221 ×1.44 |  |
| C=8 long answers | 318 | 280 ×1.14 | 297 ×1.07 |  | 186 ×1.71 |

## Not comparable

Measured, but left out of the comparison:

- Gemma 4 26B-A4B, gemma-4-26B-A4B-it-UD-IQ3_XXS, speculation off, C=1 (context 8192): ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Muse Glimmer 30B, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- Muse Glimmer 30B, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- Qwen3.5-9B, Qwen3.5-9B-Q4_K_M, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.5-9B, Qwen3.5-9B-Q6_K, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.5-9B, Qwen3.5-9B-Q8_0, speculation off, C=1 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.5-9B, Qwen3.5-9B-Q8_0, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation mtp ×3, C=1 (context 8192): ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.

<sub>Measured 2026-11-27 – 2026-11-30 · [methodology](../../methodology.md)</sub>
