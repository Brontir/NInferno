# RTX 4070 Ti: NInferno against other engines

AD104, sm_89, 12 GB · [all comparisons](../README.md) · [NInferno on this GPU](../../gpus/rtx4070ti.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×2.79 (2.01–3.43) · 9/9 | ×1.11 (1.07–2.69) · 9/9 | ×1.12 (1.04–1.55) · 9/9 | ×1.11 (1.03–1.44) · 10/10 | ×1.10 (1.03–1.27) · 10/10 |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×1.15 (1.13–1.55) · 5/5 | ×1.23 (1.10–1.45) · 5/5 | ×1.18 (1.08–1.28) · 5/5 |
| [NInferno exact](../engines/ninferno-exact.md) | mtp ×3 | ×3.27 (2.03–3.41) · 3/3 | ×1.09 (1.06–1.09) · 3/3 | ×1.09 (1.02–1.10) · 3/3 | ×1.38 (0.92–1.39) · 2/3 | ×1.41 (0.84–1.41) · 2/3 |
| [NInferno int8](../engines/ninferno-int8.md) | off | **×1.00** (1.00–1.00) · 2/12 | **×1.00** (1.00–1.00) · 0/12 | ×1.00 (1.00–1.00) · 1/12 | ×1.00 (1.00–1.06) · 8/12 | ×1.00 (1.00–1.05) · 7/12 |
| [NInferno int8](../engines/ninferno-int8.md) | off, long answers | – | – | ×1.00 (1.00–1.00) · 3/9 | ×1.00 (1.00–1.00) · 4/9 | **×1.00** (1.00–1.00) · 3/9 |
| [NInferno int8](../engines/ninferno-int8.md) | mtp ×3 | ×1.00 (1.00–1.00) · 6/8 | ×1.00 (1.00–1.06) · 4/8 | ×1.00 (1.00–1.06) · 4/8 | ×1.00 (0.99–1.00) · 6/8 | ×1.00 (0.99–1.00) · 5/8 |
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.12 (1.03–1.26) · 10/10 | ×1.07 (1.05–1.30) · 10/10 | ×1.07 (1.05–1.36) · 10/10 | ×1.26 (1.11–1.44) · 10/10 | ×1.50 (1.20–1.87) · 7/7 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 4 bits | **×0.98** (0.96–1.08) · 1/4 | ×1.24 (1.14–1.56) · 4/4 | ×1.16 (1.09–1.41) · 4/4 | ×1.45 (1.29–1.49) · 4/4 | ×1.70 (1.45–1.95) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 8 bits | ×1.15 (1.00–1.34) · 5/5 | ×1.19 (1.10–1.43) · 5/5 | ×1.13 (1.05–1.40) · 5/5 | ×1.42 (1.14–1.47) · 5/5 | ×1.49 (1.44–2.21) · 5/5 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 2048 | – | – | – | – | ×1.55 (1.41–1.68) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 8192 | – | – | ×1.36 · 1/1 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.08 (1.05–1.36) · 10/10 | ×1.25 (1.11–1.43) · 10/10 | ×1.52 (1.20–1.72) · 7/7 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 4 bits | – | – | ×1.16 (1.09–1.42) · 4/4 | ×1.45 (1.29–1.48) · 4/4 | ×1.52 (1.35–1.93) · 4/4 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 8 bits | – | – | ×1.12 (1.06–1.40) · 5/5 | ×1.42 (1.15–1.47) · 5/5 | ×1.48 (1.35–1.70) · 5/5 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 2048 | – | – | – | – | ×1.41 (1.33–1.45) · 3/3 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 8192 | – | – | ×1.35 · 1/1 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.21 (1.14–1.33) · 7/7 | ×1.33 (1.19–1.62) · 7/7 | ×1.36 (1.21–1.51) · 7/7 | ×1.48 (1.14–1.73) · 7/7 | ×1.89 (1.64–2.03) · 6/6 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, batch 512 | – | – | – | – | ×1.59 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, context 2048 | – | – | – | – | ×1.36 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3, context 8192 | – | – | ×1.21 · 1/1 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.30 (1.14–1.53) · 9/9 | ×1.09 (1.06–1.29) · 9/9 | ×1.09 (1.06–1.21) · 9/9 | ×1.75 (1.28–2.25) · 9/9 | ×2.29 (2.07–2.73) · 6/6 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 4 bits | ×1.12 (1.07–1.18) · 3/3 | ×1.16 (1.14–1.26) · 3/3 | ×1.15 (1.10–1.19) · 3/3 | ×2.19 (1.80–2.41) · 3/3 | ×2.69 (2.41–3.00) · 3/3 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 8 bits | ×1.28 (1.06–1.58) · 4/4 | ×1.12 (1.07–1.21) · 4/4 | ×1.12 (1.07–1.19) · 4/4 | ×1.79 (1.31–2.20) · 3/3 | ×2.41 (1.56–2.99) · 3/3 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, context 2048 | – | – | – | – | ×1.96 (1.48–2.43) · 2/2 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×1.84 (1.69–2.27) · 6/6 | ×1.42 (1.26–1.62) · 6/6 | ×1.52 (1.31–1.73) · 6/6 | – | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3, context 8192 | – | – | ×1.28 · 1/1 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.12 (1.04–1.21) · 9/9 | ×1.07 (1.03–1.13) · 9/9 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 4 bits | **×0.99** (0.97–1.12) · 2/4 | ×1.25 (1.14–1.63) · 4/4 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 8 bits | ×1.16 (1.02–1.39) · 5/5 | ×1.18 (1.12–1.52) · 5/5 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.08 (1.04–1.16) · 9/9 | ×1.92 (1.61–2.64) · 8/8 | ×2.83 (1.81–3.41) · 6/6 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 4 bits | – | – | ×1.16 (1.10–1.48) · 4/4 | ×2.17 (1.89–2.82) · 4/4 | ×2.98 (2.21–3.75) · 2/2 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 8 bits | – | – | ×1.13 (1.06–1.49) · 5/5 | ×2.10 (1.82–2.83) · 3/3 | ×2.53 (2.21–4.00) · 3/3 |
| [vLLM](../engines/vllm.md) | off | ×1.23 · 1/1 | ×1.03 · 1/1 | ×1.04 · 1/1 | ×1.01 (1.00–1.02) · 2/2 | **×1.00** (0.99–1.01) · 1/2 |
| [vLLM](../engines/vllm.md) | off, KV 8 bits | ×1.23 (1.12–1.35) · 2/2 | ×1.04 (1.03–1.04) · 2/2 | ×1.06 (1.05–1.06) · 2/2 | ×1.03 (1.01–1.05) · 2/2 | ×1.03 (0.99–1.06) · 1/2 |
| [vLLM](../engines/vllm.md) | off, context 2048 | – | – | ×1.06 · 1/1 | – | – |
| [vLLM](../engines/vllm.md) | off, context 8192 | – | – | ×1.07 · 1/1 | – | – |
| [vLLM](../engines/vllm.md) | dflash ×7 | ×1.24 · 1/1 | ×2.05 · 1/1 | ×1.26 · 1/1 | ×1.13 · 1/1 | ×1.25 · 1/1 |
| [SGLang](../engines/sglang.md) | off | ×1.17 (1.13–1.21) · 2/2 | ×1.01 (1.01–1.02) · 2/2 | ×1.02 (1.01–1.02) · 2/2 | **×0.99** (0.96–1.78) · 1/4 | **×0.99** (0.95–2.80) · 1/4 |
| [SGLang](../engines/sglang.md) | off, KV 8 bits | ×1.31 (1.15–1.36) · 3/3 | ×1.01 (1.00–1.03) · 2/3 | ×1.03 (0.99–1.03) · 2/3 | ×1.02 (0.96–1.84) · 2/4 | ×1.02 (0.95–2.94) · 2/4 |
| [SGLang](../engines/sglang.md) | off, context 2048 | – | – | **×1.00** (0.99–1.02) · 1/3 | ×1.37 (0.96–1.78) · 1/2 | ×1.88 (0.95–2.81) · 1/2 |
| [SGLang](../engines/sglang.md) | off, context 8192 | – | – | **×0.99** (0.98–1.02) · 1/3 | – | – |
| [SGLang](../engines/sglang.md) | dflash ×7 | – | – | – | ×1.98 · 1/1 | ×2.60 · 1/1 |

## [Qwen3.8-27B](../models/qwen3.8-27b.md)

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

## [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md)

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,565 | 2,973 ×2.54 | 7,567 **×1.00** | 6,027 ×1.26 |
| Decode @24K | 166 | 148 ×1.12 | 166 **×1.00** | 128 ×1.30 |
| C=1 | 199 | 167 ×1.19 | 199 **×1.00** | 146 ×1.36 |
| C=1 long answers | 199 | 166 ×1.20 | 199 **×1.00** | 146 ×1.36 |
| C=4 | 481 | 393 ×1.22 | 481 ×1.00 | 335 ×1.44 |
| C=4 long answers | 487 | 397 ×1.23 | 486 ×1.00 | 341 ×1.43 |
| C=8 | 608 | 513 ×1.18 | 606 ×1.00 |  |
| C=8 long answers | 623 | 527 ×1.18 | 623 **×1.00** |  |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 199 | 146 ×1.36 |
| C=1 long answers (context 8192) | 199 | 147 ×1.35 |
| C=8 (context 2048) | 609 | 363 ×1.68 |
| C=8 long answers (context 2048) | 624 | 430 ×1.45 |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 8,109 | 6,065 ×1.34 | 5,842 ×1.39 |
| Decode @24K | 180 | 126 ×1.43 | 119 ×1.52 |
| C=1 | 204 | 145 ×1.40 |  |
| C=1 long answers | 203 | 145 ×1.40 | 136 ×1.49 |
| C=4 | 478 | 337 ×1.42 |  |
| C=4 long answers | 482 | 340 ×1.42 |  |
| C=8 | 604 | 420 ×1.44 |  |
| C=8 long answers | 620 | 365 ×1.70 |  |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 6,588 | 6,124 ×1.08 | 5,879 ×1.12 |
| Decode @24K | 194 | 124 ×1.56 | 119 ×1.63 |
| C=1 | 204 | 145 ×1.41 |  |
| C=1 long answers | 204 | 144 ×1.42 | 138 ×1.48 |
| C=4 | 483 | 338 ×1.43 |  |
| C=4 long answers | 487 | 340 ×1.43 | 219 ×2.23 |
| C=8 | 610 | 420 ×1.45 |  |
| C=8 long answers | 624 | 429 ×1.46 |  |

## [Qwen3.5-9B](../models/qwen3.5-9b.md)

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,295 | 2,139 ×2.01 | 4,301 **×1.00** |
| Decode @24K | 66.7 | 60.4 ×1.11 | 66.8 **×1.00** |
| C=1 | 73.9 | 66.0 ×1.12 | 74.0 **×1.00** |
| C=4 | 252 | 245 ×1.03 | 238 ×1.06 |
| C=8 | 399 | 386 ×1.03 | 380 ×1.05 |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,267 | 2,106 ×2.03 | 4,267 ×1.00 |
| Decode @24K | 130 | 123 ×1.06 | 123 ×1.06 |
| C=1 | 136 | 133 ×1.02 | 129 ×1.06 |
| C=4 | 396 | 429 **×0.92** | 399 **×0.99** |
| C=8 | 528 | 626 **×0.84** | 527 ×1.00 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,590 | 2,004 ×2.79 | 5,593 **×1.00** |  |
| Decode @24K | 65.8 | 60.9 ×1.08 | 65.9 **×1.00** |  |
| C=1 | 72.9 | 66.7 ×1.09 | 72.9 ×1.00 |  |
| C=4 | 252 | 244 ×1.03 | 252 **×1.00** | 142 ×1.78 |
| C=8 | 397 | 380 ×1.04 | 398 **×1.00** | 142 ×2.80 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [SGLang](../engines/sglang.md) |
|---|---:|---:|
| C=1 (context 8192) | 72.8 | 74.0 **×0.98** |
| C=1 (context 2048) | 72.8 | 73.0 **×1.00** |
| C=4 (context 2048) | 252 | 142 ×1.78 |
| C=8 (context 2048) | 397 | 141 ×2.81 |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 8 bits

| Measurement | NInferno | [SGLang](../engines/sglang.md) |
|---|---:|---:|
| Prefill 24K | 5,808 | 4,429 ×1.31 |
| Decode @24K | 69.7 | 69.8 **×1.00** |
| C=1 | 73.4 | 74.0 **×0.99** |
| C=4 | 260 | 141 ×1.84 |
| C=8 | 415 | 141 ×2.94 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 5,495 | 1,603 ×3.43 | 5,506 **×1.00** | 4,935 ×1.11 | 4,177 ×1.32 | 4,920 ×1.12 |
| Decode @24K | 75.8 | 68.4 ×1.11 | 75.8 **×1.00** | 70.9 ×1.07 | 64.0 ×1.18 | 70.7 ×1.07 |
| C=1 | 85.3 | 75.7 ×1.13 | 85.3 **×1.00** | 79.6 ×1.07 | 75.4 ×1.13 |  |
| C=1 long answers | 85.3 | 75.5 ×1.13 | 85.3 **×1.00** | 78.2 ×1.09 |  | 78.8 ×1.08 |
| C=4 | 302 | 271 ×1.11 | 302 ×1.00 | 243 ×1.25 | 179 ×1.69 |  |
| C=4 long answers | 302 | 269 ×1.12 | 302 ×1.00 | 244 ×1.24 |  | 152 ×1.98 |
| C=8 | 457 | 422 ×1.08 | 456 ×1.00 | 352 ×1.30 | 201 ×2.28 |  |
| C=8 long answers | 456 | 415 ×1.10 | 456 **×1.00** | 291 ×1.57 |  |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,717 | 5,011 ×1.14 | 4,302 ×1.33 | 4,963 ×1.15 |
| Decode @24K | 80.9 | 73.3 ×1.10 | 72.4 ×1.12 | 72.6 ×1.12 |
| C=1 | 86.2 | 79.1 ×1.09 | 78.2 ×1.10 |  |
| C=1 long answers | 86.1 | 78.9 ×1.09 |  | 78.5 ×1.10 |
| C=4 | 314 | 243 ×1.29 | 175 ×1.79 |  |
| C=4 long answers | 313 | 244 ×1.29 |  | 149 ×2.10 |
| C=8 | 484 | 291 ×1.66 | 201 ×2.41 |  |
| C=8 long answers | 484 | 359 ×1.35 |  |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,855 | 5,060 **×0.96** | 4,352 ×1.12 | 5,017 **×0.97** |
| Decode @24K | 83.3 | 73.3 ×1.14 | 72.8 ×1.14 | 72.9 ×1.14 |
| C=1 | 86.1 | 78.8 ×1.09 | 78.1 ×1.10 |  |
| C=1 long answers | 86.1 | 78.7 ×1.09 |  | 78.5 ×1.10 |
| C=4 | 313 | 243 ×1.29 | 174 ×1.80 |  |
| C=4 long answers | 313 | 243 ×1.29 |  | 149 ×2.11 |
| C=8 | 484 | 248 ×1.95 | 201 ×2.41 |  |
| C=8 long answers | 482 | 358 ×1.35 |  |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,436 | 1,595 ×3.41 | 5,448 **×1.00** | 4,514 ×1.20 | 2,943 ×1.85 |
| Decode @24K | 168 | 153 ×1.09 | 168 **×1.00** | 113 ×1.48 | 120 ×1.40 |
| C=1 | 174 | 157 ×1.10 | 174 **×1.00** | 128 ×1.36 | 113 ×1.53 |
| C=4 | 521 | 377 ×1.38 | 521 ×1.00 | 352 ×1.48 |  |
| C=8 | 794 | 561 ×1.41 | 791 ×1.00 | 392 ×2.03 |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,645 | 5,649 **×1.00** | 5,034 ×1.12 | 4,303 ×1.31 | 4,980 ×1.13 |
| Decode @24K | 79.5 | 79.5 ×1.00 | 73.9 ×1.08 | 73.2 ×1.09 | 73.7 ×1.08 |
| C=1 | 90.0 | 90.0 ×1.00 | 83.2 ×1.08 | 82.5 ×1.09 |  |
| C=1 long answers | 90.0 | 90.0 ×1.00 | 83.2 ×1.08 |  | 82.6 ×1.09 |
| C=4 | 322 | 322 ×1.00 | 255 ×1.27 | 184 ×1.75 |  |
| C=4 long answers | 322 | 322 **×1.00** | 254 ×1.27 |  | 173 ×1.86 |
| C=8 | 482 | 482 **×1.00** | 307 ×1.57 | 210 ×2.30 |  |
| C=8 long answers | 480 | 481 **×1.00** | 305 ×1.57 |  | 175 ×2.74 |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,587 | 5,581 ×1.00 | 4,586 ×1.22 | 3,006 ×1.86 |
| Decode @24K | 176 | 176 ×1.00 | 133 ×1.33 | 121 ×1.45 |
| C=1 | 185 | 185 **×1.00** | 131 ×1.41 | 123 ×1.51 |
| C=4 | 539 | 538 ×1.00 | 364 ×1.48 |  |
| C=8 | 815 | 812 ×1.00 | 427 ×1.91 |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,997 | 4,997 **×1.00** | 4,763 ×1.05 | 3,961 ×1.26 | 4,726 ×1.06 |
| Decode @24K | 61.0 | 61.0 ×1.00 | 58.0 ×1.05 | 57.4 ×1.06 | 57.7 ×1.06 |
| C=1 | 66.9 | 66.9 ×1.00 | 63.5 ×1.05 | 62.8 ×1.07 |  |
| C=1 long answers | 66.9 | 66.9 ×1.00 | 63.4 ×1.05 |  | 63.1 ×1.06 |
| C=4 | 237 | 237 ×1.00 | 202 ×1.17 | 148 ×1.61 |  |
| C=4 long answers | 237 | 237 **×1.00** | 202 ×1.18 |  | 147 ×1.61 |
| C=8 | 370 | 370 ×1.00 | 245 ×1.51 | 179 ×2.07 |  |
| C=8 long answers | 370 | 370 ×1.00 | 244 ×1.52 |  | 193 ×1.91 |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,949 | 4,949 ×1.00 | 4,340 ×1.14 | 2,818 ×1.76 |
| Decode @24K | 135 | 135 ×1.00 | 113 ×1.19 | 107 ×1.26 |
| C=1 | 141 | 141 **×1.00** | 110 ×1.28 | 107 ×1.31 |
| C=4 | 450 | 448 ×1.00 | 318 ×1.42 |  |
| C=8 | 669 | 671 **×1.00** | 409 ×1.64 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,946 | 5,938 ×1.00 | 5,346 ×1.11 | 4,490 ×1.32 | 5,301 ×1.12 |
| Decode @24K | 50.1 | 50.1 ×1.00 | 47.5 ×1.06 | 47.2 ×1.06 | 47.3 ×1.06 |
| C=1 | 54.0 | 54.0 ×1.00 | 51.1 ×1.06 | 50.9 ×1.06 |  |
| C=1 long answers | 54.0 | 54.0 ×1.00 | 51.1 ×1.06 |  | 50.9 ×1.06 |
| C=4 | 197 | 197 ×1.00 | 177 ×1.11 | 110 ×1.79 |  |
| C=4 long answers | 197 | 197 ×1.00 | 177 ×1.12 |  |  |
| C=8 | 319 | 320 **×1.00** | 267 ×1.20 |  |  |
| C=8 long answers | 318 | 320 **×1.00** | 266 ×1.20 |  | 176 ×1.81 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 114 | 93.8 ×1.21 | 88.7 ×1.28 |
| C=8 (context 2048) | 493 | 363 ×1.36 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 5,882 | 5,876 ×1.00 | 4,866 ×1.21 |
| Decode @24K | 119 | 119 ×1.00 | 96.1 ×1.24 |
| C=1 | 114 | 114 ×1.00 | 93.9 ×1.21 |
| C=4 | 322 | 322 ×1.00 | 282 ×1.14 |
| C=8 | 492 | 490 ×1.00 |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 490 | 308 ×1.59 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,198 | 5,198 **×1.00** | 4,507 ×1.15 | 4,323 ×1.20 | 4,482 ×1.16 |
| Decode @24K | 100 | 100 **×1.00** | 94.5 ×1.06 | 92.4 ×1.08 | 93.4 ×1.07 |
| C=1 | 118 | 118 **×1.00** | 110 ×1.07 | 108 ×1.09 |  |
| C=1 long answers | 118 | 118 ×1.00 | 110 ×1.07 |  | 109 ×1.08 |
| C=4 | 411 | 411 **×1.00** | 306 ×1.34 | 207 ×1.99 |  |
| C=4 long answers | 410 | 410 **×1.00** | 306 ×1.34 |  | 185 ×2.21 |
| C=8 | 572 | 572 **×1.00** | 305 ×1.87 | 233 ×2.45 |  |
| C=8 long answers | 572 | 572 ×1.00 | 409 ×1.40 |  | 193 ×2.96 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,147 | 5,144 ×1.00 | 4,101 ×1.25 | 3,054 ×1.69 |
| Decode @24K | 204 | 203 ×1.00 | 149 ×1.36 | 132 ×1.54 |
| C=1 | 223 | 223 ×1.00 | 150 ×1.49 | 135 ×1.66 |
| C=4 | 551 | 551 **×1.00** | 346 ×1.59 |  |
| C=8 | 734 | 739 **×0.99** | 404 ×1.82 |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 5,507 | 5,505 ×1.00 | 4,984 ×1.10 | 4,240 ×1.30 | 4,945 ×1.11 |
| Decode @24K | 72.5 | 72.5 ×1.00 | 68.2 ×1.06 | 67.5 ×1.07 | 67.8 ×1.07 |
| C=1 | 81.2 | 81.2 ×1.00 | 76.0 ×1.07 | 75.1 ×1.08 |  |
| C=1 long answers | 81.1 | 81.1 ×1.00 | 76.0 ×1.07 |  | 75.4 ×1.08 |
| C=4 | 287 | 287 ×1.00 | 237 ×1.21 | 171 ×1.68 |  |
| C=4 long answers | 287 | 286 ×1.00 | 235 ×1.22 |  | 137 ×2.09 |
| C=8 | 436 | 437 **×1.00** | 347 ×1.25 | 200 ×2.18 |  |
| C=8 long answers | 436 | 436 **×1.00** | 345 ×1.27 |  | 150 ×2.92 |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,443 | 5,441 ×1.00 | 4,537 ×1.20 | 2,984 ×1.82 |
| Decode @24K | 156 | 156 ×1.00 | 125 ×1.25 | 119 ×1.32 |
| C=1 | 168 | 168 ×1.00 | 126 ×1.33 | 117 ×1.43 |
| C=4 | 504 | 503 ×1.00 | 348 ×1.45 |  |
| C=8 | 766 | 766 ×1.00 | 403 ×1.90 |  |

## [Qwen3.5-4B](../models/qwen3.5-4b.md)

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 9,077 | 3,169 ×2.86 | 9,094 **×1.00** | 7,361 ×1.23 | 7,479 ×1.21 |
| Decode @24K | 107 | 99.6 ×1.07 | 107 ×1.00 | 104 ×1.03 | 105 ×1.02 |
| C=1 | 127 | 116 ×1.10 | 127 ×1.00 | 122 ×1.04 | 126 ×1.01 |
| C=4 | 431 | 411 ×1.05 | 431 ×1.00 | 430 ×1.00 | 432 **×1.00** |
| C=8 | 662 | 631 ×1.05 | 662 ×1.00 | 666 **×0.99** | 665 **×1.00** |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 9,659 | 7,178 ×1.35 | 7,124 ×1.36 |
| Decode @24K | 117 | 113 ×1.04 | 114 ×1.03 |
| C=1 | 129 | 122 ×1.05 | 125 ×1.03 |
| C=4 | 453 | 432 ×1.05 | 432 ×1.05 |
| C=8 | 711 | 671 ×1.06 | 670 ×1.06 |

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 8,825 | 7,121 ×1.24 |  |
| Decode @24K | 234 | 114 ×2.05 |  |
| C=1 | 278 | 221 ×1.26 |  |
| C=4 | 744 | 661 ×1.13 | 376 ×1.98 |
| C=8 | 1,002 | 799 ×1.25 | 385 ×2.60 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 9,086 | 2,755 ×3.30 | 9,106 **×1.00** | 7,532 ×1.21 | 5,958 ×1.53 | 7,481 ×1.21 |
| Decode @24K | 122 | 110 ×1.11 | 122 **×1.00** | 109 ×1.13 | 108 ×1.14 | 108 ×1.13 |
| C=1 | 150 | 131 ×1.14 | 150 **×1.00** | 131 ×1.15 | 127 ×1.18 |  |
| C=1 long answers | 150 | 131 ×1.15 | 150 ×1.00 | 129 ×1.16 |  | 129 ×1.16 |
| C=4 | 500 | 456 ×1.10 | 500 **×1.00** | 359 ×1.39 | 243 ×2.06 |  |
| C=4 long answers | 500 | 453 ×1.10 | 500 ×1.00 | 366 ×1.36 |  | 189 ×2.64 |
| C=8 | 742 | 696 ×1.07 | 741 ×1.00 | 495 ×1.50 | 272 ×2.73 |  |
| C=8 long answers | 739 | 686 ×1.08 | 741 **×1.00** | 428 ×1.72 |  | 217 ×3.41 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 9,698 | 7,664 ×1.27 | 6,125 ×1.58 | 7,576 ×1.28 |
| Decode @24K | 136 | 114 ×1.19 | 113 ×1.21 | 112 ×1.21 |
| C=1 | 152 | 130 ×1.18 | 128 ×1.19 |  |
| C=1 long answers | 152 | 129 ×1.18 |  | 128 ×1.19 |
| C=4 | 530 | 361 ×1.47 | 241 ×2.20 |  |
| C=4 long answers | 529 | 362 ×1.46 |  | 187 ×2.83 |
| C=8 | 813 | 368 ×2.21 | 272 ×2.99 |  |
| C=8 long answers | 808 | 513 ×1.57 |  | 202 ×4.00 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,430 | 7,753 **×0.96** | 6,278 ×1.18 | 7,682 **×0.97** |
| Decode @24K | 143 | 115 ×1.25 | 114 ×1.26 | 113 ×1.26 |
| C=1 | 152 | 129 ×1.18 | 128 ×1.19 |  |
| C=1 long answers | 152 | 128 ×1.19 |  | 128 ×1.19 |
| C=4 | 529 | 362 ×1.46 | 242 ×2.19 |  |
| C=4 long answers | 529 | 362 ×1.46 |  | 187 ×2.82 |
| C=8 | 813 | 420 ×1.94 | 271 ×3.00 |  |
| C=8 long answers | 810 | 510 ×1.59 |  | 216 ×3.75 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 8,983 | 2,746 ×3.27 | 9,002 **×1.00** | 6,752 ×1.33 | 3,963 ×2.27 |
| Decode @24K | 255 | 234 ×1.09 | 255 **×1.00** | 157 ×1.62 | 158 ×1.62 |
| C=1 | 287 | 263 ×1.09 | 287 **×1.00** | 189 ×1.51 | 166 ×1.73 |
| C=4 | 833 | 601 ×1.39 | 831 ×1.00 | 480 ×1.73 |  |
| C=8 | 1,205 | 856 ×1.41 | 1,208 **×1.00** | 639 ×1.88 |  |

## [Qwen3-8B](../models/qwen3-8b.md)

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,975 | 1,849 ×2.15 |  | 3,519 ×1.13 |
| Decode @24K | 55.7 | 21.2 ×2.62 |  | 55.3 ×1.01 |
| C=1 | 90.8 | 87.7 ×1.04 |  | 89.1 ×1.02 |
| C=4 | 335 | 299 ×1.12 | 329 ×1.02 | 342 **×0.98** |
| C=8 | 537 | 438 ×1.23 | 535 ×1.01 | 551 **×0.97** |

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 90.8 | 85.2 ×1.07 | 89.1 ×1.02 |
| C=1 (context 2048) | 90.8 | 85.4 ×1.06 | 89.0 ×1.02 |

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../engines/vllm.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,992 | 3,556 ×1.12 | 3,471 ×1.15 |
| Decode @24K | 68.4 | 66.2 ×1.03 | 67.5 ×1.01 |
| C=1 | 90.9 | 85.5 ×1.06 | 88.5 ×1.03 |
| C=4 | 337 | 335 ×1.01 | 342 **×0.99** |
| C=8 | 546 | 550 **×0.99** | 556 **×0.98** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [SGLang](../engines/sglang.md) |
|---|---:|---:|
| C=1 (context 8192) | 48.0 | 48.6 **×0.99** |
| C=1 (context 2048) | 48.1 | 48.6 **×0.99** |
| C=4 (context 2048) | 185 | 193 **×0.96** |
| C=8 (context 2048) | 299 | 315 **×0.95** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [SGLang](../engines/sglang.md) |
|---|---:|---:|---:|
| C=4 | 185 | 174 ×1.06 | 193 **×0.96** |
| C=8 | 300 | 266 ×1.12 | 316 **×0.95** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 8 bits

| Measurement | NInferno | [SGLang](../engines/sglang.md) |
|---|---:|---:|
| C=4 | 186 | 193 **×0.96** |
| C=8 | 302 | 318 **×0.95** |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,865 | 1,514 ×2.55 | 3,744 ×1.03 | 3,390 ×1.14 | 3,725 ×1.04 |
| Decode @24K | 56.4 | 20.9 ×2.69 | 49.3 ×1.14 | 46.8 ×1.20 | 55.0 ×1.03 |
| C=1 | 92.8 | 82.6 ×1.12 | 87.5 ×1.06 | 85.2 ×1.09 |  |
| C=1 long answers | 92.8 | 82.2 ×1.13 | 88.1 ×1.05 |  | 89.1 ×1.04 |
| C=4 | 337 | 278 ×1.21 | 304 ×1.11 | 263 ×1.28 |  |
| C=4 long answers | 337 | 274 ×1.23 | 303 ×1.11 |  | 189 ×1.79 |
| C=8 | 520 | 411 ×1.27 |  |  |  |
| C=8 long answers | 518 | 403 ×1.28 |  |  |  |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=8 (context 2048) | 521 | 369 ×1.41 | 351 ×1.48 |
| C=8 long answers (context 2048) | 517 | 366 ×1.41 |  |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,885 | 3,871 ×1.00 | 3,682 ×1.06 | 3,806 ×1.02 |
| Decode @24K | 69.5 | 58.2 ×1.19 | 65.2 ×1.07 | 60.0 ×1.16 |
| C=1 | 92.9 | 88.2 ×1.05 | 86.6 ×1.07 |  |
| C=1 long answers | 92.9 | 87.9 ×1.06 |  | 87.7 ×1.06 |
| C=4 | 340 | 298 ×1.14 | 261 ×1.31 |  |
| C=4 long answers | 340 | 296 ×1.15 |  | 187 ×1.82 |
| C=8 | 531 | 355 ×1.49 | 339 ×1.56 |  |
| C=8 long answers | 529 | 357 ×1.48 |  | 209 ×2.53 |

## Not comparable

Measured, but left out of the comparison:

- Qwen3.5-9B, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.5-9B, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.5-9B, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.5-9B, Qwen3.5-9B-Q8_0, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.8-27B, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.8-27B, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.

<sub>Measured 2026-11-27 – 2026-11-29 · [methodology](../../methodology.md)</sub>
