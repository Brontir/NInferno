# Quadro GV100: NInferno against other engines

GV100, sm_70, 32 GB · [all comparisons](../README.md) · [NInferno on this GPU](../../gpus/quadro-gv100.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [NInferno exact](../engines/ninferno-exact.md) | off | ×5.14 (0.40–12.56) · 21/22 | ×6.17 (2.61–15.66) · 22/22 | ×3.96 (1.31–6.68) · 22/22 | ×4.48 · 1/1 | ×3.44 · 1/1 |
| [NInferno exact](../engines/ninferno-exact.md) | off, long answers | – | – | ×5.04 · 1/1 | ×4.54 · 1/1 | ×3.52 · 1/1 |
| [NInferno exact](../engines/ninferno-exact.md) | mtp ×3 | ×4.96 (2.32–5.77) · 7/7 | ×2.53 (1.85–3.19) · 7/7 | ×3.19 (1.97–4.63) · 7/7 | ×4.32 · 1/1 | ×1.59 · 1/1 |
| [NInferno int8](../engines/ninferno-int8.md) | off | **×1.00** (0.57–1.00) · 1/15 | ×1.00 (1.00–1.00) · 6/15 | **×1.00** (0.99–1.00) · 4/15 | – | – |
| [NInferno int8](../engines/ninferno-int8.md) | off, long answers | – | – | ×1.00 (1.00–1.02) · 4/4 | – | – |
| [NInferno int8](../engines/ninferno-int8.md) | mtp ×3 | **×0.99** (0.99–1.00) · 1/12 | **×1.00** (1.00–1.00) · 3/12 | **×1.00** (0.99–1.00) · 4/12 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | off | **×0.46** (0.36–1.06) · 2/17 | ×1.12 (0.94–1.44) · 13/17 | ×1.11 (1.01–1.23) · 17/17 | ×1.18 (0.93–1.64) · 15/17 | ×1.36 (1.02–1.72) · 16/16 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 4 bits | **×0.38** · 0/1 | **×0.94** · 0/1 | ×1.08 · 1/1 | ×1.34 · 1/1 | ×1.42 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, KV 8 bits | ×1.05 · 1/1 | ×1.38 · 1/1 | ×1.16 · 1/1 | ×1.44 · 1/1 | ×1.51 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, batch 512 | – | – | – | – | ×1.01 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, context 8192 | – | – | ×1.05 (1.01–1.08) · 2/2 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers | – | – | ×1.11 (1.01–1.23) · 17/17 | ×1.16 (0.93–1.61) · 16/17 | ×1.36 (0.99–1.84) · 15/16 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 4 bits | – | – | ×1.08 · 1/1 | ×1.35 · 1/1 | ×1.61 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, KV 8 bits | – | – | ×1.16 · 1/1 | ×1.44 · 1/1 | ×1.52 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, batch 512 | – | – | – | – | ×1.02 · 1/1 |
| [llama.cpp](../engines/llama.cpp.md) | off, long answers, context 8192 | – | – | ×1.05 (1.01–1.09) · 2/2 | – | – |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | **×0.47** (0.38–0.49) · 0/10 | **×0.79** (0.73–0.91) · 0/10 | ×1.26 (1.11–1.52) · 10/10 | ×1.21 (0.74–1.52) · 8/10 | **×0.58** (0.39–0.78) · 0/10 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.16 (0.98–11.09) · 14/15 | ×1.21 (1.03–6.69) · 15/15 | ×1.12 (1.02–1.32) · 12/12 | ×2.17 (1.17–2.94) · 11/11 | ×3.03 (1.21–3.42) · 11/11 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 4 bits | ×1.01 · 1/1 | ×1.16 · 1/1 | ×1.09 · 1/1 | ×2.48 · 1/1 | ×3.10 · 1/1 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off, KV 8 bits | ×2.78 · 1/1 | ×1.71 · 1/1 | ×1.17 · 1/1 | ×2.64 · 1/1 | ×3.27 · 1/1 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×1.33 (1.19–1.43) · 10/10 | ×1.06 (0.92–2.23) · 8/10 | ×1.68 (1.29–3.20) · 9/9 | – | – |
| [Ollama](../engines/ollama.md) | off | **×0.48** (0.38–1.09) · 4/17 | ×1.12 (0.95–1.20) · 13/17 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 4 bits | **×0.40** · 0/1 | **×0.95** · 0/1 | – | – | – |
| [Ollama](../engines/ollama.md) | off, KV 8 bits | ×1.11 · 1/1 | ×1.40 · 1/1 | – | – | – |
| [Ollama](../engines/ollama.md) | off, long answers | – | – | ×1.12 (1.01–1.26) · 16/16 | ×1.17 (0.93–1.62) · 14/15 | ×1.28 (1.05–1.71) · 16/16 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 4 bits | – | – | ×1.10 · 1/1 | ×1.36 · 1/1 | ×1.64 · 1/1 |
| [Ollama](../engines/ollama.md) | off, long answers, KV 8 bits | – | – | ×1.18 · 1/1 | ×1.47 · 1/1 | ×1.53 · 1/1 |
| [Ollama](../engines/ollama.md) | off, long answers, context 8192 | – | – | ×1.07 (1.02–1.11) · 2/2 | – | – |
| [ninfer-all](../engines/ninfer-all.md) | off | **×0.59** (0.53–1.00) · 1/3 | **×0.93** (0.91–1.00) · 1/3 | **×0.99** (0.94–1.02) · 1/3 | **×0.98** (0.93–1.01) · 1/3 | **×0.91** (0.85–0.97) · 0/2 |
| [ninfer-all](../engines/ninfer-all.md) | mtp ×3 | **×0.52** · 0/1 | **×0.81** · 0/1 | ×1.03 · 1/1 | **×0.61** · 0/1 | **×0.30** · 0/1 |

## [Qwen3.8-27B](../models/qwen3.8-27b.md)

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

## [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md)

**AWQ** ([`cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 656 | 446 ×1.47 | 1,154 **×0.57** |
| Decode @24K | 81.8 | 29.0 ×2.82 | 81.8 **×1.00** |
| C=1 | 84.7 | 36.7 ×2.31 | 84.8 **×1.00** |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,009 | 437 ×2.31 | 1,019 **×0.99** |
| Decode @24K | 70.4 | 26.9 ×2.61 | 70.4 **×1.00** |
| C=1 | 72.0 | 33.8 ×2.13 | 72.0 **×1.00** |

**NVFP4** ([`nvidia/Qwen3.6-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,007 | 434 ×2.32 | 1,014 **×0.99** |
| Decode @24K | 93.5 | 50.4 ×1.85 | 93.5 **×1.00** |
| C=1 | 117 | 59.1 ×1.97 | 117 ×1.00 |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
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

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,361 | 426 ×3.19 | 1,364 **×1.00** | 2,819 **×0.48** | 1,121 ×1.21 |
| Decode @24K | 114 | 52.6 ×2.16 | 113 ×1.00 | 145 **×0.79** | 101 ×1.13 |
| C=1 | 163 | 61.4 ×2.65 | 163 **×1.00** | 145 ×1.12 |  |
| C=4 | 245 |  |  | 249 **×0.99** |  |
| C=8 | 219 |  |  | 280 **×0.78** |  |

## [Gemma 4 31B](../models/gemma-4-31b-it.md)

**NVFP4** ([`RedHatAI/gemma-4-31B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 542 | 67.8 ×8.01 |
| Decode @24K | 19.9 | 3.0 ×6.69 |
| C=1 | 22.7 | 4.6 ×4.93 |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 28.9 | 28.8 ×1.01 |  |
| C=1 long answers (context 8192) | 28.9 | 28.6 ×1.01 | 28.2 ×1.02 |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 573 | 63.5 ×9.03 | 609 **×0.94** | 547 ×1.05 | 571 ×1.00 |
| Decode @24K | 23.6 | 3.0 ×7.83 | 24.6 **×0.96** | 24.5 **×0.96** | 25.4 **×0.93** |
| C=1 | 28.9 | 4.7 ×6.19 | 28.7 ×1.01 |  | 29.1 **×0.99** |
| C=1 long answers | 28.9 |  | 28.6 ×1.01 | 28.5 ×1.01 |  |
| C=4 | 81.4 |  | 87.8 **×0.93** |  | 87.1 **×0.93** |
| C=4 long answers | 81.1 |  | 87.0 **×0.93** | 87.2 **×0.93** |  |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 98.2 | 97.4 ×1.01 |
| C=8 long answers | 97.8 | 96.3 ×1.02 |

## [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md)

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 1,404 | 527 ×2.67 |
| Decode @24K | 82.5 | 10.7 ×7.68 |
| C=1 | 99.3 | 29.2 ×3.40 |

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) | [ninfer-all](../engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,718 | 2,479 **×0.69** | 208 ×8.26 | 2,233 **×0.77** | 2,892 **×0.59** |
| Decode @24K | 101 | 88.7 ×1.14 | 15.1 ×6.69 | 87.3 ×1.16 | 111 **×0.91** |
| C=1 | 128 | 104 ×1.23 |  |  | 125 ×1.02 |
| C=1 long answers | 127 | 104 ×1.23 |  | 102 ×1.25 |  |
| C=4 | 265 | 244 ×1.09 |  |  | 272 **×0.98** |
| C=4 long answers | 265 | 244 ×1.08 |  | 243 ×1.09 |  |
| C=8 | 302 | 271 ×1.11 |  |  | 310 **×0.97** |
| C=8 long answers | 302 | 269 ×1.12 |  | 267 ×1.13 |  |

**gemma-4-26B-A4B-it-UD-Q4_K_XL** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,376 | 518 ×4.59 | 2,489 **×0.95** | 214 ×11.09 | 2,184 ×1.09 |
| Decode @24K | 86.2 | 10.8 ×7.96 | 76.8 ×1.12 | 14.7 ×5.88 | 75.7 ×1.14 |
| C=1 | 108 | 29.9 ×3.60 | 87.6 ×1.23 | 81.6 ×1.32 |  |
| C=1 long answers | 107 |  | 87.7 ×1.22 |  | 85.3 ×1.26 |
| C=4 | 231 |  | 225 ×1.03 |  |  |
| C=4 long answers | 232 |  | 224 ×1.04 |  | 222 ×1.04 |
| C=8 | 276 |  | 272 ×1.02 |  |  |
| C=8 long answers | 276 |  | 240 ×1.15 |  | 239 ×1.16 |

## [gpt-oss-20b](../models/gpt-oss-20b.md)

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,133 | 640 ×4.89 | 2,996 ×1.05 | 2,003 ×1.56 | 2,925 ×1.07 |
| Decode @24K | 127 | 19.1 ×6.68 | 118 ×1.08 | 92.4 ×1.38 | 117 ×1.09 |
| C=1 | 150 | 50.2 ×2.99 | 131 ×1.14 | 144 ×1.04 |  |
| C=1 long answers | 150 |  | 131 ×1.15 |  | 128 ×1.16 |
| C=4 | 257 |  | 260 **×0.99** | 220 ×1.17 |  |
| C=4 long answers | 263 |  | 261 ×1.01 |  | 260 ×1.01 |
| C=8 | 282 |  | 275 ×1.03 | 234 ×1.21 |  |
| C=8 long answers | 292 |  | 277 ×1.05 |  | 277 ×1.05 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 3,111 | 652 ×4.77 |
| Decode @24K | 106 | 19.5 ×5.42 |
| C=1 | 120 | 52.5 ×2.29 |

## [Muse Glimmer 30B](../models/muse-glimmer-30b.md)

**Muse-Glimmer-30B-UD-Q4_K_XL** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 970 | 77.2 ×12.56 | 1,019 **×0.95** | 358 ×2.71 | 997 **×0.97** |
| Decode @24K | 31.8 | 3.7 ×8.55 | 32.4 **×0.98** | 30.8 ×1.03 | 32.3 **×0.98** |
| C=1 | 34.8 | 5.2 ×6.68 | 33.2 ×1.05 |  |  |
| C=1 long answers | 34.8 |  | 33.2 ×1.05 |  | 33.0 ×1.06 |
| C=4 | 109 |  | 90.3 ×1.21 |  |  |
| C=4 long answers | 109 |  | 89.7 ×1.22 |  | 89.5 ×1.22 |
| C=8 | 156 |  | 115 ×1.35 |  |  |
| C=8 long answers | 155 |  | 114 ×1.36 |  | 132 ×1.17 |

## [Nemotron 3.5 Lightning 30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md)

**NVFP4** ([`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 234 | 592 **×0.40** |
| Decode @24K | 54.1 | 17.8 ×3.04 |
| C=1 | 54.6 | 41.7 ×1.31 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,363 | 600 ×5.61 | 3,184 ×1.06 | 3,111 ×1.08 |
| Decode @24K | 113 | 18.2 ×6.17 | 117 **×0.97** | 115 **×0.98** |
| C=1 | 130 | 44.2 ×2.93 | 119 ×1.09 |  |
| C=1 long answers | 129 |  | 116 ×1.12 | 117 ×1.10 |
| C=4 | 256 |  | 230 ×1.11 |  |
| C=4 long answers | 256 |  | 229 ×1.11 | 226 ×1.13 |
| C=8 | 285 |  | 247 ×1.16 |  |
| C=8 long answers | 285 |  | 247 ×1.15 | 243 ×1.17 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 129 | 119 ×1.08 |  |
| C=1 long answers (context 8192) | 130 | 119 ×1.09 | 117 ×1.11 |

## [Qwen3.5-9B](../models/qwen3.5-9b.md)

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,282 | 249 ×5.14 | 1,287 **×1.00** |
| Decode @24K | 71.1 | 14.1 ×5.06 | 71.1 ×1.00 |
| C=1 | 75.6 | 17.5 ×4.32 | 75.7 **×1.00** |

**NVFP4** ([`AxionML/Qwen3.5-9B-NVFP4`](https://huggingface.co/AxionML/Qwen3.5-9B-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,205 | 243 ×4.96 | 1,213 **×0.99** |
| Decode @24K | 81.1 | 32.1 ×2.53 | 81.0 ×1.00 |
| C=1 | 124 | 38.8 ×3.19 | 124 **×1.00** |

**AWQ** ([`cyankiwi/Qwen3.5-9B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-9B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,300 | 253 ×5.15 | 1,308 **×0.99** |
| Decode @24K | 76.5 | 13.8 ×5.53 | 76.5 ×1.00 |
| C=1 | 82.1 | 17.2 ×4.78 | 82.1 **×1.00** |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 1,284 | 221 ×5.80 | 1,294 **×0.99** | 2,939 **×0.44** | 1,109 ×1.16 | 2,782 **×0.46** |
| Decode @24K | 83.2 | 13.2 ×6.28 | 83.3 **×1.00** | 62.7 ×1.33 | 71.4 ×1.16 | 74.0 ×1.12 |
| C=1 | 89.7 | 16.2 ×5.53 | 89.9 **×1.00** | 80.7 ×1.11 | 80.4 ×1.12 |  |
| C=1 long answers | 90.0 |  | 89.6 ×1.00 | 81.1 ×1.11 |  | 80.0 ×1.12 |
| C=4 | 297 |  |  | 215 ×1.38 | 118 ×2.53 |  |
| C=4 long answers | 298 |  |  | 219 ×1.36 |  | 217 ×1.37 |
| C=8 | 386 |  |  | 233 ×1.65 | 124 ×3.10 |  |
| C=8 long answers | 384 |  |  | 242 ×1.58 |  | 239 ×1.61 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,102 | 2,952 ×1.05 | 1,116 ×2.78 | 2,804 ×1.11 |
| Decode @24K | 89.1 | 64.5 ×1.38 | 52.2 ×1.71 | 63.9 ×1.40 |
| C=1 | 92.6 | 79.8 ×1.16 | 79.0 ×1.17 |  |
| C=1 long answers | 92.5 | 79.8 ×1.16 |  | 78.5 ×1.18 |
| C=4 | 310 | 215 ×1.44 | 117 ×2.64 |  |
| C=4 long answers | 310 | 214 ×1.44 |  | 211 ×1.47 |
| C=8 | 404 | 267 ×1.51 | 123 ×3.27 |  |
| C=8 long answers | 404 | 266 ×1.52 |  | 265 ×1.53 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,131 | 2,970 **×0.38** | 1,120 ×1.01 | 2,814 **×0.40** |
| Decode @24K | 56.8 | 60.4 **×0.94** | 49.0 ×1.16 | 59.8 **×0.95** |
| C=1 | 86.2 | 79.9 ×1.08 | 78.9 ×1.09 |  |
| C=1 long answers | 86.3 | 79.7 ×1.08 |  | 78.4 ×1.10 |
| C=4 | 289 | 216 ×1.34 | 117 ×2.48 |  |
| C=4 long answers | 289 | 214 ×1.35 |  | 212 ×1.36 |
| C=8 | 381 | 268 ×1.42 | 123 ×3.10 |  |
| C=8 long answers | 381 | 237 ×1.61 |  | 233 ×1.64 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,235 | 220 ×5.61 | 1,242 **×0.99** | 2,530 **×0.49** | 898 ×1.38 |
| Decode @24K | 97.5 | 30.6 ×3.19 | 97.6 **×1.00** | 107 **×0.91** | 89.1 ×1.09 |
| C=1 | 165 | 35.7 ×4.63 | 165 **×1.00** | 109 ×1.52 | 98.2 ×1.68 |
| C=4 | 312 |  |  | 246 ×1.27 |  |
| C=8 | 168 |  |  | 310 **×0.54** |  |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,290 | 1,294 **×1.00** | 2,937 **×0.44** | 1,112 ×1.16 | 2,789 **×0.46** |
| Decode @24K | 88.8 | 88.5 ×1.00 | 77.8 ×1.14 | 75.1 ×1.18 | 76.9 ×1.15 |
| C=1 | 96.6 | 96.5 ×1.00 | 85.4 ×1.13 | 85.2 ×1.13 |  |
| C=1 long answers | 96.3 |  | 84.9 ×1.14 |  | 83.7 ×1.15 |
| C=4 | 324 |  | 224 ×1.44 | 123 ×2.64 |  |
| C=4 long answers | 324 |  | 226 ×1.43 |  | 222 ×1.46 |
| C=8 | 412 |  | 286 ×1.44 | 130 ×3.18 |  |
| C=8 long answers | 410 |  | 223 ×1.84 |  | 281 ×1.46 |

**Qwen3.5-9B-Q4_K_S** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,287 | 1,285 ×1.00 | 2,694 **×0.48** | 901 ×1.43 |
| Decode @24K | 100 | 100 **×1.00** | 126 **×0.79** | 90.0 ×1.11 |
| C=1 | 180 | 180 ×1.00 | 122 ×1.48 | 98.7 ×1.82 |
| C=4 | 323 |  | 265 ×1.22 |  |
| C=8 | 175 |  | 327 **×0.53** |  |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,290 | 1,296 **×1.00** | 2,988 **×0.43** | 1,109 ×1.16 | 2,835 **×0.45** |
| Decode @24K | 70.8 | 70.9 **×1.00** | 62.9 ×1.13 | 58.3 ×1.21 | 62.4 ×1.13 |
| C=1 | 75.5 | 75.5 **×1.00** | 67.5 ×1.12 | 64.3 ×1.17 |  |
| C=1 long answers | 75.5 |  | 67.3 ×1.12 |  | 66.8 ×1.13 |
| C=4 | 222 |  | 201 ×1.11 | 103 ×2.17 |  |
| C=4 long answers | 222 |  | 201 ×1.11 |  |  |
| C=8 | 341 |  | 250 ×1.36 | 112 ×3.03 |  |
| C=8 long answers | 341 |  | 217 ×1.57 |  | 214 ×1.59 |

**Qwen3.5-9B-Q6_K** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,196 | 1,203 **×0.99** | 2,757 **×0.43** | 899 ×1.33 |
| Decode @24K | 85.7 | 85.7 **×1.00** | 117 **×0.73** | 84.8 ×1.01 |
| C=1 | 129 | 129 **×1.00** | 112 ×1.15 | 91.6 ×1.40 |
| C=4 | 325 |  | 251 ×1.30 |  |
| C=8 | 174 |  | 274 **×0.64** |  |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,300 | 1,303 **×1.00** | 3,015 **×0.43** | 1,188 ×1.09 | 2,859 **×0.45** |
| Decode @24K | 62.5 | 62.5 ×1.00 | 55.7 ×1.12 | 55.2 ×1.13 | 55.4 ×1.13 |
| C=1 | 66.1 | 66.1 ×1.00 | 59.4 ×1.11 | 60.6 ×1.09 |  |
| C=1 long answers | 66.0 | 65.9 ×1.00 | 59.2 ×1.12 |  |  |
| C=4 | 229 |  | 191 ×1.20 | 108 ×2.12 |  |
| C=4 long answers | 229 |  | 192 ×1.19 |  |  |
| C=8 | 345 |  | 217 ×1.59 | 114 ×3.03 |  |
| C=8 long answers | 344 |  | 262 ×1.31 |  | 213 ×1.61 |

**Qwen3.5-9B-Q8_0** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,301 | 1,301 **×1.00** | 2,768 **×0.47** | 957 ×1.36 |
| Decode @24K | 84.2 | 84.2 ×1.00 | 111 **×0.76** | 91.7 **×0.92** |
| C=1 | 129 | 129 ×1.00 | 105 ×1.23 | 99.9 ×1.29 |
| C=4 | 347 |  | 229 ×1.52 |  |
| C=8 | 192 |  | 261 **×0.73** |  |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,289 | 1,289 **×1.00** | 2,829 **×0.46** | 1,113 ×1.16 | 2,696 **×0.48** |
| Decode @24K | 93.4 | 93.4 **×1.00** | 78.7 ×1.19 | 74.1 ×1.26 | 77.8 ×1.20 |
| C=1 | 101 | 102 **×1.00** | 85.9 ×1.18 | 84.0 ×1.21 |  |
| C=1 long answers | 101 |  | 86.1 ×1.18 |  | 84.7 ×1.20 |
| C=4 | 332 |  | 210 ×1.58 | 123 ×2.71 |  |
| C=4 long answers | 332 |  | 210 ×1.58 |  | 208 ×1.59 |
| C=8 | 385 |  | 260 ×1.48 | 132 ×2.92 |  |
| C=8 long answers | 384 |  | 231 ×1.67 |  | 257 ×1.49 |

**Qwen3.5-9B-UD-IQ2_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,198 | 1,198 **×1.00** | 2,613 **×0.46** | 896 ×1.34 |
| Decode @24K | 93.1 | 93.2 **×1.00** | 118 **×0.79** | 91.1 ×1.02 |
| C=1 | 168 | 168 **×1.00** | 114 ×1.47 | 98.3 ×1.70 |
| C=4 | 254 |  | 226 ×1.13 |  |
| C=8 | 142 |  | 247 **×0.58** |  |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,297 | 1,297 ×1.00 | 2,948 **×0.44** | 1,116 ×1.16 | 2,803 **×0.46** |
| Decode @24K | 79.3 | 79.3 ×1.00 | 72.1 ×1.10 | 68.8 ×1.15 | 71.3 ×1.11 |
| C=1 | 85.1 | 84.9 ×1.00 | 78.4 ×1.09 | 77.4 ×1.10 |  |
| C=1 long answers | 85.0 |  | 78.0 ×1.09 |  | 77.1 ×1.10 |
| C=4 | 280 |  | 215 ×1.31 | 114 ×2.47 |  |
| C=4 long answers | 280 |  | 215 ×1.31 |  | 213 ×1.32 |
| C=8 | 367 |  | 269 ×1.37 | 120 ×3.06 |  |
| C=8 long answers | 366 |  | 268 ×1.36 |  | 265 ×1.38 |

**Qwen3.5-9B-UD-Q4_K_XL** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,243 | 1,246 **×1.00** | 2,702 **×0.46** | 899 ×1.38 |
| Decode @24K | 94.7 | 94.8 **×1.00** | 121 **×0.78** | 89.0 ×1.06 |
| C=1 | 154 | 154 **×1.00** | 118 ×1.30 | 98.0 ×1.57 |
| C=4 | 301 |  | 250 ×1.20 |  |
| C=8 | 163 |  | 276 **×0.59** |  |

## [Qwen3.5-4B](../models/qwen3.5-4b.md)

**AWQ** ([`cyankiwi/Qwen3.5-4B-AWQ-4bit`](https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,555 | 403 ×3.86 | 1,560 **×1.00** |
| Decode @24K | 117 | 20.9 ×5.60 | 117 ×1.00 |
| C=1 | 132 | 29.4 ×4.48 | 132 ×1.00 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 1,546 | 383 ×4.04 | 1,553 **×1.00** | 4,350 **×0.36** | 1,579 **×0.98** | 4,077 **×0.38** |
| Decode @24K | 120 | 19.5 ×6.17 | 120 **×1.00** | 83.3 ×1.44 | 97.8 ×1.23 | 105 ×1.15 |
| C=1 | 134 | 26.8 ×5.01 | 134 **×1.00** | 119 ×1.13 | 116 ×1.15 |  |
| C=1 long answers | 134 | 26.6 ×5.04 | 134 ×1.00 | 120 ×1.11 |  | 118 ×1.13 |
| C=4 | 453 | 101 ×4.48 |  | 277 ×1.64 | 154 ×2.94 |  |
| C=4 long answers | 452 | 99.7 ×4.54 |  | 280 ×1.61 |  | 279 ×1.62 |
| C=8 | 558 | 162 ×3.44 |  | 324 ×1.72 | 163 ×3.42 |  |
| C=8 long answers | 556 | 158 ×3.52 |  | 329 ×1.69 |  | 326 ×1.71 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [NInferno int8](../engines/ninferno-int8.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,499 | 381 ×3.93 | 1,506 **×1.00** | 3,964 **×0.38** | 1,258 ×1.19 |
| Decode @24K | 111 | 41.9 ×2.65 | 111 **×1.00** | 144 **×0.77** | 117 **×0.95** |
| C=1 | 236 | 56.5 ×4.18 | 236 **×1.00** | 162 ×1.46 | 134 ×1.77 |
| C=4 | 423 | 97.8 ×4.32 |  | 339 ×1.25 |  |
| C=8 | 246 | 155 ×1.59 |  | 415 **×0.59** |  |

## [Qwen3-8B](../models/qwen3-8b.md)

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 1,757 | 280 ×6.28 |
| Decode @24K | 60.2 | 3.9 ×15.36 |
| C=1 | 99.9 | 20.3 ×4.93 |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) |
|---|---:|---:|
| Prefill 24K | 1,738 | 292 ×5.96 |
| Decode @24K | 26.2 | 4.0 ×6.61 |
| C=1 | 32.0 | 21.8 ×1.47 |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../engines/ninferno-exact.md) | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,738 | 242 ×7.20 | 2,259 **×0.77** | 580 ×3.00 | 2,148 **×0.81** |
| Decode @24K | 59.4 | 3.8 ×15.66 | 62.9 **×0.94** | 54.3 ×1.09 | 62.7 **×0.95** |
| C=1 | 98.1 | 17.3 ×5.67 | 93.0 ×1.05 | 94.2 ×1.04 |  |
| C=1 long answers | 98.1 |  | 93.0 ×1.06 |  | 92.0 ×1.07 |
| C=4 | 312 |  | 267 ×1.17 | 193 ×1.61 |  |
| C=4 long answers | 311 |  | 268 ×1.16 |  | 265 ×1.17 |
| C=8 | 402 |  | 342 ×1.17 | 228 ×1.76 |  |
| C=8 long answers | 399 |  | 258 ×1.55 |  | 341 ×1.17 |

## Not comparable

Measured, but left out of the comparison:

- Gemma 4 26B-A4B, gemma-4-26B_q4_0-it, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- Gemma 4 26B-A4B, gemma-4-26B_q4_0-it, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- Gemma 4 26B-A4B, gemma-4-26B_q4_0-it, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 3 of 20 answers.
- Gemma 4 26B-A4B, gemma-4-26B-A4B-it-UD-Q4_K_XL, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.
- Gemma 4 31B, gemma-4-31B_q4_0-it, speculation off, C=1 (context 8192): ik_llama.cpp wrote other than 512 tokens in 4 of 20 answers.
- Muse Glimmer 30B, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Muse Glimmer 30B, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Muse Glimmer 30B, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Qwen3.5-9B, Qwen3.5-9B-Q6_K, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.5-9B, Qwen3.5-9B-Q8_0, speculation off, C=1 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.5-9B, Qwen3.5-9B-Q8_0, speculation off, C=4 long answers: Ollama wrote other than 512 tokens in 1 of 20 answers.
- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation mtp ×3, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=4: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.
- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=8: ik_llama.cpp wrote other than 512 tokens in 2 of 20 answers.

<sub>Measured 2026-11-27 – 2026-11-30 · [methodology](../../methodology.md)</sub>
