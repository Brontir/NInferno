# Quadro GV100: NInferno against other engines

GV100, sm_70, 32 GB · [all comparisons](../README.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [llama.cpp](../engines/llama.cpp.md) | off | **×0.44** (0.36–0.46) · 0/3 | ×1.39 (1.33–1.44) · 3/3 | ×1.13 (1.11–1.15) · 3/3 | ×1.51 (1.38–1.64) · 2/2 | ×1.69 (1.65–1.72) · 2/2 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | **×0.43** (0.38–0.49) · 0/2 | **×0.84** (0.77–0.91) · 0/2 | ×1.49 (1.46–1.52) · 2/2 | ×1.26 (1.25–1.27) · 2/2 | **×0.57** (0.54–0.59) · 0/2 |
| [Ollama](../engines/ollama.md) | off | **×0.46** (0.38–0.47) · 0/3 | ×1.12 (1.09–1.15) · 3/3 | – | – | – |

## [Qwen3.8-27B](../models/qwen3.8-27b.md)

**Qwen3.8-27B-UD-Q4_K_XL** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 410 | 895 **×0.46** | 881 **×0.47** |
| Decode @24K | 27.9 | 20.1 ×1.39 | 25.6 ×1.09 |
| C=1 | 28.7 | 25.0 ×1.15 |  |

## [Qwen3.5-9B](../models/qwen3.5-9b.md)

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,284 | 2,939 **×0.44** | 2,782 **×0.46** |
| Decode @24K | 83.2 | 62.7 ×1.33 | 74.0 ×1.12 |
| C=1 | 89.7 | 80.7 ×1.11 |  |
| C=4 | 297 | 215 ×1.38 |  |
| C=8 | 386 | 233 ×1.65 |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 1,235 | 2,530 **×0.49** |
| Decode @24K | 97.5 | 107 **×0.91** |
| C=1 | 165 | 109 ×1.52 |
| C=4 | 312 | 246 ×1.27 |
| C=8 | 168 | 310 **×0.54** |

## [Qwen3.5-4B](../models/qwen3.5-4b.md)

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 1,546 | 4,350 **×0.36** | 4,077 **×0.38** |
| Decode @24K | 120 | 83.3 ×1.44 | 105 ×1.15 |
| C=1 | 134 | 119 ×1.13 |  |
| C=4 | 453 | 277 ×1.64 |  |
| C=8 | 558 | 324 ×1.72 |  |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 1,499 | 3,964 **×0.38** |
| Decode @24K | 111 | 144 **×0.77** |
| C=1 | 236 | 162 ×1.46 |
| C=4 | 423 | 339 ×1.25 |
| C=8 | 246 | 415 **×0.59** |

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>
