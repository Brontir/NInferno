# RTX 4060 Ti 16 GB: NInferno against other engines

AD106, sm_89, 16 GB · [all comparisons](../README.md) · [NInferno on this GPU](../../gpus/rtx4060ti.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.14 (1.09–1.14) · 3/3 | ×1.05 (1.05–1.10) · 3/3 | ×1.06 (1.06–1.11) · 3/3 | ×1.20 (1.14–1.28) · 3/3 | ×1.41 (1.34–1.49) · 2/2 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.21 (1.18–1.24) · 2/2 | ×1.39 (1.24–1.54) · 2/2 | ×1.36 (1.31–1.42) · 2/2 | ×1.48 (1.39–1.58) · 2/2 | ×1.91 (1.58–2.24) · 2/2 |
| [Ollama](../engines/ollama.md) | off | ×1.13 (1.09–1.15) · 3/3 | ×1.06 (1.05–1.10) · 3/3 | – | – | – |

## [Qwen3.8-27B](../models/qwen3.8-27b.md)

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 942 | 826 ×1.14 | 835 ×1.13 |
| Decode @24K | 21.8 | 20.7 ×1.05 | 20.7 ×1.05 |
| C=1 | 24.5 | 23.1 ×1.06 |  |
| C=4 | 84.4 | 70.4 ×1.20 |  |

## [Qwen3.5-9B](../models/qwen3.5-9b.md)

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,130 | 2,866 ×1.09 | 2,879 ×1.09 |
| Decode @24K | 44.8 | 42.5 ×1.05 | 42.3 ×1.06 |
| C=1 | 50.6 | 47.8 ×1.06 |  |
| C=4 | 179 | 157 ×1.14 |  |
| C=8 | 277 | 186 ×1.49 |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 3,106 | 2,639 ×1.18 |
| Decode @24K | 98.9 | 79.5 ×1.24 |
| C=1 | 104 | 79.7 ×1.31 |
| C=4 | 329 | 238 ×1.39 |
| C=8 | 481 | 304 ×1.58 |

## [Qwen3.5-4B](../models/qwen3.5-4b.md)

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 5,078 | 4,468 ×1.14 | 4,431 ×1.15 |
| Decode @24K | 73.1 | 66.6 ×1.10 | 66.7 ×1.10 |
| C=1 | 90.2 | 81.2 ×1.11 |  |
| C=4 | 306 | 239 ×1.28 |  |
| C=8 | 449 | 336 ×1.34 |  |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 5,041 | 4,077 ×1.24 |
| Decode @24K | 152 | 98.9 ×1.54 |
| C=1 | 177 | 125 ×1.42 |
| C=4 | 512 | 325 ×1.58 |
| C=8 | 728 | 325 ×2.24 |

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>
