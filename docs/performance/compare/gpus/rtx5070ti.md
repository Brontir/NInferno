# RTX 5070 Ti: NInferno against other engines

GB203, sm_120, 16 GB · [all comparisons](../README.md) · [NInferno on this GPU](../../gpus/rtx5070ti.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.15 (1.08–1.21) · 4/4 | ×1.16 (1.10–1.41) · 4/4 | ×1.18 (1.10–1.44) · 4/4 | ×1.46 (1.37–1.67) · 3/3 | ×1.74 (1.46–2.02) · 2/2 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.21 (1.19–1.29) · 3/3 | ×1.53 (1.34–1.66) · 3/3 | ×1.45 (1.38–1.61) · 3/3 | ×1.63 (1.23–1.88) · 3/3 | ×1.99 (1.91–2.06) · 2/2 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.39 (1.23–1.59) · 4/4 | ×1.19 (1.13–1.38) · 4/4 | ×1.18 (1.14–1.27) · 3/3 | ×2.46 (2.25–2.94) · 3/3 | ×3.59 (3.16–4.03) · 2/2 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×2.02 (1.84–2.20) · 2/2 | ×1.86 (1.75–1.97) · 2/2 | ×1.94 (1.76–2.13) · 2/2 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.15 (1.08–1.23) · 4/4 | ×1.16 (1.09–1.44) · 4/4 | – | – | – |

## [Qwen3.8-27B](../models/qwen3.8-27b.md)

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,047 | 1,762 ×1.16 | 1,666 ×1.23 | 1,783 ×1.15 |
| Decode @24K | 59.0 | 53.3 ×1.11 | 51.2 ×1.15 | 53.9 ×1.09 |
| C=1 | 65.2 | 57.8 ×1.13 | 55.2 ×1.18 |  |
| C=4 | 225 | 154 ×1.46 | 91.5 ×2.46 |  |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 2,047 | 1,689 ×1.21 |
| Decode @24K | 146 | 109 ×1.34 |
| C=1 | 145 | 105 ×1.38 |
| C=4 | 325 | 263 ×1.23 |

## [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md)

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 8,770 | 7,230 ×1.21 | 5,505 ×1.59 | 7,148 ×1.23 |
| Decode @24K | 229 | 163 ×1.41 | 165 ×1.38 | 159 ×1.44 |
| C=1 | 257 | 178 ×1.44 |  |  |

## [Qwen3.5-9B](../models/qwen3.5-9b.md)

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,647 | 6,141 ×1.08 | 5,146 ×1.29 | 6,131 ×1.08 |
| Decode @24K | 128 | 117 ×1.10 | 113 ×1.13 | 116 ×1.10 |
| C=1 | 143 | 130 ×1.10 | 125 ×1.14 |  |
| C=4 | 512 | 374 ×1.37 | 227 ×2.25 |  |
| C=8 | 780 | 532 ×1.46 | 247 ×3.16 |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 6,607 | 5,540 ×1.19 | 3,588 ×1.84 |
| Decode @24K | 280 | 183 ×1.53 | 160 ×1.75 |
| C=1 | 289 | 199 ×1.45 | 165 ×1.76 |
| C=4 | 862 | 529 ×1.63 |  |
| C=8 | 1,195 | 624 ×1.91 |  |

## [Qwen3.5-4B](../models/qwen3.5-4b.md)

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 10,743 | 9,373 ×1.15 | 7,254 ×1.48 | 9,289 ×1.16 |
| Decode @24K | 205 | 170 ×1.21 | 168 ×1.22 | 168 ×1.22 |
| C=1 | 247 | 201 ×1.23 | 195 ×1.27 |  |
| C=4 | 865 | 519 ×1.67 | 295 ×2.94 |  |
| C=8 | 1,246 | 616 ×2.02 | 309 ×4.03 |  |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 10,690 | 8,276 ×1.29 | 4,868 ×2.20 |
| Decode @24K | 425 | 256 ×1.66 | 216 ×1.97 |
| C=1 | 473 | 294 ×1.61 | 222 ×2.13 |
| C=4 | 1,297 | 690 ×1.88 |  |
| C=8 | 1,739 | 845 ×2.06 |  |

## Not comparable

Measured, but left out of the comparison:

- Qwen3.6-35B-A3B, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp wrote other than 512 tokens in 1 of 20 answers.

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>
