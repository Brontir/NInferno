# RTX 2080 Ti: NInferno against other engines

TU102, sm_75, 11 GB · [all comparisons](../README.md) · [NInferno on this GPU](../../gpus/rtx2080ti.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.06 (1.04–1.09) · 3/3 | ×1.44 (1.10–1.69) · 3/3 | ×1.23 (1.17–1.86) · 3/3 | ×1.77 (1.60–1.97) · 3/3 | ×2.51 (2.44–2.58) · 2/2 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.18 (1.18–1.18) · 2/2 | ×1.42 (1.35–1.48) · 2/2 | ×1.69 (1.66–1.73) · 2/2 | ×1.75 (1.61–1.90) · 2/2 | ×2.21 (2.20–2.22) · 2/2 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.16 (1.14–1.18) · 2/2 | ×1.28 (1.23–1.32) · 2/2 | ×1.25 (1.20–1.29) · 2/2 | ×2.77 (2.55–2.99) · 2/2 | ×4.02 (3.76–4.27) · 2/2 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×2.37 (2.15–2.59) · 2/2 | ×1.66 (1.60–1.71) · 2/2 | ×2.03 (1.90–2.16) · 2/2 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.06 (1.02–1.06) · 3/3 | ×1.12 (1.10–1.66) · 3/3 | – | – | – |

## [Qwen3.8-27B](../models/qwen3.8-27b.md)

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 663 | 637 ×1.04 | 650 ×1.02 |
| Decode @24K | 40.3 | 23.8 ×1.69 | 24.3 ×1.66 |
| C=1 | 46.4 | 25.0 ×1.86 |  |
| C=4 | 119 | 60.1 ×1.97 |  |
| C=4 long answers |  | 61.2 | 46.7 |

## [Qwen3.5-9B](../models/qwen3.5-9b.md)

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,329 | 2,138 ×1.09 | 2,039 ×1.14 | 2,201 ×1.06 |
| Decode @24K | 81.2 | 73.7 ×1.10 | 65.8 ×1.23 | 73.9 ×1.10 |
| C=1 | 94.2 | 80.8 ×1.17 | 78.6 ×1.20 |  |
| C=1 long answers |  | 81.0 |  | 80.5 |
| C=4 | 305 | 191 ×1.60 | 120 ×2.55 |  |
| C=4 long answers |  | 195 |  | 195 |
| C=8 | 465 | 190 ×2.44 | 123 ×3.76 |  |
| C=8 long answers |  | 214 |  | 212 |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,296 | 1,949 ×1.18 | 1,069 ×2.15 |
| Decode @24K | 149 | 110 ×1.35 | 93.0 ×1.60 |
| C=1 | 178 | 107 ×1.66 | 93.5 ×1.90 |
| C=4 | 430 | 266 ×1.61 |  |
| C=8 | 546 | 248 ×2.20 |  |

## [Qwen3.5-4B](../models/qwen3.5-4b.md)

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,459 | 3,270 ×1.06 | 2,931 ×1.18 | 3,267 ×1.06 |
| Decode @24K | 119 | 82.6 ×1.44 | 89.9 ×1.32 | 106 ×1.12 |
| C=1 | 150 | 121 ×1.23 | 116 ×1.29 |  |
| C=1 long answers |  | 122 |  | 121 |
| C=4 | 485 | 275 ×1.77 | 162 ×2.99 |  |
| C=4 long answers |  | 273 |  | 275 |
| C=8 | 719 | 279 ×2.58 | 168 ×4.27 |  |
| C=8 long answers |  | 282 |  | 276 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,456 | 2,936 ×1.18 | 1,335 ×2.59 |
| Decode @24K | 210 | 142 ×1.48 | 123 ×1.71 |
| C=1 | 273 | 158 ×1.73 | 126 ×2.16 |
| C=4 | 632 | 334 ×1.90 |  |
| C=8 | 788 | 354 ×2.22 |  |

## [Qwen3-8B](../models/qwen3-8b.md)

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 1,627 | 1,627 |
| Decode @24K | 60.1 | 53.8 |
| C=1 | 91.0 | 90.4 |
| C=4 | 224 | 188 |

## Not comparable

Measured, but the inputs or outputs differed, so no ratio is given:

- Qwen3.8-27B, Qwen3.8-27B-UD-IQ2_XXS, speculation off, C=1 long answers: Ollama ended 1 of 20 answers before 512 tokens.

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>
