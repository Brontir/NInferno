# RTX 4070 Ti: NInferno against other engines

AD104, sm_89, 12 GB · [all comparisons](../README.md) · [NInferno on this GPU](../../gpus/rtx4070ti.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.17 (1.11–1.26) · 4/4 | ×1.17 (1.07–1.30) · 4/4 | ×1.15 (1.07–1.36) · 4/4 | ×1.39 (1.25–1.44) · 4/4 | ×1.40 (1.30–1.50) · 2/2 |
| [llama.cpp](../engines/llama.cpp.md) | mtp ×3 | ×1.27 (1.20–1.33) · 2/2 | ×1.55 (1.48–1.62) · 2/2 | ×1.44 (1.36–1.51) · 2/2 | ×1.61 (1.48–1.73) · 2/2 | ×1.95 (1.88–2.03) · 2/2 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×1.32 (1.22–1.53) · 3/3 | ×1.18 (1.14–1.29) · 3/3 | ×1.18 (1.13–1.21) · 3/3 | ×2.06 (1.69–2.25) · 3/3 | ×2.50 (2.28–2.73) · 2/2 |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | mtp ×3 | ×2.06 (1.85–2.27) · 2/2 | ×1.51 (1.40–1.62) · 2/2 | ×1.63 (1.53–1.73) · 2/2 | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.17 (1.12–1.41) · 4/4 | ×1.11 (1.07–1.44) · 4/4 | – | – | – |

## [Qwen3.8-27B](../models/qwen3.8-27b.md)

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,658 | 1,473 ×1.13 | 1,357 ×1.22 | 1,468 ×1.13 |
| Decode @24K | 48.7 | 40.4 ×1.21 | 37.8 ×1.29 | 44.7 ×1.09 |
| C=1 | 56.9 | 49.6 ×1.15 | 47.0 ×1.21 |  |
| C=1 long answers |  | 50.2 |  | 51.2 |
| C=4 | 189 | 136 ×1.39 | 84.3 ×2.25 |  |
| C=4 long answers |  | 134 |  | 109 |

## [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md)

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 7,565 | 6,027 ×1.26 | 5,354 ×1.41 |
| Decode @24K | 166 | 128 ×1.30 | 116 ×1.44 |
| C=1 | 199 | 146 ×1.36 |  |
| C=1 long answers |  | 146 | 130 |
| C=4 | 481 | 335 ×1.44 |  |
| C=4 long answers |  | 341 | 201 |

## [Qwen3.5-9B](../models/qwen3.5-9b.md)

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,495 | 4,935 ×1.11 | 4,177 ×1.32 | 4,920 ×1.12 |
| Decode @24K | 75.8 | 70.9 ×1.07 | 64.0 ×1.18 | 70.7 ×1.07 |
| C=1 | 85.3 | 79.6 ×1.07 | 75.4 ×1.13 |  |
| C=1 long answers |  | 78.2 |  | 78.8 |
| C=4 | 302 | 243 ×1.25 | 179 ×1.69 |  |
| C=4 long answers |  | 244 |  | 152 |
| C=8 | 457 | 352 ×1.30 | 201 ×2.28 |  |

**Qwen3.5-9B-Q4_K_M** ([`unsloth/Qwen3.5-9B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 5,436 | 4,514 ×1.20 | 2,943 ×1.85 |
| Decode @24K | 168 | 113 ×1.48 | 120 ×1.40 |
| C=1 | 174 | 128 ×1.36 | 113 ×1.53 |
| C=4 | 521 | 352 ×1.48 |  |
| C=8 | 794 | 392 ×2.03 |  |

## [Qwen3.5-4B](../models/qwen3.5-4b.md)

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 9,086 | 7,532 ×1.21 | 5,958 ×1.53 | 7,481 ×1.21 |
| Decode @24K | 122 | 109 ×1.13 | 108 ×1.14 | 108 ×1.13 |
| C=1 | 150 | 131 ×1.15 | 127 ×1.18 |  |
| C=1 long answers |  | 129 |  | 129 |
| C=4 | 500 | 359 ×1.39 | 243 ×2.06 |  |
| C=4 long answers |  | 366 |  | 189 |
| C=8 | 742 | 495 ×1.50 | 272 ×2.73 |  |
| C=8 long answers |  | 428 |  | 217 |

**Qwen3.5-4B-Q4_K_M** ([`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 8,983 | 6,752 ×1.33 | 3,963 ×2.27 |
| Decode @24K | 255 | 157 ×1.62 | 158 ×1.62 |
| C=1 | 287 | 189 ×1.51 | 166 ×1.73 |
| C=4 | 833 | 480 ×1.73 |  |
| C=8 | 1,205 | 639 ×1.88 |  |

## [Qwen3-8B](../models/qwen3-8b.md)

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 3,744 | 3,390 |
| Decode @24K | 49.3 | 46.8 |
| C=1 | 87.5 | 85.2 |
| C=4 | 304 | 263 |

## Not comparable

Measured, but the inputs or outputs differed, so no ratio is given:

- Qwen3.5-9B, Qwen3.5-9B-Q4_K_M, speculation off, C=8 long answers: Ollama ended 1 of 20 answers before 512 tokens.

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>
