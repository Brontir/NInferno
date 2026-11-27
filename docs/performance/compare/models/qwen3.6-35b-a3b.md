# Qwen3.6-35B-A3B: NInferno against other engines

[`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) · [all comparisons](../README.md) · [NInferno with this model](../../models/qwen3.6-35b-a3b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).

| Against | Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---:|---:|---:|---:|---:|
| [llama.cpp](../engines/llama.cpp.md) | off | ×1.28 (1.21–1.41) · 4/4 | ×1.35 (1.30–1.41) · 4/4 | ×1.36 · 1/1 | ×1.44 · 1/1 | – |
| [ik_llama.cpp](../engines/ik_llama.cpp.md) | off | ×2.12 (1.59–2.41) · 3/3 | ×1.43 (1.38–1.74) · 3/3 | – | – | – |
| [Ollama](../engines/ollama.md) | off | ×1.37 (1.23–1.41) · 4/4 | ×1.41 (1.36–1.44) · 4/4 | – | – | – |

## [RTX 5090](../gpus/rtx5090.md)

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 20,979 | 14,899 ×1.41 | 8,720 ×2.41 | 15,122 ×1.39 |
| Decode @24K | 341 | 252 ×1.36 | 197 ×1.74 | 247 ×1.38 |
| C=1 long answers |  | 262 |  | 262 |
| C=4 long answers |  | 557 |  | 250 |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 12,962 | 5,748 |
| Decode @24K | 361 | 257 |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 8,770 | 7,230 ×1.21 | 5,505 ×1.59 | 7,148 ×1.23 |
| Decode @24K | 229 | 163 ×1.41 | 165 ×1.38 | 159 ×1.44 |
| C=1 long answers |  | 177 |  | 172 |

## [RTX 4090](../gpus/rtx4090.md)

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 15,752 | 12,124 ×1.30 | 7,421 ×2.12 | 11,694 ×1.35 |
| Decode @24K | 227 | 170 ×1.34 | 159 ×1.43 | 167 ×1.36 |

## [RTX 4070 Ti](../gpus/rtx4070ti.md)

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../engines/llama.cpp.md) | [Ollama](../engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 7,565 | 6,027 ×1.26 | 5,354 ×1.41 |
| Decode @24K | 166 | 128 ×1.30 | 116 ×1.44 |
| C=1 | 199 | 146 ×1.36 |  |
| C=1 long answers |  | 146 | 130 |
| C=4 | 481 | 335 ×1.44 |  |
| C=4 long answers |  | 341 | 201 |

## Not comparable

Measured, but the inputs or outputs differed, so no ratio is given:

- RTX 4090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=1: ik_llama.cpp ended 2 of 20 answers before 512 tokens.
- RTX 4090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=4: ik_llama.cpp ended 2 of 20 answers before 512 tokens.
- RTX 5070 Ti, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp ended 1 of 20 answers before 512 tokens.
- RTX 5070 Ti, Qwen3.6-35B-A3B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp ended 1 of 20 answers before 512 tokens.
- RTX 5090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation mtp ×3, C=1: ik_llama.cpp ended 2 of 20 answers before 512 tokens.
- RTX 5090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=1: ik_llama.cpp ended 1 of 20 answers before 512 tokens.
- RTX 5090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=4: ik_llama.cpp ended 2 of 20 answers before 512 tokens.
- RTX 5090, Qwen3.6-35B-A3B-UD-Q4_K_M, speculation off, C=8: ik_llama.cpp ended 2 of 20 answers before 512 tokens.

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>
