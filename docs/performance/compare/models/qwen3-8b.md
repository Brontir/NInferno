# Qwen3-8B: NInferno against other engines

[`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) · [all comparisons](../README.md) · [NInferno with this model](../../models/qwen3-8b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).


## [RTX 5090](../gpus/rtx5090.md)

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 8,101 | 6,714 |
| Decode @24K | 161 | 154 |
| C=1 | 247 | 232 |
| C=4 | 778 | 493 |
| C=8 | 919 | 618 |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 4,423 | 3,951 |
| Decode @24K | 91.5 | 90.9 |
| C=1 | 147 | 143 |
| C=4 | 487 | 331 |
| C=8 | 734 | 401 |

## [RTX 4090](../gpus/rtx4090.md)

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 6,489 | 5,403 |
| Decode @24K | 103 | 99.0 |
| C=1 | 159 | 155 |
| C=4 | 503 | 391 |
| C=8 | 587 | 508 |

## [RTX 4070 Ti](../gpus/rtx4070ti.md)

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 3,744 | 3,390 |
| Decode @24K | 49.3 | 46.8 |
| C=1 | 87.5 | 85.2 |
| C=4 | 304 | 263 |

## [RTX 3060](../gpus/rtx3060.md)

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 1,425 | 1,329 |
| Decode @24K | 39.6 | 39.2 |
| C=1 | 63.2 | 62.8 |
| C=4 | 215 | 126 |

## [RTX 2080 Ti](../gpus/rtx2080ti.md)

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 1,627 | 1,627 |
| Decode @24K | 60.1 | 53.8 |
| C=1 | 91.0 | 90.4 |
| C=4 | 224 | 188 |

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>
