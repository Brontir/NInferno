# Muse Glimmer 30B: NInferno against other engines

[`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) · [all comparisons](../README.md) · [NInferno with this model](../../models/muse-glimmer-30b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).


## [RTX 5090](../gpus/rtx5090.md)

**Muse-Glimmer-30B-UD-Q4_K_XL** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 4,331 | 3,952 |
| Decode @24K | 83.7 | 77.8 |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**Muse-Glimmer-30B-UD-IQ3_XXS** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 1,995 | 1,959 |
| Decode @24K | 52.9 | 49.3 |

## [RTX 4090](../gpus/rtx4090.md)

**Muse-Glimmer-30B-UD-Q4_K_XL** ([`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 3,399 | 3,135 |
| Decode @24K | 52.4 | 49.8 |

## Not comparable

Measured, but the inputs or outputs differed, so no ratio is given:

- RTX 4090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=1: ik_llama.cpp ended 2 of 20 answers before 512 tokens.
- RTX 4090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=4: ik_llama.cpp ended 2 of 20 answers before 512 tokens.
- RTX 4090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=8: ik_llama.cpp ended 2 of 20 answers before 512 tokens.
- RTX 5070 Ti, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=1: ik_llama.cpp ended 3 of 20 answers before 512 tokens.
- RTX 5070 Ti, Muse-Glimmer-30B-UD-IQ3_XXS, speculation off, C=4: ik_llama.cpp ended 2 of 20 answers before 512 tokens.
- RTX 5090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=1: ik_llama.cpp ended 3 of 20 answers before 512 tokens.
- RTX 5090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=4: ik_llama.cpp ended 2 of 20 answers before 512 tokens.
- RTX 5090, Muse-Glimmer-30B-UD-Q4_K_XL, speculation off, C=8: ik_llama.cpp ended 2 of 20 answers before 512 tokens.

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>
