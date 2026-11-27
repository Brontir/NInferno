# Gemma 4 26B-A4B: NInferno against other engines

[`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) · [all comparisons](../README.md) · [NInferno with this model](../../models/gemma-4-26b-a4b-it.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).


## [RTX 5090](../gpus/rtx5090.md)

**gemma-4-26B-A4B-it-UD-Q4_K_XL** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 13,640 | 6,092 |
| Decode @24K | 205 | 194 |
| C=1 | 233 | 218 |
| C=4 | 545 | 387 |

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>
