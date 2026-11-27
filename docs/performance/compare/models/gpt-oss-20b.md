# gpt-oss-20b: NInferno against other engines

[`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) · [all comparisons](../README.md) · [NInferno with this model](../../models/gpt-oss-20b.md)

Tokens per second; beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower). Inputs identical within a table ([rules](../README.md)).


## [RTX 5090](../gpus/rtx5090.md)

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 19,656 | 11,254 |
| Decode @24K | 315 | 297 |
| C=1 | 360 | 346 |
| C=4 | 669 | 525 |
| C=8 | 843 | 602 |

## [RTX 5070 Ti](../gpus/rtx5070ti.md)

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 10,330 | 7,472 |
| Decode @24K | 197 | 192 |
| C=1 | 228 | 226 |
| C=4 | 436 | 351 |

## [RTX 4090](../gpus/rtx4090.md)

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | [llama.cpp](../engines/llama.cpp.md) | [ik_llama.cpp](../engines/ik_llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 12,554 | 9,143 |
| Decode @24K | 213 | 204 |
| C=1 | 244 | 246 |
| C=4 | 459 | 383 |
| C=8 | 464 | 437 |

<sub>Measured 2026-11-27 · [methodology](../../methodology.md)</sub>
