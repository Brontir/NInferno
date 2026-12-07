# RTX 4070 Ti SUPER

AD103, sm_89, 16 GB · [all GPUs and models](../README.md)

Each model on this GPU, tokens per second, each column at its best setting: one stream, all streams (superscript = concurrent streams), prefill of a 24K-token prompt, one stream after it.

| Model | Weights | One stream | All streams | Prefill 24K | Decode @24K | |
|---|---|---:|---:|---:|---:|---|
| [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md) | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF "unsloth/Qwen4-35B-A3B-GGUF") | 279 | 694<sup>8</sup> | 7,220 | 294 | [details](../runs/rtx4070tisuper/qwen4-35b-a3b.md) |
| [Qwen3.8-27B](../models/qwen3.8-27b.md) | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF "unsloth/Qwen3.8-27B-GGUF") | 108 | 301<sup>8</sup> | 1,843 | 104 | [details](../runs/rtx4070tisuper/qwen3.8-27b.md) |
| [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 330 | 747<sup>8</sup> | 8,688 | 306 | [details](../runs/rtx4070tisuper/qwen3.6-35b-a3b.md) |

Weights from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), [`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF).

<sub>Measured 2026-12-04 to 2026-12-07 · NInferno 0.1.0-beta.2-rc, 0f2804439 · NVIDIA GeForce RTX 4070 Ti SUPER, driver 615.71.09, 285 W · [methodology](../methodology.md)</sub>
