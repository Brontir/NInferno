# RTX 4070 Ti SUPER

AD103, sm_89, 16 GB · [all GPUs and models](../README.md)

Each model on this GPU, tokens per second, each column at its best setting: one stream, all streams (superscript = concurrent streams), prefill of a 24K-token prompt, one stream after it.

| Model | Weights | One stream | All streams | Prefill 24K | Decode @24K | |
|---|---|---:|---:|---:|---:|---|
| [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md) | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF "unsloth/Qwen4-35B-A3B-GGUF") | 307 | 707<sup>8</sup> | 7,222 | 352 | [details](../runs/rtx4070tisuper/qwen4-35b-a3b.md) |

Weights from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

<sub>Measured 2026-12-04 to 2026-12-07 · NInferno 0.1.0-beta.2-rc, 0f2804439 · NVIDIA GeForce RTX 4070 Ti SUPER, driver 615.71.09, 285 W · [methodology](../methodology.md)</sub>
