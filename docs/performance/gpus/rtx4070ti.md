# RTX 4070 Ti

AD104, sm_89, 12 GB · [all GPUs and models](../README.md)

Each model on this GPU, tokens per second, each column at its best setting: one stream, all streams (superscript = concurrent streams), prefill of a 24K-token prompt, one stream after it.

| Model | Weights | One stream | All streams | Prefill 24K | Decode @24K | |
|---|---|---:|---:|---:|---:|---|
| [Qwen3.8-27B](../models/qwen3.8-27b.md) | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF "unsloth/Qwen3.8-27B-GGUF") | 115 | 244<sup>4</sup> | 1,695 | 118 | [details](../runs/rtx4070ti/qwen3.8-27b.md) |
| [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 215 | 626<sup>8</sup> | 8,720 | 191 | [details](../runs/rtx4070ti/qwen3.6-35b-a3b.md) |
| [Gemma&nbsp;4&nbsp;26B-A4B](../models/gemma-4-26b-a4b-it.md) | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 287 | 496<sup>8</sup> | 7,180 | 270 | [details](../runs/rtx4070ti/gemma-4-26b-a4b-it.md) |
| [Inkling-2-Mini](../models/inkling-2-mini.md) | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 87.8 | 239<sup>8</sup> | 872 | 70.8 | [details](../runs/rtx4070ti/inkling-2-mini.md) |
| [Qwen3.5-9B](../models/qwen3.5-9b.md) | [`Q4_K_M`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF "unsloth/Qwen3.5-9B-GGUF") | 173 | 590<sup>8</sup> | 5,683 | 166 | [details](../runs/rtx4070ti/qwen3.5-9b.md) |
| [Qwen3.5-4B](../models/qwen3.5-4b.md) | [`Q4_K_M`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF "unsloth/Qwen3.5-4B-GGUF") | 278 | 884<sup>8</sup> | 9,525 | 273 | [details](../runs/rtx4070ti/qwen3.5-4b.md) |
| [Qwen3-8B](../models/qwen3-8b.md) | [`Q4_K_M`](https://huggingface.co/Qwen/Qwen3-8B-GGUF "Qwen/Qwen3-8B-GGUF") | 97.0 | 548<sup>8</sup> | 3,805 | 59.4 | [details](../runs/rtx4070ti/qwen3-8b.md) |

Weights from [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), [`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF), [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), [`unsloth/Qwen3.5-9B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF), [`unsloth/Qwen3.5-4B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), [`Qwen/Qwen3-8B-GGUF`](https://huggingface.co/Qwen/Qwen3-8B-GGUF).

<sub>Measured 2026-12-02 to 2026-12-07 · NInferno 0.1.0-beta.1, 0.1.0-beta.2-rc, 0f2804439 · NVIDIA GeForce RTX 4070 Ti, driver 615.71.09, 285 W · [methodology](../methodology.md)</sub>
