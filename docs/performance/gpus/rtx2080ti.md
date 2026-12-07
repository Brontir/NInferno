# RTX 2080 Ti

TU102, sm_75, 11 GB · [all GPUs and models](../README.md)

Each model on this GPU, tokens per second, each column at its best setting: one stream, all streams (superscript = concurrent streams), prefill of a 24K-token prompt, one stream after it.

| Model | Weights | One stream | All streams | Prefill 24K | Decode @24K | |
|---|---|---:|---:|---:|---:|---|
| [Qwen3.8-27B](../models/qwen3.8-27b.md) | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF "unsloth/Qwen3.8-27B-GGUF") | 60.9 | 135<sup>8</sup> | 669 | 61.0 | [details](../runs/rtx2080ti/qwen3.8-27b.md) |
| [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 158 | – | 2,410 | 145 | [details](../runs/rtx2080ti/qwen3.6-35b-a3b.md) |
| [Gemma&nbsp;4&nbsp;26B-A4B](../models/gemma-4-26b-a4b-it.md) | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 126 | – | 2,175 | 92.2 | [details](../runs/rtx2080ti/gemma-4-26b-a4b-it.md) |
| [Inkling-2-Mini](../models/inkling-2-mini.md) | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 55.5 | 116<sup>4</sup> | 440 | 46.4 | [details](../runs/rtx2080ti/inkling-2-mini.md) |
| [Qwen3.5-9B](../models/qwen3.5-9b.md) | [`Q4_K_M`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF "unsloth/Qwen3.5-9B-GGUF") | 167 | 400<sup>8</sup> | 2,347 | 153 | [details](../runs/rtx2080ti/qwen3.5-9b.md) |
| [Qwen3.5-4B](../models/qwen3.5-4b.md) | [`Q4_K_M`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF "unsloth/Qwen3.5-4B-GGUF") | 254 | 647<sup>8</sup> | 3,598 | 216 | [details](../runs/rtx2080ti/qwen3.5-4b.md) |
| [Qwen3-8B](../models/qwen3-8b.md) | [`Q4_K_M`](https://huggingface.co/Qwen/Qwen3-8B-GGUF "Qwen/Qwen3-8B-GGUF") | 104 | 500<sup>8</sup> | 1,524 | 52.4 | [details](../runs/rtx2080ti/qwen3-8b.md) |

Weights from [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), [`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF), [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF), [`unsloth/Qwen3.5-9B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF), [`unsloth/Qwen3.5-4B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF), [`Qwen/Qwen3-8B-GGUF`](https://huggingface.co/Qwen/Qwen3-8B-GGUF).

<sub>Measured 2026-12-02 to 2026-12-07 · NInferno 0.1.0-beta.1, 0.1.0-beta.2-rc, 0f2804439 · NVIDIA GeForce RTX 2080 Ti, driver 615.71.09, 260 W · [methodology](../methodology.md)</sub>
