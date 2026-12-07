# RTX 4060 Ti 16 GB

AD106, sm_89, 16 GB · [all GPUs and models](../README.md)

Each model on this GPU, tokens per second, each column at its best setting: one stream, all streams (superscript = concurrent streams), prefill of a 24K-token prompt, one stream after it.

| Model | Weights | One stream | All streams | Prefill 24K | Decode @24K | |
|---|---|---:|---:|---:|---:|---|
| [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md) | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF "unsloth/Qwen4-35B-A3B-GGUF") | 159 | 392<sup>8</sup> | 3,446 | 170 | [details](../runs/rtx4060ti/qwen4-35b-a3b.md) |
| [Qwen3.8-27B](../models/qwen3.8-27b.md) | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF "unsloth/Qwen3.8-27B-GGUF") | 57.5 | 117<sup>8</sup> | 964 | 55.9 | [details](../runs/rtx4060ti/qwen3.8-27b.md) |
| [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 177 | 361<sup>8</sup> | 4,556 | 171 | [details](../runs/rtx4060ti/qwen3.6-35b-a3b.md) |
| [Gemma&nbsp;4&nbsp;26B-A4B](../models/gemma-4-26b-a4b-it.md) | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 139 | 315<sup>4</sup> | 3,714 | 132 | [details](../runs/rtx4060ti/gemma-4-26b-a4b-it.md) |
| [gpt-oss-20b](../models/gpt-oss-20b.md) | [`original`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF "ggml-org/gpt-oss-20b-GGUF") | 107 | 264<sup>8</sup> | 4,980 | 88.2 | [details](../runs/rtx4060ti/gpt-oss-20b.md) |
| [Muse&nbsp;Glimmer&nbsp;30B](../models/muse-glimmer-30b.md) | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF "unsloth/Muse-Glimmer-30B-GGUF") | 45.8 | 117<sup>8</sup> | 945 | 45.4 | [details](../runs/rtx4060ti/muse-glimmer-30b.md) |
| [Inkling-2-Mini](../models/inkling-2-mini.md) | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 56.2 | 157<sup>8</sup> | 486 | 45.1 | [details](../runs/rtx4060ti/inkling-2-mini.md) |

Weights from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), [`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF), [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), [`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF), [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b), [`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF), [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).

<sub>Measured 2026-12-02 to 2026-12-07 · NInferno 0.1.0-beta.1, 0f2804439 · NVIDIA GeForce RTX 4060 Ti, driver 615.71.09, 165 W · [methodology](../methodology.md)</sub>
