# RTX 5070 Ti

GB203, sm_120, 16 GB · [all GPUs and models](../README.md)

Each model on this GPU, tokens per second, each column at its best setting: one stream, all streams (superscript = concurrent streams), prefill of a 24K-token prompt, one stream after it.

| Model | Weights | One stream | All streams | Prefill 24K | Decode @24K | |
|---|---|---:|---:|---:|---:|---|
| [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md) | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF "unsloth/Qwen4-35B-A3B-GGUF") | 320 | 766<sup>8</sup> | 8,242 | 344 | [details](../runs/rtx5070ti/qwen4-35b-a3b.md) |
| [Qwen3.8-27B](../models/qwen3.8-27b.md) | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF "unsloth/Qwen3.8-27B-GGUF") | 139 | 362<sup>8</sup> | 2,060 | 140 | [details](../runs/rtx5070ti/qwen3.8-27b.md) |
| [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 414 | 930<sup>8</sup> | 9,783 | 399 | [details](../runs/rtx5070ti/qwen3.6-35b-a3b.md) |
| [Gemma&nbsp;4&nbsp;26B-A4B](../models/gemma-4-26b-a4b-it.md) | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 408 | 934<sup>8</sup> | 7,869 | 384 | [details](../runs/rtx5070ti/gemma-4-26b-a4b-it.md) |
| [gpt-oss-20b](../models/gpt-oss-20b.md) | [`original`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF "ggml-org/gpt-oss-20b-GGUF") | 297 | 842<sup>8</sup> | 12,767 | 248 | [details](../runs/rtx5070ti/gpt-oss-20b.md) |
| [Muse&nbsp;Glimmer&nbsp;30B](../models/muse-glimmer-30b.md) | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF "unsloth/Muse-Glimmer-30B-GGUF") | 109 | 268<sup>8</sup> | 2,237 | 111 | [details](../runs/rtx5070ti/muse-glimmer-30b.md) |
| [Inkling-2-Mini](../models/inkling-2-mini.md) | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 108 | 321<sup>8</sup> | 1,406 | 83.3 | [details](../runs/rtx5070ti/inkling-2-mini.md) |

Weights from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), [`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF), [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), [`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF), [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b), [`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF), [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).

<sub>Measured 2026-12-02 to 2026-12-07 · NInferno 0.1.0-beta.1, 0.1.0-beta.2-rc, 0f2804439 · NVIDIA GeForce RTX 5070 Ti, driver 615.71.09, 300 W · [methodology](../methodology.md)</sub>
