# Quadro GV100

GV100, sm_70, 32 GB · [all GPUs and models](../README.md)

Each model on this GPU, tokens per second, each column at its best setting: one stream, all streams (superscript = concurrent streams), prefill of a 24K-token prompt, one stream after it.

| Model | Weights | One stream | All streams | Prefill 24K | Decode @24K | |
|---|---|---:|---:|---:|---:|---|
| [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md) | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF "unsloth/Qwen4-35B-A3B-GGUF") | 113 | 223<sup>8</sup> | 1,600 | 111 | [details](../runs/quadro-gv100/qwen4-35b-a3b.md) |
| [Qwen3.8-27B](../models/qwen3.8-27b.md) | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF "unsloth/Qwen3.8-27B-GGUF") | 54.3 | 108<sup>8</sup> | 825 | 61.1 | [details](../runs/quadro-gv100/qwen3.8-27b.md) |
| [Qwen3.6-35B-A3B](../models/qwen3.6-35b-a3b.md) | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 121 | 299<sup>8</sup> | 2,787 | 109 | [details](../runs/quadro-gv100/qwen3.6-35b-a3b.md) |
| [Gemma&nbsp;4&nbsp;31B](../models/gemma-4-31b-it.md) | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF "unsloth/gemma-4-31B-it-GGUF") | 63.7 | 110<sup>4</sup> | 515 | 51.7 | [details](../runs/quadro-gv100/gemma-4-31b-it.md) |
| [Gemma&nbsp;4&nbsp;26B-A4B](../models/gemma-4-26b-a4b-it.md) | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 170 | 263<sup>8</sup> | 2,149 | 142 | [details](../runs/quadro-gv100/gemma-4-26b-a4b-it.md) |
| [gpt-oss-20b](../models/gpt-oss-20b.md) | [`original`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF "ggml-org/gpt-oss-20b-GGUF") | 117 | 274<sup>8</sup> | 2,816 | 68.6 | [details](../runs/quadro-gv100/gpt-oss-20b.md) |
| [Muse&nbsp;Glimmer&nbsp;30B](../models/muse-glimmer-30b.md) | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF "unsloth/Muse-Glimmer-30B-GGUF") | 59.2 | 151<sup>8</sup> | 844 | 60.0 | [details](../runs/quadro-gv100/muse-glimmer-30b.md) |
| [Nemotron&nbsp;3.5&nbsp;Lightning&nbsp;30B-A3B](../models/nemotron-3.5-lightning-30b-a3b.md) | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF "unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF") | 146 | 288<sup>8</sup> | 2,985 | 150 | [details](../runs/quadro-gv100/nemotron-3.5-lightning-30b-a3b.md) |
| [Inkling-2-Mini](../models/inkling-2-mini.md) | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 24.3 | 50.3<sup>8</sup> | 282 | 23.0 | [details](../runs/quadro-gv100/inkling-2-mini.md) |

Weights from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), [`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF), [`unsloth/gemma-4-31B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF), [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), [`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF), [`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF), [`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF), [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).

<sub>Measured 2026-12-04 to 2026-12-07 · NInferno 0.1.0-beta.2, 0f2804439 · Quadro GV100, driver 580.178.04, 250 W · [methodology](../methodology.md)</sub>
