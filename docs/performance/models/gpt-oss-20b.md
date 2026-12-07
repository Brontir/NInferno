# gpt-oss-20b

[`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) · MoE decoder, 21B total, 3.6B active · [all GPUs and models](../README.md)

Measured with [`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF), [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b). Fine-tunes and other checkpoints of the same architecture run the same way.

Tokens per second, each column at its best setting: one stream, all streams (superscript = concurrent streams), prefill of a 24K-token prompt, one stream after it.

| GPU | Weights | One stream | All streams | Prefill 24K | Decode @24K | |
|---|---|---:|---:|---:|---:|---|
| [RTX&nbsp;5090](../gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | [`original`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF "ggml-org/gpt-oss-20b-GGUF") | 559 | 1,657<sup>8</sup> | 26,482 | 490 | [details](../runs/rtx5090/gpt-oss-20b.md) |
| [RTX&nbsp;5070&nbsp;Ti](../gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | [`original`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF "ggml-org/gpt-oss-20b-GGUF") | 297 | 842<sup>8</sup> | 12,767 | 248 | [details](../runs/rtx5070ti/gpt-oss-20b.md) |
| [RTX&nbsp;4090](../gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | [`MXFP4`](https://huggingface.co/openai/gpt-oss-20b "openai/gpt-oss-20b") | 274 | 932<sup>8</sup> | 15,051 | 222 | [details](../runs/rtx4090/gpt-oss-20b.md) |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](../gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | [`original`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF "ggml-org/gpt-oss-20b-GGUF") | 225 | 571<sup>8</sup> | 9,453 | 182 | [details](../runs/rtx4070tisuper/gpt-oss-20b.md) |
| [L4](../gpus/l4.md "L4 24 GB (AD104, sm_89)") | [`MXFP4`](https://huggingface.co/openai/gpt-oss-20b "openai/gpt-oss-20b") | 74.5 | 168<sup>8</sup> | 3,829 | 61.8 | [details](../runs/l4/gpt-oss-20b.md) |
| [RTX&nbsp;4060&nbsp;Ti&nbsp;16&nbsp;GB](../gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | [`original`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF "ggml-org/gpt-oss-20b-GGUF") | 107 | 264<sup>8</sup> | 4,980 | 88.2 | [details](../runs/rtx4060ti/gpt-oss-20b.md) |
| [RTX&nbsp;3090](../gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | [`original`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF "ggml-org/gpt-oss-20b-GGUF") | 233 | 590<sup>8</sup> | 7,240 | 209 | [details](../runs/rtx3090/gpt-oss-20b.md) |
| [A10](../gpus/a10.md "A10 24 GB (GA102, sm_86)") | [`MXFP4`](https://huggingface.co/openai/gpt-oss-20b "openai/gpt-oss-20b") | 120 | 271<sup>8</sup> | 4,384 | 96.4 | [details](../runs/a10/gpt-oss-20b.md) |
| [A100&nbsp;40&nbsp;GB](../gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | [`MXFP4`](https://huggingface.co/openai/gpt-oss-20b "openai/gpt-oss-20b") | 225 | 627<sup>8</sup> | 7,081 | 186 | [details](../runs/a100-40gb/gpt-oss-20b.md) |
| [Tesla&nbsp;V100&nbsp;32&nbsp;GB](../gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | [`MXFP4`](https://huggingface.co/openai/gpt-oss-20b "openai/gpt-oss-20b") | 145 | 278<sup>8</sup> | 3,222 | 126 | [details](../runs/v100-32gb/gpt-oss-20b.md) |
| [Quadro&nbsp;GV100](../gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | [`original`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF "ggml-org/gpt-oss-20b-GGUF") | 117 | 274<sup>8</sup> | 2,816 | 68.6 | [details](../runs/quadro-gv100/gpt-oss-20b.md) |

<sub>Measured 2026-10-20 to 2026-12-07 · NInferno 0.1.0, 0.1.0-beta.1, 0.1.0-beta.2, 0.1.0-beta.2-rc, 0f2804439, d0846d74f · NVIDIA A10, driver 595.91.07, 150 W · NVIDIA A100-SXM4-40GB, driver 595.99.02, 300 W · NVIDIA GeForce RTX 3090, driver 615.71.09, 390 W · NVIDIA GeForce RTX 4060 Ti, driver 615.71.09, 165 W · NVIDIA GeForce RTX 4070 Ti SUPER, driver 615.71.09, 285 W · NVIDIA GeForce RTX 4090, driver 615.71.09, 450 W · NVIDIA GeForce RTX 5070 Ti, driver 615.71.09, 300 W · NVIDIA GeForce RTX 5090, driver 615.71.09, 575 W · NVIDIA L4, driver 595.91.07, 72 W · Quadro GV100, driver 580.178.04, 250 W · Tesla V100-SXM2-32GB, driver 580.65.06, 300 W · [methodology](../methodology.md)</sub>
