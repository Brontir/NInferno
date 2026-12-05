# Gemma 4 26B-A4B

[`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) · Gemma 4 MoE, 26B total, 4B active · [all GPUs and models](../README.md)

Measured with [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF). Fine-tunes and other checkpoints of the same architecture run the same way.

Tokens per second, each column at its best setting: one stream, all streams (superscript = concurrent streams), prefill of a 24K-token prompt, one stream after it.

| GPU | Weights | One stream | All streams | Prefill 24K | Decode @24K | |
|---|---|---:|---:|---:|---:|---|
| [RTX&nbsp;5090](../gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 600 | 1,540<sup>8</sup> | 18,336 | 567 | [details](../runs/rtx5090/gemma-4-26b-a4b-it.md) |
| [RTX&nbsp;5070&nbsp;Ti](../gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 408 | 934<sup>8</sup> | 7,869 | 384 | [details](../runs/rtx5070ti/gemma-4-26b-a4b-it.md) |
| [RTX&nbsp;4090](../gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 376 | 1,069<sup>8</sup> | 13,606 | 375 | [details](../runs/rtx4090/gemma-4-26b-a4b-it.md) |
| [L4](../gpus/l4.md "L4 24 GB (AD104, sm_89)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 109 | 215<sup>4</sup> | 3,462 | 102 | [details](../runs/l4/gemma-4-26b-a4b-it.md) |
| [RTX&nbsp;4060&nbsp;Ti&nbsp;16&nbsp;GB](../gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 139 | 315<sup>4</sup> | 3,714 | 132 | [details](../runs/rtx4060ti/gemma-4-26b-a4b-it.md) |
| [RTX&nbsp;3090](../gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 301 | 672<sup>8</sup> | 5,509 | 274 | [details](../runs/rtx3090/gemma-4-26b-a4b-it.md) |
| [A10](../gpus/a10.md "A10 24 GB (GA102, sm_86)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 182 | 333<sup>4</sup> | 3,653 | 168 | [details](../runs/a10/gemma-4-26b-a4b-it.md) |
| [A100&nbsp;40&nbsp;GB](../gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 268 | 683<sup>8</sup> | 5,948 | 252 | [details](../runs/a100-40gb/gemma-4-26b-a4b-it.md) |
| [Tesla&nbsp;V100&nbsp;32&nbsp;GB](../gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 196 | 308<sup>4</sup> | 2,311 | 164 | [details](../runs/v100-32gb/gemma-4-26b-a4b-it.md) |
| [Quadro&nbsp;GV100](../gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF "unsloth/gemma-4-26B-A4B-it-GGUF") | 170 | 263<sup>8</sup> | 2,149 | 142 | [details](../runs/quadro-gv100/gemma-4-26b-a4b-it.md) |

<sub>Measured 2026-10-20 to 2026-12-05 · NInferno 0.1.0, 0.1.0-beta.1, 0.1.0-beta.2, 0.1.0-beta.2-rc, d0846d74f · NVIDIA A10, driver 595.91.07, 150 W · NVIDIA A100-SXM4-40GB, driver 595.99.02, 300 W · NVIDIA GeForce RTX 3090, driver 615.71.09, 390 W · NVIDIA GeForce RTX 4060 Ti, driver 615.71.09, 165 W · NVIDIA GeForce RTX 4090, driver 615.71.09, 450 W · NVIDIA GeForce RTX 5070 Ti, driver 615.71.09, 300 W · NVIDIA GeForce RTX 5090, driver 615.71.09, 575 W · NVIDIA L4, driver 595.91.07, 72 W · Quadro GV100, driver 580.178.04, 250 W · Tesla V100-SXM2-32GB, driver 580.65.06, 300 W · [methodology](../methodology.md)</sub>
