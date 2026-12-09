# Qwen3.6-35B-A3B

[`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) · Qwen3.5 MoE, 35B total, 3B active · [all GPUs and models](../README.md)

Measured with [`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF). Fine-tunes and other checkpoints of the same architecture run the same way.

Tokens per second, each column at its best setting: one stream, all streams (superscript = concurrent streams), prefill of a 24K-token prompt, one stream after it.

| GPU | Weights | One stream | All streams | Prefill 24K | Decode @24K | |
|---|---|---:|---:|---:|---:|---|
| [RTX&nbsp;5090](../gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 685 | 1,647<sup>8</sup> | 24,386 | 642 | [details](../runs/rtx5090/qwen3.6-35b-a3b.md) |
| [RTX&nbsp;5070&nbsp;Ti](../gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 450 | 942<sup>8</sup> | 9,808 | 411 | [details](../runs/rtx5070ti/qwen3.6-35b-a3b.md) |
| [RTX&nbsp;4090](../gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 444 | 1,154<sup>8</sup> | 18,016 | 423 | [details](../runs/rtx4090/qwen3.6-35b-a3b.md) |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](../gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 343 | 840<sup>8</sup> | 8,719 | 314 | [details](../runs/rtx4070tisuper/qwen3.6-35b-a3b.md) |
| [RTX&nbsp;4070&nbsp;Ti](../gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 215 | 624<sup>8</sup> | 8,700 | 191 | [details](../runs/rtx4070ti/qwen3.6-35b-a3b.md) |
| [L4](../gpus/l4.md "L4 24 GB (AD104, sm_89)") | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 83.8 | 254<sup>8</sup> | 4,124 | 77.7 | [details](../runs/l4/qwen3.6-35b-a3b.md) |
| [RTX&nbsp;4060&nbsp;Ti&nbsp;16&nbsp;GB](../gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 177 | 361<sup>8</sup> | 4,556 | 171 | [details](../runs/rtx4060ti/qwen3.6-35b-a3b.md) |
| [RTX&nbsp;3090](../gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 349 | 767<sup>8</sup> | 6,806 | 322 | [details](../runs/rtx3090/qwen3.6-35b-a3b.md) |
| [RTX&nbsp;3060](../gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 160 | 280<sup>8</sup> | 2,415 | 146 | [details](../runs/rtx3060/qwen3.6-35b-a3b.md) |
| [A10](../gpus/a10.md "A10 24 GB (GA102, sm_86)") | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 134 | 382<sup>8</sup> | 4,091 | 125 | [details](../runs/a10/qwen3.6-35b-a3b.md) |
| [A100&nbsp;40&nbsp;GB](../gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 298 | 773<sup>8</sup> | 6,469 | 310 | [details](../runs/a100-40gb/qwen3.6-35b-a3b.md) |
| [RTX&nbsp;2080&nbsp;Ti](../gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 158 | – | 2,410 | 145 | [details](../runs/rtx2080ti/qwen3.6-35b-a3b.md) |
| [Tesla&nbsp;V100&nbsp;32&nbsp;GB](../gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 137 | 340<sup>8</sup> | 3,179 | 131 | [details](../runs/v100-32gb/qwen3.6-35b-a3b.md) |
| [Quadro&nbsp;GV100](../gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF "unsloth/Qwen3.6-35B-A3B-GGUF") | 135 | 300<sup>8</sup> | 2,841 | 116 | [details](../runs/quadro-gv100/qwen3.6-35b-a3b.md) |

<sub>Measured 2026-10-20 to 2026-12-08 · NInferno 0.1.0, 0.1.0-beta.1, 0.1.0-beta.2, 0.1.0-beta.3, d0846d74f · NVIDIA A10, driver 595.91.07, 150 W · NVIDIA A100-SXM4-40GB, driver 595.99.02, 300 W · NVIDIA GeForce RTX 2080 Ti, driver 615.71.09, 260 W · NVIDIA GeForce RTX 3060, driver 615.71.09, 170 W · NVIDIA GeForce RTX 3090, driver 615.71.09, 390 W · NVIDIA GeForce RTX 4060 Ti, driver 615.71.09, 165 W · NVIDIA GeForce RTX 4070 Ti SUPER, driver 615.71.09, 285 W · NVIDIA GeForce RTX 4070 Ti, driver 615.71.09, 285 W · NVIDIA GeForce RTX 4090, driver 615.71.09, 450 W · NVIDIA GeForce RTX 5070 Ti, driver 615.71.09, 300 W · NVIDIA GeForce RTX 5090, driver 615.71.09, 575 W · NVIDIA L4, driver 595.91.07, 72 W · Quadro GV100, driver 580.178.04, 250 W · Tesla V100-SXM2-32GB, driver 580.65.06, 300 W · [methodology](../methodology.md)</sub>
