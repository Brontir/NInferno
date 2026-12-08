# Inkling-2-Mini

[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · Inkling 2 looped MoE, 26.4B total, 3.4B active · [all GPUs and models](../README.md)

Thinking Machines' looped hybrid: 24 layers, the middle twelve run three times with shared weights (48 layer visits a token), sliding and full attention with learned relative-position bias and no RoPE, 128 SITU experts x 8 a token. NInferno serves its text part with BF16 KV and no speculation yet.

Weights: unsloth's GGUF, `UD-IQ2_XXS` for 11-12 GB cards, `UD-IQ3_XXS` for 16 GB, `UD-Q4_K_M` for 24 GB and up.

Measured with [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF). Fine-tunes and other checkpoints of the same architecture run the same way.

Tokens per second, each column at its best setting: one stream, all streams (superscript = concurrent streams), prefill of a 24K-token prompt, one stream after it.

| GPU | Weights | One stream | All streams | Prefill 24K | Decode @24K | |
|---|---|---:|---:|---:|---:|---|
| [RTX&nbsp;5090](../gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 143 | 468<sup>8</sup> | 3,293 | 102 | [details](../runs/rtx5090/inkling-2-mini.md) |
| [RTX&nbsp;5070&nbsp;Ti](../gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 108 | 309<sup>8</sup> | 1,413 | 83.3 | [details](../runs/rtx5070ti/inkling-2-mini.md) |
| [RTX&nbsp;4090](../gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 110 | 334<sup>8</sup> | 1,966 | 86.9 | [details](../runs/rtx4090/inkling-2-mini.md) |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](../gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 92.7 | 287<sup>8</sup> | 943 | 75.0 | [details](../runs/rtx4070tisuper/inkling-2-mini.md) |
| [RTX&nbsp;4070&nbsp;Ti](../gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 87.9 | 250<sup>8</sup> | 870 | 70.8 | [details](../runs/rtx4070ti/inkling-2-mini.md) |
| [RTX&nbsp;4060&nbsp;Ti&nbsp;16&nbsp;GB](../gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 56.2 | 157<sup>8</sup> | 486 | 45.1 | [details](../runs/rtx4060ti/inkling-2-mini.md) |
| [RTX&nbsp;3090](../gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 88.4 | 249<sup>8</sup> | 797 | 70.1 | [details](../runs/rtx3090/inkling-2-mini.md) |
| [RTX&nbsp;3060](../gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 49.7 | 113<sup>8</sup> | 276 | 37.5 | [details](../runs/rtx3060/inkling-2-mini.md) |
| [RTX&nbsp;2080&nbsp;Ti](../gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 56.2 | 116<sup>4</sup> | 441 | 46.3 | [details](../runs/rtx2080ti/inkling-2-mini.md) |
| [Quadro&nbsp;GV100](../gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF "unsloth/Inkling-2-Mini-GGUF") | 24.3 | 50.1<sup>8</sup> | 300 | 23.0 | [details](../runs/quadro-gv100/inkling-2-mini.md) |

<sub>Measured 2026-12-07 to 2026-12-08 · NInferno 0.1.0-beta.3, 0f2804439 · NVIDIA GeForce RTX 2080 Ti, driver 615.71.09, 260 W · NVIDIA GeForce RTX 3060, driver 615.71.09, 170 W · NVIDIA GeForce RTX 3090, driver 615.71.09, 390 W · NVIDIA GeForce RTX 4060 Ti, driver 615.71.09, 165 W · NVIDIA GeForce RTX 4070 Ti SUPER, driver 615.71.09, 285 W · NVIDIA GeForce RTX 4070 Ti, driver 615.71.09, 285 W · NVIDIA GeForce RTX 4090, driver 615.71.09, 450 W · NVIDIA GeForce RTX 5070 Ti, driver 615.71.09, 300 W · NVIDIA GeForce RTX 5090, driver 615.71.09, 575 W · Quadro GV100, driver 580.178.04, 250 W · [methodology](../methodology.md)</sub>
