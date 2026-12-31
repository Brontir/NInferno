# Muse Glimmer 30B

[`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) · dense decoder, 30B · [all GPUs and models](../README.md)

Muse Glimmer 1.5 NVFP4: `--activations fast` reads a prompt with four-bit activations. Its answers' distributions are 0.0165 nats (KL, the mean of a token) from `exact`'s, and the first token of a prompt of 8,600 tokens takes 1.02 s on an RTX 5090. With `--prefill-route a16` it is 0.0004 nats and 3.56 s.

Measured with [`unsloth/Muse-Glimmer-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF). Fine-tunes and other checkpoints of the same architecture run the same way.

Tokens per second, each column at its best setting: one stream, all streams (superscript = concurrent streams), prefill of a 24K-token prompt, one stream after it.

| GPU | Weights | One stream | All streams | Prefill 24K | Decode @24K | |
|---|---|---:|---:|---:|---:|---|
| [RTX&nbsp;5090](../gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF "unsloth/Muse-Glimmer-30B-GGUF") | 215 | 762<sup>8</sup> | 4,369 | 213 | [details](../runs/rtx5090/muse-glimmer-30b.md) |
| [RTX&nbsp;5070&nbsp;Ti](../gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF "unsloth/Muse-Glimmer-30B-GGUF") | 108 | 270<sup>8</sup> | 2,241 | 107 | [details](../runs/rtx5070ti/muse-glimmer-30b.md) |
| [RTX&nbsp;4090](../gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF "unsloth/Muse-Glimmer-30B-GGUF") | 135 | 490<sup>8</sup> | 3,562 | 134 | [details](../runs/rtx4090/muse-glimmer-30b.md) |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](../gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF "unsloth/Muse-Glimmer-30B-GGUF") | 90.8 | 225<sup>8</sup> | 1,815 | 91.6 | [details](../runs/rtx4070tisuper/muse-glimmer-30b.md) |
| [L4](../gpus/l4.md "L4 24 GB (AD104, sm_89)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF "unsloth/Muse-Glimmer-30B-GGUF") | 26.8 | 83.0<sup>8</sup> | 782 | 33.4 | [details](../runs/l4/muse-glimmer-30b.md) |
| [RTX&nbsp;4060&nbsp;Ti&nbsp;16&nbsp;GB](../gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF "unsloth/Muse-Glimmer-30B-GGUF") | 45.8 | 117<sup>8</sup> | 945 | 45.4 | [details](../runs/rtx4060ti/muse-glimmer-30b.md) |
| [RTX&nbsp;3090](../gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF "unsloth/Muse-Glimmer-30B-GGUF") | 94.5 | 335<sup>8</sup> | 1,598 | 99.2 | [details](../runs/rtx3090/muse-glimmer-30b.md) |
| [A10](../gpus/a10.md "A10 24 GB (GA102, sm_86)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF "unsloth/Muse-Glimmer-30B-GGUF") | 51.0 | 136<sup>8</sup> | 1,043 | 55.1 | [details](../runs/a10/muse-glimmer-30b.md) |
| [A100&nbsp;40&nbsp;GB](../gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF "unsloth/Muse-Glimmer-30B-GGUF") | 93.0 | 244<sup>8</sup> | 1,461 | 99.7 | [details](../runs/a100-40gb/muse-glimmer-30b.md) |
| [Tesla&nbsp;V100&nbsp;32&nbsp;GB](../gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF "unsloth/Muse-Glimmer-30B-GGUF") | 71.7 | 179<sup>8</sup> | 920 | 72.7 | [details](../runs/v100-32gb/muse-glimmer-30b.md) |
| [Quadro&nbsp;GV100](../gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | [`UD-Q4_K_XL`](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF "unsloth/Muse-Glimmer-30B-GGUF") | 57.7 | 152<sup>8</sup> | 840 | 61.0 | [details](../runs/quadro-gv100/muse-glimmer-30b.md) |

<sub>Measured 2026-10-20 to 2026-12-08 · NInferno 0.1.0, 0.1.0-beta.1, 0.1.0-beta.2, 0.1.0-beta.3, 0f2804439, d0846d74f · NVIDIA A10, driver 595.91.07, 150 W · NVIDIA A100-SXM4-40GB, driver 595.99.02, 300 W · NVIDIA GeForce RTX 3090, driver 615.71.09, 390 W · NVIDIA GeForce RTX 4060 Ti, driver 615.71.09, 165 W · NVIDIA GeForce RTX 4070 Ti SUPER, driver 615.71.09, 285 W · NVIDIA GeForce RTX 4090, driver 615.71.09, 450 W · NVIDIA GeForce RTX 5070 Ti, driver 615.71.09, 300 W · NVIDIA GeForce RTX 5090, driver 615.71.09, 575 W · NVIDIA L4, driver 595.91.07, 72 W · Quadro GV100, driver 580.178.04, 250 W · Tesla V100-SXM2-32GB, driver 580.65.06, 300 W · [methodology](../methodology.md)</sub>
