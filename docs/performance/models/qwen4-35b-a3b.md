# Qwen4-35B-A3B

[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) · Qwen4 MoE, 35B total, 3B active · [all GPUs and models](../README.md)

Qwen 3.6's MoE trunk (40 layers: GatedDeltaNet on three of four, gated attention on every fourth; 256 experts x 8 and a shared one) with three new parts. **Hyper-connections**: the residual is 4 streams of 2048 values, mixed before every sublayer and the head in place of the layer norms. **QSA sparse attention**: a lightning indexer pools the keys by 4 cells and each query attends to its top 512 pools (2048 cells) plus the open tail; below that the attention is dense. **PLE engram**: layer 1 gathers 16 rows a token, hashed from its 2- and 3-grams, from a 160M-row table (11.5 GB as IQ4_NL in the GGUF, 21.8 GB as NInferno's Q8 from the FP8 checkpoint) that the plan keeps in pinned host memory, read by the GPU over PCIe, wherever the card would otherwise lose context to it (`--host-table`).

Speculation: `--spec auto` runs the checkpoint's MTP block with the ranked draft head: on unsloth's files of 2026-12-07 (an updated MTP layer, the rest byte-identical, #1438) at depth 3, depth 2 on the earlier files; lower under load, by the card's round costs. Pairs measured on the RTX 3090, 4090, 5090, 4070 Ti SUPER and 5070 Ti; it needs no download. The [RadixArk DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (5 layers, it reads the mean of the 4 streams at its tapped layers; `--with-drafters` fetches it) runs with `--spec dflash2` but is not chosen by `auto` in this release: it loses on chat prompts (#1367).

Weights: unsloth's GGUF, `UD-IQ2_XXS` for 16 GB cards, `UD-IQ3_XXS` for 24 GB (the one measured in 0.1.0-beta.2), `UD-Q4_K_M` for 32 GB and up; each is its main file plus the same 11.52 GB engram table. 12 GB cards cannot hold it. NInferno's own `qwen4_q4` from [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (Q4 routed experts, Q6 rest, Q8 mixers and a 21.8 GB engram table: `ninferno-serve Qwen/Qwen4-35B-A3B-FP8`) is not measured yet.

Measured with [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). Fine-tunes and other checkpoints of the same architecture run the same way.

Tokens per second, each column at its best setting: one stream, all streams (superscript = concurrent streams), prefill of a 24K-token prompt, one stream after it.

| GPU | Weights | One stream | All streams | Prefill 24K | Decode @24K | |
|---|---|---:|---:|---:|---:|---|
| [RTX&nbsp;5090](../gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF "unsloth/Qwen4-35B-A3B-GGUF") | 534 | 1,330<sup>8</sup> | 18,245 | 575 | [details](../runs/rtx5090/qwen4-35b-a3b.md) |
| [RTX&nbsp;5070&nbsp;Ti](../gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF "unsloth/Qwen4-35B-A3B-GGUF") | 376 | 780<sup>8</sup> | 8,294 | 421 | [details](../runs/rtx5070ti/qwen4-35b-a3b.md) |
| [RTX&nbsp;4090](../gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF "unsloth/Qwen4-35B-A3B-GGUF") | 377 | 992<sup>8</sup> | 12,274 | 420 | [details](../runs/rtx4090/qwen4-35b-a3b.md) |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](../gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF "unsloth/Qwen4-35B-A3B-GGUF") | 308 | 714<sup>8</sup> | 7,254 | 353 | [details](../runs/rtx4070tisuper/qwen4-35b-a3b.md) |
| [RTX&nbsp;4060&nbsp;Ti&nbsp;16&nbsp;GB](../gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | [`UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF "unsloth/Qwen4-35B-A3B-GGUF") | 159 | 392<sup>8</sup> | 3,446 | 170 | [details](../runs/rtx4060ti/qwen4-35b-a3b.md) |
| [RTX&nbsp;3090](../gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | [`UD-IQ3_XXS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF "unsloth/Qwen4-35B-A3B-GGUF") | 278 | 639<sup>8</sup> | 5,362 | 311 | [details](../runs/rtx3090/qwen4-35b-a3b.md) |
| [Quadro&nbsp;GV100](../gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | [`UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF "unsloth/Qwen4-35B-A3B-GGUF") | 113 | 223<sup>8</sup> | 1,600 | 111 | [details](../runs/quadro-gv100/qwen4-35b-a3b.md) |

<sub>Measured 2026-12-04 to 2026-12-07 · NInferno 0.1.0-beta.2, 0.1.0-beta.2-rc, 0.1.0-beta.3, 0f2804439 · NVIDIA GeForce RTX 3090, driver 615.71.09, 390 W · NVIDIA GeForce RTX 4060 Ti, driver 615.71.09, 165 W · NVIDIA GeForce RTX 4070 Ti SUPER, driver 615.71.09, 285 W · NVIDIA GeForce RTX 4090, driver 615.71.09, 450 W · NVIDIA GeForce RTX 5070 Ti, driver 615.71.09, 300 W · NVIDIA GeForce RTX 5090, driver 615.71.09, 575 W · Quadro GV100, driver 580.178.04, 250 W · [methodology](../methodology.md)</sub>
