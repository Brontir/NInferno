# How to launch each model

The fastest measured command for each model on each GPU, by workload: one chat at a time, a server under many concurrent requests (superscript = requests), and decode after a long prompt (its prompt set, about 20-23 thousand tokens). A command without `--spec` runs `--spec auto`, as measured; `--spec none` or a fixed depth measured fastest of the settings tried there. Generated from the measurements ([all GPUs and models](README.md)).

## Qwen4-35B-A3B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters` | 474 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8` | 1,313<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 489 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ2_XXS --with-drafters --spec mtp --draft-tokens 3` | 320 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ2_XXS --with-drafters --max-concurrency 8` | 766<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ2_XXS --with-drafters --spec mtp --draft-tokens 3 --max-context 32768` | 344 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters` | 335 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8` | 928<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 354 |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | One chat | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ2_XXS --with-drafters` | 279 |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ2_XXS --with-drafters --max-concurrency 8` | 694<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ2_XXS --with-drafters --max-context 32768` | 294 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ2_XXS --with-drafters` | 159 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ2_XXS --with-drafters --max-concurrency 8` | 392<sup>8</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ2_XXS --with-drafters --max-context 32768` | 170 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters` | 251 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8` | 625<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 264 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters` | 113 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-concurrency 8` | 223<sup>8</sup> |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-context 32768` | 111 |

## Qwen3.8-27B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7` | 216 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 649<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7 --max-context 32768` | 224 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3` | 139 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8` | 362<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3 --max-context 32768` | 140 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7` | 135 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 8` | 419<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7 --max-context 32768` | 135 |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters` | 108 |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8` | 301<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 104 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters` | 115 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters --max-concurrency 4` | 244<sup>4</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters --max-context 32768` | 118 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters` | 35.0 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 66.0<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 37.1 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters` | 57.5 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 117<sup>8</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 55.9 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7` | 104 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 8` | 304<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 113 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters` | 49.6 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8` | 103<sup>8</sup> |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters --max-context 32768` | 50.9 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters` | 49.8 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 107<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 56.4 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters` | 87.8 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 211<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 89.6 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters --spec dflash2 --draft-tokens 7` | 60.9 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8` | 135<sup>8</sup> |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters --spec dflash2 --draft-tokens 7 --max-context 32768` | 61.0 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters` | 61.7 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 122<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 69.7 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 54.3 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 108<sup>8</sup> |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-context 32768` | 61.1 |

## Qwen3.6-35B-A3B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters` | 680 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-concurrency 8` | 1,624<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-context 32768` | 621 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters` | 414 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8` | 930<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 399 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters` | 444 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-concurrency 8` | 1,082<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-context 32768` | 416 |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters` | 330 |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8` | 747<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 306 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ2_XXS --spec none` | 215 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8` | 626<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ2_XXS --spec none --max-context 32768` | 191 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --spec none` | 83.8 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --spec none --max-concurrency 8` | 254<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --spec none --max-context 32768` | 77.7 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters` | 177 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 361<sup>8</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 171 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters` | 325 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-concurrency 8` | 707<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-context 32768` | 311 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ2_XXS --with-drafters` | 144 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8` | 280<sup>8</sup> |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ2_XXS --with-drafters --max-context 32768` | 135 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --spec none` | 134 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --spec none --max-concurrency 8` | 382<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --spec none --max-context 32768` | 125 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters` | 298 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-concurrency 8` | 773<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-context 32768` | 310 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ2_XXS --spec none` | 158 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ2_XXS --spec none --max-context 32768` | 145 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters` | 137 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --spec none --max-concurrency 8` | 340<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --spec none --max-context 32768` | 131 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters` | 121 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-concurrency 8` | 299<sup>8</sup> |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-context 32768` | 109 |

## Gemma 4 31B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 223 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 670<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 203 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 132 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 4` | 322<sup>4</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 124 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 35.2 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 34.0 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6` | 106 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6 --max-context 32768` | 89.8 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 59.1 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 50.7 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 106 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 247<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 97.4 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 73.2 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 118<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 59.0 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 63.7 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 4` | 110<sup>4</sup> |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 51.7 |

## Gemma 4 26B-A4B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 600 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5 --max-concurrency 8` | 1,540<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-context 32768` | 567 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3` | 408 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8` | 934<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3 --max-context 32768` | 384 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 376 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5 --max-concurrency 8` | 1,069<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5 --max-context 32768` | 375 |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters` | 310 |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8` | 801<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 285 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ2_XXS --with-drafters` | 287 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8` | 496<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ2_XXS --with-drafters --max-context 32768` | 270 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 109 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 4` | 215<sup>4</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 102 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters` | 139 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 4` | 315<sup>4</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 132 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 301 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 672<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-context 32768` | 274 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ2_XXS --with-drafters` | 133 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ2_XXS --with-drafters --max-concurrency 4` | 232<sup>4</sup> |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ2_XXS --with-drafters --max-context 32768` | 117 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 182 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 4` | 333<sup>4</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 168 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 268 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 683<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 252 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ2_XXS --spec none` | 126 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ2_XXS --spec none --max-context 32768` | 92.2 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 196 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 4` | 308<sup>4</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 164 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 170 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 263<sup>8</sup> |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-context 32768` | 142 |

## gpt-oss-20b

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters` | 559 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --max-concurrency 8` | 1,657<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --max-context 32768` | 490 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters` | 297 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --max-concurrency 8` | 842<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none --max-context 32768` | 248 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve openai/gpt-oss-20b --with-drafters` | 274 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve openai/gpt-oss-20b --with-drafters --max-concurrency 8` | 932<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --with-drafters --max-context 32768` | 222 |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | One chat | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters` | 225 |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | Busy server | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --max-concurrency 8` | 571<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | Long prompt (24K) | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --max-context 32768` | 182 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve openai/gpt-oss-20b --with-drafters` | 74.5 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve openai/gpt-oss-20b --spec none --max-concurrency 8` | 168<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --with-drafters --max-context 32768` | 61.8 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters` | 107 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve openai/gpt-oss-20b --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 8` | 264<sup>8</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none --max-context 32768` | 88.2 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none` | 233 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 5 --max-concurrency 8` | 590<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none --max-context 32768` | 209 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve openai/gpt-oss-20b --with-drafters` | 120 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve openai/gpt-oss-20b --spec none --max-concurrency 8` | 271<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --spec none --max-context 32768` | 96.4 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve openai/gpt-oss-20b --with-drafters` | 225 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve openai/gpt-oss-20b --with-drafters --max-concurrency 8` | 627<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --spec none --max-context 32768` | 186 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve openai/gpt-oss-20b --spec none` | 145 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve openai/gpt-oss-20b --with-drafters --max-concurrency 8` | 278<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --spec none --max-context 32768` | 126 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters` | 117 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --max-concurrency 8` | 274<sup>8</sup> |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --max-context 32768` | 68.6 |

## Muse Glimmer 30B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters` | 193 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 743<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 214 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters` | 109 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 268<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 111 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7` | 137 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 489<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7 --max-context 32768` | 134 |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters` | 90.7 |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 225<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 91.5 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters` | 26.8 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 83.0<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 33.4 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash --draft-tokens 7` | 45.8 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 117<sup>8</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash --draft-tokens 7 --max-context 32768` | 45.4 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7` | 96.4 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 337<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7 --max-context 32768` | 101 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters` | 51.0 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 136<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 55.1 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters` | 93.0 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 244<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 99.7 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters` | 71.7 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 179<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 72.7 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters` | 59.2 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 151<sup>8</sup> |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 60.0 |

## Nemotron 3.5 Lightning 30B-A3B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 551 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 1,265<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-context 32768` | 559 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3` | 395 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8` | 983<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3 --max-context 32768` | 412 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none` | 82.3 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 202<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-context 32768` | 80.3 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3` | 309 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8` | 682<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3 --max-context 32768` | 330 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none` | 139 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 330<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-context 32768` | 136 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters` | 270 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 612<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 305 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters` | 168 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 329<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 172 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 146 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 288<sup>8</sup> |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-context 32768` | 150 |

## Inkling-2-Mini

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M --spec none` | 143 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M --spec none --max-concurrency 8` | 473<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M --spec none --max-context 32768` | 102 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ3_XXS --spec none` | 108 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 321<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ3_XXS --spec none --max-context 32768` | 83.3 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M --spec none` | 110 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M --spec none --max-concurrency 8` | 336<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M --spec none --max-context 32768` | 86.9 |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | One chat | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ3_XXS --spec none` | 92.6 |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | Busy server | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 286<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER](gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ3_XXS --spec none --max-context 32768` | 74.9 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ2_XXS --spec none` | 87.8 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8` | 239<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ2_XXS --spec none --max-context 32768` | 70.8 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ3_XXS --spec none` | 56.2 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 157<sup>8</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ3_XXS --spec none --max-context 32768` | 45.1 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M --spec none` | 88.6 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M --spec none --max-concurrency 8` | 252<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M --spec none --max-context 32768` | 70.3 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | One chat | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ2_XXS --spec none` | 49.8 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Busy server | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8` | 117<sup>8</sup> |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ2_XXS --spec none --max-context 32768` | 37.5 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ2_XXS --spec none` | 55.5 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Busy server | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 4` | 116<sup>4</sup> |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ2_XXS --spec none --max-context 32768` | 46.4 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M --spec none` | 24.3 |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M --spec none --max-concurrency 8` | 50.3<sup>8</sup> |
| [Quadro&nbsp;GV100](gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M --spec none --max-context 32768` | 23.0 |

## Qwen3.5-9B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters` | 173 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --max-concurrency 8` | 590<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --max-context 32768` | 166 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters` | 117 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --max-concurrency 8` | 334<sup>8</sup> |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --max-context 32768` | 119 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters` | 167 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Busy server | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 400<sup>8</sup> |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --max-context 32768` | 153 |

## Qwen3.5-4B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters` | 278 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --max-concurrency 8` | 884<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --max-context 32768` | 273 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters` | 193 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --max-concurrency 8` | 496<sup>8</sup> |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --max-context 32768` | 177 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters` | 254 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Busy server | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --max-concurrency 8` | 647<sup>8</sup> |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --max-context 32768` | 216 |

## Qwen3-8B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none` | 97.0 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 548<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none --max-context 32768` | 59.4 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none` | 104 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Busy server | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 500<sup>8</sup> |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none --max-context 32768` | 52.4 |

<sub>Measured 2026-10-19 – 2026-12-07 · NInferno 0.1.0, 0.1.0-beta.1, 0.1.0-beta.2, 0.1.0-beta.2-rc, 0f2804439, d0846d74f · [methodology](methodology.md)</sub>
