# How to launch each model

The fastest measured command for each model on each GPU, by workload: one chat at a time, a server under many concurrent requests (superscript = requests), and decode after a 24K-token prompt. `--spec auto` (the default) is right for most cases; where a row names `--spec none` or a fixed depth, that measured faster for the workload. Generated from the measurements ([all GPUs and models](README.md), [methodology](methodology.md)).

Known limit: a DFlash drafter trained on short windows proposes worse past its window (gpt-oss-20b's DFlash drafter: 4,096 tokens). For long prompts its rows below run plain decode (`--spec none`), which measured faster on every GPU.

## Qwen3.8-27B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5` | 190 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5 --max-concurrency 8` | 593<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5` | 202 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash2 --draft-tokens 7` | 120 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 261<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash2 --draft-tokens 7` | 122 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7` | 122 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 8` | 366<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7` | 127 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters --spec dflash2 --draft-tokens 7` | 104 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8` | 241<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters --spec dflash2 --draft-tokens 7` | 112 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7` | 32.8 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 67.1<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7` | 33.4 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash2 --draft-tokens 7` | 49.0 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 115<sup>8</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash2 --draft-tokens 7` | 47.5 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7` | 94.6 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 8` | 264<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7` | 91.8 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7` | 49.9 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 104<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7` | 47.1 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7` | 87.8 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7 --max-concurrency 8` | 211<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 7` | 89.6 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters --spec dflash2 --draft-tokens 7` | 52.1 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8` | 133<sup>8</sup> |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters --spec dflash2 --draft-tokens 7` | 56.5 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 5` | 44.1 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 97.2<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash2 --draft-tokens 5` | 43.4 |

## Qwen3.6-35B-A3B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 680 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 8` | 1,412<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 633 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash --draft-tokens 7` | 399 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 812<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash --draft-tokens 7` | 383 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 398 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 4` | 843<sup>4</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 412 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 11` | 114 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --spec none --max-concurrency 8` | 247<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 11` | 115 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash --draft-tokens 7` | 180 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 366<sup>8</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash --draft-tokens 7` | 164 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 323 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --spec none --max-concurrency 8` | 631<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 312 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 193 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --spec none --max-concurrency 8` | 386<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 188 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 298 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 8` | 773<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 310 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 3` | 111 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 3 --max-concurrency 8` | 193<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 3` | 107 |

## Gemma 4 31B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 10` | 151 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 10 --max-concurrency 8` | 416<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 10` | 133 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 10` | 114 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 4` | 143<sup>4</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 10` | 97.5 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 10` | 33.0 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 10` | 30.0 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6` | 89.8 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6` | 79.8 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6` | 55.6 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6` | 49.5 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6` | 106 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6 --max-concurrency 8` | 247<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6` | 97.4 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 57.6 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 4` | 73.9<sup>4</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 43.1 |

## Gemma 4 26B-A4B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5` | 604 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5 --max-concurrency 8` | 1,530<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5` | 562 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 4` | 359 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 4 --max-concurrency 8` | 906<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 4` | 340 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5` | 321 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5 --max-concurrency 8` | 892<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5` | 302 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5` | 92.9 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5 --max-concurrency 4` | 205<sup>4</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5` | 86.1 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 5` | 127 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 5 --max-concurrency 4` | 294<sup>4</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 5` | 119 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6` | 234 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6 --max-concurrency 4` | 497<sup>4</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6` | 223 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6` | 146 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6 --max-concurrency 4` | 316<sup>4</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6` | 137 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6` | 268 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6 --max-concurrency 8` | 683<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6` | 252 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 106 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 8` | 141<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 90.6 |

## gpt-oss-20b

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 5` | 533 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 5 --max-concurrency 8` | 1,455<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none` | 430 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 7` | 299 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none --max-concurrency 8` | 654<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none` | 239 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve openai/gpt-oss-20b --with-drafters --spec dflash --draft-tokens 7` | 261 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve openai/gpt-oss-20b --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 8` | 865<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --spec none` | 197 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve openai/gpt-oss-20b --with-drafters --spec dflash --draft-tokens 7` | 70.8 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve openai/gpt-oss-20b --spec none --max-concurrency 8` | 174<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --spec none` | 56.0 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 7` | 109 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 8` | 281<sup>8</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none` | 88.4 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 5` | 234 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 5 --max-concurrency 8` | 581<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none` | 210 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve openai/gpt-oss-20b --with-drafters --spec dflash --draft-tokens 7` | 120 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve openai/gpt-oss-20b --spec none --max-concurrency 8` | 274<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --spec none` | 94.4 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve openai/gpt-oss-20b --with-drafters --spec dflash --draft-tokens 7` | 225 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve openai/gpt-oss-20b --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 8` | 627<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --spec none` | 186 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve openai/gpt-oss-20b --spec none` | 93.6 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve openai/gpt-oss-20b --spec none --max-concurrency 8` | 188<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --spec none` | 68.2 |

## Muse Glimmer 30B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7` | 193 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 8` | 668<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7` | 195 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash --draft-tokens 3` | 101 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 268<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash --draft-tokens 3` | 103 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7` | 123 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 8` | 402<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7` | 124 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7` | 34.3 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 8` | 87.8<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7` | 31.9 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash --draft-tokens 7` | 45.9 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 120<sup>8</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash --draft-tokens 7` | 44.7 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7` | 86.1 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 8` | 262<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7` | 89.4 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7` | 53.2 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 136<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7` | 57.1 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7` | 93.0 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 244<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --spec dflash --draft-tokens 7` | 99.7 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none` | 38.9 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 115<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none` | 29.9 |

## Nemotron 3.5 Lightning 30B-A3B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 488 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 8` | 1,077<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 547 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3` | 365 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 8` | 905<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3` | 394 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none` | 79.3 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 197<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none` | 76.4 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3` | 279 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 8` | 642<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3` | 304 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none` | 131 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 320<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none` | 128 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 270 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 8` | 612<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 305 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 88.7 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 134<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3` | 89.1 |

## Qwen3.5-9B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 176 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 398<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 187 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 120 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 264<sup>8</sup> |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 118 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 165 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Busy server | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 397<sup>8</sup> |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 151 |

## Qwen3.5-4B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 286 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 649<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 275 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 185 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 442<sup>8</sup> |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 173 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 254 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Busy server | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 631<sup>8</sup> |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --spec dflash --draft-tokens 7` | 220 |

## Qwen3-8B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none` | 93.2 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 500<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none` | 69.7 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none` | 92.9 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Busy server | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 386<sup>8</sup> |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none` | 42.1 |
