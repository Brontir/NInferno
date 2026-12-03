# How to launch each model

The fastest measured command for each model on each GPU, by workload: one chat at a time, a server under many concurrent requests (superscript = requests), and decode after a long prompt (its prompt set, about 20-23 thousand tokens). A command without `--spec` runs `--spec auto`, as measured; `--spec none` or a fixed depth measured fastest of the settings tried there. Generated from the measurements ([all GPUs and models](README.md)).

After a long prompt, gpt-oss-20b decoded fastest without speculation on every GPU measured: start with `--spec none` for long prompts.

## Qwen3.8-27B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters` | 190 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5 --max-concurrency 8` | 593<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 202 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters` | 120 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 261<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 122 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters` | 122 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 366<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 127 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters` | 104 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8` | 241<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters --max-context 32768` | 112 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters` | 32.8 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 67.1<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 33.4 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters` | 49.0 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 115<sup>8</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 47.5 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters` | 94.6 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 264<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 91.8 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters` | 49.9 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 104<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 47.1 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters` | 87.8 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 211<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 89.6 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters` | 52.1 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8` | 133<sup>8</sup> |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters --max-context 32768` | 56.5 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters` | 44.1 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 97.2<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 43.4 |

## Qwen3.6-35B-A3B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters` | 680 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 8` | 1,412<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-context 32768` | 633 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters` | 399 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 812<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 383 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters` | 398 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-concurrency 4` | 843<sup>4</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-context 32768` | 412 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters` | 114 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --spec none --max-concurrency 8` | 247<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-context 32768` | 115 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters` | 180 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 366<sup>8</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 164 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters` | 323 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --spec none --max-concurrency 8` | 631<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-context 32768` | 312 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters` | 193 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --spec none --max-concurrency 8` | 386<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-context 32768` | 188 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters` | 298 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-concurrency 8` | 773<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-context 32768` | 310 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters` | 111 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-concurrency 8` | 193<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-context 32768` | 107 |

## Gemma 4 31B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 151 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 416<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 133 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 114 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 4` | 143<sup>4</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 97.5 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 33.0 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 30.0 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 89.8 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 79.8 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 55.6 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 49.5 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 106 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 247<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 97.4 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 57.6 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 4` | 73.9<sup>4</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 43.1 |

## Gemma 4 26B-A4B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 604 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5 --max-concurrency 8` | 1,530<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 562 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters` | 359 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8` | 906<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 340 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 321 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 892<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 302 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 92.9 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 4` | 205<sup>4</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 86.1 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters` | 127 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 4` | 294<sup>4</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 119 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 234 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 4` | 497<sup>4</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 223 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 146 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 4` | 316<sup>4</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 137 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 268 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 683<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 252 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters` | 106 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 141<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 90.6 |

## gpt-oss-20b

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters` | 533 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 5 --max-concurrency 8` | 1,455<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none --max-context 32768` | 430 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters` | 299 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none --max-concurrency 8` | 654<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none --max-context 32768` | 239 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve openai/gpt-oss-20b --with-drafters` | 261 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve openai/gpt-oss-20b --with-drafters --max-concurrency 8` | 865<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --spec none --max-context 32768` | 197 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve openai/gpt-oss-20b --with-drafters` | 70.8 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve openai/gpt-oss-20b --spec none --max-concurrency 8` | 174<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --spec none --max-context 32768` | 56.0 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters` | 109 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 8` | 281<sup>8</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none --max-context 32768` | 88.4 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters` | 234 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 5 --max-concurrency 8` | 581<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none --max-context 32768` | 210 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve openai/gpt-oss-20b --with-drafters` | 120 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve openai/gpt-oss-20b --spec none --max-concurrency 8` | 274<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --spec none --max-context 32768` | 94.4 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve openai/gpt-oss-20b --with-drafters` | 225 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve openai/gpt-oss-20b --with-drafters --max-concurrency 8` | 627<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --spec none --max-context 32768` | 186 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve openai/gpt-oss-20b --spec none` | 93.6 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve openai/gpt-oss-20b --spec none --max-concurrency 8` | 188<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve openai/gpt-oss-20b --spec none --max-context 32768` | 68.2 |

## Muse Glimmer 30B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters` | 193 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 668<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 195 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters` | 101 |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 268<sup>8</sup> |
| [RTX&nbsp;5070&nbsp;Ti](gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 103 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters` | 123 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 402<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 124 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters` | 34.3 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 87.8<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 31.9 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters` | 45.9 |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 120<sup>8</sup> |
| [RTX&nbsp;4060&nbsp;Ti](gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 44.7 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters` | 86.1 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 262<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 89.4 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters` | 53.2 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 136<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 57.1 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters` | 93.0 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 244<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 99.7 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none` | 38.9 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 115<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/Muse-Glimmer-30B-GGUF --quant UD-Q4_K_XL --spec none --max-context 32768` | 29.9 |

## Nemotron 3.5 Lightning 30B-A3B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters` | 488 |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 1,077<sup>8</sup> |
| [RTX&nbsp;5090](gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 547 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters` | 365 |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8` | 905<sup>8</sup> |
| [RTX&nbsp;4090](gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 394 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none` | 79.3 |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 197<sup>8</sup> |
| [L4](gpus/l4.md "L4 24 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-context 32768` | 76.4 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters` | 279 |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8` | 642<sup>8</sup> |
| [RTX&nbsp;3090](gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-context 32768` | 304 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none` | 131 |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8` | 320<sup>8</sup> |
| [A10](gpus/a10.md "A10 24 GB (GA102, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --spec none --max-context 32768` | 128 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters` | 270 |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8` | 612<sup>8</sup> |
| [A100](gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 305 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | One chat | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters` | 88.7 |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Busy server | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --spec none --max-concurrency 8` | 134<sup>8</sup> |
| [Tesla&nbsp;V100](gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") | Long prompt (24K) | `ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --max-context 32768` | 89.1 |

## Qwen3.5-9B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters` | 176 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 398<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --max-context 32768` | 187 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters` | 120 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 264<sup>8</sup> |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --max-context 32768` | 118 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters` | 165 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Busy server | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 397<sup>8</sup> |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-9B-GGUF --quant Q4_K_M --with-drafters --max-context 32768` | 151 |

## Qwen3.5-4B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters` | 286 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 649<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --max-context 32768` | 275 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | One chat | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters` | 185 |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Busy server | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 442<sup>8</sup> |
| [RTX&nbsp;3060](gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --max-context 32768` | 173 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters` | 254 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Busy server | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 631<sup>8</sup> |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve unsloth/Qwen3.5-4B-GGUF --quant Q4_K_M --with-drafters --max-context 32768` | 220 |

## Qwen3-8B

| GPU | Workload | Command | tok/s |
|---|---|---|---:|
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | One chat | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none` | 93.2 |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Busy server | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 500<sup>8</sup> |
| [RTX&nbsp;4070&nbsp;Ti](gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") | Long prompt (24K) | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none --max-context 32768` | 69.7 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | One chat | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none` | 92.9 |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Busy server | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none --max-concurrency 8` | 386<sup>8</sup> |
| [RTX&nbsp;2080&nbsp;Ti](gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") | Long prompt (24K) | `ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none --max-context 32768` | 42.1 |

<sub>Measured 2026-10-19 – 2026-11-08 · NInferno 0.1.0 · [methodology](methodology.md)</sub>
