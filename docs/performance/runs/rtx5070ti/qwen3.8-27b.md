# Qwen3.8-27B on the RTX 5070 Ti

[RTX 5070 Ti](../../gpus/rtx5070ti.md) · [Qwen3.8-27B](../../models/qwen3.8-27b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 139 tok/s:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --spec mtp --draft-tokens 3
```

4 concurrent chats, 273 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --spec mtp --draft-tokens 3 --max-concurrency 4
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | dflash2 ×7 | auto (bf16) | exact | 500 | 116 | 115 | – | – | 2026-12-07 |
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | dflash2 ×7 | auto (int8) | fast | 2,063 | 119 | 130 | – | – | 2026-12-07 |
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | mtp ×3 | auto (int8) | exact | – | – | – | – | 204 | 2026-12-07 |
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | mtp ×3 | auto (int8/k8v4) | fast | 2,054 | 141 | 139 | 273 | – | 2026-12-07 |
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | mtp ×4 | auto (bf16) | exact | 500 | 115 | 99.9 | – | – | 2026-12-07 |
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | mtp ×4 | auto (int8) | fast | 2,068 | 119 | 114 | – | – | 2026-12-07 |
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | off | auto (int8) | fast | 2,078 | 64.3 | 66.5 | 213 | 268 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,140 | 1,821 ×1.18 | 1,661 ×1.29 | 1,818 ×1.18 | 2,174 **×0.98** |
| Decode @24K | 54.6 | 51.1 ×1.07 | 49.4 ×1.11 | 51.0 ×1.07 | 52.5 ×1.04 |
| C=1 | 59.9 | 55.6 ×1.08 | 53.1 ×1.13 |  | 59.4 ×1.01 |
| C=1 long answers | 59.8 | 54.8 ×1.09 |  | 55.4 ×1.08 |  |
| C=4 | 213 | 160 ×1.33 |  |  | 210 ×1.01 |
| C=4 long answers | 211 | 159 ×1.33 |  | 122 ×1.74 |  |
| C=8 | 294 |  |  |  | 264 ×1.11 |

**Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp** ([`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,129 | 1,736 ×1.23 |  |
| Decode @24K | 138 | 107 ×1.29 |  |
| C=1 | 142 | 102 ×1.39 |  |
| C=4 | 332 | 255 ×1.30 | 325 ×1.02 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,886 | 1,789 ×1.05 | 1,705 ×1.11 | 1,781 ×1.06 |
| Decode @24K | 77.0 | 66.0 ×1.17 | 60.8 ×1.27 | 64.5 ×1.19 |
| C=1 | 88.3 | 73.6 ×1.20 | 66.6 ×1.33 |  |
| C=1 long answers | 88.1 | 73.5 ×1.20 |  | 71.6 ×1.23 |
| C=4 | 270 | 175 ×1.54 | 99.8 ×2.71 |  |
| C=4 long answers | 269 | 175 ×1.54 |  | 121 ×2.22 |
| C=8 | 321 | 213 ×1.51 | 108 ×2.97 |  |
| C=8 long answers | 319 | 213 ×1.50 |  | 128 ×2.50 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 2,047 | 502 ×4.08 | 2,056 **×1.00** | 1,762 ×1.16 | 1,666 ×1.23 | 1,783 ×1.15 |
| Decode @24K | 59.0 | 42.0 ×1.40 | 59.0 **×1.00** | 53.3 ×1.11 | 51.2 ×1.15 | 53.9 ×1.09 |
| C=1 | 65.2 | 44.5 ×1.47 | 65.2 **×1.00** | 57.8 ×1.13 | 55.2 ×1.18 |  |
| C=1 long answers | 65.1 | 44.3 ×1.47 | 65.1 ×1.00 | 58.3 ×1.12 |  | 58.5 ×1.11 |
| C=4 | 225 | 160 ×1.41 | 226 **×1.00** | 154 ×1.46 | 91.5 ×2.46 |  |
| C=4 long answers | 225 | 158 ×1.42 | 224 ×1.00 | 159 ×1.41 |  | 99.1 ×2.26 |
| C=8 | 302 | 245 ×1.23 | 303 **×1.00** |  |  |  |
| C=8 long answers | 300 | 241 ×1.24 | 301 **×1.00** |  |  |  |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=8 (context 2048) | 289 | 216 ×1.34 | 100 ×2.89 |
| C=8 long answers (context 2048) | 287 | 183 ×1.57 |  |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,127 | 1,801 ×1.18 | 1,722 ×1.24 | 1,795 ×1.18 |
| Decode @24K | 62.8 | 52.2 ×1.20 | 53.9 ×1.16 | 51.5 ×1.22 |
| C=1 | 66.2 | 58.7 ×1.13 | 55.8 ×1.19 |  |
| C=1 long answers | 66.0 | 58.6 ×1.13 |  | 58.2 ×1.13 |
| C=4 | 236 | 160 ×1.47 | 92.6 ×2.54 |  |
| C=4 long answers | 234 | 159 ×1.47 |  | 98.2 ×2.39 |
| C=8 | 305 | 182 ×1.67 | 100 ×3.04 |  |
| C=8 long answers | 303 | 182 ×1.66 |  | 115 ×2.62 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,037 | 1,806 ×1.13 | 1,735 ×1.17 | 1,804 ×1.13 |
| Decode @24K | 64.4 | 51.6 ×1.25 | 54.3 ×1.19 | 51.3 ×1.26 |
| C=1 | 66.1 | 58.6 ×1.13 | 55.6 ×1.19 |  |
| C=1 long answers | 66.0 | 58.5 ×1.13 |  | 58.2 ×1.13 |
| C=4 | 235 | 160 ×1.47 | 94.1 ×2.50 |  |
| C=4 long answers | 234 | 159 ×1.47 |  | 98.3 ×2.38 |
| C=8 | 305 | 214 ×1.43 | 99.8 ×3.06 |  |
| C=8 long answers | 302 | 213 ×1.41 |  | 106 ×2.84 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 145 | 106 ×1.36 | 87.5 ×1.65 |
| C=8 (context 2048) | 445 | 299 ×1.49 |  |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,047 | 501 ×4.09 | 2,054 **×1.00** | 1,689 ×1.21 |
| Decode @24K | 146 | 112 ×1.30 | 146 **×1.00** | 109 ×1.34 |
| C=1 | 145 | 107 ×1.35 | 145 **×1.00** | 105 ×1.38 |
| C=4 | 325 | 179 ×1.81 | 324 ×1.00 | 263 ×1.23 |
| C=8 | 468 | 240 ×1.95 | 466 ×1.00 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx5070ti.md).

## Quality

What each `--activations` mode gives: its speed (the fastest setting measured in it), perplexity (lower is better) on `ninferno-ppl-1m-v1/quick`, and how far it moves the next-token distribution from `exact`: mean KL divergence and the share of positions with the same top token.

| Weights | Mode | One stream tok/s | Prefill tok/s | Perplexity | KL from exact | Same top token | Measured |
|---|---|---:|---:|---:|---:|---:|---|
| UD-IQ3_XXS | exact | 115 | 500 | 4.4192 | reference |  | 2026-10-20 |
| UD-IQ3_XXS | fast = int8 | 139 | 2,078 | 4.4188 | 0.00198 | 98.38 % | 2026-10-20 |

**fast = int8**: on these weights `fast` already runs 8-bit activations, so `int8` takes the same kernels and gives the same numbers.


## Measurement

- NVIDIA GeForce RTX 5070 Ti: driver 615.71.09, power limit 300 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --activations exact
--max-context 32768 --max-concurrency 1 --activations exact --spec dflash2 --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec dflash2 --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 --activations exact --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 8 --spec none
```
