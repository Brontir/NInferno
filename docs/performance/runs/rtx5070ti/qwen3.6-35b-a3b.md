# Qwen3.6-35B-A3B on the RTX 5070 Ti

[RTX 5070 Ti](../../gpus/rtx5070ti.md) · [Qwen3.6-35B-A3B](../../models/qwen3.6-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 450 tok/s:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters
```

8 concurrent chats, 942 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-IQ3_XXS | dflash ×3 | auto (bf16/int8) | exact | 3,592 | 357 | 386 | – | 533 | 2026-12-07 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-IQ3_XXS | dflash ×3 | auto (int8) | fast | 9,677 | 411 | 450 | 834 | 942 | 2026-12-08 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-IQ3_XXS | dflash ×7 | auto (bf16) | exact | 3,593 | 366 | 389 | – | – | 2026-12-07 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-IQ3_XXS | dflash ×7 | auto (int8) | fast | 9,618 | 404 | 413 | 663 | 621 | 2026-12-07 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-IQ3_XXS | off | auto (int8) | exact | – | – | – | – | 718 | 2026-12-07 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-IQ3_XXS | off | auto (int8) | fast | 9,808 | 263 | 280 | 710 | 819 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 9,331 | 7,756 ×1.20 | 5,731 ×1.63 | 7,705 ×1.21 |
| Decode @24K | 251 | 185 ×1.36 | 177 ×1.42 | 182 ×1.38 |
| C=1 | 290 | 206 ×1.41 | 197 ×1.47 |  |
| C=1 long answers | 289 | 204 ×1.42 |  | 199 ×1.45 |
| C=4 | 679 | 472 ×1.44 | 238 ×2.85 |  |
| C=4 long answers | 688 | 475 ×1.45 |  | 262 ×2.62 |
| C=8 | 781 | 595 ×1.31 | 254 ×3.07 |  |
| C=8 long answers | 800 | 515 ×1.55 |  | 271 ×2.95 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 8,770 | 3,420 ×2.56 | 8,776 **×1.00** | 7,230 ×1.21 | 5,505 ×1.59 | 7,148 ×1.23 |
| Decode @24K | 229 | 206 ×1.11 | 229 **×1.00** | 163 ×1.41 | 165 ×1.38 | 159 ×1.44 |
| C=1 | 257 | 224 ×1.15 | 260 **×0.99** | 178 ×1.44 |  |  |
| C=1 long answers | 259 | 222 ×1.17 | 259 **×1.00** | 177 ×1.46 |  | 172 ×1.50 |
| C=4 | 630 | 533 ×1.18 | 630 ×1.00 | 428 ×1.47 |  |  |
| C=4 long answers | 636 | 539 ×1.18 | 637 **×1.00** | 425 ×1.50 |  | 207 ×3.08 |
| C=8 | 746 | 670 ×1.11 | 748 **×1.00** | 463 ×1.61 |  |  |
| C=8 long answers | 777 | 692 ×1.12 | 776 ×1.00 | 465 ×1.67 |  | 200 ×3.88 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 9,351 | 7,339 ×1.27 | 5,671 ×1.65 | 7,214 ×1.30 |
| Decode @24K | 247 | 151 ×1.64 | 163 ×1.52 | 147 ×1.68 |
| C=1 | 264 | 175 ×1.51 |  |  |
| C=1 long answers | 263 | 174 ×1.51 |  | 169 ×1.56 |
| C=4 | 654 | 426 ×1.53 |  |  |
| C=4 long answers | 662 | 430 ×1.54 |  | 211 ×3.14 |
| C=8 | 746 | 459 ×1.63 |  |  |
| C=8 long answers | 778 | 529 ×1.47 |  | 219 ×3.55 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 8,466 | 7,381 ×1.15 | 5,742 ×1.47 | 7,263 ×1.17 |
| Decode @24K | 254 | 150 ×1.70 | 165 ×1.55 | 147 ×1.73 |
| C=1 | 263 | 175 ×1.50 |  |  |
| C=1 long answers | 262 | 176 ×1.49 |  | 171 ×1.53 |
| C=4 | 653 | 417 ×1.57 |  |  |
| C=4 long answers | 662 | 429 ×1.54 |  | 214 ×3.10 |
| C=8 | 749 | 462 ×1.62 |  |  |
| C=8 long answers | 774 | 465 ×1.66 |  | 225 ×3.44 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 8,711 | 3,390 ×2.57 | 8,717 **×1.00** | 6,561 ×1.33 |
| Decode @24K | 401 | 356 ×1.13 | 402 **×1.00** | 258 ×1.56 |
| C=1 | 434 | 374 ×1.16 | 434 **×1.00** | 270 ×1.60 |
| C=4 | 751 | 393 ×1.91 | 751 **×1.00** | 492 ×1.53 |
| C=8 | 912 | 479 ×1.90 | 908 ×1.00 |  |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 433 | 269 ×1.61 |
| C=8 (context 2048) | 871 | 519 ×1.68 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 912 | 561 ×1.63 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx5070ti.md).

## Quality

What each `--activations` mode gives: its speed (the fastest setting measured in it), perplexity (lower is better) on `ninferno-ppl-1m-v1/quick`, and how far it moves the next-token distribution from `exact`: mean KL divergence and the share of positions with the same top token.

| Weights | Mode | One stream tok/s | Prefill tok/s | Perplexity | KL from exact | Same top token | Measured |
|---|---|---:|---:|---:|---:|---:|---|
| UD-IQ3_XXS | exact | 389 | 3,593 | 4.4973 | reference |  | 2026-10-20 |
| UD-IQ3_XXS | fast = int8 | 450 | 9,808 | 4.4966 | 0.00611 | 97.09 % | 2026-10-20 |

**fast = int8**: on these weights `fast` already runs 8-bit activations, so `int8` takes the same kernels and gives the same numbers.


## Measurement

- NVIDIA GeForce RTX 5070 Ti: driver 615.71.09, power limit 300 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --activations exact
--max-context 32768 --max-concurrency 1 --activations exact --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec dflash --draft-tokens 7 
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --activations exact
--max-context 32768 --max-concurrency 8 --activations exact --spec none
--max-context 32768 --max-concurrency 8 --spec dflash --draft-tokens 7 
--max-context 32768 --max-concurrency 8 --spec none
```
