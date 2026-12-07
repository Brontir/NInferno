# Qwen3.6-35B-A3B on the RTX 4090

[RTX 4090](../../gpus/rtx4090.md) · [Qwen3.6-35B-A3B](../../models/qwen3.6-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 444 tok/s:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 1,154 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-Q4_K_M | dflash ×3 | auto (bf16/int8) | exact | 6,805 | 363 | 382 | – | 759 | 2026-12-07 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-Q4_K_M | dflash ×3 | auto (int8) | fast | 17,510 | 423 | 440 | 905 | 1,154 | 2026-12-07 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-Q4_K_M | dflash ×7 | auto (bf16) | exact | 6,777 | 399 | 401 | – | – | 2026-12-07 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-Q4_K_M | dflash ×7 | auto (int8) | fast | 17,514 | 417 | 444 | 851 | 1,082 | 2026-12-07 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-Q4_K_M | off | auto (int8) | exact | – | – | – | – | 742 | 2026-12-07 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-Q4_K_M | off | auto (int8) | fast | 18,016 | 251 | 275 | 656 | 852 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 14,906 | 11,719 ×1.27 | 7,553 ×1.97 | 11,520 ×1.29 |
| Decode @24K | 276 | 192 ×1.44 | 181 ×1.52 | 190 ×1.45 |
| C=1 | 321 | 215 ×1.49 | 201 ×1.59 |  |
| C=1 long answers | 320 | 211 ×1.52 |  | 210 ×1.53 |
| C=4 | 786 | 469 ×1.67 |  |  |
| C=4 long answers | 794 | 466 ×1.70 |  | 274 ×2.90 |
| C=8 | 1,003 | 476 ×2.11 | 245 ×4.09 |  |
| C=8 long answers | 1,025 | 570 ×1.80 |  | 270 ×3.80 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 14,148 | 11,270 ×1.26 | 7,369 ×1.92 | 11,052 ×1.28 |
| Decode @24K | 246 | 175 ×1.41 | 171 ×1.44 | 174 ×1.41 |
| C=1 | 282 | 192 ×1.47 |  |  |
| C=1 long answers | 281 | 189 ×1.49 |  | 191 ×1.47 |
| C=4 | 694 | 432 ×1.61 |  |  |
| C=4 long answers | 702 | 435 ×1.61 |  | 238 ×2.95 |
| C=8 | 899 | 448 ×2.01 |  |  |
| C=8 long answers | 917 | 533 ×1.72 |  | 252 ×3.64 |

**Qwen3.6-35B-A3B-UD-IQ3_XXS** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| Prefill 24K | 13,981 | 9,599 ×1.46 | 4,221 ×3.31 |
| Decode @24K | 453 | 272 ×1.67 | 203 ×2.24 |
| C=1 | 486 | 274 ×1.78 |  |
| C=4 | 973 | 491 ×1.98 |  |
| C=8 | 1,269 | 531 ×2.39 |  |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 15,752 | 6,614 ×2.38 | 15,788 **×1.00** | 12,124 ×1.30 | 7,421 ×2.12 | 11,694 ×1.35 |
| Decode @24K | 227 | 204 ×1.11 | 227 **×1.00** | 170 ×1.34 | 159 ×1.43 | 167 ×1.36 |
| C=1 | 258 | 219 ×1.17 | 258 **×1.00** | 184 ×1.40 |  |  |
| C=1 long answers | 258 | 219 ×1.18 | 257 ×1.00 | 185 ×1.39 |  | 182 ×1.42 |
| C=4 | 585 | 530 ×1.10 | 584 ×1.00 | 386 ×1.52 |  |  |
| C=4 long answers | 593 | 536 ×1.11 | 593 **×1.00** | 393 ×1.51 |  | 226 ×2.63 |
| C=8 | 817 | 712 ×1.15 | 816 ×1.00 | 400 ×2.04 |  |  |
| C=8 long answers | 847 | 731 ×1.16 | 847 ×1.00 | 408 ×2.07 |  | 224 ×3.78 |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 15,542 | 6,591 ×2.36 | 15,585 **×1.00** | 10,242 ×1.52 |
| Decode @24K | 402 | 378 ×1.07 | 403 **×1.00** | 262 ×1.54 |
| C=1 | 446 | 388 ×1.15 | 447 **×1.00** | 269 ×1.66 |
| C=4 | 866 | 583 ×1.48 | 864 ×1.00 | 488 ×1.77 |
| C=8 | 1,137 | 729 ×1.56 | 1,142 **×1.00** |  |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 445 | 271 ×1.65 |
| C=8 (context 2048) | 1,100 | 576 ×1.91 |

**Qwen3.6-35B-A3B-UD-Q4_K_M** ([`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)) · speculation mtp ×3 · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 1,139 | 522 ×2.18 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4090.md).

## Quality

What each `--activations` mode gives: its speed (the fastest setting measured in it), perplexity (lower is better) on `ninferno-ppl-1m-v1/quick`, and how far it moves the next-token distribution from `exact`: mean KL divergence and the share of positions with the same top token.

| Weights | Mode | One stream tok/s | Prefill tok/s | Perplexity | KL from exact | Same top token | Measured |
|---|---|---:|---:|---:|---:|---:|---|
| UD-Q4_K_M | exact | 401 | 6,805 | 4.3359 | reference |  | 2026-10-20 |
| UD-Q4_K_M | fast = int8 | 444 | 18,016 | 4.3371 | 0.00503 | 97.28 % | 2026-10-20 |

**fast = int8**: on these weights `fast` already runs 8-bit activations, so `int8` takes the same kernels and gives the same numbers.


## Measurement

- NVIDIA GeForce RTX 4090: driver 615.71.09, power limit 450 W.
- NInferno 0.1.0-beta.2-rc, 0.1.0-beta.3.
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
--max-context 32768 --max-concurrency 8 --spec none
```
