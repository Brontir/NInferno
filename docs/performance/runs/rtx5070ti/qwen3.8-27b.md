# Qwen3.8-27B on the RTX 5070 Ti

[RTX 5070 Ti](../../gpus/rtx5070ti.md) · [Qwen3.8-27B](../../models/qwen3.8-27b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 120 tok/s:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --with-drafters --spec dflash2 --draft-tokens 7
```

8 concurrent chats, 261 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ3_XXS --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | dflash2 ×7 | auto | exact | 517 | 109 | 106 | – | – | 2026-10-21 |
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | dflash2 ×7 | auto | fast | 2,051 | 122 | 120 | – | – | 2026-10-19 |
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | mtp ×3 | auto | exact | – | – | – | – | 191 | 2026-10-21 |
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | mtp ×3 | auto | fast | – | – | – | 248 | – | 2026-10-19 |
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | off | auto | fast | 2,070 | 61.1 | 64.0 | 196 | 261 | 2026-10-19 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,047 | 1,762 ×1.16 | 1,666 ×1.23 | 1,783 ×1.15 |
| Decode @24K | 59.0 | 53.3 ×1.11 | 51.2 ×1.15 | 53.9 ×1.09 |
| C=1 | 65.2 | 57.8 ×1.13 | 55.2 ×1.18 |  |
| C=1 long answers |  | 58.3 |  | 58.5 |
| C=4 | 225 | 154 ×1.46 | 91.5 ×2.46 |  |
| C=4 long answers |  | 159 |  | 99.1 |

**Qwen3.8-27B-UD-IQ3_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| Prefill 24K | 2,047 | 1,689 ×1.21 |
| Decode @24K | 146 | 109 ×1.34 |
| C=1 | 145 | 105 ×1.38 |
| C=4 | 325 | 263 ×1.23 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx5070ti.md).

## Quality

What each `--activations` mode gives: its speed (the fastest setting measured in it), perplexity (lower is better) on `ninferno-ppl-1m-v1/quick`, and how far it moves the next-token distribution from `exact`: mean KL divergence and the share of positions with the same top token.

| Weights | Mode | One stream tok/s | Prefill tok/s | Perplexity | KL from exact | Same top token | Measured |
|---|---|---:|---:|---:|---:|---:|---|
| UD-IQ3_XXS | exact | 106 | 517 | 4.4192 | reference |  | 2026-10-20 |
| UD-IQ3_XXS | fast = int8 | 120 | 2,070 | 4.4188 | 0.00198 | 98.38 % | 2026-10-20 |

**fast = int8**: on these weights `fast` already runs 8-bit activations, so `int8` takes the same kernels and gives the same numbers.


## Measurement

- NVIDIA GeForce RTX 5070 Ti: driver 615.71.09, power limit 300 W.
- NInferno 0.1.0.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --activations exact
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 --activations exact
--max-context 32768 --max-concurrency 8 --spec none
```
