# Gemma 4 31B on the RTX 3090

[RTX 3090](../../gpus/rtx3090.md) · [Gemma 4 31B](../../models/gemma-4-31b-it.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 106 tok/s:

```bash
ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 6
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | Measured |
|---|---|---|---|---:|---:|---:|---|
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | mtp ×3 | auto (bf16) | fast | 1,060 | 79.6 | 88.4 | 2026-12-04 |
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | mtp ×5 | auto (bf16) | fast | 1,072 | 89.5 | 102 | 2026-12-04 |
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | mtp ×6 | auto (bf16) | fast | 1,071 | 89.8 | 106 | 2026-12-02 |
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | off | auto (bf16) | fast | 1,068 | 35.5 | 38.8 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,162 | 498 ×2.33 | 1,190 **×0.98** | 1,210 **×0.96** | 1,298 **×0.90** |
| Decode @24K | 39.6 | 17.7 ×2.24 | 34.9 ×1.13 | 35.0 ×1.13 | 37.1 ×1.07 |
| C=1 | 44.0 | 39.6 ×1.11 | 41.1 ×1.07 |  | 42.3 ×1.04 |
| C=1 long answers | 44.0 | 39.3 ×1.12 | 40.6 ×1.08 | 41.0 ×1.07 |  |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 44.0 | 41.3 ×1.06 |  |
| C=1 long answers (context 8192) | 44.0 | 41.2 ×1.07 | 40.3 ×1.09 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx3090.md).

## Measurement

- NVIDIA GeForce RTX 3090: driver 615.71.09, power limit 390 W.
- NInferno 0.1.0-beta.1, 0.1.0-beta.2-rc.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 6
--max-context 32768 --max-concurrency 1 --spec none
```
