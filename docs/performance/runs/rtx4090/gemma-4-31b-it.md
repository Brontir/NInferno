# Gemma 4 31B on the RTX 4090

[RTX 4090](../../gpus/rtx4090.md) · [Gemma 4 31B](../../models/gemma-4-31b-it.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 132 tok/s:

```bash
ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters
```

4 concurrent chats, 322 tok/s over all streams:

```bash
ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 4
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | Measured |
|---|---|---|---|---:|---:|---:|---:|---|
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | mtp ×10 | auto (fp8) | fast | 2,480 | 110 | 127 | – | 2026-12-02 |
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | mtp ×3 | auto (fp8) | fast | 2,481 | 113 | 122 | 319 | 2026-12-04 |
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | mtp ×5 | auto (fp8) | fast | 2,482 | 124 | 132 | 322 | 2026-12-04 |
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | off | auto (fp8) | fast | 2,479 | 43.6 | 45.9 | 150 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 2,560 | 992 ×2.58 | 2,277 ×1.12 | 2,273 ×1.13 | 2,669 **×0.96** |
| Decode @24K | 44.2 | 22.0 ×2.01 | 38.6 ×1.14 | 38.6 ×1.15 | 44.6 **×0.99** |
| C=1 | 49.5 | 44.0 ×1.13 | 45.9 ×1.08 |  | 48.8 ×1.02 |
| C=1 long answers | 49.4 | 43.8 ×1.13 | 45.2 ×1.09 | 45.8 ×1.08 |  |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 49.4 | 45.9 ×1.08 |  |
| C=1 long answers (context 8192) | 49.4 | 45.9 ×1.08 | 44.5 ×1.11 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4090.md).

## Measurement

- NVIDIA GeForce RTX 4090: driver 615.71.09, power limit 450 W.
- NInferno 0.1.0-beta.1, 0.1.0-beta.2-rc.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 10
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec none
```
