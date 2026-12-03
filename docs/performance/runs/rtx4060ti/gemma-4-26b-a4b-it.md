# Gemma 4 26B-A4B on the RTX 4060 Ti 16 GB

[RTX 4060 Ti 16 GB](../../gpus/rtx4060ti.md) · [Gemma 4 26B-A4B](../../models/gemma-4-26b-a4b-it.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 139 tok/s:

```bash
ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters
```

4 concurrent chats, 315 tok/s over all streams:

```bash
ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 4
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-IQ3_XXS | mtp ×3 | auto (fp8) | fast | – | – | – | 315 | – | 2026-12-03 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-IQ3_XXS | mtp ×5 | auto (fp8) | fast | 3,714 | 132 | 139 | 299 | – | 2026-12-03 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-IQ3_XXS | off | auto (fp8) | fast | 3,714 | 85.3 | 92.9 | 216 | 260 | 2026-12-02 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 4,012 | 3,287 ×1.22 | 2,898 ×1.38 | 3,472 ×1.16 |
| Decode @24K | 84.1 | 66.9 ×1.26 | 59.1 ×1.42 | 82.7 ×1.02 |
| C=1 | 102 | 88.0 ×1.16 |  | 95.1 ×1.07 |
| C=1 long answers | 101 | 88.1 ×1.15 | 74.7 ×1.36 |  |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 92.3 | 81.0 ×1.14 |  |
| C=1 long answers (context 8192) | 92.1 | 80.8 ×1.14 | 73.5 ×1.25 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,515 | 2,057 ×1.71 | 3,149 ×1.12 | 3,092 ×1.14 |
| Decode @24K | 77.5 | 43.1 ×1.80 | 62.6 ×1.24 | 62.3 ×1.24 |
| C=1 | 92.3 | 83.5 ×1.11 | 81.1 ×1.14 |  |
| C=1 long answers | 92.1 | 83.2 ×1.11 | 80.8 ×1.14 | 80.2 ×1.15 |
| C=4 | 221 | 196 ×1.13 | 195 ×1.13 |  |
| C=4 long answers | 221 | 195 ×1.13 | 196 ×1.13 | 146 ×1.52 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 273 | 215 ×1.27 |
| C=8 long answers | 275 | 250 ×1.10 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4060ti.md).

## Measurement

- NVIDIA GeForce RTX 4060 Ti: driver 615.71.09, power limit 165 W.
- NInferno 0.1.0-beta.1.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none 
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 5
--max-context 32768 --max-concurrency 4 --spec none 
--max-context 32768 --max-concurrency 8 --spec none 
```
