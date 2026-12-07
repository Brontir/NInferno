# Qwen3.6-35B-A3B on the RTX 3060

[RTX 3060](../../gpus/rtx3060.md) · [Qwen3.6-35B-A3B](../../models/qwen3.6-35b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 144 tok/s:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ2_XXS --with-drafters
```

8 concurrent chats, 280 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-IQ2_XXS --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---|
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-IQ2_XXS | dflash ×7 | auto (int8) | fast | 2,426 | 135 | 144 | – | 2026-12-07 |
| `unsloth/Qwen3.6-35B-A3B-GGUF` UD-IQ2_XXS | off | auto (int8) | fast | – | – | – | 280 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 2,714 | 949 ×2.86 | 2,721 **×1.00** | 2,457 ×1.10 |
| Decode @24K | 99.8 | 79.3 ×1.26 | 99.7 ×1.00 | 80.3 ×1.24 |
| C=1 | 113 | 100 ×1.13 | 113 ×1.00 | 89.2 ×1.27 |
| C=1 long answers | 113 | 99.4 ×1.13 | 113 **×1.00** | 89.8 ×1.26 |
| C=4 | 237 | 203 ×1.16 | 237 **×1.00** | 200 ×1.18 |
| C=4 long answers | 241 | 206 ×1.17 | 240 ×1.00 | 201 ×1.20 |
| C=8 | 274 | 247 ×1.11 | 275 **×1.00** |  |
| C=8 long answers | 283 | 255 ×1.11 | 284 **×1.00** |  |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=1 (context 8192) | 113 | 89.6 ×1.26 |
| C=1 long answers (context 8192) | 112 | 89.5 ×1.26 |
| C=8 (context 2048) | 274 | 208 ×1.32 |
| C=8 long answers (context 2048) | 283 | 238 ×1.19 |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,866 | 2,483 ×1.15 | 2,432 ×1.18 |
| Decode @24K | 106 | 70.5 ×1.51 | 68.4 ×1.55 |
| C=1 | 114 | 89.2 ×1.28 |  |
| C=1 long answers | 114 | 89.0 ×1.28 | 86.5 ×1.32 |
| C=4 | 236 | 199 ×1.18 |  |
| C=4 long answers | 239 | 198 ×1.20 | 148 ×1.61 |
| C=8 | 274 | 205 ×1.33 |  |
| C=8 long answers | 282 | 206 ×1.37 |  |

**Qwen3.6-35B-A3B-UD-IQ2_XXS** ([`unsloth/Qwen3.6-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 2,283 | 2,491 **×0.92** | 2,470 **×0.92** |
| Decode @24K | 112 | 68.6 ×1.63 | 67.8 ×1.65 |
| C=1 | 115 | 88.6 ×1.30 |  |
| C=1 long answers | 115 | 89.0 ×1.29 | 88.1 ×1.30 |
| C=4 | 237 | 200 ×1.19 |  |
| C=4 long answers | 240 | 199 ×1.21 | 153 ×1.57 |
| C=8 | 276 | 205 ×1.35 |  |
| C=8 long answers | 284 | 234 ×1.21 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx3060.md).

## Measurement

- NVIDIA GeForce RTX 3060: driver 615.71.09, power limit 170 W.
- NInferno 0f2804439.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1
--max-context 32768 --max-concurrency 8
```
