# Qwen3.8-27B on the RTX 4070 Ti

[RTX 4070 Ti](../../gpus/rtx4070ti.md) · [Qwen3.8-27B](../../models/qwen3.8-27b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 115 tok/s:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters --spec dflash2 --draft-tokens 7
```

4 concurrent chats, 244 tok/s over all streams:

```bash
ninferno-serve unsloth/Qwen3.8-27B-GGUF --quant UD-IQ2_XXS --with-drafters --max-concurrency 4
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ2_XXS | dflash2 ×7 | auto (int8/k8v4) | fast | 1,680 | 118 | 115 | 244 | – | 2026-12-04 |
| `unsloth/Qwen3.8-27B-GGUF` UD-IQ2_XXS | off | auto (int8/k8v4) | fast | 1,695 | 55.3 | 59.1 | 193 | 240 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [NInferno int8](../../compare/engines/ninferno-int8.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 24K | 1,658 | 540 ×3.07 | 1,662 **×1.00** | 1,473 ×1.13 | 1,357 ×1.22 | 1,468 ×1.13 |
| Decode @24K | 48.7 | 33.4 ×1.46 | 48.7 ×1.00 | 40.4 ×1.21 | 37.8 ×1.29 | 44.7 ×1.09 |
| C=1 | 56.9 | 36.7 ×1.55 | 56.9 ×1.00 | 49.6 ×1.15 | 47.0 ×1.21 |  |
| C=1 long answers | 56.8 | 36.6 ×1.55 | 56.8 ×1.00 | 50.2 ×1.13 |  | 51.2 ×1.11 |
| C=4 | 189 | 132 ×1.44 | 189 ×1.00 | 136 ×1.39 | 84.3 ×2.25 |  |
| C=4 long answers | 189 | 130 ×1.45 | 189 ×1.00 | 134 ×1.41 |  | 109 ×1.73 |
| C=8 | 252 | 202 ×1.25 | 252 ×1.00 |  |  |  |
| C=8 long answers | 251 | 198 ×1.27 | 251 ×1.00 |  |  |  |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=8 (context 2048) | 229 | 148 ×1.55 | 94.3 ×2.43 |
| C=8 long answers (context 2048) | 227 | 171 ×1.33 |  |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,716 | 1,486 ×1.15 | 1,385 ×1.24 | 1,476 ×1.16 |
| Decode @24K | 53.3 | 45.4 ×1.17 | 47.4 ×1.12 | 45.0 ×1.18 |
| C=1 | 58.0 | 51.5 ×1.13 | 50.6 ×1.14 |  |
| C=1 long answers | 57.9 | 51.5 ×1.12 |  | 51.1 ×1.13 |
| C=4 | 202 | 138 ×1.47 |  |  |
| C=4 long answers | 202 | 137 ×1.47 |  |  |
| C=8 | 254 | 171 ×1.48 |  |  |
| C=8 long answers | 253 | 172 ×1.47 |  | 114 ×2.21 |

**Qwen3.8-27B-UD-IQ2_XXS** ([`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)) · speculation off · KV 4 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,492 | 1,495 **×1.00** | 1,399 ×1.07 | 1,485 ×1.00 |
| Decode @24K | 55.4 | 45.0 ×1.23 | 47.7 ×1.16 | 44.7 ×1.24 |
| C=1 | 57.9 | 51.3 ×1.13 | 50.5 ×1.15 |  |
| C=1 long answers | 57.8 | 51.2 ×1.13 |  | 51.1 ×1.13 |
| C=4 | 204 | 137 ×1.49 | 84.9 ×2.41 |  |
| C=4 long answers | 204 | 137 ×1.48 |  | 108 ×1.89 |
| C=8 | 253 | 173 ×1.47 | 94.2 ×2.69 |  |
| C=8 long answers | 253 | 131 ×1.93 |  | 114 ×2.21 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4070ti.md).

## Measurement

- NVIDIA GeForce RTX 4070 Ti: driver 615.71.09, power limit 285 W.
- NInferno 0.1.0-beta.2-rc.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec dflash2 --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 --spec none
```
