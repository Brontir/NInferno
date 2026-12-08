# Qwen3-8B on the RTX 4070 Ti

[RTX 4070 Ti](../../gpus/rtx4070ti.md) · [Qwen3-8B](../../models/qwen3-8b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 97.4 tok/s:

```bash
ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none
```

8 concurrent chats, 548 tok/s over all streams:

```bash
ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen3-8B-GGUF` Q4_K_M | off | auto (bf16/fp8) | fast | 3,643 | 59.4 | 97.4 | 348 | 548 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,975 | 1,849 ×2.15 |  | 3,519 ×1.13 |
| Decode @24K | 55.7 | 21.2 ×2.62 |  | 55.3 ×1.01 |
| C=1 | 90.8 | 87.7 ×1.04 |  | 89.1 ×1.02 |
| C=4 | 335 | 299 ×1.12 | 329 ×1.02 | 342 **×0.98** |
| C=8 | 537 | 438 ×1.23 | 535 ×1.01 | 551 **×0.97** |

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 90.8 | 85.2 ×1.07 | 89.1 ×1.02 |
| C=1 (context 2048) | 90.8 | 85.4 ×1.06 | 89.0 ×1.02 |

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 8 bits

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 3,992 | 3,556 ×1.12 | 3,471 ×1.15 |
| Decode @24K | 68.4 | 66.2 ×1.03 | 67.5 ×1.01 |
| C=1 | 90.9 | 85.5 ×1.06 | 88.5 ×1.03 |
| C=4 | 337 | 335 ×1.01 | 342 **×0.99** |
| C=8 | 546 | 550 **×0.99** | 556 **×0.98** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|
| C=1 (context 8192) | 48.0 | 48.6 **×0.99** |
| C=1 (context 2048) | 48.1 | 48.6 **×0.99** |
| C=4 (context 2048) | 185 | 193 **×0.96** |
| C=8 (context 2048) | 299 | 315 **×0.95** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|
| C=4 | 185 | 174 ×1.06 | 193 **×0.96** |
| C=8 | 300 | 266 ×1.12 | 316 **×0.95** |

**FP8** ([`Qwen/Qwen3-8B-FP8`](https://huggingface.co/Qwen/Qwen3-8B-FP8)) · speculation off · KV 8 bits

| Measurement | NInferno | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|
| C=4 | 186 | 193 **×0.96** |
| C=8 | 302 | 318 **×0.95** |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,865 | 1,514 ×2.55 | 3,744 ×1.03 | 3,390 ×1.14 | 3,725 ×1.04 |
| Decode @24K | 56.4 | 20.9 ×2.69 | 49.3 ×1.14 | 46.8 ×1.20 | 55.0 ×1.03 |
| C=1 | 92.8 | 82.6 ×1.12 | 87.5 ×1.06 | 85.2 ×1.09 |  |
| C=1 long answers | 92.8 | 82.2 ×1.13 | 88.1 ×1.05 |  | 89.1 ×1.04 |
| C=4 | 337 | 278 ×1.21 | 304 ×1.11 | 263 ×1.28 |  |
| C=4 long answers | 337 | 274 ×1.23 | 303 ×1.11 |  | 189 ×1.79 |
| C=8 | 520 | 411 ×1.27 |  |  |  |
| C=8 long answers | 518 | 403 ×1.28 |  |  |  |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=8 (context 2048) | 521 | 369 ×1.41 | 351 ×1.48 |
| C=8 long answers (context 2048) | 517 | 366 ×1.41 |  |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 3,885 | 3,871 ×1.00 | 3,682 ×1.06 | 3,806 ×1.02 |
| Decode @24K | 69.5 | 58.2 ×1.19 | 65.2 ×1.07 | 60.0 ×1.16 |
| C=1 | 92.9 | 88.2 ×1.05 | 86.6 ×1.07 |  |
| C=1 long answers | 92.9 | 87.9 ×1.06 |  | 87.7 ×1.06 |
| C=4 | 340 | 298 ×1.14 | 261 ×1.31 |  |
| C=4 long answers | 340 | 296 ×1.15 |  | 187 ×1.82 |
| C=8 | 531 | 355 ×1.49 | 339 ×1.56 |  |
| C=8 long answers | 529 | 357 ×1.48 |  | 209 ×2.53 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4070ti.md).

## Measurement

- NVIDIA GeForce RTX 4070 Ti: driver 615.71.09, power limit 285 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 --spec none
```
