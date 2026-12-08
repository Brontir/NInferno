# gpt-oss-20b on the RTX 3090

[RTX 3090](../../gpus/rtx3090.md) · [gpt-oss-20b](../../models/gpt-oss-20b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 238 tok/s:

```bash
ninferno-serve ggml-org/gpt-oss-20b-GGUF --spec none
```

8 concurrent chats, 560 tok/s over all streams:

```bash
ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 5 --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `ggml-org/gpt-oss-20b-GGUF` | dflash ×5 | auto (bf16) | fast | 7,056 | 197 | 235 | 432 | 560 | 2026-12-07 |
| `ggml-org/gpt-oss-20b-GGUF` | dflash ×7 | auto (bf16) | fast | 7,139 | 184 | 222 | – | – | 2026-12-07 |
| `ggml-org/gpt-oss-20b-GGUF` | off | auto (bf16) | fast | 7,298 | 214 | 238 | 435 | 503 | 2026-12-07 |
| `openai/gpt-oss-20b` | dflash ×7 | auto (bf16) | fast | 6,734 | 167 | 204 | 402 | – | 2026-12-07 |
| `openai/gpt-oss-20b` | off | auto (bf16) | fast | 6,901 | 168 | 182 | 383 | 470 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 7,799 | 3,963 ×1.97 | 6,818 ×1.14 | 5,606 ×1.39 | 6,844 ×1.14 |
| Decode @24K | 210 | 78.4 ×2.68 | 180 ×1.17 | 179 ×1.17 | 181 ×1.16 |
| C=1 | 235 | 201 ×1.17 | 202 ×1.16 | 208 ×1.13 |  |
| C=1 long answers | 235 | 201 ×1.17 | 204 ×1.15 |  | 202 ×1.17 |
| C=4 | 451 | 378 ×1.19 | 380 ×1.19 | 300 ×1.50 |  |
| C=4 long answers | 463 | 394 ×1.17 | 387 ×1.20 |  | 358 ×1.29 |
| C=8 | 547 | 483 ×1.13 | 381 ×1.44 | 327 ×1.67 |  |
| C=8 long answers | 580 | 510 ×1.14 | 402 ×1.44 |  | 396 ×1.46 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,480 | 3,713 ×2.01 | 5,884 ×1.27 | 661 ×11.32 |
| Decode @24K | 167 | 71.4 ×2.33 | 150 ×1.11 | 110 ×1.52 |
| C=1 | 181 | 161 ×1.12 | 174 ×1.04 | 125 ×1.45 |
| C=4 | 397 | 339 ×1.17 | 400 **×0.99** | 278 ×1.43 |
| C=8 | 492 | 441 ×1.12 | 560 **×0.88** | 381 ×1.29 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 7,347 | 5,733 ×1.28 | 659 ×11.15 |
| Decode @24K | 180 | 108 ×1.67 | 55.8 ×3.23 |
| C=1 | 208 | 215 **×0.97** | 158 ×1.32 |
| C=4 | 434 | 571 **×0.76** | 397 ×1.09 |
| C=8 | 543 | 831 **×0.65** | 509 ×1.07 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx3090.md).

## Measurement

- NVIDIA GeForce RTX 3090: driver 615.71.09, power limit 390 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec dflash --draft-tokens 5
--max-context 32768 --max-concurrency 1 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 1 --spec none 
--max-context 32768 --max-concurrency 4 --spec dflash --draft-tokens 5 
--max-context 32768 --max-concurrency 4 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 4 --spec none 
--max-context 32768 --max-concurrency 8 --spec dflash --draft-tokens 5 
--max-context 32768 --max-concurrency 8 --spec none
--max-context 32768 --max-concurrency 8 --spec none 
```
