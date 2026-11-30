# gpt-oss-20b on the RTX 5090

[RTX 5090](../../gpus/rtx5090.md) · [gpt-oss-20b](../../models/gpt-oss-20b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 533 tok/s:

```bash
ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 5
```

8 concurrent chats, 1,455 tok/s over all streams:

```bash
ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 5 --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `ggml-org/gpt-oss-20b-GGUF` | dflash ×5 | auto | fast | 21,893 | 400 | 533 | 1,102 | 1,455 | 2026-11-08 |
| `ggml-org/gpt-oss-20b-GGUF` | off | auto | fast | 22,671 | 430 | 458 | 897 | 1,191 | 2026-11-08 |
| `openai/gpt-oss-20b` | dflash ×7 | auto | fast | 19,274 | 298 | 409 | 952 | 1,281 | 2026-10-20 |
| `openai/gpt-oss-20b` | off | auto | fast | 20,164 | 317 | 329 | 710 | 979 | 2026-10-20 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 25,349 | 10,883 ×2.33 | 19,656 ×1.29 | 11,254 ×2.25 | 19,178 ×1.32 |
| Decode @24K | 401 | 128 ×3.13 | 315 ×1.27 | 297 ×1.35 | 312 ×1.29 |
| C=1 | 454 | 395 ×1.15 | 360 ×1.26 | 346 ×1.31 |  |
| C=1 long answers | 453 | 394 ×1.15 | 363 ×1.25 |  | 353 ×1.29 |
| C=4 | 948 | 828 ×1.14 | 669 ×1.42 | 525 ×1.80 |  |
| C=4 long answers | 980 | 848 ×1.16 | 692 ×1.42 |  | 423 ×2.32 |
| C=8 | 1,281 | 1,072 ×1.19 | 843 ×1.52 | 602 ×2.13 |  |
| C=8 long answers | 1,347 | 1,104 ×1.22 | 787 ×1.71 |  | 432 ×3.12 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 24,697 | 10,450 ×2.36 | 20,092 ×1.23 | 28,078 **×0.88** |
| Decode @24K | 316 | 119 ×2.66 | 267 ×1.18 | 205 ×1.54 |
| C=1 | 347 | 317 ×1.10 | 286 ×1.21 | 265 ×1.31 |
| C=4 | 816 | 724 ×1.13 | 687 ×1.19 | 606 ×1.35 |
| C=8 | 1,129 | 964 ×1.17 | 991 ×1.14 | 809 ×1.40 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 23,889 | 19,657 ×1.22 | 27,384 **×0.87** |
| Decode @24K | 373 | 178 ×2.09 | 93.7 ×3.98 |
| C=1 | 465 | 342 ×1.36 | 326 ×1.42 |
| C=4 | 1,061 | 1,083 **×0.98** | 823 ×1.29 |
| C=8 | 1,353 | 1,562 **×0.87** | 1,062 ×1.27 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx5090.md).

## Measurement

- NVIDIA GeForce RTX 5090: driver 595.84, CUDA 13.2, power limit 575 W.
- NVIDIA GeForce RTX 5090: driver 615.71.09, power limit 575 W.
- NInferno 0.1.0.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 1 --spec none 
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec dflash --draft-tokens 5 
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 4 --spec none 
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec dflash --draft-tokens 5 
--max-context 32768 --max-concurrency 8 --spec none
--max-context 32768 --max-concurrency 8 --spec none 
```
