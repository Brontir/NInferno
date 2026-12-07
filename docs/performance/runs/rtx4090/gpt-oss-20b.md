# gpt-oss-20b on the RTX 4090

[RTX 4090](../../gpus/rtx4090.md) · [gpt-oss-20b](../../models/gpt-oss-20b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 277 tok/s:

```bash
ninferno-serve openai/gpt-oss-20b --with-drafters
```

8 concurrent chats, 838 tok/s over all streams:

```bash
ninferno-serve openai/gpt-oss-20b --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `openai/gpt-oss-20b` | dflash ×7 | auto (fp8) | fast | 14,668 | 207 | 277 | 643 | 838 | 2026-12-07 |
| `openai/gpt-oss-20b` | off | auto (fp8) | fast | 15,007 | 206 | 217 | 479 | 646 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 17,120 | 8,512 ×2.01 | 12,554 ×1.36 | 9,143 ×1.87 | 12,428 ×1.38 |
| Decode @24K | 253 | 105 ×2.40 | 213 ×1.19 | 204 ×1.25 | 212 ×1.19 |
| C=1 | 290 | 264 ×1.10 | 244 ×1.19 | 246 ×1.18 |  |
| C=1 long answers | 290 | 264 ×1.10 | 244 ×1.19 |  | 243 ×1.19 |
| C=4 | 576 | 539 ×1.07 | 459 ×1.26 | 383 ×1.50 |  |
| C=4 long answers | 599 | 559 ×1.07 | 480 ×1.25 |  | 343 ×1.74 |
| C=8 | 772 | 699 ×1.10 | 464 ×1.66 | 437 ×1.77 |  |
| C=8 long answers | 811 | 733 ×1.11 | 577 ×1.40 |  | 334 ×2.43 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 16,379 | 6,885 ×2.38 | 12,567 ×1.30 | 1,436 ×11.41 |
| Decode @24K | 194 | 92.7 ×2.10 | 174 ×1.12 | 144 ×1.35 |
| C=1 | 216 | 195 ×1.11 | 200 ×1.08 | 166 ×1.30 |
| C=4 | 496 | 451 ×1.10 | 460 ×1.08 | 311 ×1.60 |
| C=8 | 682 | 606 ×1.13 | 640 ×1.07 | 425 ×1.60 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation dflash ×7 · KV 16 bits

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 15,928 | 12,383 ×1.29 | 1,438 ×11.07 |
| Decode @24K | 230 | 134 ×1.71 | 72.3 ×3.18 |
| C=1 | 277 | 235 ×1.18 | 180 ×1.54 |
| C=4 | 649 | 652 **×1.00** | 428 ×1.52 |
| C=8 | 855 | 1,030 **×0.83** | 623 ×1.37 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4090.md).

## Measurement

- NVIDIA GeForce RTX 4090: driver 615.71.09, power limit 450 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 --spec dflash --draft-tokens 7
--max-context 32768 --max-concurrency 8 --spec none
```
