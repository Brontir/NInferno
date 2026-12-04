# Gemma 4 31B on the RTX 5090

[RTX 5090](../../gpus/rtx5090.md) · [Gemma 4 31B](../../models/gemma-4-31b-it.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 223 tok/s:

```bash
ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters
```

8 concurrent chats, 670 tok/s over all streams:

```bash
ninferno-serve unsloth/gemma-4-31B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | mtp ×10 | auto (fp8) | fast | 3,110 | 182 | 202 | 490 | 623 | 2026-12-02 |
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | mtp ×3 | auto (fp8) | fast | 3,117 | 192 | 202 | 515 | – | 2026-12-04 |
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | mtp ×5 | auto (fp8) | fast | 3,128 | 203 | 223 | 516 | 670 | 2026-12-04 |
| `unsloth/gemma-4-31B-it-GGUF` UD-Q4_K_XL | off | auto (fp8) | fast | 3,113 | 73.2 | 77.1 | 246 | 370 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**NVFP4** ([`RedHatAI/gemma-4-31B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|---:|
| Prefill 24K | 5,073 | 1,858 ×2.73 | 5,919 **×0.86** |
| Decode @24K | 66.0 | 28.1 ×2.35 | 55.8 ×1.18 |
| C=1 | 72.5 | 64.9 ×1.12 | 67.9 ×1.07 |

**NVFP4** ([`RedHatAI/gemma-4-31B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 72.4 | 68.0 ×1.07 |
| C=4 (context 2048) | 192 | 263 **×0.73** |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 83.6 | 75.4 ×1.11 |  |
| C=1 long answers (context 8192) | 83.5 | 75.2 ×1.11 | 71.7 ×1.16 |

**gemma-4-31B_q4_0-it** ([`google/gemma-4-31B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 3,533 | 1,293 ×2.73 | 2,926 ×1.21 | 2,977 ×1.19 | 3,617 **×0.98** |
| Decode @24K | 75.0 | 30.0 ×2.50 | 64.3 ×1.17 | 63.8 ×1.18 | 74.5 ×1.01 |
| C=1 | 83.6 | 75.8 ×1.10 | 75.0 ×1.12 |  | 82.3 ×1.02 |
| C=1 long answers | 83.5 | 75.4 ×1.11 | 75.0 ×1.11 | 74.2 ×1.12 |  |
| C=4 | 293 | 236 ×1.24 | 233 ×1.26 |  | 293 **×1.00** |
| C=4 long answers | 292 | 231 ×1.26 | 234 ×1.25 | 187 ×1.56 |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx5090.md).

## Measurement

- NVIDIA GeForce RTX 5090: driver 615.71.09, power limit 575 W.
- NInferno 0.1.0-beta.1, 0.1.0-beta.2-rc.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 10
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 10
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec mtp --draft-tokens 10
--max-context 32768 --max-concurrency 8 --spec none
```
