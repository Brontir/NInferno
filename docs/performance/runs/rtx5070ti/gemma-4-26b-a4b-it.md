# Gemma 4 26B-A4B on the RTX 5070 Ti

[RTX 5070 Ti](../../gpus/rtx5070ti.md) · [Gemma 4 26B-A4B](../../models/gemma-4-26b-a4b-it.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 408 tok/s:

```bash
ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3
```

8 concurrent chats, 934 tok/s over all streams:

```bash
ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-IQ3_XXS --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-IQ3_XXS | mtp ×3 | auto (fp8) | fast | 7,846 | 384 | 408 | 734 | 934 | 2026-12-04 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-IQ3_XXS | mtp ×4 | auto (fp8) | fast | 7,869 | 332 | 359 | 685 | 899 | 2026-12-02 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-IQ3_XXS | off | auto (fp8) | fast | 7,865 | 230 | 247 | 562 | 646 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|
| Prefill 24K | 9,224 | 5,352 ×1.72 | 8,388 ×1.10 |
| Decode @24K | 233 | 109 ×2.13 | 207 ×1.12 |
| C=1 | 275 |  | 239 ×1.15 |
| C=1 long answers | 274 | 124 ×2.21 |  |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| C=1 (context 8192) | 249 | 188 ×1.33 | 173 ×1.44 |  |
| C=1 long answers (context 8192) | 249 | 187 ×1.33 |  | 139 ×1.80 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,536 | 3,859 ×1.95 | 6,489 ×1.16 | 6,282 ×1.20 |
| Decode @24K | 215 | 66.2 ×3.25 | 154 ×1.40 | 152 ×1.42 |
| C=1 | 250 | 199 ×1.25 | 189 ×1.32 |  |
| C=1 long answers | 249 | 198 ×1.26 | 187 ×1.33 | 184 ×1.35 |
| C=4 | 570 | 411 ×1.39 | 439 ×1.30 |  |
| C=4 long answers | 571 | 409 ×1.40 | 442 ×1.29 | 209 ×2.74 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · prefill batch 512

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) |
|---|---:|---:|
| C=8 | 669 | 541 ×1.24 |
| C=8 long answers | 675 | 547 ×1.23 |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 7,643 | 6,538 ×1.17 | 6,241 ×1.22 |
| Decode @24K | 231 | 142 ×1.63 | 138 ×1.67 |
| C=1 | 249 | 181 ×1.38 |  |
| C=1 long answers | 248 | 179 ×1.39 | 175 ×1.42 |
| C=4 | 580 | 430 ×1.35 |  |
| C=4 long answers | 580 | 431 ×1.35 | 199 ×2.92 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx5070ti.md).

## Measurement

- NVIDIA GeForce RTX 5070 Ti: driver 615.71.09, power limit 300 W.
- NInferno 0.1.0-beta.1, 0.1.0-beta.2-rc.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 4
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 4
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec mtp --draft-tokens 4
--max-context 32768 --max-concurrency 8 --spec none
```
