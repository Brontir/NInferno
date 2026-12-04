# Gemma 4 26B-A4B on the RTX 4090

[RTX 4090](../../gpus/rtx4090.md) · [Gemma 4 26B-A4B](../../models/gemma-4-26b-a4b-it.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 376 tok/s:

```bash
ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3
```

8 concurrent chats, 1,069 tok/s over all streams:

```bash
ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5 --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | mtp ×3 | auto (fp8) | fast | 13,595 | 373 | 376 | 785 | 1,010 | 2026-12-04 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | mtp ×5 | auto (fp8) | fast | 13,598 | 375 | 374 | 793 | 1,069 | 2026-12-02 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | off | auto (fp8) | fast | 13,606 | 200 | 213 | 491 | 661 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|---:|
| Prefill 24K | 11,454 | 7,773 ×1.47 | 10,037 ×1.14 |
| Decode @24K | 197 | 60.7 ×3.25 | 148 ×1.34 |
| C=1 | 225 | 198 ×1.13 | 192 ×1.17 |
| C=4 | 558 | 434 ×1.29 | 501 ×1.11 |
| C=8 | 739 | 546 ×1.35 | 721 ×1.03 |

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 225 | 192 ×1.17 |

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| Prefill 24K | 11,439 | 9,169 ×1.25 |
| Decode @24K | 361 | 237 ×1.52 |
| C=1 | 413 | 302 ×1.37 |
| C=4 | 892 | 831 ×1.07 |
| C=8 | 1,132 | 1,180 **×0.96** |

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 13,965 | 11,223 ×1.24 | 5,132 ×2.72 | 10,369 ×1.35 | 13,351 ×1.05 |
| Decode @24K | 249 | 165 ×1.51 | 167 ×1.49 | 164 ×1.52 | 232 ×1.07 |
| C=1 | 296 | 201 ×1.47 |  |  | 263 ×1.13 |
| C=1 long answers | 295 | 200 ×1.47 |  | 200 ×1.48 |  |
| C=4 | 646 | 433 ×1.49 |  |  | 594 ×1.09 |
| C=4 long answers | 655 | 436 ×1.50 |  | 265 ×2.47 |  |
| C=8 | 821 | 444 ×1.85 |  |  | 720 ×1.14 |
| C=8 long answers | 843 | 451 ×1.87 |  | 285 ×2.96 |  |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 12,209 | 10,365 ×1.18 | 5,009 ×2.44 | 9,727 ×1.26 |
| Decode @24K | 228 | 155 ×1.47 | 158 ×1.44 | 155 ×1.47 |
| C=1 | 265 | 187 ×1.42 |  |  |
| C=1 long answers | 264 | 187 ×1.41 |  | 186 ×1.42 |
| C=4 | 652 | 431 ×1.51 | 336 ×1.94 |  |
| C=4 long answers | 651 | 432 ×1.51 |  | 224 ×2.90 |
| C=8 | 831 | 532 ×1.56 |  |  |
| C=8 long answers | 835 | 453 ×1.84 |  | 242 ×3.45 |

**gemma-4-26B-A4B-it-UD-Q4_K_XL** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 213 | 162 ×1.31 |  |
| C=1 long answers (context 8192) | 213 | 162 ×1.31 | 147 ×1.45 |

**gemma-4-26B-A4B-it-UD-Q4_K_XL** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 13,113 | 7,002 ×1.87 | 10,778 ×1.22 | 10,212 ×1.28 |
| Decode @24K | 188 | 60.0 ×3.13 | 137 ×1.37 | 137 ×1.37 |
| C=1 | 213 | 189 ×1.12 | 162 ×1.31 |  |
| C=1 long answers | 213 | 188 ×1.13 | 162 ×1.31 | 161 ×1.32 |
| C=4 | 507 | 409 ×1.24 | 375 ×1.35 |  |
| C=4 long answers | 510 | 407 ×1.25 | 379 ×1.35 | 248 ×2.06 |
| C=8 | 679 | 510 ×1.33 | 354 ×1.92 |  |
| C=8 long answers | 689 | 509 ×1.35 | 401 ×1.72 | 233 ×2.96 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4090.md).

## Measurement

- NVIDIA GeForce RTX 4090: driver 615.71.09, power limit 450 W.
- NInferno 0.1.0-beta.1, 0.1.0-beta.2-rc.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 5
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 5
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec mtp --draft-tokens 5
--max-context 32768 --max-concurrency 8 --spec none
```
