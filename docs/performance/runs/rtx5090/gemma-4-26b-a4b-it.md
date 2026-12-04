# Gemma 4 26B-A4B on the RTX 5090

[RTX 5090](../../gpus/rtx5090.md) · [Gemma 4 26B-A4B](../../models/gemma-4-26b-a4b-it.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 600 tok/s:

```bash
ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3
```

8 concurrent chats, 1,540 tok/s over all streams:

```bash
ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 5 --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | mtp ×3 | auto (fp8) | fast | 18,233 | 567 | 600 | 1,180 | 1,483 | 2026-12-04 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | mtp ×5 | auto (fp8) | fast | 18,136 | 560 | 595 | 1,152 | 1,540 | 2026-12-02 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | off | auto (fp8) | fast | 18,336 | 323 | 342 | 804 | 1,088 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|---:|
| Prefill 24K | 31,287 | 14,825 ×2.11 | 23,199 ×1.35 |
| Decode @24K | 321 | 66.0 ×4.87 | 199 ×1.62 |
| C=1 | 359 | 197 ×1.83 | 228 ×1.57 |
| C=4 | 843 | 446 ×1.89 | 655 ×1.29 |
| C=8 | 1,111 | 533 ×2.08 | 980 ×1.13 |

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 360 | 234 ×1.53 |

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| Prefill 24K | 31,198 | 20,332 ×1.53 |
| Decode @24K | 514 | 332 ×1.55 |
| C=1 | 572 | 390 ×1.47 |
| C=4 | 1,203 | 1,160 ×1.04 |
| C=8 | 1,601 | 1,748 **×0.92** |

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 19,313 | 14,446 ×1.34 | 6,160 ×3.14 | 12,950 ×1.49 | 17,840 ×1.08 |
| Decode @24K | 397 | 239 ×1.66 | 221 ×1.80 | 232 ×1.71 | 326 ×1.22 |
| C=1 | 458 | 277 ×1.65 |  |  | 372 ×1.23 |
| C=1 long answers | 456 | 275 ×1.66 |  | 266 ×1.71 |  |
| C=4 | 1,014 | 611 ×1.66 |  |  | 833 ×1.22 |
| C=4 long answers | 1,026 | 605 ×1.70 |  | 280 ×3.66 |  |
| C=8 | 1,290 | 747 ×1.73 |  |  | 1,033 ×1.25 |
| C=8 long answers | 1,321 | 662 ×1.99 |  | 299 ×4.42 |  |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 16,192 | 12,938 ×1.25 | 5,973 ×2.71 | 12,039 ×1.34 |
| Decode @24K | 364 | 225 ×1.62 | 210 ×1.74 | 222 ×1.64 |
| C=1 | 414 | 258 ×1.60 | 236 ×1.76 |  |
| C=1 long answers | 414 | 257 ×1.61 |  | 255 ×1.62 |
| C=4 | 913 | 615 ×1.49 |  |  |
| C=4 long answers | 919 | 614 ×1.50 |  | 241 ×3.81 |
| C=8 | 1,149 | 676 ×1.70 |  |  |
| C=8 long answers | 1,150 | 667 ×1.72 |  | 235 ×4.89 |

**gemma-4-26B-A4B-it-UD-Q4_K_XL** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 18,019 | 8,731 ×2.06 | 13,640 ×1.32 | 6,092 ×2.96 | 12,859 ×1.40 |
| Decode @24K | 308 | 73.5 ×4.20 | 205 ×1.51 | 194 ×1.59 | 202 ×1.52 |
| C=1 | 343 | 288 ×1.19 | 233 ×1.47 | 218 ×1.58 |  |
| C=1 long answers | 343 | 286 ×1.20 | 234 ×1.47 |  | 230 ×1.49 |
| C=4 | 833 | 604 ×1.38 | 545 ×1.53 | 387 ×2.15 |  |
| C=4 long answers | 839 | 599 ×1.40 | 550 ×1.53 |  | 284 ×2.95 |
| C=8 | 1,112 | 739 ×1.51 | 589 ×1.89 |  |  |
| C=8 long answers | 1,128 | 732 ×1.54 | 613 ×1.84 |  | 298 ×3.78 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx5090.md).

## Measurement

- NVIDIA GeForce RTX 5090: driver 615.71.09, power limit 575 W.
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
