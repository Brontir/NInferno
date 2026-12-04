# Gemma 4 26B-A4B on the RTX 3090

[RTX 3090](../../gpus/rtx3090.md) · [Gemma 4 26B-A4B](../../models/gemma-4-26b-a4b-it.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 301 tok/s:

```bash
ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3
```

8 concurrent chats, 672 tok/s over all streams:

```bash
ninferno-serve unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_XL --with-drafters --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | mtp ×3 | auto (bf16) | fast | 5,498 | 274 | 301 | 554 | 672 | 2026-12-04 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | mtp ×6 | auto (bf16) | fast | 5,498 | 253 | 270 | 532 | – | 2026-12-02 |
| `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | off | auto (bf16) | fast | 5,509 | 163 | 181 | 386 | 480 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,896 | 3,607 ×1.36 | 4,699 ×1.04 |
| Decode @24K | 165 | 45.3 ×3.64 | 120 ×1.37 |
| C=1 | 182 | 160 ×1.14 | 162 ×1.12 |
| C=4 | 418 | 342 ×1.23 | 450 **×0.93** |
| C=8 | 560 | 418 ×1.34 | 628 **×0.89** |

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 182 | 163 ×1.12 |

**NVFP4** ([`RedHatAI/gemma-4-26B-A4B-it-NVFP4`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4)) · speculation mtp ×3 · KV 16 bits

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| Prefill 24K | 4,909 | 4,307 ×1.14 |
| Decode @24K | 285 | 210 ×1.36 |
| C=1 | 312 | 263 ×1.18 |
| C=4 | 648 | 703 **×0.92** |
| C=8 | 801 | 978 **×0.82** |

**gemma-4-26B_q4_0-it** ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) | [ninfer-all](../../compare/engines/ninfer-all.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 6,328 | 5,846 ×1.08 | 3,738 ×1.69 | 5,634 ×1.12 | 6,629 **×0.95** |
| Decode @24K | 209 | 131 ×1.60 | 142 ×1.47 | 129 ×1.62 | 181 ×1.16 |
| C=1 | 240 | 154 ×1.55 |  |  | 211 ×1.14 |
| C=1 long answers | 239 | 154 ×1.55 |  | 151 ×1.58 |  |
| C=4 | 527 | 379 ×1.39 |  |  | 430 ×1.22 |
| C=4 long answers | 534 | 378 ×1.41 |  | 255 ×2.09 |  |
| C=8 | 672 | 448 ×1.50 |  |  | 478 ×1.41 |
| C=8 long answers | 686 | 384 ×1.78 |  | 267 ×2.57 |  |

**gemma-4-26B-A4B-it-UD-IQ3_XXS** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 5,536 | 5,325 ×1.04 | 3,591 ×1.54 | 5,103 ×1.08 |
| Decode @24K | 184 | 124 ×1.49 | 131 ×1.41 | 122 ×1.51 |
| C=1 | 206 | 144 ×1.43 |  |  |
| C=1 long answers | 206 | 145 ×1.42 |  | 141 ×1.46 |
| C=4 | 445 | 363 ×1.22 |  |  |
| C=4 long answers | 447 | 361 ×1.24 |  | 222 ×2.01 |
| C=8 | 553 | 429 ×1.29 |  |  |
| C=8 long answers | 559 | 428 ×1.31 |  | 209 ×2.67 |

**gemma-4-26B-A4B-it-UD-Q4_K_XL** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| C=1 (context 8192) | 182 | 128 ×1.42 | 140 ×1.30 |  |
| C=1 long answers (context 8192) | 182 | 128 ×1.42 |  | 117 ×1.56 |

**gemma-4-26B-A4B-it-UD-Q4_K_XL** ([`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,193 | 3,308 ×1.87 | 5,487 ×1.13 | 5,441 ×1.14 |
| Decode @24K | 164 | 45.0 ×3.64 | 111 ×1.48 | 111 ×1.48 |
| C=1 | 182 | 154 ×1.18 | 125 ×1.46 |  |
| C=1 long answers | 182 | 152 ×1.19 | 128 ×1.42 | 126 ×1.44 |
| C=4 | 406 | 314 ×1.29 | 328 ×1.24 |  |
| C=4 long answers | 409 | 313 ×1.31 | 331 ×1.24 | 244 ×1.68 |
| C=8 | 508 | 385 ×1.32 | 343 ×1.48 |  |
| C=8 long answers | 513 | 383 ×1.34 | 401 ×1.28 | 244 ×2.10 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx3090.md).

## Measurement

- NVIDIA GeForce RTX 3090: driver 615.71.09, power limit 390 W.
- NInferno 0.1.0-beta.1, 0.1.0-beta.2-rc.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 6
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 6
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec none
```
