# Nemotron 3.5 Lightning 30B-A3B on the RTX 5090

[RTX 5090](../../gpus/rtx5090.md) · [Nemotron 3.5 Lightning 30B-A3B](../../models/nemotron-3.5-lightning-30b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 553 tok/s:

```bash
ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3
```

8 concurrent chats, 1,281 tok/s over all streams:

```bash
ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-Q4_K_XL --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` UD-Q4_K_XL | mtp ×3 | auto (bf16) | fast | 18,612 | 562 | 553 | 995 | 1,281 | 2026-12-08 |
| `unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` UD-Q4_K_XL | off | auto (bf16) | fast | 19,491 | 402 | 423 | 881 | 1,027 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**NVFP4** ([`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 15,616 | 10,548 ×1.48 | 21,187 **×0.74** | 21,696 **×0.72** |
| Decode @24K | 439 | 129 ×3.41 | 363 ×1.21 | 372 ×1.18 |
| C=1 | 463 | 452 ×1.02 | 357 ×1.29 | 377 ×1.23 |
| C=4 | 1,021 | 966 ×1.06 | 846 ×1.21 | 797 ×1.28 |
| C=8 | 1,288 | 1,198 ×1.07 | 1,151 ×1.12 | 1,133 ×1.14 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|
| Prefill 24K | 19,431 | 18,111 ×1.07 | 17,459 ×1.11 |
| Decode @24K | 416 | 333 ×1.25 | 329 ×1.26 |
| C=1 | 437 | 339 ×1.29 |  |
| C=1 long answers | 436 | 331 ×1.32 | 338 ×1.29 |
| C=4 | 975 | 666 ×1.46 |  |
| C=4 long answers | 976 | 673 ×1.45 | 281 ×3.47 |
| C=8 | 1,164 | 738 ×1.58 |  |
| C=8 long answers | 1,171 | 742 ×1.58 | 268 ×4.37 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 18,750 | 8,153 ×2.30 | 17,442 ×1.08 | 17,254 ×1.09 |
| Decode @24K | 388 | 121 ×3.20 | 313 ×1.24 | 311 ×1.25 |
| C=1 | 406 | 372 ×1.09 | 320 ×1.27 |  |
| C=1 long answers | 405 | 370 ×1.09 | 317 ×1.28 | 316 ×1.28 |
| C=4 | 864 | 787 ×1.10 | 609 ×1.42 |  |
| C=4 long answers | 864 | 785 ×1.10 | 613 ×1.41 | 344 ×2.51 |
| C=8 | 1,016 | 956 ×1.06 | 721 ×1.41 |  |
| C=8 long answers | 1,021 | 955 ×1.07 | 657 ×1.55 | 348 ×2.94 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 406 | 314 ×1.29 |  |
| C=1 long answers (context 8192) | 404 | 319 ×1.27 | 282 ×1.43 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx5090.md).

## Measurement

- NVIDIA GeForce RTX 5090: driver 615.71.09, power limit 575 W.
- NInferno 0.1.0-beta.3.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 8 --spec none
```
