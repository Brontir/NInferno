# Nemotron 3.5 Lightning 30B-A3B on the RTX 4090

[RTX 4090](../../gpus/rtx4090.md) · [Nemotron 3.5 Lightning 30B-A3B](../../models/nemotron-3.5-lightning-30b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 395 tok/s:

```bash
ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3
```

8 concurrent chats, 978 tok/s over all streams:

```bash
ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` UD-IQ3_XXS | mtp ×3 | auto (bf16) | fast | 14,894 | 413 | 395 | 764 | 978 | 2026-12-07 |
| `unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` UD-IQ3_XXS | off | auto (bf16) | fast | 15,881 | 281 | 291 | 631 | 779 | 2026-12-07 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**NVFP4** ([`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 11,463 | 8,050 ×1.42 | 14,965 **×0.77** | 17,007 **×0.67** |
| Decode @24K | 281 | 104 ×2.70 | 252 ×1.12 | 250 ×1.12 |
| C=1 | 288 | 280 ×1.03 | 253 ×1.14 | 252 ×1.14 |
| C=4 | 628 | 608 ×1.03 | 587 ×1.07 | 438 ×1.43 |
| C=8 | 784 | 749 ×1.05 | 775 ×1.01 | 444 ×1.77 |

**NVFP4** ([`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 287 | 253 ×1.14 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 15,832 | 7,364 ×2.15 | 13,739 ×1.15 | 13,196 ×1.20 |
| Decode @24K | 261 | 101 ×2.58 | 222 ×1.18 | 222 ×1.18 |
| C=1 | 270 | 263 ×1.03 | 226 ×1.19 |  |
| C=1 long answers | 269 | 262 ×1.03 | 225 ×1.20 | 227 ×1.19 |
| C=4 | 610 | 590 ×1.03 | 442 ×1.38 |  |
| C=4 long answers | 611 | 590 ×1.04 | 440 ×1.39 | 249 ×2.46 |
| C=8 | 758 | 731 ×1.04 | 475 ×1.59 |  |
| C=8 long answers | 762 | 733 ×1.04 | 477 ×1.60 | 264 ×2.89 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 271 | 225 ×1.20 |  |
| C=1 long answers (context 8192) | 271 | 226 ×1.20 | 190 ×1.42 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4090.md).

## Measurement

- NVIDIA GeForce RTX 4090: driver 615.71.09, power limit 450 W.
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
