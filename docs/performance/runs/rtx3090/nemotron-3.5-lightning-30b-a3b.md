# Nemotron 3.5 Lightning 30B-A3B on the RTX 3090

[RTX 3090](../../gpus/rtx3090.md) · [Nemotron 3.5 Lightning 30B-A3B](../../models/nemotron-3.5-lightning-30b-a3b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 310 tok/s:

```bash
ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3
```

8 concurrent chats, 694 tok/s over all streams:

```bash
ninferno-serve unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF --quant UD-IQ3_XXS --with-drafters --spec mtp --draft-tokens 3 --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` UD-IQ3_XXS | mtp ×3 | auto (bf16) | fast | 6,238 | 328 | 310 | 549 | 694 | 2026-12-02 |
| `unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` UD-IQ3_XXS | mtp ×4 | auto (bf16) | fast | 6,154 | 287 | 285 | 547 | 677 | 2026-12-03 |
| `unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` UD-IQ3_XXS | off | auto (bf16) | fast | 6,542 | 225 | 234 | 481 | 573 | 2026-12-02 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**NVFP4** ([`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [vLLM](../../compare/engines/vllm.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 6,089 | 4,050 ×1.50 | 6,590 **×0.92** | 6,855 **×0.89** |
| Decode @24K | 225 | 78.7 ×2.85 | 220 ×1.02 | 218 ×1.03 |
| C=1 | 231 | 229 ×1.01 | 220 ×1.05 | 221 ×1.05 |
| C=4 | 490 | 475 ×1.03 | 522 **×0.94** | 435 ×1.13 |
| C=8 | 598 | 574 ×1.04 | 687 **×0.87** | 412 ×1.45 |

**NVFP4** ([`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 231 | 220 ×1.05 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 7,421 | 3,993 ×1.86 | 7,095 ×1.05 | 6,953 ×1.07 |
| Decode @24K | 219 | 77.2 ×2.84 | 196 ×1.12 | 196 ×1.12 |
| C=1 | 227 | 215 ×1.06 | 198 ×1.15 |  |
| C=1 long answers | 227 | 214 ×1.06 | 198 ×1.15 | 199 ×1.14 |
| C=4 | 485 | 453 ×1.07 | 373 ×1.30 |  |
| C=4 long answers | 486 | 452 ×1.08 | 371 ×1.31 | 274 ×1.77 |
| C=8 | 589 | 551 ×1.07 | 393 ×1.50 |  |
| C=8 long answers | 592 | 550 ×1.08 | 393 ×1.51 | 277 ×2.14 |

**NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS** ([`unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|
| C=1 (context 8192) | 227 | 195 ×1.16 |  |
| C=1 long answers (context 8192) | 226 | 198 ×1.14 | 176 ×1.28 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx3090.md).

## Measurement

- NVIDIA GeForce RTX 3090: driver 615.71.09, power limit 390 W.
- NInferno 0.1.0-beta.1.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 
--max-context 32768 --max-concurrency 1 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 
--max-context 32768 --max-concurrency 4 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 
--max-context 32768 --max-concurrency 8 --spec mtp --draft-tokens 3
--max-context 32768 --max-concurrency 8 --spec none
```
