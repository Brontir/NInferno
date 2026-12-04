# Qwen3-8B on the RTX 2080 Ti

[RTX 2080 Ti](../../gpus/rtx2080ti.md) · [Qwen3-8B](../../models/qwen3-8b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 104 tok/s:

```bash
ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none
```

8 concurrent chats, 500 tok/s over all streams:

```bash
ninferno-serve Qwen/Qwen3-8B-GGUF --quant Q4_K_M --spec none --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen3-8B-GGUF` Q4_K_M | off | auto (bf16) | fast | 1,524 | 52.4 | 104 | 325 | 500 | 2026-12-04 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|
| C=1 (context 8192) | 97.4 | 88.4 ×1.10 |
| C=1 (context 2048) | 97.5 | 88.6 ×1.10 |

**AWQ** ([`Qwen/Qwen3-8B-AWQ`](https://huggingface.co/Qwen/Qwen3-8B-AWQ)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [vLLM](../../compare/engines/vllm.md) |
|---|---:|---:|---:|
| C=4 | 296 | 116 ×2.55 | 309 **×0.96** |
| C=8 | 271 | 166 ×1.63 | 465 **×0.58** |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 1,571 | 670 ×2.35 | 1,627 **×0.97** | 1,627 **×0.97** | 1,645 **×0.95** |
| Decode @24K | 51.8 | 7.3 ×7.13 | 60.1 **×0.86** | 53.8 **×0.96** | 60.3 **×0.86** |
| C=1 | 99.8 | 75.8 ×1.32 | 91.0 ×1.10 | 90.4 ×1.10 |  |
| C=1 long answers | 99.9 | 75.1 ×1.33 | 91.5 ×1.09 |  | 91.4 ×1.09 |
| C=4 | 318 | 207 ×1.53 | 224 ×1.42 | 188 ×1.69 |  |
| C=4 long answers | 316 | 202 ×1.57 | 230 ×1.37 |  | 196 ×1.61 |
| C=8 | 490 | 270 ×1.81 |  |  |  |
| C=8 long answers | 486 | 261 ×1.86 |  |  |  |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) |
|---|---:|---:|---:|
| C=8 (context 2048) | 490 | 216 ×2.27 | 207 ×2.36 |
| C=8 long answers (context 2048) | 484 | 238 ×2.04 |  |

**Qwen3-8B-Q4_K_M** ([`unsloth/Qwen3-8B-GGUF`](https://huggingface.co/unsloth/Qwen3-8B-GGUF)) · speculation off · KV 8 bits

| Measurement | NInferno | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|
| Prefill 24K | 1,529 | 1,727 **×0.89** | 1,816 **×0.84** | 1,712 **×0.89** |
| Decode @24K | 48.8 | 48.4 ×1.01 | 34.3 ×1.42 | 48.9 **×1.00** |
| C=1 | 99.8 | 89.7 ×1.11 | 87.9 ×1.13 |  |
| C=1 long answers | 99.6 | 89.9 ×1.11 |  | 89.6 ×1.11 |
| C=4 | 317 | 224 ×1.42 | 185 ×1.72 |  |
| C=4 long answers | 315 | 223 ×1.41 |  | 192 ×1.64 |
| C=8 | 488 | 210 ×2.33 | 201 ×2.42 |  |
| C=8 long answers | 483 | 230 ×2.10 |  |  |

All engines on this GPU: [comparisons](../../compare/gpus/rtx2080ti.md).

## Measurement

- NVIDIA GeForce RTX 2080 Ti: driver 615.71.09, power limit 260 W.
- NInferno 0.1.0-beta.2-rc.
- How each number is taken: [methodology](../../methodology.md).

Server flags of the measured settings:

```
--max-context 32768 --max-concurrency 1 --spec none
--max-context 32768 --max-concurrency 4 --spec none
--max-context 32768 --max-concurrency 8 --spec none
```
