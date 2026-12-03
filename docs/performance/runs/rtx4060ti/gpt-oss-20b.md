# gpt-oss-20b on the RTX 4060 Ti 16 GB

[RTX 4060 Ti 16 GB](../../gpus/rtx4060ti.md) · [gpt-oss-20b](../../models/gpt-oss-20b.md) · [all GPUs and models](../../README.md)

## Best launch

One stream, 107 tok/s:

```bash
ninferno-serve ggml-org/gpt-oss-20b-GGUF --with-drafters --spec dflash --draft-tokens 7
```

8 concurrent chats, 264 tok/s over all streams:

```bash
ninferno-serve openai/gpt-oss-20b --with-drafters --spec dflash --draft-tokens 7 --max-concurrency 8
```

## Every setting measured

Tokens per second. **Prefill** and **Decode** follow a long prompt; **C=n** is *n* concurrent short chats, all streams together.

| Weights | Speculation | KV | Activations | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 | Measured |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `ggml-org/gpt-oss-20b-GGUF` | dflash ×7 | auto (fp8) | fast | 4,879 | 85.0 | 107 | 216 | 263 | 2026-12-03 |
| `ggml-org/gpt-oss-20b-GGUF` | off | auto (fp8) | fast | 4,980 | 88.2 | 97.0 | 181 | 235 | 2026-12-03 |
| `openai/gpt-oss-20b` | dflash ×7 | auto (fp8) | fast | 4,228 | 67.8 | 89.8 | 198 | 264 | 2026-12-03 |
| `openai/gpt-oss-20b` | off | auto (fp8) | fast | 4,316 | 64.8 | 69.2 | 151 | 204 | 2026-12-03 |

## Against other engines

Tokens per second on identical inputs ([rules](../../compare/README.md)); beside each other engine, NInferno's ratio over it (above 1 NInferno is faster, **bold** slower).

**gpt-oss-20b-MXFP4** ([`ggml-org/gpt-oss-20b-GGUF`](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [llama.cpp](../../compare/engines/llama.cpp.md) | [ik_llama.cpp](../../compare/engines/ik_llama.cpp.md) | [Ollama](../../compare/engines/ollama.md) |
|---|---:|---:|---:|---:|---:|
| Prefill 24K | 4,925 | 2,434 ×2.02 | 3,872 ×1.27 | 4,078 ×1.21 | 3,840 ×1.28 |
| Decode @24K | 83.3 | 62.0 ×1.34 | 77.2 ×1.08 | 77.9 ×1.07 | 76.9 ×1.08 |
| C=1 | 97.1 | 94.3 ×1.03 | 91.6 ×1.06 | 92.2 ×1.05 |  |
| C=1 long answers | 97.1 | 94.2 ×1.03 | 90.2 ×1.08 |  | 90.6 ×1.07 |
| C=4 | 188 | 183 ×1.02 | 166 ×1.13 | 149 ×1.26 |  |
| C=4 long answers | 195 | 192 ×1.02 | 173 ×1.13 |  | 154 ×1.27 |
| C=8 | 245 | 239 ×1.02 | 193 ×1.27 | 165 ×1.49 |  |
| C=8 long answers | 261 | 253 ×1.03 | 186 ×1.41 |  | 161 ×1.63 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits

| Measurement | NInferno | [NInferno exact](../../compare/engines/ninferno-exact.md) | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|---:|
| Prefill 24K | 4,690 | 1,977 ×2.37 |  |
| Decode @24K | 62.0 | 49.2 ×1.26 |  |
| C=1 | 69.2 | 67.5 ×1.03 |  |
| C=4 | 157 | 153 ×1.02 | 138 ×1.14 |
| C=8 | 212 | 206 ×1.03 | 139 ×1.53 |

**MXFP4** ([`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)) · speculation off · KV 16 bits · shorter context where the protocol's did not fit (chats only)

| Measurement | NInferno | [SGLang](../../compare/engines/sglang.md) |
|---|---:|---:|
| C=1 (context 8192) | 69.2 | 62.7 ×1.10 |
| C=1 (context 2048) | 69.2 | 62.7 ×1.10 |
| C=4 (context 2048) | 157 | 139 ×1.14 |
| C=8 (context 2048) | 214 | 140 ×1.53 |

All engines on this GPU: [comparisons](../../compare/gpus/rtx4060ti.md).

## Measurement

- NVIDIA GeForce RTX 4060 Ti: driver 615.71.09, power limit 165 W.
- NInferno 0.1.0-beta.1.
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
