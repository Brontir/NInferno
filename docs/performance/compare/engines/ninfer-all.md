# NInferno against ninfer-all

[ninfer-all](https://github.com/iamwavecut/ninfer-all) `2026-11-27.3+2e43aad` · [all comparisons](../README.md)

Every comparison with this engine: NInferno's ratio over it per measurement (above 1 NInferno is faster, **bold** slower). Inputs identical within a row ([rules](../README.md)).

| Speculation | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---:|---:|---:|---:|---:|
| off | **×0.96** (0.53–1.16) · 5/16 | ×1.03 (0.91–1.22) · 12/16 | ×1.02 (0.94–1.23) · 12/16 | ×1.01 (0.93–1.22) · 8/12 | ×1.09 (0.85–1.41) · 8/10 |
| mtp ×3 | **×0.95** (0.52–0.96) · 0/4 | ×1.04 (0.81–1.08) · 3/4 | ×1.03 (1.03–1.07) · 4/4 | ×1.01 (0.61–1.03) · 3/6 | **×0.93** (0.30–0.99) · 0/4 |

| GPU | Model | Weights | Speculation | KV | Prefill 24K | Decode @24K | C=1 | C=4 | C=8 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | **×0.95** | ×1.04 | ×1.02 | ×1.04 | ×1.10 |
| [RTX 5090](../gpus/rtx5090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 | **×0.96** | ×1.08 | ×1.07 | **×1.00** | **×0.99** |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | **×0.98** | ×1.01 | ×1.02 | **×1.00** |  |
| [RTX 5090](../gpus/rtx5090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×1.08 | ×1.22 | ×1.23 | ×1.22 | ×1.25 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | **×0.98** | ×1.04 | ×1.01 | ×1.01 | ×1.11 |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 |  |  |  | ×1.02 |  |
| [RTX 5070 Ti](../gpus/rtx5070ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×1.10 | ×1.12 | ×1.15 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | **×0.94** | **×1.00** | **×0.99** | ×1.02 | ×1.01 |
| [RTX 4090](../gpus/rtx4090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 | **×0.95** | ×1.01 | ×1.03 | ×1.02 | **×0.93** |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | **×0.96** | **×0.99** | ×1.02 |  |  |
| [RTX 4090](../gpus/rtx4090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×1.05 | ×1.07 | ×1.13 | ×1.09 | ×1.14 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | **×0.95** | ×1.02 | ×1.01 | **×0.99** | ×1.09 |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 |  |  |  | ×1.03 |  |
| [RTX 4060 Ti 16 GB](../gpus/rtx4060ti.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | ×1.16 | ×1.02 | ×1.07 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | **×0.95** | ×1.05 | **×0.99** | ×1.03 | ×1.08 |
| [RTX 3090](../gpus/rtx3090.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 | **×0.96** | ×1.08 | ×1.03 | **×0.89** | **×0.92** |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | **×0.90** | ×1.07 | ×1.04 |  |  |
| [RTX 3090](../gpus/rtx3090.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | **×0.95** | ×1.16 | ×1.14 | ×1.22 | ×1.41 |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | off | 16 | **×0.53** | ×1.00 | **×0.94** | ×1.01 | **×0.85** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Qwen3.8-27B](../models/qwen3.8-27b.md) | Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp | mtp ×3 | 16 | **×0.52** | **×0.81** | ×1.03 | **×0.61** | **×0.30** |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 31B](../models/gemma-4-31b-it.md) | gemma-4-31B_q4_0-it | off | 16 | ×1.00 | **×0.93** | **×0.99** | **×0.93** |  |
| [Quadro GV100](../gpus/quadro-gv100.md) | [Gemma 4 26B-A4B](../models/gemma-4-26b-a4b-it.md) | gemma-4-26B_q4_0-it | off | 16 | **×0.59** | **×0.91** | ×1.02 | **×0.98** | **×0.97** |

<sub>Measured 2026-11-28 · [methodology](../../methodology.md)</sub>

<details><summary>Server flags of every row</summary>

```
image ghcr.io/iamwavecut/ninfer-all@sha256:f281074a7eeeea9367eaddb77e387640543b133b9036044e0f4799540b50a5f1 artifact WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3@145060360c --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f281074a7eeeea9367eaddb77e387640543b133b9036044e0f4799540b50a5f1 artifact WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3@145060360c --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f281074a7eeeea9367eaddb77e387640543b133b9036044e0f4799540b50a5f1 artifact WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3@145060360c --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f281074a7eeeea9367eaddb77e387640543b133b9036044e0f4799540b50a5f1 artifact WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3@145060360c --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f281074a7eeeea9367eaddb77e387640543b133b9036044e0f4799540b50a5f1 artifact WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3@145060360c --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f281074a7eeeea9367eaddb77e387640543b133b9036044e0f4799540b50a5f1 artifact WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3@145060360c --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f281074a7eeeea9367eaddb77e387640543b133b9036044e0f4799540b50a5f1 artifact WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-v3@63aab68281 --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f281074a7eeeea9367eaddb77e387640543b133b9036044e0f4799540b50a5f1 artifact WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-v3@63aab68281 --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f281074a7eeeea9367eaddb77e387640543b133b9036044e0f4799540b50a5f1 artifact WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-v3@63aab68281 --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f281074a7eeeea9367eaddb77e387640543b133b9036044e0f4799540b50a5f1 artifact WaveCut/gemma-4-31B-it-QAT-Q4_0-MTP-NInfer-v3@8cc47db858 --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f281074a7eeeea9367eaddb77e387640543b133b9036044e0f4799540b50a5f1 artifact WaveCut/gemma-4-31B-it-QAT-Q4_0-MTP-NInfer-v3@8cc47db858 --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f97cabf23d676e6ed0f29a28e86439912215974a6e7a1585a5a6cce6e4b2953e artifact WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3@145060360c --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f97cabf23d676e6ed0f29a28e86439912215974a6e7a1585a5a6cce6e4b2953e artifact WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3@145060360c --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f97cabf23d676e6ed0f29a28e86439912215974a6e7a1585a5a6cce6e4b2953e artifact WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3@145060360c --spec mtp --draft-tokens 3 --ngram-draft-tokens 0 --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f97cabf23d676e6ed0f29a28e86439912215974a6e7a1585a5a6cce6e4b2953e artifact WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3@145060360c --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f97cabf23d676e6ed0f29a28e86439912215974a6e7a1585a5a6cce6e4b2953e artifact WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3@145060360c --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f97cabf23d676e6ed0f29a28e86439912215974a6e7a1585a5a6cce6e4b2953e artifact WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3@145060360c --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f97cabf23d676e6ed0f29a28e86439912215974a6e7a1585a5a6cce6e4b2953e artifact WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-v3@63aab68281 --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f97cabf23d676e6ed0f29a28e86439912215974a6e7a1585a5a6cce6e4b2953e artifact WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-v3@63aab68281 --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f97cabf23d676e6ed0f29a28e86439912215974a6e7a1585a5a6cce6e4b2953e artifact WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-v3@63aab68281 --spec none --kv-dtype bf16 --max-concurrency 8 --max-context 8192 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f97cabf23d676e6ed0f29a28e86439912215974a6e7a1585a5a6cce6e4b2953e artifact WaveCut/gemma-4-31B-it-QAT-Q4_0-MTP-NInfer-v3@8cc47db858 --spec none --kv-dtype bf16 --max-concurrency 1 --max-context 32768 --prefill-chunk 2048
image ghcr.io/iamwavecut/ninfer-all@sha256:f97cabf23d676e6ed0f29a28e86439912215974a6e7a1585a5a6cce6e4b2953e artifact WaveCut/gemma-4-31B-it-QAT-Q4_0-MTP-NInfer-v3@8cc47db858 --spec none --kv-dtype bf16 --max-concurrency 4 --max-context 8192 --prefill-chunk 2048
```

</details>
