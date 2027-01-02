# Select qsa pools with eight warps on wide score tiles

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width is tile rows, batch is sequences, heads records SM count, arg is the envelope capacity in complete pools. kind 0 and 1 use the actual wide-tile score producer, 1 starts at row 13 with truncated validity, 2 has zero scores and masks, 3 has all equal positive scores, 4 has quantized ties. kind 5 subnormal scores are checked without timing. Controls have fewer than three rows per SM. The FP64 score sample tolerance is 0.0001 plus 0.001% of the reference. All mask comparisons require bitwise agreement. Repeated devices for a given sweep appear under repeat- and are excluded from aggregate counts.

Run the production 16-row score kernel over generated BF16 pool pages and FP32 queries before ranking, sampling four-head dot products against FP64 after BF16 conversion. Compare every selected mask word from both arms with a CPU stable sort, including ties, subnormals, unfinished pools, masks, reversed page tables, untouched rows preceding a nonzero tile offset, empty and dense prefixes and guards. Zero, constant and low-cardinality scores supplement the projected cases. The benchmark times only the selector on these prepared scores. The integrated fixture additionally compares a large score plane with three-row replays.

On just the 1650 changed cases produced by the score kernel, the geometric mean speedup was 1.842x (7.9657 to 4.6463 us), with 1650 clearing 1.05x, 0 slower and worst 1.132x.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM75 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only u36g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen-R1 | RTX 3060 | 245 | 10.8206 | 5.2663 | 2.298x | 245 | 0 | 1.276x |
| screen-R1 | RTX 3080 | 245 | 10.1920 | 5.4857 | 2.081x | 245 | 0 | 1.236x |
| screen-R1 | RTX 4060 Ti | 245 | 8.2651 | 3.9497 | 2.228x | 245 | 0 | 1.281x |
| screen-R2 | RTX 3070 | 245 | 10.0206 | 4.9737 | 2.155x | 245 | 0 | 1.170x |
| screen-R2 | RTX 3090 | 245 | 10.5691 | 5.6320 | 1.946x | 245 | 0 | 1.190x |
| screen-R2 | RTX 5080 | 245 | 6.4686 | 4.1280 | 1.749x | 245 | 0 | 1.130x |
| screen-R2 | RTX 5090 | 210 | 5.6446 | 3.8526 | 1.633x | 210 | 0 | 1.174x |
| screen-R3 | RTX 4070 Ti | 245 | 7.4606 | 3.8354 | 2.056x | 245 | 0 | 1.268x |
| confirm-R1 | RTX 3060 | 280 | 13.3057 | 6.0709 | 2.336x | 280 | 0 | 1.286x |
| confirm-R1 | RTX 3080 | 280 | 11.0377 | 5.7971 | 2.102x | 280 | 0 | 1.280x |
| confirm-R1 | RTX 4060 Ti | 280 | 10.1486 | 4.8274 | 2.245x | 280 | 0 | 1.231x |
| confirm-R2 | RTX 3070 | 280 | 12.4577 | 5.6063 | 2.231x | 280 | 0 | 1.245x |
| confirm-R2 | RTX 3090 | 280 | 11.4834 | 6.1440 | 2.055x | 280 | 0 | 1.271x |
| confirm-R2 | RTX 5080 | 280 | 6.9109 | 4.5777 | 1.749x | 279 | 1 | 0.996x |
| confirm-R2 | RTX 5090 | 240 | 6.5200 | 4.3589 | 1.658x | 239 | 1 | 0.986x |
| confirm-R3 | RTX 4070 Ti | 280 | 8.6674 | 4.2057 | 2.117x | 280 | 0 | 1.292x |

Of 4125 target cases, 4123 gained at least 5% and 2 measured slower. The worst paired ratio was 0.986x. The 2475 control cases reached 1.000x overall with 772 slower, worst 0.969x.

- screen-R1-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=162910, samples=7
- screen-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162910, samples=7
- screen-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162910, samples=7
- screen-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=162910, samples=7
- screen-R2-RTX_3090 device=NVIDIA GeForce RTX 3090, cc=86, sms=82, seed=162910, samples=7
- screen-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162910, samples=7
- screen-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162910, samples=7
- repeat-screen-R3-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162910, samples=7, 245 target cases 2.080x worst 1.233x. Repeated GPU excluded from aggregate.
- repeat-screen-R3-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162910, samples=7, 245 target cases 2.222x worst 1.284x. Repeated GPU excluded from aggregate.
- screen-R3-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=162910, samples=7
- repeat-screen-R3-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162910, samples=7, 245 target cases 1.752x worst 1.123x. Repeated GPU excluded from aggregate.
- repeat-screen-R3-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162910, samples=7, 210 target cases 1.638x worst 1.153x. Repeated GPU excluded from aggregate.
- confirm-R1-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=162911, samples=9
- confirm-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162911, samples=9
- confirm-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162911, samples=9
- confirm-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=162911, samples=9
- confirm-R2-RTX_3090 device=NVIDIA GeForce RTX 3090, cc=86, sms=82, seed=162911, samples=9
- confirm-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162911, samples=9
- confirm-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162911, samples=9
- repeat-confirm-R3-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162911, samples=9, 280 target cases 2.102x worst 1.283x. Repeated GPU excluded from aggregate.
- repeat-confirm-R3-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162911, samples=9, 280 target cases 2.247x worst 1.248x. Repeated GPU excluded from aggregate.
- confirm-R3-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=162911, samples=9
- repeat-confirm-R3-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162911, samples=9, 280 target cases 1.753x worst 0.997x. Repeated GPU excluded from aggregate.
- repeat-confirm-R3-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162911, samples=9, 240 target cases 1.659x worst 0.998x. Repeated GPU excluded from aggregate.
