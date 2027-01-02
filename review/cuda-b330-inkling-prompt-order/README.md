# Schedule longer Inkling prompt tiles first on a single request

Base 016320005cffdffbe23c87a0277f0f85c59404f3. Cuda compilation tools, release 12.8, V12.8.93.

width is new tokens per request. batch is request count. heads stores total visible length, including the prior context. arg 8 is the target path, 0 an unchanged wide launch and 4 or 5 an unchanged narrow launch. kind 0 uses full linear images, 1 sliding images and 2 page tables in reverse page order. G3 uses 24 Q heads, eight KV heads, D128 and Dr16. Each cell compares every BF16 output byte and checks three rows independently to 0.0002 plus 0.02 times magnitude. This times the attention kernel only. The optional gate remains a separate operation. Repeated devices are shown separately in the files and counted just once per sweep.

Exercise full images and paged storage, reversed bindings, one, two and four requests, empty and nonempty prior histories, odd rows, multiple full waves and sliding controls. Compare all output bytes, then independently evaluate three complete output rows including both endpoints using FP64 dots and softmax with the sink. The added engine regression reuses the wide analytical oracle with no prior history and a prompt one token short of thirty wide tiles. An early variant interleaved requests and repeatedly measured about 4% slower for a batch of four on RTX 3080. RTX 3060 also measured as low as 0.850x for four requests. This patch leaves all multi-request launches unchanged.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM75 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only v75f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 48 | 258.3040 | 238.7627 | 1.136x | 48 | 0 | 1.052x |
| screen | RTX 4060 Ti | 52 | 280.6160 | 262.6587 | 1.070x | 31 | 0 | 1.006x |
| screen | RTX 5080 | 44 | 180.4320 | 139.4240 | 1.298x | 44 | 0 | 1.138x |
| screen | RTX 5090 | 32 | 221.8000 | 160.4080 | 1.366x | 32 | 0 | 1.209x |
| confirm | RTX 3080 | 52 | 393.7280 | 359.4080 | 1.120x | 52 | 0 | 1.055x |
| confirm | RTX 4060 Ti | 60 | 355.2160 | 337.2107 | 1.058x | 25 | 0 | 1.001x |
| confirm | RTX 5080 | 52 | 234.3760 | 192.5440 | 1.258x | 52 | 0 | 1.110x |
| confirm | RTX 5090 | 36 | 278.9600 | 214.2480 | 1.319x | 36 | 0 | 1.169x |

Of 376 target cases, 320 gained at least 5% and 0 measured slower. The worst paired ratio was 1.001x. The 352 control cases reached 1.000x overall with 177 slower, worst 0.980x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302368, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302368, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=302368, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302368, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302369, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302369, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=302369, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302369, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.

## Optional source and predicate check

Run `python3 verify_dispatch.py` from this directory. The script compares a direct transcription of the host decision tree and the replay predicate on 278,320 shape/device combinations. Pass the original and patched checkout directories as two extra arguments to check both kernel extracts in both sweeps byte for byte. This check targets G3 on builds allowing the wide block. It does not execute or instrument the host dispatcher.
