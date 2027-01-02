# Split short int8 prefix planes across otherwise idle sms

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width is the scheduled prefix length, batch counts sequences, heads records the ring capacity or zero for paged storage, arg the original elements per lane. kind bit 0 marks differing commit counts and bit 2 the candidate dispatch. Each live row has eight 128-feature heads. Controls launch the matching unsplit specialization from the edited source.

Compare every code byte, FP16 scale byte, guard and skipped position independently to a CPU encoder on both arms. The reference uses the represented FP16 group scale, round-to-nearest-even and signed saturation. Include zero groups, underflowing scales, uncommitted tails, page and ring boundaries and reversed tables. Confirmation changes lengths, batch, seed, starting positions and adds the 4096-slot ring.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r36f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 38 | 2.0329 | 1.7813 | 1.151x | 38 | 0 | 1.119x |
| screen | RTX 3080 | 60 | 2.2151 | 1.9484 | 1.142x | 60 | 0 | 1.101x |
| screen | RTX 4060 Ti | 40 | 1.6898 | 1.4924 | 1.133x | 40 | 0 | 1.097x |
| screen | RTX 5080 | 66 | 2.1760 | 1.8156 | 1.188x | 66 | 0 | 1.166x |
| confirm | RTX 3060 | 72 | 1.9804 | 1.7600 | 1.144x | 72 | 0 | 1.076x |
| confirm | RTX 3080 | 153 | 2.1049 | 1.8773 | 1.134x | 153 | 0 | 1.088x |
| confirm | RTX 4060 Ti | 87 | 1.6213 | 1.4507 | 1.130x | 87 | 0 | 1.088x |
| confirm | RTX 5080 | 161 | 2.1333 | 1.7956 | 1.188x | 161 | 0 | 1.151x |

Of 677 target cases, 677 gained at least 5% and 0 measured slower. The worst paired ratio was 1.076x. The 975 control cases reached 1.000x overall with 332 slower, worst 0.978x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=574132, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=574132, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=574132, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=574132, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=574133, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=574133, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=574133, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=574133, samples=9
