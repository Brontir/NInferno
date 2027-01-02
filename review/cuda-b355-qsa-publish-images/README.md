# Publish Qwen4 trunk tails into all prompt images in one grid

Base 5860d1f0203847c7fbde28cd0f57d7e5bf802da5. Cuda compilation tools, release 12.8, V12.8.93.

width is the largest initial piece. batch counts independent prompts. heads is the number of trunk layers, arg the total pieces. kind mod 4 selects the rank offset, bit 2 adds an untouched MTP layer. kind divided by 8 is 0 for one piece each, 1 for two, 2 for a single client with three, 3 for the first two clients crossing one boundary each. Use plan-allowed combinations of at most max(2,clients) total extra pieces. The caller must provision sufficient PrefillAhead slots. The harness uses 8192-word rows and a compact image stride to keep two untouched rows before each aux row. The production addresses reflect the actual state plane. The timed baseline uses the pending state-sync factoring from the previous series. The protocol is a warm-cache replay over generated device inputs and excludes model execution and host launch overhead.

Compare every byte of the working tails, history slots, all images, untouched table rows, token IDs and raw keys against a CPU implementation. Both device arms must match. The serial check runs the packed warp commit, the actual two-token host copy and the split layer store for each piece. Timing instead gives the serial arm the expected tokens already resident for each cut, omitting all host transfers. The integrated fixture includes overlapping partial pools, a second table row, a reserved drafter and refusal of incomplete coverage. The updated text dispatch passed MSVC syntax checking.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only w38f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen-R1 | RTX 3060 | 90 | 12.7609 | 1.7067 | 7.799x | 90 | 0 | 3.129x |
| screen-R1 | RTX 4060 Ti | 90 | 11.3733 | 1.4222 | 8.391x | 90 | 0 | 3.307x |
| screen-R1 | RTX 5090 | 90 | 11.3982 | 1.3751 | 8.326x | 90 | 0 | 3.025x |
| screen-R2 | RTX 3080 | 90 | 14.7938 | 1.8693 | 8.216x | 90 | 0 | 3.211x |
| screen-R2 | RTX 4070 Ti | 90 | 11.7751 | 1.4791 | 7.975x | 90 | 0 | 3.132x |
| screen-R2 | RTX 5080 | 90 | 11.4427 | 1.4098 | 8.592x | 90 | 0 | 3.135x |
| confirm-R1 | RTX 3060 | 180 | 16.9440 | 1.6400 | 9.107x | 180 | 0 | 3.074x |
| confirm-R1 | RTX 4060 Ti | 180 | 15.1476 | 1.3653 | 9.667x | 180 | 0 | 3.185x |
| confirm-R1 | RTX 5090 | 180 | 15.8311 | 1.3778 | 9.649x | 180 | 0 | 3.194x |
| confirm-R2 | RTX 3080 | 180 | 19.0053 | 1.7636 | 9.539x | 180 | 0 | 3.192x |
| confirm-R2 | RTX 4070 Ti | 180 | 15.3280 | 1.4738 | 9.318x | 180 | 0 | 3.138x |
| confirm-R2 | RTX 5080 | 180 | 15.7964 | 1.4062 | 9.914x | 180 | 0 | 3.191x |

Of 1620 target cases, 1620 gained at least 5% and 0 measured slower. The worst paired ratio was 3.025x.

- screen-R1-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=355037, samples=7
- screen-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355037, samples=7
- screen-R1-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355037, samples=7
- screen-R2-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355037, samples=7
- screen-R2-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=355037, samples=7
- screen-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355037, samples=7
- confirm-R1-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=355038, samples=9
- confirm-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355038, samples=9
- confirm-R1-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355038, samples=9
- confirm-R2-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355038, samples=9
- confirm-R2-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=355038, samples=9
- confirm-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355038, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.

## Multiple clients or three checkpoint pieces

Confirmation only. All other rows are retained in the overall result above.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 168 | 17.2071 | 1.6116 | 9.804x | 168 | 0 | 3.568x |
| RTX 4060 Ti | 168 | 15.4516 | 1.3600 | 10.429x | 168 | 0 | 3.616x |
| RTX 5090 | 168 | 16.1653 | 1.3778 | 10.390x | 168 | 0 | 3.668x |
| RTX 3080 | 168 | 19.2498 | 1.7636 | 10.285x | 168 | 0 | 3.579x |
| RTX 4070 Ti | 168 | 15.6124 | 1.4222 | 10.045x | 168 | 0 | 3.652x |
| RTX 5080 | 168 | 16.2151 | 1.4009 | 10.715x | 168 | 0 | 3.792x |
| Combined | 1008 | 16.4631 | 1.4720 | 10.274x | 1008 | 0 | 3.568x |

The complete confirmation sweep spans 1080 active shapes (15.8667 to 1.4773 us, 9.529x, 0 slower, minimum 3.074x).

## One client crossing one capture

Confirmation only. All other rows are retained in the overall result above.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 12 | 5.5716 | 1.7022 | 3.241x | 12 | 0 | 3.074x |
| RTX 4060 Ti | 12 | 4.8667 | 1.4596 | 3.345x | 12 | 0 | 3.185x |
| RTX 5090 | 12 | 4.7884 | 1.3849 | 3.423x | 12 | 0 | 3.194x |
| RTX 3080 | 12 | 6.7129 | 2.0444 | 3.324x | 12 | 0 | 3.192x |
| RTX 4070 Ti | 12 | 4.8924 | 1.4791 | 3.253x | 12 | 0 | 3.138x |
| RTX 5080 | 12 | 4.7413 | 1.4213 | 3.341x | 12 | 0 | 3.191x |
| Combined | 72 | 4.8880 | 1.4791 | 3.321x | 72 | 0 | 3.074x |

The complete confirmation sweep spans 1080 active shapes (15.8667 to 1.4773 us, 9.529x, 0 slower, minimum 3.074x).
