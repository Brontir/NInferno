# Qwen4 PLE address generation

Run `python3 verify.py > rebuilt.csv` in this directory and compare with cells.csv. Unpack each kit in its own directory. CUDA 12.8.93 was used for 75, 86 and 89, CUDA 13.4.59 for 120a. Choose the corresponding architecture in place of 86.

| Kit | Arguments after bash run.sh 86 | Contents |
|---|---|---|
| early | 6 79961 | 0 shipped, 1 reciprocal, 2 mutated by-value parameters, 3 both |
| fixed | 6 79987 | 0 shipped, 1 reciprocal, 2 explicit trigram loads, 3 both |
| loops | 6 79999 | 1 fixed loops, 2 plus reciprocal, 3 fixed separately, 4 both separately |
| heads | 6 80013 | 1/2 runtime choice and 3/4 fixed heads, even arms also expand the products |
| final | 9 80601 | 0 original, 1 final specialized embedding, compare all four table formats |
| final repeat | 9 80633 | Same kit, second seed, archived separately |

The exploratory kernels 2–3 of fixed and 3–4 of heads assume 16 heads in the kernel body. They are ineligible outside that geometry. In early, overwriting an argument struct made the fixed-count trial much slower. That exploratory harness also lacked a dedicated setup synchronization before the test stream. Only final supports the headline results. It synchronizes allocations and transfers, compares every output byte including poison guards and uses independent host modulo for separate address checks. The extra rows kernel extracts the selected implementation before the load, writing row IDs. The timed arms are extracted from the production source including its decoder and context functions. Kernel calls are launched directly on eligible shapes. The in-tree test covers public dispatch.

Format 0 is IQ4_NL, 1 Q5_1, 2 Q8, 3 BF16. For final, form 0 means explicit context, 1 chain, 2 tree. Pilots use 0 for context, 1 for chain. Cold -1 means the exploratory mixed protocol. Cold 1 in final is a single call after a 160 MiB scrub. Host means mapped memory. Times in microseconds, one event pair per graph. No model bytes in these packets.

## Exact trigram table gather for Qwen4 and Flash-Next

The non-file path in `src/models/qwen3_5/execution/text.cpp` uses `qwen4_ple_embed`. In the three-token / sixteen-head case each warp derives one row from two or three tokens. Make the context loops fixed, derive the head with the low four bits and replace the warp's variable 64-bit remainder with a multiply-high, low-word subtraction and one correction. The host forms 16 reciprocals at launch setup. The template is selected by geometry and BF16 output. Two-token windows, other head counts, FP32 output, explicit gather rows and the disk-staged decoder retain their paths.

### Correctness

For a vocabulary size `v` in [1, 2³¹], use `m = floor((2⁶⁴ − 1) / v)`. It is within one of 2⁶⁴/v from below. For every unsigned 64-bit mixed token value x the high half of xm is therefore the quotient or one less. The residual is below 2v ≤ 2³². Low words suffice even at v=1. The repository test adds vocabularies 1, 512 and 257 and a nonzero exact multiple. All 98,304 indices per GPU matched an independent host modulo calculation using wide offsets, cuts, random divisors and powers of two up to 2³¹.

### CUDA graph timings

Real widths, synthetic codes, scales and tokens. A 2,097,152-row table makes the resident working set larger than L2. The table shows IQ4_NL, width 128, 1024 columns, median warm time in µs. For brevity the final column summarizes all resident cells, both widths 128 and 160, IQ4_NL/Q5_1/Q8/BF16, linear and tree histories and explicit contexts. It reports the median of paired speed ratios.

| GPU | Old µs | New µs | Resident median |
|---|---:|---:|---:|
| 2080 Ti | 46.790 | 22.010 | +38.0% |
| 3090 | 34.688 | 12.032 | +35.5% |
| 4060 Ti | 23.920 | 10.624 | +36.6% |
| 4080 S | 14.976 | 6.400 | +33.6% |
| 5070 Ti | 30.742 | 10.952 | +44.3% |
| 5080 | 12.834 | 4.646 | +45.4% |

Of 792 resident cases, 742 reached 1.05× and none fell below parity. Overall resident median +39.1%. Of 60 separate mapped-host cases, 26 reached 1.05× and the median was +4.34%. On RTX 5080 at width 128 and eight tree rows one mapped case gave 0.875× with paired MAD 0.125. The PCIe transfer often dominates.

Each final arm compares every BF16 output byte and checks guards before timing. Nine randomized forward/reverse rounds, one launch after a 160 MiB scrub for cold calls and multiple consecutive launches for warm calls. CUDA event granularity affects short cold calls. Excludes CPU setup, the rest of the PLE layer and end-to-end inference. Pilot variants and rejected changes are in the replay.

A second seed on RTX 5070 Ti and 5080 gave resident medians +42.83% and +39.44%, host-mapped +6.12% and +0.60%. The earlier 0.875× case measured 8.192 → 8.192 µs on repeat. Both series are in the packet, with the repeats excluded from the six-card aggregate.
