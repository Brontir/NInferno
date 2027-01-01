# Reproducing the Inkling 2 short-filter comparison

Parent source 67c01e1615794364271e4882c80ebf664e36d1f8. The relevant files are unchanged on 19b8d718758e6b55b1252c43a250812dfc2e700d. The engine entry points are inkling2_conv and inkling2_conv_pair. The baseline already pairs K and V, includes the rounded residual epilogue and uses a single-token recurrence for fewer than eight columns. The previously accepted long-sequence read-ahead, residual tiling and temporal strips remain in place. The candidate reads up to four or seven static inputs before any in-place store, omits the continuation path for this one group and uses 128 threads. One column retains the old kernel and 256 threads.

Run from this directory. The scripts fetch and validate eight public tensor ranges (208 KiB per distinct bank). No weights are included. CUDA 12.8.93, C++20, O3, RDC on 86 and 89. CUDA 13.4.59, no RDC, line information on 120a. When a host default version differs, test.log reports the compiler actually used. Check the source, regenerate the summary, then rerun the production routes on the desired architecture.

    python3 source.py /path/to/this/pr
    python3 verify.py > fresh.csv
    diff -u cells.csv fresh.csv
    mkdir fresh
    tar -xf kits/secure.tgz -C fresh
    cd fresh
    bash run.sh 89 9 64947 > run.csv 2> test.log

## What each run measures

- conv, kit conv.tgz, 7 rounds seed 64735. Pilot blocks 9 and 11. Stock kernels with 256 threads and a one-column loop are A. B and C only change the block to 32/64 threads. D and E use a four-column step at 256/64. F uses an aligned float4 read at 64 threads with the stock step. H and J combine that read and the four-column step at 64/32 threads. This pilot uses a 16-row history. It measures block 11's post-attention filter without a residual as an observation-mode control. Dynamic taps are synthetic. Dynamic read-ahead lost on several boards and stayed out of subsequent timing.
- trial, kit trial.tgz, 7 rounds seed 64777. Independent weights for blocks 12 and 17, also used in later tests. A remains the stock one-step loop. D/E/G are the four-column loop at 256/64/128 threads. K exercises the existing step of eight even for short calls. P is a group of seven with no continuation. Q uses one group of four below five columns, seven otherwise. U keeps one token in flight with compiler unrolling disabled. This run uses the minimum whole ring, as returned by inkling2_conv_rows(T).
- proof and again, kit proof.tgz, 11 rounds per run, seeds 64857 and 64891 respectively. Production launchers including real validation and tensor strides. The candidate now uses a separate single-group T1 path in addition to the groups of four and seven. P uses 128 threads and Q uses 256 with the same device functions. P beat Q in aggregate on each board. A T1 loss recurred at B8 on 4080 S, where reading ahead cannot help. This exploratory T1 change is absent from the proposal.
- secure, kit secure.tgz, 9 rounds seed 64947. The shipped guard keeps one column on its original 256-thread step. P changes only static T2–7. This is the final before/after comparison. Distinct test arms in different kits are not interchangeable.

The final extracted translation unit takes both implementations of the device code and production launchers directly from the original source, under before and after namespaces, plus the real core tensor implementation. It supplies local error checks. The extra control namespace is unused in secure. The source verifier checks the candidate and baseline sections. Graph capture checks the actual function pointer and CTA width before timing, including the T1 and T8 boundaries. The non-timed checks also compare dynamic K/V and T8, 9, 16, 63, 64. Cases cover wrapping, reversed slot mapping, partial stores, four-row non-whole history where applicable, residual accumulation and in-place K/V. Each byte comparison covers the input, output and complete BF16 history including untouched channels. An independent CPU check covers every ring element plus sampled outputs with FP64 arithmetic and tolerance. Activation and history inputs are deterministic synthetic tensors. No end-to-end throughput is inferred.

## Reading the numbers

kind 0 is the paired K/V, 1 the post-attention output, 2 the FFN output. Block 12 starts a new stream and block 17 uses a residual. Both FFN filters have residuals. The full block's K/V uses dynamic taps and is only a negative control after screening. A normal static round has 40 paired calls, 8 post-attention calls without a residual, 40 with one, and 48 FFN calls. The tables use equal weight per measured cell rather than assuming a request distribution.

CUDA events surround a captured sequence of independent kernel calls with disjoint activation and ring storage. We reuse layer coefficients. During timing the input-history positions and written positions are disjoint. In-place inputs are reset outside the event. Graph lengths are 24 calls in the pilots and 32 later. Each repetition alternates ABBA and BAAB. Each side averages its two legs. The CSV records each side's median separately and the median of the paired ratios. Report geometric means across those cell statistics. The ratio of displayed times can differ from the displayed speedup. Measurements are isolated kernel calls. Host clock snapshots are not fixed clock guarantees.

## Build cost

The full Inkling 2 TU and the modified test TU were compiled locally on Windows. The test TU was compiled as host C++20; the CUDA TU used MSVC with CUDA 13.4.59 for 86/89 RDC and 120a without RDC. No local GPU was used. Run sass.py on corresponding parent/proposal object pairs to reproduce sass.csv. It counts static SASS, not issued work. All 11 previously instantiated convolution kernels retain the same opcode counts. Six new kernels give two widths to each of three static forms. Padded instruction slots for the convolution entries grow from 6848 to 9304 on 86/89 and 4472 to 6576 on 120a. This check is separate from the Linux execution logs.

    python3 sass.py 86 old86.obj new86.obj 89 old89.obj new89.obj 120a old120.obj new120.obj > sass.csv
