# Broadcast one split weight per lane in the gated Inkling attention join

Run Python 3.11+ in this unpacked packet.

    python3 verify.py > fresh.csv && cmp fresh.csv cells.csv
    python3 summary.py > computed.csv && cmp computed.csv stats.csv
    python3 check.py /path/to/branch
    mkdir j3 && tar xzf kits/j3.tgz -C j3
    (cd j3 && bash run.sh 86 9 76657 > run.csv 2> test.log)

Use 75, 86 or 89 with CUDA 12.8.93, or 120a with CUDA 13.4.59 on Linux. Blackwell test.log records its compiler overlay, version.log records the starting image. The earlier targets use RDC. Each manifest pins public Inkling-2-Mini-UD-IQ3_XXS GGUF relative position biases in unsloth revision 8078d149286eec7193795413b9e0643da6d11fa1. Each range contains 65,536 bytes. No weights are bundled. The script downloads the ranges and checks SHA-256. All other inputs are generated, with the query plane serving as a synthetic gate.

## Experiments

- jnew at 7 rounds and seed 76549 compares B paired channels, C cooperative exponentiation with a maximum butterfly, P both, U exact ordered maxima and V ordered maxima with paired channels. Biases from blocks 14 and 17. Phase 2 exposes the no-gate alternative, which can lose on small split counts. The production code keeps that path unchanged.
- j2 at 7 and 76589 uses held-out blocks 18 and 23. B, C and U attempt a smaller number of entry points by unrolling up to a runtime limit. All lose. P and V use a fixed split count with a butterfly or ordered maximum. Both earlier screens use the proposed half-warp QK producer for all arms, so they also measure compatibility with that independent change.
- j3 at 9 and 76657 tests the actual production suffix against the baseline. A and P use the unchanged producer from a441c49ca. P uses the ordered maximum and channel pairs for gated, aligned, 128-wide cases, with the original join for other cases. The public signature allows 4-byte alignment on scratch. The check moves that plane by one float and rechecks the full output and scratch against A. Only the original join can run on that view. No new alignment is assumed of callers.

Phase 0 times the gated join alone on 24 rotating copies of the live partials. Phase 1 includes the producer, using circular or paged synthetic KV data. It covers the natural split choices in j3, including 7,179-key rows at T1 to T8, and a second batch at T2,3,6,8. The 1,024-key sliding and full-context branches both appear. The fan-in follows ceil(2 SMs / (8 columns)), capped at 16. Single-split calls have no join and no timing rows. Fixed fan-ins 2 through 16 are timed separately. The unit tests additionally cover very short contexts, empty split records, shifts and both gate settings. Each j3 run checks 133 groups and compares 17,024 ungated output values to a scalar CPU reference. The candidate must match entire BF16 outputs and FP32 partials, including guards. The timed graphs reuse the same data after checking the first input.

Three warmups precede three replays per event measurement. ABBA and BAAB alternate. Each row in cells.csv gives the median of each arm and the median per-pair A/B ratio. stats.csv reports median microseconds across cells, geometric mean speedup, minimum ratio, count reaching 1.05× and median savings. Pooled means use all measured cells. The number of selected split paths varies with the SM count.

## Local code generation check

sass.csv came from cuobjdump on standalone Windows MSVC CUDA 13.4.59 objects with the build.sh architecture flags. Compile the old and new src/ops/inkling2/inkling2.cu and j3/main.cu and run

    python3 sass.py 86 old86.obj new86.obj bench86.obj 89 old89.obj new89.obj bench89.obj 120 old120.obj new120.obj bench120.obj > code.csv

The tool compares all prior padded instruction words across the old and new TUs. It also checks the selected producer and both timed joins against production. The Turing results are remote timings and byte comparisons only. Linux and Windows toolchains can generate different code.
