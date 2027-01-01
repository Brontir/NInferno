# Q8 Down in the serial exact HC mix

Use the final kit for the proposed code. The other three kits show the
experiments that led to it. The input matrices are real Qwen4 35B-A3B
UD-IQ2_S block 20 attention and FFN mixers at revision e1bd2361. Weights,
scales and norms are copied to 32 distinct addresses. There are only two
distinct sets of values. Residuals, block activations and injection inputs
are generated. All timings are per mix or per Down in microseconds.

The reference is the Q8 ticket kernel in #2449. Its parent snapshot in
the final kit is identical to d1fb79d57. The isolated test extracts that
kernel and the exact device body of the proposal. Each mixed test runs
the same Q6_K Up from #2454 immediately after either Down. We also time
Down alone. The code is forced on each test device, independent of the
production selector. Nothing from the experimental variants is activated
in the shipping dispatcher except the entry named release in final.
Full server throughput and the entire model were not measured.

## Replay

On Linux with CUDA 12.8.93, C++20 and Python 3, in fresh directories per kit.
Use 86 on compute 8.6 or 89 on 8.9. The script checks source hashes,
downloads exact ranges of the public revision, checks SHA-256, compiles
RDC and runs the graph. The additional draft-layer tensors referenced by
the common manifest are not timed. No checkpoint is in the archive.

```sh
mkdir -p work
tar xf kits/final.tgz -C work
(cd work && bash run.sh 86 13 82327 >run.csv 2>test.log)
python -B verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
python -B compare.py > compiled.csv
```

The two 13-pair tests use the same seven original GPU models. See the raw
directories for exact additional boards. Each test uses fresh inputs and
the indicated seed. A pair shuffles every implementation into a random order
and replays in reverse. The two event times per arm are averaged and the
median paired throughput ratio is taken per cell. Times in cells.csv are
separate medians. Group means use one vote per GPU and width. Cold rotates
32 independent addresses after a cache scrub. Warm repeats the first address
after warmup. These labels describe the protocol. No cache miss rate was
inferred. The common before arm is stock. The stronger best_reg_speedup
compares per turn with the minimum time of stock and the two launch-bound
controls where both are available. old_one_wave records the original
two-block proposal's reach, not a filter on the final kernel.

| Kit | Pairs | Seed | What it tests |
|---|---:|---:|---|
| second | 8 | 65461 | First working screen after invalid device handles in the first harness |
| third | 8 | 65471 | Two or three resident CTAs, independent ablations |
| release | 13 | 77611 | Early scalar reads at two CTAs, initial conservative wave guard |
| final | 13 | 82327 | Three CTAs, direct partial stores and warp-local norms on all eligible serial SM8x |

- reg2 and reg3 only relax the launch bound. The original tries for four
  CTAs. A shorter cut alone helps some boards but slows others.
- pr2 and pr3 read sixteen dots before the inverse norms, with direct stores
  of the partials. They keep the shared-memory norm exchange. wr2 and wr3
  instead let every active warp compute and broadcast its own norms. The
  number is the CTA target. The early names r, p and w in the third kit
  allow the corresponding individual changes to be measured separately.
- The release arm in the earlier release kit was a two-CTA prefetch-only
  candidate. It gained on one-wave grids but averaged below stock on the
  RTX 3060. The wr3 control in that trial gained 9.16% across all seven
  rotating boards, motivating the second holdout. The final release arm
  is the actual production source with the three-block warp approach.
  wr3 is retained as a separate prototype. The forms can produce different
  machine code. A per-cell choice of the experimental winner is not a
  callable production route.
- The qualifier for speed is the same arithmetic on the current shipping
  path, a geometric mean at least 1.05× and no output changes. See design.md,
  hold.md and freeze.md for the evolution and the stronger control criterion.

## Validation

Compare the mixed output and the four intermediate buffers byte for byte.
Check guard regions, finite mixed values, cleared tickets, and repeat the
comparison after timing. The non-timed Up makes the Down-only comparisons
cover the same output arrays. Test all Q6_K codes against the original
Up decoder too. The graph holds fixed input buffers for each pass. It
does not measure data transfers, the driver scheduler or token throughput.

The audit uses Windows nvcc 13.4.59 with the same production sources,
SM75, SM86 and SM89 with RDC, SM120a without. Run compare.py on the
same toolchain to rebuild the instruction tables. The four newly introduced
Q8 entries and their four original counterparts have matching device text
in the release kit named final.tgz on each enabled target. The fifth new
section is the compiler's shuffle helper. All prior sections are identical,
including the 16-column ticket and the cluster code. The stored tables under
audit/ were made with the input archive temporarily named release.tgz.
The script here opens the same bytes from kits/final.tgz. It compares ELF
text byte strings, so toolchain changes can change the hashes.

## Final rotating Down

| GPU | T4 before → after, µs | GM over T1–8 | GM vs best register control | ≥1.05× vs stock |
|---|---:|---:|---:|---:|
| RTX 3060 | 15.648 → 14.608 | 1.0759× | 1.0615× | 7/8 |
| RTX 3070 | 13.648 → 11.776 | 1.1781× | 1.0825× | 8/8 |
| RTX 3080 | 11.104 → 9.872 | 1.0944× | 1.0686× | 8/8 |
| RTX 3090 | 9.264 → 8.032 | 1.1095× | 1.0725× | 8/8 |
| RTX 4060 Ti | 16.672 → 15.680 | 1.0729× | 1.0354× | 7/8 |
| RTX 4070 Ti | 11.312 → 10.592 | 1.0603× | 1.0413× | 6/8 |
| RTX 4080S | 9.296 → 8.496 | 1.1041× | 1.0466× | 7/8 |
| RTX 4090 | 8.544 → 7.824 | 1.0876× | 1.0342× | 7/8 |
