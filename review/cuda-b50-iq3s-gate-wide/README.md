# Reproduce grouped IQ3_S W4A8 GateUp

The five proof boards ran a frozen production implementation with a new seed.
The source snapshot comes from c4a603922. The PR applies on 3660d020c. The
intervening commits change none of the relevant sources.

## Offline audit

Run these commands from this directory on Linux with Python 3.10+.

    sha256sum --quiet -c SHA256SUMS
    python3 verify.py > rebuilt.csv
    cmp cells.csv rebuilt.csv

The script checks kit inventories and source hashes, pinned weight manifests
and load counts, every expected arm, job range, seed, sample and correctness
count. Diagnostic summaries go to stderr. See cells.csv for actual before
and after microseconds, the slowest individual ratio, and the number of
winning quartets. The verifier checks the recorded observations. An actual
rerun requires CUDA and public tensor downloads.

## Rerun on a single GPU

Use CUDA nvcc with C++20, Bash, GNU coreutils and Python 3.10+. Unpack each
kit into a separate empty directory. Example for SM89 on Linux.

    mkdir proof
    tar -xf kits/proof.tgz -C proof
    (cd proof && bash run.sh 89 7 28469 > run.csv 2> test.log)

Substitute 86 on RTX 30 and 120a on RTX 50. Keep one GPU visible. The
fetchers read pinned public GGUF byte ranges, check sizes and SHA-256,
and write only to the extraction directory. No credentials or full GGUF
required. Neither model weights nor prebuilt executables are distributed.

| Kit | Samples | Seed | Stage | Meaning |
|---|---:|---:|---|---|
| screen | 5 | 18847 | GateUp | paired loads and sign table alternatives |
| down | 5 | 18849 | Down | related experiment rejected |
| grid-gate | 5 | 18851 | GateUp | XOR signs and short jobs, N selected |
| grid-down | 5 | 18851 | Down | related experiment rejected |
| proof | 7 | 28469 | GateUp | B calls production helper |

All completed screens are included. A separate RTX 4090 attempt at the
first screen stopped on public range validation before obtaining any times.
RTX 4090 successfully ran grid-gate and proof. Arm letters are local to
their kits. Inspect arms.cuh in each tarball.

## What was measured

Every arm uses identical slots and packed tokens. A is the original
W4a8Iq3SHeld 64-slot tile. W and P launch its 32- and 16-slot variants
on successive subdivisions of the same jobs with native shared-memory
sizes. These are same-job controls. A different planner might instead
rebuild lists or tune carveouts. P is omitted for the long and synthetic
cases. Production selects the 64-slot tile above 32 slots per expert
when two such CTAs fit the shared memory of an SM.

Each arm's graph has one node. After two graph warmups per side the
harness alternates ABBA and BAAB, times each launch with CUDA events
and shuffles controls per shape. Each cell reports the median of
the paired ratios (a1+a2)/(b1+b2). The absolute times are separate
medians of the two-run averages and need not divide to the paired
ratio. Divide by the fastest of 1, W and P where measured to obtain
vs_best. Aggregates use an unweighted geometric mean of cell ratios.
The proof primary subset is the spread cases on real banks, excluding
the separately listed long call. One sample is a quartet, not a token.

- Qwen4 35B-A3B UD-IQ3_XXS, blk.8, 2048 by 512, 256 experts,
  SwiGLU. The screening Down experiment used blk.32, K=512.
- Gemma 4 26B-A4B-it UD-IQ3_XXS, blk.29, 2816 by 704, 128 experts,
  GeGLU tanh. Separate halves per expert are recovered from one GGUF
  tensor. This is a one-bank holdout.
- Every route selects eight distinct experts. Spread draws with equal
  probability from the first quarter or all experts, uniform draws from
  all and balanced cycles across them. Random BF16 inputs use the real
  activation quantizer before capture. The synthetic rows use generated
  weights too. These are isolated kernel results, excluding routing,
  activation quantization and full-model overhead.
- Compare every BF16 output byte against A, including tail jobs, poison
  guards, and extra interleaved rows with bias. A sampled CPU calculation
  also checks raw GGUF decoding, activation products and the epilogue
  with absolute error up to 1e-5 + 0.0042 times the reference magnitude.
  That secondary tolerance never applies to GPU comparisons.

## Decision

The initial paired decoder lost to the narrow alternative on short jobs.
The proof retains the held decoder, stages only magnitudes, flips signs via
XOR and chooses a 32-slot body for short jobs inside the 64-slot launch.
The related Down change regressed on RTX 5070 Ti, so it is excluded.
See RESULTS.md for the retained path and its limits.
