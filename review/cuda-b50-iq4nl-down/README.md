# Exact IQ4_NL grouped Down

The tested generic implementation comes from `3489c3c434a427e42ebf7612daf90ad2152ae862`.
The same files still apply on c4a603922. The proof archive includes
the production implementation and launch guard.
The standalone executable calls this guard and the original template
specializations directly with device-resident jobs. It does not time the
host planner, the router, the rest of the MoE op, or end-to-end inference.

## Audit the saved measurements offline

```sh
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
```

Python 3.9+ and the standard library suffice. The verifier checks the file
inventory and SHA-256 values in both kits, the three tensor pins, the seeds,
arm coverage, sample indices, correctness counts and finite positive timings.
It accepts one complete sample folder per GPU run. A second 5060 Ti pilot
is preserved separately. The proof summary excludes all pilot samples.
The Python scripts use no local credentials.

## Reproduce a run

Use an empty directory on a CUDA host, a toolkit supporting the device,
`nvcc`, Bash and Python 3.9+. Replace `89` by the target SM, such as `86`
or `120a`. A proof run fetches only the pinned public GGUF tensor ranges,
about 693 MB total. The downloader rejects a full-file response, a wrong
Content-Range, a wrong byte count or a mismatched SHA-256 digest. If supplied
locally, each bank must already be in the model subdirectory as `down.bin`.
The kits contain no model bytes.

```sh
mkdir screen proof
tar -xzf kits/screen.tgz -C screen
tar -xzf kits/proof.tgz -C proof
(cd screen && bash run.sh 89 7 63189 > run.csv 2> test.log)
(cd proof && bash run.sh 89 9 89154 > run.csv 2> test.log)
```

Each run prints one raw CSV header to stdout. Keep the matching stderr
log. A zero exit status requires exact agreement of all checked outputs.
To check that the pinned tensors really occur at the stated offsets, run
`python3 verify_headers.py --public`. This optional, separate check reads
about 36 MB of public GGUF headers. An offline alternative is
`python3 verify_headers.py DIRECTORY` with the same three GGUF files or
header prefixes named `gemma.gguf`, `ink.gguf` and `nemo.gguf`.

| UD-IQ3_XXS checkpoint | Down bank | K × rows × experts | top-k | matching IQ4_NL banks |
|---|---|---|---|---|
| Gemma 4 26B A4B | block 0 | 704 × 2816 × 128 | 8 | 29/30 |
| Inkling 2 Mini | block 20 | 1152 × 2304 × 128 | 8 | 4/24 |
| Nemotron 3.5 Lightning 30B A3B | block 1 | 1856 × 2688 × 128 | 6 | 23/24 |

A checkpoint's name describes the overall quantization recipe. Here each
selected Down tensor has GGML type 20. The header counts are tensor counts,
not fractions of wall time. One raw expert bank per checkpoint was tested.

## The comparisons

- A is the exact narrow register-MMA schedule, split four below K=1024
  and split eight above or at that boundary. W uses the matching wide
  schedule, four token tiles with the same warp split. Both see the same
  eight-slot job list. A different K split would change the summation order.
- The pilot uses synthetic banks. R applies the short loop, contiguous
  epilogue and original scale loads. B pairs the scale loads. L also looks
  up packed BF16 pairs in shared memory. The frozen expectation is in
  `prediction.md` in both kits.
- In the proof B is the proposed production path. Relocated banks retain
  the original scale loader, avoiding extra alignment assumptions there.
  U tests an additional preloaded two-visit implementation from
  `prediction2.md`. U is exploratory and is excluded from production.
- The primary workload is `proof/spread/B`. Inputs, job counts and routes
  are synthetic. Counts of active experts approximate the Gemma and
  Nemotron data from `tests/fixtures/round_cost/expert_spread.json`. The
  same top-8 distribution is a proxy for Inkling. Graph nodes rotate
  distinct addresses. Contents repeat across the pool after 128 experts.
  The secondary workloads check uniform routes, reversed relocated
  pointers, hot experts at repeated addresses, and eight synthetic K sizes.
- CUDA events bracket graphs in alternating ABBA/BAAB order. A quartet is
  one sample. Times are divided by node count. Each CSV cell reports the
  medians of the two A and two candidate observations averaged within a
  quartet and the median of the paired A/candidate ratios. The primary
  speedup divides A/B by max(1, A/W) in the same cell. The geometric mean
  gives equal weight to all measured widths, banks and devices. No outlier
  trimming or clock correction was applied.

## Exactness and limits

The executable compares every BF16 output byte against A, including
gapped jobs, partial columns, relocated pointers, FP32 and BF16 bias,
no bias and guard regions. At SM 90+ a delayed producer exercises PDL
in correctness checks. Timings use ordinary graph edges. A separate
FP64 dot reads the raw nonlinear codes and FP16 scales for selected
outputs. Its tolerance checks dequantization and indexing only. The
candidate must pass full byte equality independently.

The production launcher is limited to complete 16-row tiles, one
eight-column sub-tile, one or two visits per warp, and native BF16.
The proof rejects unrelated stages, other schedules, unsupported K
tails, incomplete rows, nonunit row steps and misaligned direct scales.
The benchmark does not exercise generic fallback execution, the full
model server, service throughput, or other activation modes.
