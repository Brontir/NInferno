# Replaying Mistral 5 DSA top-k publication

The baseline is 19b8d718758e6b55b1252c43a250812dfc2e700d. These self-contained extracts use generated BF16 Q, head weights and index keys. They execute the same SM-dependent split law and 128 MiB scratch tiling as dsa_select. No model or private files are needed.

## Offline validation

Use Python 3.10 or later with its standard library.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py >replay.csv
cmp cells.csv replay.csv
python3 -B summary.py >replay.md
cmp results.md replay.md
```

The replay validates file hashes and kernel sources, checks the expected byte-match log and case coverage, independently recomputes the split decisions, checks shuffled and reversed timing order and reproduces all timing cells. It does not execute CUDA. See results.md and cells.csv for slower variants and individual cases. A gain of 100 times the median before/after ratio minus 100 can differ slightly from the ratio of published medians.

## Repeating on a GPU

Linux runs used CUDA 12.8.93 with RDC on sm_86 and sm_89 and CUDA 13.4.59 with RDC off on sm_120a. Each runs.json entry records the kit, GPU, cycle count, seed and CUDA version. The optional Blackwell wrapper installs the pinned public toolchain under the test directory.

```sh
mkdir work
tar -xzf kits/proof.tgz -C work
bash work/run.sh 89 6 592821 >work/run.csv 2>work/test.log
cp cuda134/{new.sh,pins.json,setup.py} work/
(cd work && bash new.sh 120a 6 592821 >other.csv 2>other.log)
```

Use portable with four cycles and seed 592733 for exploration. test and portable have identical kernel files. The original host loop in test used class template argument deduction in a braced pair list. This built on CUDA 13.4.59 but failed to compile under Linux CUDA 12.8.93. There were no timings from those failed builds. The portable harness spells out the same five calls and also ran on 5080 to repeat the first pilot. Raw data retain both 5080 trials.

To repeat compiler checks without a GPU, run in a Windows developer shell with a checkout containing the production change. Use nvcc 12.8.93 for the first command and 13.4.59 for the second. The archived results are in windows.csv.

```sh
python -B words.py /path/to/checkout 86 89 >words12.csv
python -B words.py /path/to/checkout 120a >words13.csv
```

Each check compares the actual function body in the compiled object by SHA-256. The old and changed single-block streaming kernels are compared against the corresponding proof functions, and the stock short resident and split kernels against the live build. No decision about another architecture follows from the numerical gains here.

## Controls and checks

All complete calls use the shipped 4-head scorer followed by exact selection. The stock comparator is the current implementation including #1841, #1857, #1860, #1862 and #2066. The split implementation still runs whenever dsa_select_split calls for it. No workspace or captured sequence changes. The active field counts columns using the single-block streaming specialization, including short early exits within that specialization. At 240K some final tiles go through the split implementation, so the complete timings include that tail.

An independent CPU partial sort compares the exact bitwise order key and takes smaller positions first for ties. Inputs include positive and negative zeros, all equal, alternating repeated thresholds, monotone values and arbitrary float bits. The proof checks 70 rows including n=32768, 32769 and 131081. Stock and candidate must match every index and count. The other comparisons use actual CUDA scores, capture, poisoned outputs, exact byte checks and checks of order and causality.

Modes use bit 1 for shuffled physical pages and bit 2 to time selection alone over scores already computed by the same scorer. The timed isolated calls fit one tile. For the complete cases every graph replay includes scoring and all selection launches. The score buffer is reused between scratch tiles. One replay warms each arm immediately before one timed replay. Each cycle averages two timings per arm in a shuffled order and then its reverse. Sample totals count one call per coordinate, without production traffic assumptions.

The pilot compares eight stripes, 32 stripes (runs), pooling only the most significant histogram digit (pool), and combining 32 stripes with pooling (both). Pooling lost time on the three measured generations. Production uses 32 stripes without histogram changes. At most 32768 positions contribute in a run. The two unsigned 16-bit fields count higher and tied keys independently. Prefixes use the number of earlier higher scores plus the smaller of the remaining tie allowance and the number of earlier equal scores. This preserves the first tied positions in ascending order, including across runs.
