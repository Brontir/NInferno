# IQ4_NL Down at 64 slots

This is the IQ4_NL part of the paired BF16 Down change. The companion
wide-bank archive covers IQ3_S, IQ4_XS and Q4_K with different decoders.
Both retain the scalar path for other job widths. These are isolated
CUDA events on resident weights with generated activations and routing.

## Offline check

Use Python 3.10+ and the standard library from this directory.

~~~sh
python3 verify.py > regenerated.csv
cmp cells.csv regenerated.csv
~~~

The verifier checks kit files, GGUF dimensions and digests, the
proof-stage launcher copied into the timing arm, expected checks,
timing matrices and sample counts. The CSV includes the failed
experiments. Use phase proof and arm E for the primary comparison.

## Repeat on a GPU

Use a fresh directory, a CUDA 12.8 toolchain with nvcc and a host
compiler, Linux, bash, Python 3 and outbound HTTPS to the public model
host. Use 86 for Ampere, 89 for Ada and 120a for the tested Blackwell
builds. To repeat on Ada, from this directory, run

~~~sh
set -eu
for entry in 'pilot 5 60203' 'pair 7 59207' 'proof 9 49531'
do
    set -- $entry
    mkdir "$1"
    tar -xzf "kits/$1.tgz" -C "$1"
    (cd "$1" && bash run.sh 89 "$2" "$3" >run.csv 2>test.log)
done
~~~

The scripts fetch public tensor ranges and verify them against the
manifests. No weights are in the archive. The first two screens use
Gemma 4. In the last run each GPU uses three different 128-expert
banks. Each bank supplies 12 timing cells, eight skewed lengths and
two more distributions at 1024 and 2048 tokens. The shorter cases
are forced boundary checks, not a planner workload distribution.

| Source | K | Rows | Top k | GM vs best |
|---|---:|---:|---:|---:|
| Gemma 4, block 0 | 704 | 2816 | 8 | 1.125 |
| Inkling 2 Mini, block 20 | 1152 | 2304 | 8 | 1.075 |
| Nemotron 3.5 Lightning 30B, block 1 | 1856 | 2688 | 6 | 1.039 |

## Arms and limitations

The first screen changed permutations in the decoder. Its improvement
was too small. The second tried the output pair with and without the
other changes. Only the store and reuse of the two row biases survived.
The proof screen repeats that decision with nine paired trials per
arm. Arm letters belong to their own kit. A is the original 64-slot
launch. In proof, B reverses the weight prefetch distance and P and W
use 16 and 32 slots per subtile on the same job list. E packs adjacent
results. These controls do not replan the entire layer for fewer slots.

Each trial uses the average of two A events and two events for the
alternative. The paired column takes the median of those ratios.
The strongest envelope uses the largest speedup of A, B, P and W
relative to A within a cell. Three cells lost to the envelope.
All 180 cells improved over A, 125 by at least 5% over that envelope.
The worst ratio to it was 0.956. At 1.039 on the longest K, the
aggregate falls below 5%. The archive includes the raw comparisons
for every board and every trial, including that model.

The output oracle checks every byte against A and also samples
independent FP64 results from raw blocks. There were 252 comparisons
per GPU with zero mismatches in the final run. The measured IQ4_NL
wrapper was local to the GGML32 unit. The branch moves the guard into
the common launch and uses the same paired epilogue for the codecs
in the companion archive. A check of the timed source cannot replace
a linked runtime or a full inference test.
