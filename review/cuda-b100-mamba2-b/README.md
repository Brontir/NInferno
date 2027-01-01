Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# Single-copy B in the 32-token Mamba2 scan

The production change is relative to commit 67c01e1615794364271e4882c80ebf664e36d1f8.
It keeps the existing chunked-scan dispatch, and removes the second
copy of B from shared memory. The consumer reads the original B using
`ldmatrix.x2.trans`. The transposition happens in the load. MMA order,
two-term BF16 split, FP32 accumulation, store conversions and output
layout all stay the same.

## Model geometry and reach

`src/models/nemotron_h/pass.cu` allocates the convolution result as
BF16 [inner + 2 G N, T]. The projection row is [z, xbc, dt], so the
step tensor is a slice starting at inner + conv_channels with the
projection stride. For Nemotron 3.5 Lightning 30B this gives 64 heads,
8 groups, P=64, N=128, 4096 inner channels, 6144 convolution channels,
and the dt slice at 10240 of a 10304-element column. The model carries
FP32 state. The geometry is the one used by the in-tree Nemotron tests
and decision 443. The 23 layers factor is from that decision.

`mamba2_scan` calls `launch_chunked_scan` only with no dt record
and a successful `chunked_scan_admits` for prefill, no invariant
routes, native BF16 tensor cores, N128 P64 and at least 32 tokens
per row. A token step, the verification pass, replay, the exact
profile and RTX 20 thus see no change.

## Verify the archived results

From this packet's root, Python 3.10+ and the standard library suffice.

```bash
sha256sum --quiet -c SHA256SUMS
python3 verify.py
```

The script verifies the hashes, sample shapes, hardware-specific logs,
seed, round count, reversed order, medians, tables and public test pass
markers, then compares results.md and cells.csv with the recomputed
bytes. `cells.csv` includes the irregular and multi-row shapes the
compact summaries omit. Execution logs are in samples/<phase>/<gpu>/.
The individual kernels can be rerun separately.

## Replay

Each kit includes its source files and checksums. Compile and run on
Linux in separate empty folders. Set `arch` to 86, 89 or 120a. Builds
use -rdc=true for the generic builds and -rdc=false for the full
Blackwell build, since src/ops/mamba2/sources.cmake places both
translation units on ninferno_ops. See cmake/NInfernoTargets.cmake.

```bash
arch=86
for phase in pilot group wide held public
do
  mkdir "$phase"
  tar -xzf "kits/$phase.tgz" -C "$phase"
done
(cd pilot  && bash run.sh "$arch" 8 102367 >run.csv 2>test.log)
(cd group  && bash run.sh "$arch" 10 102401 >run.csv 2>test.log)
(cd wide   && bash run.sh "$arch" 8 102469 >run.csv 2>test.log)
(cd held   && bash run.sh "$arch" 12 102533 >run.csv 2>test.log)
(cd public && bash run.sh "$arch" >run.csv 2>test.log)
```

Use kits/held.tgz on every toolkit. The initial held_v1.tgz harness
had a CUDA 12.8 parser failure at the C++ ternary selecting a dtype.
The second kit spells that same compile-time choice with if constexpr,
without changing either production translation unit. Failed compilations
are excluded from the timing tables.

The pilot, group and wide kits call extracted kernels. To audit each
generated header, rerun `python3 transform.py` in the extracted kit
then check `sha256sum -c files.sha256`. All kernels use eight warps,
two resident CTAs in the launch bound, identical dynamic shared memory
except for the removed B scratch and the padded control. The cold
variant scrubs at least twice L2 or 128 MiB before a single graph
launch. Warm runs prime first and time 2, 4 or 8 calls in a graph.
State is restored outside events to the same initial values for each
arm. Inside repeated graphs the state advances as on successive calls.

Each randomized arm order is reversed for the next repetition. Take
the geometric mean of each arm's two samples within each pair. The
time, speedup and saved time reported per case are **separate** medians
of those times, paired ratios and paired differences. They need not
coincide algebraically. Aggregate speedups are geometric means across
cases. Outliers, losses and rejected designs are retained.

- `stock` is the current tensor-core scan, decision 443.
- `b` loads B in either orientation from one copy. `bp` launches this
  same kernel with the original 43,264-byte reservation, isolating
  footprint from store removal. The candidate uses 35,072 bytes.
- `x` stores X and the scaled state factors in token-major order, then
  uses transposed loads for X. `bx` combines B and X.
- `bxy`, `bxm`, `bxym` add warp-fragment transposes to the output, the
  mix factors or both. These are exploratory.
- `bv`, `bd`, `bxv`, `bxd`, `bxvd` try 16-byte aligned source
  vectors (v) and dual BF16 high/low conversion (d). Only the wide
  probe requires aligned columns. It uses padded multiples of 16 for
  its nonstandard shapes. The deployed change adds no such condition.
- `ship` in held is the actual proposed translation unit including
  its launcher. The before TU differs from master only in the two
  externally linked host function names, to permit a single binary.
  The timed sites call the original and proposed launchers. Their
  admission functions must both accept each shape. The harness also
  verifies negative admission under invariant routing, outside prefill
  and at 31 tokens. Its extra checks cover all three state types, tails,
  inactive slots, no-store mode and guards. The public kit compiles the
  in-tree test, both proposed Mamba2 translation units and the core
  tensor helpers, with a slim DeviceClass provider backed by
  cudaGetDeviceProperties for PDL and native BF16. It runs the public
  operations including their usual FP64 oracle and an exact new sparse
  B/C case across two chunks and a one-token tail.

## Instruction check

The separate codegen tables come from the complete chunked.cu files
on Windows. Compile old and new with the respective architecture and
RDC flags above. Run `python3 sass.py old.obj new.obj 86` with matching
cuobjdump on PATH, replacing 86 as appropriate. The SHA column hashes
the ASCII encoding words of each entry. Code generation changes with
toolkit and target. The key check is sixteen fewer scalar half stores,
eight transposed x2 matrix loads in place of plain loads and all 44
original MMA instructions on each tested target and state type.

All GPU timings use generated inputs. Throughput over a complete model,
networking and host-side processing were not measured.
