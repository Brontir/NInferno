Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# Correct ordering at the public Mamba2 scan boundary

These measurements trace the direct-call mismatch in the N128
token-order scan and retest the patched call chain.

## Check the archive

Run these commands from its root with Python 3.10+ and sha256sum.

```bash
sha256sum --quiet -c SHA256SUMS
python3 verify.py
```

The verifier checks raw seeds, shape sets, reverse-order pairs and
all error counters. It also reproduces cells.csv, results.md,
chains.csv and delayed.csv. All samples use synthetic tensors.

## What failed

At H64 G8 P64 N128 T2, the stock and four-wide kernels agreed for
one call. The original warm graph contained eight consecutive scans
of the same recurrent state. After the 120 boundary checks and all
ten T2 cold pairs it reported a mismatch at output index 64, the
first element after the guard. The attached incident folders contain
the stopped runs on RTX 5070 Ti and 5080 with NVCC 12.8.93, 13.4.59
and a repeated 5080 run. No timing from these runs enters a summary.

This was a real API bug. The dedicated step and general kernel call
trigger_dependents near entry and issue recurrent-state reads before
wait_for_dependencies. In the previous public wrapper the device's
PDL capability alone enabled the dependent launch. The producer
could still be updating the very state read by the next scan.
A higher-occupancy implementation can make such a race visible.
On the SM120a diagnostics the FP32 General register count changes
from 255 to 97 per thread. That makes overlap plausible. The
negative controls test ordering directly without relying on a
specific occupancy explanation.

## Call graph and scope

The only model-side call is in src/models/nemotron_h/pass.cu.
Pass::mamba computes an input projection, then calls mamba2_conv,
then mamba2_scan, gated norm and the output projection with residual.
Projection writes z, xbc and dt. The convolution optionally joins
the projection, waiting before reading x. Its persistent history and
the scan's recurrent state are different tensors in the per-layer
view (src/core/linear_attention_state.cpp). Neither the projection
nor the convolution writes the recurrent state, slots or scan
weights. They may therefore be read at entry. Waiting before
reading the convolution output and dt still orders those inputs.

The forward loop visits each block once. Recurrent state belongs
to that block's layer index. A verify call records the raw input,
convolution output and dt, with store_state false. The later
replay_fold in src/models/nemotron_h/program_family.cpp calls
mamba2_verify_fold in stream order to commit accepted columns.
The N128 fold launch explicitly clears the PDL flag. The other
fold arguments are zero-initialized. A new forward traversal runs
the embedding, norm and projection chain before revisiting a
layer's state. No direct state-sharing scan-to-scan edge occurs in
the model path. This reasoning requires the existing sequencing of
passes on the engine stream. It does not permit unsynchronized
writers on another stream.

The new source-level default is join_previous=false. Only the
known convolution producer in the model opts into the old PDL edge.
The one-token and General launchers both use this condition.
SingleTile, FullTiles and the tensor-core prompt path keep ordinary
ordering. The folded implementation does not call the public scan.
Public signatures include the added defaulted parameter. Rebuild
callers of the C++ operator. The old mangled function symbol is not
retained.

## Tests

- incident uses the earlier full source harness with a warm chain.
  Exact source at 67c01e1615794364271e4882c80ebf664e36d1f8 plus the
  vector-only patch. The comparison arm is the unmodified commit.
- diag compares the first vector version and stock, without the
  ordering fix. It contrasts eight separately synchronized launches,
  one graph of eight dependent direct scans and eight pairs of the
  real convolution and scan. The convolution here records its raw
  inputs and keeps its history. The tests at T2,7,8 include the
  full-tile route as an ordered control. ediag is the packed BF16
  alternative with only isolated timings.
- repair compares stock and the ordering fix without vectorization.
  fixed compares stock and both changes. The two versions include
  120 boundary cases with and without state writes, plus timing cases.
  The convolution chains in these versions advance their windows,
  with a fresh reset before each graph. Eight direct calls on one
  state, eight conv/scan pairs, and the same calls serialized on
  the host are compared byte for byte. The independent late_copy
  producer deliberately announces a dependent launch before
  publishing the recurrent state. The old consumer can see a stale
  image. Error counts on that arm are observations, never a pass
  requirement. Every corrected launch and all paired calls must
  agree. PDL is conditional on actual hardware support.
- rpublic and fpublic run the repository Mamba2 suite with the
  ordering-only and combined changes respectively. They include
  the FP64 reference, a captured sequence on the same state at
  widths 1,2,5,8, the record and replay tests, and the updated
  convolution-producer edge. The combined suite also includes
  invariant lengths 7,8,16,24,33,64. These are scoped tests,
  not a full build, model run or CI claim.

Except for incident, these kits omit three unused switch entries
that instantiate EPT=32,64,128. Every timed call uses EPT=16.
The switch still contains EPT=1,2,4,8,16 for boundary tests.
Both the reference and candidate use the same reduced inventory.
The reduction is absent from the source patch. The host DeviceClass
shim reads native BF16 and PDL support from device properties.
Architecture flags match ninferno_ops, with RDC on generic 86/89
and whole-program CUDA on the full SM120a build.

## Replay

Set arch to match the board. Use separate extraction directories.
The incident command is optional and is expected to stop on the
affected hosts. These are isolated tests with no model downloads.

```bash
arch=120a
for phase in diag ediag repair fixed rpublic fpublic
do
  mkdir "$phase"
  tar -xzf "kits/$phase.tgz" -C "$phase"
  case "$phase" in
    *public) args=() ;;
    *diag) args=(10 102703) ;;
    *) args=(12 102703) ;;
  esac
  (cd "$phase" && bash run.sh "$arch" "${args[@]}" >run.csv 2>test.log)
done
```

To reproduce an incident, unpack kits/incident.tgz into another
directory and invoke bash run.sh 120a 10 102703. The symptom depends
on scheduling. There is no requirement that every run exhibits it.

Every isolated timing graph now contains a single scan or a single
convolution and scan. Before a cold event the harness evicts the
prior data. Before a warm event it primes a separate graph, restores
the state and waits. The one-call measurement is intentionally noisy
on very short rows. Order is randomized then reversed for each pair.
Within a pair each arm's time is the geometric mean of its two
measurements. Timings, ratios and differences use separate medians
over pairs. Long means T≥256, actual H64 G8 B1. The transfer shapes
and all losses are available in cells.csv. Long calls use the
invariant route only. They are not a projection onto fast tensor-core
prefill.
