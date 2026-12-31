# A16 IQ3_S GateUp · review and reproduction

This compares the single-step IQ3_S GateUp with the existing eight-warp, one-subtile A16 implementation. It builds on the split-K reduction in #2396. The IQ3_XXS path retains its paired loads. No throughput result for a served request is implied.

## Read the data

[The format map](layers.json) covers all 40 main blocks and the separate prediction block of Qwen4 35B-A3B UD-IQ3_XXS at revision e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda. Use `python3 verify_mix.py /path/to/first-shard.gguf` to check the pinned header. Blocks 8–39 use GGML type 21 for gate and up. [The manifest](manifest.json) selects both tensors in block 8. Activations and assignments are generated. Actual uses these Qwen4 weights. Wide uses generated tensors of K4096 and F384. No model bytes are included.

* [Initial screen](initial) tested compact codebook staging and split-K reduction. [Paired-load confirmation](paired) reproduced a loss on 5090 when experts repeated, despite gains elsewhere. A paired CTA had 136 bytes of local spill loads and stores on that build.
* [Follow-up screen](alternatives) considers changes in residency, ordering and the number of live K steps. R is the single-step variant. It keeps both K steps in the same warp in their original order. Only one step is live.
* [Final trials](raw) use a fresh seed. A is the existing stock kernel and F calls the updated production launch function included in the test translation unit. Captured launches check a positive case and eight exclusions. On capable devices the harness uses programmatic dependent launch, including a delayed producer in the correctness checks. It supplies test implementations of the device, schedule and CUDA status helpers.
* [Final results](cells.csv) include both direct and relocated banks. Routes marked spread use top-8 assignments with the number of distinct experts based on the repository's expert_spread fixture and interpolation. Scatter uses a uniform pool of 256. Repeat uses the same eight experts. Timed runs compact expert IDs for physical bank rotation. Correctness tests include gaps. The primary group uses actual weights, direct banks and spread at T1, 2, 4, 8, 12, 16, 24 and 32. Additional cases extend through T272.
* For each cell the kernel measurements in microseconds are medians of 11 same-arm pair averages from ABBA or BAAB. Speedups are medians of paired before/after ratios within a cell, aggregated as geometric means across widths. The global distribution is a test matrix, not a weighted model estimate.

## Verify the final data offline

Use ordinary Python 3 with assertions enabled. Logs under each run keep device, route, check counts and outcomes. The summary on stderr groups all 14 widths. Filter the CSV for the primary group described above.

```sh
sha256sum --quiet -c SHA256SUMS
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
```

## Repeat the experiment

Use Linux with a CUDA 12.8 toolkit and Python 3 in a fresh scratch copy. Set arch to 86, 89 or 120a. The fetch checks 32 byte ranges of the first public shard plus both whole-tensor SHA-256 digests, downloading 220 MiB.

```sh
set -eu
arch=89
python3 fetch_public.py
replay() {
  name=$1
  samples=$2
  seed=$3
  mkdir "$name"
  tar xzf "$name.tgz" -C "$name"
  (cd "$name"
   ln -s ../gate.bin ../up.bin .
   bash run.sh "$arch" "$samples" "$seed" gate.bin up.bin >run.csv 2>checks.txt)
}
replay release 11 31027
python3 release/report.py release/run.csv
```

To repeat the exploratory steps in the same shell run `replay screen 7 69157`, `replay paired 11 47561` and `replay alternatives 7 41783`. The screens and the rejected paired implementation are retained for review only. The draft uses the release implementation.

For a machine-code comparison, run `python3 verify_codegen.py --repo /path/to/checkout --arch 86 89 120a` with nvcc and cuobjdump on PATH. The local repository must have the #2396 head commit. The script compares the original translation units and the source changes contained here using temporary copies of the tracked files.
