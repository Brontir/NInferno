# Recheck the IQ2_S prompt GateUp experiment

This package holds the raw paired times, compiler and check logs, source kits and data pins for the IQ2_S fragment-order GateUp change on top of c4a603922. No weights are bundled. See RESULTS.md for the decision and the limitations.

## Audit offline

Use Python 3.10+ and GNU coreutils from the directory containing this file.

```sh
sha256sum --quiet -c SHA256SUMS
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
```

The verifier checks every archived source digest, bank ID, size, shape, extracted tensor digest, logged check count, sample index, job count bounds and workload grid. It writes one row per GPU, workload and measured arm to stdout and prints per-arm summaries to stderr. Each row represents five exploratory or seven confirmation quartets. The two A and two candidate event times are averaged separately per quartet. The absolute before/after columns take medians of those averages. `paired_speedup` is the median of the per-quartet ratios. `vs_best` divides that speed by the best measured control ratio for the same cell, including A at 1.0. Small differences from dividing the displayed absolute medians follow from this pairing.

## Check the weight banks

All checkpoints are unsloth UD-IQ3_XXS. IQ2_S means GGUF type 22, 82 bytes per 256 weights. The exact revisions, byte ranges, chunk and tensor hashes are in the kit manifests. The proof uses all experts from one middle block per checkpoint, always top eight.

| Label | Model | Block | K × F × experts per half | Stored matched pairs | Activation |
|---|---|---:|---|---:|---|
| q3616 | Qwen3.6-35B-A3B | 16 | 2048 × 512 × 256 | 40/40 | SwiGLU |
| gemma | Gemma 4 26B A4B it | 13 | 2816 × 704 × 128 | 29/30 | GeGluTanh |
| ink | Inkling 2 Mini | 12 | 2304 × 1152 × 128 | 9/24 | Situ, 4 and 25 |

The Qwen GGUF has separate gate and up tensors. For the other two, split each expert into consecutive gate and up rows. `python3 verify_headers.py --public` optionally re-reads only the three pinned public headers and validates their digests, tensor locations, dimensions and bank counts. `python3 verify_headers.py DIR` works offline with `DIR/{q3616,gemma,ink}.gguf` containing at least the exact header prefixes.

## Reproduce the GPU runs

Linux, Bash, Python 3.10+, CUDA toolkit with nvcc and a native BF16 GPU are required. Replace 89 by 86 or 120a for the other tested architectures. Each pilot reads 171,966,464 bytes of public tensor ranges and the proof reads 552,173,568 bytes. Downloads use no credentials. Check the model licenses before retrieving weights.

```sh
for kit in screen followup proof
do
    mkdir "$kit"
    tar -xzf "kits/$kit.tgz" -C "$kit"
done
(cd screen   && bash run.sh 89 5 24801 > run.csv 2> test.log)
(cd followup && bash run.sh 89 5 24807 > run.csv 2> test.log)
(cd proof    && bash run.sh 89 7 28463 > run.csv 2> test.log)
```

To audit a fresh run, put its `run.csv` and `test.log` under a new `samples/PHASE/RTX_NAME/` in a copy of the package and run `python3 verify.py` there. Keep the archived samples separate.

### Pilot arms

The screen and followup use Qwen block 16 only. A runs the deployed 64-column schedule 5. W and P run the 32-column schedule 4 and 8-column schedule 3 on the same jobs. Both pilots use upstream generic MMA and the Down selector definitions, excluding the unrelated Down launcher. See `arms.cuh` inside each pilot.

* Screen B keeps the two-visit loop and changes the IQ2 selector only. C uses one visit with the original decoder. D, E and F use one visit and staged selectors for 64, 32 and 16 columns per CTA. G and H target three and four CTAs per SM at 64 and 32 columns.
* Followup retains D, E and H. I targets three CTAs at 32 columns. J stages activations as well. R and X specialize a plain SwiGLU epilogue for D and E. S stages activations at 64 columns. U and V combine staging with plain SwiGLU at 64 and 32. Followup compares to A and W. The fixed candidate for confirmation was I.

### Confirmation arms and checks

In the proof, B calls the production IQ2_S GateUp launcher. A runs the original schedule 4 or 5 selected for each 32- or 64-slot job. W runs the other schedule on the same jobs. P runs the 8-column schedule. A/W/P are existing register-MMA code paths. All use identical job lists and packed tokens per cell.

* The primary grid uses seven prompt sizes per real bank, with 2, 3, 4, 5, 8, 16 and 32 tokens per expert before top-eight replication. Each token gets distinct experts. Each draw chooses the first quarter of experts or all experts with equal probability. All primary cells include W and P.
* Uniform and balanced auxiliary routes compare B to A. The 36,864-token Qwen probe and synthetic K of 512, 1024, 1536, 3072 and 4096 include W. Activations and routes are deterministic generated inputs throughout.
* Each timing uses two warmups per graph, followed by alternating ABBA and BAAB CUDA event quartets of single-node graph replays. The candidate order is shuffled. No route planning, quantization or weight download is timed.
* Every arm must byte-match the entire BF16 output of A. Distinct fill patterns and guards test missed writes and overruns. A separate sampled scalar CPU check decodes the GGUF rows directly, with `1e-5 + 0.0042 × abs(reference)` allowance for the scalar oracle only. Additional untimed checks cover interleaved rows, bias, tails and a delayed dependency on SM90+. Rejection cases exercise unsupported geometry, stage, relocated experts, extra subtiles and split-grid overflow.

The proof calls the production helper and original templates directly. The public MoE test in the patch also exercises the normal operator path. It was syntax-checked only. The standalone numbers establish kernel behavior with real weights and generated routes. They do not measure a server or a complete model.
