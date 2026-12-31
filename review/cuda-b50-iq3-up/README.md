# Non-gated IQ3_XXS Up

The base is Brontir/NInferno #2404 at 9d6fd6d7e54cdea5f652d662ebcc8a2f867dbb47.
The probe includes the production helper and a narrow standalone launch fixture.
It checks raw GGUF operands against sampled FP64 dots. The GPU comparison covers
the whole output and guards. Production qualification still needs the integrated
MoE test and served requests. No model or credential is stored here.

## Offline check

Run in this directory with Python 3.11 or later.

```sh
sha256sum -c SHA256SUMS
python3 verify.py > recomputed.csv
cmp cells.csv recomputed.csv
```

The checks include the kit manifests, tensor identity, trial counts and
correctness receipts. Inspect the GPU event quartet in each run.csv for
individual timings. test.log contains compiler output and checks.

## Reproduction on a GPU

Use an empty directory for each kit, CUDA 12.8 and Bash. Set arch to 86, 89 or
120a as appropriate. The fetcher reads the pinned block 1 expert tensor from
the public Pirola GGUF using checked byte ranges. It needs approximately 283 MB
of downloaded model data. Use the same extracted directory for both commands
of a single kit.

```sh
arch=89
mkdir screen proof
tar -xzf kits/screen.tgz -C screen
tar -xzf kits/proof.tgz -C proof
(cd screen && python3 fetch_public.py && bash run.sh "$arch" 7 54169 up.bin > run.csv 2> test.log)
(cd proof && python3 fetch_public.py && bash run.sh "$arch" 9 84671 up.bin > run.csv 2> test.log)
```

The screen compares one, two or three runs in flight. The proof uses a fresh
seed and the production single-step helper (B). A is the original eight-slot
split-K plan. W measures the 32-slot schedule with eight K warps on the same
job list. That comparison does not price rebuilding the jobs. primary_vs_best
divides the paired A/B ratio by the larger of 1 and A/W. Equivalent layouts
are separate repetitions, never additional models. Each paired sample averages
its two measurements of an arm before taking the ratio. Report medians per
cell and geometric means over the 26 spread combinations of layout and T.

The timed graphs are stream-ordered. Additional untimed checks use gapped
buffers and dependent launches where supported. Outside the primary set,
inspect relocated weights, uniform assignments, repeated experts with warm
data, and synthetic K at 1024, 2048, 3072 and 4096. Timings describe isolated
Up calls with synthetic activations and routing. Compare arms within a device
and a run. The GPU clocks are not locked across different machines.
