# Replay the grouped A16 IQ3 GateUp partial K checks

Run `python3 verify.py >cells.csv` from this folder. One row per tested
cell goes to stdout. Summaries and any losses go to stderr. This reader checks the kit
hashes, sampled cells and trial numbering, GPU identity, precision comparison
counts and graph capture receipts before calculating speedups. Individual rows
below 1.0 are printed separately. Only the six primary groups in the confirmation
determine whether the 1.05× threshold was met on at least two devices.

## Archives

| Kit | Question | Scope per GPU |
|---|---|---|
| screen | Does the single-step loop work at two partial widths? | Synthetic inputs, three layouts, 78 partial groups and 9 same-kernel controls. |
| confirm | Does the production launcher select it safely and beat current A16? | 180 real and 180 synthetic partial groups, 30 same-kernel controls. |
| wide | Would the other stock eight-way split already be faster? | 90 real groups including deliberately concentrated assignments. |

The primary widths are K=2304 and K=2816. Each uses T=1,2,3,4,6,8,12,16,24,32.
A group is one combination of tensor layout, shape, assignment pattern, plane
location and T. File names use the card for convenience. Device names and
compute capabilities also appear in the logs.

## Reproduce the GPU checks

The replay needs Linux, CUDA 12.8 or newer, and a supported C++20 host compiler.
Use an empty working directory inside this folder. The fetchers issue byte-range
requests for the two pinned public tensors. Their manifests verify all chunks
and the emitted gate/up files. Neither those weights nor prompts are bundled.

```bash
sm=89  # 86 for Ampere, 89 for Ada, 120a for Blackwell RTX
mkdir -p replay/{screen,confirm,wide}
for kit in screen confirm wide; do
  tar -xzf "kits/$kit.tgz" -C "replay/$kit"
done
(cd replay/screen && bash run.sh "$sm" 7 85391 >run.csv 2>test.log)
(cd replay/confirm/gemma && python3 fetch_public.py)
(cd replay/confirm/ink && python3 fetch_public.py)
(cd replay/confirm && bash run.sh "$sm" 11 95417 >run.csv 2>test.log)
cp replay/confirm/gemma/{gate,up}.bin replay/wide/gemma/
cp replay/confirm/ink/{gate,up}.bin replay/wide/ink/
(cd replay/wide && bash run.sh "$sm" 11 35613 >run.csv 2>test.log)
for kit in screen confirm wide; do
  python3 verify.py "$kit" "replay/$kit" >"replay/$kit/cells.csv"
done
```

The optional local compiler check needs a checkout containing #2404 at
`9d6fd6d7e54cdea5f652d662ebcc8a2f867dbb47`. CUDA 13.4 was used for this
check. Supply a new directory for the cubins and disassembled objects.

```bash
python3 codegen.py --repo /path/to/NInferno --work code-check --arch 86 89 120a --jobs 2
```

## Interpretation

- For screen and confirm, A is the baseline direct or relocated eight-slot
  launch. F is the single-step implementation at partial K. At complete
  K=2048 and 4096 both arms launch the same kernel. The independent graph
  timings of those launches are a noise control, excluded from speedups.
- The confirmation invokes all three format launchers directly in the harness.
  The host fixture supplies build feature bits and the production schedule
  table. Guard checks use captured graph identity, including ineligible
  schedules and stages. Graph captures for those negative cases do not
  run kernels with invalid input dimensions.
- The wide kit adds W, stock schedule 7. It preserves the same eight-way K
  reduction but packs 32 slots per job instead of eight. Each trial mirrors
  all three calls and rotates the order across six permutations. Compare F
  with the faster of A and W within each trial. The actual engine's planner
  remains unchanged.
- Times use CUDA events over replay graphs, divided by the node count.
  Each side uses the arithmetic mean of its two calls in a trial. Per group
  take the median of paired ratios. For aggregates use the geometric mean
  across groups. Time columns show geometric means of the individual median
  times and can therefore differ slightly from the paired ratio.
- The Gemma 4 26B A4B UD-IQ3_XXS tensor is block 29, the one IQ3_S expert
  bank in this file, GeGLU-tanh. Inkling 2 Mini UD-IQ3_XXS uses block 9 and
  Situ caps 4 and 25. Fragment and natural layouts use the same raw Inkling
  tensor. Both banks have 128 experts. BF16 activations and top-8 assignments
  are synthetic. Spread interpolates the Gemma counts in
  `tests/fixtures/round_cost/expert_spread.json`. Scatter samples uniformly.
  Repeat deliberately concentrates assignments on eight experts.
- Correctness checks compare all output bits and protect both ends with
  canaries. Selected elements also use an independent scalar FP64 dot-product
  reference over packed inputs and scales. This is measured A16 GateUp work.
  Neither default-fast dispatch shares nor end-to-end throughput are measured.
