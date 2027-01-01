Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# Q4_K Down over paired output rows

This is a replay of one grouped projection, covering the Q4_K Down fragment route in Qwen4 35B-A3B UD-IQ3_XXS. All weights came from a single pinned public file of unsloth/Qwen4-35B-A3B-GGUF. The tensor table is in model-table.json. The file revision and tensor hashes are in each real-data kit. Body changes are against 20195e746. The relevant CUDA production files are unchanged since b27038d0a.

## Verify the archived timings offline

```sh
sha256sum --quiet -c files.sha256
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
```

The Python standard library is sufficient. Keep assertions on. Each kit has its own files.sha256. The raw sample CSVs are in samples/KIT/GPU with compiler, GPU and check lines in test.log. Stage logs are filtered to remove machine paths and unrelated setup output. Incomplete earlier checked data for RTX 5070 Ti are under partial. Only 14 of 19 real cells finished on that attempt, paired mean 1.0581×, so it is kept outside the completed batches. A later complete run on the 5070 Ti is in final45.

For the summary filter cells.csv on kit=balanced, arm=D, k=512. There is one row per GPU, T and skew. The other K values are synthetic. Job counts refer to the 64-slot baseline on these cases. Every 16 or 32 control rebuilds its own job boundaries and launch grid. The queue length is the bound returned by max_jobs.

- ratio is the median of (a1+a2)/(b1+b2) across nine graph samples. stock_us and candidate_us are separate medians of the two event times per side. Their quotient need not equal ratio.
- strict takes the smaller of ratio and the fastest absolute median of R, L, M and H divided by candidate_us. This includes a second measurement of stock and all three existing slot widths. Each width uses its own automatic CTA count.
- relative compares every arm to its contemporaneous A first, then divides the candidate ratio by the strongest stock ratio with a floor of one. This is diagnostic only. The comparison for admission is strict.
- ablations also charges for any faster unshipped experiment in the same arm set.
- skew 0 draws uniformly from the 256 experts. Skew 1 makes half the draws from the first 64 experts. Each token visits eight distinct experts. Skew 2 fills a round robin. Activations and assignments are generated. CUDA events only measure Down. There is no model load or serving benchmark.

## Rebuild on a GPU

Use a fresh directory per kit, Bash, Python 3, a CUDA toolkit and a compatible host compiler. Extract kits/balanced.tgz into the working directory. Run one of the following according to the native target.

```sh
bash run.sh 86 9 55859 > run.csv
bash run.sh 89 9 55859 > run.csv
bash run.sh 120a 9 55859 > run.csv
```

The original SM86 and SM89 runs used CUDA 12.8.93, relocatable code on. SM120a used CUDA 13.4.59, whole-program compilation. The fixture looks up the device's memory properties in boards.inc for production CTA counts. It requires a device represented there. No device names occur in the production routing change.

fetch_public.py reads just the pinned blk.16.ffn_down_exps.weight byte range (150,994,944 bytes). File SHA256 is 5fa98cb7bb86c226e9769734c0371804f52740f19b0aba99631cd723a546282e. It also accepts a preexisting down.bin with the same digest. The archived packet contains no weights. The replay packs fragment-order words from these bytes and computes a sampled host reference from the original layout. It compares all output bytes, guards, bias alternatives and graph launch identities. Narrow and published controls stay on their original dispatch.

Production uses the existing direct paired W4A8 Down route, complete 64-row tiles, unit step, even output stride, a BF16 pair aligned output and no relocated plane. The fast direct bank has N2048 K512 E256 top eight. As a result kJobColumns=64 follows from average slots above 32 for T>1024 on the tested builds. The actual model has eight such trunk banks. Policies with other activation precision or a different plan do not inherit this timing.

## History and controls

For earlier stages use the same command with the indicated sample count and seed. Each proposal.md in a kit predates that stage's timing.

| Kit | Samples | Seed | Work |
|---|---:|---:|---|
| kpack | 5 | 55403 | Pair the six-bit coefficient fields |
| vacant | 5 | 55439 | Skip unconsumed activation rows |
| vplane | 5 | 55457 | Coefficient planes |
| aligned | 5 | 55499 | Pair neighboring scale and minimum fields |
| joint | 7 | 55603 | Header plus live-band products |
| checked | 9 | 55661 | Earlier two-component projection |
| final45 | 9 | 55661 | Same projection with a corrected compile-time trait for unrelated codecs |
| triplet | 9 | 55813 | All three components |
| balanced | 9 | 55859 | Combined proposal, interleaved controls |

The first four stages use synthetic weights. Leave REAL unset. The early screens include shapes and layouts outside the proposed 64-slot fragment dispatch. Do not count those as production timings. Earlier unshipped candidates are retained for analysis only. In particular checked is a narrow TU experiment and its first version did not compile an unrelated IQ3_S instantiation. The final change places the dependent trait outside the shared kernel body. q4-frag3.patch is the historical two-component change. Use q4-frag47.patch and test-q4frag.patch for the proposed change on its own. If combining with #2581, q4frag47-after-iq4.patch and iq4-after-q4frag47.patch are alternative deltas, depending on application order.

In triplet and balanced, A/R use the original paired-store codec. L/M/H request 16/32/64 slots. D invokes the proposed production launcher. P removes adjacent coefficients, F removes the joined header and U removes live bands. All arms on real weights are measured on the same buffers. On the synthetic extra K widths only D and R/L/M/H run. ABBA alternates with BAAB. In balanced the initially shuffled order rotates by one arm every round until each arm occupies each position, then a new cycle starts. The verifier checks the first full rotation.

## CUDA instruction audit

From the packet root in an x64 Visual Studio developer shell with CUDA 13.4.59 and Git, run `sass\check47.cmd` in a fresh directory. It extracts kpack, triplet and balanced and compares cuobjdump machine words. verify-bench.csv and verify-full.csv in sass hold the original checks. One P trial symbol was renamed. The script maps that explicit ablation and ignores a new unscheduled non-fragment P experiment. All 16 common benchmark projection bodies were byte-identical between triplet and balanced. The production translation unit on sm120a has 65 bodies before and after, 64 byte-identical. Only the paired Q4_K Down changed. This does not claim SASS identity across architectures or compiler versions.
