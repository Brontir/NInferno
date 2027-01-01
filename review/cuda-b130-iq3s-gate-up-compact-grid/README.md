Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# IQ3_S grouped INT8 GateUp with 16 and 32 slots per job

Base 2727af5839946619ad7cd9c51e4bc0475e9b242f. Source-only reproduction, released without weights. Read the proposal in each kit before using the data. The first two screens were built from 8a54a60bd. The relevant MoE and generic files did not change between the two bases. Only the last kit uses the actual submitted production launcher.

## Workload and reach

* The public GGUF is unsloth/Qwen4-35B-A3B-GGUF, UD-IQ3_XXS, revision e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda. The tensor table in table.json shows all 32 gate/up pairs at blocks 8 through 39 stored as type 21, dimensions 2048 × 512 × 256. The first eight blocks use type 18. The two real-weight runs replay block 8 only. Their fetcher checks hashes for 32 ranges (220 MiB total). Both dimensions and tensor type come from the GGUF metadata. The bank and column convention are also checked by decoding raw records on the CPU.
* On Qwen4, src/convert/gguf_model.cpp map_qwen4exp exposes per-expert slices, src/convert/qwen4.cpp groups gate and up rows in that order, and src/convert/expert_layout.cpp leaves IQ3_S in published order. src/models/qwen3_5/execution/prepare.h passes gate/up in that order to prepare_moe_weights. In src/ops/weight_input.cpp a contiguous pair becomes one bank and sparse_moe_admits excludes IQ3_S. Stage::GateUp consumes the concatenated bank.
* Consider device-resident weights, default auto layout, grouped INT8 allowed (fast prompt with an A8-admitted bank). In src/ops/moe/moe.cpp wide_call and plan_for begin a prompt of at least 17 tokens at 64 columns. w4a8_bank_refusal checks the policy, codebook and whole 32-value activation groups. moe_wide_step(IQ3_S, true, false) returns zero in moe_wide_formats.h, even after decision 470. Thus on SM12 the FP16 path leaves GateUp on grouped INT8. Block 8 Down (type 23, IQ4_XS) also stays off FP16. Even in blocks where Down itself takes FP16, prefill_fp16_authority resets the width only when *both* stages use FP16.
* with_wide_tiles uses the mean slots, T × 8 / 256. Through 12 this gives 16-slot lists (T=17–384), then through 32 it gives 32-slot lists (T=385–1024). Longer calls on this model retain the 64-slot adaptive body. The replay builds the same cuts in expert order, uses max_jobs to size the grid, checks job_total and includes partial and empty jobs. It invokes the launch guard from moe_w4a8_codebook.cu, independent of the model loader and router. The guard checks Stage::GateUp, job width, one subtile, no relocated planes, automatic CTA target and native BF16. The captured function, block size, dynamic shared bytes and single node are checked for every timed L. The verifier checks loaded weights, widths, timings, sample counts, correctness status and compiler reports.
* Capacity matters. The main GGUF shard alone is 17,301,864,544 bytes excluding the separate PLE table. A full deployment on 16 GiB cards can trigger automatic expert offload under decision 469. Treat the smaller cards as tests of a resident bank. No full model was loaded, even on the RTX 5090.
* The change applies to any admitted job list of these widths on the SM12 builds. This proof targets Qwen4 prompt chunks in the above interval. No benefit is claimed for arbitrary other shapes, a specific conversation, CPU expert offload, normal full chunks of 2048 or 4096 tokens, or the A16 invariant profile. Standard SM86 and SM89 take the FP16 GateUp route. Benchmarks include the GateUp kernel alone. The prompt, router, quantizer and Down are outside the timer.

## Controls and checks

An arm shares its exact assignments, activation codes, weight pointers, output pitch and job list with the reference. The synthetic rows are deterministic BF16 values prepared with launch_moe_w4a8_quantize. Profile 0 selects eight distinct experts without replacement, 1 biases half the choices toward the first quarter of the bank and 2 cycles through experts in order. These are generated assignments and activations, not captured model states.

* A and R invoke the previous width-specific stock launcher with unrestricted shared memory (zero memory-clock facts). P launches the corresponding direct tile. B forces the shipped 64-slot adaptive body on the same short lists. This tests the short half of that implementation without recutting jobs.
* M and N request the stock 4- and 3-CTA targets at width 16, both request 2 at width 32. Together with A/R they cover all outcomes of moe_w4a8_ctas. The wrappers have their own CUDA function identities to isolate preferred shared-memory carveout settings. The repetitions are conservative timing controls.
* In the screen W exchanges activation indices only. S stages the compact dictionary with stock scheduling, X adds exchange, L stages it with late decode, Y adds exchange to L, G adds a sign table and T changes scale scheduling. The real-weight screen also tests forced carving on the compact version (U). L was frozen before f61 and all final cells are retained. The screen predicted 3–10% for W16 and 6–15% for W32. W16 gained more. The exchange-only screen gave 0.954× with 46 losses out of 48, and forcing the carveout on the compact variant gave 1.029× with 36 losses out of 117. Neither shipped.
* Every arm is compared byte-for-byte against A with opposite initial fill and two guard regions. The shared decoder checks the XOR identity for each dictionary byte. An independent dot from raw weights samples rows and job edges (absolute + relative tolerance 1e-5 + 0.0042 × |reference| after the nonlinearity). f61 adds check-only synthetic H2816 F704 interleaved rows with bias, and verifies rejection of other stages, widths outside the supported set, forced targets, multiple subtiles and relocated data.
* Timing uses CUDA events around a single captured launch after two warmup pairs. Arm order is shuffled per T. Each paired sample is ABBA or BAAB on alternating samples. For each cell, take the median of the two-launch averages for each arm. The before column is the fastest control median. The after column is L. The strict ratio is the smaller of this fastest control divided by L and the median paired A/L. Thus the geometric means of the before and after times can differ slightly from the strict ratio. All measurements have equal weight within a group.
* The new dynamic shared allocations are 15,872 and 29,696 bytes. The local Windows CUDA 13.4.59 check compiled the full codebook translation unit and compared binary .text sections. All 136 existing entries were unchanged. The two added sections match the benchmark build on the same compiler, 33,664 and 47,104 bytes. The Linux replay logs report 128 registers and zero stack or spills. These checks do not substitute for a linked server run.

## Reproduce

From the unpacked review packet with Python 3.12 and CUDA 13.4.59 on sm_120a (cmake/NInfernoTargets.cmake uses whole-program compilation with NVFP4). Allow public byte ranges from huggingface.co for the two real-weight runs.

```bash
sha256sum --quiet -c files.sha256
python3 verify.py > out.csv
cmp cells.csv out.csv
python3 report.py
for k in s61 r61 f61; do mkdir -p "$k"; tar -xf "kits/$k.tgz" -C "$k"; done
(cd s61 && bash run.sh 120a 7 59219 > run.csv 2> test.log)
(cd r61 && REAL=1 bash run.sh 120a 7 59263 > run.csv 2> test.log)
(cd f61 && REAL=1 bash run.sh 120a 9 59321 > run.csv 2> test.log)
```

The samples folders retain raw timings. Test logs retain the compiler version, ptxas data, device, widths, weight sizes, validation counts and completion marker. Use the unmodified base checkout to repeat the optional native code check with nvcc and a host compiler available. On Windows use the VS developer command prompt.

```bash
python3 check_codegen.py /path/to/base
```

The in-tree test uses 12 experts and 4 choices to hit both sides of each cut with a small allocation. It checks the plan and public Op against the stock path selected via set_w4a8_ctas(0). After applying the patch and building ninferno_moe_test, run on SM12:

```bash
NINFERNO_TEST_MOE_CASE='iq3s narrow lists' ninferno_moe_test --part fp16
```
