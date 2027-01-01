Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

## Keep private DeltaNet solves in warp registers

Targets the chunked prompt recurrence at 67c01e161, including the paired clipped FP16 state from #2486. Qwen4 and Qwen3.6 35B-A3B provide the 16/32 head case. The larger value-head geometry uses 16/48. Only the existing private 32- and 64-value schedules change. The selector, prompt preparation and token-serial recurrent kernel stay as they are. Invariant routes bypass this scan.

| GPU | H32 T4096 cold µs, base → here | H32 live / best | H48 live / best | Worst live private |
|---|---:|---:|---:|---:|
| RTX 3090 | 499.20 → 463.36 | 1.0725× / 1.0670× | 1.0540× / 1.0540× | 1.0000× |
| RTX 4060 Ti | 559.62 → 539.65 | 1.0475× / 1.0475× | 1.0352× / 1.0352× | 0.9613× |
| RTX 4080S | 406.22 → 376.83 | 1.0683× / 1.0598× | 1.0531× / 1.0531× | 1.0000× |
| RTX 5070 Ti | 294.91 → 270.34 | 1.0818× / 1.0477× | 1.0026× / 1.0026× | 0.9667× |
| RTX 5080 | 292.70 → 268.29 | 1.0789× / 1.0536× | 1.0062× / 1.0062× | 0.9826× |

FP16 state, generated inputs with real launch dimensions. Each pair of ratios is the geometric mean for T256, 513, 1024, 2048 and 4096 over both cold and warm graphs. Live compares to the released launch, best to the fastest of all six stock schedules matching both output and state bytes for that case. The candidate always uses the existing selector. At T4096 and 32 heads the 3090 saved about 36 µs per recurrence, or roughly 1.1 ms for 30 serial calls by multiplication. No model or preparation time is included.

Of the 100 long comparisons, 60 reached 1.05× against the selected launch and 56 against the fastest matching one. The 4060 Ti at H48 T256 cold was the only slowdown there at 0.969×. H48 on both Blackwell boards was essentially flat. Across all state types, short calls and extra head counts, 21 of 374 selected private comparisons were below parity. Worst was 0.961× at H48 T129 cold on 4060 Ti. A forced private DV32 on the 5080 at FP32 H32 T65 cold fell to 0.926×. That launch was not selected.

### Why

One private warp owns every row of each 16 × 8 tile. Pass the four FP32 residual elements directly to the solve, then feed the solved fragment to the output and state update. Two shuffles per pair assemble the required TF32 B columns. Reuse transpose_values for the BF16 state inputs. This retains the products, rounding, saturation and order of each MMA. No additional mapping, metadata or architecture policy.

Shared memory drops from 25,344 to 23,296 bytes at DV32 and 29,440 to 25,344 at DV64. The 32-value FP16 kernel could now host four instead of three CTAs on the tested Ampere and Ada GPUs. Keeping the old reservation in a timing control preserved much of the speedup, so occupancy alone would be a poor explanation. A first version perturbed code generation in other schedules. The final patch keeps all 12 non-private specializations instruction-identical on sm_86, sm_89 and sm_120a in separate full translation-unit builds.

### Checks

Every timed arm compared all output and state bytes, including surrounding sentinels. Extra checks covered saturation at a chunk boundary, all 16-bit state patterns, alternate state types and in-place updates. The in-tree case uses one-hot keys and exact integer replacements over 33 tokens. Each output row and final FP16 state column has an independent expected value. A compact build of the public operator and both clipping and replacement checks passed on RTX 3090, RTX 4080S.

## Reproduce

Run python3 verify.py from the archive root. It checks every hash, seed, expected shape, round, reflected order, eligibility and timing summary. See cells.csv for all arms, including forced schedules and losses. Use a fresh Linux subdirectory for each source kit. Set arch to 86, 89 or 120a. Builds use -rdc=false for all targets, as the operator does. The final runs used CUDA 12.8.93 on sm_86 and sm_89 and 13.4.59 on sm_120a.

    arch=86
    confirm=confirm2
    if [ "$arch" = 120a ]; then confirm=confirm; fi
    for cmd in "pilot 8 103381" "$confirm 8 103897" "final 10 104237" "public"; do
        set -- $cmd
        name=$1
        shift
        mkdir "$name"
        tar xzf "kits/$name.tgz" -C "$name"
        (cd "$name" && bash run.sh "$arch" "$@" >run.csv 2>test.log) || exit 1
    done

Pilot uses old arm 0, direct residual 1, direct Delta 2 and both 3. Confirm and final use old 0, combined 1 and combined with original shared allocation 2. Confirm2 inserts whitespace at two ternaries rejected at compile time by CUDA 12.8, before timings. The first confirmation helped isolate the shared allocation but also changed the non-private codegen. Final is the isolated patch with a fresh seed. Full translation-unit disassembly is summarized under codegen. Run python3 sass.py old.sass new.sass 86 on cuobjdump -sass output with the appropriate target label.

The timing harness uses production preparation once per case. It directly instantiates each current recurrence tile and each proposed tile, then reconstructs launch eligibility using production value_tile and the device SM count. Private DV32 requires more blocks than SMs and DV64 also qualifies above two chunks on these async-copy architectures. The same maximum dynamic shared setting permits both reservations. All launch sizes use the actual per-kernel structure size except the explicit padding control. Graph timing excludes setup, comparisons and reset. Cold calls follow a sweep of at least twice L2. Warm calls measure seven launches up to T64, three up to T256, one above. Each randomized round is followed by the reverse order. A pair time is the geometric mean of its two launches, a speedup is the median paired ratio. Best is chosen by median pair time among equivalent old launches, separately per shape and cache condition.

Public compiles the changed recurrence translation unit, preparation, public dispatch, repository clipping and new replacement checks. A single-device support shim reads device properties and skips the product's separate device admission check. The compact executable runs the focused tests only. Apply full.patch at 67c01e1615794364271e4882c80ebf664e36d1f8 to use the normal repository build. No model weights or prompt text are included.
