# IQ3_XXS GateUp, integration check on 19b8d7187

This supplement follows the original folded-weight packet. Rebase parent is 19b8d718758e6b55b1252c43a250812dfc2e700d. The adopted wide prompt branch from #2521 stays first. The helper is eligible only for a native BF16 1 × 8 × 1 × 1 schedule, K2304, GateUp, whole 16-row tiles, one sub-tile and builds 80–89. Every other case continues through the original fallback. The prompt path uses schedules 4 or 5 with 4 × 1 × 1 × 4 or 4 × 1 × 1 × 8, disjoint from the helper.

Run from this directory. The clean source kit fetches only digest-pinned public GGUF ranges. No model bytes are included. Use 86, 89 or 120a to match the board. The samples use Linux CUDA 12.8.93 on sm_86 and sm_89, and 13.4.59 on sm_120a. When a host reports a different default in version.log, test.log records the actual compiler.

    python3 source.py /path/to/this/pr
    python3 verify.py > fresh.csv
    diff -u cells.csv fresh.csv
    mkdir fresh
    tar -xf rerun.tgz -C fresh
    cd fresh
    bash run.sh 89 9 64911 > run.csv 2> test.log

A is the stock narrow step_tile_kernel extracted from the parent and renamed for side-by-side testing. H uses the rebased production entry, with schedule 0. The comparison uses the same block 9 expert weights and 128 folded per-expert scale factors as the original release test, deterministic synthetic BF16 activations and controlled assignments with a new seed, matched ABBA graph timings, and full output, guard, routing, and sampled CPU FP64 checks. Each of four schedules of assignments exercises T1, 2, 3, 4, 6, 8, 12, 16, 32. Report plain scatter, skew, repeat together and relocation separately. Rows use the median of the ABBA ratios. Aggregate ratios are geometric means. Test 120a as a no-helper control. Timings concern narrow GateUp only.

The prompt check runs earlier than timing. Both the actual parent launcher (master.inc, symbol renamed for coexistence) and the proposal capture the *same* iq_prompt_up kernel from the shared, unchanged header. For width 32 at T35 and width 64 at T67, each of eight active experts gets one full job and one three-column tail. The second slice of the 64-slot full job must execute. Each captured graph has one node. The test verifies its function pointer (including Sets 1/2 and Parts 1/2), CTA and grid, then runs the graph, comparing the complete GateUp output, the intermediate BF16 gate Half, and the final Up Half. Guard regions use different sentinels. Combined GateUp also gets a sampled FP64 reference. This establishes unchanged routing and bytes on both prompt widths. It is not a wide-prompt timing claim. Master and proposal deliberately share the prompt implementation.

The source audit compares the parent and proposed CUDA entry and step headers, the baseline and all transitive src/include files. kernels.sha256 records the exact files used by the build. The generated registry, device feature stubs, scheduling harness, public range readers and test-only probe are local to the fixture. The repro is a focused CUDA TU. The full engine build and model-level testing are separate checks.
