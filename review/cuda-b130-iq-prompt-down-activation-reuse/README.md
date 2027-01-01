Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# Two row tiles per warp in the IQ prompt Down

Target revision ed4406f4e65e5543b89f468d46144db6d899b633. The original replay kits were frozen at 0d77e540047a21c940d3b6f7c04d5eec3e916f86. A separate compilation comparison covers the updated include closure. The newly added IQ3_XXS GateUp path at K=2304 cannot intercept the grouped Down path. The production patch and regression test are at the root of this packet. Public replay kits contain source, pinned manifests and range readers only.

## Replay

From the extracted packet, on a machine with Python 3 and a GNU shell, run

    sha256sum --quiet -c files.sha256
    python3 verify.py > rebuilt.csv
    cmp cells.csv rebuilt.csv

The verification script needs no GPU or network. For a CUDA reproduction, repeat in a fresh directory per kit. Replace 86 by 89 or 120a to match the device. Run with a GPU that can hold the weight bank and generated buffers. Fetching the two real banks requires about 189 MB.

    for name in q2rmma q3rmma
    do
        mkdir "$name"
        tar xzf "kits/$name.tgz" -C "$name"
        (cd "$name" && bash run.sh 86 8 57131 > run.csv 2> test.log)
    done

The additional holdout on RTX 5080 and RTX 5060 Ti uses 57557 instead of 57131. It scored 1.103× IQ2_S and 1.145× IQ3_XXS on RTX 5080, and 1.091× IQ2_S and 1.090× IQ3_XXS on RTX 5060 Ti. The other five boards averaged 1.292× and 1.132× respectively.

Use 7 samples for the discovery kits. The seeds were 56303 for frag52, 56311 for delta52, 56713 for vary52 and 56909 for iq2span. Each source kit retains its own forecast. The pilots exposed a regression from unrolling two visits on some devices. For instance G in delta52 scored 0.982× across 132 cells. Varying the active column width while sharing activations gave 1.120× in vary52 for M, and using the existing IQ2_S paired decoder in iq2span V gave 1.240×. One delta52 range retrieval failed before that machine executed the benchmark. The archive has every successful pilot and all losses.

## Actual scope

The bank inventories come from public GGUF headers. IQ2_S appears in 24 of 40 trunk Down banks of Qwen4 35B A3B UD-IQ2_XS. The raw sample here is block 12. IQ3_XXS appears in 37 of 40 banks of Qwen3.6 35B A3B UD-IQ3_XXS. The raw sample is block 16. Each sample has 256 experts, output height 2048 and K=512. Activations and top-8 routes are generated. Skew 0 draws uniformly, skew 1 favors a subset of 64 experts and skew 2 balances deterministically. Each output has a unique writer under either schedule. Empty jobs return before forming a pointer. A masked column may read the last live column in the span but cannot commit a result.

The scope is resident fragment-order BF16 with ordinary rows, a 4×1 warp schedule with a single M tile in the plan, and 32 or 64 slots. The selector in moe.cpp omits these fragment formats from W4A8 and from the FP16 bank option of decision 447. A grouped plan for eight of 256 experts averages T/32 slots per expert and moves above 12 after 384 tokens. Some combinations keep 32-slot plans at higher T. The changed helper does not affect a model which takes a narrower schedule, uses published order, transfers experts by codes or chooses different precision. These are not prompt wall-clock numbers. The in-tree test extends explicit plan comparisons against the published layout for both formats.

## Reading the evidence

Read tables.txt with columns GPU or subset, cells, mean before μs, mean after μs, geometric mean paired ratio, strict ratio, prototype envelope, minimum strict ratio, count at least 1.05× and count below 1. Times are arithmetic means of per-cell medians. Ratios are per-cell and then aggregated geometrically. In cells.csv, A and P are the measured original and proposed launches in each paired trial. Each trial alternates ABBA and BAAB. Average the two observations on each side before taking the ratio. The paired ratio is the median of those eight ratios. The strict ratio is its minimum with the fastest median time of R/B/O/H divided by median P. R repeats stock, B and O are the underlying split register kernels with and without a staged table, H uses the whole-job register schedule. The primary table contains 30 real-weight shapes on each GPU. The separate 8192-token test uses A and R only. Synthetic K=256/768, height 1536, tests include all four controls. Height 1088 intentionally exercises the unchanged single-tile branch.

The prototype column takes the fastest of all other measured variants, including those from this patch's development. It is an upper bar on what a per-cell oracle might find. These are separate from existing controls. G unrolls two visits, C adjusts column groups only, J shares two row tiles but always uses four groups, M adds the 16-slot shortcut with the first decoder. Y and Z are paired byte decoding with one row tile. U or S add an 8-slot shortcut, gaining about 1.5% over this candidate on average. The draft keeps two widths to limit code growth and preserve the common behavior. The all-prototype envelope was 0.976× IQ2_S and 0.980× IQ3_XXS. The nine losses to the controls are listed at the end of each format in tables.txt. The independent stress shapes reached 1.223× for IQ2_S with three losses and 1.093× for IQ3_XXS with two losses. The lowest stress ratio was 0.986×.

The exact output and canaries are compared for every measured arm. A raw bank reference spot-checks the output while graph inspection checks the selected function and grid for P. Two additional sets per device use 15 small or partial lengths per bank with delayed job-count production. The dependent launch mechanism is enabled on SM120a, with ordinary ordered execution on SM86 and SM89. The release builds use the per-architecture project compilation settings for this operation. Device test logs retain CUDA version, resource lines and numerical or routing checks. The measured kernel does not include bank preparation or routing.
