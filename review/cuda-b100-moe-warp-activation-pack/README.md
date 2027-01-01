# Grouped W4A8 and MXFP8 activation packing

Rebuild cells.csv using python3 verify.py. Extract each kit separately. Timings are microseconds. Run bash run.sh 86 6 72194 (pilot), 86 7 72228 (redux), 86 9 72249 (confirm), 86 11 72329 (routed). Replace 86 by 89, or 120a for SM120. CUDA 12.8.93 on Ampere/Ada, CUDA 13.4.59 on Blackwell. The additional MXFP8 path is only timed on native full builds. All GPU input is generated. The harness verifies output codes, all scales, sums, guards and the untouched MXFP8 sum buffer against the current kernel. Tests include strided and padded rows, missing blocks, signed zero, nonfinite and extreme values.

The pilot compares stock arm 0 to 2, 4 and 8 threads per block of values in arms 1–6, odd 128-thread CTAs and even 256. Arms 7–8 also use dp4a on the 4-thread path. Redux keeps 1–6, tries integer reductions in 8, 16 and 32 lanes at arms 7–12 and 64-thread controls in arms 13–16. All trials include the small flat dispatch already in master. Inspect the sources for full labels.

Confirm and routed compare stock 0 with the final code in 1. The grouped column is 1 if active, 0 when both arms run stock, -1 in exploratory trials. A comparison is the ratio of times averaged over a mirrored forward/reverse pair. Each row gives the median ratio and its median absolute deviation. Batched timings use 24 invocations per graph in confirmation. Cold times are single calls after a 192 MiB scrub and frequently quantized. No data are removed based on time.

Routed covers the sizes used from the start of the wide prefill band, plus assignment counts for intermediate rows. Its name refers to dimensions, not measured dispatch frequency. It includes a 704 by 16 negative-control repeat. K128, one-row, and forced short controls in confirm are coverage and do not imply those paths are selected by model policy. No weights or service runs are needed for this isolated quantizer.


For the primary comparison filter kit=routed, rows>=17 and grouped=1. Use series=main plus series=repeat only on the two new GPUs RTX_4070_Ti and RTX_5060_Ti. This yields 396 cells per cache state. The additional runs of 3090, 4080S and 5080 have 95 active cells per cache state. They remain in the file, with the same seed. The broad confirm sweep is a separate stress/control dataset.

For a concrete prefill map, moe.cpp w4a8_prefill requires an admitted bank and a compatible job size. GateUp packs tokens by hidden and Down packs assignments by intermediate. The two native cases a4x2_plan and mx8_wide_plan have different producers and bypass this code. T17 at K2048 is 1088 blocks, admitted from 68 SMs. K2880 pads to 2944 and requires 98 SMs. The 68 by 512 down case also requires 68 SMs. These are geometry examples and are not multiplied by model layer counts.
