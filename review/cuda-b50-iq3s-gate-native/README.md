# Non-RDC check for #2431 on sm_120a

Use B with banks qwen and gemma, including spread, balanced, uniform and the long Qwen4 run. On RTX 5070 Ti, 2662.16 → 2091.24 µs, 1.2259× vs best. On RTX 5090, 590.26 → 483.78 µs, 1.2189× vs best. Across both boards 1.2224× vs best, 46/46 at least 5% faster, minimum 1.1167×. The narrower spread-only subset marked primary=1 has 20 cells and gives 1.2400×. There are 296 byte checks including synthetic inputs.

This reruns the [original proof](../cuda-b50-iq3s-gate-wide/README.md) with the same weights, source, seven mirrored timing quartets and seed. Only build.sh and its checksum change in the kit. Use -rdc=false for the native full SM120 target. CUDA 12.8.93, isolated grouped W4A8 kernels, real GGUF weight banks and generated activations and routing. A and B times are geometric means of per-case median microseconds. The best ratio is a geometric mean over per-case paired ratios against the strongest available control on that job list. Other synthetic checks are in the archive and excluded from these summaries. No full model or server measurement.

Offline check and optional online replay on a compatible GPU

~~~sh
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
mkdir rerun
tar xzf kits/proof.tgz -C rerun
(cd rerun && bash run.sh 120a 7 28469 >run.csv 2>test.log)
~~~
