# Non-RDC check for #2440 on sm_120a

Use B with banks mixed, xs and down. On RTX 5070 Ti, 1832.44 → 1516.34 µs, 1.0942× vs best. On RTX 5090, 405.53 → 341.01 µs, 1.0914× vs best. Across both boards 1.0928× vs best with 84/102 at least 5% faster. Five losses vs best, all mixed, including 0.9425× at 32 slots and T=512 on 5070 Ti. Three of the five also lose vs A on 5090. There are 1,320 byte checks including synthetic inputs.

This reruns the [original proof](../cuda-b50-iq2-parity/README.md) with the same weights, source, seven mirrored timing quartets and seed. Only build.sh and its checksum change in the kit. Use -rdc=false for the native full SM120 target. CUDA 12.8.93, isolated grouped W4A8 kernels, real GGUF weight banks and generated activations and routing. A and B times are geometric means of per-case median microseconds. The best ratio is a geometric mean over per-case paired ratios against the strongest available control on that job list. Other synthetic checks are in the archive and excluded from these summaries. No full model or server measurement.

Offline check and optional online replay on a compatible GPU

~~~sh
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
mkdir rerun
tar xzf kits/proof.tgz -C rerun
(cd rerun && bash run.sh 120a 7 28489 >run.csv 2>test.log)
~~~
