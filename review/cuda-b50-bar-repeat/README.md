# Independent RDC confirmation for #2482

Run python3 verify.py to reproduce cells.csv. The holdout kit uses 13 paired
trials with seed 15029, the four-stage pipeline 15 and seed 15467. In the
respective directories run bash run.sh 86 13 15029 or bash run.sh 86 15 15467.
For Ada use 89. CUDA 12.8.93 on 3090 and 4080 Super, CUDA 13.4.59 on
4060 Ti, all with -rdc=true. Generated weights and inputs.

The short four-vector + unrolled variant became the candidate (index 4)
and the previously posted implementation became a control (index 2).
The labels of the two namespaces in the harness remain unchanged. The
instrumented row observation and the graph also use the shorter scan.
The PR retains its previous implementation when compiled without RDC.
The unchanged controls and the prior version are not alternative paths
in master. Ratios compare against the existing single route, arm 0.

1146/1350 median ratios reached 1.05x. All 48 slowdowns were on 4060 Ti under
cache pressure. Worst 0.9398x. There were 11 graph losses among 180 cases,
worst 0.9990x. See also the first RDC run at 4a4f95830, cuda-b50-bar-rdc.
