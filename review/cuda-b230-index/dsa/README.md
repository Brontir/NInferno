# DSA score dispatch on Volta and Turing

## What broke

The host pass sees no `__CUDA_ARCH__`. The memory helper therefore defines
`NINFERNO_HAS_CP_ASYNC` as 1 there, including a build for SM70 or SM75.
The device pass defines it as 0 below SM80. A host choice of a
`StagePair` specialization based on that macro could request a kernel
with no corresponding device instantiation.

The developer fixed the guard in f727625b8b99820d143bda40d305f339113966ba.
The negative control comes from its parent 9078b3d89dbbc09bfcce22fffc558efc596bc960.
The code samples preserve the complete MMA score dispatch from these
two revisions, including the compact-grid path. The GPU test launches the
fixed revision only. The deliberately broken route is a CPU control.

## Results

The [host check](host.csv) used MSVC and 7,920 shapes per build.
The former guard picked the wrong function 1,760 times each on simulated
SM70 and SM75. The fixed guard picked the correct function in every case
for SM70, 75, 80, 86, 89 and 120. The CPU test scans H4 and H8, one or
two batch rows, widths 1 to 9, 20 to 192 SMs in steps of four and grid
sizes on both sides of one and two waves. It uses tagged functions in
place of kernel addresses. It cannot verify an actual launch.

The GPU test compiled the production CUDA score kernel with the matching
build architecture. Each row below passed kernel lookup, launch, stream
synchronization, grid and route checks, and exact comparison of every
score and untouched guard with a CPU oracle. CUDA Toolkit 12.8 was used.

| GPU | Build | SMs | Trials | Paired | Outputs and guards checked |
|---|---:|---:|---:|---:|---:|
| [Tesla V100](results/Tesla_V100.csv) | 70 | 80 | 12 | 0 | 2,714,436 |
| [RTX 2080 Ti](results/RTX_2080_Ti.csv) | 75 | 68 | 12 | 0 | 2,308,932 |
| [RTX 3080](results/RTX_3080.csv) | 86 | 68 | 12 | 6 | 2,308,932 |
| [RTX 4060 Ti](results/RTX_4060_Ti.csv) | 89 | 34 | 12 | 6 | 1,160,004 |
| [RTX 5090](results/RTX_5090.csv) | 120 | 170 | 12 | 6 | 5,755,716 |

The RTX 2080 Ti and RTX 3080 both report 68 SMs, giving them identical
grids. For the 69-block and 136-block cases the 2080 Ti retained its
single buffer every time. The 3080 used 35,328 bytes of shared memory
for the paired specialization in all six cases. At 68 and 137 blocks
both selected the regular path. The RTX 2070 Super and RTX 2060 Super
timed out during provisioning and supplied no data.

For each GPU let S be its SM count. The four unexpanded grid sizes are
S, S+1, 2S and 2S+1. The three (heads, width) pairs are (4,4), (4,5)
and (8,2). Each uses 512 times the unexpanded grid size minus 13 keys.
The S grid is compact. Only S+1 and 2S should select the paired
kernel and only at SM80 or higher. Thus the expected number of paired
launches is zero per older GPU and six per newer GPU. Each query head
selects a distinct key feature with a one-hot vector. Integer key values
and power-of-two scaling make the oracle exactly representable. It
also verifies causal tails and 32 guard floats after the buffer.

These checks isolate score dispatch on generated inputs. They do not
time kernels, execute the entire DSA pipeline or measure model throughput.
The original DSA score benchmarks only tested SM80 and newer.
Their forced feature macros and direct launches could not expose this
host/device preprocessing mismatch.

The [device symbol check](symbols.csv) compares both guard versions.
CUDA 12.8 emits 15 score entries for SM70 and SM75 with either guard,
none paired. It emits 18 for SM86, including the three paired specializations.
Together with the host control this locates the discrepancy before launch.

## Reproduce

From this directory, verify the extracted regions against a local Git
checkout containing both commits, then run the CPU check.

    python3 verify_source.py /path/to/NInferno
    python3 run_host.py > reproduced-host.csv
    diff -u host.csv reproduced-host.csv

To test a checkout directly, extract the current dispatch and run a
CPU assertion on just the paired specialization. The independent
short-grid policy may differ between the standalone draft and the
integration branch. The first command below tests the local tree.
The second command is the negative control and should exit with code
1. The third should pass. Changes to the source delimiters require
updating the extraction before interpreting a result.

    python3 check_current.py /path/to/NInferno
    python3 check_current.py /path/to/NInferno --ref 9078b3d89
    python3 check_current.py /path/to/NInferno --ref f727625b8

With nvcc and cuobjdump from CUDA 12.8 on PATH, inspect device symbols
without a GPU. The compiler must support SM70.

    python3 check_symbols.py > reproduced-symbols.csv
    diff -u symbols.csv reproduced-symbols.csv

On a matching GPU with nvcc and g++, replace 75 with its target.
Use 70 for a V100 with CUDA 12.8, 86 for a 3080, 89 for a 4060 Ti and
120a for a 5090. The optional third runner argument is unused.

    bash run.sh 75 937 > reproduced-gpu.csv

The runner verifies the fixed CPU route first. On SM70 and SM75 the
negative CPU control must fail. A stderr line reporting 1,760 wrong
routes belongs to that control. A successful script then prints all
12 GPU rows to stdout. The paired column records whether the selected
function differs from the original narrow or compact specialization.
The binary column comes from `cudaFuncGetAttributes`. Register counts
can vary with toolkit versions.

## Scope of the guard audit

All 18 associated patches, including test additions, were checked for
host-side dispatch based on device-pass macros. The DSA score change
was the sole affected addition. The Ada QSA queue uses a build target
check. The NVFP4 scale conversion uses `__CUDA_ARCH__` inside a device
function only. The corrected DSA pipeline continues to use the device
feature flag inside its kernel.

For the [18 patches](scope.csv), a separate local compilation used
db862efbe with the patches applied together and the corrected DSA guard.
The two builds targeted SM70 and SM75 under CUDA 12.8. Each compiled all
eight changed CUDA translation units and the CUDA Gemma 4 test. Six
changed C++ test files per build passed MSVC syntax checking. This was
a compile check only. No full engine test executable ran as part of this
check. The isolated timing harnesses in the original drafts that force
Ampere MMA and asynchronous copies cannot stand in for testing older
architectures. The regression harness here uses the actual headers.
