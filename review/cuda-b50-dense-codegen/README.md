# Dense W4A8 code generation for #2440

The selector fingerprint changed because src/ops/generic/generic_w4a8.cuh is one of its 126 inputs. On both tested targets the compiler generated identical W4A8 instructions from the two revisions. This supports carrying the dense ranking across this change. It does not give a new model benchmark.

| Tree | Commit |
| --- | --- |
| #2436 | 94c3aa15991b0c902f8a3427aa020e2b20ed6175 |
| #2440 kernel change | c082c157ce4d5b6568c7cea7e754c375d0b212a3 |

## Code compared

The production inputs are the three codec translation units in src/ops/generic and generic_w4a8.cu, including its activation quantizer. Counts below are per target.

| Translation unit | Classic tiles | Producer tiles | Mismatched text sections |
| --- | ---: | ---: | ---: |
| generic_w4a8_codebook.cu | 120 | 15 | 0 |
| generic_w4a8_ggml32.cu | 105 | 3 | 0 |
| generic_w4a8_superblock.cu | 210 | 9 | 0 |
| generic_w4a8.cu | 0 | 0 | 0 |

All 462 tile instantiations per target matched, 924 total. The auxiliary functions and the quantizer matched too. The 18 instantiations in dense.cu are separate checks on a subset of those tiles and do not add coverage to the count. The control file asserts that no registered dense codec exposes scale_row. It also checks the alternative producer codecs used by its four producer tiles. The changed load is selected only by the grouped expert path.

Windows, CUDA 13.4.59, C++20, -O3, -DNDEBUG, with line info disabled. The SM89 build uses NINFERNO_WITHOUT_NVFP4 and relocatable device code. The SM120a build uses NINFERNO_BUILD_ARCH_SPECIFIC and whole-program compilation per translation unit. These mirror the projection build choices in cmake/NInfernoTargets.cmake. This checks compiler output before device linking. It does not measure GPU execution or cover all toolchains. The grouped MoE kernels intentionally change and are outside this dense audit.

## Evidence

- summary.csv contains matching digests of the raw code sections and of the full cuobjdump --dump-sass output per translation unit, with line endings normalized to LF. Other counts include compiler helpers and the activation quantizer.
- symbols.csv lists every emitted .text section with its byte count and individual SHA-256 on each side. The comparator compares the bytes directly as well. The combined hash in summary.csv uses sorted section names, a zero byte, unsigned little-endian 64-bit length and raw section bytes for each entry.
- Some ELF symbol and string tables differ because NVCC generates internal identifiers. The comparator rejects differences in any other sections. The two quantizer builds use one common source directory so their anonymous-namespace kernel names stay equal.
- identity.txt records the two source fingerprints, architecture-specific projection identities and the hash of the only changed fingerprint input. The SM75, SM86, SM89 and SM120a identities match the four entries in relative_fit_aged.txt at 45ce9376cded9dbd85c4844852bde3592114a177. SM75 and SM86 were checked for identity only. Updating the age record does not make old serialized shortlist or duel data current. Their existing build-identity checks remain in force.

## Reproduction

Use an empty working directory outside the source checkout. Both commits must be reachable in the local repository. A current Python 3, Git, nvcc, cuobjdump and a configured host compiler are required. No runtime GPU, credentials or model files are needed. Run from a Visual Studio Developer shell on Windows. The commands below use Bash.

~~~sh
sha256sum -c SHA256SUMS
mkdir work
cp build.py compare.py dense.cu digest.py work/
cd work
python digest.py /path/to/repository > identity.txt
python build.py /path/to/repository
python compare.py > summary.csv
~~~

Compare the newly produced identity.txt, summary.csv and symbols.csv with the archived versions. The key check is equality between the two revisions in the same environment. Compiler versions, host platforms and internal symbol IDs can change hashes across machines. The compare script returns an error on unexpected differences. Keep the two original commits fixed when testing a different compiler.
