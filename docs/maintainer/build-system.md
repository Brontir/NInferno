# Build system

NInferno builds from its source tree with CMake 3.28+ (3.31.8 / 4.0.2+ for `120f`, whose family suffix
older CMake rejects) and C++/CUDA 20.
Each build targets one architecture: `120a` (Blackwell, with NVFP4 kernels; `121a` and `120f`
too), `89`, `86`, `80`, `75` or `70`; any other number from 70 on builds the generic engine
(the release archives carry `100` and `90` this way). CUDA 12.8, 13.2 and 13.4 are the validated
toolkits ([building](../building.md)).
Product commands and prerequisites are in the
[README](../../README.md#quick-start); test and measurement workflows live in
[tests](../../tests/README.md) and [benchmarks](../../bench/README.md).

## Configuration

The root `CMakeLists.txt` owns language/toolchain constraints, build options and top-level
composition. Architecture selection and validation happen before `project()` detects CUDA.
The default configuration is Release. Ninja links and archives share the single-slot
`ninferno_link` pool; compilation uses the build command's parallelism.

| Cache option | Default | Scope |
|---|---|---|
| `NINFERNO_BUILD_APPS` | ON | the executables of `apps/` (CLI, server, page, converter, perplexity, dispatcher, family CLIs) |
| `BUILD_TESTING` | OFF | C++ tests and registered Python interoperability tests |
| `NINFERNO_BUILD_BENCHMARKS` | OFF | Op, model, Engine and context-cost benchmarks |
| `NINFERNO_WARNINGS` | OFF | host C++ warnings (`-Wall -Wextra -Wunused` without `-Wmissing-field-initializers`, errors on `return-type` and `unused-function`) for the directories that opt in with `ninferno_directory_warnings()`: `src/product`, `src/runtime` and `src/spec` and what they contain; the other directories are follow-ups of issue #611. CUDA translation units (nvcc) and MSVC builds do not get these flags; never `third_party` |
| `NINFERNO_UI_CHAT` | ON | download llama-ui's chat bundle for `ninferno-ui` (see below) |
| `NINFERNO_VOLTA_CUTLASS` | ON | CUTLASS sm_70 GEMM for Volta prefill (`sm_70` trees; fetched) |
| `NINFERNO_CUDA_EMBED_PTX` | OFF | embed each architecture's PTX beside its SASS (JIT on a later GPU) |
| `NINFERNO_CUDA_LINEINFO` | ON in NVFP4 (`sm_120`) trees that embed tree paths, else OFF | compile CUDA with `-lineinfo` (for profiling) |
| `NINFERNO_SOURCE_TREE_PATHS` | ON | embed the source and build tree paths, so a binary run from the tree finds `routes/`, the drafters' rankings and the chat page there; the release scripts turn it off (those files ship beside the binaries) and source paths in CUDA errors are then relative to the tree |
| `NINFERNO_VERSION_STRING` | the project version | the version the executables report |
| `NINFERNO_SHARED_OP_TESTS` | OFF | link every test with device code against one shared library of the CUDA archives (Linux test trees; see below) |

Apps or tests enable the internal product support components: media acquisition, prompt input,
logging and serving. This is one derived condition, not a separate user option. FFmpeg belongs
to model media decoding and remains required when apps are disabled. Curl and OpenSSL's libcrypto
are required in every tree (the converter and the drafter files use them); spdlog is needed only
for product support. A Python 3 interpreter is found when tests are configured. The larger Python
pytest suites and conversion/evaluation scripts run separately from CMake and CTest.

The CUDA versions and Python 3.11 describe the maintained environment, not configuration version
gates.
CMake also discovers FFmpeg without imposing library version floors. Actual language/API support
is exercised by compilation and tests. The libcurl 7.85 minimum has a concrete API basis:
media acquisition uses `CURLOPT_PROTOCOLS_STR` and `CURLOPT_REDIR_PROTOCOLS_STR`, introduced in
[that release](https://curl.se/libcurl/c/CURLOPT_PROTOCOLS_STR.html).

The checked-in `CMakePresets.json` provides:

- `release`: Release product binaries, tests and benchmarks disabled;
- `dev`: Release products, tests and benchmarks enabled;
- matching build presets and a `dev` test preset with failure output enabled;
- `decisions`: the decision core alone in `build-decisions/`, with matching build and test presets
  (below).

The `release` and `dev` configure presets use `build/`. Switching between them explicitly resets
all three build options; it does not create independent build trees. Build with
`cmake --build build -j`. For a separate configuration, override the binary directory with
`-B build-<name>` and use that directory in subsequent build/test commands.

`NINFERNO_DECISIONS_ONLY` (the `decisions` preset) configures with C and C++ only, so it needs no
CUDA compiler, FFmpeg, libcurl or OpenSSL. It builds the host-only decision core
(`ninferno_core_host`, the selector's host objects `ninferno_ops_host`, `ninferno_product_choice`;
together the INTERFACE target `ninferno_decisions`, which adds the stubs of the device seams and
`NINFERNO_HOST_ONLY`) and its tests (`tests/cmake/DecisionTests.cmake`, which every test tree
includes too), so `ctest --preset decisions` (`-L host`) is the decisions suite the `decisions`
workflow runs. `CMAKE_CUDA_ARCHITECTURES` still picks the build set (`120a` full, `89` base, `75`,
`70` with CUTLASS fetched) and with it the committed selector goldens the host twin reads. Of the
toolkit only `cuda_occupancy.h` is read: found under `CUDA_PATH`, `CUDA_HOME` or `/usr/local/cuda*`,
or named with `-DNINFERNO_CUDA_OCCUPANCY_INCLUDE_DIR=<dir>`; the CUDA runtime's development package
alone (`cuda-cudart-dev-12-8`) carries it. The first toolkit found wins, and its header feeds the
occupancy calculator (`kernel_occupancy.cpp`, a decision path), so the configure prints its CUDA
version. The `decisions` workflow reads CUDA 12.8's; a local decisions tree that is to agree with
it should name a 12.8 include directory.

```bash
cmake --preset decisions -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build --preset decisions
ctest --preset decisions
```

The `converter` preset is such a tree with `ninferno-convert` in it (`NINFERNO_DECISIONS_CONVERTER`).
It needs libcurl and OpenSSL besides, and builds and runs the converter's tests alone. Many of them
compare its artifacts with gguf-py, numpy, torch and transformers and are skipped by a Python that
lacks those (`tests/convert_native/requirements.txt`), so name one that has them. In the `converter`
workflow a skipped test is a failure.

```bash
cmake --preset converter -DNINFERNO_CONVERT_PYTHON=<venv>/bin/python
cmake --build --preset converter
ctest --preset converter
```

Keep machine paths in the ignored `CMakeUserPresets.json`. For example, replacing the interpreter
placeholder with the interpreter from the selected environment:

```json
{
  "version": 6,
  "configurePresets": [
    {
      "name": "local",
      "inherits": "dev",
      "cacheVariables": {
        "Python3_EXECUTABLE": "/path/to/python3"
      }
    }
  ]
}
```

Configure that environment with `cmake --preset local`. Compiler paths may also be supplied here;
changing compilers requires a fresh build directory. There is no tools option, installed SDK,
package export or configure-time dependency download, except two: CUTLASS for an `sm_70` tree
(`NINFERNO_VOLTA_CUTLASS`, on by default: header-only, fetched with git at tag v4.4.2, or taken
from `FETCHCONTENT_SOURCE_DIR_CUTLASS`), and llama.cpp's prebuilt llama-ui bundle for
`ninferno-ui`'s chat window (`NINFERNO_UI_CHAT`, on by default: pinned by version and SHA-256;
offline, or off, the page has no chat window). `cmake --install` installs the product
executables, with the route tables (`routes/`), the token rankings (`tools/spec/rankings/` and the
default ranking) and the chat window they look up beside themselves in `share/ninferno/`, and
the licenses in `share/licenses/`.

## Targets and dependencies

`cmake/Dependencies.cmake` discovers system CUDA, Threads, FFmpeg and curl (OpenSSL is found by
the converter and speculation components that link it), and
exposes the repository-pinned JSON/HTTP headers and conditional spdlog library. External include
requirements follow their consuming targets. `cmake/NInfernoTargets.cmake` provides private
project includes and the two CUDA archive policies.

`src/CMakeLists.txt` explicitly enters the component directories. Each component's
`CMakeLists.txt` owns its targets, dependency visibility and compile properties:

| Component | Targets |
|---|---|
| `core/` | `ninferno_core` |
| `artifact/` | `ninferno_artifact` |
| `text/` | `ninferno_text`, including bundled utf8proc C source |
| `media/` | `ninferno_media_decode` |
| `ops/` | `ninferno_ops`, `ninferno_ops_non_rdc` |
| `models/` | `ninferno_model_loading`, `ninferno_model_runtime` |
| `runtime/` | `ninferno_runtime_support`, `ninferno_engine` and its `ninferno::engine` alias |
| `product/` | media acquisition, prompt input and logging libraries |
| `serve/` | `ninferno_serve` |
| `spec/` | `ninferno_spec` |
| `convert/` | `ninferno_convert` |
| `chat/` | `ninferno_chat` |
| `structured/` | `ninferno_structured` |
| `ui/` | `ninferno_ui` |

Component declaration order is not the execution dependency graph: CMake resolves named target
links during generation. Model runtime can refer to the runtime support target declared later;
support links core, while Engine links model runtime. The ownership and dependency contracts are
defined by [Engine architecture](engine-architecture.md) and [Op development](op-development.md).

## Explicit source ownership

Small components list their sources directly. Larger components include local `sources.cmake`
manifests which use `target_sources(<owner> PRIVATE ...)`. Included manifests anchor file paths
with `CMAKE_CURRENT_LIST_DIR`; `include()` does not change `CMAKE_CURRENT_SOURCE_DIR`.

- Every implementation under `src/` has one target owner and one explicit registration.
- Ops register simple horizontal implementations in `basic_sources.cmake` and larger semantic
  families in their own manifests. A family also registers its files under `wrapper/`.
- Linear includes one manifest for each of BF16, FP8, NVFP4, Q4, Q5, Q6 and Q8. Each manifest lists
  all its shape filenames and their actual `.cpp`/`.cu` extensions.
- Models separate loading, frontend, execution and Program source lists while retaining the
  distinct immutable-loading and mutable-runtime targets. Checkpoints/recipes do not define
  additional compile owners.
- New files require an explicit manifest edit. New families require an explicit parent include.
  There is no recursive glob, directory discovery or generated shape/dispatch registry.

Adding a source manifest does not require another library. Add a target only for a meaningful
dependency, reuse or compilation boundary. Shape semantics, supported domains and finite
dispatch remain in C++; CMake only selects translation units.

## CUDA compilation boundaries

`ninferno_core` and `ninferno_ops` go through `ninferno_cuda_archive` (`cmake/NInfernoTargets.cmake`):
a generic tree builds them with separable compilation (RDC) and resolves device symbols in the
static archive; a tree with NVFP4 (`120a`, `121a`, `120f`) compiles each translation unit whole,
which measured faster there. No library links a device symbol of another, so either links.

`ninferno_ops_non_rdc` compiles each translation unit whole on every tree. It holds the attention
over a KV cache, the recurrent state, the KV append and the small kernels of `launcher/`, faster so
on the generic trees too ([decision 140](decisions.md)), and the warp-specialized Linear,
LinearSwiGLU and causal-attention NVFP4 sources that depend on `setmaxnreg` register transfer, which
RDC discards. The owning family manifests register them there; on an `sm_70` tree the attention over
FP8, K8V4 and NVFP4 keys, which Volta decodes in software, stays in `ninferno_ops`. A kernel with a
snapshot of its compiled facts (`src/ops/generic/data/kernel_facts`: the projections, the mixtures,
Gemma 4's attention) stays in `ninferno_ops`: to move one, regenerate the snapshots and read its
route grids and fits again.

Every CUDA library (the archives above, `ninferno_ggml_mmq` and the model families) compiles with
`-lineinfo` where `NINFERNO_CUDA_LINEINFO` is on.

Device images are stored compressed: `-compress-all` for `fatbinary` is in `CMAKE_CUDA_FLAGS`, so
compilations and device links both take it. nvcc by itself leaves a whole-program image under 10 MB
raw, and most of the engine's are smaller. A tree built to ship (`NINFERNO_SOURCE_TREE_PATHS=OFF`:
the release scripts, the Dockerfile) also takes `-compress-mode=size`, a quarter to a third smaller
again. That costs the build about a third of a second a megabyte, up to a minute in a device link.
The runtime unpacks a source file's image at the first launch of one of its kernels, in about half a
millisecond a megabyte of code: the first request takes 62 ms in place of 59 on an RTX 50, and on an
RTX 3060 the difference does not show.

Source-list maintenance must preserve language, architecture, RDC mode, device-link ownership
and numerical compiler options. Splitting a manifest does not reduce kernel instantiation work
or justify combining shape translation units or enabling unity builds.

## The shared test tree

Without options every test executable links the CUDA archives statically, so each one carries the
whole engine's device code, and a test tree is mostly copies of it: about 600 MB per test on `120a`
in the measurement below, made before the images were stored compressed.
`NINFERNO_SHARED_OP_TESTS=ON` (Linux, `BUILD_TESTING=ON`) puts the member archives
`ninferno_core_host`, `ninferno_core`, `ninferno_ops`, `ninferno_ops_non_rdc` and
`ninferno_ggml_mmq` whole into one shared library, `ninferno_ops_shared`
(`cmake/SharedTestLibrary.cmake`), and every test with device code links it and the shared CUDA
runtime instead. On `120a` (CUDA 13.4) this took a full test tree from 107 GB to 14 GB (the tests
from 97 GB to 2.9 GB, the library 1.1 GB once) at the same build time, which compilation dominates
either way.

- Every library outside the members links a member by its redirect, `ninferno::core`,
  `ninferno::ops`, ... (`cmake/NInfernoTargets.cmake`). Without the option a redirect is an alias of
  the archive: every command of the build is the one the archive's own name gives. With it, a
  redirect resolves on the executable being linked: the archive for an app or bench, the shared
  library (and the archive's compile requirements) for a test with the `NINFERNO_SHARED_OPS`
  property. `ninferno::cudart` resolves the same way. Members link each other by their own names.
- A member holds per-process or per-device state (the substituted device class, the per-device
  slots of the launch sites, the facts cache, the runtime's kernel registrations), so it is in the
  library whole and a test that links the library holds no copy of it. `ninferno_sys` is not a
  member: it holds no state, and every target links it by its own name.
- At the end of the configure (`ninferno_decide_link_modes`) every executable of `tests/` whose
  static closure reaches device code takes the library, unless declared `STATIC_LINK` in
  `ninferno_add_test`; the others keep their static link. `STATIC_LINK` tests: those with
  `LINKER:--wrap` (a wrap reaches no call made inside a shared library), the device-image refusal
  (the product's link) and the host-only gate-atlas and choice tests. Each decision is asserted
  (`ninferno_assert_link_mode`: no member archive and no static runtime beside the library; apps and
  benches never reach the library or the shared runtime) and written to
  `<build>/ninferno_link_modes.txt`; `ninferno_link_mode_test` (`tools/audit/link_mode.sh`) checks
  the built binaries against it.
- The apps and benches of such a tree link exactly as without the option; the members' host code is
  compiled position-independent (device code is unchanged). Release trees never set the option.

## Consumers and verification

`apps/CMakeLists.txt` explicitly defines every executable. Tests and benchmarks
include their domain registrations without creating new CMake subdirectories, preserving
`build/tests/`, `build/bench/` and CTest working directories. The helpers are local to those
consumers. Tests explicitly name their linked libraries; public-header and pure-host checks keep
their isolated include/link requirements.

Linear, LinearAdd and LinearSwiGLU reuse compiled test support libraries. Oracle options apply
to those libraries themselves as well as the test executables. Test variants, skip return codes,
interop commands and special linker options belong with the affected registrations.

For build-organization changes, compare configured target/source ownership, compile flags,
device links and CTest commands/properties; check the relevant option combinations, build the
affected targets and run their behavioral tests. A shape-source edit should rebuild its own
translation unit plus necessary downstream links. Build-time or inference-speed claims require
measurements at that scope.

## Which arches a change must be tested on

`python tools/audit/affected_arches.py` answers, for a change, which per-architecture build sets
(sm_70, sm_75, sm_86, sm_89, sm_120a) must run the tests, or that one machine is enough ("host"),
or that nothing changed. It needs no GPU. It reads git, never the build.

- Default: the diff `--base...--head` (default `origin/master` to `HEAD`), read from the refs, so
  the answer does not depend on what is checked out. It sees commits only; edits that are not
  committed are not in it. Renames are listed as a removal and an addition.
- `--files a b c`: the paths you name, relative to the repository root. Backslashes, a leading
  `./` and `..` are folded; an absolute path must lie inside the root, otherwise the tool refuses.
- `--ninja BUILD_DIR`: the objects `ninja -n` would rebuild, joined with the diff and with the
  uncommitted and untracked files. A dry run cannot see files that tests read at run time, and it
  stops at the manifest step when CMake would re-run or a `CONFIGURE_DEPENDS` glob is re-checked
  (the project has such globs, so on a real build tree this mode is likely to answer "all" often);
  both cases answer "all", and a file read at run time is taken from the diff.

The rules, in the order they are tried:

1. "all": `routes/`, `src/core/data/`, `src/ops/generic/data/`, build files, any `*_golden/`
   directory under `tests/`, `third_party/`; any file that names an arch macro
   (`NINFERNO_BUILD_ARCH`, `WITHOUT_NVFP4`, `__CUDA_ARCH__`, ...) before or after the change; chips
   outside the lab set; any file a `.cu` includes, transitively and whatever its extension;
   every `.cu`/`.cuh`.
2. One arch: a translation unit (`.cu`, `.cpp`, `.cc`) that CMake lists only under that arch's
   `NINFERNO_BUILD_ARCH` guard and whose name says the same arch. A header listed under a guard
   does not narrow: any unguarded file may include it. A chip name in a data file name never
   narrows the answer: the name says whose board the file describes, not which build set reads it.
3. "host": only `src/chat`, `src/connect`, `src/media`, `src/text`, `src/structured`,
   `src/convert`, `apps/connect`, `apps/convert`, `tests/chat`, `tests/convert*`,
   `tests/release`, `docs`, `.github`, and only for C++ files (`.cpp .cc .h .hpp .inl`) and, outside
   `src/` and `apps/`, for Python, JSON, text and YAML files; `.md` anywhere. This list of types is
   a choice, not a fact derived from the build. A C++ file is host only when it does not name the
   device-facts API (`cuda_runtime`, `cudaDeviceGetAttribute`, `cudaGetDeviceProperties`,
   `device_class`, `DeviceFeatures`, `gpu_facts`, `kernel_facts`) and no file of its include
   closure (before or after the change) uses an arch macro or a computed include.
4. Everything else, including `tools/`, `tests/fixtures/`, `src/artifact/`, `src/ui/`,
   `src/serve/`: "all". Several of these run, or are read by, device tests.

### Not seen by the tool

The tool reads names, includes and CMake guards, not behaviour. It does not see:

- a symlink retargeted to a header that holds an arch macro;
- `set_source_files_properties` under a guard for a source that CMake globs;
- an arch-derived macro that is not on its list (`ARCH_MACROS`);
- a `.cu` that includes a header through a macro (`#include MACRO` in a `.cu` is read as an
  arch use, but the file the macro names is not followed);
- a new device-facts read or arch-macro include in a host directory that the grep above does not
  name (a wrapper with another name), and a data file under `docs/`, `.github/` or `tests/` that a
  device source or test reads;
- a CMake guard written in a form `guard_arches` does not parse (it then answers "all", which is
  safe), or hidden from the parser in another way than a bracket comment (a CMake file that holds
  `#[` anywhere is not parsed for guards: every listing in it answers "all");
- a header that only a guarded translation unit includes (it answers "all", which is wider than
  needed, never narrower).

When the change adds a CMake guard construct, includes a core or device header from chat, connect,
media, text, structured or convert, or adds a data file that device code reads, ignore "host" and
run every arch. When in doubt, run every arch.

The machine named by `any_one` should be the fullest build (sm_120a): a host-only convert change
still runs `ninferno_artifact_poisoned_upload_test` (`tests/convert_native/tests.cmake`), whose
converter output is uploaded by the GPU materialization test, and a narrower card exercises less of
it.

The ctest line is always the full suite: which tests carry which label is not read here, so the
tool never names a label filter. A scan of every tracked file runs in
`tests/test_affected_arches.py` and fails when a file answers one arch.
