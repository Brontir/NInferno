# Building from source

The [release builds](../README.md#quick-start) need no compiler. Build from source to change the
code, to target a GPU architecture the releases do not carry, or to make a Docker image.

## Build

Requirements: x86-64 Linux (Windows: [Windows](windows.md)), an NVIDIA GPU and driver, a CUDA
toolkit that knows your GPU (CUDA 12.8, 13.2 and 13.4 are the validated ones; `121a` and `120f` need
12.9 or later, and a `70` build needs 12.8, since CUDA 13 no longer compiles for Volta), CMake
3.28+ (`120f` needs CMake 3.31.8 / 4.0.2+), a C++20 compiler, Ninja, `pkg-config`, FFmpeg
development libraries (`libavformat`, `libavcodec`, `libavutil`, `libswscale`), `libcurl` 7.85+ and
OpenSSL's `libcrypto` (on Debian and Ubuntu: `libssl-dev`). A `70` (V100) build also needs `git` and network access while configuring: it
fetches NVIDIA's header-only CUTLASS (or point `-DFETCHCONTENT_SOURCE_DIR_CUTLASS` at a local
checkout of tag v4.4.2). Configuring also downloads the page's chat window (llama-ui) from Hugging
Face; offline, it warns after the download times out, and `-DNINFERNO_UI_CHAT=OFF` skips it.

On Ubuntu 24.04 or Debian: `sudo apt install cmake ninja-build g++ pkg-config libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libcurl4-openssl-dev libssl-dev git`,
and the CUDA toolkit from NVIDIA's apt repository (`sudo apt install cuda-toolkit-13-4`).

Build for your GPU (`120a` RTX 50, `89` RTX 40, `86` RTX 30, `80` A100, `75` RTX 20, `70` V100;
without `-DCMAKE_CUDA_ARCHITECTURES` the tree is `120a`, which runs on RTX 50 cards only):

```bash
git clone https://github.com/Brontir/NInferno.git
cd NInferno
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j
```

The binaries run from `build/apps/`. `cmake --install build --prefix ~/.local` installs them
with the per-GPU route tables and drafter rankings they read from `share/ninferno/`. PDF documents
need pdfium beside them (`tools/release/pdfium.sh`, or `NINFERNO_PDFIUM`; the releases carry it).
Image and video input reads what the FFmpeg the build found can decode. The Linux release carries
its own (below); to build against it, run `tools/release/ffmpeg.sh ~/ffmpeg-ninferno` (a path
without spaces) and configure with `PKG_CONFIG_PATH=~/ffmpeg-ninferno/lib/pkgconfig`. The binaries
in `build/apps/` find it through their build run path. Installed ones look only in their own
`../lib`: configure with `-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON` to add the FFmpeg directory to
their run path, or start them with `LD_LIBRARY_PATH=~/ffmpeg-ninferno/lib`.

## Docker image

```bash
docker build --build-arg CUDA_ARCH=89 --tag ninferno:local .
# V100: --build-arg CUDA_ARCH=70 --build-arg CUDA_VERSION=12.8.1
docker run --rm --gpus '"device=0"' --publish 8080:8080 \
  --volume "$HOME/.cache/huggingface:/home/ubuntu/.cache/huggingface" \
  ninferno:local ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --host 0.0.0.0
```

The build arguments: `CUDA_ARCH` (default `120a`), `CUDA_VERSION` (the `nvidia/cuda` image, default
`13.4.3`) and `NINFERNO_VERSION` (the version the binaries report, default the project's). The image
holds `ninferno` and `ninferno-serve` with their route tables and drafter rankings, and pdfium.

## Release archives

`tools/release/package.sh [OUT_DIR]` builds the architectures `NINFERNO_ARCHS` lists (default
every generation; `NINFERNO_ARCHS=89` for one) the way the releases are built (no `-lineinfo`,
the CUDA runtime linked statically; `70` with CUDA 12.8, since CUDA 13 no longer compiles for
Volta; `NINFERNO_CUDA70` names that toolkit, default `/usr/local/cuda-12.8`; with no CUDA 12.8
found it stops, unless `70` is left out of `NINFERNO_ARCHS`) and packs
one self-contained archive: the
binaries (`ninferno-ui` among them), the shared libraries they load (found beside them), the route
tables, the drafter rankings, the page's chat window and the model list `ninferno-start` offers.
It needs `patchelf` (it points the bundled libraries' run path at their own directory) and network
access (PDFium, the FFmpeg and dav1d sources and the chat page are downloaded). The archive
needs the build machine's glibc, so `package.sh` stops when that is newer than the `GLIBC_MIN`
that `install.sh` checks (2.39: the [release build machine](maintainer/release.md) runs Ubuntu 24.04). `tools/release/install.sh` downloads the archive
for the GPU it finds; `NINFERNO_ARCHIVE=FILE` skips the download, but the file is still checked
against the signed manifest (`NINFERNO_MANIFEST` names one already downloaded), so it installs only
the archive that manifest names, not a local build.

The archive's FFmpeg is not the distribution's, which is GPL and carries encoders (x264, x265,
xvid): `tools/release/ffmpeg.sh` builds FFmpeg 9.0.2 with dav1d 1.5.4 from the tarballs
`tools/release/ffmpeg.pin` pins by SHA-256, under the LGPL 2.1 or later, with decoders, demuxers
and parsers only (MP4/MOV/3GP, MKV/WebM, AVI, MPEG-TS, FLV, GIF and the JPEG, PNG, WebP and BMP
images; H.264, HEVC, VP8, VP9, AV1 through dav1d, MPEG-4 Part 2, MPEG-1 and MPEG-2 video, Motion
JPEG, PNG, WebP, GIF, BMP), no encoder, muxer, protocol, hardware decoding or audio. It needs
nasm, meson, ninja and zlib's header and library (`zlib1g-dev` on Debian and Ubuntu,
`zlib-devel` on Fedora), and takes a few minutes; package.sh builds it once into
`NINFERNO_FFMPEG_PREFIX` (default `build-release-ffmpeg`) and points every tree at it. Offline,
`NINFERNO_FFMPEG_ARCHIVE` and `NINFERNO_DAV1D_ARCHIVE` name the tarballs. package.sh refuses
ffmpeg.sh's test switches (`NINFERNO_DAV1D_PREFIX`, `NINFERNO_FFMPEG_NO_ASM`), and stops when a
library in `lib/` is not that build, or when
`tools/release/ffmpeg_check.py` finds a licence other than LGPL, `--enable-gpl` or
`--enable-nonfree` in the configure line, an encoder, a muxer, a protocol, or a GPL codec
library beside them. The archive's `share/licenses/ffmpeg` carries the licence texts, the check's
report (`BUILD.txt`: the configure line, the decoders and demuxers) and the source tarballs with
the build scripts.

The release toolkit is pinned to its patch level (the `nvcc` line of
`src/ops/generic/data/kernel_facts/sm_<arch>.txt`), because on sm_86 and sm_120 the selector's
choices follow the registers nvcc compiles for the register-MMA kernels. Those registers are
committed per architecture as kernel-facts snapshots, written from the release toolchain's binaries
with `cuobjdump` (`tools/kernel_facts/kernel_facts.py`, no GPU), and the engine prices from the
snapshot, never from the kernels of the machine it runs on: a build with another nvcc decides as
the release does. Beside the registers a snapshot holds each kernel's K loop counted off its SASS
(the MMAs, the loads by space and bytes, the ALU work per loop iteration;
`tools/kernel_facts/sass_counts.py` says how the loop is found), the facts the counted cost model
reads (#613). `package.sh` (and `package-native.ps1`) check it twice: the nvcc version against
the snapshots, and each engine's kernels against its snapshot (`kernel_facts.py check` on the
linked binary, the SASS pass included: minutes per engine; on a GPU of the generation also
`ninferno-serve selector-facts`, the running kernels' attributes against it). A mismatch (another
flag, source or compiler build) stops the release. Before that, a test build whose nvcc is the
snapshot's checks its own architecture's snapshot when the slow tests run
(`ninferno_kernel_facts_test`; under another nvcc it compares the kernel set alone and skips,
its last line `KERNEL FACTS NOT CHECKED: ...`, which `tools/audit/ctest_skips.sh` counts as not
run), and `tools/dev/kernel_facts_archs.sh`
checks those of the release architectures that no test machine builds (sm_80, sm_90, sm_100),
on a CPU. After a kernel change, regenerate the snapshot
of each architecture from a build of it (`ninja ninferno_kernel_facts_update` in a test tree, or
`kernel_facts.py extract` on the release binary), then the selector goldens that move with it
(`ninferno_selector_golden_test --update`) and the decision atlas of each build set
(`ninferno_decision_properties_test --update-atlas`).
`tools/dev/kernel_code_diff.py OLD NEW` lists the kernels whose instructions differ between two
engines or objects. nvcc gives some sources one code or another from compile to compile, so a
listed kernel is not yet a changed one; the script's description says how to tell.
A build label with no snapshot of its own (`121a`, `120f`, or an architecture added before its
snapshot) prices its register-MMA kernels by threads alone and never takes their latency or wide
variants; `ninferno_kernel_facts_test` fails on such a build until its snapshot is committed.

The same slow tests hold the hot loops of the kernel families named in
`src/ops/generic/data/frame_reads/families.txt` (the ring's tiles) to no read or write of a
thread's frame, which the compiler adds once a thread's registers are all taken and only the
loop's SASS shows (`ninferno_frame_reads_test`, on the architectures that keep a list
`sm_<arch>.txt` beside the families). A kernel that has such reads is listed there by name with
the most it may have and why. After an edit of such a kernel, `ninja ninferno_frame_reads_update`
rewrites the build's list; a new line has to be given its reason by hand before the check passes.
Under another nvcc than the list's the test holds a family to the mean its line allows any compiler:
over it it fails, and the family's code has to be looked at under that nvcc; within it it skips, its
last line `FRAME READS NOT CHECKED: ...`.
