# NInferno on Windows

## Install

Download **NInferno-Setup.exe** from the newest [release](https://github.com/Brontir/NInferno/releases)
and run it. It needs no administrator rights and builds nothing:

1. It reads your GPUs (`nvidia-smi`) and shows them. An NVIDIA driver must be installed
   ([nvidia.com/drivers](https://www.nvidia.com/drivers)); every GPU from compute capability 7.0 runs:
   GeForce RTX 20 to 50, the workstation (Quadro, RTX A/Ada/PRO) and datacenter (Tesla V100, T4, A100,
   A10, L4, L40, ...) cards, several of them in one machine. H100, H200, B200 and B300 have engines too,
   but nobody has run them on those cards yet.
2. It downloads NInferno (one archive for every GPU), checks it against the signed release
   manifest, and installs it under
   `%LOCALAPPDATA%\Programs\NInferno`. The engine carries the Visual C++ runtime it needs: no
   redistributable to install.
3. It adds NInferno to the Start menu and the desktop, and to *Settings → Apps → Installed apps*.

Start **NInferno** from the Start menu: the page opens in your browser (`http://localhost:8090`), and an
icon in the notification area opens it again, checks for updates, or quits (which stops running models).
`NInferno.exe --launch --no-browser` starts the icon and the page without opening the browser (a start
at sign-in, say).
Models download to `%USERPROFILE%\.cache\huggingface\hub`, the cache Hugging Face's own tools use.

### Native engine or WSL 2

**You do not need WSL.** `NInferno-Setup.exe` installs the native Windows engine, and nothing else
is needed. WSL 2 comes in only in these cases:

- **A release without the native engine**, or `NINFERNO_FORCE_WSL=1`: the installer then runs the
  Linux engine in a WSL 2 distribution of its own, named `NInferno` (details below). You install no
  distribution yourself. 0.1.0-beta.2 has the native engine.
- **You want the Linux commands** (`ninferno-start`, `ninferno-update`) on Windows: run the
  [Linux installer](../README.md#1-install) inside a WSL 2 distribution of your own. It needs
  glibc 2.39 or newer: Ubuntu 24.04 or later. The Windows NVIDIA driver serves WSL 2; install no
  Linux driver inside it.

The published speeds were measured on Linux, not on Windows or in WSL 2. The rows record no
operating system; that follows from their drivers: each has a three-part version, such as
615.71.09, as a Linux driver reports it, where Windows and WSL 2 report two parts, such as 581.57. Expect less context on Windows and in
WSL 2 when the card drives your display: the plan keeps a
[desktop reserve](serving.md#memory-context-and-concurrency) for Windows.

The release carries the native Windows engine (`ninferno-windows-x86_64.zip`): an engine per GPU
generation behind one `ninferno-serve.exe`, which starts the one for the GPU a model runs on: RTX 20
to 50 and their workstation cards, V100, A100, and H100/H200 and B200/B300 (these two built, not
measured) have their own; a GPU newer than the release runs Ada's PTX, which the driver compiles at
its first start (up to half an hour, minutes after that; NInferno sets the driver's compile cache,
`CUDA_CACHE_MAXSIZE`, to 4 GiB unless it is set, so the result is kept). A release without the
native archive runs the Linux engine in WSL 2 instead, in a distribution of its own named `NInferno`
(not your Ubuntu: no Linux account to create, nothing from the Microsoft Store). Turning WSL on is
the one step that asks for administrator rights, and Windows may want a restart; the installation
continues by itself after it. `NINFERNO_FORCE_WSL=1` makes the installer take WSL even where a
native build exists.

## Updates

NInferno checks the release manifest (`https://ninferno.brontir.com/releases/latest.json`) when it
starts and once a day, and never waits for it:

- a newer release shows a notification, and a bar on the page with **Update**; one click downloads the
  new installer (its SHA-256 checked against the manifest), which installs the new engine beside the
  old one and starts NInferno again; your models stay;
- you need not stop anything first, but the update does: it closes NInferno, and the page and every
  model it started end with it at once (answers still running are cut off). After the install
  NInferno starts again with the page; start the models again from there;
- a release older than the manifest's `min_version` is out of date: NInferno asks to update at every
  start.

`NINFERNO_UPDATE_CHECK=0` (or `off`, `no`, `false`) turns the daily check off, in the engine and the
tray launcher (Check for updates in the tray menu still checks); `NINFERNO_UPDATE_URL`
points it at another manifest.

Which version runs: *Settings → Apps → Installed apps → NInferno* shows it, and so does
`ninferno-serve.exe --version` in the engine folder (below). An update unpacks the new engine
beside the old one and keeps the one before it; `engine\current.txt` names the one in use.

`ninferno-update` and `ninferno-start` are Linux commands: on Windows the tray icon and the page
update NInferno, and the page lists and starts the models measured on your GPU.

## Uninstall

*Settings → Apps → Installed apps → NInferno → Uninstall* (or `NInferno.exe --uninstall`). The native
engine leaves the downloaded models in the Hugging Face cache, which other tools may share; delete
`%USERPROFILE%\.cache\huggingface\hub` yourself to free that space. With WSL, the `NInferno`
distribution goes, and the models in it with it.

What goes and what stays (native engine):

- removed: the program folder `%LOCALAPPDATA%\Programs\NInferno` and the data folder
  `%LOCALAPPDATA%\NInferno` (with `setup.log` and `converted\`, the conversions of local model
  folders and files), the Start menu and desktop shortcuts and the registry keys;
- kept: the Hugging Face cache `%USERPROFILE%\.cache\huggingface\hub`, which also holds the
  converted hub models (`models--org--name\ninferno\`), and the Hugging Face token the page saves
  where `hf auth login` keeps it (`%USERPROFILE%\.cache\huggingface\token`, unless `HF_TOKEN_PATH`
  or `HF_HOME` say otherwise);
- kept: the driver's compile cache for a GPU newer than the release (NInferno sets only its size,
  `CUDA_CACHE_MAXSIZE`, not its place; the driver keeps it in its default folder).

## Command line

The native engine's programs are in `%LOCALAPPDATA%\Programs\NInferno\engine\<release>\bin`, where
`<release>` is the folder of the installed version, `ninferno-<version>-windows-x86_64` (for
0.1.0-beta.2: `engine\ninferno-0.1.0-beta.2-windows-x86_64\bin`). The folder changes with every
update, so look it up in `engine\current.txt` rather than putting it on the `PATH` for good.
`ninferno-serve.exe`, `ninferno-convert.exe` and `ninferno-ui.exe` take the same options as on Linux
(see [serving](serving.md)). `ninferno-serve.exe unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M`
downloads, converts and serves a model on `http://localhost:8080`, and
`ninferno-serve.exe unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS` serves Qwen4 on a 24 GB card
([Qwen4 in the README](../README.md#qwen4-35b-a3b)). The models the page starts run the same
programs.

## Build from source

Needs Visual Studio 2022 Build Tools (the C++ workload), the CUDA Toolkit 13.x (12.8 for V100), CMake,
Ninja and [vcpkg](https://github.com/microsoft/vcpkg) (the libraries Linux takes from the distribution:
FFmpeg, curl, OpenSSL; `vcpkg.json` names them). Then, in PowerShell:

```powershell
tools\release\windows\package-native.ps1 -Vcpkg C:\vcpkg -Version 0.1.0
```

builds an engine per GPU generation (`-Archs`, default `120a,100,90,89,86,80,75`: Blackwell RTX,
datacenter Blackwell, Hopper, Ada with PTX, Ampere, Turing; `-Cuda70` with CUDA 12.8 adds Volta), each in its own tree, and packs them with
the dispatcher into `dist\ninferno-windows-x86_64.zip`. The installer itself
(`tools/release/windows`) is a small Win32 program cross-compiled on Linux with mingw-w64:
`tools/release/windows/build.sh VERSION`.

### What differs from Linux

- Files: positional reads and writes, `O_DIRECT` (`FILE_FLAG_NO_BUFFERING`, the same 4096-byte
  alignment), file views for mappings, and locks go through `src/core/sys.h`; page-cache advice is a
  no-op, and Windows journals directory entries itself.
- Processes (the page's models): each runs in a job object, so its whole tree ends with it and with the
  page; *Stop* sends Ctrl+Break, which `ninferno-serve` takes as SIGTERM (it drains), and ends the job
  after the grace period.
- Executables carry a manifest that makes the process code page UTF-8 (non-ASCII user names and paths).
- Hugging Face cache links: Windows allows symbolic links only in Developer Mode; without it the cache
  holds hard links to its blobs. A cache that WSL downloaded holds Linux symbolic links, which Windows
  programs cannot open: give the native engine a cache of its own (the default) or the model file.
