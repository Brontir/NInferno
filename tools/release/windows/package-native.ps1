# package-native.ps1 [-Archs 120a,100,90,89,86,80,75] [-OutDir dist] [-Version 0.1.0] [-Vcpkg C:\vcpkg]
#                    [-Cuda70 "C:\...\CUDA\v12.8"] [-Jobs N]
#
# Builds NInferno with MSVC + CUDA on Windows and packs the one archive NInferno-Setup.exe installs
# on every machine (no WSL), whatever its GPUs:
#
#   ninferno-<version>-windows-x86_64/
#     bin/    ninferno-serve.exe           the entry point (apps/dispatch): starts the engine for the
#                                          GPU a command runs on
#             ninferno-serve-sm<tag>.exe   one engine per GPU generation (120a Blackwell RTX/PRO,
#                                          100 datacenter Blackwell, 90 Hopper, 89 Ada (with PTX: any
#                                          later GPU), 86 and 80 Ampere, 75 Turing, 70 Volta)
#             ninferno-ui.exe, ninferno-convert.exe, the DLLs they load (FFmpeg, curl, OpenSSL, zlib
#             from vcpkg; the Visual C++ runtime); the CUDA runtime is linked statically
#     share/ninferno/   engines.json (which engine runs where), route tables, drafter rankings, the
#                       chat window (llama-ui), release.json
#
#   -> ninferno-windows-x86_64.zip (+ .sha256), the name the release manifest lists.
#
# Each architecture builds in its own tree (build-windows-<arch>; NINFERNO_BUILD_ROOT moves them).
# Needs Visual Studio 2022 Build Tools (C++), the CUDA Toolkit the release pins (facts_index.txt; 12.8 for Volta: -Cuda70),
# CMake, Ninja and vcpkg (vcpkg.json; the first build compiles FFmpeg and curl once).
param(
    [string]$Archs = "120a,100,90,89,86,80,75",
    [string]$OutDir = "dist",
    [string]$Version = "",
    [string]$Vcpkg = $env:VCPKG_ROOT,
    [string]$Cuda70 = "",
    [int]$Jobs = 0
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path "$PSScriptRoot\..\..\..").Path
if (-not $Version) { $Version = (git -C $Root describe --tags --always --dirty 2>$null); if (-not $Version) { $Version = 'dev' } }
# The manifest's spelling (0.1.0, not v0.1.0): the installer finds ninferno-<version>-windows-x86_64 by it.
$Version = $Version -replace '^v', ''
if (-not $Vcpkg -or -not (Test-Path "$Vcpkg\scripts\buildsystems\vcpkg.cmake")) { throw "vcpkg not found: pass -Vcpkg or set VCPKG_ROOT" }
$OutDir = [IO.Path]::GetFullPath($OutDir)
$BuildRoot = if ($env:NINFERNO_BUILD_ROOT) { $env:NINFERNO_BUILD_ROOT } else { $Root }
$Name = "ninferno-$Version-windows-x86_64"
$Stage = "$OutDir\$Name"
$Zip = "ninferno-windows-x86_64.zip"
$ArchList = $Archs -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ }
# -Cuda70 adds the Volta engine (CUDA 12.8 builds it; the default list's CUDA 13 cannot).
if ($Cuda70 -and -not ($ArchList -contains '70')) { $ArchList += '70' }

# The MSVC environment (cl, link, the Windows SDK) for x64, as a "x64 Native Tools" prompt has it.
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    # Visual Studio 2022 (17.x): the host compiler the CUDA Toolkit supports (a newer one may not be).
    $vs = & $vswhere -latest -products * -version "[17.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { throw "Visual Studio 2022 Build Tools with the C++ workload not found" }
    $vars = cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>nul && set"
    foreach ($line in $vars) { if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2]) } }
}

# The release's nvcc is pinned to the patch level, as on Linux (the kernel-facts snapshots,
# src/ops/generic/data/kernel_facts/, #612): the register-MMA kernels' registers fix the selector's
# choices on RTX 30 / 50, and the price reads the snapshot the pinned nvcc made.
$pinned = ((Get-Content "$Root\src\ops\generic\data\kernel_facts\sm_120a.txt") | Select-String '^nvcc ([0-9.]+)$').Matches[0].Groups[1].Value
$nvccVersion = (& nvcc --version | Select-String 'V([0-9]+\.[0-9]+\.[0-9]+)').Matches[0].Groups[1].Value
if ([version]$nvccVersion -ne [version]$pinned) { throw "nvcc $nvccVersion, the release is pinned to $pinned (selector goldens, #556)" }

# CMake, nvcc and cl write warnings to stderr; their exit codes are checked instead.
$ErrorActionPreference = 'Continue'
$installed = if ($env:VCPKG_INSTALLED_DIR) { $env:VCPKG_INSTALLED_DIR } else { "$Root\vcpkg_installed" }
$parallel = if ($Jobs -gt 0) { @('--parallel', $Jobs) } else { @('--parallel') }
# The kernels a tree compiled against their kernel-facts snapshot (#612): the linked engine read
# with cuobjdump (tools/kernel_facts/kernel_facts.py check: no GPU), and, on a GPU of the
# generation, the running kernels' attributes too (`ninferno-serve selector-facts`, the probe the
# selector goldens are priced by; exit 2 without such a GPU: not run, the first check having
# passed). Any other failure stops the release.
# nvcc with MSVC as the host compiler makes other register allocations of some kernels than the
# Linux build (sm_89 / sm_90 r8, moer8, gemma4 rows), so an engine built here is checked against
# data\kernel_facts\windows\sm_<arch>.txt where that file exists, the snapshot this build embeds
# (src\ops\generic\host_sources.cmake). NINFERNO_FACTS_EXTRACT_DIR=DIR writes each engine's
# snapshot to DIR\sm_<arch>.txt instead of failing on a difference (to commit under windows\).
# Each check reads the linked engine with one cuobjdump per batch of kernels, which on Windows takes
# about a second a kernel: one after the other they cost hours, so each runs in the background
# while the next tree builds, and Wait-KernelFacts collects them before the archive is made.
# At most $MaxChecks run at once, below normal priority: each cuobjdump batch holds ~1.5 GB, beside
# a build whose ptxas needs the memory (a ptxas killed for want of it loses the build).
# A failure anywhere stops the checks still running (the trap), so no orphan keeps an engine open.
$checks = @()
$MaxChecks = 3
function Start-KernelFacts([string]$arch, [string]$exe, [string]$nvccExe) {
    $running = @($script:checks | Where-Object { -not $_.process.HasExited })
    while ($running.Count -ge $MaxChecks) {
        $running[0].process.WaitForExit()
        $running = @($script:checks | Where-Object { -not $_.process.HasExited })
    }
    $version = (& $nvccExe --version | Select-String 'V([0-9]+\.[0-9]+\.[0-9]+)').Matches[0].Groups[1].Value
    $facts = "$Root\src\ops\generic\data\kernel_facts"
    $expected = if (Test-Path "$facts\windows\sm_$arch.txt") { "$facts\windows\sm_$arch.txt" } else { "$facts\sm_$arch.txt" }
    $tool = "`"$Root\tools\kernel_facts\kernel_facts.py`""
    $common = @('--binary', "`"$exe`"", '--nvcc', $version, '--cuda-bin', "`"$(Split-Path $nvccExe)`"")
    if ($env:NINFERNO_FACTS_EXTRACT_DIR) {
        New-Item -ItemType Directory -Force $env:NINFERNO_FACTS_EXTRACT_DIR | Out-Null
        $arguments = @('-B', $tool, 'extract') + $common +
            @('--arch', $arch, '--source-root', "`"$Root`"", '-o', "`"$env:NINFERNO_FACTS_EXTRACT_DIR\sm_$arch.txt`"")
        $what = "the sm_$arch snapshot could not be extracted"
    } else {
        # --stamp, as package.sh passes it: a passed check is recorded under the build root, keyed on
        # the engine's device code, the snapshot, nvcc and the checker (kernel_facts.py check_key). A
        # run again over unchanged kernels (a tag after its release candidate: only the version
        # string moved) skips the check, the hours of cuobjdump this build otherwise repeats.
        $stamp = "$BuildRoot\kernel-facts-checked\sm_$arch"
        $arguments = @('-B', $tool, 'check') + $common + @('--expected', "`"$expected`"", '--stamp', "`"$stamp`"")
        $what = "the sm_$arch kernels differ from their snapshot $expected (kernel-facts snapshots, #612)"
    }
    $log = "$BuildRoot\kernel-facts-sm$arch.log"
    $process = Start-Process -FilePath (Get-Command python).Source -ArgumentList $arguments -PassThru -NoNewWindow `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    $null = $process.Handle  # cached now, or ExitCode reads empty once the process has exited
    try { $process.PriorityClass = 'BelowNormal' } catch { }  # cuobjdump, its child, inherits it
    $script:checks += [pscustomobject]@{ arch = $arch; process = $process; log = $log; what = $what }
}
function Stop-KernelFacts {
    foreach ($check in $script:checks) {
        if ($check.process -and -not $check.process.HasExited) { & taskkill /T /F /PID $check.process.Id 2>&1 | Out-Null }
    }
}
# A trap holds for the whole script from its first line, the function only once defined: an error
# before this point (vcpkg, Visual Studio, the nvcc pin) reaches the user as it is.
trap { if (Get-Command Stop-KernelFacts -ErrorAction SilentlyContinue) { Stop-KernelFacts }; break }
function Wait-KernelFacts {
    $failed = @()
    foreach ($check in $script:checks) {
        $check.process.WaitForExit()
        if ($check.process.ExitCode -ne 0) {
            Get-Content $check.log, "$($check.log).err" -Tail 20 -ErrorAction SilentlyContinue | Write-Host
            $failed += $check.what
        }
    }
    if ($failed) { throw ($failed -join '; ') }
}
function Test-SelectorFacts([string]$arch, [string]$exe) {
    $out = & $exe selector-facts
    if ($LASTEXITCODE -eq 2) { Write-Warning "ninferno-serve selector-facts found no GPU that runs the sm_$arch kernels on this machine; the live check was not run"; return }
    if ($LASTEXITCODE -ne 0) { $out | Write-Host; throw "ninferno-serve selector-facts failed for sm_$arch (exit $LASTEXITCODE)" }
}

$engines = @()
$first = $null
foreach ($arch in $ArchList) {
    # Volta needs CUDA 12.8 (CUDA 13 dropped sm_70); without it the release has no Volta engine.
    $nvcc = $null
    if ($arch -eq '70') {
        if (-not $Cuda70) { Write-Warning "no -Cuda70 (CUDA 12.8): the archive has no Volta engine"; continue }
        $nvcc = "$Cuda70\bin\nvcc.exe"
    }
    # Ada's engine carries its PTX too: the driver compiles it, once, for a GPU no engine names (a
    # generation newer than this release).
    $ptx = $arch -eq '89'
    $build = "$BuildRoot\build-windows-$arch"
    $configure = @('-S', $Root, '-B', $build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
        "-DCMAKE_CUDA_ARCHITECTURES=$arch", "-DNINFERNO_CUDA_EMBED_PTX=$(if ($ptx) { 'ON' } else { 'OFF' })",
        '-DNINFERNO_CUDA_LINEINFO=OFF', '-DNINFERNO_BUILD_APPS=ON', '-DBUILD_TESTING=OFF',
        '-DNINFERNO_BUILD_BENCHMARKS=OFF', '-DNINFERNO_SOURCE_TREE_PATHS=OFF',
        "-DNINFERNO_VERSION_STRING=$Version",
        "-DCMAKE_TOOLCHAIN_FILE=$Vcpkg\scripts\buildsystems\vcpkg.cmake", '-DVCPKG_TARGET_TRIPLET=x64-windows',
        "-DVCPKG_INSTALLED_DIR=$installed")
    if ($nvcc) { $configure += "-DCMAKE_CUDA_COMPILER=$nvcc" }
    & cmake @configure
    if ($LASTEXITCODE -ne 0) { throw "cmake configure failed (sm_$arch)" }
    # The first tree builds the programs every machine shares; the others their engine alone.
    $targets = if ($null -eq $first) { @('ninferno-serve', 'ninferno-ui', 'ninferno-convert', 'ninferno-dispatch') } else { @('ninferno-serve') }
    & cmake --build $build @parallel --target $targets
    if ($LASTEXITCODE -ne 0) { throw "build failed (sm_$arch)" }
    if ($null -eq $first) {
        $first = $build
        if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
        & cmake --install $build --prefix $Stage --strip
        if ($LASTEXITCODE -ne 0) { throw "cmake --install failed" }
        Remove-Item "$Stage\bin\ninferno-serve.exe"
        # The chat window (llama-ui), fetched at configure time: a configure that could not fetch it
        # only warns, and an archive without it has a page with no chat.
        if (-not (Test-Path "$Stage\share\ninferno\llama-ui\index.html")) {
            throw "share\ninferno\llama-ui\index.html missing: configure with network access (NINFERNO_UI_CHAT)"
        }
    }
    Start-KernelFacts $arch "$build\apps\ninferno-serve.exe" $(if ($nvcc) { $nvcc } else { (Get-Command nvcc).Source })
    if ($arch -eq '86' -or $arch -eq '120a') { Test-SelectorFacts $arch "$build\apps\ninferno-serve.exe" }
    Copy-Item "$build\apps\ninferno-serve.exe" "$Stage\bin\ninferno-serve-sm$arch.exe"
    $engines += [ordered]@{ tag = $arch; arch = [int]($arch -replace '[^0-9]', ''); specific = [bool]($arch -match '[af]$'); ptx = $ptx }
}
if ($null -eq $first) { throw "no architecture built" }
Wait-KernelFacts
Copy-Item "$first\apps\ninferno-dispatch.exe" "$Stage\bin\ninferno-serve.exe"
[ordered]@{ engines = $engines } | ConvertTo-Json -Depth 4 | Set-Content -Encoding ascii "$Stage\share\ninferno\engines.json"

# The DLLs the executables load, from vcpkg's bin (the system's and the NVIDIA driver's stay out).
$vcpkgBin = Get-ChildItem -Path $first -Recurse -Filter 'avcodec*.dll' -ErrorAction SilentlyContinue |
    Select-Object -First 1 | ForEach-Object { $_.DirectoryName }
if (-not $vcpkgBin) { throw "vcpkg's DLLs not found under $first" }
Get-ChildItem "$vcpkgBin\*.dll" | Copy-Item -Destination "$Stage\bin"
# Their licenses: each vcpkg port's copyright file (vcpkg_installed\<triplet>\share\<port>).
$copyrights = @(Get-ChildItem "$installed\x64-windows\share\*\copyright" -ErrorAction SilentlyContinue)
if ($copyrights.Count -eq 0) { throw "no vcpkg copyright files under $installed\x64-windows\share" }
$copyrights | ForEach-Object {
    $port = Join-Path "$Stage\share\licenses" $_.Directory.Name
    New-Item -ItemType Directory -Force $port | Out-Null
    Copy-Item $_.FullName (Join-Path $port 'copyright')
}
# The Visual C++ runtime (msvcp140*, vcruntime140*), app-local as Microsoft's redistribution terms
# allow: a machine without the VC++ Redistributable runs NInferno too (the UCRT is Windows' own).
$crt = Get-ChildItem "$env:VCToolsRedistDir\x64" -Directory -Filter 'Microsoft.VC*.CRT' | Select-Object -First 1
if (-not $crt) { throw "the Visual C++ runtime (VCToolsRedistDir\x64\Microsoft.VC*.CRT) not found" }
Get-ChildItem "$($crt.FullName)\*.dll" | Copy-Item -Destination "$Stage\bin"
# pdfium for PDF documents, loaded at run time from bin\ (the pin pdfium.sh reads too).
$pdfiumPin = @{}
Get-Content "$PSScriptRoot\..\pdfium.pin" | Where-Object { $_ -and -not $_.StartsWith('#') } |
    ForEach-Object { $key, $value = $_ -split ' ', 2; $pdfiumPin[$key] = $value }
$pdfiumTag = $pdfiumPin['tag']
$pdfiumSha = $pdfiumPin['win-x64']
$pdfiumTmp = Join-Path ([IO.Path]::GetTempPath()) "ninferno-pdfium-$PID"
New-Item -ItemType Directory -Force $pdfiumTmp | Out-Null
try {
    $pdfiumTgz = Join-Path $pdfiumTmp 'pdfium-win-x64.tgz'
    if ($env:NINFERNO_PDFIUM_ARCHIVE) { Copy-Item $env:NINFERNO_PDFIUM_ARCHIVE $pdfiumTgz }
    else { Invoke-WebRequest -UseBasicParsing -OutFile $pdfiumTgz "https://github.com/bblanchon/pdfium-binaries/releases/download/$($pdfiumTag -replace '/', '%2F')/pdfium-win-x64.tgz" }
    if ((Get-FileHash -Algorithm SHA256 $pdfiumTgz).Hash.ToLower() -ne $pdfiumSha) { throw "pdfium $pdfiumTag checksum mismatch" }
    & "$env:SystemRoot\System32\tar.exe" -xzf $pdfiumTgz -C $pdfiumTmp
    Copy-Item "$pdfiumTmp\bin\pdfium.dll" "$Stage\bin"
    New-Item -ItemType Directory -Force "$Stage\share\licenses\pdfium" | Out-Null
    Copy-Item "$pdfiumTmp\LICENSE" "$Stage\share\licenses\pdfium\LICENSE"
    Copy-Item -Recurse "$pdfiumTmp\licenses" "$Stage\share\licenses\pdfium\third_party"
} finally { Remove-Item -Recurse -Force $pdfiumTmp }
& "$Stage\bin\ninferno-serve.exe" --version
$cuda = (& nvcc --version | Select-String 'release ([0-9.]+)').Matches[0].Groups[1].Value
@{ version = $Version; archs = @($engines | ForEach-Object { $_.tag }); cuda = $cuda; os = 'windows'; built = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ') } |
    ConvertTo-Json -Compress | Set-Content -Encoding ascii "$Stage\share\ninferno\release.json"
Copy-Item "$Root\LICENSE", "$Root\NOTICE" $Stage

Push-Location $OutDir
try {
    if (Test-Path $Zip) { Remove-Item $Zip }
    & "$env:SystemRoot\System32\tar.exe" -a -cf $Zip $Name
    if ($LASTEXITCODE -ne 0) { throw "zip failed" }
    $hash = (Get-FileHash -Algorithm SHA256 $Zip).Hash.ToLower()
    # One LF-terminated line, as sha256sum writes it: Set-Content ends it with CRLF, and
    # `sha256sum -c` (publish.sh, the release server) then looks for a file named "<zip>\r".
    [System.IO.File]::WriteAllText("$OutDir\$Zip.sha256", "$hash  $Zip`n", [System.Text.Encoding]::ASCII)
} finally { Pop-Location }
Get-Item "$OutDir\$Zip" | Select-Object Name, Length
