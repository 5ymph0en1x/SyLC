# Builds tools\nvenc\sylc_nvenc_mvhevc.exe with the MSYS2 MinGW-w64 GCC (static,
# like tools\x265). Only the vendored MIT nv-codec-headers are compiled in;
# NVENC itself is loaded from the NVIDIA driver at run time.
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = Resolve-Path (Join-Path $here '..\..')
$gpp = 'C:\msys64\mingw64\bin\g++.exe'
if (-not (Test-Path $gpp)) { throw "MSYS2 g++ not found at $gpp" }
$env:PATH = 'C:\msys64\mingw64\bin;' + $env:PATH
$headers = Join-Path $repo 'mvc_realtime_demuxer\third_party\nv-codec-headers'
$src = Join-Path $here 'src\sylc_nvenc_mvhevc.cpp'
$out = Join-Path $here 'sylc_nvenc_mvhevc.exe'
& $gpp -O2 -std=c++17 -Wall -I $headers $src -o $out -ld3d11 -ldxgi -static
if ($LASTEXITCODE -ne 0) { throw "g++ failed ($LASTEXITCODE)" }
& $gpp --version | Select-Object -First 1
(Get-FileHash $out -Algorithm SHA256).Hash
