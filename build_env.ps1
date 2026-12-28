# Portable build environment setup for WifeBody on Windows (Rust + MSVC via vswhere + CUDA_PATH)
$ErrorActionPreference = 'Stop'

$rustBin = Join-Path $env:USERPROFILE ".rustup\toolchains\stable-x86_64-pc-windows-msvc\bin"
if ((Test-Path $rustBin) -and ($env:PATH -notlike "*$rustBin*")) {
    $env:PATH = "$rustBin;$env:PATH"
}

if (-not $env:CUDA_PATH -or -not (Test-Path (Join-Path $env:CUDA_PATH "bin\nvcc.exe"))) {
    $cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $cudaRoot) {
        $latest = Get-ChildItem $cudaRoot -Directory | Sort-Object Name -Descending |
            Where-Object { Test-Path (Join-Path $_.FullName "bin\nvcc.exe") } | Select-Object -First 1
        if ($latest) {
            $env:CUDA_PATH = $latest.FullName
        }
    }
}
if ($env:CUDA_PATH) {
    $cudaBin = Join-Path $env:CUDA_PATH "bin"
    if ((Test-Path $cudaBin) -and ($env:PATH -notlike "*$cudaBin*")) {
        $env:PATH = "$cudaBin;$env:PATH"
    }
}

if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vcvars = $null
    if ($env:WIFE_VCVARS64 -and (Test-Path $env:WIFE_VCVARS64)) {
        $vcvars = $env:WIFE_VCVARS64
    } else {
        $vswhere = @(
            "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe",
            "${env:ProgramFiles}\Microsoft Visual Studio\Installer\vswhere.exe"
        ) | Where-Object { Test-Path $_ } | Select-Object -First 1
        if ($vswhere) {
            $install = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
            if ($install) {
                $cand = Join-Path $install "VC\Auxiliary\Build\vcvars64.bat"
                if (Test-Path $cand) { $vcvars = $cand }
            }
        }
    }
    if ($vcvars) {
        $envOut = cmd.exe /c "`"$vcvars`" >nul 2>&1 && set"
        foreach ($line in $envOut) {
            $idx = $line.IndexOf('=')
            if ($idx -gt 0) {
                $k = $line.Substring(0, $idx)
                $v = $line.Substring($idx + 1)
                [System.Environment]::SetEnvironmentVariable($k, $v, 'Process')
            }
        }
    }
}
