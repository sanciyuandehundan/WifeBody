param(
    [string]$OutputPath = ""
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$source = Join-Path $projectRoot "native_audio\process_loopback_capture.cpp"
if (-not $OutputPath) {
    $OutputPath = Join-Path $projectRoot "native_audio\process_loopback_capture.exe"
}

$vcvars = $null
if ($env:WIFE_VCVARS64 -and (Test-Path -LiteralPath $env:WIFE_VCVARS64)) {
    $vcvars = $env:WIFE_VCVARS64
} else {
    $vswhere = @(
        "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe",
        "${env:ProgramFiles}\Microsoft Visual Studio\Installer\vswhere.exe"
    ) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if ($vswhere) {
        $install = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($install) {
            $cand = Join-Path $install "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path -LiteralPath $cand) { $vcvars = $cand }
        }
    }
}
if (-not $vcvars) {
    throw "Visual Studio x64 C++ build environment not found (set WIFE_VCVARS64 or install BuildTools)"
}

$outputDirectory = Split-Path -Parent $OutputPath
New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
$intermediate = Join-Path $projectRoot "build_native_installer\process_loopback_capture.obj"
New-Item -ItemType Directory -Path (Split-Path -Parent $intermediate) -Force | Out-Null
$command = '"{0}" >nul && cl.exe /nologo /std:c++17 /EHsc /O2 /W4 /DUNICODE /D_UNICODE "{1}" /Fo:"{2}" /Fe:"{3}" ole32.lib uuid.lib mmdevapi.lib' -f $vcvars, $source, $intermediate, $OutputPath
& "$env:SystemRoot\System32\cmd.exe" /d /s /c $command
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $OutputPath)) {
    throw "Process loopback capture build failed with exit code $LASTEXITCODE"
}
Write-Host "Built: $OutputPath"
