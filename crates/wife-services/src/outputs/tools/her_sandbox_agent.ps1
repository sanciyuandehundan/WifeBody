# Pure-ASCII Windows Sandbox agent (zero Python, zero external DLLs, zero CJK).
# Runs inside Windows Sandbox using built-in Windows PowerShell and Win32 P/Invoke.
# Usage: powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File agent.ps1 <mailbox_dir> <games_folder_name>

param(
    [Parameter(Mandatory = $true)][string]$BoxDir,
    [string]$GamesFolderName = "HerGames"
)

$ErrorActionPreference = "Stop"
$Utf8NoBom = New-Object Text.UTF8Encoding($false)
$InstallPolicy = "C:\her\policy\install"
$GamesDir = Join-Path (Join-Path $env:USERPROFILE "Desktop") $GamesFolderName
$DownloadsDir = Join-Path $GamesDir "downloads"

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
using System.Text;
public static class WifeBoxWin32 {
    [StructLayout(LayoutKind.Sequential)]
    public struct KEYBDINPUT {
        public ushort wVk;
        public ushort wScan;
        public uint dwFlags;
        public uint time;
        public IntPtr dwExtraInfo;
    }
    [StructLayout(LayoutKind.Sequential)]
    public struct MOUSEINPUT {
        public int dx;
        public int dy;
        public uint mouseData;
        public uint dwFlags;
        public uint time;
        public IntPtr dwExtraInfo;
    }
    [StructLayout(LayoutKind.Explicit)]
    public struct INPUTUNION {
        [FieldOffset(0)] public KEYBDINPUT ki;
        [FieldOffset(0)] public MOUSEINPUT mi;
    }
    [StructLayout(LayoutKind.Sequential)]
    public struct INPUT {
        public uint type;
        public INPUTUNION u;
    }
    [DllImport("user32.dll", SetLastError = true)]
    public static extern uint SendInput(uint nInputs, INPUT[] pInputs, int cbSize);
    [DllImport("user32.dll")]
    public static extern uint MapVirtualKeyW(uint uCode, uint uMapType);
    [DllImport("user32.dll")]
    public static extern int GetSystemMetrics(int nIndex);
    [DllImport("user32.dll")]
    public static extern bool SetCursorPos(int X, int Y);
    [DllImport("user32.dll")]
    public static extern void mouse_event(uint dwFlags, int dx, int dy, uint dwData, IntPtr dwExtraInfo);
    [DllImport("user32.dll")]
    public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    public static extern int GetWindowTextW(IntPtr hWnd, StringBuilder lpString, int nMaxCount);
    [DllImport("user32.dll")]
    public static extern bool IsWindowVisible(IntPtr hWnd);
    [DllImport("user32.dll")]
    public static extern IntPtr GetWindow(IntPtr hWnd, uint uCmd);
    public delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);
    [DllImport("user32.dll")]
    public static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);
}
"@

$KeyMap = @{
    "up" = 0x26; "down" = 0x28; "left" = 0x25; "right" = 0x27
    "space" = 0x20; "enter" = 0x0D; "esc" = 0x1B; "tab" = 0x09
    "backspace" = 0x08; "pageup" = 0x21; "pagedown" = 0x22
}
foreach ($c in "abcdefghijklmnopqrstuvwxyz0123456789".ToCharArray()) {
    $KeyMap[$c.ToString()] = [int][char]$c.ToString().ToUpper()
}
$ExtendedKeys = @(0x25, 0x26, 0x27, 0x28, 0x21, 0x22)

function May-Install {
    if (-not (Test-Path -LiteralPath $InstallPolicy)) { return $false }
    return ((Get-Content -LiteralPath $InstallPolicy -Raw -Encoding UTF8).Trim() -eq "1")
}

function Send-KeyInput([ushort]$scan, [uint32]$flags) {
    $inp = New-Object WifeBoxWin32+INPUT
    $inp.type = 1
    $inp.u.ki.wVk = 0
    $inp.u.ki.wScan = $scan
    $inp.u.ki.dwFlags = $flags
    $arr = New-Object WifeBoxWin32+INPUT[] 1
    $arr[0] = $inp
    $sent = [WifeBoxWin32]::SendInput(1, $arr, [Runtime.InteropServices.Marshal]::SizeOf([type][WifeBoxWin32+INPUT]))
    if ($sent -ne 1) { throw "send_input_failed" }
}

function Invoke-SandboxAction($req) {
    $op = [string]$req.do
    switch ($op) {
        "ping" { return @{ ok = $true; result = "ready" } }
        "key" {
            $k = ([string]$req.key).ToLowerInvariant()
            if (-not $KeyMap.ContainsKey($k)) { return @{ ok = $false; error_code = "unknown_key" } }
            $vk = [uint32]$KeyMap[$k]
            $scan = [ushort][WifeBoxWin32]::MapVirtualKeyW($vk, 0)
            $flags = [uint32]0x0008
            if ($ExtendedKeys -contains $vk) { $flags = $flags -bor 0x0001 }
            $times = 1
            if ($null -ne $req.times) { $times = [Math]::Max(1, [Math]::Min(10, [int]$req.times)) }
            for ($i = 0; $i -lt $times; $i++) {
                Send-KeyInput -scan $scan -flags $flags
                Start-Sleep -Milliseconds 50
                Send-KeyInput -scan $scan -flags ($flags -bor 0x0002)
                Start-Sleep -Milliseconds 100
            }
            return @{ ok = $true; result = "key:$k" }
        }
        "type" {
            $text = [string]$req.text
            foreach ($ch in $text.ToCharArray()) {
                $code = [ushort][int]$ch
                Send-KeyInput -scan $code -flags 0x0004
                Send-KeyInput -scan $code -flags 0x0006
            }
            return @{ ok = $true; result = "typed" }
        }
        "click" {
            $w = [WifeBoxWin32]::GetSystemMetrics(0)
            $h = [WifeBoxWin32]::GetSystemMetrics(1)
            $px = [int]([double]$req.x * $w)
            $py = [int]([double]$req.y * $h)
            [WifeBoxWin32]::SetCursorPos($px, $py) | Out-Null
            [WifeBoxWin32]::mouse_event(0x0002, 0, 0, 0, [IntPtr]::Zero)
            [WifeBoxWin32]::mouse_event(0x0004, 0, 0, 0, [IntPtr]::Zero)
            return @{ ok = $true; result = "clicked" }
        }
        "windows" {
            $frontSb = New-Object Text.StringBuilder 256
            [WifeBoxWin32]::GetWindowTextW([WifeBoxWin32]::GetForegroundWindow(), $frontSb, 256) | Out-Null
            $list = New-Object Collections.Generic.List[string]
            $cb = [WifeBoxWin32+EnumWindowsProc]{
                param($hwnd, $lp)
                if ([WifeBoxWin32]::IsWindowVisible($hwnd) -and [WifeBoxWin32]::GetWindow($hwnd, 4) -eq [IntPtr]::Zero) {
                    $sb = New-Object Text.StringBuilder 256
                    if ([WifeBoxWin32]::GetWindowTextW($hwnd, $sb, 256) -gt 0) {
                        $t = $sb.ToString()
                        if ($t -and $t -ne "Program Manager" -and $t -ne "Windows Input Experience") {
                            if ($list.Count -lt 12) { $list.Add($t) }
                        }
                    }
                }
                return $true
            }
            [WifeBoxWin32]::EnumWindows($cb, [IntPtr]::Zero) | Out-Null
            return @{ ok = $true; result = @{ front = $frontSb.ToString(); windows = $list.ToArray() } }
        }
        "open" {
            $install = May-Install
            $what = [string]$req.what
            if ([string]::IsNullOrWhiteSpace($what)) {
                return @{ ok = $false; error_code = "invalid_arg" }
            }
            $what = $what.Trim()
            $lower = $what.ToLowerInvariant()
            if ($lower.StartsWith("http://") -or $lower.StartsWith("https://")) {
                $uri = [Uri]$what
                $p = $uri.AbsolutePath.ToLowerInvariant()
                if (-not $install -and ($p.EndsWith(".exe") -or $p.EndsWith(".msi") -or $p.EndsWith(".zip"))) {
                    return @{ ok = $false; error_code = "install_denied" }
                }
                $polKey = "HKCU:\SOFTWARE\Policies\Microsoft\Edge"
                if (-not (Test-Path $polKey)) { New-Item -Path $polKey -Force | Out-Null }
                Set-ItemProperty -Path $polKey -Name "DownloadRestrictions" -Type DWord -Value $(if ($install) { 0 } else { 3 })
                Start-Process ("microsoft-edge:" + $what) | Out-Null
                return @{ ok = $true; result = "opened_url" }
            }
            if (-not $install) { return @{ ok = $false; error_code = "run_denied" } }
            $roots = @(
                (Join-Path $env:ProgramData "Microsoft\Windows\Start Menu\Programs"),
                (Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"),
                (Join-Path $env:USERPROFILE "Desktop"),
                $GamesDir
            )
            foreach ($r in $roots) {
                if (-not (Test-Path -LiteralPath $r)) { continue }
                $hit = Get-ChildItem -LiteralPath $r -Recurse -File -ErrorAction SilentlyContinue | Where-Object {
                    $nm = $_.Name.ToLowerInvariant()
                    $nm.Contains($lower) -and ($nm.EndsWith(".lnk") -or $nm.EndsWith(".exe") -or $nm.EndsWith(".url")) -and (-not $nm.Contains("uninstall"))
                } | Select-Object -First 1
                if ($null -ne $hit) {
                    Start-Process -FilePath $hit.FullName | Out-Null
                    return @{ ok = $true; result = ("opened:" + $hit.Name) }
                }
            }
            return @{ ok = $false; error_code = "not_found" }
        }
        "install" {
            if (-not (May-Install)) { return @{ ok = $false; error_code = "install_denied" } }
            $url = [string]$req.url
            if (-not $url.ToLowerInvariant().StartsWith("https://")) { return @{ ok = $false; error_code = "https_only" } }
            $uri = [Uri]$url
            $name = [IO.Path]::GetFileName($uri.AbsolutePath)
            $lower = $name.ToLowerInvariant()
            if (-not ($lower.EndsWith(".exe") -or $lower.EndsWith(".msi") -or $lower.EndsWith(".zip"))) {
                return @{ ok = $false; error_code = "unsupported_package" }
            }
            New-Item -ItemType Directory -Path $DownloadsDir -Force | Out-Null
            $dest = Join-Path $DownloadsDir $name
            Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing -TimeoutSec 60 | Out-Null
            if ($lower.EndsWith(".zip")) {
                $target = Join-Path $GamesDir ([IO.Path]::GetFileNameWithoutExtension($name))
                Expand-Archive -LiteralPath $dest -DestinationPath $target -Force
                return @{ ok = $true; result = ("extracted:" + [IO.Path]::GetFileName($target)) }
            }
            if ($lower.EndsWith(".msi")) {
                $proc = Start-Process -FilePath "msiexec.exe" -ArgumentList @("/i", $dest, "/qn", "/norestart") -Wait -PassThru
                if ($proc.ExitCode -eq 0) { return @{ ok = $true; result = ("installed:" + $name) } }
                return @{ ok = $false; error_code = ("installer_exit:" + $proc.ExitCode) }
            }
            Start-Process -FilePath $dest | Out-Null
            return @{ ok = $true; result = ("launched_installer:" + $name) }
        }
        "look" {
            Add-Type -AssemblyName System.Drawing
            $w = [WifeBoxWin32]::GetSystemMetrics(0)
            $h = [WifeBoxWin32]::GetSystemMetrics(1)
            $bmp = New-Object Drawing.Bitmap $w, $h
            $gfx = [Drawing.Graphics]::FromImage($bmp)
            $gfx.CopyFromScreen(0, 0, 0, 0, $bmp.Size)
            $tmp = Join-Path $BoxDir "screen.png.tmp"
            $out = Join-Path $BoxDir "screen.png"
            $bmp.Save($tmp, [Drawing.Imaging.ImageFormat]::Png)
            $gfx.Dispose()
            $bmp.Dispose()
            Move-Item -LiteralPath $tmp -Destination $out -Force
            return @{ ok = $true; result = @{ width = $w; height = $h } }
        }
        "adapters" {
            $names = @(Get-CimInstance Win32_VideoController | ForEach-Object { ([string]$_.Name).Trim() } | Where-Object { $_ })
            return @{ ok = $true; result = $names }
        }
        default {
            return @{ ok = $false; error_code = "unknown_action" }
        }
    }
}

$inDir = Join-Path $BoxDir "in"
$outDir = Join-Path $BoxDir "out"
New-Item -ItemType Directory -Path $inDir -Force | Out-Null
New-Item -ItemType Directory -Path $outDir -Force | Out-Null
New-Item -ItemType Directory -Path $GamesDir -Force | Out-Null

while ($true) {
    $aliveTmp = Join-Path $BoxDir "alive.tmp"
    $aliveDst = Join-Path $BoxDir "alive"
    $nowUnix = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds().ToString()
    [IO.File]::WriteAllText($aliveTmp, $nowUnix, $Utf8NoBom)
    Move-Item -LiteralPath $aliveTmp -Destination $aliveDst -Force

    $files = Get-ChildItem -LiteralPath $inDir -Filter "*.json" -File -ErrorAction SilentlyContinue | Sort-Object Name
    foreach ($f in $files) {
        $raw = Get-Content -LiteralPath $f.FullName -Raw -Encoding UTF8
        Remove-Item -LiteralPath $f.FullName -Force -ErrorAction SilentlyContinue
        try {
            $req = $raw | ConvertFrom-Json
            $res = Invoke-SandboxAction $req
        } catch {
            $res = @{ ok = $false; error_code = "agent_exception" }
        }
        $json = $res | ConvertTo-Json -Compress -Depth 6
        $outTmp = Join-Path $outDir ($f.Name + ".tmp")
        $outDst = Join-Path $outDir $f.Name
        [IO.File]::WriteAllText($outTmp, $json, $Utf8NoBom)
        Move-Item -LiteralPath $outTmp -Destination $outDst -Force
    }
    Start-Sleep -Milliseconds 200
}
