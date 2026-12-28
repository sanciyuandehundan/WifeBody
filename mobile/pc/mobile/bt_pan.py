"""Windows BT PAN and USB hotspot guard: keep direct PC-phone link while blocking cellular default routes."""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

_MSG = json.loads(Path(__file__).with_name("messages.json").read_text(encoding="utf-8"))["bt_pan"]

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
POWERSHELL = "powershell.exe"

# Match localized Windows Bluetooth PAN adapters (PnP ID, description, and display name).
_ADAPTER_FILTER = (
    "$_.PnPDeviceID -like 'BTH\\MS_BTHPAN*' -or "
    "$_.InterfaceDescription -like '*Apple Mobile Device Ethernet*' -or "
    "$_.InterfaceDescription -like '*Personal Area Network*' -or "
    f"$_.InterfaceDescription -like '*{_MSG['desc_pan_zh']}*' -or "
    "$_.InterfaceDescription -like '*Bluetooth PAN*' -or "
    f"$_.Name -like '*{_MSG['name_bt_zh']}*' -or "
    "$_.Name -like '*Bluetooth Network Connection*'"
)

_QUERY_SCRIPT = rf"""
$ErrorActionPreference = 'SilentlyContinue'
$adapters = @(Get-NetAdapter | Where-Object {{ {_ADAPTER_FILTER} }})
$rows = @()
foreach ($a in $adapters) {{
    $ifaces = @(Get-NetIPInterface -InterfaceIndex $a.ifIndex)
    foreach ($i in $ifaces) {{
        $rows += [PSCustomObject]@{{
            index = [int]$a.ifIndex
            alias = [string]$a.Name
            family = [string]$i.AddressFamily
            ignore = [string]$i.IgnoreDefaultRoutes
            router_discovery = [string]$i.RouterDiscovery
            metric = [int]$i.InterfaceMetric
            defaults = @(Get-NetRoute -InterfaceIndex $a.ifIndex -AddressFamily $i.AddressFamily | Where-Object {{ $_.DestinationPrefix -in '0.0.0.0/0','::/0' }}).Count
            state = [string]$i.ConnectionState
        }}
    }}
}}
ConvertTo-Json -InputObject $rows -Compress
""".strip()

_APPLY_TEMPLATE = rf"""
$ErrorActionPreference = 'SilentlyContinue'
$mode = '{{mode}}'
$adapters = @(Get-NetAdapter | Where-Object {{{{ {_ADAPTER_FILTER} }}}})
foreach ($a in $adapters) {{{{
    $idx = [int]$a.ifIndex
    if ($mode -eq 'Enabled') {{{{
        Set-NetIPInterface -InterfaceIndex $idx -AddressFamily IPv4 -IgnoreDefaultRoutes Enabled -RouterDiscovery Disabled -AutomaticMetric Disabled -InterfaceMetric 9999
        Set-NetIPInterface -InterfaceIndex $idx -AddressFamily IPv6 -IgnoreDefaultRoutes Enabled -RouterDiscovery Disabled -AutomaticMetric Disabled -InterfaceMetric 9999
        Remove-NetRoute -InterfaceIndex $idx -DestinationPrefix '0.0.0.0/0' -Confirm:$false
        Remove-NetRoute -InterfaceIndex $idx -DestinationPrefix '::/0' -Confirm:$false
    }}}} else {{{{
        Set-NetIPInterface -InterfaceIndex $idx -AddressFamily IPv4 -IgnoreDefaultRoutes Disabled -RouterDiscovery ControlledByDHCP -AutomaticMetric Enabled
        Set-NetIPInterface -InterfaceIndex $idx -AddressFamily IPv6 -IgnoreDefaultRoutes Disabled -RouterDiscovery Enabled -AutomaticMetric Enabled
        if ($a.Status -eq 'Up') {{{{
            & ipconfig.exe /renew $a.Name | Out-Null
        }}}}
    }}}}
}}}}
""".strip()


@dataclass(frozen=True)
class PanStatus:
    available: bool
    protected: bool
    connected: bool
    count: int = 0
    partial: bool = False


def is_admin() -> bool:
    if os.name != "nt":
        return False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except (AttributeError, OSError):
        return False


def _run_powershell(script: str, *, timeout: float = 8.0) -> str:
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, creationflags=NO_WINDOW,
    )
    if result.returncode != 0:
        raise OSError(result.stderr.strip() or _MSG["ps_exit_code"].format(code=result.returncode))
    return result.stdout.strip()


def _row_protected(row: dict) -> bool:
    if str(row.get("ignore", "")).lower() != "enabled":
        return False
    if row.get("metric") != 9999 or row.get("defaults") != 0:
        return False
    return str(row.get("router_discovery", "")).lower() == "disabled"


def parse_status(raw_json: str) -> PanStatus:
    if not raw_json:
        return PanStatus(available=False, protected=False, connected=False, count=0)
    data = json.loads(raw_json)
    rows = [data] if isinstance(data, dict) else list(data) if isinstance(data, list) else []
    if not rows:
        return PanStatus(available=False, protected=False, connected=False, count=0)
    indexes = {row.get("index") for row in rows if row.get("index") is not None}
    protected = all(_row_protected(row) for row in rows)
    connected = any(str(row.get("state", "")).lower() == "connected" for row in rows)
    return PanStatus(available=True, protected=protected, connected=connected, count=len(indexes),
                     partial=not protected and any(str(r.get("ignore")).lower() == "enabled" for r in rows))


def status(*, runner=_run_powershell) -> PanStatus:
    if os.name != "nt" and runner is _run_powershell:
        return PanStatus(available=False, protected=False, connected=False, count=0)
    try:
        return parse_status(runner(_QUERY_SCRIPT))
    except (OSError, ValueError, subprocess.SubprocessError):
        return PanStatus(available=False, protected=False, connected=False, count=0)


def _run_elevated_file(script_path: Path, *, timeout_ms: int = 20000) -> bool:
    """Run a PowerShell script elevated via Windows UAC and wait for exit."""
    class SHELLEXECUTEINFOW(ctypes.Structure):
        _fields_ = [
            ("cbSize", ctypes.c_ulong),
            ("fMask", ctypes.c_ulong),
            ("hwnd", ctypes.c_void_p),
            ("lpVerb", ctypes.c_wchar_p),
            ("lpFile", ctypes.c_wchar_p),
            ("lpParameters", ctypes.c_wchar_p),
            ("lpDirectory", ctypes.c_wchar_p),
            ("nShow", ctypes.c_int),
            ("hInstApp", ctypes.c_void_p),
            ("lpIDList", ctypes.c_void_p),
            ("lpClass", ctypes.c_wchar_p),
            ("hkeyClass", ctypes.c_void_p),
            ("dwHotKey", ctypes.c_ulong),
            ("hIconOrMonitor", ctypes.c_void_p),
            ("hProcess", ctypes.c_void_p),
        ]

    SEE_MASK_NOCLOSEPROCESS = 0x00000040
    SW_HIDE = 0
    info = SHELLEXECUTEINFOW()
    info.cbSize = ctypes.sizeof(info)
    info.fMask = SEE_MASK_NOCLOSEPROCESS
    info.lpVerb = "runas"
    info.lpFile = POWERSHELL
    info.lpParameters = f'-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "{script_path}"'
    info.nShow = SW_HIDE
    if not ctypes.windll.shell32.ShellExecuteExW(ctypes.byref(info)):
        return False
    handle = info.hProcess
    if not handle:
        return True
    try:
        ctypes.windll.kernel32.WaitForSingleObject(handle, timeout_ms)
        code = ctypes.c_ulong(1)
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        return code.value == 0
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)


def set_protected(on: bool, *, runner=_run_powershell, elevated_runner=_run_elevated_file,
                  admin_check=is_admin) -> tuple[bool, PanStatus]:
    """Enable or disable default-route traffic protection on Windows BT PAN adapters.

    Returns ``(ok, latest_status)``, where ``ok`` means the actual OS state matches ``on``.
    """
    current = status(runner=runner)
    if not current.available:
        return False, current
    if current.protected == on and not current.partial:
        return True, current
    script = _APPLY_TEMPLATE.format(mode="Enabled" if on else "Disabled")
    if admin_check():
        try:
            runner(script)
        except (OSError, subprocess.SubprocessError):
            return False, status(runner=runner)
    else:
        fd, raw_path = tempfile.mkstemp(prefix="wife-bt-pan-", suffix=".ps1")
        path = Path(raw_path)
        try:
            with os.fdopen(fd, "w", encoding="utf-8-sig") as handle:
                handle.write(script)
            if not elevated_runner(path):
                return False, status(runner=runner)
        finally:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
    updated = status(runner=runner)
    return updated.available and updated.protected == on and not updated.partial, updated


def sync_preference(wanted: bool | None, *, runner=_run_powershell, admin_check=is_admin) -> PanStatus:
    """Silently re-apply route protection if the user saved a preference and we already have admin rights."""
    current = status(runner=runner)
    if wanted is None or not current.available or (current.protected == wanted and not current.partial) or not admin_check():
        return current
    _, updated = set_protected(wanted, runner=runner, admin_check=admin_check)
    return updated
