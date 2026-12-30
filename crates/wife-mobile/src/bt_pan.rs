//! Windows BT PAN and USB hotspot cellular route guard (blocks cellular default routes).

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::path::Path;
use std::process::Command;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

// Hardware PnP ID `BTH\MS_BTHPAN*` matches Bluetooth PAN on every Windows locale without CJK text.
const ADAPTER_FILTER: &str = "$_.PnPDeviceID -like 'BTH\\MS_BTHPAN*' -or \
    $_.InterfaceDescription -like '*Apple Mobile Device Ethernet*' -or \
    $_.InterfaceDescription -like '*Personal Area Network*' -or \
    $_.InterfaceDescription -like '*Bluetooth PAN*' -or \
    $_.Name -like '*Bluetooth Network Connection*'";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PanStatus {
    pub available: bool,
    pub protected: bool,
    pub connected: bool,
    pub count: usize,
    pub partial: bool,
}

pub fn query_script() -> String {
    format!(
        "$ErrorActionPreference = 'SilentlyContinue'\n\
         $adapters = @(Get-NetAdapter | Where-Object {{ {ADAPTER_FILTER} }})\n\
         $rows = @()\n\
         foreach ($a in $adapters) {{\n\
             $ifaces = @(Get-NetIPInterface -InterfaceIndex $a.ifIndex)\n\
             foreach ($i in $ifaces) {{\n\
                 $rows += [PSCustomObject]@{{\n\
                     index = [int]$a.ifIndex\n\
                     alias = [string]$a.Name\n\
                     family = [string]$i.AddressFamily\n\
                     ignore = [string]$i.IgnoreDefaultRoutes\n\
                     router_discovery = [string]$i.RouterDiscovery\n\
                     metric = [int]$i.InterfaceMetric\n\
                     defaults = @(Get-NetRoute -InterfaceIndex $a.ifIndex -AddressFamily $i.AddressFamily | Where-Object {{ $_.DestinationPrefix -in '0.0.0.0/0','::/0' }}).Count\n\
                     state = [string]$i.ConnectionState\n\
                 }}\n\
             }}\n\
         }}\n\
         ConvertTo-Json -InputObject $rows -Compress"
    )
}

pub fn apply_script(protect: bool) -> String {
    let mode = if protect { "Enabled" } else { "Disabled" };
    format!(
        "$ErrorActionPreference = 'SilentlyContinue'\n\
         $mode = '{mode}'\n\
         $adapters = @(Get-NetAdapter | Where-Object {{ {ADAPTER_FILTER} }})\n\
         foreach ($a in $adapters) {{\n\
             $idx = [int]$a.ifIndex\n\
             if ($mode -eq 'Enabled') {{\n\
                 Set-NetIPInterface -InterfaceIndex $idx -AddressFamily IPv4 -IgnoreDefaultRoutes Enabled -RouterDiscovery Disabled -AutomaticMetric Disabled -InterfaceMetric 9999\n\
                 Set-NetIPInterface -InterfaceIndex $idx -AddressFamily IPv6 -IgnoreDefaultRoutes Enabled -RouterDiscovery Disabled -AutomaticMetric Disabled -InterfaceMetric 9999\n\
                 Remove-NetRoute -InterfaceIndex $idx -DestinationPrefix '0.0.0.0/0' -Confirm:$false\n\
                 Remove-NetRoute -InterfaceIndex $idx -DestinationPrefix '::/0' -Confirm:$false\n\
             }} else {{\n\
                 Set-NetIPInterface -InterfaceIndex $idx -AddressFamily IPv4 -IgnoreDefaultRoutes Disabled -RouterDiscovery ControlledByDHCP -AutomaticMetric Enabled\n\
                 Set-NetIPInterface -InterfaceIndex $idx -AddressFamily IPv6 -IgnoreDefaultRoutes Disabled -RouterDiscovery Enabled -AutomaticMetric Enabled\n\
                 if ($a.Status -eq 'Up') {{\n\
                     & ipconfig.exe /renew $a.Name | Out-Null\n\
                 }}\n\
             }}\n\
         }}"
    )
}

#[cfg(windows)]
pub fn is_admin() -> bool {
    unsafe { windows_sys::Win32::UI::Shell::IsUserAnAdmin() != 0 }
}

#[cfg(not(windows))]
pub fn is_admin() -> bool {
    false
}

pub fn run_powershell(script: &str) -> Result<String> {
    let mut cmd = Command::new("powershell.exe");
    cmd.args([
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        script,
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let output = cmd.output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        if stderr.is_empty() {
            bail!("powershell exited with status {}", output.status);
        }
        bail!("{stderr}");
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

#[cfg(windows)]
pub fn run_elevated_file(script_path: &Path, timeout_ms: u32) -> bool {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, WaitForSingleObject};
    use windows_sys::Win32::UI::Shell::{
        ShellExecuteExW, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_HIDE;

    fn wide(s: &str) -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(Some(0)).collect()
    }

    let verb = wide("runas");
    let file = wide("powershell.exe");
    let params = wide(&format!(
        "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"{}\"",
        script_path.display()
    ));

    let mut info: SHELLEXECUTEINFOW = unsafe { std::mem::zeroed() };
    info.cbSize = std::mem::size_of::<SHELLEXECUTEINFOW>() as u32;
    info.fMask = SEE_MASK_NOCLOSEPROCESS;
    info.lpVerb = verb.as_ptr();
    info.lpFile = file.as_ptr();
    info.lpParameters = params.as_ptr();
    info.nShow = SW_HIDE;

    let ok = unsafe { ShellExecuteExW(&mut info) };
    if ok == 0 {
        return false;
    }
    let handle = info.hProcess;
    if handle.is_null() {
        return true;
    }
    unsafe {
        WaitForSingleObject(handle, timeout_ms);
        let mut code: u32 = 1;
        GetExitCodeProcess(handle, &mut code);
        CloseHandle(handle);
        code == 0
    }
}

#[cfg(not(windows))]
pub fn run_elevated_file(_script_path: &Path, _timeout_ms: u32) -> bool {
    false
}

fn row_protected(row: &Value) -> bool {
    let ignore = row
        .get("ignore")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let rd = row
        .get("router_discovery")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let metric = row.get("metric").and_then(Value::as_i64).unwrap_or(0);
    let defaults = row.get("defaults").and_then(Value::as_i64).unwrap_or(1);
    ignore == "enabled" && metric == 9999 && defaults == 0 && rd == "disabled"
}

pub fn parse_status(raw_json: &str) -> Result<PanStatus> {
    let trimmed = raw_json.trim();
    if trimmed.is_empty() {
        return Ok(PanStatus::default());
    }
    let data: Value = serde_json::from_str(trimmed)?;
    let rows: Vec<&Value> = match &data {
        Value::Object(_) => vec![&data],
        Value::Array(arr) => arr.iter().collect(),
        _ => Vec::new(),
    };
    if rows.is_empty() {
        return Ok(PanStatus::default());
    }
    let indexes: HashSet<i64> = rows
        .iter()
        .filter_map(|r| r.get("index").and_then(Value::as_i64))
        .collect();
    let protected = rows.iter().all(|r| row_protected(r));
    let connected = rows.iter().any(|r| {
        r.get("state")
            .and_then(Value::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("connected"))
    });
    let any_ignore = rows.iter().any(|r| {
        r.get("ignore")
            .and_then(Value::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("enabled"))
    });
    Ok(PanStatus {
        available: true,
        protected,
        connected,
        count: indexes.len(),
        partial: !protected && any_ignore,
    })
}

pub fn status() -> PanStatus {
    status_with(run_powershell)
}

pub fn status_with<F>(runner: F) -> PanStatus
where
    F: Fn(&str) -> Result<String>,
{
    match runner(&query_script()).and_then(|raw| parse_status(&raw)) {
        Ok(st) => st,
        Err(_) => PanStatus::default(),
    }
}

pub fn set_protected(on: bool) -> (bool, PanStatus) {
    set_protected_with(
        on,
        run_powershell,
        |p| run_elevated_file(p, 20_000),
        is_admin,
    )
}

pub fn set_protected_with<R, E, A>(
    on: bool,
    runner: R,
    elevated_runner: E,
    admin_check: A,
) -> (bool, PanStatus)
where
    R: Fn(&str) -> Result<String>,
    E: Fn(&Path) -> bool,
    A: Fn() -> bool,
{
    let current = status_with(&runner);
    if !current.available {
        return (false, current);
    }
    if current.protected == on && !current.partial {
        return (true, current);
    }
    let script = apply_script(on);
    if admin_check() {
        if runner(&script).is_err() {
            return (false, status_with(&runner));
        }
    } else {
        use std::io::Write;
        let Ok(rand_bytes) = crate::crypto::random_bytes::<8>() else {
            return (false, status_with(&runner));
        };
        let mut suffix = String::with_capacity(16);
        for b in rand_bytes {
            use std::fmt::Write as _;
            let _ = write!(&mut suffix, "{b:02x}");
        }
        let tmp = std::env::temp_dir().join(format!("wife-bt-pan-{suffix}.ps1"));
        let mut bom_script = Vec::with_capacity(3 + script.len());
        bom_script.extend_from_slice(&[0xef, 0xbb, 0xbf]);
        bom_script.extend_from_slice(script.as_bytes());
        let write_ok = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .and_then(|mut f| f.write_all(&bom_script))
            .is_ok();
        let ran = write_ok && elevated_runner(&tmp);
        let _ = std::fs::remove_file(&tmp);
        if !ran {
            return (false, status_with(&runner));
        }
    }
    let updated = status_with(&runner);
    let ok = updated.available && updated.protected == on && !updated.partial;
    (ok, updated)
}

pub fn sync_preference(wanted: Option<bool>) -> PanStatus {
    let current = status();
    let Some(target) = wanted else {
        return current;
    };
    if !current.available || (current.protected == target && !current.partial) || !is_admin() {
        return current;
    }
    set_protected(target).1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_protected_and_partial_pan_status() {
        let ok_json = r#"[{"index":7,"ignore":"Enabled","router_discovery":"Disabled","metric":9999,"defaults":0,"state":"Connected"}]"#;
        let st = parse_status(ok_json).unwrap();
        assert!(st.available && st.protected && st.connected && !st.partial);
        assert_eq!(st.count, 1);

        let partial_json = r#"[
            {"index":7,"ignore":"Enabled","router_discovery":"Disabled","metric":9999,"defaults":0,"state":"Connected"},
            {"index":7,"ignore":"Disabled","router_discovery":"Enabled","metric":25,"defaults":1,"state":"Connected"}
        ]"#;
        let st2 = parse_status(partial_json).unwrap();
        assert!(st2.available && !st2.protected && st2.partial);
    }

    #[test]
    fn set_protected_uses_runner_when_admin() {
        let state = std::cell::Cell::new(false);
        let (ok, st) = set_protected_with(
            true,
            |script| {
                if script.contains("Set-NetIPInterface") {
                    state.set(true);
                    Ok(String::new())
                } else if state.get() {
                    Ok(r#"{"index":4,"ignore":"Enabled","router_discovery":"Disabled","metric":9999,"defaults":0,"state":"Connected"}"#.to_owned())
                } else {
                    Ok(r#"{"index":4,"ignore":"Disabled","router_discovery":"Enabled","metric":10,"defaults":1,"state":"Connected"}"#.to_owned())
                }
            },
            |_| unreachable!("elevated runner not needed when admin"),
            || true,
        );
        assert!(ok);
        assert!(st.protected);
    }
}
