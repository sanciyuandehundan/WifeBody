//! VRAM attribution sampling: computes how much VRAM Wife itself (main process plus all managed child processes) uses,
//! and enumerates live discrete-GPU VRAM usage per executable plus all running process paths using pure Win32/DXGI/CUDA/PDH APIs.
//!
//! Under Windows WDDM, `nvidia-smi --query-compute-apps` / NVML report `N/A` for per-process VRAM.
//! The only reliable per-process source is the performance counter `GPU Process Memory(pid_*)\Dedicated Usage` (same source as Task Manager).
//! Auto-tiering uses "total used - Wife self" to compute external usage so Wife's own footprint never triggers a tier switch.

use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Core Windows shell, compositor, and IME executables excluded from user-selectable iGPU offload candidates.
pub const EXCLUDED_SYSTEM_EXES: &[&str] = &[
    "dwm.exe",
    "csrss.exe",
    "explorer.exe",
    "textinputhost.exe",
    "shellexperiencehost.exe",
    "startmenuexperiencehost.exe",
    "searchhost.exe",
    "lockapp.exe",
];

/// Additional core Windows system/service executables that MUST NEVER be terminated by user action.
pub const PROTECTED_TERMINATE_EXES: &[&str] = &[
    "smss.exe",
    "wininit.exe",
    "winlogon.exe",
    "services.exe",
    "lsass.exe",
    "svchost.exe",
    "sihost.exe",
    "fontdrvhost.exe",
    "taskhostw.exe",
    "ctfmon.exe",
    "conhost.exe",
    "runtimebroker.exe",
    "audiodg.exe",
    "system",
    "registry",
    "memory compression",
];

/// One row of per-process dedicated VRAM usage (bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcMem {
    pub pid: u32,
    pub luid: String,
    pub bytes: u64,
}

/// Result of a single PDH sample.
#[derive(Debug, Clone, Default)]
pub struct GpuMemRows {
    pub processes: Vec<ProcMem>,
    /// `(adapter luid, adapter dedicated VRAM used bytes)`
    pub adapters: Vec<(String, u64)>,
}

/// DXGI adapter metadata used to distinguish discrete GPUs from integrated or software adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxgiAdapterInfo {
    pub luid: String,
    pub vendor_id: u32,
    pub dedicated_video_memory: u64,
    pub is_software: bool,
}

/// Aggregated discrete-GPU VRAM footprint for one executable image path (summing multi-process workers).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DgpuProcessUsage {
    pub name: String,
    pub path: String,
    pub dgpu_bytes: u64,
    pub dgpu_mib: u64,
}

/// Live OS snapshot of discrete-GPU VRAM consumers and all currently running process executable paths.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LiveGpuProcessSnapshot {
    /// Live executables currently holding discrete-GPU VRAM (`dgpu_bytes > 0`), sorted by `dgpu_bytes` descending.
    pub dgpu_processes: Vec<DgpuProcessUsage>,
    /// Normalized lowercase full executable paths for all currently running OS processes.
    pub running_exe_paths: HashSet<String>,
}

/// Removes extended-length Win32 prefixes (`\\?\` / `\\?\UNC\`) while keeping readable casing.
pub fn clean_exe_path(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(unc) = trimmed.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else if let Some(rest) = trimmed.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Normalizes an executable path for case-insensitive matching and aggregation.
pub fn normalize_exe_path(raw: &str) -> String {
    clean_exe_path(raw).replace('/', r"\").to_ascii_lowercase()
}

/// Extracts the file name (including `.exe`) from a Windows or POSIX path.
pub fn exe_file_name(path: &str) -> String {
    let cleaned = clean_exe_path(path);
    cleaned
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or("")
        .to_string()
}

/// Returns `true` when `path` should never be offered as an iGPU offload candidate
/// (non-`.exe`, Wife's own executable, or core Windows shell/DWM/IME processes).
pub fn is_excluded_igpu_candidate(path: &str, self_exe: Option<&Path>) -> bool {
    let norm = normalize_exe_path(path);
    if !norm.ends_with(".exe") {
        return true;
    }
    if let Some(own) = self_exe {
        if norm == normalize_exe_path(&own.to_string_lossy()) {
            return true;
        }
    }
    let name = exe_file_name(&norm);
    EXCLUDED_SYSTEM_EXES
        .iter()
        .any(|excluded| name.eq_ignore_ascii_case(excluded))
}

/// Returns `true` when `path` is Wife's own executable, non-`.exe`, or a Windows system-protected
/// process that must never be terminated from the UI resource manager.
pub fn is_protected_terminate_target(path: &str, self_exe: Option<&Path>) -> bool {
    if is_excluded_igpu_candidate(path, self_exe) {
        return true;
    }
    let norm = normalize_exe_path(path);
    let name = exe_file_name(&norm);
    if PROTECTED_TERMINATE_EXES
        .iter()
        .any(|protected| name.eq_ignore_ascii_case(protected))
    {
        return true;
    }
    norm.contains(r"\windows\system32\") || norm.contains(r"\windows\syswow64\")
}

/// Pure guard validating whether a specific `(pid, path)` is safe to terminate on explicit user request.
pub fn validate_terminable_pid(
    pid: u32,
    path: &str,
    own_pids: &[u32],
    self_exe: Option<&Path>,
) -> anyhow::Result<()> {
    if pid <= 4 {
        anyhow::bail!("refusing to terminate protected system PID {pid}");
    }
    if own_pids.contains(&pid) {
        anyhow::bail!("refusing to terminate Wife's own process tree PID {pid}");
    }
    if is_protected_terminate_target(path, self_exe) {
        anyhow::bail!("refusing to terminate protected or own executable: {path}");
    }
    Ok(())
}

/// Detects the largest discrete GPU's dedicated VRAM in MiB via native DXGI + CUDA APIs.
#[cfg(windows)]
pub fn detect_dgpu_vram_mib() -> Option<u64> {
    let cuda_luids = all_cuda_adapter_luids();
    let adapters = imp::enumerate_dxgi_adapters();
    let dgpu_luids = select_dgpu_luids(&adapters, &cuda_luids);
    let max_bytes = adapters
        .iter()
        .filter(|a| dgpu_luids.iter().any(|l| l.eq_ignore_ascii_case(&a.luid)))
        .map(|a| a.dedicated_video_memory)
        .max()
        .or_else(|| {
            adapters
                .iter()
                .filter(|a| !a.is_software && a.vendor_id != 0x1414)
                .map(|a| a.dedicated_video_memory)
                .max()
        })?;
    (max_bytes > 0).then_some(max_bytes >> 20)
}

#[cfg(not(windows))]
pub fn detect_dgpu_vram_mib() -> Option<u64> {
    None
}

/// Detects host total physical RAM in MiB via Win32 `GlobalMemoryStatusEx`.
#[cfg(windows)]
pub fn detect_system_ram_mib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 && status.ullTotalPhys > 0 {
        Some(status.ullTotalPhys >> 20)
    } else {
        None
    }
}

#[cfg(not(windows))]
pub fn detect_system_ram_mib() -> Option<u64> {
    None
}

/// Explicitly terminates all running processes matching `target_path` on user request,
/// strictly refusing Wife's own PID tree and all Windows system-protected executables.
#[cfg(windows)]
pub fn terminate_external_vram_process(
    target_path: &str,
    self_exe: Option<&Path>,
) -> anyhow::Result<usize> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Threading::{OpenProcess, TerminateProcess, PROCESS_TERMINATE};

    if is_protected_terminate_target(target_path, self_exe) {
        anyhow::bail!("refusing to terminate protected or own executable: {target_path}");
    }
    let want_norm = normalize_exe_path(target_path);
    let table = imp::process_table().unwrap_or_default();
    let own_pids = descendants(std::process::id(), &table);
    let running = imp::running_process_paths();

    let mut matched_pids: Vec<u32> = running
        .into_iter()
        .filter_map(|(pid, img_path)| {
            if normalize_exe_path(&img_path) == want_norm {
                Some((pid, img_path))
            } else {
                None
            }
        })
        .filter_map(|(pid, img_path)| {
            validate_terminable_pid(pid, &img_path, &own_pids, self_exe)
                .ok()
                .map(|()| pid)
        })
        .collect();
    matched_pids.sort_unstable();
    matched_pids.dedup();

    let mut terminated = 0usize;
    for pid in matched_pids {
        unsafe {
            let handle = OpenProcess(PROCESS_TERMINATE, 0, pid);
            if handle.is_null() || handle == INVALID_HANDLE_VALUE {
                continue;
            }
            let ok = TerminateProcess(handle, 1) != 0;
            CloseHandle(handle);
            if ok {
                terminated += 1;
            }
        }
    }
    Ok(terminated)
}

#[cfg(not(windows))]
pub fn terminate_external_vram_process(
    target_path: &str,
    self_exe: Option<&Path>,
) -> anyhow::Result<usize> {
    if is_protected_terminate_target(target_path, self_exe) {
        anyhow::bail!("refusing to terminate protected or own executable: {target_path}");
    }
    Ok(0)
}

/// Selects discrete-GPU adapter LUIDs from DXGI adapter info and optional CUDA device LUIDs.
pub fn select_dgpu_luids(adapters: &[DxgiAdapterInfo], cuda_luids: &[String]) -> Vec<String> {
    const MIB: u64 = 1024 * 1024;
    const MICROSOFT_VENDOR_ID: u32 = 0x1414;

    let mut out: Vec<String> = Vec::new();
    let mut push_unique = |luid: &str| {
        let low = luid.to_ascii_lowercase();
        if !low.is_empty() && !out.iter().any(|existing| existing == &low) {
            out.push(low);
        }
    };

    let hw: Vec<&DxgiAdapterInfo> = adapters
        .iter()
        .filter(|a| !a.is_software && a.vendor_id != MICROSOFT_VENDOR_ID)
        .collect();

    if hw.is_empty() {
        for luid in cuda_luids {
            push_unique(luid);
        }
        return out;
    }

    let is_cuda = |luid: &str| cuda_luids.iter().any(|c| c.eq_ignore_ascii_case(luid));

    if hw.len() == 1 {
        let only = hw[0];
        if is_cuda(&only.luid) || only.dedicated_video_memory >= 2048 * MIB {
            push_unique(&only.luid);
        }
        return out;
    }

    let min_vram = hw
        .iter()
        .map(|a| a.dedicated_video_memory)
        .min()
        .unwrap_or(0);
    let max_vram = hw
        .iter()
        .map(|a| a.dedicated_video_memory)
        .max()
        .unwrap_or(0);

    for adapter in &hw {
        if is_cuda(&adapter.luid) {
            push_unique(&adapter.luid);
        } else if adapter.dedicated_video_memory >= 1024 * MIB {
            if max_vram > min_vram {
                if adapter.dedicated_video_memory > min_vram {
                    push_unique(&adapter.luid);
                }
            } else if min_vram >= 4096 * MIB {
                push_unique(&adapter.luid);
            }
        }
    }

    out
}

/// Aggregates PDH per-process dedicated VRAM rows on discrete-GPU LUIDs by normalized `.exe` path,
/// summing multi-process worker footprints (e.g. Chromium/Electron) and sorting by VRAM descending.
pub fn aggregate_live_gpu_processes(
    rows: &GpuMemRows,
    dgpu_luids: &[String],
    pid_paths: &HashMap<u32, String>,
) -> LiveGpuProcessSnapshot {
    let mut running_exe_paths: HashSet<String> = HashSet::with_capacity(pid_paths.len());
    for path in pid_paths.values() {
        let norm = normalize_exe_path(path);
        if !norm.is_empty() {
            running_exe_paths.insert(norm);
        }
    }

    let mut totals: HashMap<String, (String, u64)> = HashMap::new();
    for proc_row in &rows.processes {
        if proc_row.bytes == 0 {
            continue;
        }
        if !dgpu_luids
            .iter()
            .any(|luid| luid.eq_ignore_ascii_case(&proc_row.luid))
        {
            continue;
        }
        let Some(raw_path) = pid_paths.get(&proc_row.pid) else {
            continue;
        };
        let clean = clean_exe_path(raw_path);
        let norm = normalize_exe_path(&clean);
        if norm.is_empty() {
            continue;
        }
        running_exe_paths.insert(norm.clone());
        let entry = totals.entry(norm).or_insert_with(|| (clean, 0));
        entry.1 = entry.1.saturating_add(proc_row.bytes);
    }

    let mut dgpu_processes: Vec<DgpuProcessUsage> = totals
        .into_values()
        .filter(|(_, bytes)| *bytes > 0)
        .map(|(path, dgpu_bytes)| DgpuProcessUsage {
            name: exe_file_name(&path),
            path,
            dgpu_bytes,
            dgpu_mib: dgpu_bytes >> 20,
        })
        .collect();

    dgpu_processes.sort_by(|a, b| {
        b.dgpu_bytes
            .cmp(&a.dgpu_bytes)
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
            .then_with(|| a.path.cmp(&b.path))
    });

    LiveGpuProcessSnapshot {
        dgpu_processes,
        running_exe_paths,
    }
}

/// Samples all live running process executable paths and per-executable discrete-GPU VRAM usage
/// using native Win32/DXGI/CUDA/PDH APIs with zero shell subprocesses.
#[cfg(windows)]
pub fn sample_live_gpu_processes() -> LiveGpuProcessSnapshot {
    let mut pid_paths = imp::running_process_paths();
    let Some(rows) = imp::query_rows() else {
        let running_exe_paths = pid_paths
            .values()
            .map(|p| normalize_exe_path(p))
            .filter(|p| !p.is_empty())
            .collect();
        return LiveGpuProcessSnapshot {
            dgpu_processes: Vec::new(),
            running_exe_paths,
        };
    };

    let cuda_luids = all_cuda_adapter_luids();
    let dxgi_adapters = imp::enumerate_dxgi_adapters();
    let dgpu_luids = select_dgpu_luids(&dxgi_adapters, &cuda_luids);

    for proc_row in &rows.processes {
        if proc_row.bytes > 0
            && dgpu_luids
                .iter()
                .any(|luid| luid.eq_ignore_ascii_case(&proc_row.luid))
            && !pid_paths.contains_key(&proc_row.pid)
        {
            if let Some(path) = imp::query_process_image_path(proc_row.pid) {
                pid_paths.insert(proc_row.pid, path);
            }
        }
    }

    aggregate_live_gpu_processes(&rows, &dgpu_luids, &pid_paths)
}

#[cfg(not(windows))]
pub fn sample_live_gpu_processes() -> LiveGpuProcessSnapshot {
    LiveGpuProcessSnapshot::default()
}

/// Parse process instance name `pid_1234_luid_0x00000000_0x01b0fd55_phys_0`.
pub fn parse_process_instance(name: &str) -> Option<(u32, String)> {
    let rest = name.strip_prefix("pid_")?;
    let (pid, rest) = rest.split_once("_luid_")?;
    let luid = rest.split("_phys_").next()?;
    Some((pid.parse().ok()?, luid.to_ascii_lowercase()))
}

/// Parse adapter instance name `luid_0x00000000_0x01b0fd55_phys_0`.
pub fn parse_adapter_instance(name: &str) -> Option<String> {
    let rest = name.strip_prefix("luid_")?;
    Some(rest.split("_phys_").next()?.to_ascii_lowercase())
}

/// Compute `root` and all of its descendants from `(pid, ppid)` rows.
pub fn descendants(root: u32, procs: &[(u32, u32)]) -> Vec<u32> {
    let mut out = vec![root];
    let mut i = 0;
    while i < out.len() {
        let parent = out[i];
        for &(pid, ppid) in procs {
            if ppid == parent && pid != parent && !out.contains(&pid) {
                out.push(pid);
            }
        }
        i += 1;
    }
    out
}

/// Use only the Windows adapter matching the NVML UUID; missing rows must not be treated as zero.
pub fn own_vram_mib(rows: &GpuMemRows, pids: &[u32], luid: &str, used: u64) -> Option<u64> {
    if !rows.adapters.iter().any(|(l, _)| l == luid) { return None; }
    let mut matches = rows.processes.iter().filter(|p| p.luid == luid && pids.contains(&p.pid));
    let bytes = matches.next()?.bytes + matches.map(|p| p.bytes).sum::<u64>();
    Some((bytes >> 20).min(used))
}

#[cfg(windows)]
pub fn wife_own_vram_mib(used: u64, luid: &str) -> Option<u64> {
    let rows = imp::query_rows()?;
    let pids = descendants(std::process::id(), &imp::process_table()?);
    own_vram_mib(&rows, &pids, luid, used)
}

#[cfg(windows)]
fn all_cuda_adapter_luids() -> Vec<String> {
    use libloading::{Library, Symbol};
    let mut out = Vec::new();
    unsafe {
        let Ok(lib) = Library::new("nvcuda.dll") else {
            return out;
        };
        let Ok(init): Result<Symbol<unsafe extern "system" fn(u32) -> i32>, _> = lib.get(b"cuInit")
        else {
            return out;
        };
        let Ok(count): Result<Symbol<unsafe extern "system" fn(*mut i32) -> i32>, _> =
            lib.get(b"cuDeviceGetCount")
        else {
            return out;
        };
        let Ok(get): Result<Symbol<unsafe extern "system" fn(*mut i32, i32) -> i32>, _> =
            lib.get(b"cuDeviceGet")
        else {
            return out;
        };
        let Ok(luid): Result<Symbol<unsafe extern "system" fn(*mut u8, *mut u32, i32) -> i32>, _> =
            lib.get(b"cuDeviceGetLuid")
        else {
            return out;
        };
        let mut n = 0;
        if init(0) != 0 || count(&mut n) != 0 {
            return out;
        }
        for i in 0..n {
            let mut dev = 0;
            if get(&mut dev, i) != 0 {
                continue;
            }
            let mut parts = [0u32; 2];
            let mut mask = 0;
            if luid(parts.as_mut_ptr().cast(), &mut mask, dev) == 0 && mask != 0 {
                let formatted = format!("0x{:08x}_0x{:08x}", parts[1], parts[0]);
                if !out.contains(&formatted) {
                    out.push(formatted);
                }
            }
        }
    }
    out
}

#[cfg(windows)]
pub fn adapter_luid(uuid: &str) -> Option<String> {
    use libloading::{Library, Symbol};
    unsafe {
        let lib = Library::new("nvcuda.dll").ok()?;
        let init: Symbol<unsafe extern "system" fn(u32) -> i32> = lib.get(b"cuInit").ok()?;
        let count: Symbol<unsafe extern "system" fn(*mut i32) -> i32> = lib.get(b"cuDeviceGetCount").ok()?;
        let get: Symbol<unsafe extern "system" fn(*mut i32,i32) -> i32> = lib.get(b"cuDeviceGet").ok()?;
        let id: Symbol<unsafe extern "system" fn(*mut u8,i32) -> i32> = lib.get(b"cuDeviceGetUuid").ok()?;
        let luid: Symbol<unsafe extern "system" fn(*mut u8,*mut u32,i32) -> i32> = lib.get(b"cuDeviceGetLuid").ok()?;
        let mut n = 0;
        if init(0) != 0 || count(&mut n) != 0 { return None; }
        let want = uuid.strip_prefix("GPU-")?.replace('-', "");
        for i in 0..n {
            let mut dev = 0;
            let mut bytes = [0u8;16];
            if get(&mut dev, i) != 0 || id(bytes.as_mut_ptr(), dev) != 0 { continue; }
            if !format!("{:032x}", u128::from_be_bytes(bytes)).eq_ignore_ascii_case(&want) { continue; }
            let mut parts = [0u32;2];
            let mut mask = 0;
            if luid(parts.as_mut_ptr().cast(), &mut mask, dev) == 0 && mask != 0 {
                return Some(format!("0x{:08x}_0x{:08x}", parts[1], parts[0]));
            }
        }
        None
    }
}

#[cfg(windows)]
mod imp {
    use super::{
        clean_exe_path, parse_adapter_instance, parse_process_instance, DxgiAdapterInfo,
        GpuMemRows, ProcMem,
    };
    use libloading::{Library, Symbol};
    use std::collections::HashMap;
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
        TH32CS_SNAPPROCESS,
    };
    use windows_sys::Win32::System::Performance::{
        PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterArrayW,
        PdhOpenQueryW, PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_LARGE, PDH_MORE_DATA,
    };
    use windows_sys::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;

    #[repr(C)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const IID_IDXGIFACTORY1: Guid = Guid {
        data1: 0x770a_ae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };

    #[repr(C)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: Luid,
        flags: u32,
    }

    pub fn enumerate_dxgi_adapters() -> Vec<DxgiAdapterInfo> {
        let mut out = Vec::new();
        unsafe {
            let Ok(lib) = Library::new("dxgi.dll") else {
                return out;
            };
            let Ok(create_factory): Result<
                Symbol<unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32>,
                _,
            > = lib.get(b"CreateDXGIFactory1")
            else {
                return out;
            };

            let mut factory: *mut c_void = std::ptr::null_mut();
            if create_factory(&IID_IDXGIFACTORY1, &mut factory) < 0 || factory.is_null() {
                return out;
            }

            let factory_vtbl = *(factory as *const *const *const c_void);
            let enum_adapters1: unsafe extern "system" fn(
                *mut c_void,
                u32,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute(*factory_vtbl.add(12));
            let release_factory: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*factory_vtbl.add(2));

            let mut index = 0u32;
            loop {
                let mut adapter: *mut c_void = std::ptr::null_mut();
                let hr = enum_adapters1(factory, index, &mut adapter);
                if hr < 0 || adapter.is_null() {
                    break;
                }
                let adapter_vtbl = *(adapter as *const *const *const c_void);
                let get_desc1: unsafe extern "system" fn(
                    *mut c_void,
                    *mut DxgiAdapterDesc1,
                ) -> i32 = std::mem::transmute(*adapter_vtbl.add(10));
                let release_adapter: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(*adapter_vtbl.add(2));

                let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
                if get_desc1(adapter, &mut desc) >= 0 {
                    let luid = format!(
                        "0x{:08x}_0x{:08x}",
                        desc.adapter_luid.high_part as u32, desc.adapter_luid.low_part
                    );
                    out.push(DxgiAdapterInfo {
                        luid,
                        vendor_id: desc.vendor_id,
                        dedicated_video_memory: desc.dedicated_video_memory as u64,
                        is_software: (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0,
                    });
                }
                release_adapter(adapter);
                index = index.saturating_add(1);
            }

            release_factory(factory);
        }
        out
    }

    pub fn query_process_image_path(pid: u32) -> Option<String> {
        if pid <= 4 {
            return None;
        }
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if handle.is_null() || handle == INVALID_HANDLE_VALUE {
                return None;
            }
            let mut buf = vec![0u16; 1024];
            let mut len = buf.len() as u32;
            let mut ok = QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len);
            if ok == 0 && GetLastError() == ERROR_INSUFFICIENT_BUFFER {
                buf.resize(4096, 0);
                len = buf.len() as u32;
                ok = QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len);
            }
            CloseHandle(handle);
            if ok == 0 || len == 0 {
                return None;
            }
            let raw = String::from_utf16_lossy(&buf[..len as usize]);
            let cleaned = clean_exe_path(&raw);
            (!cleaned.is_empty()).then_some(cleaned)
        }
    }

    pub fn running_process_paths() -> HashMap<u32, String> {
        let mut map = HashMap::new();
        let Some(table) = process_table() else {
            return map;
        };
        for (pid, _) in table {
            if let Some(path) = query_process_image_path(pid) {
                map.insert(pid, path);
            }
        }
        map
    }

    pub fn process_table() -> Option<Vec<(u32, u32)>> {
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap == INVALID_HANDLE_VALUE {
                return None;
            }
            let mut entry: PROCESSENTRY32W = std::mem::zeroed();
            entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
            let mut out = Vec::new();
            let mut ok = Process32FirstW(snap, &mut entry);
            while ok != 0 {
                out.push((entry.th32ProcessID, entry.th32ParentProcessID));
                ok = Process32NextW(snap, &mut entry);
            }
            CloseHandle(snap);
            (!out.is_empty()).then_some(out)
        }
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    unsafe fn read_counter(query: isize, path: &str) -> Option<Vec<(String, u64)>> {
        let mut counter = 0isize;
        if PdhAddEnglishCounterW(query, wide(path).as_ptr(), 0, &mut counter) != 0 {
            return None;
        }
        if PdhCollectQueryData(query) != 0 {
            return None;
        }
        let (mut size, mut count) = (0u32, 0u32);
        let status =
            PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut size, &mut count, std::ptr::null_mut());
        if status != PDH_MORE_DATA || size == 0 {
            return None;
        }
        // u64-aligned buffer; name pointers point inside this buffer.
        let mut buf = vec![0u64; (size as usize).div_ceil(8)];
        let items = buf.as_mut_ptr() as *mut PDH_FMT_COUNTERVALUE_ITEM_W;
        if PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut size, &mut count, items) != 0 {
            return None;
        }
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let item = &*items.add(i);
            if item.szName.is_null() || !matches!(item.FmtValue.CStatus, 0 | 1) {
                continue;
            }
            let mut len = 0usize;
            while *item.szName.add(len) != 0 {
                len += 1;
            }
            let name = String::from_utf16_lossy(std::slice::from_raw_parts(item.szName, len));
            out.push((name, item.FmtValue.Anonymous.largeValue.max(0) as u64));
        }
        Some(out)
    }

    pub fn query_rows() -> Option<GpuMemRows> {
        unsafe {
            let mut query = 0isize;
            if PdhOpenQueryW(std::ptr::null(), 0, &mut query) != 0 {
                return None;
            }
            let procs = read_counter(query, r"\GPU Process Memory(*)\Dedicated Usage");
            let adapters = read_counter(query, r"\GPU Adapter Memory(*)\Dedicated Usage");
            PdhCloseQuery(query);
            let processes = procs?
                .into_iter()
                .filter_map(|(name, bytes)| {
                    let (pid, luid) = parse_process_instance(&name)?;
                    Some(ProcMem { pid, luid, bytes })
                })
                .collect();
            let adapters = adapters
                .unwrap_or_default()
                .into_iter()
                .filter_map(|(name, bytes)| Some((parse_adapter_instance(&name)?, bytes)))
                .collect();
            Some(GpuMemRows { processes, adapters })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pdh_instances_and_walks_process_tree() {
        assert_eq!(
            parse_process_instance("pid_32100_luid_0x00000000_0x01B0FD55_phys_0"),
            Some((32100, "0x00000000_0x01b0fd55".to_string()))
        );
        assert_eq!(parse_process_instance("luid_0x0_0x1_phys_0"), None);
        assert_eq!(parse_adapter_instance("luid_0x00000000_0x01b0fd55_phys_0"), Some("0x00000000_0x01b0fd55".into()));
        // Root 10 -> llama-server 11 -> grandchild 12; unrelated process 20 and its child 21 are outside the tree.
        let table = [(10, 1), (11, 10), (12, 11), (20, 1), (21, 20)];
        let mut tree = descendants(10, &table);
        tree.sort_unstable();
        assert_eq!(tree, vec![10, 11, 12]);
    }

    #[test]
    fn own_vram_uses_only_tree_pids_on_the_matching_adapter() {
        const MIB: u64 = 1024 * 1024;
        let luid = |s: &str| s.to_string();
        let rows = GpuMemRows {
            processes: vec![
                ProcMem { pid: 11, luid: luid("dgpu"), bytes: 9000 * MIB },
                ProcMem { pid: 12, luid: luid("dgpu"), bytes: 2000 * MIB },
                ProcMem { pid: 12, luid: luid("igpu"), bytes: 300 * MIB },
                ProcMem { pid: 99, luid: luid("dgpu"), bytes: 6000 * MIB },
            ],
            adapters: vec![(luid("igpu"), 400 * MIB), (luid("dgpu"), 17_100 * MIB)],
        };
        // NVML total 17100 MiB: Wife tree on dGPU 11000 MiB, external 6100 MiB; iGPU usage excluded.
        assert_eq!(own_vram_mib(&rows, &[11, 12], "dgpu", 17_100), Some(11_000));
        // Never exceeds total usage.
        assert_eq!(own_vram_mib(&rows, &[11, 12, 99], "dgpu", 10_000), Some(10_000));
        // Cannot infer when adapter row is missing.
        let no_adapter = GpuMemRows { adapters: vec![], ..rows };
        assert_eq!(own_vram_mib(&no_adapter, &[12], "dgpu", 17_100), None);
    }

    #[test]
    fn aggregates_multiprocess_dgpu_vram_by_normalized_exe_and_tracks_running_paths() {
        const MIB: u64 = 1024 * 1024;
        let rows = GpuMemRows {
            processes: vec![
                ProcMem { pid: 101, luid: "0x00000000_0x0000aaaa".into(), bytes: 250 * MIB },
                ProcMem { pid: 102, luid: "0x00000000_0x0000aaaa".into(), bytes: 162 * MIB },
                ProcMem { pid: 103, luid: "0x00000000_0x0000bbbb".into(), bytes: 500 * MIB }, // iGPU only
                ProcMem { pid: 201, luid: "0x00000000_0x0000aaaa".into(), bytes: 180 * MIB },
                ProcMem { pid: 202, luid: "0x00000000_0x0000aaaa".into(), bytes: 0 }, // zero dGPU bytes
            ],
            adapters: vec![],
        };
        let mut pid_paths = HashMap::new();
        pid_paths.insert(101, r"C:\Program Files\Google\Chrome\Application\chrome.exe".into());
        pid_paths.insert(102, r"\\?\c:\Program Files\Google\Chrome\Application\CHROME.EXE".into());
        pid_paths.insert(103, r"C:\Program Files\Mozilla Firefox\firefox.exe".into());
        pid_paths.insert(201, r"C:\Apps\Discord\Discord.exe".into());
        pid_paths.insert(202, r"C:\Tools\notes.exe".into());

        let snap = aggregate_live_gpu_processes(
            &rows,
            &["0x00000000_0x0000AAAA".to_string()],
            &pid_paths,
        );
        assert_eq!(snap.dgpu_processes.len(), 2);
        // Sorted by dGPU VRAM descending: Chrome (250+162=412 MiB) before Discord (180 MiB).
        assert_eq!(snap.dgpu_processes[0].name.to_ascii_lowercase(), "chrome.exe");
        assert_eq!(snap.dgpu_processes[0].dgpu_mib, 412);
        assert_eq!(snap.dgpu_processes[1].name, "Discord.exe");
        assert_eq!(snap.dgpu_processes[1].dgpu_mib, 180);
        // All running OS executables (including iGPU-only and zero-VRAM apps) are tracked.
        assert!(snap
            .running_exe_paths
            .contains(&normalize_exe_path(r"C:\Program Files\Mozilla Firefox\firefox.exe")));
        assert!(snap
            .running_exe_paths
            .contains(&normalize_exe_path(r"C:\Tools\notes.exe")));
    }

    #[test]
    fn selects_discrete_gpu_luids_and_excludes_self_and_core_shell_processes() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        let adapters = vec![
            DxgiAdapterInfo {
                luid: "0x00000000_0x00001111".into(),
                vendor_id: 0x10DE,
                dedicated_video_memory: 16 * GIB,
                is_software: false,
            },
            DxgiAdapterInfo {
                luid: "0x00000000_0x00002222".into(),
                vendor_id: 0x8086,
                dedicated_video_memory: 128 * MIB,
                is_software: false,
            },
            DxgiAdapterInfo {
                luid: "0x00000000_0x00003333".into(),
                vendor_id: 0x1414,
                dedicated_video_memory: 0,
                is_software: true,
            },
        ];
        let selected = select_dgpu_luids(&adapters, &["0x00000000_0x00001111".into()]);
        assert_eq!(selected, vec!["0x00000000_0x00001111".to_string()]);

        // Without CUDA (e.g. AMD dGPU + Intel iGPU), DXGI VRAM hierarchy still picks only dGPU.
        let selected_amd = select_dgpu_luids(&adapters, &[]);
        assert_eq!(selected_amd, vec!["0x00000000_0x00001111".to_string()]);

        let self_exe = Path::new(r"C:\Apps\Wife\Wife.exe");
        assert!(is_excluded_igpu_candidate(
            r"c:\apps\wife\wife.exe",
            Some(self_exe)
        ));
        for sys in EXCLUDED_SYSTEM_EXES {
            assert!(
                is_excluded_igpu_candidate(&format!(r"C:\Windows\System32\{sys}"), Some(self_exe)),
                "{sys} must be excluded"
            );
        }
        assert!(!is_excluded_igpu_candidate(
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            Some(self_exe)
        ));
    }

    #[cfg(windows)]
    #[test]
    fn live_sample_gpu_processes_runs_natively_and_finds_current_exe() {
        let snap = sample_live_gpu_processes();
        let own = std::env::current_exe().expect("current_exe");
        let own_norm = normalize_exe_path(&own.to_string_lossy());
        assert!(
            snap.running_exe_paths.contains(&own_norm),
            "expected current executable {own_norm} in running_exe_paths (count={})",
            snap.running_exe_paths.len()
        );
        for pair in snap.dgpu_processes.windows(2) {
            assert!(pair[0].dgpu_bytes >= pair[1].dgpu_bytes);
        }
    }

    #[test]
    fn terminate_guard_blocks_own_pid_tree_self_exe_and_protected_system_processes() {
        let self_exe = Path::new(r"D:\Wife\Wife.exe");
        let own_pids = [1000u32, 1001, 1002];

        // Rejects system PIDs <= 4
        assert!(validate_terminable_pid(0, r"C:\Apps\app.exe", &own_pids, Some(self_exe)).is_err());
        assert!(validate_terminable_pid(4, r"C:\Apps\app.exe", &own_pids, Some(self_exe)).is_err());

        // Rejects own PID tree and own exe path
        assert!(validate_terminable_pid(1000, r"C:\Apps\app.exe", &own_pids, Some(self_exe)).is_err());
        assert!(validate_terminable_pid(1002, r"C:\Apps\app.exe", &own_pids, Some(self_exe)).is_err());
        assert!(validate_terminable_pid(5555, r"d:\wife\wife.exe", &own_pids, Some(self_exe)).is_err());

        // Rejects core Windows processes and System32 binaries
        for sys in ["dwm.exe", "explorer.exe", "lsass.exe", "svchost.exe", "csrss.exe"] {
            assert!(is_protected_terminate_target(&format!(r"C:\Windows\System32\{sys}"), Some(self_exe)));
            assert!(is_protected_terminate_target(&format!(r"C:\Apps\{sys}"), Some(self_exe)));
        }
        assert!(is_protected_terminate_target(r"C:\Windows\System32\notepad.exe", Some(self_exe)));

        // Allows explicit user-chosen external app
        assert!(!is_protected_terminate_target(
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            Some(self_exe)
        ));
        assert!(validate_terminable_pid(
            4242,
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            &own_pids,
            Some(self_exe)
        )
        .is_ok());
    }
}
