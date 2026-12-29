//! Shared Chromium-family browser discovery and synchronous Tokio bridge helpers
//! reused by `chrome_search`, `her_pc`, and `tool_dispatcher`.

use anyhow::Result;
use std::ffi::OsStr;
use std::future::Future;
use std::path::PathBuf;

/// Order of fallback probes after explicit override, env var, and Windows App Paths registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscoveryFallbackOrder {
    /// Check standard install directories first, then `PATH`.
    InstallDirsThenPath,
    /// Check `PATH` first, then standard install directories.
    PathThenInstallDirs,
}

/// Declarative specification for locating a browser binary without hardcoded drive letters.
#[derive(Debug, Clone, Copy)]
pub struct BrowserDiscoverySpec<'a> {
    pub configured: Option<&'a str>,
    pub env_override: &'a str,
    pub registry_exes: &'a [&'a str],
    pub path_bins: &'a [&'a str],
    pub install_env_vars: &'a [&'a str],
    pub install_rel_paths: &'a [&'a [&'a str]],
    pub fallback_order: DiscoveryFallbackOrder,
}

/// Normalizes a candidate file path (trimming whitespace and surrounding quotes) and returns it if it exists as a file.
pub fn find_existing_file(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim().trim_matches('"').trim();
    if trimmed.is_empty() {
        return None;
    }
    let pb = PathBuf::from(trimmed);
    pb.is_file().then_some(pb)
}

/// Queries Windows `App Paths` registry (`HKCU` then `HKLM`) with both `REG_SZ` and `REG_EXPAND_SZ` support.
#[cfg(windows)]
pub fn query_windows_app_path(exe_name: &str) -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    #[link(name = "advapi32")]
    extern "system" {
        fn RegGetValueW(
            hkey: isize,
            lp_sub_key: *const u16,
            lp_value: *const u16,
            dw_flags: u32,
            pdw_type: *mut u32,
            pv_data: *mut u8,
            pcb_data: *mut u32,
        ) -> i32;
    }

    const HKEY_CURRENT_USER: isize = -2_147_483_647; // 0x80000001
    const HKEY_LOCAL_MACHINE: isize = -2_147_483_646; // 0x80000002
    const RRF_RT_REG_SZ: u32 = 0x0000_0002;
    const RRF_RT_REG_EXPAND_SZ: u32 = 0x0000_0004;
    const FLAGS: u32 = RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ;

    let subkey_text = format!(
        r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}"
    );
    let subkey: Vec<u16> = OsStr::new(&subkey_text)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    for root in [HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE] {
        let mut size: u32 = 0;
        let rc = unsafe {
            RegGetValueW(
                root,
                subkey.as_ptr(),
                std::ptr::null(),
                FLAGS,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut size,
            )
        };
        if rc != 0 || size < 2 {
            continue;
        }
        let mut buf = vec![0u16; (size as usize).div_ceil(2)];
        let rc2 = unsafe {
            RegGetValueW(
                root,
                subkey.as_ptr(),
                std::ptr::null(),
                FLAGS,
                std::ptr::null_mut(),
                buf.as_mut_ptr() as *mut u8,
                &mut size,
            )
        };
        if rc2 == 0 {
            let nul = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            let raw = OsString::from_wide(&buf[..nul]);
            if let Some(found) = find_existing_file(&raw.to_string_lossy()) {
                return Some(found);
            }
        }
    }
    None
}

/// Non-Windows stub returning `None` for Windows registry `App Paths` lookup.
#[cfg(not(windows))]
pub fn query_windows_app_path(_exe_name: &str) -> Option<PathBuf> {
    None
}

/// Searches a `PATH`-formatted directory list for the first existing executable in `bins`.
pub fn find_in_path_list(path_var: &OsStr, bins: &[&str]) -> Option<PathBuf> {
    for dir in std::env::split_paths(path_var) {
        for bin in bins {
            let candidate = dir.join(bin);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Searches environment-derived base directories joined with each relative executable path.
pub fn find_in_install_dirs(env_vars: &[&str], rel_paths: &[&[&str]]) -> Option<PathBuf> {
    for env_key in env_vars {
        if let Ok(base) = std::env::var(env_key) {
            for rel in rel_paths {
                let mut candidate = PathBuf::from(&base);
                for seg in *rel {
                    candidate.push(seg);
                }
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Discovers a browser executable using:
/// 1. Explicit configured override
/// 2. Environment variable override
/// 3. Windows `App Paths` registry (`REG_SZ` + `REG_EXPAND_SZ`)
/// 4. Fallback probes (`PATH` and standard env-derived install directories) in `spec.fallback_order`
pub fn find_browser_binary(spec: &BrowserDiscoverySpec<'_>) -> Option<PathBuf> {
    if let Some(found) = spec.configured.and_then(find_existing_file) {
        return Some(found);
    }
    if !spec.env_override.is_empty() {
        if let Ok(explicit) = std::env::var(spec.env_override) {
            if let Some(found) = find_existing_file(&explicit) {
                return Some(found);
            }
        }
    }
    for exe in spec.registry_exes {
        if let Some(found) = query_windows_app_path(exe) {
            return Some(found);
        }
    }
    let probe_path = || {
        std::env::var_os("PATH").and_then(|pv| find_in_path_list(&pv, spec.path_bins))
    };
    let probe_dirs = || find_in_install_dirs(spec.install_env_vars, spec.install_rel_paths);

    match spec.fallback_order {
        DiscoveryFallbackOrder::InstallDirsThenPath => probe_dirs().or_else(probe_path),
        DiscoveryFallbackOrder::PathThenInstallDirs => probe_path().or_else(probe_dirs),
    }
}

/// Drives an arbitrary future to completion from synchronous code, safely handling
/// multi-thread Tokio (`block_in_place`), current-thread Tokio (isolated worker thread),
/// explicit runtime handles, and non-Tokio threads.
pub fn block_on_async_with_handle<F, T>(
    rt_handle: Option<&tokio::runtime::Handle>,
    fut: F,
) -> Result<T>
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    use tokio::runtime::{Builder, Handle, RuntimeFlavor};

    match (rt_handle, Handle::try_current()) {
        (Some(handle), Ok(current))
            if current.runtime_flavor() == RuntimeFlavor::MultiThread
                && handle.runtime_flavor() == RuntimeFlavor::MultiThread =>
        {
            Ok(tokio::task::block_in_place(|| handle.block_on(fut)))
        }
        (Some(_), Ok(current)) if current.runtime_flavor() == RuntimeFlavor::MultiThread => {
            Ok(tokio::task::block_in_place(|| current.block_on(fut)))
        }
        (Some(handle), Ok(_)) if handle.runtime_flavor() == RuntimeFlavor::MultiThread => {
            let h = handle.clone();
            std::thread::spawn(move || h.block_on(fut))
                .join()
                .map_err(|_| anyhow::anyhow!("blocking async worker thread panicked"))
        }
        (Some(_), Ok(_)) => std::thread::spawn(move || {
            let rt = Builder::new_current_thread().enable_all().build()?;
            Ok::<T, anyhow::Error>(rt.block_on(fut))
        })
        .join()
        .map_err(|_| anyhow::anyhow!("blocking async worker thread panicked"))?,
        (Some(handle), Err(_)) if handle.runtime_flavor() == RuntimeFlavor::MultiThread => {
            Ok(handle.block_on(fut))
        }
        (Some(_), Err(_)) => {
            let rt = Builder::new_current_thread().enable_all().build()?;
            Ok(rt.block_on(fut))
        }
        (None, Ok(current)) if current.runtime_flavor() == RuntimeFlavor::MultiThread => {
            Ok(tokio::task::block_in_place(|| current.block_on(fut)))
        }
        (None, Ok(_)) => std::thread::spawn(move || {
            let rt = Builder::new_current_thread().enable_all().build()?;
            Ok::<T, anyhow::Error>(rt.block_on(fut))
        })
        .join()
        .map_err(|_| anyhow::anyhow!("blocking async worker thread panicked"))?,
        (None, Err(_)) => {
            let rt = Builder::new_current_thread().enable_all().build()?;
            Ok(rt.block_on(fut))
        }
    }
}

/// Drives a fallible future to completion from synchronous code using the active or a fresh Tokio runtime.
pub fn block_on_async<F, T>(fut: F) -> Result<T>
where
    F: Future<Output = Result<T>> + Send + 'static,
    T: Send + 'static,
{
    block_on_async_with_handle(None, fut)?
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "wife_browser_common_{prefix}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn find_existing_file_trims_quotes_and_rejects_missing() {
        let dir = unique_temp_dir("existing");
        let exe = dir.join("fake_browser.exe");
        std::fs::write(&exe, b"stub").unwrap();

        let quoted = format!("  \"{}\"  ", exe.display());
        assert_eq!(find_existing_file(&quoted), Some(exe.clone()));
        assert_eq!(find_existing_file(""), None);
        assert_eq!(find_existing_file("   \"\"  "), None);
        assert_eq!(
            find_existing_file(&dir.join("missing.exe").display().to_string()),
            None
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_in_path_list_discovers_expected_binary() {
        let dir1 = unique_temp_dir("path1");
        let dir2 = unique_temp_dir("path2");
        let bin = dir2.join("chromium.exe");
        std::fs::write(&bin, b"stub").unwrap();

        let joined: OsString = std::env::join_paths([&dir1, &dir2]).unwrap();
        let found = find_in_path_list(&joined, &["chrome.exe", "chromium.exe"]);
        assert_eq!(found, Some(bin));

        let _ = std::fs::remove_dir_all(&dir1);
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    fn find_browser_binary_honors_configured_override() {
        let dir = unique_temp_dir("override");
        let custom = dir.join("custom_chrome.exe");
        std::fs::write(&custom, b"stub").unwrap();
        let custom_str = custom.display().to_string();

        let spec = BrowserDiscoverySpec {
            configured: Some(&custom_str),
            env_override: "WIFE_TEST_NONEXISTENT_BROWSER_ENV",
            registry_exes: &[],
            path_bins: &[],
            install_env_vars: &[],
            install_rel_paths: &[],
            fallback_order: DiscoveryFallbackOrder::PathThenInstallDirs,
        };
        assert_eq!(find_browser_binary(&spec), Some(custom));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn block_on_async_works_outside_and_inside_single_and_multi_thread_runtimes() {
        // 1. Outside any Tokio runtime
        let outside = block_on_async(async { Ok::<_, anyhow::Error>(11usize) }).unwrap();
        assert_eq!(outside, 11);

        // 2. Inside a current-thread Tokio runtime (no panic, no deadlock)
        let cur_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        cur_rt.block_on(async {
            let v = block_on_async(async {
                tokio::time::sleep(Duration::from_millis(5)).await;
                Ok::<_, anyhow::Error>(22usize)
            })
            .unwrap();
            assert_eq!(v, 22);

            // Also test explicit current-thread handle passed while inside current-thread runtime
            let cur_handle = tokio::runtime::Handle::current();
            let v2 = block_on_async_with_handle(Some(&cur_handle), async {
                tokio::time::sleep(Duration::from_millis(5)).await;
                33usize
            })
            .unwrap();
            assert_eq!(v2, 33);
        });

        // 3. Inside a multi-thread Tokio runtime
        let mt_rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        mt_rt.block_on(async {
            let v = block_on_async(async {
                tokio::time::sleep(Duration::from_millis(5)).await;
                Ok::<_, anyhow::Error>(44usize)
            })
            .unwrap();
            assert_eq!(v, 44);
        });

        // 4. Outside Tokio with explicit multi-thread runtime handle
        let mt_handle = mt_rt.handle().clone();
        let v_ext = block_on_async_with_handle(Some(&mt_handle), async { 55usize }).unwrap();
        assert_eq!(v_ext, 55);

        // 5. Outside cur_rt with explicit current-thread handle (must drive timers without deadlocking)
        let cur_handle = cur_rt.handle().clone();
        let v_cur_ext = block_on_async_with_handle(Some(&cur_handle), async {
            tokio::time::sleep(Duration::from_millis(5)).await;
            66usize
        })
        .unwrap();
        assert_eq!(v_cur_ext, 66);

        // 6. Inside multi-thread runtime with explicit current-thread handle (must drive timers on current MT runtime)
        mt_rt.block_on(async {
            let v_mt_with_cur = block_on_async_with_handle(Some(&cur_handle), async {
                tokio::time::sleep(Duration::from_millis(5)).await;
                77usize
            })
            .unwrap();
            assert_eq!(v_mt_with_cur, 77);
        });
    }
}
