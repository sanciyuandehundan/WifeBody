//! Windows auto-start registration under `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`.
//!
//! Mirrors `WifeBody/services/settings_store.py` (L51-74) using native Win32 Registry APIs
//! (`advapi32`) with an injectable backend trait so unit tests never touch the user's registry.

use std::path::Path;

pub const RUN_SUBKEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
pub const VALUE_NAME: &str = "Wife";

pub trait AutoStartBackend {
    fn query(&self, name: &str) -> anyhow::Result<Option<String>>;
    fn set(&self, name: &str, value: &str) -> anyhow::Result<()>;
    fn delete(&self, name: &str) -> anyhow::Result<()>;
}

/// Normalize an executable path for comparison (strips surrounding quotes; case-insensitive on Windows).
pub fn normalize_exe_path(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches('"').trim();
    if cfg!(windows) {
        trimmed.replace('/', "\\").to_lowercase()
    } else {
        trimmed.to_string()
    }
}

pub fn is_enabled_with(backend: &dyn AutoStartBackend, exe_path: &Path) -> bool {
    let Ok(Some(current)) = backend.query(VALUE_NAME) else {
        return false;
    };
    normalize_exe_path(&current) == normalize_exe_path(&exe_path.to_string_lossy())
}

pub fn set_enabled_with(
    backend: &dyn AutoStartBackend,
    exe_path: &Path,
    enable: bool,
) -> anyhow::Result<()> {
    if enable {
        let value = exe_path.to_string_lossy();
        if value.contains('\0') {
            anyhow::bail!("exe_path contains NUL byte");
        }
        backend.set(VALUE_NAME, &value)
    } else {
        backend.delete(VALUE_NAME)
    }
}

pub fn is_auto_start_enabled(exe_path: &Path) -> bool {
    is_enabled_with(&Win32RunRegistry, exe_path)
}

pub fn set_auto_start(exe_path: &Path, enable: bool) -> anyhow::Result<()> {
    set_enabled_with(&Win32RunRegistry, exe_path, enable)
}

/// Production Windows Registry backend for `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`.
pub struct UserRegistry(&'static str);
#[allow(non_upper_case_globals)]
pub const Win32RunRegistry: UserRegistry=UserRegistry(RUN_SUBKEY);
pub const GPU_PREFERENCES: UserRegistry=UserRegistry(r"Software\Microsoft\DirectX\UserGpuPreferences");

#[cfg(windows)]
mod win32 {
    use super::{AutoStartBackend, UserRegistry};
    use std::ptr;

    const HKEY_CURRENT_USER: isize = 0x8000_0001u32 as i32 as isize;
    const KEY_QUERY_VALUE: u32 = 0x0001;
    const KEY_SET_VALUE: u32 = 0x0002;
    const REG_SZ: u32 = 1;
    const REG_EXPAND_SZ: u32 = 2;
    const ERROR_SUCCESS: u32 = 0;
    const ERROR_FILE_NOT_FOUND: u32 = 2;

    #[link(name = "advapi32")]
    extern "system" {
        fn RegCreateKeyExW(key:isize,path:*const u16,reserved:u32,class:*mut u16,options:u32,
            access:u32,security:*const u8,out:*mut isize,disposition:*mut u32)->u32;
        fn RegOpenKeyExW(
            hkey: isize,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut isize,
        ) -> u32;
        fn RegQueryValueExW(
            hkey: isize,
            lp_value_name: *const u16,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> u32;
        fn RegSetValueExW(
            hkey: isize,
            lp_value_name: *const u16,
            reserved: u32,
            dw_type: u32,
            lp_data: *const u8,
            cb_data: u32,
        ) -> u32;
        fn RegDeleteValueW(hkey: isize, lp_value_name: *const u16) -> u32;
        fn RegCloseKey(hkey: isize) -> u32;
    }

    struct RegKeyGuard(isize);
    impl Drop for RegKeyGuard {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe {
                    RegCloseKey(self.0);
                }
            }
        }
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn open_key(path:&str,sam: u32) -> anyhow::Result<RegKeyGuard> {
        let subkey = to_wide(path);
        let mut hkey: isize = 0;
        let status = unsafe {
            if sam==KEY_SET_VALUE {
                RegCreateKeyExW(HKEY_CURRENT_USER,subkey.as_ptr(),0,ptr::null_mut(),0,sam,ptr::null(),&mut hkey,ptr::null_mut())
            }else{RegOpenKeyExW(HKEY_CURRENT_USER, subkey.as_ptr(), 0, sam, &mut hkey)}
        };
        if status != ERROR_SUCCESS {
            anyhow::bail!("{}", wife_i18n::his().fmt_error_registry_open_failed(&status.to_string()));
        }
        Ok(RegKeyGuard(hkey))
    }

    impl AutoStartBackend for UserRegistry {
        fn query(&self, name: &str) -> anyhow::Result<Option<String>> {
            let key = open_key(self.0,KEY_QUERY_VALUE)?;
            let wname = to_wide(name);
            let mut value_type: u32 = 0;
            let mut byte_len: u32 = 0;
            let status = unsafe {
                RegQueryValueExW(
                    key.0,
                    wname.as_ptr(),
                    ptr::null_mut(),
                    &mut value_type,
                    ptr::null_mut(),
                    &mut byte_len,
                )
            };
            if status == ERROR_FILE_NOT_FOUND {
                return Ok(None);
            }
            if status != ERROR_SUCCESS {
                anyhow::bail!("RegQueryValueExW({name}) size probe failed: {status}");
            }
            if value_type != REG_SZ && value_type != REG_EXPAND_SZ {
                return Ok(None);
            }
            let mut buf = vec![0u8; byte_len as usize];
            let status = unsafe {
                RegQueryValueExW(
                    key.0,
                    wname.as_ptr(),
                    ptr::null_mut(),
                    &mut value_type,
                    buf.as_mut_ptr(),
                    &mut byte_len,
                )
            };
            if status != ERROR_SUCCESS {
                anyhow::bail!("RegQueryValueExW({name}) read failed: {status}");
            }
            let units: Vec<u16> = buf[..(byte_len as usize)]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let end = units.iter().position(|&u| u == 0).unwrap_or(units.len());
            Ok(Some(String::from_utf16_lossy(&units[..end])))
        }

        fn set(&self, name: &str, value: &str) -> anyhow::Result<()> {
            let key = open_key(self.0,KEY_SET_VALUE)?;
            let wname = to_wide(name);
            let wval = to_wide(value);
            let byte_len = (wval.len() * 2) as u32;
            let status = unsafe {
                RegSetValueExW(
                    key.0,
                    wname.as_ptr(),
                    0,
                    REG_SZ,
                    wval.as_ptr() as *const u8,
                    byte_len,
                )
            };
            if status != ERROR_SUCCESS {
                anyhow::bail!("RegSetValueExW({name}) failed with Win32 error {status}");
            }
            Ok(())
        }

        fn delete(&self, name: &str) -> anyhow::Result<()> {
            let key = open_key(self.0,KEY_SET_VALUE)?;
            let wname = to_wide(name);
            let status = unsafe { RegDeleteValueW(key.0, wname.as_ptr()) };
            if status == ERROR_SUCCESS || status == ERROR_FILE_NOT_FOUND {
                Ok(())
            } else {
                anyhow::bail!("RegDeleteValueW({name}) failed with Win32 error {status}");
            }
        }
    }
}

#[cfg(not(windows))]
impl AutoStartBackend for UserRegistry {
    fn query(&self, _name: &str) -> anyhow::Result<Option<String>> {
        Ok(None)
    }

    fn set(&self, _name: &str, _value: &str) -> anyhow::Result<()> {
        anyhow::bail!("Windows auto-start registry is only available on Windows")
    }

    fn delete(&self, _name: &str) -> anyhow::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;
    use std::collections::HashMap;
    use std::path::PathBuf;

    /// Dry-run in-memory registry mock: tests NEVER touch real HKCU\...\Run.
    #[derive(Default)]
    struct MockRegistry {
        values: Mutex<HashMap<String, String>>,
    }

    impl AutoStartBackend for MockRegistry {
        fn query(&self, name: &str) -> anyhow::Result<Option<String>> {
            Ok(self.values.lock().get(name).cloned())
        }

        fn set(&self, name: &str, value: &str) -> anyhow::Result<()> {
            self.values.lock().insert(name.to_string(), value.to_string());
            Ok(())
        }

        fn delete(&self, name: &str) -> anyhow::Result<()> {
            self.values.lock().remove(name);
            Ok(())
        }
    }

    #[test]
    fn test_autostart_dry_run_enable_query_disable() {
        let reg = MockRegistry::default();
        let exe = PathBuf::from(r"C:\Apps\Wife\Wife.exe");

        assert!(!is_enabled_with(&reg, &exe));

        set_enabled_with(&reg, &exe, true).unwrap();
        assert!(is_enabled_with(&reg, &exe));
        // Quoted and different-case registry entry still matches on Windows
        reg.set(VALUE_NAME, r#""c:\apps\wife\wife.exe""#).unwrap();
        assert!(is_enabled_with(&reg, &exe));

        // Different path returns false
        let other = PathBuf::from(r"D:\Other\Wife.exe");
        assert!(!is_enabled_with(&reg, &other));

        // Disable removes value and is idempotent when already absent
        set_enabled_with(&reg, &exe, false).unwrap();
        assert!(!is_enabled_with(&reg, &exe));
        set_enabled_with(&reg, &exe, false).unwrap();
    }
}
