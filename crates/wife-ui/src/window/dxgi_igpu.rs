//! Windows DXGI hardware iGPU detection and WebView2 `--use-adapter-luid` routing.

/// Windows DXGI adapter LUID (`HighPart` signed 32-bit, `LowPart` unsigned 32-bit).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuAdapterLuid {
    pub high_part: i32,
    pub low_part: u32,
}

impl GpuAdapterLuid {
    pub const fn is_zero(self) -> bool {
        self.high_part == 0 && self.low_part == 0
    }
}

/// DXGI adapter metadata used for hardware iGPU vs discrete GPU routing decisions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxgiAdapterCandidate {
    pub luid: GpuAdapterLuid,
    pub flags: u32,
    pub dedicated_video_memory: u64,
    pub description: String,
}

pub const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
pub const WRY_DEFAULT_BROWSER_ARGS: &str =
    "--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection";

/// Formats a Windows adapter LUID into Chromium / WebView2 `--use-adapter-luid=<HighPart>,<LowPart>`
/// using decimal integers (`base::StringToInt` + `base::StringToUint`).
pub fn format_adapter_luid_arg(luid: GpuAdapterLuid) -> String {
    format!("--use-adapter-luid={},{}", luid.high_part, luid.low_part)
}

/// Builds the full WebView2 `additional_browser_args` string when a distinct hardware iGPU is
/// selected, preserving `wry`'s default feature flags. Returns `None` on single-GPU machines.
pub fn build_webview2_browser_args(igpu_luid: Option<GpuAdapterLuid>) -> Option<String> {
    igpu_luid.map(|luid| format!("{WRY_DEFAULT_BROWSER_ARGS} {}", format_adapter_luid_arg(luid)))
}

/// Selects the minimum-power hardware adapter LUID strictly when a distinct hardware
/// high-performance (discrete) GPU also exists, skipping software/WARP adapters.
pub fn select_hardware_igpu_luid(
    min_power_adapters: &[DxgiAdapterCandidate],
    high_perf_adapters: &[DxgiAdapterCandidate],
) -> Option<GpuAdapterLuid> {
    let is_hw = |a: &&DxgiAdapterCandidate| {
        (a.flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0 && !a.luid.is_zero()
    };
    let min_hw = min_power_adapters.iter().find(is_hw)?;
    let high_hw = high_perf_adapters.iter().find(is_hw)?;
    if min_hw.luid != high_hw.luid {
        Some(min_hw.luid)
    } else {
        None
    }
}

#[cfg(windows)]
pub(super) fn detect_hardware_igpu_luid() -> Option<GpuAdapterLuid> {
    use std::ffi::c_void;
    use std::ptr;
    use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RawLuid {
        low_part: u32,
        high_part: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RawDxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: RawLuid,
        flags: u32,
    }

    const IID_IDXGIFACTORY6: Guid = Guid {
        data1: 0xc1b6_694f,
        data2: 0xff09,
        data3: 0x44a9,
        data4: [0xb0, 0x3c, 0x77, 0x90, 0x0a, 0x0a, 0x1d, 0x17],
    };
    const IID_IDXGIADAPTER1: Guid = Guid {
        data1: 0x2903_8f61,
        data2: 0x3839,
        data3: 0x4626,
        data4: [0x91, 0xfd, 0x08, 0x68, 0x79, 0x01, 0x1a, 0x05],
    };
    const DXGI_GPU_PREFERENCE_MINIMUM_POWER: i32 = 1;
    const DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE: i32 = 2;

    struct ComGuard(*mut c_void);
    impl Drop for ComGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let vtbl = *(self.0 as *const *const *const c_void);
                    let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                        std::mem::transmute(*vtbl.add(2));
                    release(self.0);
                }
            }
        }
    }

    struct LibGuard(HMODULE);
    impl Drop for LibGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    FreeLibrary(self.0);
                }
            }
        }
    }

    type CreateDxgiFactory1Fn =
        unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
    type EnumAdapterByGpuPrefFn =
        unsafe extern "system" fn(*mut c_void, u32, i32, *const Guid, *mut *mut c_void) -> i32;
    type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut RawDxgiAdapterDesc1) -> i32;

    let dll_name: Vec<u16> = "dxgi.dll\0".encode_utf16().collect();
    let hmod = unsafe { LoadLibraryW(dll_name.as_ptr()) };
    if hmod.is_null() {
        return None;
    }
    let _lib_guard = LibGuard(hmod);

    let sym = unsafe { GetProcAddress(hmod, b"CreateDXGIFactory1\0".as_ptr()) }?;
    let create_factory: CreateDxgiFactory1Fn = unsafe { std::mem::transmute(sym) };

    let mut factory_raw: *mut c_void = ptr::null_mut();
    let hr = unsafe { create_factory(&IID_IDXGIFACTORY6, &mut factory_raw) };
    if hr < 0 || factory_raw.is_null() {
        return None;
    }
    let factory = ComGuard(factory_raw);

    let enumerate = |pref: i32| -> Vec<DxgiAdapterCandidate> {
        let mut out = Vec::new();
        let factory_vtbl = unsafe { *(factory.0 as *const *const *const c_void) };
        let enum_fn: EnumAdapterByGpuPrefFn = unsafe { std::mem::transmute(*factory_vtbl.add(29)) };

        for idx in 0..16u32 {
            let mut adapter_raw: *mut c_void = ptr::null_mut();
            let ahr =
                unsafe { enum_fn(factory.0, idx, pref, &IID_IDXGIADAPTER1, &mut adapter_raw) };
            if ahr < 0 || adapter_raw.is_null() {
                break;
            }
            let adapter = ComGuard(adapter_raw);
            let adapter_vtbl = unsafe { *(adapter.0 as *const *const *const c_void) };
            let get_desc1: GetDesc1Fn = unsafe { std::mem::transmute(*adapter_vtbl.add(10)) };
            let mut desc: RawDxgiAdapterDesc1 = unsafe { std::mem::zeroed() };
            if unsafe { get_desc1(adapter.0, &mut desc) } >= 0 {
                let end = desc
                    .description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(desc.description.len());
                let name = String::from_utf16_lossy(&desc.description[..end]);
                out.push(DxgiAdapterCandidate {
                    luid: GpuAdapterLuid {
                        high_part: desc.adapter_luid.high_part,
                        low_part: desc.adapter_luid.low_part,
                    },
                    flags: desc.flags,
                    dedicated_video_memory: desc.dedicated_video_memory as u64,
                    description: name,
                });
            }
        }
        out
    };

    let min_power = enumerate(DXGI_GPU_PREFERENCE_MINIMUM_POWER);
    let high_perf = enumerate(DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE);
    let selected = select_hardware_igpu_luid(&min_power, &high_perf);
    if let Some(luid) = selected {
        if let Some(chosen) = min_power.iter().find(|a| a.luid == luid) {
            tracing::info!(
                "routing WebView2 UI to hardware iGPU: {} (LUID={},{})",
                chosen.description,
                luid.high_part,
                luid.low_part
            );
        }
    }
    selected
}

#[cfg(not(windows))]
pub(super) fn detect_hardware_igpu_luid() -> Option<GpuAdapterLuid> {
    None
}
