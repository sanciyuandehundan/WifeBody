//! Windows Core Audio (`IMMDeviceEnumerator` / `IAudioEndpointVolume`) & WinMM audio endpoint enumeration.
//!
//! Pure `windows-sys` COM vtable wrapper (zero extra crates), faithful to:
//! - `WifeBody/services/windows_endpoint_volume.py`
//! - `WifeBody/services/audio_input_device.py`

use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
use windows_sys::Win32::Media::Audio::{
    waveInGetDevCapsW, waveInGetNumDevs, waveOutGetDevCapsW, waveOutGetNumDevs, WAVEINCAPSW,
    WAVEOUTCAPSW,
};
use windows_sys::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_ALL,
    CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};
use windows_sys::Win32::System::Threading::WaitForSingleObject;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EndpointDirection {
    Input,
    Output,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AudioEndpointInfo {
    /// Stable Windows Core Audio endpoint ID (or fallback WinMM id like `"waveout:0"`).
    pub id: String,
    /// User-visible device friendly name (e.g. `"Headphones (AirPods Pro 3 - Find My)"`).
    pub name: String,
    pub direction: EndpointDirection,
    pub is_default: bool,
    pub form_factor: Option<u32>,
    /// Matched WinMM `waveOut`/`waveIn` device index, if available.
    pub wave_device_id: Option<u32>,
}

/// Snapshot of a Windows render endpoint's live system volume (from `IAudioEndpointVolume`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EndpointVolume {
    pub attenuation_db: f64,
    pub muted: bool,
    pub percent: Option<f64>,
}

impl Default for EndpointVolume {
    fn default() -> Self {
        Self {
            attenuation_db: 0.0,
            muted: false,
            percent: None,
        }
    }
}

impl EndpointVolume {
    pub fn from_db_range(db: f64, max_db: f64, percent: Option<f64>, muted: bool) -> Self {
        Self {
            attenuation_db: (db - max_db).min(0.0),
            muted,
            percent,
        }
    }
}

/// Normalizes Windows endpoint names ignoring case, extra spaces, Bluetooth `" - Find My"` suffix,
/// and re-paired `"2- "` prefixes (zero regexes).
pub fn normalize_endpoint_identity(value: &str) -> String {
    let lower = value.to_ascii_lowercase();
    let mut out = String::with_capacity(lower.len());
    let chars: Vec<char> = lower.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '-' || chars[i].is_whitespace() {
            let slice: String = chars[i..].iter().collect();
            let trimmed = slice.trim_start();
            if let Some(after_dash) = trimmed.strip_prefix('-') {
                let after_ws = after_dash.trim_start();
                if let Some(after_fm) = after_ws.strip_prefix("find my") {
                    let after_fm_ws = after_fm.trim_start();
                    if after_fm_ws.starts_with(')') {
                        let consumed = slice.len() - after_fm_ws.len();
                        i += slice[..consumed].chars().count();
                        continue;
                    }
                }
            }
        }
        if chars[i] == '(' {
            out.push('(');
            i += 1;
            let mut j = i;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            let d0 = j;
            while j < chars.len() && chars[j].is_ascii_digit() {
                j += 1;
            }
            if j > d0 {
                let mut k = j;
                while k < chars.len() && chars[k].is_whitespace() {
                    k += 1;
                }
                if k < chars.len() && chars[k] == '-' {
                    k += 1;
                    while k < chars.len() && chars[k].is_whitespace() {
                        k += 1;
                    }
                    i = k;
                }
            }
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn device_part(name: &str) -> String {
    let norm = normalize_endpoint_identity(name);
    if let Some(hi) = norm.rfind(')') {
        let mut depth = 0usize;
        for (idx, ch) in norm[..=hi].char_indices().rev() {
            match ch {
                ')' => depth += 1,
                '(' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        if idx < hi {
                            return norm[idx + 1..hi].trim().to_string();
                        }
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    norm
}

/// Returns true if the chosen mic and output belong to the same Bluetooth headset
/// (warning that opening the headset's mic forces HFP call-quality audio).
pub fn same_bluetooth_headset(
    inputs: &[AudioEndpointInfo],
    outputs: &[AudioEndpointInfo],
    mic_name: &str,
    output_name: &str,
) -> bool {
    let want_in = normalize_endpoint_identity(mic_name);
    let mic = inputs
        .iter()
        .find(|e| !want_in.is_empty() && normalize_endpoint_identity(&e.name) == want_in)
        .or_else(|| inputs.iter().find(|e| e.is_default));
    let want_out = normalize_endpoint_identity(output_name);
    let out = outputs
        .iter()
        .find(|e| !want_out.is_empty() && normalize_endpoint_identity(&e.name) == want_out)
        .or_else(|| outputs.iter().find(|e| e.is_default));

    let (Some(m), Some(o)) = (mic, out) else {
        return false;
    };
    let mp = device_part(&m.name);
    let op = device_part(&o.name);
    // Rely on Windows EndpointFormFactor::Headset (3) or standard ASCII "hands-free" profile tag.
    !mp.is_empty() && mp == op && (m.name.to_lowercase().contains("hands-free") || o.form_factor == Some(3))
}

// -- Raw COM Vtable Core Audio Implementation ------------------------------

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
struct PropertyKey {
    fmtid: Guid,
    pid: u32,
}

#[repr(C)]
struct PropVariant {
    vt: u16,
    _r1: u16,
    _r2: u16,
    _r3: u16,
    val_lo: usize,
    val_hi: usize,
}

impl Default for PropVariant {
    fn default() -> Self {
        Self {
            vt: 0,
            _r1: 0,
            _r2: 0,
            _r3: 0,
            val_lo: 0,
            val_hi: 0,
        }
    }
}

#[link(name = "ole32")]
extern "system" {
    fn PropVariantClear(pvar: *mut PropVariant) -> i32;
}

const CLSID_MM_DEVICE_ENUMERATOR: Guid = Guid {
    data1: 0xBCDE0395,
    data2: 0xE52F,
    data3: 0x467C,
    data4: [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
};
const IID_IMM_DEVICE_ENUMERATOR: Guid = Guid {
    data1: 0xA95664D2,
    data2: 0x9614,
    data3: 0x4F35,
    data4: [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
};
const IID_IAUDIO_ENDPOINT_VOLUME: Guid = Guid {
    data1: 0x5CDF2C82,
    data2: 0x841E,
    data3: 0x4546,
    data4: [0x97, 0x22, 0x0C, 0xF7, 0x40, 0x78, 0x22, 0x9A],
};
const PKEY_DEVICE_FRIENDLY_NAME: PropertyKey = PropertyKey {
    fmtid: Guid {
        data1: 0xA45C254E,
        data2: 0xDF1C,
        data3: 0x4EFD,
        data4: [0x80, 0x20, 0x67, 0xD1, 0x46, 0xA8, 0x50, 0xE0],
    },
    pid: 14,
};
const PKEY_ENDPOINT_FORM_FACTOR: PropertyKey = PropertyKey {
    fmtid: Guid {
        data1: 0x1DA5D803,
        data2: 0xD492,
        data3: 0x4EDD,
        data4: [0x8C, 0x23, 0xE0, 0xC0, 0xFF, 0xEE, 0x7F, 0x0E],
    },
    pid: 0,
};

const RPC_E_CHANGED_MODE: i32 = -2147417850;
const DEVICE_STATE_ACTIVE: u32 = 1;
const STGM_READ: u32 = 0;
const VT_UI4: u16 = 19;
const VT_LPWSTR: u16 = 31;

struct ComGuard(bool);
impl ComGuard {
    fn init() -> Result<Self, i32> {
        let hr = unsafe { CoInitializeEx(std::ptr::null(), COINIT_MULTITHREADED as u32) };
        if hr == RPC_E_CHANGED_MODE {
            Ok(Self(false))
        } else if hr >= 0 {
            Ok(Self(true))
        } else {
            Err(hr)
        }
    }
}
impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.0 {
            unsafe { CoUninitialize() };
        }
    }
}

struct ComPtr(*mut c_void);
impl ComPtr {
    #[inline]
    unsafe fn vtable(&self) -> *const *const c_void {
        *(self.0 as *const *const *const c_void)
    }
}
impl Drop for ComPtr {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(*self.vtable().add(2));
                release(self.0);
            }
        }
    }
}

unsafe fn wstr_to_string(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    while *ptr.add(len) != 0 {
        len += 1;
    }
    String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len))
}

unsafe fn create_enumerator() -> Option<ComPtr> {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let hr = CoCreateInstance(
        &CLSID_MM_DEVICE_ENUMERATOR as *const Guid as *const _,
        std::ptr::null_mut(),
        CLSCTX_INPROC_SERVER,
        &IID_IMM_DEVICE_ENUMERATOR as *const Guid as *const _,
        &mut ptr,
    );
    if hr >= 0 && !ptr.is_null() {
        Some(ComPtr(ptr))
    } else {
        None
    }
}

unsafe fn device_id(dev: &ComPtr) -> Option<String> {
    let get_id: unsafe extern "system" fn(*mut c_void, *mut *mut u16) -> i32 =
        std::mem::transmute(*dev.vtable().add(5));
    let mut raw: *mut u16 = std::ptr::null_mut();
    if get_id(dev.0, &mut raw) >= 0 && !raw.is_null() {
        let s = wstr_to_string(raw);
        CoTaskMemFree(raw as *const c_void);
        Some(s)
    } else {
        None
    }
}

unsafe fn device_props(dev: &ComPtr) -> (String, Option<u32>) {
    let open_store: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
        std::mem::transmute(*dev.vtable().add(4));
    let mut store_ptr: *mut c_void = std::ptr::null_mut();
    if open_store(dev.0, STGM_READ, &mut store_ptr) < 0 || store_ptr.is_null() {
        return (String::new(), None);
    }
    let store = ComPtr(store_ptr);
    let get_val: unsafe extern "system" fn(*mut c_void, *const PropertyKey, *mut PropVariant) -> i32 =
        std::mem::transmute(*store.vtable().add(5));

    let mut pv_name = PropVariant::default();
    let name = if get_val(store.0, &PKEY_DEVICE_FRIENDLY_NAME, &mut pv_name) >= 0 {
        let s = if pv_name.vt == VT_LPWSTR {
            wstr_to_string(pv_name.val_lo as *const u16)
        } else {
            String::new()
        };
        PropVariantClear(&mut pv_name);
        s
    } else {
        String::new()
    };

    let mut pv_ff = PropVariant::default();
    let form_factor = if get_val(store.0, &PKEY_ENDPOINT_FORM_FACTOR, &mut pv_ff) >= 0 {
        let ff = if pv_ff.vt == VT_UI4 {
            Some(pv_ff.val_lo as u32)
        } else {
            None
        };
        PropVariantClear(&mut pv_ff);
        ff
    } else {
        None
    };

    (name, form_factor)
}

unsafe fn read_volume_from_device(dev: &ComPtr) -> Option<EndpointVolume> {
    let activate: unsafe extern "system" fn(
        *mut c_void,
        *const Guid,
        u32,
        *mut c_void,
        *mut *mut c_void,
    ) -> i32 = std::mem::transmute(*dev.vtable().add(3));
    let mut vol_ptr: *mut c_void = std::ptr::null_mut();
    let hr = activate(
        dev.0,
        &IID_IAUDIO_ENDPOINT_VOLUME,
        CLSCTX_ALL,
        std::ptr::null_mut(),
        &mut vol_ptr,
    );
    if hr < 0 || vol_ptr.is_null() {
        return None;
    }
    let vol = ComPtr(vol_ptr);

    let get_range: unsafe extern "system" fn(*mut c_void, *mut f32, *mut f32, *mut f32) -> i32 =
        std::mem::transmute(*vol.vtable().add(20));
    let get_db: unsafe extern "system" fn(*mut c_void, *mut f32) -> i32 =
        std::mem::transmute(*vol.vtable().add(8));
    let get_scalar: unsafe extern "system" fn(*mut c_void, *mut f32) -> i32 =
        std::mem::transmute(*vol.vtable().add(9));
    let get_mute: unsafe extern "system" fn(*mut c_void, *mut i32) -> i32 =
        std::mem::transmute(*vol.vtable().add(15));

    let (mut low, mut high, mut inc) = (0.0f32, 0.0f32, 0.0f32);
    if get_range(vol.0, &mut low, &mut high, &mut inc) < 0 {
        return None;
    }
    let (mut db, mut scalar, mut mute) = (0.0f32, 1.0f32, 0i32);
    if get_db(vol.0, &mut db) < 0 || get_mute(vol.0, &mut mute) < 0 {
        return None;
    }
    if !db.is_finite() || !high.is_finite() {
        return None;
    }
    let percent = if get_scalar(vol.0, &mut scalar) >= 0 && scalar.is_finite() {
        Some((scalar as f64) * 100.0)
    } else {
        None
    };
    Some(EndpointVolume::from_db_range(
        db as f64,
        high as f64,
        percent,
        mute != 0,
    ))
}

fn enumerate_winmm_names(direction: EndpointDirection) -> Vec<(u32, String)> {
    let mut out = Vec::new();
    match direction {
        EndpointDirection::Output => {
            let count = unsafe { waveOutGetNumDevs() };
            for id in 0..count {
                let mut caps: WAVEOUTCAPSW = unsafe { std::mem::zeroed() };
                let rc = unsafe {
                    waveOutGetDevCapsW(id as usize, &mut caps, std::mem::size_of::<WAVEOUTCAPSW>() as u32)
                };
                if rc == 0 {
                    let pname = caps.szPname;
                    let len = pname.iter().position(|&c| c == 0).unwrap_or(pname.len());
                    let name = String::from_utf16_lossy(&pname[..len]).trim().to_string();
                    if !name.is_empty() {
                        out.push((id, name));
                    }
                }
            }
        }
        EndpointDirection::Input => {
            let count = unsafe { waveInGetNumDevs() };
            for id in 0..count {
                let mut caps: WAVEINCAPSW = unsafe { std::mem::zeroed() };
                let rc = unsafe {
                    waveInGetDevCapsW(id as usize, &mut caps, std::mem::size_of::<WAVEINCAPSW>() as u32)
                };
                if rc == 0 {
                    let pname = caps.szPname;
                    let len = pname.iter().position(|&c| c == 0).unwrap_or(pname.len());
                    let name = String::from_utf16_lossy(&pname[..len]).trim().to_string();
                    if !name.is_empty() {
                        out.push((id, name));
                    }
                }
            }
        }
    }
    out
}

fn match_wave_device(friendly: &str, winmm: &[(u32, String)]) -> Option<u32> {
    let target = normalize_endpoint_identity(friendly);
    if target.is_empty() {
        return None;
    }
    let mut matches = winmm.iter().filter(|(_, n)| {
        let nn = normalize_endpoint_identity(n);
        nn == target || (n.encode_utf16().count() >= 31 && !nn.is_empty() && target.starts_with(&nn))
    });
    let id = matches.next()?.0;
    matches.next().is_none().then_some(id)
}

/// Enumerates active Windows WASAPI endpoints (`Output` or `Input`), default first.
pub fn enumerate_endpoints(direction: EndpointDirection) -> Vec<AudioEndpointInfo> {
    let winmm = enumerate_winmm_names(direction);
    let _guard = match ComGuard::init() {
        Ok(g) => g,
        Err(_) => return fallback_winmm_endpoints(direction, &winmm),
    };
    let Some(enumerator) = (unsafe { create_enumerator() }) else {
        return fallback_winmm_endpoints(direction, &winmm);
    };

    let flow: i32 = match direction {
        EndpointDirection::Output => 0, // eRender
        EndpointDirection::Input => 1,  // eCapture
    };

    let default_id = unsafe {
        let get_def: unsafe extern "system" fn(*mut c_void, i32, i32, *mut *mut c_void) -> i32 =
            std::mem::transmute(*enumerator.vtable().add(4));
        let mut p: *mut c_void = std::ptr::null_mut();
        if get_def(enumerator.0, flow, 1 /* eMultimedia */, &mut p) >= 0 && !p.is_null() {
            let dev = ComPtr(p);
            device_id(&dev)
        } else {
            None
        }
    };

    let mut result = Vec::new();
    unsafe {
        let enum_fn: unsafe extern "system" fn(*mut c_void, i32, u32, *mut *mut c_void) -> i32 =
            std::mem::transmute(*enumerator.vtable().add(3));
        let mut coll_ptr: *mut c_void = std::ptr::null_mut();
        if enum_fn(enumerator.0, flow, DEVICE_STATE_ACTIVE, &mut coll_ptr) < 0 || coll_ptr.is_null() {
            return fallback_winmm_endpoints(direction, &winmm);
        }
        let coll = ComPtr(coll_ptr);
        let get_count: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
            std::mem::transmute(*coll.vtable().add(3));
        let get_item: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
            std::mem::transmute(*coll.vtable().add(4));
        let mut count = 0u32;
        if get_count(coll.0, &mut count) < 0 {
            return fallback_winmm_endpoints(direction, &winmm);
        }
        for i in 0..count {
            let mut dev_ptr: *mut c_void = std::ptr::null_mut();
            if get_item(coll.0, i, &mut dev_ptr) < 0 || dev_ptr.is_null() {
                continue;
            }
            let dev = ComPtr(dev_ptr);
            let Some(id) = device_id(&dev) else { continue };
            let (name, form_factor) = device_props(&dev);
            if name.is_empty() {
                continue;
            }
            let is_default = default_id.as_deref() == Some(id.as_str());
            let wave_device_id = match_wave_device(&name, &winmm);
            result.push(AudioEndpointInfo {
                id,
                name,
                direction,
                is_default,
                form_factor,
                wave_device_id,
            });
        }
    }
    result.sort_by(|a, b| (!a.is_default).cmp(&!b.is_default).then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase())));
    result
}

fn fallback_winmm_endpoints(direction: EndpointDirection, winmm: &[(u32, String)]) -> Vec<AudioEndpointInfo> {
    let prefix = match direction {
        EndpointDirection::Output => "waveout",
        EndpointDirection::Input => "wavein",
    };
    winmm
        .iter()
        .enumerate()
        .map(|(i, (id, name))| AudioEndpointInfo {
            id: format!("{prefix}:{id}"),
            name: name.clone(),
            direction,
            is_default: i == 0,
            form_factor: None,
            wave_device_id: Some(*id),
        })
        .collect()
}

/// Reads the live system volume of a Windows render endpoint (matched by Core Audio ID, normalized
/// friendly name, or default multimedia render endpoint when `device_selector` is `None` or empty).
/// Falls back cleanly to `EndpointVolume::default()` (0 dB attenuation, 100%) on error.
pub fn read_render_volume(device_selector: Option<&str>) -> EndpointVolume {
    let Ok(_guard) = ComGuard::init() else {
        return EndpointVolume::default();
    };
    let Some(enumerator) = (unsafe { create_enumerator() }) else {
        return EndpointVolume::default();
    };
    let sel = device_selector.map(str::trim).filter(|s| !s.is_empty());

    unsafe {
        if let Some(target) = sel {
            // Try direct Core Audio endpoint ID lookup first (`IMMDeviceEnumerator::GetDevice`, slot 5)
            let wide: Vec<u16> = target.encode_utf16().chain(std::iter::once(0)).collect();
            let get_dev: unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void) -> i32 =
                std::mem::transmute(*enumerator.vtable().add(5));
            let mut dev_ptr: *mut c_void = std::ptr::null_mut();
            if get_dev(enumerator.0, wide.as_ptr(), &mut dev_ptr) >= 0 && !dev_ptr.is_null() {
                let dev = ComPtr(dev_ptr);
                return read_volume_from_device(&dev).unwrap_or_default();
            }

            // Otherwise search active render endpoints by normalized friendly name
            let enum_fn: unsafe extern "system" fn(*mut c_void, i32, u32, *mut *mut c_void) -> i32 =
                std::mem::transmute(*enumerator.vtable().add(3));
            let mut coll_ptr: *mut c_void = std::ptr::null_mut();
            if enum_fn(enumerator.0, 0, DEVICE_STATE_ACTIVE, &mut coll_ptr) >= 0 && !coll_ptr.is_null() {
                let coll = ComPtr(coll_ptr);
                let get_count: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
                    std::mem::transmute(*coll.vtable().add(3));
                let get_item: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                    std::mem::transmute(*coll.vtable().add(4));
                let mut count = 0u32;
                if get_count(coll.0, &mut count) >= 0 {
                    let want = normalize_endpoint_identity(target);
                    for i in 0..count {
                        let mut p: *mut c_void = std::ptr::null_mut();
                        if get_item(coll.0, i, &mut p) >= 0 && !p.is_null() {
                            let dev = ComPtr(p);
                            let (friendly, _) = device_props(&dev);
                            if normalize_endpoint_identity(&friendly) == want {
                                return read_volume_from_device(&dev).unwrap_or_default();
                            }
                        }
                    }
                }
            }
            // Never borrow another device's reading on mismatch (matches windows_endpoint_volume.py)
            return EndpointVolume::default();
        }

        // Default render endpoint (eRender = 0, eMultimedia = 1)
        let get_def: unsafe extern "system" fn(*mut c_void, i32, i32, *mut *mut c_void) -> i32 =
            std::mem::transmute(*enumerator.vtable().add(4));
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        if get_def(enumerator.0, 0, 1, &mut dev_ptr) >= 0 && !dev_ptr.is_null() {
            let dev = ComPtr(dev_ptr);
            return read_volume_from_device(&dev).unwrap_or_default();
        }
    }
    EndpointVolume::default()
}

/// Never fall back to the default speaker when an old device index or missing private headset cannot be found.
pub fn resolve_wave_output_device_id(selector: Option<&str>) -> anyhow::Result<u32> {
    let Some(sel) = selector.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(u32::MAX);
    };
    let endpoints = enumerate_endpoints(EndpointDirection::Output);
    unique_output(&endpoints, sel)
        .and_then(|ep| ep.wave_device_id)
        .ok_or_else(|| {
            AudioDeviceError::new(
                AudioErrorKind::DeviceUnavailable,
                wife_i18n::his()
                    .error(wife_i18n::ErrKey::ErrorSvcOutputDeviceLost)
                    .into_string(),
            )
            .into()
        })
}

pub fn unique_output<'a>(devices: &'a [AudioEndpointInfo], sel: &str) -> Option<&'a AudioEndpointInfo> {
    if sel.starts_with("waveout:") || sel.parse::<u32>().is_ok() { return None; }
    if let Some(ep) = devices.iter().find(|ep| ep.id.eq_ignore_ascii_case(sel)) { return Some(ep); }
    let want = normalize_endpoint_identity(sel);
    let mut matches = devices.iter().filter(|ep| normalize_endpoint_identity(&ep.name) == want);
    let first = matches.next()?;
    matches.next().is_none().then_some(first)
}

// -- Hot-Swap Error Classification, Bounded Backoff & Endpoint Fallback Resolution --

pub const AUDCLNT_E_DEVICE_INVALIDATED: i32 = 0x8889_0004u32 as i32;
pub const AUDCLNT_E_UNSUPPORTED_FORMAT: i32 = 0x8889_0008u32 as i32;
pub const AUDCLNT_E_DEVICE_IN_USE: i32 = 0x8889_000Au32 as i32;
pub const AUDCLNT_E_ENDPOINT_CREATE_FAILED: i32 = 0x8889_000Fu32 as i32;
pub const AUDCLNT_E_SERVICE_NOT_RUNNING: i32 = 0x8889_0010u32 as i32;
pub const AUDCLNT_E_RESOURCES_INVALIDATED: i32 = 0x8889_0026u32 as i32;
pub const E_NOTFOUND_HR: i32 = 0x8007_0490u32 as i32;

pub const MMSYSERR_ERROR: u32 = 1;
pub const MMSYSERR_BADDEVICEID: u32 = 2;
pub const MMSYSERR_ALLOCATED: u32 = 4;
pub const MMSYSERR_INVALHANDLE: u32 = 5;
pub const MMSYSERR_NODRIVER: u32 = 6;
pub const MMSYSERR_NOMEM: u32 = 7;
pub const WAVERR_BADFORMAT: u32 = 32;

/// Classification of Windows audio errors for deterministic hot-swap recovery decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioErrorKind {
    DeviceInvalidated,
    ServiceNotRunning,
    ProfileOrFormatChanged,
    DeviceUnavailable,
    DeviceBusy,
    Fatal,
}

impl AudioErrorKind {
    /// Returns true when releasing the audio client, re-resolving endpoints, and retrying
    /// with bounded backoff is safe and expected to recover once hardware settles.
    pub fn is_recoverable(self) -> bool {
        !matches!(self, Self::Fatal)
    }
}

/// Typed audio device error preserving an [`AudioErrorKind`] even when `message` is localized i18n text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioDeviceError {
    pub kind: AudioErrorKind,
    pub message: String,
}

impl AudioDeviceError {
    pub fn new(kind: AudioErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for AudioDeviceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for AudioDeviceError {}

/// Extracts [`AudioErrorKind`] from any error by checking typed [`AudioDeviceError`] causes first,
/// falling back to ASCII HRESULT/MMRESULT code parsing.
pub fn classify_audio_error(err: &anyhow::Error) -> AudioErrorKind {
    for cause in err.chain() {
        if let Some(dev_err) = cause.downcast_ref::<AudioDeviceError>() {
            return dev_err.kind;
        }
    }
    classify_audio_error_message(&err.to_string())
}

/// Classifies a WASAPI/COM `HRESULT` into an [`AudioErrorKind`].
pub fn classify_wasapi_hresult(hr: i32) -> AudioErrorKind {
    match hr {
        AUDCLNT_E_DEVICE_INVALIDATED | AUDCLNT_E_RESOURCES_INVALIDATED => {
            AudioErrorKind::DeviceInvalidated
        }
        AUDCLNT_E_SERVICE_NOT_RUNNING => AudioErrorKind::ServiceNotRunning,
        AUDCLNT_E_UNSUPPORTED_FORMAT => AudioErrorKind::ProfileOrFormatChanged,
        AUDCLNT_E_ENDPOINT_CREATE_FAILED | E_NOTFOUND_HR => AudioErrorKind::DeviceUnavailable,
        AUDCLNT_E_DEVICE_IN_USE => AudioErrorKind::DeviceBusy,
        _ => AudioErrorKind::Fatal,
    }
}

/// Classifies a WinMM `waveOut*` / `waveIn*` `MMRESULT` code into an [`AudioErrorKind`].
pub fn classify_winmm_result(rc: u32) -> AudioErrorKind {
    match rc {
        MMSYSERR_NODRIVER | MMSYSERR_BADDEVICEID => AudioErrorKind::DeviceUnavailable,
        MMSYSERR_INVALHANDLE | MMSYSERR_ERROR => AudioErrorKind::DeviceInvalidated,
        MMSYSERR_ALLOCATED | MMSYSERR_NOMEM => AudioErrorKind::DeviceBusy,
        WAVERR_BADFORMAT => AudioErrorKind::ProfileOrFormatChanged,
        _ => AudioErrorKind::Fatal,
    }
}

/// Classifies an ASCII error message carrying a hex HRESULT or WinMM code into an [`AudioErrorKind`].
pub fn classify_audio_error_message(msg: &str) -> AudioErrorKind {
    let lower = msg.to_ascii_lowercase();
    if lower.contains("0x88890004") || lower.contains("0x88890026") {
        return AudioErrorKind::DeviceInvalidated;
    }
    if lower.contains("0x88890010") {
        return AudioErrorKind::ServiceNotRunning;
    }
    if lower.contains("0x88890008") {
        return AudioErrorKind::ProfileOrFormatChanged;
    }
    if lower.contains("0x8889000f") || lower.contains("0x80070490") {
        return AudioErrorKind::DeviceUnavailable;
    }
    if lower.contains("0x8889000a") {
        return AudioErrorKind::DeviceBusy;
    }
    if let Some(idx) = lower.find("with code ") {
        let tail = &lower[idx + "with code ".len()..];
        let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(rc) = digits.parse::<u32>() {
            return classify_winmm_result(rc);
        }
    }
    if lower.contains("waveoutwrite failed") || lower.contains("waveoutopen") {
        return AudioErrorKind::DeviceInvalidated;
    }
    AudioErrorKind::Fatal
}

/// Bounded exponential backoff configuration for audio hot-swap recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotSwapBackoffConfig {
    pub initial_ms: u64,
    pub max_ms: u64,
    pub max_attempts: u32,
}

impl Default for HotSwapBackoffConfig {
    fn default() -> Self {
        Self {
            initial_ms: 50,
            max_ms: 1_600,
            max_attempts: 8,
        }
    }
}

/// Deterministic bounded exponential backoff state machine for audio device recovery.
#[derive(Debug, Clone)]
pub struct HotSwapBackoff {
    cfg: HotSwapBackoffConfig,
    attempt: u32,
}

impl HotSwapBackoff {
    pub fn new(cfg: HotSwapBackoffConfig) -> Self {
        Self {
            cfg: HotSwapBackoffConfig {
                initial_ms: cfg.initial_ms.max(1),
                max_ms: cfg.max_ms.max(cfg.initial_ms.max(1)),
                max_attempts: cfg.max_attempts,
            },
            attempt: 0,
        }
    }

    pub fn attempt(&self) -> u32 {
        self.attempt
    }

    pub fn reset(&mut self) {
        self.attempt = 0;
    }

    /// Returns the next bounded backoff duration, or `None` once `max_attempts` is reached.
    pub fn next_delay(&mut self) -> Option<Duration> {
        if self.attempt >= self.cfg.max_attempts {
            return None;
        }
        let shift = self.attempt.min(30);
        let mult = 1u64.checked_shl(shift).unwrap_or(u64::MAX);
        let ms = self
            .cfg
            .initial_ms
            .saturating_mul(mult)
            .min(self.cfg.max_ms);
        self.attempt = self.attempt.saturating_add(1);
        Some(Duration::from_millis(ms))
    }
}

/// Sleeps for `dur` while remaining immediately interruptible by `cancel` or an optional Win32 event `HANDLE`.
/// Returns `true` if the full delay elapsed without cancellation, `false` if interrupted.
pub fn wait_interruptible_with_event(
    dur: Duration,
    cancel: &AtomicBool,
    wake_event: Option<isize>,
) -> bool {
    wait_interruptible_with_flags(dur, cancel, None, wake_event)
}

/// Sleeps for `dur` while remaining interruptible by either `cancel`, an external shutdown flag
/// `external_cancel`, or an optional Win32 event `HANDLE`.
pub fn wait_interruptible_with_flags(
    dur: Duration,
    cancel: &AtomicBool,
    external_cancel: Option<&AtomicBool>,
    wake_event: Option<isize>,
) -> bool {
    let is_cancelled = || {
        cancel.load(Ordering::Acquire)
            || external_cancel.is_some_and(|ext| ext.load(Ordering::Acquire))
    };
    if is_cancelled() {
        return false;
    }
    if dur.is_zero() {
        return true;
    }
    let deadline = Instant::now() + dur;
    if let Some(raw) = wake_event.filter(|&h| h != 0) {
        if external_cancel.is_none() {
            let timeout_ms = dur.as_millis().min(u32::MAX as u128) as u32;
            let rc = unsafe { WaitForSingleObject(raw as HANDLE, timeout_ms) };
            return rc != WAIT_OBJECT_0 && !is_cancelled();
        }
        // Slice event wait into <= 20 ms chunks when an external atomic shutdown flag is attached.
        while !is_cancelled() {
            let now = Instant::now();
            if now >= deadline {
                return true;
            }
            let step = (deadline - now).min(Duration::from_millis(20));
            let rc = unsafe { WaitForSingleObject(raw as HANDLE, step.as_millis().max(1) as u32) };
            if rc == WAIT_OBJECT_0 || is_cancelled() {
                return false;
            }
        }
        return false;
    }
    while !is_cancelled() {
        let now = Instant::now();
        if now >= deadline {
            return true;
        }
        let step = (deadline - now).min(Duration::from_millis(10));
        std::thread::sleep(step);
    }
    false
}

/// How an audio endpoint was matched during initial open or hot-swap recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndpointMatchKind {
    ExactId,
    NormalizedName,
    DeviceFamilyProfileSwitch,
    SystemDefaultFallback,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedEndpoint {
    pub endpoint: AudioEndpointInfo,
    pub match_kind: EndpointMatchKind,
}

fn strip_bluetooth_profile_suffix(inner: &str) -> String {
    let mut s = inner.trim().to_ascii_lowercase();
    for suffix in [" hands-free ag audio", " hands-free", " stereo", " ag audio"] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.trim().to_string();
        }
    }
    s
}

fn device_family_key(name: &str) -> String {
    strip_bluetooth_profile_suffix(&device_part(name))
}

/// Deterministic endpoint resolver supporting exact ID, normalized Bluetooth name,
/// same-headset HFP/A2DP profile switch, and optional Windows default endpoint fallback.
pub fn resolve_endpoint_with_fallback(
    endpoints: &[AudioEndpointInfo],
    preferred_id: Option<&str>,
    preferred_name: Option<&str>,
    allow_default_fallback: bool,
) -> Option<ResolvedEndpoint> {
    if endpoints.is_empty() {
        return None;
    }
    let id_clean = preferred_id
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with("waveout:") && s.parse::<u32>().is_err());
    let name_clean = preferred_name
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with("waveout:") && s.parse::<u32>().is_err());

    if let Some(id) = id_clean {
        if let Some(ep) = endpoints.iter().find(|ep| ep.id.eq_ignore_ascii_case(id)) {
            return Some(ResolvedEndpoint {
                endpoint: ep.clone(),
                match_kind: EndpointMatchKind::ExactId,
            });
        }
    }

    if let Some(name) = name_clean {
        let want = normalize_endpoint_identity(name);
        if !want.is_empty() {
            let mut exact_name = endpoints
                .iter()
                .filter(|ep| normalize_endpoint_identity(&ep.name) == want);
            if let Some(first) = exact_name.next() {
                if exact_name.next().is_none() {
                    return Some(ResolvedEndpoint {
                        endpoint: first.clone(),
                        match_kind: EndpointMatchKind::NormalizedName,
                    });
                }
            }
        }

        // Bluetooth HFP <-> A2DP profile switch on the same physical headset.
        let want_family = device_family_key(name);
        if !want_family.is_empty() {
            let mut fam_matches = endpoints
                .iter()
                .filter(|ep| device_family_key(&ep.name) == want_family);
            if let Some(first) = fam_matches.next() {
                if fam_matches.next().is_none() {
                    return Some(ResolvedEndpoint {
                        endpoint: first.clone(),
                        match_kind: EndpointMatchKind::DeviceFamilyProfileSwitch,
                    });
                }
            }
        }
    }

    let has_explicit_preference = preferred_id.map(str::trim).is_some_and(|s| !s.is_empty())
        || preferred_name.map(str::trim).is_some_and(|s| !s.is_empty());
    if !has_explicit_preference || allow_default_fallback {
        let chosen = endpoints
            .iter()
            .find(|ep| ep.is_default)
            .unwrap_or(&endpoints[0]);
        return Some(ResolvedEndpoint {
            endpoint: chosen.clone(),
            match_kind: EndpointMatchKind::SystemDefaultFallback,
        });
    }
    None
}

/// Resolves a WinMM output device ID and its friendly name for hot-swap recovery, supporting
/// exact Core Audio ID, normalized name, cached friendly-name Bluetooth A2DP <-> HFP profile
/// switches, and optional Windows default fallback.
pub fn resolve_wave_output_device_for_recovery_with_name(
    selector: Option<&str>,
    cached_friendly_name: Option<&str>,
    allow_default_fallback: bool,
) -> anyhow::Result<(u32, Option<String>)> {
    let Some(sel) = selector.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((u32::MAX, None));
    };
    let endpoints = enumerate_endpoints(EndpointDirection::Output);
    let preferred_name = cached_friendly_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(sel);
    let resolved = resolve_endpoint_with_fallback(
        &endpoints,
        Some(sel),
        Some(preferred_name),
        allow_default_fallback,
    );
    if let Some(res) = resolved {
        if let Some(wave_id) = res.endpoint.wave_device_id {
            return Ok((wave_id, Some(res.endpoint.name)));
        }
        if res.match_kind == EndpointMatchKind::SystemDefaultFallback {
            return Ok((u32::MAX, Some(res.endpoint.name)));
        }
    }
    Err(AudioDeviceError::new(
        AudioErrorKind::DeviceUnavailable,
        wife_i18n::his()
            .error(wife_i18n::ErrKey::ErrorSvcOutputDeviceLost)
            .into_string(),
    )
    .into())
}

/// Resolves a WinMM output device ID for hot-swap recovery, supporting normalized names and
/// Bluetooth profile switches while honoring `allow_default_fallback`.
pub fn resolve_wave_output_device_for_recovery(
    selector: Option<&str>,
    allow_default_fallback: bool,
) -> anyhow::Result<u32> {
    resolve_wave_output_device_for_recovery_with_name(selector, None, allow_default_fallback)
        .map(|(id, _)| id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

    #[test]
    fn test_normalize_endpoint_identity_bluetooth_and_repaired() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/wasapi_endpoint_cjk.json")).unwrap();
        let out_find = fx["out_find_my"].as_str().unwrap();
        let out_rep = fx["out_repaired"].as_str().unwrap();
        assert_eq!(
            normalize_endpoint_identity(out_find),
            normalize_endpoint_identity(out_rep)
        );
        assert_eq!(
            normalize_endpoint_identity("Speakers (  Realtek(R)   Audio )"),
            "speakers ( realtek(r) audio )"
        );
    }

    #[test]
    fn test_same_bluetooth_headset_detection() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/wasapi_endpoint_cjk.json")).unwrap();
        let out_find = fx["out_find_my"].as_str().unwrap();
        let in_hf = fx["in_hands_free"].as_str().unwrap();
        let in_rep = fx["in_repaired"].as_str().unwrap();
        let inputs = vec![AudioEndpointInfo {
            id: "in1".into(),
            name: in_hf.into(),
            direction: EndpointDirection::Input,
            is_default: true,
            form_factor: Some(4),
            wave_device_id: Some(0),
        }];
        let outputs = vec![AudioEndpointInfo {
            id: "out1".into(),
            name: out_find.into(),
            direction: EndpointDirection::Output,
            is_default: true,
            form_factor: Some(3),
            wave_device_id: Some(0),
        }];
        assert!(!same_bluetooth_headset(&inputs, &outputs, in_hf, out_find));
        // Exact same inner device name triggers HFP warning
        let inputs2 = vec![AudioEndpointInfo {
            id: "in2".into(),
            name: in_rep.into(),
            direction: EndpointDirection::Input,
            is_default: true,
            form_factor: Some(4),
            wave_device_id: Some(0),
        }];
        assert!(same_bluetooth_headset(&inputs2, &outputs, in_rep, out_find));
    }

    #[test]
    fn test_endpoint_volume_attenuation_clamped_non_positive() {
        let v = EndpointVolume::from_db_range(-12.5, 0.0, Some(45.0), false);
        assert!((v.attenuation_db - (-12.5)).abs() < 1e-6);
        assert_eq!(v.percent, Some(45.0));
        assert!(!v.muted);
        let over = EndpointVolume::from_db_range(2.0, 0.0, Some(100.0), false);
        assert_eq!(over.attenuation_db, 0.0);
    }

    #[test]
    fn test_hotswap_error_classification_wasapi_winmm_and_messages() {
        assert_eq!(
            classify_wasapi_hresult(AUDCLNT_E_DEVICE_INVALIDATED),
            AudioErrorKind::DeviceInvalidated
        );
        assert!(classify_wasapi_hresult(AUDCLNT_E_DEVICE_INVALIDATED).is_recoverable());
        assert_eq!(
            classify_wasapi_hresult(AUDCLNT_E_SERVICE_NOT_RUNNING),
            AudioErrorKind::ServiceNotRunning
        );
        assert_eq!(
            classify_wasapi_hresult(AUDCLNT_E_UNSUPPORTED_FORMAT),
            AudioErrorKind::ProfileOrFormatChanged
        );
        assert_eq!(
            classify_wasapi_hresult(AUDCLNT_E_ENDPOINT_CREATE_FAILED),
            AudioErrorKind::DeviceUnavailable
        );
        assert_eq!(
            classify_wasapi_hresult(AUDCLNT_E_DEVICE_IN_USE),
            AudioErrorKind::DeviceBusy
        );
        assert_eq!(
            classify_wasapi_hresult(AUDCLNT_E_RESOURCES_INVALIDATED),
            AudioErrorKind::DeviceInvalidated
        );
        assert_eq!(classify_wasapi_hresult(-2147024809), AudioErrorKind::Fatal);
        assert!(!classify_wasapi_hresult(-2147024809).is_recoverable());

        assert_eq!(
            classify_winmm_result(MMSYSERR_NODRIVER),
            AudioErrorKind::DeviceUnavailable
        );
        assert_eq!(
            classify_winmm_result(MMSYSERR_BADDEVICEID),
            AudioErrorKind::DeviceUnavailable
        );
        assert_eq!(
            classify_winmm_result(MMSYSERR_INVALHANDLE),
            AudioErrorKind::DeviceInvalidated
        );
        assert_eq!(
            classify_winmm_result(MMSYSERR_ALLOCATED),
            AudioErrorKind::DeviceBusy
        );
        assert_eq!(
            classify_winmm_result(WAVERR_BADFORMAT),
            AudioErrorKind::ProfileOrFormatChanged
        );
        assert_eq!(classify_winmm_result(999), AudioErrorKind::Fatal);

        assert_eq!(
            classify_audio_error_message("IAudioCaptureClient::GetBuffer failed: 0x88890004"),
            AudioErrorKind::DeviceInvalidated
        );
        assert_eq!(
            classify_audio_error_message("IAudioClient::Start failed: 0x88890010"),
            AudioErrorKind::ServiceNotRunning
        );
        assert_eq!(
            classify_audio_error_message("waveOutOpen(device=1) failed with code 6"),
            AudioErrorKind::DeviceUnavailable
        );
        assert_eq!(
            classify_audio_error_message("waveOutOpen(device=1) failed with code 32"),
            AudioErrorKind::ProfileOrFormatChanged
        );
        assert_eq!(
            classify_audio_error_message("unrelated error"),
            AudioErrorKind::Fatal
        );
    }

    #[test]
    fn test_hotswap_backoff_bounded_exponential_and_interruptible_cancel() {
        let mut backoff = HotSwapBackoff::new(HotSwapBackoffConfig {
            initial_ms: 50,
            max_ms: 300,
            max_attempts: 5,
        });
        let delays: Vec<u64> = std::iter::from_fn(|| backoff.next_delay())
            .map(|d| d.as_millis() as u64)
            .collect();
        assert_eq!(delays, vec![50, 100, 200, 300, 300]);
        assert!(backoff.next_delay().is_none());
        assert_eq!(backoff.attempt(), 5);
        backoff.reset();
        assert_eq!(backoff.attempt(), 0);
        assert_eq!(backoff.next_delay(), Some(Duration::from_millis(50)));

        // Pre-cancelled flag returns immediately without waiting
        let cancel = AtomicBool::new(true);
        let t0 = Instant::now();
        assert!(!wait_interruptible_with_event(
            Duration::from_secs(5),
            &cancel,
            None
        ));
        assert!(t0.elapsed() < Duration::from_millis(50));

        // Event wakeup interrupts a long backoff immediately
        let cancel2 = std::sync::Arc::new(AtomicBool::new(false));
        let ev = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!ev.is_null());
        let ev_raw = ev as isize;
        let c2 = std::sync::Arc::clone(&cancel2);
        let waker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            c2.store(true, Ordering::Release);
            unsafe { SetEvent(ev_raw as HANDLE) };
        });
        let t1 = Instant::now();
        let completed =
            wait_interruptible_with_event(Duration::from_secs(5), &cancel2, Some(ev_raw));
        let elapsed = t1.elapsed();
        waker.join().unwrap();
        unsafe { CloseHandle(ev) };
        assert!(!completed);
        assert!(
            elapsed < Duration::from_millis(500),
            "interruptible backoff took too long: {elapsed:?}"
        );
    }

    #[test]
    fn test_resolve_endpoint_with_fallback_exact_normalized_hfp_and_default() {
        let endpoints = vec![
            AudioEndpointInfo {
                id: "{0.0.0.00000000}.{speakers-id}".into(),
                name: "Speakers (Realtek Audio)".into(),
                direction: EndpointDirection::Output,
                is_default: true,
                form_factor: Some(1),
                wave_device_id: Some(0),
            },
            AudioEndpointInfo {
                id: "{0.0.0.00000000}.{airpods-hfp}".into(),
                name: "Headset (2- AirPods Pro 3 Hands-Free - Find My)".into(),
                direction: EndpointDirection::Output,
                is_default: false,
                form_factor: Some(3),
                wave_device_id: Some(1),
            },
        ];

        // 1. Exact ID match
        let r1 = resolve_endpoint_with_fallback(
            &endpoints,
            Some("{0.0.0.00000000}.{airpods-hfp}"),
            None,
            false,
        )
        .unwrap();
        assert_eq!(r1.match_kind, EndpointMatchKind::ExactId);
        assert_eq!(r1.endpoint.wave_device_id, Some(1));

        // 2. Normalized name match ignores "2- " and " - Find My"
        let r2 = resolve_endpoint_with_fallback(
            &endpoints,
            Some("{old-id}"),
            Some("Headset (AirPods Pro 3 Hands-Free)"),
            false,
        )
        .unwrap();
        assert_eq!(r2.match_kind, EndpointMatchKind::NormalizedName);
        assert_eq!(r2.endpoint.id, "{0.0.0.00000000}.{airpods-hfp}");

        // 3. Bluetooth A2DP <-> HFP profile switch matches same headset family
        let r3 = resolve_endpoint_with_fallback(
            &endpoints,
            Some("{old-a2dp-id}"),
            Some("Headphones (AirPods Pro 3 Stereo)"),
            false,
        )
        .unwrap();
        assert_eq!(r3.match_kind, EndpointMatchKind::DeviceFamilyProfileSwitch);
        assert_eq!(r3.endpoint.id, "{0.0.0.00000000}.{airpods-hfp}");

        // 4. Missing private headset stays None when allow_default_fallback is false
        assert!(resolve_endpoint_with_fallback(
            &endpoints,
            Some("{missing-id}"),
            Some("Headphones (Sony WH-1000XM5)"),
            false,
        )
        .is_none());

        // 5. Missing device falls back to Windows default when allow_default_fallback is true
        let r5 = resolve_endpoint_with_fallback(
            &endpoints,
            Some("{missing-id}"),
            Some("Headphones (Sony WH-1000XM5)"),
            true,
        )
        .unwrap();
        assert_eq!(r5.match_kind, EndpointMatchKind::SystemDefaultFallback);
        assert!(r5.endpoint.is_default);

        // 6. No preference selects current Windows default regardless of allow_default_fallback
        let r6 = resolve_endpoint_with_fallback(&endpoints, None, None, false).unwrap();
        assert_eq!(r6.match_kind, EndpointMatchKind::SystemDefaultFallback);
        assert!(r6.endpoint.is_default);

        // 7. GUID-only selector recovers across Bluetooth A2DP <-> HFP profile switch when cached
        //    friendly name is preserved
        let r7 = resolve_endpoint_with_fallback(
            &endpoints,
            Some("{0.0.0.00000000}.{old-a2dp-guid}"),
            Some("Headphones (AirPods Pro 3 Stereo)"),
            false,
        )
        .unwrap();
        assert_eq!(r7.match_kind, EndpointMatchKind::DeviceFamilyProfileSwitch);
        assert_eq!(r7.endpoint.id, "{0.0.0.00000000}.{airpods-hfp}");

        // 8. Nested `(R)` parentheses never collide across unrelated vendors under family match
        let nested_endpoints = vec![AudioEndpointInfo {
            id: "{0.0.0.00000000}.{nvidia-id}".into(),
            name: "Monitor (NVIDIA(R) Audio)".into(),
            direction: EndpointDirection::Output,
            is_default: true,
            form_factor: Some(1),
            wave_device_id: Some(0),
        }];
        assert_eq!(device_part("Speakers (Realtek(R) Audio)"), "realtek(r) audio");
        assert_eq!(device_part("Monitor (NVIDIA(R) Audio)"), "nvidia(r) audio");
        assert!(resolve_endpoint_with_fallback(
            &nested_endpoints,
            Some("{old-realtek-guid}"),
            Some("Speakers (Realtek(R) Audio)"),
            false,
        )
        .is_none());
    }

    #[test]
    fn test_typed_audio_device_error_classifies_localized_errors_as_recoverable() {
        let lost: anyhow::Error = AudioDeviceError::new(
            AudioErrorKind::DeviceUnavailable,
            wife_i18n::his()
                .error(wife_i18n::ErrKey::ErrorSvcOutputDeviceLost)
                .into_string(),
        )
        .into();
        assert_eq!(classify_audio_error(&lost), AudioErrorKind::DeviceUnavailable);
        assert!(classify_audio_error(&lost).is_recoverable());

        let warmup: anyhow::Error = AudioDeviceError::new(
            AudioErrorKind::DeviceInvalidated,
            wife_i18n::his()
                .error(wife_i18n::ErrKey::ErrorSvcAudioWarmupFailed)
                .into_string(),
        )
        .into();
        assert_eq!(
            classify_audio_error(&warmup),
            AudioErrorKind::DeviceInvalidated
        );
        assert!(classify_audio_error(&warmup).is_recoverable());

        // External cancel flag interrupts wait_interruptible_with_flags promptly
        let local_cancel = AtomicBool::new(false);
        let ext_cancel = std::sync::Arc::new(AtomicBool::new(false));
        let ext_c = std::sync::Arc::clone(&ext_cancel);
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            ext_c.store(true, Ordering::Release);
        });
        let t0 = Instant::now();
        let completed = wait_interruptible_with_flags(
            Duration::from_secs(5),
            &local_cancel,
            Some(&ext_cancel),
            None,
        );
        t.join().unwrap();
        assert!(!completed);
        assert!(t0.elapsed() < Duration::from_millis(400));
    }
}
