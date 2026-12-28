//! Layer 1 (`drivers/win32_smtc`): WinRT System Media Transport Controls (SMTC) reader & control leaf driver.
//! Strictly Layer 1: ZERO imports of `senses/`, `outputs/`, `mind_loop/`, or `bootstrap`.

use libloading::{Library, Symbol};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlaybackStatus {
    Closed,
    Opened,
    Changing,
    Stopped,
    Playing,
    Paused,
    Unknown,
}

impl PlaybackStatus {
    pub fn from_winrt(code: i32) -> Self {
        match code {
            0 => Self::Closed,
            1 => Self::Opened,
            2 => Self::Changing,
            3 => Self::Stopped,
            4 => Self::Playing,
            5 => Self::Paused,
            _ => Self::Unknown,
        }
    }

    pub fn is_playing(self) -> bool {
        self == Self::Playing
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaPlaybackType {
    #[default]
    Unknown,
    Music,
    Video,
    Image,
}

impl MediaPlaybackType {
    pub fn from_winrt(code: i32) -> Self {
        match code {
            1 => Self::Music,
            2 => Self::Video,
            3 => Self::Image,
            _ => Self::Unknown,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaSessionDetails {
    #[serde(default)]
    pub playback_type: MediaPlaybackType,
    #[serde(default)]
    pub album_title: String,
    #[serde(default)]
    pub genres: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaSessionInfo {
    pub status: PlaybackStatus,
    pub title: String,
    pub artist: String,
    pub app: String,
}

impl MediaSessionInfo {
    pub fn belongs_to(&self, process: &str) -> bool {
        !self.app.is_empty()
            && normalize_smtc_app_id(&self.app).eq_ignore_ascii_case(&normalize_smtc_app_id(process))
    }
}

pub fn normalize_smtc_app_id(raw: &str) -> String {
    let slash = raw.replace('\\', "/");
    let tail = slash.rsplit('/').next().unwrap_or("");
    let before_bang = tail.split('!').next().unwrap_or(tail);
    let trimmed = if before_bang.to_ascii_lowercase().ends_with(".exe") {
        &before_bang[..before_bang.len() - 4]
    } else {
        before_bang
    };
    trimmed.chars().take(100).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MediaTimelineInfo {
    pub position_secs: f64,
    pub duration_secs: f64,
}

pub trait MediaSessionReader: Send + Sync {
    fn read(&self) -> Option<MediaSessionInfo>;

    fn read_details(&self) -> Option<MediaSessionDetails> {
        None
    }

    fn read_timeline(&self) -> Option<MediaTimelineInfo> {
        None
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

// Verified against Windows SDK `Windows.Media.Control.0.h`:
const IID_SMTC_MANAGER_STATICS: Guid = Guid {
    data1: 0x2050_C4EE,
    data2: 0x11A0,
    data3: 0x57DE,
    data4: [0xAE, 0xD7, 0xC9, 0x7C, 0x70, 0x33, 0x82, 0x45],
};
const IID_IASYNC_INFO: Guid = Guid {
    data1: 0x0000_0036,
    data2: 0x0000,
    data3: 0x0000,
    data4: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
};

struct CombaseApi {
    _lib: Library,
    ro_init: extern "system" fn(i32) -> i32,
    ro_get_activation_factory: extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
    win_create_string: extern "system" fn(*const u16, u32, *mut *mut c_void) -> i32,
    win_delete_string: extern "system" fn(*mut c_void) -> i32,
    win_get_string_raw_buffer: extern "system" fn(*mut c_void, *mut u32) -> *const u16,
}

unsafe impl Send for CombaseApi {}
unsafe impl Sync for CombaseApi {}

impl CombaseApi {
    fn load() -> Option<&'static Self> {
        static API: OnceLock<Option<CombaseApi>> = OnceLock::new();
        API.get_or_init(|| unsafe {
            let lib = Library::new("combase.dll").ok()?;
            let ro_init: Symbol<extern "system" fn(i32) -> i32> = lib.get(b"RoInitialize\0").ok()?;
            let ro_get_activation_factory: Symbol<
                extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
            > = lib.get(b"RoGetActivationFactory\0").ok()?;
            let win_create_string: Symbol<
                extern "system" fn(*const u16, u32, *mut *mut c_void) -> i32,
            > = lib.get(b"WindowsCreateString\0").ok()?;
            let win_delete_string: Symbol<extern "system" fn(*mut c_void) -> i32> =
                lib.get(b"WindowsDeleteString\0").ok()?;
            let win_get_string_raw_buffer: Symbol<
                extern "system" fn(*mut c_void, *mut u32) -> *const u16,
            > = lib.get(b"WindowsGetStringRawBuffer\0").ok()?;
            let api = CombaseApi {
                ro_init: *ro_init,
                ro_get_activation_factory: *ro_get_activation_factory,
                win_create_string: *win_create_string,
                win_delete_string: *win_delete_string,
                win_get_string_raw_buffer: *win_get_string_raw_buffer,
                _lib: lib,
            };
            Some(api)
        })
        .as_ref()
    }

    unsafe fn hstring_to_rust(&self, hs: *mut c_void) -> String {
        if hs.is_null() {
            return String::new();
        }
        let mut len = 0u32;
        let ptr = (self.win_get_string_raw_buffer)(hs, &mut len);
        let out = if ptr.is_null() || len == 0 {
            String::new()
        } else {
            String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len as usize))
        };
        (self.win_delete_string)(hs);
        out
    }
}

pub(crate) struct ComPtr(pub *mut c_void);

impl ComPtr {
    pub(crate) unsafe fn vtable_slot<T: Copy>(&self, idx: usize) -> T {
        let vt = *(self.0 as *const *const *const c_void);
        let fp = *vt.add(idx);
        std::mem::transmute_copy::<*const c_void, T>(&fp)
    }

    pub(crate) unsafe fn query_interface(&self, iid: &Guid) -> Option<ComPtr> {
        let qi: extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
            self.vtable_slot(0);
        let mut out = std::ptr::null_mut();
        if qi(self.0, iid, &mut out) >= 0 && !out.is_null() {
            Some(ComPtr(out))
        } else {
            None
        }
    }
}

impl Drop for ComPtr {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let release: extern "system" fn(*mut c_void) -> u32 = self.vtable_slot(2);
                release(self.0);
            }
        }
    }
}

unsafe fn await_async_operation(op: &ComPtr, timeout: Duration) -> Option<ComPtr> {
    let info = op.query_interface(&IID_IASYNC_INFO)?;
    let get_status: extern "system" fn(*mut c_void, *mut i32) -> i32 = info.vtable_slot(7);
    let start = Instant::now();
    loop {
        let mut status = 0i32;
        if get_status(info.0, &mut status) < 0 {
            return None;
        }
        match status {
            1 => break,        // AsyncStatus::Completed
            2 | 3 => return None, // Canceled / Error
            _ => {
                if start.elapsed() >= timeout {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }
    let get_results: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
        op.vtable_slot(8);
    let mut res = std::ptr::null_mut();
    if get_results(op.0, &mut res) >= 0 && !res.is_null() {
        Some(ComPtr(res))
    } else {
        None
    }
}

unsafe fn await_async_bool(op: &ComPtr, timeout: Duration) -> Option<bool> {
    let info = op.query_interface(&IID_IASYNC_INFO)?;
    let get_status: extern "system" fn(*mut c_void, *mut i32) -> i32 = info.vtable_slot(7);
    let start = Instant::now();
    loop {
        let mut status = 0i32;
        if get_status(info.0, &mut status) < 0 {
            return None;
        }
        match status {
            1 => break,
            2 | 3 => return None,
            _ => {
                if start.elapsed() >= timeout {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }
    let get_results: extern "system" fn(*mut c_void, *mut u8) -> i32 = op.vtable_slot(8);
    let mut res = 0u8;
    if get_results(op.0, &mut res) >= 0 {
        Some(res != 0)
    } else {
        None
    }
}

unsafe fn read_iref_playback_type(iref_ptr: *mut c_void) -> MediaPlaybackType {
    if iref_ptr.is_null() {
        return MediaPlaybackType::Unknown;
    }
    let iref = ComPtr(iref_ptr);
    let get_val: extern "system" fn(*mut c_void, *mut i32) -> i32 = iref.vtable_slot(6);
    let mut code = 0i32;
    if get_val(iref.0, &mut code) >= 0 {
        MediaPlaybackType::from_winrt(code)
    } else {
        MediaPlaybackType::Unknown
    }
}

/// Lightweight native Windows SMTC reader using direct WinRT COM ABI (`combase.dll`).
/// Zero Python runtime, zero subprocesses, and fails closed to `None` when unavailable.
#[derive(Debug, Default)]
pub struct WinRtSmtcReader {
    timeout_ms: u64,
}

impl WinRtSmtcReader {
    pub fn new() -> Self {
        Self { timeout_ms: 1500 }
    }

    unsafe fn open_active_session(
        api: &CombaseApi,
        timeout: Duration,
    ) -> Option<(ComPtr, PlaybackStatus)> {
        let hr_init = (api.ro_init)(1);
        const RPC_E_CHANGED_MODE: i32 = -2147417850;
        if hr_init < 0 && hr_init != RPC_E_CHANGED_MODE {
            return None;
        }
        let class_w: Vec<u16> =
            "Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager"
                .encode_utf16()
                .collect();
        let mut hclass = std::ptr::null_mut();
        if (api.win_create_string)(class_w.as_ptr(), class_w.len() as u32, &mut hclass) < 0 {
            return None;
        }
        let mut factory_ptr = std::ptr::null_mut();
        let hr_fac =
            (api.ro_get_activation_factory)(hclass, &IID_SMTC_MANAGER_STATICS, &mut factory_ptr);
        (api.win_delete_string)(hclass);
        if hr_fac < 0 || factory_ptr.is_null() {
            return None;
        }
        let factory = ComPtr(factory_ptr);
        let req_async: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
            factory.vtable_slot(6);
        let mut op_ptr = std::ptr::null_mut();
        if req_async(factory.0, &mut op_ptr) < 0 || op_ptr.is_null() {
            return None;
        }
        let manager = await_async_operation(&ComPtr(op_ptr), timeout)?;

        let mut chosen: Option<(ComPtr, PlaybackStatus)> = None;
        let get_sessions: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
            manager.vtable_slot(7);
        let mut vec_ptr = std::ptr::null_mut();
        if get_sessions(manager.0, &mut vec_ptr) >= 0 && !vec_ptr.is_null() {
            let vec = ComPtr(vec_ptr);
            let get_size: extern "system" fn(*mut c_void, *mut u32) -> i32 = vec.vtable_slot(7);
            let get_at: extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                vec.vtable_slot(6);
            let mut count = 0u32;
            if get_size(vec.0, &mut count) >= 0 {
                for i in 0..count {
                    let mut s_ptr = std::ptr::null_mut();
                    if get_at(vec.0, i, &mut s_ptr) >= 0 && !s_ptr.is_null() {
                        let s = ComPtr(s_ptr);
                        let st = Self::session_status(&s);
                        if st == PlaybackStatus::Playing {
                            chosen = Some((s, st));
                            break;
                        }
                    }
                }
            }
        }
        if chosen.is_none() {
            let get_cur: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                manager.vtable_slot(6);
            let mut s_ptr = std::ptr::null_mut();
            if get_cur(manager.0, &mut s_ptr) >= 0 && !s_ptr.is_null() {
                let s = ComPtr(s_ptr);
                let st = Self::session_status(&s);
                chosen = Some((s, st));
            }
        }
        chosen
    }

    unsafe fn session_playback_type(session: &ComPtr) -> MediaPlaybackType {
        let get_pb: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
            session.vtable_slot(9);
        let mut pb_ptr = std::ptr::null_mut();
        if get_pb(session.0, &mut pb_ptr) < 0 || pb_ptr.is_null() {
            return MediaPlaybackType::Unknown;
        }
        let pb = ComPtr(pb_ptr);
        let get_pt: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 = pb.vtable_slot(8);
        let mut iref_ptr = std::ptr::null_mut();
        if get_pt(pb.0, &mut iref_ptr) >= 0 {
            read_iref_playback_type(iref_ptr)
        } else {
            MediaPlaybackType::Unknown
        }
    }

    unsafe fn session_status(session: &ComPtr) -> PlaybackStatus {
        let get_pb: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
            session.vtable_slot(9);
        let mut pb_ptr = std::ptr::null_mut();
        if get_pb(session.0, &mut pb_ptr) < 0 || pb_ptr.is_null() {
            return PlaybackStatus::Unknown;
        }
        let pb = ComPtr(pb_ptr);
        let get_status: extern "system" fn(*mut c_void, *mut i32) -> i32 = pb.vtable_slot(7);
        let mut code = -1i32;
        if get_status(pb.0, &mut code) >= 0 {
            PlaybackStatus::from_winrt(code)
        } else {
            PlaybackStatus::Unknown
        }
    }
}

/// Sends a targeted WinRT SMTC command (`play`, `pause`, `play_pause`, `stop`, `next`, `previous`)
/// directly to the active/current Windows media session without injecting global media keystrokes.
pub fn try_smtc_media_control(action: &str) -> anyhow::Result<bool> {
    let slot = match action.trim().to_ascii_lowercase().as_str() {
        "play" => 10usize,
        "pause" => 11usize,
        "stop" => 12usize,
        "next" => 16usize,
        "previous" => 17usize,
        "play_pause" => 20usize,
        _ => return Ok(false),
    };
    let Some(api) = CombaseApi::load() else {
        return Ok(false);
    };
    let timeout = Duration::from_millis(1200);
    unsafe {
        let Some((session, _)) = WinRtSmtcReader::open_active_session(api, timeout) else {
            return Ok(false);
        };
        let invoke: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
            session.vtable_slot(slot);
        let mut op_ptr = std::ptr::null_mut();
        if invoke(session.0, &mut op_ptr) < 0 || op_ptr.is_null() {
            return Ok(false);
        }
        Ok(await_async_bool(&ComPtr(op_ptr), timeout).unwrap_or(false))
    }
}

impl MediaSessionReader for WinRtSmtcReader {
    fn read(&self) -> Option<MediaSessionInfo> {
        let api = CombaseApi::load()?;
        let timeout = Duration::from_millis(self.timeout_ms.max(200));
        unsafe {
            // RO_INIT_MULTITHREADED = 1; RPC_E_CHANGED_MODE (0x80010106) means apartment already initialized.
            let hr_init = (api.ro_init)(1);
            const RPC_E_CHANGED_MODE: i32 = -2147417850;
            if hr_init < 0 && hr_init != RPC_E_CHANGED_MODE {
                return None;
            }
            let class_w: Vec<u16> =
                "Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager"
                    .encode_utf16()
                    .collect();
            let mut hclass = std::ptr::null_mut();
            if (api.win_create_string)(class_w.as_ptr(), class_w.len() as u32, &mut hclass) < 0 {
                return None;
            }
            let mut factory_ptr = std::ptr::null_mut();
            let hr_fac =
                (api.ro_get_activation_factory)(hclass, &IID_SMTC_MANAGER_STATICS, &mut factory_ptr);
            (api.win_delete_string)(hclass);
            if hr_fac < 0 || factory_ptr.is_null() {
                return None;
            }
            let factory = ComPtr(factory_ptr);

            // IGlobalSystemMediaTransportControlsSessionManagerStatics::RequestAsync (slot 6)
            let req_async: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                factory.vtable_slot(6);
            let mut op_ptr = std::ptr::null_mut();
            if req_async(factory.0, &mut op_ptr) < 0 || op_ptr.is_null() {
                return None;
            }
            let manager = await_async_operation(&ComPtr(op_ptr), timeout)?;

            // Pick first Playing session from GetSessions() (slot 7), else GetCurrentSession() (slot 6).
            let mut chosen: Option<(ComPtr, PlaybackStatus)> = None;
            let get_sessions: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                manager.vtable_slot(7);
            let mut vec_ptr = std::ptr::null_mut();
            if get_sessions(manager.0, &mut vec_ptr) >= 0 && !vec_ptr.is_null() {
                let vec = ComPtr(vec_ptr);
                let get_size: extern "system" fn(*mut c_void, *mut u32) -> i32 =
                    vec.vtable_slot(7);
                let get_at: extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                    vec.vtable_slot(6);
                let mut count = 0u32;
                if get_size(vec.0, &mut count) >= 0 {
                    for i in 0..count {
                        let mut s_ptr = std::ptr::null_mut();
                        if get_at(vec.0, i, &mut s_ptr) >= 0 && !s_ptr.is_null() {
                            let s = ComPtr(s_ptr);
                            let st = Self::session_status(&s);
                            if st == PlaybackStatus::Playing {
                                chosen = Some((s, st));
                                break;
                            }
                        }
                    }
                }
            }
            if chosen.is_none() {
                let get_cur: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                    manager.vtable_slot(6);
                let mut s_ptr = std::ptr::null_mut();
                if get_cur(manager.0, &mut s_ptr) >= 0 && !s_ptr.is_null() {
                    let s = ComPtr(s_ptr);
                    let st = Self::session_status(&s);
                    chosen = Some((s, st));
                }
            }
            let (session, status) = chosen?;

            // SourceAppUserModelId (slot 6)
            let get_app: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                session.vtable_slot(6);
            let mut happ = std::ptr::null_mut();
            let app = if get_app(session.0, &mut happ) >= 0 {
                normalize_smtc_app_id(&api.hstring_to_rust(happ))
            } else {
                String::new()
            };

            // TryGetMediaPropertiesAsync (slot 7)
            let get_props_async: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                session.vtable_slot(7);
            let mut props_op = std::ptr::null_mut();
            if get_props_async(session.0, &mut props_op) < 0 || props_op.is_null() {
                return Some(MediaSessionInfo {
                    status,
                    title: String::new(),
                    artist: String::new(),
                    app,
                });
            }
            let props = await_async_operation(&ComPtr(props_op), timeout)?;

            let get_title: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                props.vtable_slot(6);
            let get_album_artist: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                props.vtable_slot(8);
            let get_artist: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                props.vtable_slot(9);

            let mut htitle = std::ptr::null_mut();
            let title: String = if get_title(props.0, &mut htitle) >= 0 {
                api.hstring_to_rust(htitle).chars().take(300).collect()
            } else {
                String::new()
            };
            let mut hartist = std::ptr::null_mut();
            let mut artist = if get_artist(props.0, &mut hartist) >= 0 {
                api.hstring_to_rust(hartist)
            } else {
                String::new()
            };
            if artist.is_empty() {
                let mut haa = std::ptr::null_mut();
                if get_album_artist(props.0, &mut haa) >= 0 {
                    artist = api.hstring_to_rust(haa);
                }
            }
            let artist: String = artist.chars().take(200).collect();

            Some(MediaSessionInfo {
                status,
                title,
                artist,
                app,
            })
        }
    }

    fn read_details(&self) -> Option<MediaSessionDetails> {
        let api = CombaseApi::load()?;
        let timeout = Duration::from_millis(self.timeout_ms.max(200));
        unsafe {
            let (session, _) = Self::open_active_session(api, timeout)?;
            let pb_type_info = Self::session_playback_type(&session);
            let get_props_async: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                session.vtable_slot(7);
            let mut props_op = std::ptr::null_mut();
            if get_props_async(session.0, &mut props_op) < 0 || props_op.is_null() {
                return Some(MediaSessionDetails {
                    playback_type: pb_type_info,
                    album_title: String::new(),
                    genres: Vec::new(),
                });
            }
            let props = await_async_operation(&ComPtr(props_op), timeout)?;

            let get_album: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                props.vtable_slot(10);
            let mut halbum = std::ptr::null_mut();
            let album_title: String = if get_album(props.0, &mut halbum) >= 0 {
                api.hstring_to_rust(halbum).chars().take(200).collect()
            } else {
                String::new()
            };

            let get_genres: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                props.vtable_slot(12);
            let mut genres_ptr = std::ptr::null_mut();
            let mut genres = Vec::new();
            if get_genres(props.0, &mut genres_ptr) >= 0 && !genres_ptr.is_null() {
                let vec = ComPtr(genres_ptr);
                let get_at: extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                    vec.vtable_slot(6);
                let get_size: extern "system" fn(*mut c_void, *mut u32) -> i32 =
                    vec.vtable_slot(7);
                let mut count = 0u32;
                if get_size(vec.0, &mut count) >= 0 {
                    for i in 0..count.min(8) {
                        let mut hg = std::ptr::null_mut();
                        if get_at(vec.0, i, &mut hg) >= 0 {
                            let g = api.hstring_to_rust(hg).trim().to_string();
                            if !g.is_empty() {
                                genres.push(g);
                            }
                        }
                    }
                }
            }

            let get_pt: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                props.vtable_slot(14);
            let mut pt_ref = std::ptr::null_mut();
            let prop_type = if get_pt(props.0, &mut pt_ref) >= 0 {
                read_iref_playback_type(pt_ref)
            } else {
                MediaPlaybackType::Unknown
            };
            let playback_type = if prop_type != MediaPlaybackType::Unknown {
                prop_type
            } else {
                pb_type_info
            };

            Some(MediaSessionDetails {
                playback_type,
                album_title,
                genres,
            })
        }
    }

    fn read_timeline(&self) -> Option<MediaTimelineInfo> {
        let api = CombaseApi::load()?;
        let timeout = Duration::from_millis(self.timeout_ms.max(200));
        unsafe {
            let hr_init = (api.ro_init)(1);
            const RPC_E_CHANGED_MODE: i32 = -2147417850;
            if hr_init < 0 && hr_init != RPC_E_CHANGED_MODE {
                return None;
            }
            let class_w: Vec<u16> =
                "Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager"
                    .encode_utf16()
                    .collect();
            let mut hclass = std::ptr::null_mut();
            if (api.win_create_string)(class_w.as_ptr(), class_w.len() as u32, &mut hclass) < 0 {
                return None;
            }
            let mut factory_ptr = std::ptr::null_mut();
            let hr_fac =
                (api.ro_get_activation_factory)(hclass, &IID_SMTC_MANAGER_STATICS, &mut factory_ptr);
            (api.win_delete_string)(hclass);
            if hr_fac < 0 || factory_ptr.is_null() {
                return None;
            }
            let factory = ComPtr(factory_ptr);
            let req_async: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                factory.vtable_slot(6);
            let mut op_ptr = std::ptr::null_mut();
            if req_async(factory.0, &mut op_ptr) < 0 || op_ptr.is_null() {
                return None;
            }
            let manager = await_async_operation(&ComPtr(op_ptr), timeout)?;

            let mut chosen: Option<ComPtr> = None;
            let get_sessions: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                manager.vtable_slot(7);
            let mut vec_ptr = std::ptr::null_mut();
            if get_sessions(manager.0, &mut vec_ptr) >= 0 && !vec_ptr.is_null() {
                let vec = ComPtr(vec_ptr);
                let get_size: extern "system" fn(*mut c_void, *mut u32) -> i32 =
                    vec.vtable_slot(7);
                let get_at: extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                    vec.vtable_slot(6);
                let mut count = 0u32;
                if get_size(vec.0, &mut count) >= 0 {
                    for i in 0..count {
                        let mut s_ptr = std::ptr::null_mut();
                        if get_at(vec.0, i, &mut s_ptr) >= 0 && !s_ptr.is_null() {
                            let s = ComPtr(s_ptr);
                            if Self::session_status(&s) == PlaybackStatus::Playing {
                                chosen = Some(s);
                                break;
                            }
                        }
                    }
                }
            }
            if chosen.is_none() {
                let get_cur: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                    manager.vtable_slot(6);
                let mut s_ptr = std::ptr::null_mut();
                if get_cur(manager.0, &mut s_ptr) >= 0 && !s_ptr.is_null() {
                    chosen = Some(ComPtr(s_ptr));
                }
            }
            let session = chosen?;

            // IGlobalSystemMediaTransportControlsSession::GetTimelineProperties (slot 8)
            let get_tl: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                session.vtable_slot(8);
            let mut tl_ptr = std::ptr::null_mut();
            if get_tl(session.0, &mut tl_ptr) < 0 || tl_ptr.is_null() {
                return None;
            }
            let tl = ComPtr(tl_ptr);
            // StartTime (6), EndTime (7), Position (10) in 100ns TimeSpan ticks
            let get_end: extern "system" fn(*mut c_void, *mut i64) -> i32 = tl.vtable_slot(7);
            let get_pos: extern "system" fn(*mut c_void, *mut i64) -> i32 = tl.vtable_slot(10);
            let mut end_ticks: i64 = 0;
            let mut pos_ticks: i64 = 0;
            if get_pos(tl.0, &mut pos_ticks) < 0 {
                return None;
            }
            let _ = get_end(tl.0, &mut end_ticks);
            let position_secs = (pos_ticks.max(0) as f64) / 10_000_000.0;
            let duration_secs = (end_ticks.max(0) as f64) / 10_000_000.0;
            Some(MediaTimelineInfo {
                position_secs,
                duration_secs,
            })
        }
    }
}

pub struct MockMediaReader {
    current: Mutex<Option<MediaSessionInfo>>,
    details: Mutex<Option<MediaSessionDetails>>,
    timeline: Mutex<Option<MediaTimelineInfo>>,
}

impl MockMediaReader {
    pub fn new(initial: Option<MediaSessionInfo>) -> Self {
        Self {
            current: Mutex::new(initial),
            details: Mutex::new(None),
            timeline: Mutex::new(None),
        }
    }

    pub fn set(&self, session: Option<MediaSessionInfo>) {
        *self.current.lock() = session;
    }

    pub fn set_details(&self, details: Option<MediaSessionDetails>) {
        *self.details.lock() = details;
    }

    pub fn set_timeline(&self, timeline: Option<MediaTimelineInfo>) {
        *self.timeline.lock() = timeline;
    }
}

impl MediaSessionReader for MockMediaReader {
    fn read(&self) -> Option<MediaSessionInfo> {
        self.current.lock().clone()
    }

    fn read_details(&self) -> Option<MediaSessionDetails> {
        self.details.lock().clone()
    }

    fn read_timeline(&self) -> Option<MediaTimelineInfo> {
        *self.timeline.lock()
    }
}
