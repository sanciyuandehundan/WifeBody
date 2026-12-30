//! Layer 1 (`drivers/vram_nvml`): NVML / DXGI GPU VRAM watcher & auto-switcher (`Daily144K <-> Game40K`).
//! Strictly Layer 1: imports ONLY Layer 0 (`engines/`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex as StdMutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use wife_core::config::WifeConfig;
use wife_infer::vram_guard::{TierResidency, DAILY_FREE_BYTES, GAME_FREE_BYTES};
use wife_mind::brain::BrainClient;

use crate::models::traits::SERVICES_SPEC_TOML;

/// Single-source VRAM timing specification parsed from `[vram]` in `resources/runtime_spec.toml`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VramSpec {
    pub switch_cooldown_secs: f64,
    pub game_enter_secs: f64,
    pub pressure_enter_secs: f64,
    pub recover_hold_secs: f64,
    pub poll_interval_secs: f64,
}

impl VramSpec {
    pub fn parse_toml(raw: &str) -> Self {
        let mut section = String::new();
        let mut switch_cooldown_secs = 30.0;
        let mut game_enter_secs = 8.0;
        let mut pressure_enter_secs = 12.0;
        let mut recover_hold_secs = 25.0;
        let mut poll_interval_secs = 5.0;
        for raw_line in raw.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_string();
                continue;
            }
            if section != "vram" {
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                let key = k.trim();
                let parsed = v.trim().trim_matches('"').parse::<f64>().ok().filter(|x| x.is_finite());
                if let Some(val) = parsed {
                    match key {
                        "switch_cooldown_secs" => switch_cooldown_secs = val.max(0.0),
                        "game_enter_secs" => game_enter_secs = val.max(0.0),
                        "pressure_enter_secs" => pressure_enter_secs = val.max(0.0),
                        "recover_hold_secs" => recover_hold_secs = val.max(0.0),
                        "poll_interval_secs" => poll_interval_secs = val.max(0.1),
                        _ => {}
                    }
                }
            }
        }
        Self {
            switch_cooldown_secs,
            game_enter_secs,
            pressure_enter_secs,
            recover_hold_secs,
            poll_interval_secs,
        }
    }

    pub fn global() -> &'static Self {
        static SPEC: OnceLock<VramSpec> = OnceLock::new();
        SPEC.get_or_init(|| Self::parse_toml(SERVICES_SPEC_TOML))
    }
}

type WakePair = (StdMutex<u64>, Condvar);

fn new_wake_pair() -> Arc<WakePair> {
    Arc::new((StdMutex::new(0), Condvar::new()))
}

fn current_wake_gen(wake: &WakePair) -> u64 {
    wake.0.lock().map(|g| *g).unwrap_or(0)
}

fn signal_wake(wake: &WakePair) {
    if let Ok(mut guard) = wake.0.lock() {
        *guard = guard.wrapping_add(1);
    }
    wake.1.notify_all();
}

fn interruptible_sleep(
    stop: &AtomicBool,
    wake: &WakePair,
    seen_gen: u64,
    interval: Duration,
) {
    if stop.load(Ordering::Acquire) || interval.is_zero() {
        return;
    }
    if let Ok(guard) = wake.0.lock() {
        let _ = wake.1.wait_timeout_while(guard, interval, |gen| {
            !stop.load(Ordering::Acquire) && *gen == seen_gen
        });
    }
}

fn signal_stop(stop: &AtomicBool, wake: &WakePair) {
    stop.store(true, Ordering::Release);
    signal_wake(wake);
}

const MIB: usize = 1 << 20;
const DAILY_FREE_MIB: u64 = (DAILY_FREE_BYTES / MIB) as u64;
const GAME_FREE_MIB: u64 = (GAME_FREE_BYTES / MIB) as u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierBudget {
    pub driver_free_mib: u64,
    pub estimated_resident_mib: Option<u64>,
    pub projected_free_mib: u64,
    pub required_free_mib: u64,
}

impl TierBudget {
    pub fn fits(self) -> bool {
        self.projected_free_mib >= self.required_free_mib
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramModeSetting {
    Auto,
    Full,
    Low,
}

impl VramModeSetting {
    pub fn from_config(cfg: &WifeConfig) -> anyhow::Result<Self> {
        match cfg.vram_mode()? {
            "low" => Ok(Self::Low),
            "full" => Ok(Self::Full),
            "auto" => Ok(Self::Auto),
            other => anyhow::bail!("unsupported vram_mode '{other}'"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Full => "full",
            Self::Low => "low",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VramSample {
    pub in_game: bool,
    pub free_mib: Option<u64>,
    pub total_mib: Option<u64>,
    /// VRAM used by Wife itself (main process plus managed children); `None` if per-process data is unavailable.
    pub own_mib: Option<u64>,
}

impl VramSample {
    /// Only release pages the runner will actually replace. Round claims up
    /// and releases down, even when the driver reports less than a nominal card.
    pub fn budget(self, plan: TierResidency, low: bool) -> Option<TierBudget> {
        self.budget_with_offload(plan, 0, low)
    }

    /// Three-tier residency budget helper that also accounts for the fixed small VRAM
    /// double-buffered ProMoE staging slab (`offload_staging_bytes`) active in Game mode,
    /// while Tier-2 clean offload experts stay in Pinned RAM (0 VRAM) and Tier-0 pruned dead
    /// experts occupy 0 VRAM and 0 Pinned RAM.
    pub fn budget_with_offload(
        self,
        plan: TierResidency,
        offload_staging_bytes: usize,
        low: bool,
    ) -> Option<TierBudget> {
        let total = self.total_mib?;
        let free = self.free_mib?.min(total);
        let mapped = (plan.mapped_bytes / MIB) as u64;
        let target_bytes = if low {
            plan.game_bytes.saturating_add(offload_staging_bytes)
        } else {
            plan.daily_bytes
        };
        let target = target_bytes.div_ceil(MIB) as u64;
        let used = total - free;
        let own = self.own_mib.map(|own| own.min(used));
        let reclaim = mapped.min(own.unwrap_or(used));
        let estimated_resident_mib = own.map(|n| n - reclaim + target);
        Some(TierBudget {
            driver_free_mib: free,
            estimated_resident_mib,
            projected_free_mib: (free + reclaim).saturating_sub(target),
            required_free_mib: if low { GAME_FREE_MIB } else { DAILY_FREE_MIB },
        })
    }

    /// Total VRAM in use (Wife plus external processes).
    pub fn total_used_mib(&self) -> Option<u64> {
        Some(self.total_mib?.saturating_sub(self.free_mib?))
    }

    /// Actual VRAM used by external processes = total minus Wife.
    pub fn external_mib(&self) -> Option<u64> {
        Some(self.total_used_mib()?.saturating_sub(self.own_mib?))
    }

    /// VRAM available to Wife excluding its own usage = total VRAM minus external usage (independent of Wife's current footprint).
    pub fn available_for_wife_mib(&self) -> Option<u64> {
        Some(self.total_mib?.saturating_sub(self.external_mib()?))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramSwitchDecision {
    pub low_vram: bool,
    pub reason: &'static str,
}

/// Pure headless state machine for automatic / manual VRAM mode switching
/// with hysteresis, debounce, cooldown, and safe turn-boundary execution.
#[derive(Debug, Clone)]
pub struct VramAutoSwitcher {
    setting: VramModeSetting,
    current_low: bool,
    residency: Option<TierResidency>,
    observed_daily_mib: Option<u64>,
    last_switch_at: Option<f64>,
    game_since: Option<f64>,
    pressure_since: Option<f64>,
    recover_since: Option<f64>,
}

impl VramAutoSwitcher {
    pub fn new(setting: VramModeSetting, initial_low: bool) -> Self {
        Self {
            setting,
            current_low: initial_low,
            residency: None,
            observed_daily_mib: None,
            last_switch_at: None,
            game_since: None,
            pressure_since: None,
            recover_since: None,
        }
    }

    /// Computes the initial VRAM tier at startup before loading GPU models.
    pub fn initial_low_vram(setting: VramModeSetting, sample: VramSample) -> bool {
        match setting {
            VramModeSetting::Low => true,
            VramModeSetting::Full => false,
            VramModeSetting::Auto => {
                sample.in_game || sample.free_mib.is_some_and(|free| free < DAILY_FREE_MIB)
            }
        }
    }

    pub fn observe_residency(&mut self, plan: TierResidency) {
        self.residency = Some(plan);
    }

    fn daily_fits(&self, sample: VramSample) -> Option<bool> {
        let free = sample.free_mib?;
        if let Some(plan) = self.residency {
            return sample.budget(plan, false).map(TierBudget::fits);
        }
        // Without runner geometry a previously observed Daily footprint is a
        // lower bound for admission. Missing telemetry cannot authorize recovery.
        match self.observed_daily_mib {
            Some(daily) => Some(sample.available_for_wife_mib().unwrap_or(free)
                >= daily.saturating_add(DAILY_FREE_MIB)),
            None if self.current_low => None,
            None => Some(free >= DAILY_FREE_MIB),
        }
    }

    pub fn setting(&self) -> VramModeSetting {
        self.setting
    }

    pub fn current_low(&self) -> bool {
        self.current_low
    }

    pub fn set_setting(&mut self, setting: VramModeSetting) {
        if self.setting == setting { return; }
        self.setting = setting;
        self.game_since = None;
        self.pressure_since = None;
        self.recover_since = None;
    }

    fn in_cooldown(&self, now: f64) -> bool {
        let cooldown = VramSpec::global().switch_cooldown_secs;
        self.last_switch_at
            .is_some_and(|last| now - last < cooldown)
    }

    /// Evaluates whether a VRAM mode transition should occur without mutating `current_low`.
    /// Call `commit_switch` once the actual server/TTS switch completes.
    pub fn evaluate(&mut self, sample: VramSample, now: f64) -> Option<VramSwitchDecision> {
        match self.setting {
            VramModeSetting::Full => {
                self.game_since = None;
                self.pressure_since = None;
                self.recover_since = None;
                self.current_low.then_some(VramSwitchDecision {
                    low_vram: false,
                    reason: "manual_full",
                })
            }
            VramModeSetting::Low => {
                self.game_since = None;
                self.pressure_since = None;
                self.recover_since = None;
                (!self.current_low).then_some(VramSwitchDecision {
                    low_vram: true,
                    reason: "manual_low",
                })
            }
            VramModeSetting::Auto => {
                if !self.current_low {
                    self.recover_since = None;
                    if sample.in_game {
                        self.game_since.get_or_insert(now);
                    } else {
                        self.game_since = None;
                    }
                    if let Some(own) = sample.own_mib {
                        self.observed_daily_mib = Some(own);
                    }
                    let pressure = sample.free_mib.is_some_and(|free| free < DAILY_FREE_MIB)
                        || self.daily_fits(sample) == Some(false);
                    if pressure {
                        self.pressure_since.get_or_insert(now);
                    } else {
                        self.pressure_since = None;
                    }
                    if self.in_cooldown(now) {
                        return None;
                    }
                    let spec = VramSpec::global();
                    if self
                        .game_since
                        .is_some_and(|since| now - since >= spec.game_enter_secs)
                    {
                        return Some(VramSwitchDecision {
                            low_vram: true,
                            reason: "game_detected",
                        });
                    }
                    if self
                        .pressure_since
                        .is_some_and(|since| now - since >= spec.pressure_enter_secs)
                    {
                        return Some(VramSwitchDecision {
                            low_vram: true,
                            reason: "vram_pressure",
                        });
                    }
                    None
                } else {
                    self.game_since = None;
                    self.pressure_since = None;
                    let vram_ok = sample.free_mib.is_some_and(|free| free >= GAME_FREE_MIB)
                        && self.daily_fits(sample) == Some(true);
                    if !sample.in_game && vram_ok {
                        self.recover_since.get_or_insert(now);
                    } else {
                        self.recover_since = None;
                    }
                    if self.in_cooldown(now) {
                        return None;
                    }
                    if self
                        .recover_since
                        .is_some_and(|since| now - since >= VramSpec::global().recover_hold_secs)
                    {
                        return Some(VramSwitchDecision {
                            low_vram: false,
                            reason: "vram_idle_recovered",
                        });
                    }
                    None
                }
            }
        }
    }

    pub fn commit_switch(&mut self, low_vram: bool, now: f64) {
        self.current_low = low_vram;
        self.last_switch_at = Some(now);
        self.game_since = None;
        self.pressure_since = None;
        self.recover_since = None;
    }

    pub fn record_attempt_failed(&mut self, now: f64) {
        self.last_switch_at = Some(now);
    }

    /// Convenience helper for headless polling/testing: evaluates and commits only when `!busy`.
    pub fn poll(&mut self, sample: VramSample, now: f64, busy: bool) -> Option<VramSwitchDecision> {
        let decision = self.evaluate(sample, now)?;
        if busy {
            return None;
        }
        self.commit_switch(decision.low_vram, now);
        Some(decision)
    }
}

/// Zero-subprocess Win32 NVML query returning `(free_mib, total_mib)` for GPU 0 (<0.1ms, no window).
#[cfg(windows)]
pub(crate) fn query_nvidia_vram_mib_public() -> Option<(u64, u64, Option<String>)> {
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::FreeLibrary;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    #[repr(C)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }

    type NvmlInitV2 = unsafe extern "C" fn() -> i32;
    type NvmlShutdown = unsafe extern "C" fn() -> i32;
    type NvmlDeviceGetHandleByIndexV2 = unsafe extern "C" fn(u32, *mut *mut c_void) -> i32;
    type NvmlDeviceGetMemoryInfo = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> i32;

    unsafe {
        let mut lib = std::ptr::null_mut();
        for candidate in [
            "nvml.dll",
            r"C:\Windows\System32\nvml.dll",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        ] {
            let wide: Vec<u16> = candidate.encode_utf16().chain(std::iter::once(0)).collect();
            let handle = LoadLibraryW(wide.as_ptr());
            if !handle.is_null() {
                lib = handle;
                break;
            }
        }
        if lib.is_null() {
            return None;
        }

        let p_init = GetProcAddress(lib, b"nvmlInit_v2\0".as_ptr());
        let p_shutdown = GetProcAddress(lib, b"nvmlShutdown\0".as_ptr());
        let p_handle = GetProcAddress(lib, b"nvmlDeviceGetHandleByIndex_v2\0".as_ptr());
        let p_mem = GetProcAddress(lib, b"nvmlDeviceGetMemoryInfo\0".as_ptr());

        let result = if let (Some(f_init), Some(f_shutdown), Some(f_handle), Some(f_mem)) =
            (p_init, p_shutdown, p_handle, p_mem)
        {
            let init: NvmlInitV2 = std::mem::transmute(f_init);
            let shutdown: NvmlShutdown = std::mem::transmute(f_shutdown);
            let get_handle: NvmlDeviceGetHandleByIndexV2 = std::mem::transmute(f_handle);
            let get_mem: NvmlDeviceGetMemoryInfo = std::mem::transmute(f_mem);

            if init() == 0 {
                let mut dev: *mut c_void = std::ptr::null_mut();
                let out = if get_handle(0, &mut dev) == 0 && !dev.is_null() {
                    let mut mem = NvmlMemory {
                        total: 0,
                        free: 0,
                        used: 0,
                    };
                    if get_mem(dev, &mut mem) == 0 && mem.total > 0 {
                        let luid = GetProcAddress(lib, b"nvmlDeviceGetUUID\0".as_ptr()).and_then(|symbol| {
                            let get_uuid: unsafe extern "C" fn(*mut c_void,*mut i8,u32) -> i32 = std::mem::transmute(symbol);
                            let mut buf = [0i8; 96];
                            if get_uuid(dev, buf.as_mut_ptr(), 95) != 0 { return None; }
                            let uuid = std::ffi::CStr::from_ptr(buf.as_ptr()).to_str().ok()?;
                            crate::models::gpu_mem::adapter_luid(uuid)
                        });
                        Some((mem.free >> 20, mem.total >> 20, luid))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let _ = shutdown();
                out
            } else {
                None
            }
        } else {
            None
        };

        let _ = FreeLibrary(lib);
        result
    }
}

#[cfg(not(windows))]
pub(crate) fn query_nvidia_vram_mib_public() -> Option<(u64, u64, Option<String>)> {
    None
}

fn detect_running_game() -> bool {
    #[cfg(windows)]
    {
        let fg = crate::drivers::win32_window::foreground_window();
        if fg.pid == 0 || fg.process.is_empty() {
            return false;
        }
        let cls = crate::drivers::win32_window::fast_path_process_classification(&fg.process);
        let known = crate::drivers::win32_window::has_game_binary_layout(&fg.process);
        cls.as_ref()
            .map_or(known, |c| c.is_game && !c.is_sensitive_privacy)
    }
    #[cfg(not(windows))]
    false
}

pub fn sample_vram_and_game() -> VramSample {
    let in_game = detect_running_game();
    let (free_mib, total_mib, luid) = match query_nvidia_vram_mib_public() {
        Some((free, total, luid)) => (Some(free), Some(total), luid),
        None => (None, None, None),
    };
    let own_mib = match (free_mib, total_mib, luid) {
        #[cfg(windows)]
        (Some(free), Some(total), Some(luid)) => {
            crate::models::gpu_mem::wife_own_vram_mib(total.saturating_sub(free), &luid)
        }
        _ => None,
    };
    VramSample {
        in_game,
        free_mib,
        total_mib,
        own_mib,
    }
}

/// Typed configuration for `VramModeWatcher::start_with_config` (<= 5 fields, zero positional bools).
pub struct VramWatcherConfig {
    pub brain: Arc<dyn BrainClient>,
    pub setting: VramModeSetting,
    /// Optional safe turn-boundary guard; when `true`, tier switches defer until the active turn completes.
    /// Evaluated dynamically so character switches always query the active session's busy state.
    pub is_busy: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    /// Callback invoked on initial tier probe and after every committed VRAM tier switch
    /// so `ContinuousMind` keeps `ContextEpochState::tier` strictly synchronized.
    pub on_tier_changed: Option<Arc<dyn Fn(bool) + Send + Sync>>,
    /// Optional custom VRAM sampler (defaults to live NVML + Win32 game probe).
    pub sampler: Option<Arc<dyn Fn() -> VramSample + Send + Sync>>,
}

/// Pure Layer-1 VRAM mode watcher calling `BrainClient::set_vram_mode` cleanly (0 upper imports).
pub struct VramModeWatcher {
    switcher: Arc<Mutex<VramAutoSwitcher>>,
    stop: Arc<AtomicBool>,
    wake: Arc<WakePair>,
    worker: Mutex<Option<JoinHandle<()>>>,
    brain: Arc<dyn BrainClient>,
    is_busy: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    on_tier_changed: Option<Arc<dyn Fn(bool) + Send + Sync>>,
    sampler: Arc<dyn Fn() -> VramSample + Send + Sync>,
}

fn evaluate_live(
    switcher: &Mutex<VramAutoSwitcher>,
    brain: &dyn BrainClient,
    sample: VramSample,
    now: f64,
) -> Option<VramSwitchDecision> {
    let plan = brain.tier_residency();
    let mut state = switcher.lock();
    if let Some(plan) = plan {
        state.observe_residency(plan);
        for low in [false, true] {
            if let Some(budget) = sample.budget(plan, low) {
                tracing::debug!(?budget, low, "VRAM tier budget");
            }
        }
    }
    if state.current_low() && sample.free_mib.is_some_and(|free| free < GAME_FREE_MIB) {
        tracing::warn!(?sample, "Game VRAM reserve below target");
    }
    state.evaluate(sample, now)
}

impl VramModeWatcher {
    /// Start watcher with default NVML/game sampler and live startup game probe.
    pub fn start(brain: Arc<dyn BrainClient>, setting: VramModeSetting) -> Self {
        Self::start_with_config(VramWatcherConfig {
            brain,
            setting,
            is_busy: None,
            on_tier_changed: None,
            sampler: None,
        })
    }

    /// Start watcher with full typed configuration: probes startup game/VRAM state immediately,
    /// enforces safe turn boundaries via `is_busy`, and notifies `on_tier_changed` on every tier change.
    pub fn start_with_config(cfg: VramWatcherConfig) -> Self {
        let sampler: Arc<dyn Fn() -> VramSample + Send + Sync> = cfg
            .sampler
            .unwrap_or_else(|| Arc::new(sample_vram_and_game));
        let initial_sample = sampler();
        let plan = cfg.brain.tier_residency();
        let mut initial_low = plan.is_some_and(|plan| plan.in_game);
        let requested_low = VramAutoSwitcher::initial_low_vram(cfg.setting, initial_sample)
            || (cfg.setting == VramModeSetting::Auto && initial_low);
        if requested_low != initial_low
            && !cfg.is_busy.as_ref().is_some_and(|busy| busy())
        {
            match cfg.brain.set_vram_mode(requested_low) {
                Ok(()) => initial_low = requested_low,
                Err(e) => tracing::warn!("Initial VRAM switch failed: {e}"),
            }
        }
        if let Some(ref cb) = cfg.on_tier_changed {
            cb(initial_low);
        }

        let mut initial = VramAutoSwitcher::new(cfg.setting, initial_low);
        if let Some(plan) = cfg.brain.tier_residency() {
            initial.observe_residency(plan);
        }
        let switcher = Arc::new(Mutex::new(initial));
        let stop = Arc::new(AtomicBool::new(false));
        let wake = new_wake_pair();
        let sw_c = Arc::clone(&switcher);
        let stop_c = Arc::clone(&stop);
        let wake_c = Arc::clone(&wake);
        let brain_c = Arc::clone(&cfg.brain);
        let busy_c = cfg.is_busy.clone();
        let on_tier_c = cfg.on_tier_changed.clone();
        let sampler_c = Arc::clone(&sampler);

        let handle = std::thread::Builder::new()
            .name("vram-mode-watcher".into())
            .spawn(move || {
                let start = Instant::now();
                let poll_interval = Duration::from_secs_f64(VramSpec::global().poll_interval_secs);
                while !stop_c.load(Ordering::Acquire) {
                    let seen_gen = current_wake_gen(&wake_c);
                    let now = start.elapsed().as_secs_f64();
                    let sample = sampler_c();
                    let decision = evaluate_live(&sw_c, brain_c.as_ref(), sample, now);
                    if let Some(dec) = decision {
                        let busy = busy_c.as_ref().is_some_and(|b| b());
                        if !busy && !stop_c.load(Ordering::Acquire) {
                            match brain_c.set_vram_mode(dec.low_vram) {
                                Ok(()) => {
                                    sw_c.lock().commit_switch(dec.low_vram, now);
                                    if let Some(ref cb) = on_tier_c {
                                        cb(dec.low_vram);
                                    }
                                }
                                Err(e) => {
                                    tracing::warn!(low_vram = dec.low_vram, "vram switch failed: {e}");
                                    sw_c.lock().record_attempt_failed(now);
                                }
                            }
                        }
                    }
                    interruptible_sleep(&stop_c, &wake_c, seen_gen, poll_interval);
                }
            })
            .ok();
        Self {
            switcher,
            stop,
            wake,
            worker: Mutex::new(handle),
            brain: cfg.brain,
            is_busy: cfg.is_busy,
            on_tier_changed: cfg.on_tier_changed,
            sampler,
        }
    }

    /// Deterministically run a single evaluation step (respecting `is_busy` and notifying `on_tier_changed`).
    pub fn poll_once(&self, now: f64) -> Option<VramSwitchDecision> {
        let sample = (self.sampler)();
        let dec = evaluate_live(&self.switcher, self.brain.as_ref(), sample, now)?;
        let busy = self.is_busy.as_ref().is_some_and(|b| b());
        if busy || self.stop.load(Ordering::Acquire) {
            return None;
        }
        match self.brain.set_vram_mode(dec.low_vram) {
            Ok(()) => {
                self.switcher.lock().commit_switch(dec.low_vram, now);
                if let Some(ref cb) = self.on_tier_changed {
                    cb(dec.low_vram);
                }
                Some(dec)
            }
            Err(e) => {
                tracing::warn!(low_vram = dec.low_vram, "vram switch failed: {e}");
                self.switcher.lock().record_attempt_failed(now);
                None
            }
        }
    }

    pub fn current_low_vram(&self) -> bool {
        self.switcher.lock().current_low()
    }

    pub fn set_setting(&self, setting: VramModeSetting) {
        self.switcher.lock().set_setting(setting);
        signal_wake(&self.wake);
    }

    pub fn wake(&self) {
        signal_wake(&self.wake);
    }

    pub fn stop(&self) {
        signal_stop(&self.stop, &self.wake);
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
        let _ = &self.brain;
    }
}

impl Drop for VramModeWatcher {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use wife_mind::brain::TurnRequest;

    struct RecordingVramBrain {
        calls: Mutex<Vec<bool>>,
    }

    impl RecordingVramBrain {
        fn new() -> Self {
            Self {
                calls: Mutex::new(Vec::new()),
            }
        }
    }

    impl BrainClient for RecordingVramBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            _on_piece: &mut dyn FnMut(&str),
        ) -> Result<(), String> {
            Ok(())
        }
        fn adapter_call(&self, _req: &wife_mind::brain::AuxRequest, _cancel: &AtomicBool) -> Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(&self, _req: &wife_mind::brain::AuxRequest, _cancel: &AtomicBool) -> Result<String, String> {
            Ok("{}".into())
        }
        fn set_vram_mode(&self, low_vram: bool) -> Result<(), String> {
            self.calls.lock().push(low_vram);
            Ok(())
        }
    }

    #[test]
    fn low_driver_free_downshifts_even_when_wife_owns_most_resident_memory() {
        let sample = VramSample {
            total_mib: Some(16_376), free_mib: Some(512), own_mib: Some(15_000), in_game: false,
        };
        for own_mib in [sample.own_mib, None] {
            let mut sw = VramAutoSwitcher::new(VramModeSetting::Auto, false);
            let pressure = VramSample { own_mib, ..sample };
            assert!(sw.evaluate(pressure, 1.0).is_none());
            assert!(sw.poll(pressure, 65.0, false).unwrap().low_vram);
            assert!(sw.evaluate(pressure, 130.0).is_none());
        }
    }

    #[test]
    fn recovery_accounts_for_external_usage_and_candidate_residency() {
        let mut sw = VramAutoSwitcher::new(VramModeSetting::Auto, true);
        let plan = TierResidency {
            mapped_bytes: 6000 * MIB, daily_bytes: 13_000 * MIB, game_bytes: 6000 * MIB, in_game: true,
        };
        sw.observe_residency(plan);
        let sample = VramSample {
            total_mib: Some(16_376), free_mib: Some(8192), own_mib: Some(8000), in_game: false,
        };
        let game = sample.budget(plan, true).unwrap();
        assert!(game.fits());
        assert_eq!(game.projected_free_mib, 8192);
        let daily = sample.budget(plan, false).unwrap();
        assert_eq!(daily.estimated_resident_mib, Some(15_000));
        assert_eq!(daily.driver_free_mib, 8192);
        assert_eq!(daily.projected_free_mib, 1192);
        let too_large = TierResidency { daily_bytes: 13_169 * MIB + 1, ..plan };
        assert!(!sample.budget(too_large, false).unwrap().fits());
        sw.observe_residency(too_large);
        assert!(sw.evaluate(sample, 1.0).is_none());
        assert!(sw.evaluate(sample, 65.0).is_none());
        sw.observe_residency(plan);
        assert!(sw.evaluate(sample, 66.0).is_none());
        assert!(!sw.evaluate(sample, 100.0).unwrap().low_vram);
        let pressure = VramSample { free_mib: Some(8191), ..sample };
        assert!(!pressure.budget(plan, true).unwrap().fits());
        assert!(sw.evaluate(pressure, 101.0).is_none());
    }

    #[test]
    fn vram_spec_loads_from_runtime_spec_toml() {
        let spec = VramSpec::global();
        assert!((spec.switch_cooldown_secs - 30.0).abs() < 1e-9);
        assert!((spec.game_enter_secs - 8.0).abs() < 1e-9);
        assert!((spec.pressure_enter_secs - 12.0).abs() < 1e-9);
        assert!((spec.recover_hold_secs - 25.0).abs() < 1e-9);
        assert!((spec.poll_interval_secs - 5.0).abs() < 1e-9);
    }

    #[test]
    fn vram_watcher_startup_game_probe_and_safe_turn_boundary() {
        let brain = Arc::new(RecordingVramBrain::new());
        let is_busy = Arc::new(AtomicBool::new(false));
        let in_game = Arc::new(AtomicBool::new(true));
        let tier_events = Arc::new(Mutex::new(Vec::<bool>::new()));
        let tier_events_c = Arc::clone(&tier_events);
        let in_game_c = Arc::clone(&in_game);

        let is_busy_c = Arc::clone(&is_busy);
        let watcher = VramModeWatcher::start_with_config(VramWatcherConfig {
            brain: Arc::clone(&brain) as Arc<dyn BrainClient>,
            setting: VramModeSetting::Auto,
            is_busy: Some(Arc::new(move || is_busy_c.load(Ordering::Acquire))),
            on_tier_changed: Some(Arc::new(move |low| {
                tier_events_c.lock().push(low);
            })),
            sampler: Some(Arc::new(move || VramSample {
                in_game: in_game_c.load(Ordering::Acquire),
                free_mib: Some(12_000),
                total_mib: Some(16_000),
                own_mib: Some(3_000),
            })),
        });

        // Startup probe detected running game -> immediately starts in low_vram=true!
        assert!(watcher.current_low_vram());
        assert_eq!(brain.calls.lock().as_slice(), &[true]);
        assert_eq!(tier_events.lock().as_slice(), &[true]);

        // Stop background thread so we test deterministic turn-boundary polling cleanly.
        watcher.stop();
        // Reset stop flag is internal; create fresh watcher in Full->Low safe-boundary test.
        let brain2 = Arc::new(RecordingVramBrain::new());
        let busy2 = Arc::new(AtomicBool::new(true));
        let tier_hits = Arc::new(AtomicUsize::new(0));
        let tier_hits_c = Arc::clone(&tier_hits);

        let busy2_c = Arc::clone(&busy2);
        let watcher2 = VramModeWatcher::start_with_config(VramWatcherConfig {
            brain: Arc::clone(&brain2) as Arc<dyn BrainClient>,
            setting: VramModeSetting::Auto,
            is_busy: Some(Arc::new(move || busy2_c.load(Ordering::Acquire))),
            on_tier_changed: Some(Arc::new(move |_low| {
                tier_hits_c.fetch_add(1, Ordering::Relaxed);
            })),
            sampler: Some(Arc::new(|| VramSample {
                in_game: false,
                free_mib: Some(12_000),
                total_mib: Some(16_000),
                own_mib: Some(3_000),
            })),
        });
        assert!(!watcher2.current_low_vram());
        assert_eq!(tier_hits.load(Ordering::Relaxed), 1);

        // Request manual Low while busy=true: must defer without switching!
        watcher2.set_setting(VramModeSetting::Low);
        assert!(watcher2.poll_once(100.0).is_none());
        assert!(!watcher2.current_low_vram());
        assert!(brain2.calls.lock().is_empty());

        // Once turn completes (busy=false), switch executes cleanly and invokes on_tier_changed!
        busy2.store(false, Ordering::Release);
        let dec = watcher2.poll_once(101.0).expect("must switch at safe turn boundary");
        assert!(dec.low_vram);
        assert!(watcher2.current_low_vram());
        assert_eq!(brain2.calls.lock().as_slice(), &[true]);
        assert_eq!(tier_hits.load(Ordering::Relaxed), 2);
        watcher2.stop();
    }

    #[test]
    fn three_tier_offload_staging_budget_respects_rtx4070tis_headroom() {
        // Real RTX 4070 Ti SUPER 16,376 MiB: Game mode must keep >= 8,192 MiB free even with
        // double-buffered ProMoE staging slab (~14 MiB), while Tier-2 experts live in Pinned RAM.
        let plan = TierResidency {
            mapped_bytes: 5_800 * MIB,
            daily_bytes: 12_800 * MIB,
            game_bytes: 5_800 * MIB,
            in_game: true,
        };
        let staging_bytes = 14 * MIB;
        let sample = VramSample {
            total_mib: Some(16_376),
            free_mib: Some(8_220),
            own_mib: Some(8_000),
            in_game: true,
        };
        let game = sample.budget_with_offload(plan, staging_bytes, true).unwrap();
        assert!(game.fits(), "Game mode with 14 MiB staging must still leave >= 8 GiB free");
        assert_eq!(game.projected_free_mib, 8_206);
        // Oversized staging that would dip below 8 GiB free is rejected cleanly.
        let too_big = sample.budget_with_offload(plan, 64 * MIB, true).unwrap();
        assert!(!too_big.fits());
    }

    #[test]
    fn interruptible_sleep_wakes_immediately_on_wake_generation() {
        let stop = Arc::new(AtomicBool::new(false));
        let wake = new_wake_pair();
        let stop_bg = Arc::clone(&stop);
        let wake_bg = Arc::clone(&wake);
        let seen_gen = current_wake_gen(&wake);

        let started = Instant::now();
        let sleeper = std::thread::spawn(move || {
            interruptible_sleep(&stop_bg, &wake_bg, seen_gen, Duration::from_secs(10));
        });

        std::thread::sleep(Duration::from_millis(30));
        signal_wake(&wake);
        sleeper.join().expect("sleeper thread must exit cleanly");
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(2),
            "wake() must unblock interruptible_sleep immediately, elapsed={elapsed:?}"
        );
    }
}

