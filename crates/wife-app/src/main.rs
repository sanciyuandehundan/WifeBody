#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use parking_lot::Mutex;
use serde_json::json;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use wife_core::output_bus::{OutputBus, OutputEvent};
use wife_i18n::{his, ErrKey, UiKey};
use wife_core::character::{load_character, Character};
use wife_core::config::WifeConfig;
use wife_mind::protocol::{BodyLimits, Control, SpeechContract, SpeechContractOptions};
use wife_mind::snapshot::{
    assemble_5layer_messages, Assemble5LayerRequest, BeatMode, CharacterCardV6View,
    CurrentTurnInput,
};
use wife_services::native::{self, NativeKernel};
use wife_services::runtime::{default_manifest_path, WifeRuntime, WifeRuntimeConfig};
use wife_services::conversation::UserInputOptions;
use wife_mind::brain::{BrainClient, TurnRequest};
use wife_ui::{run_desktop_ui, UiCallbacks, WifeUiState};

#[derive(Parser)]
#[command(name = "Wife", version, about = "Wife desktop companion")]
struct Cli {
    /// Override portable runtime home directory (defaults to WIFE_HOME or exe directory).
    #[arg(long, global = true)]
    home: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Args, Clone, Default)]
struct EngineFlags {
    /// Optional brain manifest path; defaults to active manifest under <AppHome>/models/brains.
    #[arg(long)]
    manifest: Option<PathBuf>,
}

impl EngineFlags {
    fn backend(&self, home: &wife_core::home::AppHome) -> Result<(PathBuf, Arc<dyn NativeKernel>)> {
        let path = resolve_manifest(home, self.manifest.clone())?;
        let manifest = wife_services::models_shelf::read_manifest(&path)?;
        let kernel = native::open(&path, manifest, wife_i18n::Lang::Ja, false)?;
        Ok((path, kernel))
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Launches the full desktop runtime (mind + native WifeBrainKernel + addon WebSocket + UI).
    Run {
        #[command(flatten)]
        engine: EngineFlags,
        #[arg(long)]
        no_tts: bool,
        /// Headless terminal mode (no desktop window or tray icon).
        #[arg(long)]
        cli: bool,
        #[arg(long, default_value_t = 0)]
        addon_port: u16,
    },
    /// Runs a single-turn in-process diagnostic using the embedded default card without touching user data.
    Chat {
        #[command(flatten)]
        engine: EngineFlags,
        #[arg(long, default_value = "speech")]
        adapter: String,
        #[arg(long)]
        json: bool,
        #[arg(long, default_value_t = wife_mind::brain::RUNAWAY_MAX_TOKENS)]
        max_tokens: usize,
    },
    /// Verifies the native inference kernel specified by the manifest.
    Verify {
        #[command(flatten)]
        engine: EngineFlags,
    },
    /// Benchmarks the native inference kernel specified by the manifest.
    Bench {
        #[command(flatten)]
        engine: EngineFlags,
    },
    /// Runs Mind prompt, clock, snapshot, and decoder self-checks.
    Golden,
}

fn resolve_home_and_exe(cli_home: Option<&Path>) -> Result<(wife_core::home::AppHome, PathBuf)> {
    let exe_path = std::env::current_exe()?;
    let home = wife_core::home::AppHome::resolve(cli_home)?;
    home.bootstrap()?;
    let init_cfg = WifeConfig::load(home.root(), None)?;
    if init_cfg.get_bool(
        wife_services::cerebellum::CONFIG_KEY_CONTINUOUS_MIND_ENABLED,
        true,
    ) {
        wife_services::cerebellum::bootstrap_continuous_dirs(&home)?;
    }
    let _ = wife_core::character::ensure_default_character(&home)?;
    let cfg_file = home.config_file();
    if !cfg_file.exists() {
        let init = json!({
            "ui_language": wife_i18n::Lang::Zh.code(),
            "model_search_dirs": [],
        });
        wife_core::config::write_text_atomic(&cfg_file, &serde_json::to_string_pretty(&init)?)?;
    }
    Ok((home, exe_path))
}

fn log_startup_error(project_root: &Path, msg: &str) {
    let log_dir = project_root.join("logs");
    let _ = std::fs::create_dir_all(&log_dir);
    let log_path = log_dir.join("wife_startup.log");
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
    {
        let _ = writeln!(f, "[{}] {msg}", chrono::Local::now().format("%Y-%m-%d %H:%M:%S"));
    }
}

#[cfg(windows)]
fn attach_parent_console_if_cli() {
    if std::env::args_os().len() > 1 {
        unsafe {
            windows_sys::Win32::System::Console::AttachConsole(
                windows_sys::Win32::System::Console::ATTACH_PARENT_PROCESS,
            );
        }
    }
}

#[cfg(windows)]
fn show_error_dialog(title: &str, text: &str) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{MessageBoxW, MB_ICONERROR, MB_OK};
    let mut t: Vec<u16> = title.encode_utf16().collect();
    t.push(0);
    let mut m: Vec<u16> = text.encode_utf16().collect();
    m.push(0);
    unsafe {
        MessageBoxW(std::ptr::null_mut(), m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONERROR);
    }
}

fn resolve_manifest(home: &wife_core::home::AppHome, manifest: Option<PathBuf>) -> Result<PathBuf> {
    match manifest {
        Some(path) if path.is_dir() => Ok(path.join(wife_services::models_shelf::BRAIN_MANIFEST_FILENAME)),
        Some(path) => Ok(path),
        None => default_manifest_path(home),
    }
}

fn load_runtime_character(cfg_store: &WifeConfig) -> Result<Character> {
    load_character(cfg_store)
}

#[derive(Clone)]
struct DesktopWakeSpec {
    project_root: PathBuf,
    engine_flags: EngineFlags,
    no_tts: bool,
    addon_port: u16,
    bus: OutputBus,
    rt_handle: tokio::runtime::Handle,
    shutdown_requested: Arc<AtomicBool>,
}

#[derive(Default)]
enum Transition {
    #[default]
    Idle,
    Waking,
    Stopping { wake: bool },
    Committing { wake: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CommitAcquireError {
    Aborted,
    TimedOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WakeIntent {
    OnlyIfQueued,
    Always,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransitionHandoff {
    Idle,
    Waking,
}

/// Atomically transitions `Stopping` or `Committing` into either `Transition::Waking`
/// (with zero intermediate `Transition::Idle` gap) or `Transition::Idle` under a single lock.
fn finish_transition_to_waking_or_idle(
    waking: &Mutex<Transition>,
    wake_intent: WakeIntent,
    shutdown_requested: &AtomicBool,
    runtime_present: impl FnOnce() -> bool,
) -> TransitionHandoff {
    let mut phase = waking.lock();
    let queued_wake = matches!(
        *phase,
        Transition::Stopping { wake: true } | Transition::Committing { wake: true }
    );
    let wants_wake = matches!(wake_intent, WakeIntent::Always) || queued_wake;
    if wants_wake && !shutdown_requested.load(Ordering::SeqCst) && !runtime_present() {
        *phase = Transition::Waking;
        TransitionHandoff::Waking
    } else {
        *phase = Transition::Idle;
        TransitionHandoff::Idle
    }
}

/// Holds `Transition::Committing` until handed off or dropped so concurrent Wake/Rest
/// clicks cannot race with voice-extraction VRAM release and shutdown always sees
/// `Transition::Idle` on every exit path.
struct CommitTransitionGuard {
    waking: Arc<Mutex<Transition>>,
    released: bool,
}

impl CommitTransitionGuard {
    fn acquire(
        waking: &Arc<Mutex<Transition>>,
        timeout: std::time::Duration,
        poll_interval: std::time::Duration,
        mut should_abort: impl FnMut() -> bool,
    ) -> Result<Self, CommitAcquireError> {
        let deadline = Instant::now() + timeout;
        loop {
            if should_abort() {
                return Err(CommitAcquireError::Aborted);
            }
            {
                let mut phase = waking.lock();
                if matches!(*phase, Transition::Idle) {
                    *phase = Transition::Committing { wake: false };
                    return Ok(Self {
                        waking: Arc::clone(waking),
                        released: false,
                    });
                }
            }
            if Instant::now() >= deadline {
                return Err(CommitAcquireError::TimedOut);
            }
            std::thread::sleep(poll_interval);
        }
    }

    fn is_wake_queued(&self) -> bool {
        matches!(*self.waking.lock(), Transition::Committing { wake: true })
    }

    /// Atomically finishes `Transition::Committing` into `Transition::Waking` or
    /// `Transition::Idle` with zero intermediate `Idle` gap.
    fn finish(
        mut self,
        wake_intent: WakeIntent,
        shutdown_requested: &AtomicBool,
        runtime_present: impl FnOnce() -> bool,
    ) -> TransitionHandoff {
        self.released = true;
        finish_transition_to_waking_or_idle(
            &self.waking,
            wake_intent,
            shutdown_requested,
            runtime_present,
        )
    }
}

impl Drop for CommitTransitionGuard {
    fn drop(&mut self) {
        if !self.released {
            let mut phase = self.waking.lock();
            if matches!(*phase, Transition::Committing { .. }) {
                *phase = Transition::Idle;
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VoiceCommitTtsWait {
    Ready,
    Cancelled,
    WakeFailed,
    TimedOut,
}

struct VoiceCommitWaitConfig {
    timeout: std::time::Duration,
    poll_interval: std::time::Duration,
}

fn wait_for_voice_commit_tts_ready<T, FGetClient, FCheckReady, FStillValid>(
    waking: &Mutex<Transition>,
    config: VoiceCommitWaitConfig,
    mut get_client: FGetClient,
    mut is_ready: FCheckReady,
    mut is_still_valid: FStillValid,
) -> VoiceCommitTtsWait
where
    FGetClient: FnMut() -> Option<T>,
    FCheckReady: FnMut(&T) -> bool,
    FStillValid: FnMut() -> bool,
{
    let deadline = Instant::now() + config.timeout;
    loop {
        if !is_still_valid() {
            return VoiceCommitTtsWait::Cancelled;
        }
        if let Some(client) = get_client() {
            if is_ready(&client) {
                return VoiceCommitTtsWait::Ready;
            }
        } else if matches!(*waking.lock(), Transition::Idle) {
            // Re-check client after observing Idle because spawn_wake_runtime installs
            // runtime_slot right before resetting Transition to Idle.
            match get_client() {
                Some(client) if is_ready(&client) => return VoiceCommitTtsWait::Ready,
                Some(_) => {}
                None => return VoiceCommitTtsWait::WakeFailed,
            }
        }
        if Instant::now() >= deadline {
            return VoiceCommitTtsWait::TimedOut;
        }
        std::thread::sleep(config.poll_interval);
    }
}

fn spawn_wake_runtime(
    spec: DesktopWakeSpec,
    runtime_slot: Arc<Mutex<Option<Arc<WifeRuntime>>>>,
    waking: Arc<Mutex<Transition>>,
    pending_first_meet_greet: Arc<AtomicBool>,
    ui_state: Arc<Mutex<WifeUiState>>,
) {
    if spec.shutdown_requested.load(Ordering::SeqCst) {
        return;
    }
    let mut phase = waking.lock();
    match &mut *phase {
        Transition::Stopping { wake } | Transition::Committing { wake } => {
            *wake = true;
            return;
        }
        Transition::Waking => return,
        Transition::Idle => {}
    }
    if runtime_slot.lock().is_some() {
        if let Some(rt) = runtime_slot.lock().as_ref() {
            rt.going_on.set_enabled(true);
            rt.early.set_enabled(true);
            rt.output_bus.post(OutputEvent::Notify {
                notice: "awake".into(),
                payload: json!({"status": "awake"}),
            });
        }
        let mut st = ui_state.lock();
        st.awake = true;
        st.status_message = his().text(UiKey::MainStatusAlreadyAwake).into_string();
        return;
    }
    *phase = Transition::Waking;
    drop(phase);
    launch_wake_runtime_thread(
        spec,
        runtime_slot,
        waking,
        pending_first_meet_greet,
        ui_state,
    );
}

/// Spawns the background wake thread assuming the caller has ALREADY atomically
/// transitioned `waking` into `Transition::Waking`.
fn launch_wake_runtime_thread(
    spec: DesktopWakeSpec,
    runtime_slot: Arc<Mutex<Option<Arc<WifeRuntime>>>>,
    waking: Arc<Mutex<Transition>>,
    pending_first_meet_greet: Arc<AtomicBool>,
    ui_state: Arc<Mutex<WifeUiState>>,
) {
    if spec.shutdown_requested.load(Ordering::SeqCst) {
        *waking.lock() = Transition::Idle;
        return;
    }
    let rollback = waking.clone();
    let failed_ui = ui_state.clone();
    {
        let mut st = ui_state.lock();
        st.status_message = his().text(UiKey::MainStatusWaking).into_string();
    }
    if let Err(err) = std::thread::Builder::new()
        .name("wife-wake-runtime".into())
        .spawn(move || {
            if spec.shutdown_requested.load(Ordering::SeqCst) {
                *waking.lock() = Transition::Idle;
                return;
            }
            let res: Result<Arc<WifeRuntime>> = (|| {
                let cfg_store = WifeConfig::load(&spec.project_root, None)?;
                let character = load_runtime_character(&cfg_store)?;
                let home = wife_core::home::AppHome::from_root(&spec.project_root);
                let manifest_path = if let Some(path) = spec.engine_flags.manifest.clone() {
                    Some(path)
                } else {
                    Some(resolve_manifest(&home, None)?)
                };
                let rt_cfg = WifeRuntimeConfig {
                    project_root: spec.project_root.clone(),
                    character_id: Some(character.id.clone()),
                    brain_manifest: manifest_path,
                    enable_tts: !spec.no_tts,
                    addon_port: spec.addon_port,
                    rt_handle: spec.rt_handle.clone(),
                    output_bus: Some(spec.bus.clone()),
                };
                let rt = WifeRuntime::bootstrap(rt_cfg)?;
                if !spec.shutdown_requested.load(Ordering::SeqCst) {
                    rt.coordinator
                        .start_continuous_ticker_for_home(&home, &cfg_store)?;
                }
                Ok(rt)
            })();
            match res {
                Ok(rt) => {
                    if spec.shutdown_requested.load(Ordering::SeqCst) {
                        rt.stop();
                        *waking.lock() = Transition::Idle;
                        return;
                    }
                    let rt_clone = Arc::clone(&rt);
                    let view = Arc::downgrade(&ui_state);
                    let mut tools = rt.coordinator.tool_context();
                    tools.show_her_pc = Some(Arc::new(move |role| {
                        let ui = view.upgrade().ok_or_else(|| anyhow::anyhow!("{}", his().error(ErrKey::ErrorDesktopClosed)))?;
                        let wait = std::time::Duration::from_secs(3);
                        let receipt = ui.lock().request_her_pc(role, Instant::now() + wait)?;
                        anyhow::ensure!(receipt.recv_timeout(wait).unwrap_or(false), "{}", his().error(ErrKey::ErrorPreviewNotOpened));
                        Ok(())
                    }));
                    rt.coordinator.set_tool_context(tools);
                    {
                        let mut slot = runtime_slot.lock();
                        if spec.shutdown_requested.load(Ordering::SeqCst) {
                            drop(slot);
                            wife_ui::voice::clear_tts_client();
                            rt.stop();
                            *waking.lock() = Transition::Idle;
                            return;
                        }
                        wife_ui::voice::register_tts_client(rt.tts_manager.client.clone());
                        *slot = Some(rt);
                    }
                    {
                        let mut st = ui_state.lock();
                        st.awake = true;
                        st.status_message = his().text(UiKey::MainStatusWoke).into_string();
                    }
                    // Broadcast awake event after startup to trigger UI greeting and state sync.
                    spec.bus.post(OutputEvent::Notify {
                        notice: "awake".into(),
                        payload: json!({"status": "awake"}),
                    });
                    if pending_first_meet_greet.swap(false, Ordering::SeqCst) {
                        rt_clone.thinking.wake(
                            "first_meet",
                            "first meet greeting",
                            true,
                        );
                    }
                }
                Err(e) => {
                    let msg = his().fmt_error_wake_failed(&e.to_string()).into_string();
                    log_startup_error(&spec.project_root, &msg);
                    let mut st = ui_state.lock();
                    st.awake = false;
                    st.status_message = msg;
                }
            }
            *waking.lock() = Transition::Idle;
        })
    {
        *rollback.lock() = Transition::Idle;
        failed_ui.lock().status_message = his().fmt_error_wake_thread_failed(&err.to_string()).into_string();
    }
}

fn force_terminate_process(code: i32) -> ! {
    #[cfg(windows)]
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            code as u32,
        );
    }
    std::process::exit(code);
}

struct DesktopShutdown {
    requested: Arc<AtomicBool>,
    started: AtomicBool,
    drained_cleanly: AtomicBool,
    completed: AtomicBool,
    watchdog_armed: AtomicBool,
    cleanup: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    timeout: std::time::Duration,
}

impl DesktopShutdown {
    fn new(
        runtime_slot: Arc<Mutex<Option<Arc<WifeRuntime>>>>,
        waking: Arc<Mutex<Transition>>,
        mobile: Option<wife_services::mobile_service::MobileService>,
        bus: OutputBus,
    ) -> Arc<Self> {
        let timeout = std::time::Duration::from_secs(3);
        Self::from_cleanup(
            move || {
                let rt_to_stop = runtime_slot.lock().take();
                let mobile_handle = mobile.and_then(|mut m| {
                    std::thread::Builder::new()
                        .name("wife-shutdown-mobile".into())
                        .spawn(move || m.stop())
                        .ok()
                });
                wife_ui::voice::clear_tts_client();
                if let Some(rt) = rt_to_stop {
                    rt.stop();
                    drop(rt);
                }
                // Wait for any in-flight `wife-wake-runtime` / `wife-rest-runtime` / `wife-voice-commit`
                // transition to settle back to `Transition::Idle` and stop any late-installed runtime.
                loop {
                    if let Some(late_rt) = runtime_slot.lock().take() {
                        wife_ui::voice::clear_tts_client();
                        late_rt.stop();
                        drop(late_rt);
                    }
                    if matches!(*waking.lock(), Transition::Idle) {
                        if let Some(final_rt) = runtime_slot.lock().take() {
                            wife_ui::voice::clear_tts_client();
                            final_rt.stop();
                            drop(final_rt);
                        }
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                wife_ui::voice::clear_tts_client();
                if let Some(h) = mobile_handle {
                    let _ = h.join();
                }
                bus.stop();
            },
            timeout,
        )
    }

    fn from_cleanup<F>(cleanup: F, timeout: std::time::Duration) -> Arc<Self>
    where
        F: FnOnce() + Send + 'static,
    {
        Arc::new(Self {
            requested: Arc::new(AtomicBool::new(false)),
            started: AtomicBool::new(false),
            drained_cleanly: AtomicBool::new(false),
            completed: AtomicBool::new(false),
            watchdog_armed: AtomicBool::new(false),
            cleanup: Mutex::new(Some(Box::new(cleanup))),
            timeout,
        })
    }

    fn requested_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.requested)
    }

    fn drained_cleanly(&self) -> bool {
        self.drained_cleanly.load(Ordering::SeqCst)
    }

    fn mark_completed(&self) {
        self.completed.store(true, Ordering::SeqCst);
    }

    /// Runs cleanup idempotently once within `self.timeout`; returns `true` only on the first caller.
    /// Records `drained_cleanly` iff the cleanup closure finished before `self.timeout` elapsed.
    fn run_once(&self) -> bool {
        self.requested.store(true, Ordering::SeqCst);
        if self.started.swap(true, Ordering::SeqCst) {
            return false;
        }
        let Some(cleanup) = self.cleanup.lock().take() else {
            return false;
        };
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        if std::thread::Builder::new()
            .name("wife-shutdown".into())
            .spawn(move || {
                cleanup();
                let _ = done_tx.send(());
            })
            .is_ok()
        {
            if done_rx.recv_timeout(self.timeout).is_ok() {
                self.drained_cleanly.store(true, Ordering::SeqCst);
            }
        }
        true
    }

    /// Starts a last-resort exit watchdog giving graceful teardown `grace` + bounded cleanup time
    /// before calling `TerminateProcess` (avoiding CRT `DllMain` Loader Lock deadlocks).
    fn arm_quit_watchdog(self: &Arc<Self>, grace: std::time::Duration) {
        self.requested.store(true, Ordering::SeqCst);
        if self.watchdog_armed.swap(true, Ordering::SeqCst) {
            return;
        }
        let this = Arc::clone(self);
        let _ = std::thread::Builder::new()
            .name("wife-quit-watchdog".into())
            .spawn(move || {
                let deadline = Instant::now() + grace;
                while Instant::now() < deadline {
                    if this.completed.load(Ordering::SeqCst) {
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                if !this.started.load(Ordering::SeqCst) {
                    tracing::warn!(
                        "desktop UI did not exit gracefully within {:?}; running bounded cleanup and terminating",
                        grace
                    );
                    this.run_once();
                    force_terminate_process(0);
                }
                let final_deadline = Instant::now() + this.timeout + std::time::Duration::from_secs(3);
                while Instant::now() < final_deadline {
                    if this.completed.load(Ordering::SeqCst) {
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                tracing::warn!("graceful shutdown exceeded hard bound; terminating process");
                force_terminate_process(0);
            });
    }
}

fn send_desktop_message(
    coord: &wife_services::conversation::ConversationCoordinator,
    owner: &Arc<wife_mind::brain::Mind>,
    message: &wife_ui::spotlight::DesktopMessage,
) -> Result<()> {
    let opts = UserInputOptions {
        recipient: Some(message.recipient.clone()),
        msg_id: Some(message.msg_id.clone()),
        ..Default::default()
    };
    coord.handle_input_for(&message.text, opts, Some(owner))?;
    Ok(())
}

struct UiCallbackContext<'a> {
    runtime_slot: &'a Arc<Mutex<Option<Arc<WifeRuntime>>>>,
    waking: &'a Arc<Mutex<Transition>>,
    pending_first_meet_greet: &'a Arc<AtomicBool>,
    wake_spec: DesktopWakeSpec,
    ui_state: &'a Arc<Mutex<WifeUiState>>,
    shutdown: Arc<DesktopShutdown>,
}

fn wire_ui_callbacks(ctx: UiCallbackContext<'_>) -> UiCallbacks {
    let UiCallbackContext {
        runtime_slot,
        waking,
        pending_first_meet_greet,
        wake_spec,
        ui_state,
        shutdown,
    } = ctx;
    let rt_policy = Arc::clone(runtime_slot);
    let rt_lang = Arc::clone(runtime_slot);
    let rt_char = Arc::clone(runtime_slot);
    let rt_wake = Arc::clone(runtime_slot);
    let wake_flag = Arc::clone(waking);
    let pending_greet_wake = Arc::clone(pending_first_meet_greet);
    let st_wake = Arc::downgrade(ui_state);
    let rt_greet = Arc::clone(runtime_slot);
    let wake_flag_greet = Arc::clone(waking);
    let pending_greet_cb = Arc::clone(pending_first_meet_greet);
    let wake_spec_greet = wake_spec.clone();
    let st_greet = Arc::downgrade(ui_state);
    let phase_rest = waking.clone();
    let spec_rest = wake_spec.clone();
    let greet_rest = pending_first_meet_greet.clone();
    let rt_rest = Arc::clone(runtime_slot);
    let st_rest = Arc::downgrade(ui_state);
    let rt_send = Arc::clone(runtime_slot);
    let st_send = Arc::downgrade(ui_state);
    let rt_int = Arc::clone(runtime_slot);
    let rt_conf = Arc::clone(runtime_slot);
    let rt_canc = Arc::clone(runtime_slot);
    let rt_ptt = Arc::clone(runtime_slot);
    let st_ptt = Arc::downgrade(ui_state);
    let rt_her = Arc::clone(runtime_slot);
    let st_her = Arc::downgrade(ui_state);
    let rt_vp_enroll = Arc::clone(runtime_slot);
    let bus_vp_enroll = wake_spec.bus.clone();
    let rt_vp_slot = Arc::clone(runtime_slot);
    let bus_vp_slot = wake_spec.bus.clone();
    let rt_vp_clear = Arc::clone(runtime_slot);
    let bus_vp_clear = wake_spec.bus.clone();
    let rt_bt_keepalive = Arc::clone(runtime_slot);
    let dl_root = wake_spec.project_root.clone();
    let dl_bus = wake_spec.bus.clone();
    let dl_rt = wake_spec.rt_handle.clone();
    let preview_state = Arc::downgrade(ui_state);
    let preview_ref_state = Arc::downgrade(ui_state);
    let preview_draft_state = Arc::downgrade(ui_state);
    let extract_state = Arc::downgrade(ui_state);
    let rt_analyze = Arc::clone(runtime_slot);
    let commit_state = Arc::downgrade(ui_state);
    let rt_commit = Arc::clone(runtime_slot);
    let wake_flag_commit = Arc::clone(waking);
    let pending_greet_commit = Arc::clone(pending_first_meet_greet);
    let wake_spec_commit = wake_spec.clone();
    UiCallbacks {
        on_policy_changed: Some(Arc::new(move |_| {
            if let Some(rt) = rt_policy.lock().as_ref().cloned() {
                if let Err(err) = rt.reload_policy() {
                    tracing::error!(%err, "failed to reload runtime policy");
                }
                match WifeConfig::load(rt.home.root(), None) {
                    Ok(cfg_store) => {
                        if let Err(err) = rt
                            .coordinator
                            .reconfigure_continuous_ticker_for_home(&rt.home, &cfg_store)
                        {
                            tracing::error!(%err, "failed to reconfigure arch8 continuous ticker");
                        }
                    }
                    Err(err) => {
                        tracing::error!(%err, "failed to load config during policy reload");
                    }
                }
            }
        })),
        on_ui_language_changed: Some(Arc::new(move |lang| {
            if let Some(rt) = rt_lang.lock().as_ref().cloned() {
                if let Err(err) = rt.set_ui_language(lang) {
                    tracing::error!(%err, "failed to switch UI/his language");
                }
            }
        })),
        on_character_switched: Some(Arc::new(move |char_id| {
            if let Some(rt) = rt_char.lock().as_ref().cloned() {
                if let Err(e) = rt.switch_character(&char_id) {
                    tracing::warn!("character switch failed ({char_id}): {e}");
                }
            }
        })),
        on_wake: Some(Arc::new(move || {
            let Some(st_wake) = st_wake.upgrade() else { return };
            spawn_wake_runtime(
                wake_spec.clone(),
                Arc::clone(&rt_wake),
                Arc::clone(&wake_flag),
                Arc::clone(&pending_greet_wake),
                Arc::clone(&st_wake),
            );
        })),
        on_first_meet_greet: Some(Arc::new(move || {
            let Some(st_greet) = st_greet.upgrade() else { return };
            let current=rt_greet.lock().clone();
            if let Some(rt) = current {
                pending_greet_cb.store(false, Ordering::SeqCst);
                rt.thinking.wake("first_meet", "first meet greeting", true);
            } else {
                pending_greet_cb.store(true, Ordering::SeqCst);
                if !matches!(*wake_flag_greet.lock(), Transition::Waking) {
                    spawn_wake_runtime(
                        wake_spec_greet.clone(),
                        Arc::clone(&rt_greet),
                        Arc::clone(&wake_flag_greet),
                        Arc::clone(&pending_greet_cb),
                        Arc::clone(&st_greet),
                    );
                }
            }
        })),
        on_rest: Some(Arc::new(move || {
            let Some(st_rest) = st_rest.upgrade() else { return };
            let mut phase = phase_rest.lock();
            if !matches!(*phase, Transition::Idle) {
                return;
            }
            let taken = rt_rest.lock().take();
            match taken {
                Some(rt) => {
                    {
                        let mut st = st_rest.lock();
                        st.awake = false;
                        st.status_message = his().text(UiKey::MainStatusRestingNow).into_string();
                    }
                    *phase = Transition::Stopping { wake: false };
                    drop(phase);
                    let lifecycle = phase_rest.clone();
                    let restore = rt.clone();
                    let spec = spec_rest.clone();
                    let greet = greet_rest.clone();
                    let st_done = Arc::clone(&st_rest);
                    let rt_check = Arc::clone(&rt_rest);
                    if let Err(e) =
                        std::thread::Builder::new().name("wife-rest-runtime".into()).spawn(move || {
                            let _ = rt.coordinator.interrupt_active_turn(None);
                            wife_ui::voice::clear_tts_client();
                            rt.stop();
                            drop(rt);
                            let handoff = finish_transition_to_waking_or_idle(
                                &lifecycle,
                                WakeIntent::OnlyIfQueued,
                                &spec.shutdown_requested,
                                || rt_check.lock().is_some(),
                            );
                            if handoff == TransitionHandoff::Waking {
                                launch_wake_runtime_thread(spec, rt_check, lifecycle, greet, st_done);
                            } else if rt_check.lock().is_none() {
                                let mut st = st_done.lock();
                                st.awake = false;
                                st.status_message = his().text(UiKey::MainStatusRested).into_string();
                            }
                        })
                    {
                        *rt_rest.lock() = Some(restore);
                        *phase_rest.lock() = Transition::Idle;
                        let mut st = st_rest.lock();
                        st.awake = true;
                        st.status_message = his().fmt_error_rest_failed(&e.to_string()).into_string();
                    }
                }
                None => {
                    let mut st = st_rest.lock();
                    st.awake = false;
                    st.status_message = his().text(UiKey::MainStatusAlreadyResting).into_string();
                }
            }
        })),
        on_send_text: Some(Arc::new(move |message| {
            let Some(view) = st_send.upgrade() else { return };
            if message.text.trim().is_empty() || view.lock().character.id != message.recipient {
                return;
            }
            let Some(rt) = rt_send.lock().as_ref().cloned() else {
                view.lock().desktop_send_failed(message, UiKey::MainStatusSendSleeping);
                return;
            };
            let coord = Arc::clone(&rt.coordinator);
            let owner = coord.active_mind();
            if owner.character.id != message.recipient {
                view.lock().desktop_send_failed(message, UiKey::MainStatusSendSwitching);
                return;
            }
            let pending = message.clone();
            let target = st_send.clone();
            if let Err(err) = std::thread::Builder::new()
                .name("wife-ui-chat".into())
                .spawn(move || {
                    if let Err(e) = send_desktop_message(&coord, &owner, &pending) {
                        tracing::warn!("chat turn failed: {e}");
                        if let Some(view) = target.upgrade() {
                            view.lock().desktop_send_failed(pending, UiKey::MainStatusSendNoReply);
                        }
                    }
                })
            {
                tracing::warn!("chat thread spawn failed: {err}");
                view.lock().desktop_send_failed(message, UiKey::MainStatusSendFailed);
            }
        })),
        on_interrupt: Some(Arc::new(move || {
            if let Some(rt) = rt_int.lock().as_ref().cloned() {
                let _ = rt.coordinator.interrupt_active_turn(None);
            }
        })),
        on_confirm_voice: Some(Arc::new(move |edited: Option<String>| {
            if let Some(rt) = rt_conf.lock().as_ref().cloned() {
                let coord = Arc::clone(&rt.coordinator);
                std::thread::Builder::new()
                    .name("wife-ui-voice-confirm".into())
                    .spawn(move || {
                        let _ = coord.confirm_pending_voice(edited.as_deref());
                    })
                    .ok();
            }
        })),
        on_cancel_voice: Some(Arc::new(move || {
            if let Some(rt) = rt_canc.lock().as_ref().cloned() {
                rt.coordinator.discard_pending_voice();
            }
        })),
        on_push_to_talk: Some(Arc::new(move |down| {
            let Some(st_ptt) = st_ptt.upgrade() else { return };
            if let Some(rt) = rt_ptt.lock().as_ref().cloned() {
                let active = {
                    let mut gate = rt.voice_in_gate.write();
                    gate.push_held = down;
                    gate.can_capture_mic()
                };
                st_ptt.lock().status_message = his()
                    .text(if active {
                        UiKey::MainStatusListening
                    } else {
                        UiKey::MainStatusMicMuted
                    })
                    .into_string();
            } else if down {
                st_ptt.lock().status_message =
                    his().text(UiKey::MainStatusSleepWakeFirst).into_string();
            }
        })),
        on_open_her_pc: Some(Arc::new(move || {
            let slot = rt_her.clone();
            let view = st_her.clone();
            std::thread::spawn(move || {
                while let Some(state) = view.upgrade() {
                    if !state.lock().her_pc_preview.open {
                        break;
                    }
                    let Some(rt) = slot.lock().clone() else {
                        break;
                    };
                    let status = rt.her_pc.status();
                    let frame = if status.allowed && status.running {
                        rt.her_pc.screenshot_base64().ok()
                    } else {
                        None
                    };
                    state.lock().her_pc_preview.update_frame(&status, frame);
                    drop(state);
                    std::thread::sleep(std::time::Duration::from_millis(850));
                }
                if let Some(state) = view.upgrade() {
                    state.lock().her_pc_preview.polling = false;
                }
            });
        })),
        on_open_clip: Some(Arc::new(|path: &Path, _media_type: &str| {
            #[cfg(windows)]
            {
                use std::os::windows::ffi::OsStrExt;
                use windows_sys::Win32::UI::Shell::ShellExecuteW;
                use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
                let verb: Vec<u16> = std::ffi::OsStr::new("open").encode_wide().chain(Some(0)).collect();
                let target: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
                unsafe {
                    ShellExecuteW(
                        std::ptr::null_mut(),
                        verb.as_ptr(),
                        target.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        SW_SHOWNORMAL,
                    );
                }
            }
            #[cfg(not(windows))]
            {
                let _ = path;
            }
        })),
        on_preview_voice: Some(Arc::new(move |path| {
            let Some(preview_state) = preview_state.upgrade() else { return };
            wife_ui::voice::preview(&preview_state, path);
        })),
        on_preview_reference_voice: Some(Arc::new(move |emotion, path| {
            let Some(preview_ref_state) = preview_ref_state.upgrade() else { return };
            wife_ui::voice::preview_reference(&preview_ref_state, emotion, path);
        })),
        on_preview_draft_clip: Some(Arc::new(move |index, path| {
            let Some(preview_draft_state) = preview_draft_state.upgrade() else { return };
            wife_ui::voice::preview_draft_clip(&preview_draft_state, index, path);
        })),
        on_start_voice_analysis: Some(Arc::new(move |dir| {
            let Some(extract_state) = extract_state.upgrade() else { return };
            let _ = &rt_analyze;
            wife_ui::voice::analyze(&extract_state, dir, None);
        })),
        on_commit_voice_extraction: Some(Arc::new(move |dir| {
            let Some(commit_state) = commit_state.upgrade() else { return };
            let st_commit = Arc::clone(&commit_state);
            let rt_slot = Arc::clone(&rt_commit);
            let wake_flag = Arc::clone(&wake_flag_commit);
            let pending_greet = Arc::clone(&pending_greet_commit);
            let wake_spec_run = wake_spec_commit.clone();
            let voice_dir = dir.to_path_buf();
            let revision = {
                let mut st = st_commit.lock();
                if st.active_voice_dir() != voice_dir
                    || st.voice_work.is_busy()
                    || st.voice_work.candidates.is_empty()
                {
                    return;
                }
                st.voice_work.stop();
                st.voice_work.committing = true;
                st.voice_work.progress = Some(0.0);
                st.voice_work.message = his().text(UiKey::VoiceUiCommitPrep).into_string();
                st.voice_work.revision
            };
            if let Err(err) = std::thread::Builder::new().name("wife-voice-commit".into()).spawn(move || {
                let lang = {
                    let st = st_commit.lock();
                    if st.voice_work.revision != revision {
                        return;
                    }
                    wife_services::characters::language_code(&st.character.profile).to_string()
                };

                // Claim Transition::Committing before pausing runtime or writing voice assets so a
                // concurrent Wake/Rest click cannot race with VRAM release or spawn a second runtime.
                let commit_guard = match CommitTransitionGuard::acquire(
                    &wake_flag,
                    std::time::Duration::from_secs(30),
                    std::time::Duration::from_millis(200),
                    || {
                        wake_spec_run.shutdown_requested.load(Ordering::SeqCst)
                            || st_commit.lock().voice_work.revision != revision
                    },
                ) {
                    Ok(guard) => guard,
                    Err(err) => {
                        let mut st = st_commit.lock();
                        if st.voice_work.revision == revision {
                            st.voice_work.committing = false;
                            st.voice_work.progress = None;
                            if err == CommitAcquireError::TimedOut {
                                st.voice_work.message = his()
                                    .fmt_voice_ui_commit_fail(
                                        "timed out waiting for active runtime transition",
                                    )
                                    .into_string();
                            }
                        }
                        return;
                    }
                };

                if wake_spec_run.shutdown_requested.load(Ordering::SeqCst)
                    || st_commit.lock().voice_work.revision != revision
                {
                    let handoff = commit_guard.finish(
                        WakeIntent::OnlyIfQueued,
                        &wake_spec_run.shutdown_requested,
                        || rt_slot.lock().is_some(),
                    );
                    if handoff == TransitionHandoff::Waking {
                        launch_wake_runtime_thread(
                            wake_spec_run.clone(),
                            Arc::clone(&rt_slot),
                            Arc::clone(&wake_flag),
                            Arc::clone(&pending_greet),
                            Arc::clone(&st_commit),
                        );
                    }
                    return;
                }

                let mut paused_runtime = false;
                if let Some(rt) = rt_slot.lock().take() {
                    paused_runtime = true;
                    {
                        let mut st = st_commit.lock();
                        st.awake = false;
                        st.voice_work.message = his().text(UiKey::VoiceUiCommitPausing).into_string();
                    }
                    let _ = rt.coordinator.interrupt_active_turn(None);
                    wife_ui::voice::clear_tts_client();
                    rt.stop();
                    drop(rt);
                    std::thread::sleep(std::time::Duration::from_millis(600));
                }

                let commit_res = wife_ui::voice::run_commit_blocking(&st_commit, &voice_dir);
                // Keep Transition::Committing held across UI state updates and disk asset refresh
                // so no concurrent Wake/Rest can interleave before atomic handoff to Waking/Idle.
                let previews = {
                    let mut st = st_commit.lock();
                    if st.voice_work.revision != revision || st.active_voice_dir() != voice_dir {
                        None
                    } else {
                        st.voice_work.committing = false;
                        st.voice_work.progress = None;
                        match commit_res {
                            Ok(committed) => {
                                st.voice_work.clear_draft();
                                st.refresh_voice_assets();
                                let will_wake = paused_runtime || commit_guard.is_wake_queued();
                                st.voice_work.message = his()
                                    .text(if will_wake {
                                        UiKey::VoiceUiCommitDoneWaking
                                    } else {
                                        UiKey::VoiceUiCommitDoneSleep
                                    })
                                    .into_string();
                                Some((committed, st.voice_work.revision))
                            }
                            Err(e) => {
                                st.voice_work.message = his().fmt_voice_ui_commit_fail(&e.to_string()).into_string();
                                None
                            }
                        }
                    }
                };
                let wake_intent = if paused_runtime {
                    WakeIntent::Always
                } else {
                    WakeIntent::OnlyIfQueued
                };
                let handoff = commit_guard.finish(
                    wake_intent,
                    &wake_spec_run.shutdown_requested,
                    || rt_slot.lock().is_some(),
                );
                if handoff != TransitionHandoff::Waking {
                    return;
                }
                launch_wake_runtime_thread(
                    wake_spec_run.clone(),
                    Arc::clone(&rt_slot),
                    Arc::clone(&wake_flag),
                    Arc::clone(&pending_greet),
                    Arc::clone(&st_commit),
                );
                let Some((committed, owner)) = previews else { return };
                let wait_outcome = wait_for_voice_commit_tts_ready(
                    &wake_flag,
                    VoiceCommitWaitConfig {
                        timeout: std::time::Duration::from_secs(90),
                        poll_interval: std::time::Duration::from_millis(200),
                    },
                    || rt_slot.lock().as_ref().map(|r| r.tts_manager.client.clone()),
                    |client| wake_spec_run.rt_handle.block_on(client.is_ready()),
                    || {
                        !wake_spec_run.shutdown_requested.load(Ordering::SeqCst)
                            && st_commit.lock().voice_work.revision == owner
                    },
                );
                match wait_outcome {
                    VoiceCommitTtsWait::Ready => {
                        if wake_spec_run.shutdown_requested.load(Ordering::SeqCst) {
                            return;
                        }
                        wife_ui::voice::generate_synth_previews_silent(
                            &st_commit, &voice_dir, &committed, &lang,
                        );
                    }
                    VoiceCommitTtsWait::Cancelled => {}
                    VoiceCommitTtsWait::WakeFailed | VoiceCommitTtsWait::TimedOut => {
                        let mut st = st_commit.lock();
                        if st.voice_work.revision == owner {
                            st.voice_work.message = his().text(UiKey::VoiceUiCommitDoneWaitTts).into_string();
                        }
                    }
                }
            }) {
                let mut st = commit_state.lock();
                if st.voice_work.revision != revision {
                    return;
                }
                st.voice_work.committing = false;
                st.voice_work.progress = None;
                st.voice_work.message = his()
                    .fmt_error_voice_commit_thread_failed(&err.to_string())
                    .into_string();
            }
        })),
        on_enroll_voiceprint: Some(Arc::new(move || {
            if let Some(rt) = rt_vp_enroll.lock().as_ref().cloned() {
                rt.audio_input.request_voiceprint_enroll();
                let _ = rt.reload_policy();
            }
            bus_vp_enroll.post(OutputEvent::Notify {
                notice: "voiceprint_enroll_requested".into(),
                payload: json!({
                    "kind": "voiceprint_enroll_requested",
                    "source": "desktop_ui",
                }),
            });
        })),
        on_enroll_voiceprint_slot: Some(Arc::new(move |slot_index, condition| {
            if let Some(rt) = rt_vp_slot.lock().as_ref().cloned() {
                rt.audio_input.request_voiceprint_enroll_slot(slot_index, condition);
                let _ = rt.reload_policy();
            }
            bus_vp_slot.post(OutputEvent::Notify {
                notice: "voiceprint_enroll_requested".into(),
                payload: json!({
                    "kind": "voiceprint_enroll_requested",
                    "source": "desktop_ui_multi_condition",
                    "slot_index": slot_index,
                    "condition": condition.code(),
                }),
            });
        })),
        on_download_model_slot: Some(Arc::new(move |slot_id, cancel| {
            let root = dl_root.clone();
            let bus = dl_bus.clone();
            dl_rt.spawn(async move {
                let Some(entry) = wife_ui::ModelCatalogUiState::find_catalog_entry(&slot_id) else {
                    bus.post(OutputEvent::Notify {
                        notice: "model_download_finished".into(),
                        payload: json!({
                            "kind": "model_download_finished",
                            "slot": slot_id,
                            "ok": false,
                            "paused": false,
                            "error": "unknown catalog slot",
                        }),
                    });
                    return;
                };
                let home = wife_core::home::AppHome::from_root(&root);
                let res = wife_services::model_downloader::download_entry_cancellable(
                    &home,
                    &entry,
                    Some(&bus),
                    &cancel,
                )
                .await;
                let (ok, paused, err) = match res {
                    Ok(_) => (true, false, None),
                    Err(e) => {
                        let is_paused = cancel.load(Ordering::Relaxed);
                        (false, is_paused, Some(e.to_string()))
                    }
                };
                bus.post(OutputEvent::Notify {
                    notice: "model_download_finished".into(),
                    payload: json!({
                        "kind": "model_download_finished",
                        "slot": slot_id,
                        "ok": ok,
                        "paused": paused,
                        "error": err,
                    }),
                });
            });
        })),
        on_clear_voiceprint: Some(Arc::new(move || {
            // Local files were removed by UI; also clear in-memory verifier and enrollment state.
            if let Some(rt) = rt_vp_clear.lock().as_ref().cloned() {
                if let Err(e) = rt.clear_voiceprint_templates() {
                    tracing::warn!("failed clearing desktop voiceprint: {e}");
                    bus_vp_clear.post(OutputEvent::Notify {
                        notice: "audio_error".into(),
                        payload: json!({
                            "kind": "audio_error",
                            "message": his().error(ErrKey::ErrorVoiceprintPartialClear).into_string(),
                        }),
                    });
                    return;
                }
                let _ = rt.reload_policy();
            }
            bus_vp_clear.post(OutputEvent::Notify {
                notice: "voiceprint_cleared".into(),
                payload: json!({"kind": "voiceprint_cleared"}),
            });
        })),
        on_bluetooth_keepalive_changed: Some(Arc::new(move |enabled, device_id| {
            if let Some(rt) = rt_bt_keepalive.lock().as_ref().cloned() {
                rt.set_bluetooth_keepalive(enabled, device_id);
            }
        })),
        // Exit watchdog: allow desktop event loop up to 2.5s to return to main.rs before forcing exit.
        on_quit: Some(Arc::new(move || {
            shutdown.arm_quit_watchdog(std::time::Duration::from_millis(2500));
        })),
        ..Default::default()
    }
}

#[cfg(windows)]
const SINGLE_INSTANCE_MUTEX: &str = "Local\\WifeBody_SingleInstance";

#[cfg(windows)]
struct SingleInstanceGuard(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
impl SingleInstanceGuard {
    /// Acquires the named mutex; returns `None` if another instance already holds it.
    fn acquire(name: &str) -> std::io::Result<Option<Self>> {
        use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ALREADY_EXISTS};
        use windows_sys::Win32::System::Threading::CreateMutexW;
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        let handle = unsafe { CreateMutexW(std::ptr::null(), 0, wide.as_ptr()) };
        if handle.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
            unsafe { CloseHandle(handle) };
            return Ok(None);
        }
        Ok(Some(Self(handle)))
    }
}

#[cfg(windows)]
impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(self.0);
        }
    }
}

struct WindowFocusCandidate<'a> {
    title: &'a str,
    visible: bool,
    owned: bool,
}

/// Priority rank for matching an existing Wife top-level window when a second
/// instance starts. Wife's desktop windows are borderless (no `WS_CAPTION`), so
/// matching relies on unowned top-level ownership plus known window titles.
fn wife_window_focus_priority(candidate: &WindowFocusCandidate<'_>) -> Option<u8> {
    if candidate.owned {
        return None;
    }
    if candidate.title == "Wife" {
        Some(if candidate.visible { 4 } else { 1 })
    } else if candidate.title == wife_ui::SPOTLIGHT_WINDOW_TITLE {
        Some(if candidate.visible { 3 } else { 2 })
    } else {
        None
    }
}

#[cfg(windows)]
fn read_window_title(hwnd: windows_sys::Win32::Foundation::HWND) -> String {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetWindowTextLengthW, GetWindowTextW};
    const MAX_WINDOW_TITLE_UNITS: usize = 4096;
    let len = unsafe { GetWindowTextLengthW(hwnd) };
    if len <= 0 {
        return String::new();
    }
    let cap = (len as usize).min(MAX_WINDOW_TITLE_UNITS).saturating_add(1);
    let Ok(cap_i32) = i32::try_from(cap) else {
        return String::new();
    };
    let mut buf = vec![0u16; cap];
    let copied = unsafe { GetWindowTextW(hwnd, buf.as_mut_ptr(), cap_i32) };
    if copied <= 0 {
        return String::new();
    }
    let copied_len = (copied as usize).min(buf.len());
    String::from_utf16_lossy(&buf[..copied_len])
}

#[cfg(windows)]
fn focus_existing_wife_window() -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, BOOL, HWND, LPARAM};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, OpenProcess, QueryFullProcessImageNameW,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindow, GetWindowThreadProcessId, IsIconic, IsWindowVisible,
        SetForegroundWindow, ShowWindow, GW_OWNER, SW_RESTORE, SW_SHOW,
    };

    struct SearchCtx {
        self_pid: u32,
        exe_path: PathBuf,
        found: HWND,
        best_priority: u8,
    }

    unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let ctx = &mut *(lparam as *mut SearchCtx);
        let owned = !GetWindow(hwnd, GW_OWNER).is_null();
        if owned {
            return 1;
        }
        let mut pid = 0u32;
        GetWindowThreadProcessId(hwnd, &mut pid);
        if pid == 0 || pid == ctx.self_pid {
            return 1;
        }
        let title = read_window_title(hwnd);
        let visible = IsWindowVisible(hwnd) != 0;
        let Some(priority) = wife_window_focus_priority(&WindowFocusCandidate {
            title: &title,
            visible,
            owned,
        }) else {
            return 1;
        };
        if priority <= ctx.best_priority {
            return 1;
        }
        let proc_handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if proc_handle.is_null() {
            return 1;
        }
        let mut buf = vec![0u16; 32768];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(proc_handle, 0, buf.as_mut_ptr(), &mut len) != 0;
        CloseHandle(proc_handle);
        if ok && len > 0 {
            let path = String::from_utf16_lossy(&buf[..len as usize]);
            if path.eq_ignore_ascii_case(&ctx.exe_path.to_string_lossy()) {
                ctx.found = hwnd;
                ctx.best_priority = priority;
                if priority >= 4 {
                    return 0;
                }
            }
        }
        1
    }

    let Ok(exe_path) = std::env::current_exe() else { return false };
    let mut ctx = SearchCtx {
        self_pid: unsafe { GetCurrentProcessId() },
        exe_path,
        found: std::ptr::null_mut(),
        best_priority: 0,
    };
    unsafe {
        EnumWindows(Some(enum_proc), (&mut ctx as *mut SearchCtx) as LPARAM);
        if !ctx.found.is_null() {
            ShowWindow(ctx.found, if IsIconic(ctx.found) != 0 { SW_RESTORE } else { SW_SHOW });
            SetForegroundWindow(ctx.found);
            return true;
        }
    }
    false
}

#[cfg(all(test, windows))]
mod single_instance_tests {
    use super::SingleInstanceGuard;

    #[test]
    fn named_mutex_blocks_second_instance_until_released() {
        let name = format!("Local\\WifeBody_SingleInstance_Test_{}", std::process::id());
        let first = SingleInstanceGuard::acquire(&name).unwrap();
        assert!(first.is_some(), "first mutex acquisition must succeed");
        assert!(SingleInstanceGuard::acquire(&name).unwrap().is_none(), "duplicate instance must be rejected");
        drop(first);
        assert!(SingleInstanceGuard::acquire(&name).unwrap().is_some(), "mutex must be reacquirable after drop");
    }
}

fn main() -> Result<()> {
    #[cfg(windows)]
    attach_parent_console_if_cli();

    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let is_gui_default = std::env::args_os().len() <= 1;
    let cli = Cli::parse();
    let (home, exe_path) = resolve_home_and_exe(cli.home.as_deref())?;
    let project_root = home.root().to_path_buf();
    let cmd = cli.cmd.unwrap_or(Cmd::Run {
        engine: EngineFlags::default(),
        no_tts: false,
        cli: false,
        addon_port: 0,
    });
    let bench = matches!(cmd, Cmd::Bench { .. });
    match cmd {
        Cmd::Run {
            engine: ef,
            no_tts,
            cli: cli_mode,
            addon_port,
        } => {
            wife_core::proc::kill_children_on_exit();
            wife_core::proc::boost_current_process_priority();
            let tokio_rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            let rt_handle = tokio_rt.handle().clone();

            if cli_mode {
                let cfg_store = WifeConfig::load(&project_root, None)?;
                let manifest_path = Some(resolve_manifest(&home, ef.manifest.clone())?);
                wife_i18n::global().set_his_lang(cfg_store.ui_language());
                let character = load_runtime_character(&cfg_store)?;
                let bus = OutputBus::new();
                let rt_cfg = WifeRuntimeConfig {
                    project_root,
                    character_id: Some(character.id.clone()),
                    brain_manifest: manifest_path,
                    enable_tts: !no_tts,
                    addon_port,
                    rt_handle,
                    output_bus: Some(bus),
                };
                let runtime = WifeRuntime::bootstrap(rt_cfg)?;
                runtime
                    .coordinator
                    .start_continuous_ticker_for_home(&home, &cfg_store)?;
                println!(
                    "WifeBody runtime started in CLI mode (addon ws://127.0.0.1:{}/v1/addon). Type messages + Enter or /quit to exit:",
                    runtime.bound_addon_addr.port()
                );
                let coord = Arc::clone(&runtime.coordinator);
                let stdin = io::stdin();
                for line in stdin.lock().lines().map_while(Result::ok) {
                    let text = line.trim();
                    if text.is_empty() {
                        continue;
                    }
                    if text == "/quit" || text == "/exit" {
                        break;
                    }
                    match coord.handle_user_input(text, UserInputOptions::default()) {
                        Ok(outcome) => {
                            println!("[reply turn={}]: {}", outcome.turn_id, outcome.reply);
                        }
                        Err(e) => eprintln!("[error]: {e}"),
                    }
                }
                drop(coord);
                runtime.stop();
                drop(runtime);
                tokio_rt.shutdown_timeout(std::time::Duration::from_secs(2));
            } else {
                #[cfg(windows)]
                let single_instance = match SingleInstanceGuard::acquire(SINGLE_INSTANCE_MUTEX)? {
                    Some(guard) => guard,
                    None => {
                        // Previous instance may still be creating its main window.
                        for _ in 0..30 {
                            if focus_existing_wife_window() { break; }
                            std::thread::sleep(std::time::Duration::from_millis(100));
                        }
                        tokio_rt.shutdown_timeout(std::time::Duration::from_secs(1));
                        return Ok(());
                    }
                };
                let bus = OutputBus::new();
                bus.start();
                let mut state = match WifeUiState::open_desktop(
                    project_root.clone(),
                    exe_path,
                    None,
                    bus.clone(),
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        let msg = his().fmt_error_ui_start_failed(&e.to_string()).into_string();
                        log_startup_error(&project_root, &msg);
                        #[cfg(windows)]
                        if is_gui_default {
                            show_error_dialog(his().error(ErrKey::ErrorUiStartTitle).as_str(), &msg);
                        }
                        bus.stop();
                        tokio_rt.shutdown_timeout(std::time::Duration::from_secs(1));
                        return Err(e);
                    }
                };
                wife_i18n::global().set_his_lang(state.config.ui_language());
                if state.model_catalog.has_missing_models() {
                    let missing = state.model_catalog.missing_count();
                    let total = state.model_catalog.slots.len();
                    log_startup_error(
                        &project_root,
                        &format!(
                            "FIRST_LAUNCH_MODELS_MISSING: missing={missing}/{total}, first_launch_modal_open={}, step=Models",
                            state.first_launch.open
                        ),
                    );
                } else {
                    log_startup_error(
                        &project_root,
                        &format!(
                            "MODELS_READY: all {} catalog slots present",
                            state.model_catalog.slots.len()
                        ),
                    );
                }
                let addon_port = if addon_port == 0 {
                    let raw_port = state.config.get_u64("addon_api_port", 18765);
                    let port = u16::try_from(raw_port)
                        .map_err(|_| anyhow::anyhow!("invalid addon_api_port {raw_port} in wife_config.json"))?;
                    anyhow::ensure!(port != 0, "addon_api_port in wife_config.json must be non-zero");
                    port
                } else {
                    addon_port
                };
                let mobile = state.start_mobile_service(addon_port, rt_handle.clone());
                let auto_wake = state.devices.auto_wake;
                state.awake = false;
                if !auto_wake {
                    state.status_message = his().text(UiKey::MainStatusStartPrompt).into_string();
                }
                let ui_state = Arc::new(Mutex::new(state));
                let runtime_slot: Arc<Mutex<Option<Arc<WifeRuntime>>>> = Arc::new(Mutex::new(None));
                let waking = Arc::new(Mutex::new(Transition::Idle));
                let pending_first_meet_greet = Arc::new(AtomicBool::new(false));
                let bus_for_stop = bus.clone();
                let shutdown = DesktopShutdown::new(
                    Arc::clone(&runtime_slot),
                    Arc::clone(&waking),
                    mobile,
                    bus_for_stop,
                );
                let wake_spec = DesktopWakeSpec {
                    project_root: project_root.clone(),
                    engine_flags: ef,
                    no_tts,
                    addon_port,
                    bus,
                    rt_handle,
                    shutdown_requested: shutdown.requested_flag(),
                };
                let callbacks = wire_ui_callbacks(UiCallbackContext {
                    runtime_slot: &runtime_slot,
                    waking: &waking,
                    pending_first_meet_greet: &pending_first_meet_greet,
                    wake_spec: wake_spec.clone(),
                    ui_state: &ui_state,
                    shutdown: Arc::clone(&shutdown),
                });
                ui_state.lock().set_callbacks(callbacks);

                if auto_wake {
                    spawn_wake_runtime(
                        wake_spec,
                        Arc::clone(&runtime_slot),
                        Arc::clone(&waking),
                        Arc::clone(&pending_first_meet_greet),
                        Arc::clone(&ui_state),
                    );
                }

                let ui_res = run_desktop_ui(ui_state);
                if let Err(ref e) = ui_res {
                    let msg = his().fmt_error_ui_crash_failed(&e.to_string()).into_string();
                    log_startup_error(&project_root, &msg);
                    #[cfg(windows)]
                    if is_gui_default {
                        show_error_dialog(his().error(ErrKey::ErrorUiCrashTitle).as_str(), &msg);
                    }
                }
                // Deterministic graceful teardown: stop runtime/mobile/bus, bound tokio shutdown, release mutex.
                shutdown.run_once();
                tokio_rt.shutdown_timeout(std::time::Duration::from_secs(2));
                #[cfg(windows)]
                drop(single_instance);
                if !shutdown.drained_cleanly() {
                    let exit_code = if ui_res.is_err() { 1 } else { 0 };
                    tracing::warn!(
                        exit_code,
                        "background runtime teardown did not finish within bound; terminating process cleanly without CRT deadlock"
                    );
                    force_terminate_process(exit_code);
                }
                shutdown.mark_completed();
                ui_res?;
            }
        }
        Cmd::Chat {
            engine: ef,
            adapter,
            json: use_json,
            max_tokens,
        } => {
            let (mpath, kernel) = ef.backend(&home)?;
            println!("Loading {}", mpath.display());
            chat(adapter, use_json, max_tokens, |req| native_generate(kernel.as_ref(), req))?;
        }
        Cmd::Verify { engine: ef } | Cmd::Bench { engine: ef } => {
            let (_, kernel) = ef.backend(&home)?;
            let probe = diagnostic_scene("good morning", 0)?;
            let req = diagnostic_turn("speech", probe.messages, None, wife_mind::brain::RUNAWAY_MAX_TOKENS);
            let tokens = kernel.count_messages_tokens(&req.messages);
            println!("brain input {tokens} tokens");
            native_generate(kernel.as_ref(), &req)?;
            if bench {
                native_generate(kernel.as_ref(), &req)?;
            }
        }
        Cmd::Golden => {
            run_golden()?;
        }
    }
    Ok(())
}

struct DiagnosticScene {
    messages: Vec<(String, String)>,
    contract: SpeechContract,
}

/// Diagnostics use the embedded default card and an empty DB.
fn diagnostic_scene(input: &str, _previous: usize) -> Result<DiagnosticScene> {
    let profile: serde_json::Value =
        serde_json::from_str(wife_core::embedded_assets::DEFAULT_WIFE_PROFILE_JSON)?;
    let ctx = wife_core::i18n::LocaleContext::new(wife_core::i18n::Lang::Zh);
    let caps = wife_mind::capability::CapabilitySet::new(
        [false; 19],
        wife_mind::capability::BodyCapabilityGate::from_flags(
            wife_mind::capability::BodyGateFlags::default(),
        ),
    );
    let slots = wife_mind::slots::SensorySlotStore::new();
    let epoch = wife_mind::context_epoch::ContextEpochState::new(
        wife_mind::context_epoch::ContextTier::Daily131K,
        "2026-12-23".into(),
    );
    let card = CharacterCardV6View::from_profile("diagnostic", "you", "you", &profile);
    let assembled = assemble_5layer_messages(&Assemble5LayerRequest {
        her: &ctx.her(),
        his_lang: ctx.his().lang(),
        caps: &caps,
        slots: &slots,
        epoch: &epoch,
        card: &card,
        user_understanding: &[],
        requirements_her_text: &[],
        relationship_stage: 3,
        lived_attitudes: &[],
        self_narrative: &[],
        turn: &CurrentTurnInput {
            user_text: input,
            beat_mode: BeatMode::Single,
            now: 1_770_000_000.0,
            ..Default::default()
        },
        attention_focus_slots: None,
        spatiotemporal_cues: Vec::new(),
    });
    let contract = SpeechContract::from_beat_mode(
        BeatMode::Single,
        SpeechContractOptions {
            mobile: false,
            allow_body: true,
            body_limits: BodyLimits::default(),
        },
    );
    Ok(DiagnosticScene {
        contract,
        messages: assembled.messages,
    })
}

fn run_golden() -> Result<()> {
    let probe = diagnostic_scene("good morning", 1)?;
    let mut dec = probe.contract.decoder(Control::default());
    dec.feed_bytes(br#"{"inner_thought":"just woke up","voice":"good morning!"}"#)?;
    let parsed = dec.finish()?;
    anyhow::ensure!(
        parsed.utterance() == "good morning!"
            && probe.messages.len() == 2
            && !probe.messages[0].1.is_empty()
            && probe.messages[1].1.contains("good morning"),
        "diagnostic contract mismatch"
    );
    println!("verified message and voice protocol");
    Ok(())
}

#[test]
fn diagnostics_use_the_bundled_card_without_a_user_database() {
    run_golden().unwrap();
    let a = diagnostic_scene("A", 48).unwrap();
    let b = diagnostic_scene("B", 48).unwrap();
    assert_eq!(a.messages[0], b.messages[0]);
    assert_ne!(a.messages[1], b.messages[1]);
    assert!(!a.contract.allow_follow);
}

fn diagnostic_turn(
    adapter: &str,
    messages: Vec<(String, String)>,
    schema: Option<serde_json::Value>,
    max_tokens: usize,
) -> TurnRequest {
    TurnRequest {
        cloud_scope: None,
        adapter: adapter.to_string(),
        messages,
        schema,
        max_tokens,
        sampling: Default::default(),
        control_vectors: Vec::new(),
        think: false,
        think_budget: None,
        task_id: if adapter == "speech" { "speech_ja".to_string() } else { adapter.to_string() },
        images: Vec::new(),
        epoch_checkpoint_id: None,
        assistant_prefill: None,
    }
}

fn native_generate(kernel: &dyn BrainClient, turn: &TurnRequest) -> Result<String> {
    let start = Instant::now();
    let mut first = None;
    let mut out = String::new();
    kernel
        .stream_turn(turn, &AtomicBool::new(false), &mut |piece| {
            first.get_or_insert_with(|| start.elapsed());
            print!("{piece}");
            let _ = io::stdout().flush();
            out.push_str(piece);
        })
        .map_err(anyhow::Error::msg)?;
    println!("\n  [first {:?}, total {:?}]", first.unwrap_or_default(), start.elapsed());
    Ok(out)
}

fn chat(
    adapter: String,
    use_json: bool,
    max_tokens: usize,
    mut generate: impl FnMut(&TurnRequest) -> Result<String>,
) -> Result<()> {
    println!("default card diagnostic, adapter {adapter}. Type /quit to exit.");

    let stdin = io::stdin();
    for line in stdin.lock().lines().map_while(Result::ok) {
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input == "/quit" || input == "/exit" {
            break;
        }
        let probe = diagnostic_scene(input, 0)?;
        let schema = use_json.then(|| probe.contract.fsm_schema());
        let req = diagnostic_turn(&adapter, probe.messages, schema, max_tokens);

        print!("> ");
        io::stdout().flush()?;
        let out = generate(&req)?;
        if use_json {
            let mut dec = probe.contract.decoder(Control::default());
            dec.feed_bytes(out.as_bytes())?;
            let parsed = dec.finish()?;
            println!("  parsed voice {}", parsed.utterance());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn desktop_actions_do_not_own_the_window_or_the_previous_character_database() {
        let workspace = wife_core::TestWorkspace::new("desktop_actions");
        let root = workspace.path();
        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = OutputBus::new();
        let window = Arc::new(Mutex::new(
            WifeUiState::open_headless(root.clone(), root.join("Wife.exe"), None, bus.clone(), None)
                .unwrap(),
        ));
        let db = Arc::downgrade(&window.lock().db);
        let view = Arc::downgrade(&window);
        let slot = Arc::new(Mutex::new(None));
        let waking = Arc::new(Mutex::new(Transition::Idle));
        let shutdown = DesktopShutdown::new(slot.clone(), waking.clone(), None, bus.clone());
        let callbacks = wire_ui_callbacks(UiCallbackContext {
            runtime_slot: &slot,
            waking: &waking,
            pending_first_meet_greet: &Arc::new(AtomicBool::new(false)),
            wake_spec: DesktopWakeSpec {
                project_root: root,
                engine_flags: EngineFlags::default(),
                no_tts: true,
                addon_port: 0,
                bus: bus.clone(),
                rt_handle: rt.handle().clone(),
                shutdown_requested: shutdown.requested_flag(),
            },
            ui_state: &window,
            shutdown,
        });
        let send = callbacks.on_send_text.clone().unwrap();
        window.lock().set_callbacks(callbacks);
        wife_ui::attach_bus_listeners(&window);
        let message = {
            let mut st = window.lock();
            st.spotlight.input_text = "a".into();
            let action = st.spotlight.submit_current_input().unwrap();
            st.handle_spotlight_action(action);
            let (_, mut actions) = st.take_pending_host_actions();
            let wife_ui::state::PendingHostAction::SendText(message) = actions.pop().unwrap() else {
                panic!("no desktop message generated")
            };
            message
        };
        send(message.clone());
        assert_eq!(window.lock().spotlight.input_text, "a");
        assert!(window.lock().spotlight.failed_send.is_some());
        assert!(!window.lock().status_message.is_empty());
        drop(window);
        assert!(view.upgrade().is_none() && db.upgrade().is_none());
        send(message);
        bus.emit(&OutputEvent::Notify {
            notice: "awake".into(),
            payload: json!({"status":"awake"}),
        });
        assert!(slot.lock().is_none());
    }

    #[test]
    fn desktop_retry_reuses_the_user_event_and_cannot_cross_a_role_switch() {
        use wife_mind::brain::Mind;
        use wife_services::audio_player::NullAudioSink;
        use wife_services::conversation::ConversationCoordinator;
        use wife_services::voice_out::VoiceOutPipeline;
        use wife_ui::state::PendingHostAction;

        struct Offline;
        impl BrainClient for Offline {
            fn stream_turn(
                &self, _: &TurnRequest, _: &AtomicBool, _: &mut dyn FnMut(&str),
            ) -> Result<(), String> {
                Err("offline".into())
            }

            fn adapter_call(&self, _: &TurnRequest, _: &AtomicBool) -> Result<String, String> {
                let fx: serde_json::Value =
                    serde_json::from_str(include_str!("../tests/fixtures/main_cjk.json")).unwrap();
                Ok(fx["mock_adapter_reply"].to_string())
            }

            fn base_call(&self, _: &TurnRequest, _: &AtomicBool) -> Result<String, String> {
                Err("offline".into())
            }
        }

        let ws = wife_core::TestWorkspace::new("desktop_retry_store");
        let root = ws.path();
        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = OutputBus::new();
        let mut view = WifeUiState::open_headless(
            root.clone(), root.join("Wife.exe"), None, bus.clone(), None,
        ).unwrap();
        let db = view.db.clone();
        let owner = Arc::new(Mind {
            character: view.character.clone(),
            db: db.clone(),
            memory: Arc::new(wife_mind::memory::Memory::new(db.clone(), None, true)),
            emotions: Arc::new(wife_mind::emotions::Emotions::new(
                db.clone(),
                Arc::new(|| false),
                Arc::new(wife_mind::emotions::Leanings::default),
            )),
            threads: Arc::new(wife_mind::threads::Threads::new(db.clone(), 0)),
            tz: chrono::FixedOffset::east_opt(0).unwrap(),
        });
        let voice = VoiceOutPipeline::from_config(wife_services::voice_out::VoiceOutConfig {
            output_bus: bus.clone(),
            tts: None,
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: String::new(),
            speak_enabled: Arc::new(AtomicBool::new(false)),
            rt_handle: rt.handle().clone(),
        });
        let coord = ConversationCoordinator::with_client(
            owner.clone(),
            Arc::new(Offline),
            Arc::new(voice),
            bus,
            rt.handle().clone(),
        );
        coord.set_sync_post_turn(true);
        let submit = |view: &mut WifeUiState| {
            let action = view.spotlight.submit_current_input().unwrap();
            view.handle_spotlight_action(action);
            let (_, mut actions) = view.take_pending_host_actions();
            let PendingHostAction::SendText(msg) = actions.pop().unwrap() else { panic!() };
            msg
        };
        view.spotlight.input_text = "A1".into();
        let message = submit(&mut view);
        assert!(send_desktop_message(&coord, &owner, &message).is_err());
        view.desktop_send_failed(message.clone(), UiKey::MainStatusSendFailed);
        let retry = submit(&mut view);
        assert_eq!(message.msg_id, retry.msg_id);
        assert!(send_desktop_message(&coord, &owner, &retry).is_err());
        let events = db.events(Some(&["user"]), 0, 0., 10, None);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].meta["msg_id"], retry.msg_id);
        let mut next = owner.clone_in_memory().unwrap();
        next.character.id = "B".into();
        let new_owner = Arc::new(next);
        coord.set_mind(new_owner.clone());
        view.spotlight.input_text = "A2".into();
        let late = submit(&mut view);
        assert!(send_desktop_message(&coord, &owner, &late).is_err());
        assert!(send_desktop_message(&coord, &new_owner, &late).is_err());
        assert!(new_owner.db.events(Some(&["user"]), events[0].id, 0., 10, None).is_empty());
    }

    #[test]
    fn desktop_shutdown_runs_cleanup_exactly_once() {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_c = Arc::clone(&hits);
        let shutdown = DesktopShutdown::from_cleanup(
            move || {
                std::thread::sleep(std::time::Duration::from_millis(20));
                hits_c.fetch_add(1, Ordering::SeqCst);
            },
            std::time::Duration::from_secs(1),
        );

        let mut handles = Vec::new();
        for _ in 0..4 {
            let s = Arc::clone(&shutdown);
            handles.push(std::thread::spawn(move || s.run_once()));
        }
        let ran_count = handles
            .into_iter()
            .map(|h| h.join().expect("join shutdown test thread"))
            .filter(|ran| *ran)
            .count();

        assert_eq!(ran_count, 1, "concurrent run_once must execute cleanup exactly once");
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert!(shutdown.drained_cleanly());
        assert!(!shutdown.run_once(), "subsequent run_once must be a no-op");
        assert_eq!(hits.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn desktop_shutdown_coordinates_with_in_flight_wake_transition_and_reports_timeout() {
        let slot: Arc<Mutex<Option<Arc<WifeRuntime>>>> = Arc::new(Mutex::new(None));
        let waking = Arc::new(Mutex::new(Transition::Waking));
        let bus = OutputBus::new();
        let shutdown = DesktopShutdown::new(Arc::clone(&slot), Arc::clone(&waking), None, bus);
        let w_bg = Arc::clone(&waking);
        let setter = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(60));
            *w_bg.lock() = Transition::Idle;
        });
        assert!(shutdown.run_once());
        assert!(
            shutdown.drained_cleanly(),
            "shutdown must wait for in-flight Transition::Waking to settle to Idle"
        );
        assert!(matches!(*waking.lock(), Transition::Idle));
        setter.join().unwrap();

        // Also verify hung cleanup sets drained_cleanly == false rather than pretending clean exit.
        let slow = DesktopShutdown::from_cleanup(
            || std::thread::sleep(std::time::Duration::from_millis(250)),
            std::time::Duration::from_millis(40),
        );
        assert!(slow.run_once());
        assert!(!slow.drained_cleanly());
    }

    #[test]
    fn voice_commit_polling_discovers_late_populated_slot_and_detects_wake_failure() {
        // 1. Late-populated runtime slot: polling starts while slot is None (Waking),
        //    then picks up the newly installed client and waits until it becomes ready.
        let slot: Arc<Mutex<Option<Arc<AtomicBool>>>> = Arc::new(Mutex::new(None));
        let waking = Arc::new(Mutex::new(Transition::Waking));
        let slot_bg = Arc::clone(&slot);
        let waking_bg = Arc::clone(&waking);
        let ready_flag = Arc::new(AtomicBool::new(false));
        let ready_bg = Arc::clone(&ready_flag);
        let producer = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(25));
            *slot_bg.lock() = Some(Arc::clone(&ready_bg));
            *waking_bg.lock() = Transition::Idle;
            std::thread::sleep(std::time::Duration::from_millis(25));
            ready_bg.store(true, Ordering::SeqCst);
        });

        let outcome = wait_for_voice_commit_tts_ready(
            &waking,
            VoiceCommitWaitConfig {
                timeout: std::time::Duration::from_secs(2),
                poll_interval: std::time::Duration::from_millis(5),
            },
            || slot.lock().clone(),
            |flag| flag.load(Ordering::SeqCst),
            || true,
        );
        producer.join().unwrap();
        assert_eq!(
            outcome,
            VoiceCommitTtsWait::Ready,
            "polling must re-fetch the runtime slot inside the loop instead of snapshotting unavailable"
        );

        // 2. Wake failure: Transition returns to Idle while slot remains None -> immediate WakeFailed.
        let empty_slot: Arc<Mutex<Option<Arc<AtomicBool>>>> = Arc::new(Mutex::new(None));
        let failed_waking = Arc::new(Mutex::new(Transition::Waking));
        let fw_bg = Arc::clone(&failed_waking);
        let fail_thread = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            *fw_bg.lock() = Transition::Idle;
        });
        let started = Instant::now();
        let failed_outcome = wait_for_voice_commit_tts_ready(
            &failed_waking,
            VoiceCommitWaitConfig {
                timeout: std::time::Duration::from_secs(5),
                poll_interval: std::time::Duration::from_millis(5),
            },
            || empty_slot.lock().clone(),
            |flag| flag.load(Ordering::SeqCst),
            || true,
        );
        fail_thread.join().unwrap();
        assert_eq!(failed_outcome, VoiceCommitTtsWait::WakeFailed);
        assert!(
            started.elapsed() < std::time::Duration::from_secs(1),
            "wake failure must exit promptly without spinning for the full timeout"
        );

        // 3. Cancellation / revision mismatch exits immediately.
        let cancelled = wait_for_voice_commit_tts_ready(
            &failed_waking,
            VoiceCommitWaitConfig {
                timeout: std::time::Duration::from_secs(5),
                poll_interval: std::time::Duration::from_millis(5),
            },
            || empty_slot.lock().clone(),
            |flag| flag.load(Ordering::SeqCst),
            || false,
        );
        assert_eq!(cancelled, VoiceCommitTtsWait::Cancelled);
    }

    #[test]
    fn commit_transition_guard_serializes_concurrent_wake_and_restores_idle_on_drop() {
        let waking = Arc::new(Mutex::new(Transition::Idle));
        let shutdown = AtomicBool::new(false);
        let guard = CommitTransitionGuard::acquire(
            &waking,
            std::time::Duration::from_millis(100),
            std::time::Duration::from_millis(5),
            || false,
        )
        .expect("must acquire Committing from Idle");

        assert!(matches!(*waking.lock(), Transition::Committing { wake: false }));
        assert!(!guard.is_wake_queued());
        // Simulate a concurrent Wake click queueing itself onto Transition::Committing.
        if let Transition::Committing { wake } = &mut *waking.lock() {
            *wake = true;
        }
        assert!(guard.is_wake_queued());
        // Atomic handoff on early return / commit end must transition directly to Waking
        // without passing through Idle.
        let handoff = guard.finish(WakeIntent::OnlyIfQueued, &shutdown, || false);
        assert_eq!(handoff, TransitionHandoff::Waking);
        assert!(matches!(*waking.lock(), Transition::Waking));
        *waking.lock() = Transition::Idle;

        // Early return / drop must still restore Idle so shutdown never hangs.
        {
            let _scoped = CommitTransitionGuard::acquire(
                &waking,
                std::time::Duration::from_millis(100),
                std::time::Duration::from_millis(5),
                || false,
            )
            .expect("must re-acquire Committing");
            assert!(matches!(*waking.lock(), Transition::Committing { wake: false }));
        }
        assert!(matches!(*waking.lock(), Transition::Idle));
    }

    #[test]
    fn atomic_transition_handoff_covers_stopping_committing_shutdown_and_runtime_present() {
        let shutdown = AtomicBool::new(false);
        let shutdown_active = AtomicBool::new(true);

        // 1. Stopping { wake: true } -> Waking atomically (no intermediate Idle gap).
        let waking = Mutex::new(Transition::Stopping { wake: true });
        assert_eq!(
            finish_transition_to_waking_or_idle(&waking, WakeIntent::OnlyIfQueued, &shutdown, || false),
            TransitionHandoff::Waking
        );
        assert!(matches!(*waking.lock(), Transition::Waking));

        // 2. Stopping { wake: false } -> Idle.
        *waking.lock() = Transition::Stopping { wake: false };
        assert_eq!(
            finish_transition_to_waking_or_idle(&waking, WakeIntent::OnlyIfQueued, &shutdown, || false),
            TransitionHandoff::Idle
        );
        assert!(matches!(*waking.lock(), Transition::Idle));

        // 3. Committing { wake: false } + WakeIntent::Always (paused runtime) -> Waking.
        *waking.lock() = Transition::Committing { wake: false };
        assert_eq!(
            finish_transition_to_waking_or_idle(&waking, WakeIntent::Always, &shutdown, || false),
            TransitionHandoff::Waking
        );
        assert!(matches!(*waking.lock(), Transition::Waking));

        // 4. Shutdown requested overrides queued wake -> Idle.
        *waking.lock() = Transition::Committing { wake: true };
        assert_eq!(
            finish_transition_to_waking_or_idle(
                &waking,
                WakeIntent::Always,
                &shutdown_active,
                || false,
            ),
            TransitionHandoff::Idle
        );
        assert!(matches!(*waking.lock(), Transition::Idle));

        // 5. Runtime already present suppresses duplicate wake -> Idle.
        *waking.lock() = Transition::Committing { wake: true };
        assert_eq!(
            finish_transition_to_waking_or_idle(&waking, WakeIntent::OnlyIfQueued, &shutdown, || true),
            TransitionHandoff::Idle
        );
        assert!(matches!(*waking.lock(), Transition::Idle));
    }

    #[test]
    fn commit_transition_guard_distinguishes_timeout_from_abort() {
        let busy = Arc::new(Mutex::new(Transition::Waking));

        let timed_out = CommitTransitionGuard::acquire(
            &busy,
            std::time::Duration::from_millis(20),
            std::time::Duration::from_millis(5),
            || false,
        );
        assert!(matches!(timed_out, Err(CommitAcquireError::TimedOut)));

        let aborted = CommitTransitionGuard::acquire(
            &busy,
            std::time::Duration::from_secs(5),
            std::time::Duration::from_millis(5),
            || true,
        );
        assert!(matches!(aborted, Err(CommitAcquireError::Aborted)));
    }

    #[test]
    fn window_focus_priority_matches_borderless_wife_windows_without_ws_caption() {
        let visible_modal = wife_window_focus_priority(&WindowFocusCandidate {
            title: "Wife",
            visible: true,
            owned: false,
        });
        let visible_capsule = wife_window_focus_priority(&WindowFocusCandidate {
            title: wife_ui::SPOTLIGHT_WINDOW_TITLE,
            visible: true,
            owned: false,
        });
        let hidden_capsule = wife_window_focus_priority(&WindowFocusCandidate {
            title: wife_ui::SPOTLIGHT_WINDOW_TITLE,
            visible: false,
            owned: false,
        });
        let hidden_modal = wife_window_focus_priority(&WindowFocusCandidate {
            title: "Wife",
            visible: false,
            owned: false,
        });

        assert!(visible_modal.is_some());
        assert!(visible_capsule.is_some());
        assert!(hidden_capsule.is_some());
        assert!(hidden_modal.is_some());
        assert!(visible_modal > visible_capsule);
        assert!(visible_capsule > hidden_capsule);
        assert!(hidden_capsule > hidden_modal);

        // Owned windows, context menu popup, empty titles, and foreign windows must be ignored.
        assert_eq!(
            wife_window_focus_priority(&WindowFocusCandidate {
                title: "Wife",
                visible: true,
                owned: true,
            }),
            None
        );
        assert_eq!(
            wife_window_focus_priority(&WindowFocusCandidate {
                title: wife_ui::spotlight::CTX_MENU_WINDOW_TITLE,
                visible: false,
                owned: false,
            }),
            None
        );
        assert_eq!(
            wife_window_focus_priority(&WindowFocusCandidate {
                title: "",
                visible: true,
                owned: false,
            }),
            None
        );
        assert_eq!(
            wife_window_focus_priority(&WindowFocusCandidate {
                title: "Default IME",
                visible: false,
                owned: false,
            }),
            None
        );
    }
}
