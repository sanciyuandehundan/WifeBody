#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod lifecycle;
mod sim;

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use parking_lot::Mutex;
use wife_core::character::{load_character, Character};
use wife_core::config::WifeConfig;
use wife_core::output_bus::OutputBus;
use wife_i18n::{his, ErrKey, Lang, UiKey};
use wife_mind::brain::{BrainClient, TurnRequest};
use wife_mind::capability::{BodyCapabilityGate, BodyGateFlags, CapabilitySet};
use wife_mind::cognition::input_assembler::{AssembledBrainInput, InputAssembleRequest, InputAssembler};
use wife_mind::cognition::snapshot::{BeatMode, CharacterCardV6View, CurrentTurnInput};
use wife_mind::context_epoch::{ContextEpochState, ContextTier};
use wife_mind::protocol::{BodyLimits, Control, SpeechContract, SpeechContractOptions};
use wife_mind::slots::SenseSlotStore;
use wife_services::bootstrap::{default_manifest_path, WifeRuntime, WifeRuntimeConfig};
use wife_services::mind_loop::continuous_mind::UserInputOptions;
use wife_services::models::catalog;
use wife_services::models::native::{self, NativeKernel};
use wife_ui::{run_desktop_ui, RuntimeCommand, WifeUiState};

use crate::lifecycle::{ensure_portable_home, prepare_lifecycle, LifecycleConfig};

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
        let manifest = catalog::read_manifest(&path)?;
        let kernel = native::open(&path, manifest, Lang::Ja, false)?;
        Ok((path, kernel))
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Launches the full desktop runtime (mind + native WifeBrainKernel + Addon v2 + Zero-UI).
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
    /// Runs the deterministic Sense-layer NDJSON simulator (`Wife.exe sim`).
    Sim(sim::SimArgs),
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
    ensure_portable_home(&home)?;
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
        let _ = writeln!(
            f,
            "[{}] {msg}",
            chrono::Local::now().format("%Y-%m-%d %H:%M:%S")
        );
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
        MessageBoxW(
            std::ptr::null_mut(),
            m.as_ptr(),
            t.as_ptr(),
            MB_OK | MB_ICONERROR,
        );
    }
}

fn resolve_manifest(
    home: &wife_core::home::AppHome,
    manifest: Option<PathBuf>,
) -> Result<PathBuf> {
    match manifest {
        Some(path) if path.is_dir() => Ok(path.join(catalog::BRAIN_MANIFEST_FILENAME)),
        Some(path) => Ok(path),
        None => default_manifest_path(home),
    }
}

fn load_runtime_character(cfg_store: &WifeConfig) -> Result<Character> {
    load_character(cfg_store)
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

#[cfg(windows)]
const SINGLE_INSTANCE_MUTEX: &str = "Local\\WifeBody_SingleInstance";

#[cfg(windows)]
struct SingleInstanceGuard(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
impl SingleInstanceGuard {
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

    let Ok(exe_path) = std::env::current_exe() else {
        return false;
    };
    let mut ctx = SearchCtx {
        self_pid: unsafe { GetCurrentProcessId() },
        exe_path,
        found: std::ptr::null_mut(),
        best_priority: 0,
    };
    unsafe {
        EnumWindows(Some(enum_proc), (&mut ctx as *mut SearchCtx) as LPARAM);
        if !ctx.found.is_null() {
            ShowWindow(
                ctx.found,
                if IsIconic(ctx.found) != 0 {
                    SW_RESTORE
                } else {
                    SW_SHOW
                },
            );
            SetForegroundWindow(ctx.found);
            return true;
        }
    }
    false
}

fn main() -> Result<()> {
    #[cfg(windows)]
    attach_parent_console_if_cli();

    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let is_gui_default = std::env::args_os().len() <= 1;
    let cli = Cli::parse();
    let cmd = cli.cmd.unwrap_or(Cmd::Run {
        engine: EngineFlags::default(),
        no_tts: false,
        cli: false,
        addon_port: 0,
    });

    // `Wife.exe sim --render-only` runs cleanly without touching portable home directories.
    if let Cmd::Sim(args) = cmd {
        let home = wife_core::home::AppHome::resolve(cli.home.as_deref())?;
        return sim::run_sim(&home, args);
    }

    let (home, exe_path) = resolve_home_and_exe(cli.home.as_deref())?;
    let project_root = home.root().to_path_buf();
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
                    .coordinator()
                    .start_continuous_ticker_for_home(&home, &cfg_store)?;
                println!(
                    "WifeBody runtime started in CLI mode (addon ws://127.0.0.1:{}/v2/addon). Type messages + Enter or /quit to exit:",
                    runtime.bound_addon_addr().port()
                );
                let coord = runtime.coordinator();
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
                tokio_rt.shutdown_timeout(Duration::from_secs(2));
            } else {
                #[cfg(windows)]
                let single_instance = match SingleInstanceGuard::acquire(SINGLE_INSTANCE_MUTEX)? {
                    Some(guard) => guard,
                    None => {
                        for _ in 0..30 {
                            if focus_existing_wife_window() {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(100));
                        }
                        tokio_rt.shutdown_timeout(Duration::from_secs(1));
                        return Ok(());
                    }
                };
                let bus = OutputBus::new();
                bus.start();

                let init_cfg = WifeConfig::load(&project_root, None)?;
                let resolved_addon_port = if addon_port == 0 {
                    let raw_port = init_cfg.get_u64("addon_api_port", 18765);
                    let port = u16::try_from(raw_port).map_err(|_| {
                        anyhow::anyhow!("invalid addon_api_port {raw_port} in wife_config.json")
                    })?;
                    anyhow::ensure!(
                        port != 0,
                        "addon_api_port in wife_config.json must be non-zero"
                    );
                    port
                } else {
                    addon_port
                };

                let mut prepared = match prepare_lifecycle(LifecycleConfig {
                    home: home.clone(),
                    manifest: ef.manifest,
                    enable_tts: !no_tts,
                    addon_port: resolved_addon_port,
                    bus: bus.clone(),
                    rt_handle: rt_handle.clone(),
                }) {
                    Ok(p) => p,
                    Err(e) => {
                        let msg = his().fmt_error_ui_start_failed(&e.to_string()).into_string();
                        log_startup_error(&project_root, &msg);
                        #[cfg(windows)]
                        if is_gui_default {
                            show_error_dialog(
                                his().error(ErrKey::ErrorUiStartTitle).as_str(),
                                &msg,
                            );
                        }
                        bus.stop();
                        tokio_rt.shutdown_timeout(Duration::from_secs(1));
                        return Err(e);
                    }
                };

                let channels = prepared
                    .channels()
                    .expect("fresh prepared lifecycle always has channels");
                let mut state = WifeUiState::with_channels(
                    project_root.clone(),
                    exe_path,
                    bus.clone(),
                    channels,
                    None,
                );
                if let Some(client) = prepared.mobile_client() {
                    state.attach_mobile_client(Some(client), rt_handle.clone());
                }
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

                let auto_wake = state.devices.auto_wake;
                if !auto_wake {
                    state.status_message = his().text(UiKey::MainStatusStartPrompt).into_string();
                }

                let ui_state = Arc::new(Mutex::new(state));
                let lifecycle = prepared.spawn(Some(Arc::downgrade(&ui_state)))?;
                if auto_wake {
                    lifecycle.send(RuntimeCommand::Wake);
                }

                let ui_res = run_desktop_ui(ui_state);
                if let Err(ref e) = ui_res {
                    let msg = his().fmt_error_ui_crash_failed(&e.to_string()).into_string();
                    log_startup_error(&project_root, &msg);
                    #[cfg(windows)]
                    if is_gui_default {
                        show_error_dialog(
                            his().error(ErrKey::ErrorUiCrashTitle).as_str(),
                            &msg,
                        );
                    }
                }

                let drained = lifecycle.shutdown(Duration::from_secs(3));
                tokio_rt.shutdown_timeout(Duration::from_secs(2));
                #[cfg(windows)]
                drop(single_instance);
                if !drained {
                    let exit_code = if ui_res.is_err() { 1 } else { 0 };
                    tracing::warn!(
                        exit_code,
                        "lifecycle actor teardown exceeded bound; terminating process cleanly"
                    );
                    force_terminate_process(exit_code);
                }
                ui_res?;
            }
        }
        Cmd::Sim(_) => unreachable!("handled above"),
        Cmd::Chat {
            engine: ef,
            adapter,
            json: use_json,
            max_tokens,
        } => {
            let (mpath, kernel) = ef.backend(&home)?;
            println!("Loading {}", mpath.display());
            chat(adapter, use_json, max_tokens, |req| {
                native_generate(kernel.as_ref(), req)
            })?;
        }
        Cmd::Verify { engine: ef } | Cmd::Bench { engine: ef } => {
            let (_, kernel) = ef.backend(&home)?;
            let probe = diagnostic_scene("good morning")?;
            let req = diagnostic_turn(
                "speech",
                probe.input,
                wife_mind::brain::RUNAWAY_MAX_TOKENS,
            );
            let tokens = kernel.count_messages_tokens(req.input.messages());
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
    input: AssembledBrainInput,
    contract: SpeechContract,
}

/// Diagnostics use a minimal inline V6 card and the sealed one-way InputAssembler pipeline.
fn diagnostic_scene(input: &str) -> Result<DiagnosticScene> {
    let profile: serde_json::Value = serde_json::json!({
        "schema_version": wife_core::character::CHARACTER_SCHEMA_VERSION,
        "her_lang": "ja",
        "runtime_persona": {
            "character_name": "diagnostic",
            "husband_address": "you"
        }
    });
    let ctx = wife_i18n::LocaleContext::new(Lang::Zh);
    let caps = CapabilitySet::new(
        [false; 19],
        BodyCapabilityGate::from_flags(BodyGateFlags::default()),
    );
    let store = SenseSlotStore::new();
    let empty_revs = std::collections::HashMap::new();
    let epoch = ContextEpochState::new(ContextTier::Daily131K, "2026-12-30".into());
    let card = CharacterCardV6View::from_profile("diagnostic", "you", "you", &profile);
    let assembled = InputAssembler::assemble(&InputAssembleRequest {
        her: &ctx.her(),
        his_lang: ctx.his().lang(),
        caps: &caps,
        slots: &store,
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
        last_sense_revisions: &empty_revs,
        foreground_allowlist: None,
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
        input: assembled,
    })
}

fn run_golden() -> Result<()> {
    let probe = diagnostic_scene("good morning")?;
    let mut dec = probe.contract.decoder(Control::default());
    dec.feed_bytes(br#"{"inner_thought":"just woke up","voice":"good morning!"}"#)?;
    let parsed = dec.finish()?;
    let msgs = probe.input.messages();
    anyhow::ensure!(
        parsed.utterance() == "good morning!"
            && msgs.len() == 2
            && !msgs[0].1.is_empty()
            && msgs[1].1.contains("good morning"),
        "diagnostic contract mismatch"
    );
    println!("verified message and voice protocol");
    Ok(())
}

fn diagnostic_turn(
    adapter: &str,
    input: AssembledBrainInput,
    max_tokens: usize,
) -> TurnRequest {
    TurnRequest {
        adapter: adapter.to_string(),
        input,
        max_tokens,
        sampling: Default::default(),
        control_vectors: Vec::new(),
        think: false,
        think_budget: None,
        task_id: if adapter == "speech" {
            "speech_ja".to_string()
        } else {
            adapter.to_string()
        },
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
    println!(
        "\n  [first {:?}, total {:?}]",
        first.unwrap_or_default(),
        start.elapsed()
    );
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
        let probe = diagnostic_scene(input)?;
        let req = diagnostic_turn(&adapter, probe.input, max_tokens);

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

    #[test]
    fn diagnostics_use_the_bundled_card_without_a_user_database() {
        run_golden().unwrap();
        let a = diagnostic_scene("A").unwrap();
        let b = diagnostic_scene("B").unwrap();
        assert_eq!(a.input.messages()[0], b.input.messages()[0]);
        assert_ne!(a.input.messages()[1], b.input.messages()[1]);
        assert!(!a.contract.allow_follow);
    }

    #[cfg(windows)]
    #[test]
    fn named_mutex_blocks_second_instance_until_released() {
        let name = format!("Local\\WifeBody_SingleInstance_Test_{}", std::process::id());
        let first = SingleInstanceGuard::acquire(&name).unwrap();
        assert!(first.is_some(), "first mutex acquisition must succeed");
        assert!(
            SingleInstanceGuard::acquire(&name).unwrap().is_none(),
            "duplicate instance must be rejected"
        );
        drop(first);
        assert!(
            SingleInstanceGuard::acquire(&name).unwrap().is_some(),
            "mutex must be reacquirable after drop"
        );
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

        assert!(visible_modal > visible_capsule);
        assert!(visible_capsule > hidden_capsule);
        assert!(hidden_capsule > hidden_modal);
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
    }
}
