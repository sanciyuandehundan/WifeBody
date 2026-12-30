//! Domain 5 & Domain 7 single-owner channel-driven `LifecycleActor`.
//!
//! Owns `Option<Arc<WifeRuntime>>` exclusively on one serialized actor thread, consuming typed
//! `RuntimeCommand` messages from `wife-ui` and publishing immutable `Arc<UiProjection>` +
//! `Arc<DesktopProjection>` snapshots over `tokio::sync::watch`.
//!
//! Architectural guarantees:
//! - ZERO `Arc<Mutex<Option<Arc<WifeRuntime>>>>` shared runtime slots!
//! - ZERO 4-state `Transition` mutex or sleep-polling transition guards!
//! - ZERO `Database` or `WifeConfig::save()` inside `wife-ui`!
//! - Deterministic bounded shutdown via channel send + `JoinHandle` / completion signal.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use anyhow::{bail, ensure, Result};
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio::sync::{mpsc, watch};
use wife_core::autostart::{AutoStartBackend, Win32RunRegistry, GPU_PREFERENCES};
use wife_core::character::{load_character, Character};
use wife_core::config::{
    detect_os_ui_language, resolve_project_path, write_text_atomic, WifeConfig,
};
use wife_core::home::AppHome;
use wife_core::output_bus::{OutputBus, OutputEvent, OutputEventKind, OutputSubscriptionId};
use wife_core::projection::{HostStateSnapshot, UiProjection};
use wife_i18n::{his, ErrKey, Lang, UiKey};
use wife_mind::db::Database;
use wife_mind::emotions::{leaning, Emotions, FEELINGS};
use wife_mind::policy::{
    CharacterPolicyOverrides, PolicyAuthority, PreferencePolicy, SettingsState,
};
use wife_mind::threads::Threads;
use wife_services::bootstrap::{
    default_manifest_path, resolve_active_voice_dir, WifeRuntime, WifeRuntimeConfig,
};
use wife_services::mind_loop::characters::{
    apply_imported_card_to_dir, create_character, default_backchannels, import_character_card,
    language_code, load_profile, save_profile, scan_characters, scan_voice_samples,
    CreateCharacterRequest,
};
use wife_services::mind_loop::continuous_mind::{ContinuousMind, UserInputOptions};
use wife_services::models::NativeAsrPaths;
use wife_services::outputs::addons::process_mgr::{
    desktop_addons, AddonProcessManager, LaunchKind,
};
use wife_services::senses::mobile::{DirectMobileHostSink, MobileService};
use wife_ui::{
    extract_event_media, format_timestamp, humanize_speak_strategy, humanize_thought_trigger,
    humanize_unsaid_reason, CreateCharacterCommand, DesktopProjection, DialogueItem,
    HumanThoughtEntry, MemoryItem, RuntimeCommand, RuntimeCommandSender,
    SaveCharacterProfileCommand, UiRuntimeChannels, UnsaidEntry, WifeUiState,
};

const GPU_PREF_VALUE: &str = "GpuPreference=1;";

/// Startup parameters for constructing a desktop `LifecycleActor`.
#[derive(Clone)]
pub struct LifecycleConfig {
    pub home: AppHome,
    pub manifest: Option<PathBuf>,
    pub enable_tts: bool,
    pub addon_port: u16,
    pub bus: OutputBus,
    pub rt_handle: tokio::runtime::Handle,
}

/// Handle returned to `main.rs` for starting the actor, attaching UI state, and bounded shutdown.
pub struct LifecycleHandle {
    cmd_tx: RuntimeCommandSender,
    shutdown_flag: Arc<AtomicBool>,
    done_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    drained_cleanly: AtomicBool,
}

impl LifecycleHandle {
    pub fn send(&self, cmd: RuntimeCommand) -> bool {
        self.cmd_tx.send(cmd)
    }

    #[cfg(test)]
    pub fn drained_cleanly(&self) -> bool {
        self.drained_cleanly.load(Ordering::SeqCst)
    }

    /// Requests actor teardown and waits up to `timeout` for deterministic completion.
    pub fn shutdown(&self, timeout: Duration) -> bool {
        self.shutdown_flag.store(true, Ordering::SeqCst);
        let _ = self.cmd_tx.send(RuntimeCommand::Quit);
        let drained = if let Some(rx) = self.done_rx.lock().take() {
            rx.recv_timeout(timeout).is_ok()
        } else {
            true
        };
        if drained {
            if let Some(h) = self.thread.lock().take() {
                let _ = h.join();
            }
            self.drained_cleanly.store(true, Ordering::SeqCst);
        }
        drained
    }
}

/// Prepared actor ready to build `WifeUiState` with channels and start on a dedicated thread.
pub struct PreparedLifecycle {
    actor: LifecycleActor,
    cmd_rx: mpsc::UnboundedReceiver<RuntimeCommand>,
    cmd_tx: RuntimeCommandSender,
    channels: UiRuntimeChannels,
    shutdown_flag: Arc<AtomicBool>,
    mobile_client: Option<wife_services::senses::mobile::MobileClient>,
}

impl PreparedLifecycle {
    pub fn channels(&mut self) -> Option<UiRuntimeChannels> {
        let (tx, _) = RuntimeCommandSender::channel();
        let (_, ui_rx) = watch::channel(Arc::new(UiProjection::default()));
        let (_, desk_rx) = watch::channel(Arc::clone(&self.actor.last_desktop));
        let placeholder = UiRuntimeChannels::new(tx, ui_rx, desk_rx);
        Some(std::mem::replace(&mut self.channels, placeholder))
    }

    pub fn mobile_client(&self) -> Option<wife_services::senses::mobile::MobileClient> {
        self.mobile_client.clone()
    }

    /// Starts the serialized `LifecycleActor` thread with an optional weak UI reference
    /// (used strictly for voice preview playback, Her-PC modal open notifications, and live
    /// Her-PC preview polling).
    pub fn spawn(mut self, ui_state: Option<Weak<Mutex<WifeUiState>>>) -> Result<LifecycleHandle> {
        if let Some(ref ui_weak) = ui_state {
            let ui_sub = ui_weak.clone();
            let sub_id = self.actor.cfg.bus.subscribe_kinds(
                &[OutputEventKind::Notify],
                Arc::new(move |ev| {
                    let OutputEvent::Notify { notice, payload } = ev else {
                        return;
                    };
                    let kind = payload
                        .get("kind")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or(notice.as_str());
                    if kind != "open_her_pc" {
                        return;
                    }
                    let Some(ui) = ui_sub.upgrade() else {
                        return;
                    };
                    let mut st = ui.lock();
                    let target = payload
                        .get("character_id")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or(st.character.id.as_str());
                    if target == st.character.id
                        && st.policy.her_life_enabled
                        && st.policy.her_pc_enabled
                    {
                        st.open_her_pc();
                    }
                }),
            );
            self.actor.her_pc_bus_sub = Some(sub_id);
        }
        self.actor.ui_state = ui_state;
        let cmd_tx = self.cmd_tx;
        let cmd_rx = self.cmd_rx;
        let shutdown_flag = self.shutdown_flag;
        let mut actor = self.actor;
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("wife-lifecycle-actor".into())
            .spawn(move || {
                actor.run_loop(cmd_rx);
                let _ = done_tx.send(());
            })?;
        Ok(LifecycleHandle {
            cmd_tx,
            shutdown_flag,
            done_rx: Mutex::new(Some(done_rx)),
            thread: Mutex::new(Some(thread)),
            drained_cleanly: AtomicBool::new(false),
        })
    }
}

/// Prepare initial projections, sleeping DB, and channels synchronously before UI creation.
pub fn prepare_lifecycle(cfg: LifecycleConfig) -> Result<PreparedLifecycle> {
    let wife_cfg = WifeConfig::load(cfg.home.root(), None)?;
    wife_i18n::global().set_his_lang(wife_cfg.ui_language());
    let (character, offline_db) = if wife_cfg.get_str("active_character_profile").trim().is_empty() {
        (Character::blank_canvas(), None)
    } else {
        let ch = load_character(&wife_cfg)?;
        let db = Arc::new(open_character_db(&ch)?);
        (ch, Some(db))
    };
    let policy = Arc::new(PolicyAuthority::from_config(
        &wife_cfg,
        CharacterPolicyOverrides::default(),
    ));
    if let Some(ref db) = offline_db {
        policy.reload_overrides_from_store(db.as_ref());
    }

    // Start standby MobileService when sleeping so pairing/settings work even before Wake;
    // when Wake starts WifeRuntime, runtime owns its own DirectMobileHostSink cleanly.
    let mobile_standby = start_mobile_standby(&cfg.home, &policy, &cfg.rt_handle);
    let mobile_client = mobile_standby.as_ref().map(MobileService::client);

    let init_policy = policy.snapshot().preferences.clone();
    let initial_desktop = Arc::new(if let Some(ref db) = offline_db {
        build_desktop_projection(&ProjectionInput {
            home: &cfg.home,
            cfg: &wife_cfg,
            character: &character,
            db,
            policy: &init_policy,
            awake: false,
            revision: 1,
            avatar_revision: 0,
            status_message: None,
        })
    } else {
        let mut minimal = DesktopProjection::minimal(wife_cfg.clone(), character.clone());
        minimal.policy = init_policy;
        minimal
    });
    let initial_ui = Arc::new(build_sleeping_ui_projection(
        &wife_cfg,
        &character,
        &policy,
        offline_db.as_deref(),
    ));

    let (cmd_tx, cmd_rx) = RuntimeCommandSender::channel();
    let (ui_tx, ui_rx) = watch::channel(Arc::clone(&initial_ui));
    let (desktop_tx, desktop_rx) = watch::channel(Arc::clone(&initial_desktop));
    let channels = UiRuntimeChannels::new(cmd_tx.clone(), ui_rx, desktop_rx);
    let shutdown_flag = Arc::new(AtomicBool::new(false));

    let addon_processes = AddonProcessManager::new(Some(cfg.home.root().to_path_buf()));
    let actor = LifecycleActor {
        cfg,
        wife_cfg,
        character,
        offline_db,
        offline_policy: policy,
        runtime: None,
        mobile_standby,
        addon_processes,
        ui_tx,
        desktop_tx,
        last_desktop: initial_desktop,
        projection_rev: 1,
        avatar_rev: 0,
        pending_first_meet_greet: false,
        shutdown_flag: Arc::clone(&shutdown_flag),
        ui_state: None,
        ui_forward_task: None,
        her_pc_bus_sub: None,
        her_pc_preview_task: None,
    };

    Ok(PreparedLifecycle {
        actor,
        cmd_rx,
        cmd_tx,
        channels,
        shutdown_flag,
        mobile_client,
    })
}

struct LifecycleActor {
    cfg: LifecycleConfig,
    wife_cfg: WifeConfig,
    character: Character,
    offline_db: Option<Arc<Database>>,
    offline_policy: Arc<PolicyAuthority>,
    runtime: Option<Arc<WifeRuntime>>,
    mobile_standby: Option<MobileService>,
    addon_processes: AddonProcessManager,
    ui_tx: watch::Sender<Arc<UiProjection>>,
    desktop_tx: watch::Sender<Arc<DesktopProjection>>,
    last_desktop: Arc<DesktopProjection>,
    projection_rev: u64,
    avatar_rev: u64,
    pending_first_meet_greet: bool,
    shutdown_flag: Arc<AtomicBool>,
    ui_state: Option<Weak<Mutex<WifeUiState>>>,
    ui_forward_task: Option<tokio::task::JoinHandle<()>>,
    her_pc_bus_sub: Option<OutputSubscriptionId>,
    her_pc_preview_task: Option<tokio::task::JoinHandle<()>>,
}

impl LifecycleActor {
    fn run_loop(&mut self, mut cmd_rx: mpsc::UnboundedReceiver<RuntimeCommand>) {
        while let Some(cmd) = cmd_rx.blocking_recv() {
            if matches!(cmd, RuntimeCommand::Quit) || self.shutdown_flag.load(Ordering::SeqCst) {
                self.teardown_all();
                break;
            }
            self.handle_command(cmd);
        }
        self.teardown_all();
    }

    fn cancel_her_pc_preview(&mut self) {
        if let Some(handle) = self.her_pc_preview_task.take() {
            handle.abort();
        }
        if let Some(ui) = self.ui_state.as_ref().and_then(Weak::upgrade) {
            let mut st = ui.lock();
            st.her_pc_preview.open = false;
            st.her_pc_preview.polling = false;
        }
    }

    fn teardown_all(&mut self) {
        self.cancel_her_pc_preview();
        self.addon_processes.stop_all();
        if let Some(id) = self.her_pc_bus_sub.take() {
            self.cfg.bus.unsubscribe(id);
        }
        if let Some(h) = self.ui_forward_task.take() {
            h.abort();
        }
        wife_ui::voice::clear_tts_client();
        if let Some(rt) = self.runtime.take() {
            rt.stop();
            drop(rt);
        }
        if let Some(mut svc) = self.mobile_standby.take() {
            svc.stop();
        }
        self.offline_db = None;
        self.cfg.bus.stop();
    }

    fn handle_command(&mut self, cmd: RuntimeCommand) {
        match cmd {
            RuntimeCommand::Wake => self.handle_wake(),
            RuntimeCommand::Rest => self.handle_rest(),
            RuntimeCommand::FirstMeetGreet => self.handle_first_meet_greet(),
            RuntimeCommand::Quit => self.teardown_all(),
            RuntimeCommand::SendText(message) => self.handle_send_text(message),
            RuntimeCommand::Interrupt => {
                if let Some(ref rt) = self.runtime {
                    let _ = rt.coordinator().interrupt_active_turn(None);
                }
            }
            RuntimeCommand::ConfirmVoice(edited) => {
                if let Some(ref rt) = self.runtime {
                    let coord = rt.coordinator();
                    let _ = std::thread::Builder::new()
                        .name("wife-ui-voice-confirm".into())
                        .spawn(move || {
                            let _ = coord.confirm_pending_voice(edited.as_deref());
                        });
                }
            }
            RuntimeCommand::CancelVoice => {
                if let Some(ref rt) = self.runtime {
                    rt.coordinator().discard_pending_voice();
                }
            }
            RuntimeCommand::PushToTalk(down) => self.handle_push_to_talk(down),
            RuntimeCommand::SetUiLanguage(lang) => self.handle_set_ui_language(lang),
            RuntimeCommand::UpdateConfigPatch {
                patch,
                reload_policy,
            } => self.handle_config_patch(patch, reload_policy),
            RuntimeCommand::SetAutoStart { enabled, exe_path } => {
                let reg = Win32RunRegistry;
                let _ = wife_core::autostart::set_enabled_with(&reg, &exe_path, enabled);
                self.publish_projection(None);
            }
            RuntimeCommand::ToggleIgpuApp { path, enable } => {
                let msg = match apply_igpu_toggle(&mut self.wife_cfg, &GPU_PREFERENCES, &path, enable)
                {
                    Ok(()) => None,
                    Err(e) => Some(e.to_string()),
                };
                self.publish_projection(msg);
            }
            RuntimeCommand::ToggleSandbox { enabled } => {
                self.wife_cfg
                    .values
                    .insert("her_sandbox_enabled".into(), json!(enabled));
                let _ = self.wife_cfg.save();
                self.reload_policy_and_publish(None);
            }
            RuntimeCommand::EnableSandboxElevated => {
                let _ = launch_sandbox_enable_elevated();
            }
            RuntimeCommand::BluetoothKeepaliveChanged { enabled, device } => {
                if let Some(ref rt) = self.runtime {
                    rt.set_bluetooth_keepalive(enabled, &device);
                }
            }
            RuntimeCommand::HotkeysChanged { .. } => {
                // Config keys were persisted via UpdateConfigPatch; UI event loop reads hotkeys_version.
            }
            RuntimeCommand::AddRequirement { text } => self.handle_add_requirement(&text),
            RuntimeCommand::UpdateRequirement { id, text } => {
                self.handle_update_requirement(id, &text);
            }
            RuntimeCommand::RemoveRequirement { id } => self.handle_remove_requirement(id),
            RuntimeCommand::DecideRequirement { id, accept } => {
                self.handle_decide_requirement(id, accept);
            }
            RuntimeCommand::RetryRequirement { id } => self.handle_retry_requirement(id),
            RuntimeCommand::SwitchCharacter { char_dir } => {
                self.handle_switch_character(&char_dir);
            }
            RuntimeCommand::CreateCharacter(req) => self.handle_create_character(req),
            RuntimeCommand::SaveCharacterProfile(req) => self.handle_save_character_profile(req),
            RuntimeCommand::ImportCharacterCard {
                card_json,
                replace_active,
                avatar_data_url,
            } => {
                self.handle_import_character_card(
                    &card_json,
                    replace_active,
                    avatar_data_url.as_deref(),
                );
            }
            RuntimeCommand::UploadAvatar { data_url, target } => {
                self.handle_upload_avatar(&data_url, &target);
            }
            RuntimeCommand::MarkFirstMeetGreeted => {
                self.with_active_db(|db| {
                    db.set_kv("cold_start.first_meet_greeted", &json!(true));
                });
                self.publish_projection(None);
            }
            RuntimeCommand::RecordAutoVoiceprintUtterance { count } => {
                self.with_active_db(|db| {
                    db.set_kv("cold_start.auto_voiceprint_count", &json!(count));
                });
                self.publish_projection(None);
            }
            RuntimeCommand::OpenHerPc => self.handle_open_her_pc(),
            RuntimeCommand::CloseHerPc => self.cancel_her_pc_preview(),
            RuntimeCommand::OpenAddonSettings { addon_id } => {
                self.handle_open_addon_settings(&addon_id);
            }
            RuntimeCommand::OpenClip { path, .. } => open_shell_path(&path),
            RuntimeCommand::PreviewVoice(path) => {
                if let Some(ui) = self.ui_state.as_ref().and_then(Weak::upgrade) {
                    wife_ui::voice::preview(&ui, &path);
                }
            }
            RuntimeCommand::PreviewReferenceVoice { emotion, path } => {
                if let Some(ui) = self.ui_state.as_ref().and_then(Weak::upgrade) {
                    wife_ui::voice::preview_reference(&ui, &emotion, &path);
                }
            }
            RuntimeCommand::PreviewDraftClip { index, path } => {
                if let Some(ui) = self.ui_state.as_ref().and_then(Weak::upgrade) {
                    wife_ui::voice::preview_draft_clip(&ui, index, &path);
                }
            }
            RuntimeCommand::StartVoiceAnalysis(dir) => {
                if let Some(ui) = self.ui_state.as_ref().and_then(Weak::upgrade) {
                    wife_ui::voice::analyze(&ui, &dir, None);
                }
            }
            RuntimeCommand::CommitVoiceExtraction(dir) => {
                self.handle_commit_voice_extraction(&dir);
            }
            RuntimeCommand::EnrollVoiceprint => {
                if let Some(ref rt) = self.runtime {
                    rt.audio_input().request_voiceprint_enroll();
                    let _ = rt.reload_policy();
                }
                self.cfg.bus.post(OutputEvent::Notify {
                    notice: "voiceprint_enroll_requested".into(),
                    payload: json!({
                        "kind": "voiceprint_enroll_requested",
                        "source": "desktop_ui",
                    }),
                });
            }
            RuntimeCommand::EnrollVoiceprintSlot {
                slot_index,
                condition,
            } => {
                if let Some(ref rt) = self.runtime {
                    rt.audio_input()
                        .request_voiceprint_enroll_slot(slot_index, condition);
                    let _ = rt.reload_policy();
                }
                self.cfg.bus.post(OutputEvent::Notify {
                    notice: "voiceprint_enroll_requested".into(),
                    payload: json!({
                        "kind": "voiceprint_enroll_requested",
                        "source": "desktop_ui_multi_condition",
                        "slot_index": slot_index,
                        "condition": condition.code(),
                    }),
                });
            }
            RuntimeCommand::ClearVoiceprint => self.handle_clear_voiceprint(),
            RuntimeCommand::DownloadModelSlot { slot_id, cancel } => {
                self.handle_download_model_slot(slot_id, cancel);
            }
            RuntimeCommand::RefreshProjection => self.publish_projection(None),
        }
    }

    fn handle_wake(&mut self) {
        if self.runtime.is_some() {
            self.cfg.bus.post(OutputEvent::Notify {
                notice: "awake".into(),
                payload: json!({ "status": "awake" }),
            });
            self.publish_projection(Some(his().text(UiKey::MainStatusAlreadyAwake).into_string()));
            return;
        }
        self.publish_projection(Some(his().text(UiKey::MainStatusWaking).into_string()));

        // Stop standby mobile service before WifeRuntime binds DirectMobileHostSink.
        if let Some(mut svc) = self.mobile_standby.take() {
            svc.stop();
        }
        // Release offline SQLite handle so WifeRuntime opens cleanly without lock contention.
        self.offline_db = None;

        let res: Result<Arc<WifeRuntime>> = (|| {
            let cfg_store = WifeConfig::load(self.cfg.home.root(), None)?;
            let character = load_character(&cfg_store)?;
            let manifest_path = match self.cfg.manifest.clone() {
                Some(path) if path.is_dir() => {
                    path.join(wife_services::models::catalog::BRAIN_MANIFEST_FILENAME)
                }
                Some(path) => path,
                None => default_manifest_path(&self.cfg.home)?,
            };
            let rt_cfg = WifeRuntimeConfig {
                project_root: self.cfg.home.root().to_path_buf(),
                character_id: Some(character.id.clone()),
                brain_manifest: Some(manifest_path),
                enable_tts: self.cfg.enable_tts,
                addon_port: self.cfg.addon_port,
                rt_handle: self.cfg.rt_handle.clone(),
                output_bus: Some(self.cfg.bus.clone()),
            };
            let rt = WifeRuntime::bootstrap(rt_cfg)?;
            rt.coordinator()
                .start_continuous_ticker_for_home(&self.cfg.home, &cfg_store)?;
            Ok(rt)
        })();

        match res {
            Ok(rt) => {
                wife_ui::voice::register_tts_client(rt.host.tts_manager.client.clone());
                if let Some(ui) = self.ui_state.as_ref().and_then(Weak::upgrade) {
                    ui.lock()
                        .attach_mobile_client(rt.mobile_client(), self.cfg.rt_handle.clone());
                }
                // Forward runtime UiProjection updates straight into UI watch channel.
                let mut rx = rt.ui_projection_rx();
                let ui_tx = self.ui_tx.clone();
                let _ = ui_tx.send(Arc::clone(&rx.borrow()));
                if let Some(prev) = self.ui_forward_task.take() {
                    prev.abort();
                }
                self.ui_forward_task = Some(self.cfg.rt_handle.spawn(async move {
                    while rx.changed().await.is_ok() {
                        let snap = Arc::clone(&rx.borrow_and_update());
                        if ui_tx.send(snap).is_err() {
                            break;
                        }
                    }
                }));
                self.character = rt.session().character.clone();
                let rt_clone = Arc::clone(&rt);
                self.runtime = Some(rt);
                self.publish_projection(Some(his().text(UiKey::MainStatusWoke).into_string()));
                self.cfg.bus.post(OutputEvent::Notify {
                    notice: "awake".into(),
                    payload: json!({ "status": "awake" }),
                });
                if self.pending_first_meet_greet {
                    self.pending_first_meet_greet = false;
                    rt_clone
                        .thinking()
                        .wake("first_meet", "first meet greeting", true);
                }
            }
            Err(e) => {
                let msg = his().fmt_error_wake_failed(&e.to_string()).into_string();
                tracing::error!(%e, "LifecycleActor wake failed");
                self.reopen_offline_db();
                self.restore_mobile_standby();
                self.publish_projection(Some(msg));
            }
        }
    }

    fn handle_rest(&mut self) {
        self.cancel_her_pc_preview();
        let Some(rt) = self.runtime.take() else {
            self.publish_projection(Some(
                his().text(UiKey::MainStatusAlreadyResting).into_string(),
            ));
            return;
        };
        if let Some(h) = self.ui_forward_task.take() {
            h.abort();
        }
        self.publish_projection(Some(his().text(UiKey::MainStatusRestingNow).into_string()));
        let _ = rt.coordinator().interrupt_active_turn(None);
        wife_ui::voice::clear_tts_client();
        rt.stop();
        drop(rt);
        self.reopen_offline_db();
        self.restore_mobile_standby();
        self.publish_projection(Some(his().text(UiKey::MainStatusRested).into_string()));
    }

    fn handle_first_meet_greet(&mut self) {
        if let Some(ref rt) = self.runtime {
            self.pending_first_meet_greet = false;
            rt.thinking()
                .wake("first_meet", "first meet greeting", true);
        } else {
            self.pending_first_meet_greet = true;
            self.handle_wake();
        }
    }

    fn handle_send_text(&mut self, message: wife_ui::spotlight::DesktopMessage) {
        if message.text.trim().is_empty() {
            return;
        }
        let Some(ref rt) = self.runtime else {
            if let Some(ui) = self.ui_state.as_ref().and_then(Weak::upgrade) {
                ui.lock()
                    .desktop_send_failed(message, UiKey::MainStatusSendSleeping);
            }
            return;
        };
        let coord = rt.coordinator();
        let owner = coord.active_mind();
        if owner.character.id != message.recipient {
            if let Some(ui) = self.ui_state.as_ref().and_then(Weak::upgrade) {
                ui.lock()
                    .desktop_send_failed(message, UiKey::MainStatusSendSwitching);
            }
            return;
        }
        let ui_weak = self.ui_state.clone();
        let pending = message.clone();
        if let Err(err) = std::thread::Builder::new()
            .name("wife-ui-chat".into())
            .spawn(move || {
                if let Err(e) = send_desktop_message(&coord, &owner, &pending) {
                    tracing::warn!("chat turn failed: {e}");
                    if let Some(ui) = ui_weak.as_ref().and_then(Weak::upgrade) {
                        ui.lock()
                            .desktop_send_failed(pending, UiKey::MainStatusSendNoReply);
                    }
                }
            })
        {
            tracing::warn!("chat thread spawn failed: {err}");
            if let Some(ui) = self.ui_state.as_ref().and_then(Weak::upgrade) {
                ui.lock()
                    .desktop_send_failed(message, UiKey::MainStatusSendFailed);
            }
        }
    }

    fn handle_push_to_talk(&mut self, down: bool) {
        let msg = if let Some(ref rt) = self.runtime {
            let session = rt.session();
            let active = {
                let mut gate = session.voice_in_gate.write();
                gate.push_held = down;
                gate.can_capture_mic()
            };
            Some(
                his()
                    .text(if active {
                        UiKey::MainStatusListening
                    } else {
                        UiKey::MainStatusMicMuted
                    })
                    .into_string(),
            )
        } else if down {
            Some(his().text(UiKey::MainStatusSleepWakeFirst).into_string())
        } else {
            None
        };
        if msg.is_some() {
            self.publish_projection(msg);
        }
    }

    fn handle_set_ui_language(&mut self, lang: Lang) {
        self.wife_cfg.set_ui_language(lang);
        let _ = self.wife_cfg.save();
        wife_i18n::global().set_his_lang(lang);
        if let Some(ref rt) = self.runtime {
            if let Err(err) = rt.reload_policy() {
                tracing::error!(%err, "failed to reload policy after UI language switch");
            }
        } else {
            self.offline_policy.update_from_config(&self.wife_cfg);
        }
        self.publish_projection(None);
    }

    fn handle_config_patch(&mut self, patch: serde_json::Map<String, Value>, reload_policy: bool) {
        let mobile_changed = patch.contains_key("mobile_enabled");
        let live_runtime_changed = mobile_changed
            || patch.contains_key("audio_input_device")
            || patch.contains_key("audio_output_device")
            || patch.contains_key("tts_output_volume_percent")
            || patch.contains_key("vram_mode")
            || patch.contains_key("user_height_cm")
            || patch.contains_key("doll_height_cm")
            || patch.contains_key("her_own_feelings")
            || patch.contains_key("her_sandbox_memory_mb")
            || patch.keys().any(|k| k.starts_with("continuous_"));
        for (k, v) in patch {
            self.wife_cfg.values.insert(k, v);
        }
        let _ = self.wife_cfg.save();
        if mobile_changed && self.runtime.is_none() {
            self.restore_mobile_standby();
        }
        if reload_policy || (live_runtime_changed && self.runtime.is_some()) {
            self.reload_policy_and_publish(None);
        } else {
            self.publish_projection(None);
        }
    }

    fn reload_policy_and_publish(&mut self, status_msg: Option<String>) {
        if let Some(ref rt) = self.runtime {
            if let Err(err) = rt.reload_policy() {
                tracing::error!(%err, "failed to reload runtime policy");
            }
            if let Err(err) = rt
                .coordinator()
                .reconfigure_continuous_ticker_for_home(&self.cfg.home, &self.wife_cfg)
            {
                tracing::error!(%err, "failed to reconfigure continuous ticker");
            }
            if let Some(ui) = self.ui_state.as_ref().and_then(Weak::upgrade) {
                ui.lock()
                    .attach_mobile_client(rt.mobile_client(), self.cfg.rt_handle.clone());
            }
        } else {
            self.offline_policy.update_from_config(&self.wife_cfg);
            if let Some(ref db) = self.offline_db {
                self.offline_policy.reload_overrides_from_store(db.as_ref());
            }
        }
        self.cfg.bus.post(OutputEvent::Notify {
            notice: "policy_updated".into(),
            payload: json!({ "kind": "policy_updated" }),
        });
        self.publish_projection(status_msg);
    }

    fn handle_add_requirement(&mut self, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let saved = self.with_active_db(|db| db.add_preference(trimmed, None, None, None));
        if saved.unwrap_or(false) {
            self.reload_policy_and_publish(Some(
                his().text(UiKey::MainRuleSavedWait).into_string(),
            ));
        }
    }

    fn handle_update_requirement(&mut self, id: i64, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let updated = self.with_active_db(|db| db.update_preference(id, trimmed));
        if updated.unwrap_or(false) {
            self.reload_policy_and_publish(Some(
                his().text(UiKey::MainRuleUpdatedWait).into_string(),
            ));
        }
    }

    fn handle_remove_requirement(&mut self, id: i64) {
        let removed = self.with_active_db(|db| db.deactivate_preference(id));
        if removed.unwrap_or(false) {
            self.reload_policy_and_publish(Some(
                his().text(UiKey::MainRuleRemoved).into_string(),
            ));
        }
    }

    fn handle_decide_requirement(&mut self, id: i64, accept: bool) {
        let decided = self.with_active_db(|db| {
            db.active_preferences()
                .into_iter()
                .find(|r| r.id == id)
                .map(|row| db.decide_settings(&row, accept))
                .unwrap_or(false)
        });
        if decided.unwrap_or(false) {
            self.reload_policy_and_publish(Some(
                his()
                    .text(if accept {
                        UiKey::MainRuleConfirmedNotice
                    } else {
                        UiKey::MainRuleKeptNotice
                    })
                    .into_string(),
            ));
        }
    }

    fn handle_retry_requirement(&mut self, id: i64) {
        let retried = self.with_active_db(|db| db.retry_requirement(id));
        if retried.unwrap_or(false) {
            self.reload_policy_and_publish(Some(
                his().text(UiKey::MainRuleRetrySent).into_string(),
            ));
        }
    }

    fn handle_switch_character(&mut self, char_dir: &Path) {
        let profile_path = char_dir.join("character_profile.json");
        if !profile_path.is_file() {
            return;
        }
        let rel = profile_path
            .strip_prefix(self.cfg.home.root())
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| profile_path.to_string_lossy().to_string());

        if let Some(ref rt) = self.runtime {
            let char_id = char_dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("Wife");
            match rt.switch_character(char_id) {
                Ok(ch) => {
                    self.cancel_her_pc_preview();
                    self.wife_cfg
                        .values
                        .insert("active_character_profile".into(), json!(rel));
                    let _ = self.wife_cfg.save();
                    self.character = ch;
                    self.publish_projection(Some(
                        his()
                            .fmt_main_switched_to(&self.character.name)
                            .into_string(),
                    ));
                }
                Err(e) => {
                    tracing::warn!("character switch failed ({char_id}): {e}");
                    self.publish_projection(Some(e.to_string()));
                }
            }
        } else {
            let mut candidate_cfg = self.wife_cfg.clone();
            candidate_cfg
                .values
                .insert("active_character_profile".into(), json!(rel));
            match load_character(&candidate_cfg) {
                Ok(ch) => {
                    self.cancel_her_pc_preview();
                    self.wife_cfg = candidate_cfg;
                    let _ = self.wife_cfg.save();
                    self.character = ch;
                    self.reopen_offline_db();
                    self.publish_projection(Some(
                        his()
                            .fmt_main_switched_to(&self.character.name)
                            .into_string(),
                    ));
                }
                Err(e) => {
                    tracing::warn!(
                        "offline character switch failed ({}): {e}",
                        char_dir.display()
                    );
                    self.publish_projection(Some(e.to_string()));
                }
            }
        }
    }

    fn handle_create_character(&mut self, req: CreateCharacterCommand) {
        let chars_dir = self.wife_cfg.data_dir.join("characters");
        match create_character(CreateCharacterRequest {
            characters_dir: &chars_dir,
            project_root: self.cfg.home.root(),
            name: &req.name,
            husband_address: &req.husband_address,
            primary_language: &req.primary_language,
            character_profile: &req.profile_text,
            scenario: &req.scenario,
        }) {
            Ok(summary) => {
                if let Some(ref url) = req.avatar_data_url {
                    let _ = save_avatar_data_url(&summary.dir, url);
                    self.avatar_rev += 1;
                }
                self.handle_switch_character(&summary.dir);
            }
            Err(e) => {
                self.publish_projection(Some(e.to_string()));
            }
        }
    }

    fn handle_save_character_profile(&mut self, req: SaveCharacterProfileCommand) {
        let Some(char_dir) = self.character.profile_path.parent().map(Path::to_path_buf) else {
            return;
        };
        let Ok(mut profile) = load_profile(&char_dir) else {
            return;
        };
        let prev_notes = profile.get("user_notes").cloned().unwrap_or_else(|| json!({}));
        let prev_pers = prev_notes
            .get("personality")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let prev_scen = prev_notes
            .get("scenario")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let new_pers = req.personality.trim();
        let new_scen = req.scenario.trim();
        let notes_changed = (!new_pers.is_empty() || !new_scen.is_empty())
            && (new_pers != prev_pers || new_scen != prev_scen);

        if let Some(obj) = profile.as_object_mut() {
            obj.insert("her_lang".into(), json!("ja"));
            obj.remove("primary_language");
            obj.insert(
                "backchannel_lines".into(),
                json!(default_backchannels(&req.primary_language)),
            );
            let rp = obj
                .entry("runtime_persona")
                .or_insert_with(|| json!({}));
            if let Some(rp_obj) = rp.as_object_mut() {
                if !req.name.trim().is_empty() {
                    rp_obj.insert("character_name".into(), json!(req.name.trim()));
                }
                if !req.address.trim().is_empty() {
                    rp_obj.insert("husband_address".into(), json!(req.address.trim()));
                }
                if let Some(Value::Object(patch_map)) = req.persona_patch {
                    for (k, v) in patch_map {
                        rp_obj.insert(k, v);
                    }
                }
            }
            if !req.name.trim().is_empty() {
                let ui_disp = obj.entry("ui_display").or_insert_with(|| json!({}));
                if let Some(lang_map) = ui_disp.as_object_mut() {
                    let lang_code = wife_i18n::global().his().lang().code();
                    let entry = lang_map.entry(lang_code).or_insert_with(|| json!({}));
                    if let Some(e_obj) = entry.as_object_mut() {
                        e_obj.insert("name".into(), json!(req.name.trim()));
                    }
                }
            }
            if notes_changed {
                obj.insert(
                    "user_notes".into(),
                    json!({ "personality": new_pers, "scenario": new_scen }),
                );
                obj.insert("needs_card_compile".into(), json!(true));
            }
        }
        if let Err(e) = save_profile(&char_dir, &profile) {
            self.publish_projection(Some(e.to_string()));
            return;
        }
        if let Ok(ch) = load_character(&self.wife_cfg) {
            self.character = ch;
        }
        if let Some(ref rt) = self.runtime {
            let _ = rt.switch_character(&self.character.id);
        }
        self.publish_projection(Some(his().text(UiKey::MainProfileSaved).into_string()));
    }

    fn handle_import_character_card(
        &mut self,
        card_json: &str,
        replace_active: bool,
        avatar_data_url: Option<&str>,
    ) {
        let target_dir: Result<PathBuf> = if replace_active {
            let char_dir = self
                .character
                .profile_path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| {
                    self.wife_cfg
                        .data_dir
                        .join("characters")
                        .join(&self.character.id)
                });
            apply_imported_card_to_dir(&char_dir, card_json).map(|_| char_dir)
        } else {
            let chars_dir = self.wife_cfg.data_dir.join("characters");
            import_character_card(&chars_dir, self.cfg.home.root(), card_json).map(|s| s.dir)
        };
        match target_dir {
            Ok(dir) => {
                if let Some(url) = avatar_data_url {
                    let _ = save_avatar_data_url(&dir, url);
                    self.avatar_rev += 1;
                }
                self.handle_switch_character(&dir);
            }
            Err(e) => self.publish_projection(Some(e.to_string())),
        }
    }

    fn handle_upload_avatar(&mut self, data_url: &str, _target: &str) {
        if let Some(char_dir) = self.character.profile_path.parent().map(Path::to_path_buf) {
            match save_avatar_data_url(&char_dir, data_url) {
                Ok(()) => {
                    self.avatar_rev += 1;
                    self.publish_projection(None);
                }
                Err(e) => self.publish_projection(Some(e.to_string())),
            }
        }
    }

    fn handle_open_addon_settings(&mut self, addon_id: &str) {
        let Some(addon) = desktop_addons(&self.wife_cfg)
            .into_iter()
            .find(|a| a.addon_id == addon_id)
        else {
            return;
        };
        let msg = match self.addon_processes.start_addon(&addon, LaunchKind::Settings) {
            Ok(_) => None,
            Err(err) => Some(
                his()
                    .fmt_settings_addon_open_settings_fail(&err.to_string())
                    .into_string(),
            ),
        };
        self.publish_projection(msg);
    }

    fn handle_open_her_pc(&mut self) {
        if let Some(prev) = self.her_pc_preview_task.take() {
            prev.abort();
        }
        let Some(ref rt) = self.runtime else {
            if let Some(ui) = self.ui_state.as_ref().and_then(Weak::upgrade) {
                ui.lock().her_pc_preview.polling = false;
            }
            return;
        };
        let her_pc = rt.her_pc();
        let Some(ui_weak) = self.ui_state.clone() else {
            return;
        };
        let handle = self.cfg.rt_handle.spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_millis(850));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                ticker.tick().await;
                let Some(ui) = ui_weak.upgrade() else {
                    break;
                };
                if !ui.lock().her_pc_preview.open {
                    break;
                }
                drop(ui);
                let her_pc_poll = Arc::clone(&her_pc);
                let Ok((status, frame)) = tokio::task::spawn_blocking(move || {
                    let status = her_pc_poll.status();
                    let frame = if status.allowed && status.running {
                        her_pc_poll.screenshot_base64().ok()
                    } else {
                        None
                    };
                    (status, frame)
                })
                .await
                else {
                    break;
                };
                let Some(ui) = ui_weak.upgrade() else {
                    break;
                };
                let mut st = ui.lock();
                if !st.her_pc_preview.open {
                    break;
                }
                st.her_pc_preview.update_frame(&status, frame);
            }
            if let Some(ui) = ui_weak.upgrade() {
                ui.lock().her_pc_preview.polling = false;
            }
        });
        self.her_pc_preview_task = Some(handle);
    }

    fn handle_commit_voice_extraction(&mut self, voice_dir: &Path) {
        let Some(ui) = self.ui_state.as_ref().and_then(Weak::upgrade) else {
            return;
        };
        let (revision, lang) = {
            let mut st = ui.lock();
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
            (
                st.voice_work.revision,
                language_code(&st.character.profile).to_string(),
            )
        };

        // Single-owner actor guarantees ZERO concurrent Wake/Rest race: stop runtime cleanly if awake!
        let was_awake = self.runtime.is_some();
        if was_awake {
            ui.lock().voice_work.message = his().text(UiKey::VoiceUiCommitPausing).into_string();
            self.handle_rest();
        }

        let commit_res = wife_ui::voice::run_commit_blocking(&ui, voice_dir);
        let committed = {
            let mut st = ui.lock();
            if st.voice_work.revision != revision || st.active_voice_dir() != voice_dir {
                None
            } else {
                st.voice_work.committing = false;
                st.voice_work.progress = None;
                match commit_res {
                    Ok(list) => {
                        st.voice_work.clear_draft();
                        st.voice_work.message = his()
                            .text(if was_awake {
                                UiKey::VoiceUiCommitDoneWaking
                            } else {
                                UiKey::VoiceUiCommitDoneSleep
                            })
                            .into_string();
                        Some(list)
                    }
                    Err(e) => {
                        st.voice_work.message =
                            his().fmt_voice_ui_commit_fail(&e.to_string()).into_string();
                        None
                    }
                }
            }
        };
        self.publish_projection(None);

        if was_awake && !self.shutdown_flag.load(Ordering::SeqCst) {
            self.handle_wake();
            if let (Some(emotions), Some(rt)) = (committed, self.runtime.as_ref()) {
                let ready = self
                    .cfg
                    .rt_handle
                    .block_on(rt.host.tts_manager.client.is_ready());
                if ready {
                    wife_ui::voice::generate_synth_previews_silent(&ui, voice_dir, &emotions, &lang);
                } else {
                    let mut st = ui.lock();
                    if st.voice_work.revision == revision {
                        st.voice_work.message =
                            his().text(UiKey::VoiceUiCommitDoneWaitTts).into_string();
                    }
                }
            }
        }
    }

    fn handle_clear_voiceprint(&mut self) {
        let native = NativeAsrPaths::from_base_dir(self.cfg.home.root());
        if let Ok(entries) = std::fs::read_dir(&native.speaker_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("npy") {
                    let _ = std::fs::remove_file(path);
                }
            }
        }
        if let Some(ref rt) = self.runtime {
            if let Err(e) = rt.clear_voiceprint_templates() {
                tracing::warn!("failed clearing desktop voiceprint: {e}");
                self.cfg.bus.post(OutputEvent::Notify {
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
        self.cfg.bus.post(OutputEvent::Notify {
            notice: "voiceprint_cleared".into(),
            payload: json!({ "kind": "voiceprint_cleared" }),
        });
        self.publish_projection(None);
    }

    fn handle_download_model_slot(&self, slot_id: String, cancel: Arc<AtomicBool>) {
        let home = self.cfg.home.clone();
        let bus = self.cfg.bus.clone();
        self.cfg.rt_handle.spawn(async move {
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
            let res = wife_services::models::downloader::download_entry_cancellable(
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
    }

    fn restore_mobile_standby(&mut self) {
        if let Some(mut prev) = self.mobile_standby.take() {
            prev.stop();
        }
        self.offline_policy.update_from_config(&self.wife_cfg);
        self.mobile_standby =
            start_mobile_standby(&self.cfg.home, &self.offline_policy, &self.cfg.rt_handle);
        let client = self.mobile_standby.as_ref().map(MobileService::client);
        if let Some(ui) = self.ui_state.as_ref().and_then(Weak::upgrade) {
            ui.lock()
                .attach_mobile_client(client, self.cfg.rt_handle.clone());
        }
    }

    fn reopen_offline_db(&mut self) {
        if self.character.is_blank() {
            self.offline_db = None;
            self.offline_policy.update_from_config(&self.wife_cfg);
            return;
        }
        if let Ok(db) = open_character_db(&self.character) {
            let db = Arc::new(db);
            self.offline_policy.update_from_config(&self.wife_cfg);
            self.offline_policy.reload_overrides_from_store(db.as_ref());
            self.offline_db = Some(db);
        }
    }

    fn with_active_db<T>(&self, f: impl FnOnce(&Database) -> T) -> Option<T> {
        if let Some(ref rt) = self.runtime {
            let mind = rt.coordinator().active_mind();
            Some(f(mind.db.as_ref()))
        } else {
            self.offline_db.as_deref().map(f)
        }
    }

    fn publish_projection(&mut self, status_message: Option<String>) {
        self.projection_rev += 1;
        let awake = self.runtime.is_some();
        let proj = if let Some(ref rt) = self.runtime {
            let session = rt.session();
            let active = session.coordinator.active_mind();
            let prefs = rt.policy_authority().snapshot().preferences.clone();
            Arc::new(build_desktop_projection(&ProjectionInput {
                home: &self.cfg.home,
                cfg: &self.wife_cfg,
                character: &session.character,
                db: &active.db,
                policy: &prefs,
                awake: true,
                revision: self.projection_rev,
                avatar_revision: self.avatar_rev,
                status_message,
            }))
        } else {
            let prefs = self.offline_policy.snapshot().preferences.clone();
            if let Some(ref db) = self.offline_db {
                let ui_proj = Arc::new(build_sleeping_ui_projection(
                    &self.wife_cfg,
                    &self.character,
                    &self.offline_policy,
                    Some(db.as_ref()),
                ));
                let _ = self.ui_tx.send(ui_proj);
                Arc::new(build_desktop_projection(&ProjectionInput {
                    home: &self.cfg.home,
                    cfg: &self.wife_cfg,
                    character: &self.character,
                    db,
                    policy: &prefs,
                    awake,
                    revision: self.projection_rev,
                    avatar_revision: self.avatar_rev,
                    status_message,
                }))
            } else {
                let ui_proj = Arc::new(build_sleeping_ui_projection(
                    &self.wife_cfg,
                    &self.character,
                    &self.offline_policy,
                    None,
                ));
                let _ = self.ui_tx.send(ui_proj);
                let mut minimal =
                    DesktopProjection::minimal(self.wife_cfg.clone(), self.character.clone());
                minimal.revision = self.projection_rev;
                minimal.awake = awake;
                minimal.policy = prefs;
                minimal.status_message = status_message;
                Arc::new(minimal)
            }
        };
        self.last_desktop = Arc::clone(&proj);
        let _ = self.desktop_tx.send(proj);
    }
}

pub fn send_desktop_message(
    coord: &ContinuousMind,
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

fn open_character_db(character: &Character) -> Result<Database> {
    let db_path = character.db_path();
    if let Some(parent) = db_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    Database::open(&db_path)
}

fn count_pc_voiceprint_templates(home: &AppHome) -> usize {
    let native = NativeAsrPaths::from_base_dir(home.root());
    let mut count = 0usize;
    if let Ok(entries) = std::fs::read_dir(&native.speaker_dir) {
        for entry in entries.flatten() {
            if entry.path().extension().and_then(|e| e.to_str()) == Some("npy") {
                count += 1;
            }
        }
    }
    count
}

fn start_mobile_standby(
    home: &AppHome,
    policy: &PolicyAuthority,
    rt_handle: &tokio::runtime::Handle,
) -> Option<MobileService> {
    if !policy.snapshot().hardware.mobile_enabled {
        return None;
    }
    MobileService::start_direct(
        home.data_dir().join("mobile"),
        None,
        false,
        Arc::new(DirectMobileHostSink::new()),
        rt_handle.clone(),
    )
    .ok()
}

fn count_pending_review_preferences(db: &Database) -> usize {
    db.active_preferences()
        .iter()
        .filter(|row| row.settings_state == SettingsState::Review)
        .count()
}

fn build_sleeping_ui_projection(
    cfg: &WifeConfig,
    character: &Character,
    policy: &PolicyAuthority,
    db: Option<&Database>,
) -> UiProjection {
    let eff = policy.snapshot();
    let mut gates = std::collections::BTreeMap::new();
    for (k, v) in eff.to_sensory_gates_map() {
        gates.insert(k, v);
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let (recent_memories_count, open_threads_count, pending_review_preferences) = match db {
        Some(db) => (
            db.list_active_memories(now, 100).len(),
            db.open_threads(now, 32).len(),
            count_pending_review_preferences(db),
        ),
        None => (0, 0, 0),
    };
    UiProjection {
        revision: eff.version,
        host: HostStateSnapshot {
            session_epoch: 0,
            policy_version: eff.version,
            her_lang: character.her_lang(),
            ui_lang: eff.hardware.ui_language,
            awake: false,
            sensory_gates: gates,
        },
        character_id: character.id.clone(),
        character_name: character.name.clone(),
        hide_desktop_captions: false,
        hide_desktop_transcripts: false,
        active_turn_id: None,
        vram_mode: cfg.vram_mode().unwrap_or("auto").to_string(),
        recent_memories_count,
        open_threads_count,
        pending_review_preferences,
        ..UiProjection::default()
    }
}

struct ProjectionInput<'a> {
    home: &'a AppHome,
    cfg: &'a WifeConfig,
    character: &'a Character,
    db: &'a Arc<Database>,
    policy: &'a PreferencePolicy,
    awake: bool,
    revision: u64,
    avatar_revision: u64,
    status_message: Option<String>,
}

fn build_desktop_projection(inp: &ProjectionInput<'_>) -> DesktopProjection {
    let chars_dir = inp.cfg.data_dir.join("characters");
    let characters = scan_characters(&chars_dir, inp.home.root()).unwrap_or_default();
    let active_vdir = resolve_active_voice_dir(&inp.character.voice_dir, &inp.character.id);
    let voice_assets = scan_voice_samples(&active_vdir);
    let voiceprint_sample_count = count_pc_voiceprint_templates(inp.home);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);

    let base_dir = inp
        .character
        .profile_path
        .parent()
        .unwrap_or(inp.home.root());
    let dialogue = inp
        .db
        .events(Some(&["user", "self"]), 0, 0.0, 120, None)
        .into_iter()
        .map(|ev| {
            let (media_type, media_path) = extract_event_media(&ev.meta, base_dir);
            DialogueItem {
                id: ev.id,
                at: ev.at,
                time_label: format_timestamp(ev.at),
                is_user: ev.kind == "user",
                speaker: ev.speaker,
                text: ev.text,
                media_type,
                media_path,
            }
        })
        .collect();

    let leanings = leaning(&inp.character.profile["runtime_persona"]);
    let her_own_feelings = inp.cfg.get_bool("her_own_feelings", true);
    let emotions = Emotions::new(
        Arc::clone(inp.db),
        Arc::new(move || her_own_feelings),
        Arc::new({
            let l = leanings.clone();
            move || l.clone()
        }),
    );
    let raw_emotions = emotions.values(Some(now));
    let emotion_values: Vec<(String, f64)> = FEELINGS
        .iter()
        .map(|name| ((*name).to_string(), raw_emotions.get(*name).copied().unwrap_or(0.0)))
        .collect();
    let mood_items: Vec<(String, String)> = emotion_values
        .iter()
        .filter(|(_, v)| *v > 0.15)
        .map(|(k, v)| (k.clone(), format!("{:.0}%", v * 100.0)))
        .collect();

    let memories = inp
        .db
        .list_active_memories(now, 100)
        .into_iter()
        .map(|m| {
            let media_path = (!m.media_path.trim().is_empty())
                .then(|| resolve_project_path(&m.media_path, base_dir));
            MemoryItem {
                id: m.id,
                kind: m.kind,
                content: m.content,
                updated_at: m.updated_at,
                source_channel: m.source_channel,
                media_type: m.media_type,
                media_path,
            }
        })
        .collect();

    let threads_mgr = Threads::new(
        Arc::clone(inp.db),
        chrono::Local::now().offset().local_minus_utc(),
    );
    let open_threads = threads_mgr.open_threads_at(32, Some(now));

    let recent_thoughts = inp
        .db
        .thoughts(40)
        .into_iter()
        .map(|t| HumanThoughtEntry {
            id: t.id,
            time_label: format_timestamp(t.at),
            trigger_label: humanize_thought_trigger(&t.trigger),
            spoke_label: humanize_speak_strategy(t.speak != 0, &t.strategy),
            inner_thought: t.inner_thought,
            interpretation: t.interpretation,
            reply_summary: t.reply,
            next_seed: t.next_seed,
            raw: t.raw,
        })
        .collect();

    let recent_unsaid = inp
        .db
        .recent_unsaid(30)
        .into_iter()
        .map(|u| UnsaidEntry {
            id: u.id,
            time_label: format_timestamp(u.at),
            reason_label: humanize_unsaid_reason(&u.reason),
            text: u.text,
            about: u.about,
        })
        .collect();

    let requirements = inp.db.active_preferences();
    let days_together = compute_days_together(inp.db.as_ref());
    let cold_start_has_first_met = !inp
        .db
        .events(Some(&["user", "self"]), 0, 0.0, 1, None)
        .is_empty();
    let cold_start_has_greeted = inp
        .db
        .get_kv("cold_start.first_meet_greeted")
        .and_then(|v| v.as_bool().or_else(|| v.as_str().map(|s| s == "1")))
        .unwrap_or(false);
    let cold_start_voiceprint_collected = inp
        .db
        .get_kv("cold_start.auto_voiceprint_count")
        .and_then(|v| {
            v.as_u64()
                .map(|n| n as usize)
                .or_else(|| v.as_str().and_then(|s| s.parse::<usize>().ok()))
        })
        .unwrap_or(0);

    DesktopProjection {
        revision: inp.revision,
        config: inp.cfg.clone(),
        character: inp.character.clone(),
        characters,
        voice_assets,
        voiceprint_sample_count,
        awake: inp.awake,
        days_together,
        status_message: inp.status_message.clone(),
        dialogue,
        mood_items,
        emotion_values,
        leanings,
        memories,
        open_threads,
        recent_thoughts,
        recent_unsaid,
        requirements,
        policy: inp.policy.clone(),
        cold_start_has_first_met,
        cold_start_has_greeted,
        cold_start_voiceprint_collected,
        avatar_revision: inp.avatar_revision,
    }
}

fn compute_days_together(db: &Database) -> u64 {
    let Some(first) = db.earliest_event_timestamp() else {
        return 1;
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(first);
    let elapsed_days = ((now - first).max(0.0) / 86_400.0).floor() as u64;
    elapsed_days + 1
}

fn apply_igpu_toggle(
    cfg: &mut WifeConfig,
    reg: &dyn AutoStartBackend,
    path: &str,
    enable: bool,
) -> Result<()> {
    ensure!(
        Path::new(path).is_absolute() && path.to_ascii_lowercase().ends_with(".exe"),
        "{}",
        his().error(ErrKey::ErrorSelectExe)
    );
    let mut paths = cfg.get_string_list("igpu_offload_programs");
    paths.retain(|p| !p.eq_ignore_ascii_case(path));
    if enable {
        reg.set(path, GPU_PREF_VALUE)?;
        ensure!(
            reg.query(path)?.as_deref() == Some(GPU_PREF_VALUE),
            "{}",
            his().error(ErrKey::ErrorGpuPrefNotSaved)
        );
        paths.push(path.to_owned());
    } else {
        reg.delete(path)?;
    }
    cfg.values
        .insert("igpu_offload_programs".into(), json!(paths));
    cfg.save()
}

fn save_avatar_data_url(char_dir: &Path, data_url: &str) -> Result<()> {
    let Some((_, b64)) = data_url.split_once("base64,") else {
        bail!("invalid avatar data URL");
    };
    let bytes = decode_base64_simple(b64.trim())?;
    let state_dir = char_dir.join("state");
    std::fs::create_dir_all(&state_dir)?;
    let out = state_dir.join("avatar.png");
    let tmp = state_dir.join("avatar.png.tmp");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, &out)?;
    Ok(())
}

fn decode_base64_simple(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\r' | b'\n' | b' ' | b'\t' => continue,
            _ => bail!("invalid base64 byte"),
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

fn launch_sandbox_enable_elevated() -> Result<()> {
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "Start-Process dism -Verb RunAs -ArgumentList '/Online /Enable-Feature /FeatureName:Containers-DisposableClientVM /All /NoRestart'",
            ])
            .spawn();
    }
    Ok(())
}

fn open_shell_path(path: &Path) {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::UI::Shell::ShellExecuteW;
        use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
        let verb: Vec<u16> = std::ffi::OsStr::new("open")
            .encode_wide()
            .chain(Some(0))
            .collect();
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
}

/// Ensures portable workspace directories and initial config exist before desktop/CLI start.
pub fn ensure_portable_home(home: &AppHome) -> Result<()> {
    home.bootstrap()?;
    let init_cfg = WifeConfig::load(home.root(), None)?;
    if init_cfg.get_bool(
        wife_services::senses::cerebellum::CONFIG_KEY_CONTINUOUS_MIND_ENABLED,
        true,
    ) {
        wife_services::senses::cerebellum::bootstrap_continuous_dirs(home)?;
    }
    let cfg_file = home.config_file();
    if !cfg_file.exists() {
        let init = json!({
            "ui_language": detect_os_ui_language().code(),
            "model_search_dirs": [],
        });
        write_text_atomic(&cfg_file, &serde_json::to_string_pretty(&init)?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seed_test_character(home: &AppHome, id: &str, name: &str) -> PathBuf {
        let dir = home.characters_dir().join(id);
        std::fs::create_dir_all(&dir).unwrap();
        let profile = json!({
            "schema_version": wife_core::character::CHARACTER_SCHEMA_VERSION,
            "her_lang": "ja",
            "runtime_persona": {
                "character_name": name,
                "husband_address": "you"
            }
        });
        let path = dir.join("character_profile.json");
        std::fs::write(&path, serde_json::to_string_pretty(&profile).unwrap()).unwrap();
        let mut cfg = WifeConfig::load(home.root(), None).unwrap();
        cfg.values.insert(
            "active_character_profile".into(),
            json!(format!("data/characters/{id}/character_profile.json")),
        );
        cfg.save().unwrap();
        path
    }

    #[test]
    fn lifecycle_actor_serializes_config_requirements_and_shuts_down_cleanly() {
        use std::time::Instant;
        let ws = wife_core::TestWorkspace::new("lifecycle_actor");
        let home = AppHome::from_root(&ws.path());
        ensure_portable_home(&home).unwrap();
        seed_test_character(&home, "Wife", "Wife");
        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = OutputBus::new();

        let mut prepared = prepare_lifecycle(LifecycleConfig {
            home: home.clone(),
            manifest: None,
            enable_tts: false,
            addon_port: 0,
            bus,
            rt_handle: rt.handle().clone(),
        })
        .unwrap();
        let channels = prepared.channels().unwrap();
        let ui_rx = channels.ui_projection_rx.clone();
        let desk_rx = channels.desktop_projection_rx.clone();
        let handle = prepared.spawn(None).unwrap();

        let init_cfg = WifeConfig::load(home.root(), None).unwrap();
        assert_eq!(init_cfg.ui_language(), detect_os_ui_language());

        let rev0 = desk_rx.borrow().revision;
        assert!(handle.send(RuntimeCommand::AddRequirement {
            text: "Quiet after midnight".into(),
        }));
        let deadline = Instant::now() + Duration::from_secs(3);
        while desk_rx.borrow().revision == rev0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(desk_rx.borrow().requirements.len(), 1);
        assert_eq!(
            desk_rx.borrow().requirements[0].content,
            "Quiet after midnight"
        );
        assert_eq!(
            ui_rx.borrow().pending_review_preferences,
            0,
            "Pending requirements must not be counted as SettingsState::Review"
        );

        let rev1 = desk_rx.borrow().revision;
        let mut patch = serde_json::Map::new();
        patch.insert("camera".into(), json!(true));
        assert!(handle.send(RuntimeCommand::UpdateConfigPatch {
            patch,
            reload_policy: true,
        }));
        let deadline2 = Instant::now() + Duration::from_secs(3);
        while desk_rx.borrow().revision == rev1 && Instant::now() < deadline2 {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(desk_rx.borrow().policy.camera_enabled);
        let reloaded_cfg = WifeConfig::load(home.root(), None).unwrap();
        assert!(reloaded_cfg.get_bool("camera", false));

        // Character switch persists canonical `active_character_profile` (not `character_profile`).
        let alt_dir = home.characters_dir().join("Sora");
        seed_test_character(&home, "Sora", "Sora");
        let rev2 = desk_rx.borrow().revision;
        assert!(handle.send(RuntimeCommand::SwitchCharacter {
            char_dir: alt_dir.clone(),
        }));
        let deadline3 = Instant::now() + Duration::from_secs(3);
        while desk_rx.borrow().revision == rev2 && Instant::now() < deadline3 {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(desk_rx.borrow().character.id, "Sora");
        let switched_cfg = WifeConfig::load(home.root(), None).unwrap();
        assert_eq!(
            switched_cfg.get_str("active_character_profile"),
            "data/characters/Sora/character_profile.json"
        );
        assert!(switched_cfg.values.get("character_profile").is_none());

        assert!(handle.shutdown(Duration::from_secs(3)));
        assert!(handle.drained_cleanly());
        rt.shutdown_timeout(Duration::from_secs(1));
    }

    #[test]
    fn sleeping_ui_projection_filters_review_preferences_only() {
        let ws = wife_core::TestWorkspace::new("sleeping_ui_proj_review");
        let home = AppHome::from_root(&ws.path());
        ensure_portable_home(&home).unwrap();
        seed_test_character(&home, "Wife", "Wife");
        let cfg = WifeConfig::load(home.root(), None).unwrap();
        let character = load_character(&cfg).unwrap();
        let db = open_character_db(&character).unwrap();
        let policy = PolicyAuthority::from_config(&cfg, CharacterPolicyOverrides::default());

        assert!(db.add_preference("Keep camera off", None, None, None));
        assert!(db.add_preference("Allow PC control", None, None, None));
        let rows = db.active_preferences();
        assert_eq!(rows.len(), 2);

        let proj_pending = build_sleeping_ui_projection(&cfg, &character, &policy, Some(&db));
        assert_eq!(proj_pending.pending_review_preferences, 0);

        let widen = wife_mind::policy::Settings::parse(json!({
            "his_pc_control_allowed": true
        }))
        .unwrap();
        assert!(db.finish_settings(&rows[1], Some(&widen)));
        let proj_review = build_sleeping_ui_projection(&cfg, &character, &policy, Some(&db));
        assert_eq!(proj_review.pending_review_preferences, 1);
    }

    #[test]
    fn handle_switch_character_does_not_persist_config_when_switch_fails() {
        use std::time::Instant;
        let ws = wife_core::TestWorkspace::new("lifecycle_switch_fail_no_persist");
        let home = AppHome::from_root(&ws.path());
        ensure_portable_home(&home).unwrap();
        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = OutputBus::new();

        // Persist a valid initial character profile explicitly so we can assert it is preserved.
        seed_test_character(&home, "Yuki", "Yuki");
        let mut cfg0 = WifeConfig::load(home.root(), None).unwrap();
        cfg0.values.insert(
            "active_character_profile".into(),
            json!("data/characters/Yuki/character_profile.json"),
        );
        cfg0.save().unwrap();

        // Create a broken target character whose JSON fails load_character / switch_character.
        let broken_dir = home.characters_dir().join("BrokenChar");
        std::fs::create_dir_all(&broken_dir).unwrap();
        std::fs::write(broken_dir.join("character_profile.json"), "{ invalid json").unwrap();

        let mut prepared = prepare_lifecycle(LifecycleConfig {
            home: home.clone(),
            manifest: None,
            enable_tts: false,
            addon_port: 0,
            bus,
            rt_handle: rt.handle().clone(),
        })
        .unwrap();
        let channels = prepared.channels().unwrap();
        let desk_rx = channels.desktop_projection_rx.clone();
        let handle = prepared.spawn(None).unwrap();

        assert_eq!(desk_rx.borrow().character.id, "Yuki");
        let rev0 = desk_rx.borrow().revision;
        assert!(handle.send(RuntimeCommand::SwitchCharacter {
            char_dir: broken_dir.clone(),
        }));
        let deadline = Instant::now() + Duration::from_secs(3);
        while desk_rx.borrow().revision == rev0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }

        // Character must remain Yuki AND wife_config.json must NOT be overwritten to BrokenChar.
        assert_eq!(desk_rx.borrow().character.id, "Yuki");
        let after_cfg = WifeConfig::load(home.root(), None).unwrap();
        assert_eq!(
            after_cfg.get_str("active_character_profile"),
            "data/characters/Yuki/character_profile.json",
            "failed switch_character must never overwrite active_character_profile"
        );

        assert!(handle.shutdown(Duration::from_secs(3)));
        rt.shutdown_timeout(Duration::from_secs(1));
    }

    #[test]
    fn open_her_pc_notify_opens_modal_mode_her_pc_on_ui_state() {
        let ws = wife_core::TestWorkspace::new("lifecycle_open_her_pc_notify");
        let home = AppHome::from_root(&ws.path());
        ensure_portable_home(&home).unwrap();
        seed_test_character(&home, "Wife", "Wife");
        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = OutputBus::new();
        bus.start();

        let mut prepared = prepare_lifecycle(LifecycleConfig {
            home: home.clone(),
            manifest: None,
            enable_tts: false,
            addon_port: 0,
            bus: bus.clone(),
            rt_handle: rt.handle().clone(),
        })
        .unwrap();
        let channels = prepared.channels().unwrap();
        let ui_state = Arc::new(Mutex::new(WifeUiState::with_channels(
            home.root().to_path_buf(),
            home.root().join("wife.exe"),
            bus.clone(),
            channels,
            None,
        )));
        let char_id = ui_state.lock().character.id.clone();
        let handle = prepared.spawn(Some(Arc::downgrade(&ui_state))).unwrap();

        bus.post(OutputEvent::Notify {
            notice: "open_her_pc".into(),
            payload: json!({
                "kind": "open_her_pc",
                "character_id": char_id,
            }),
        });

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while ui_state.lock().modal_mode != wife_ui::ModalMode::HerPc
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(ui_state.lock().modal_mode, wife_ui::ModalMode::HerPc);
        assert!(ui_state.lock().her_pc_preview.open);

        assert!(handle.shutdown(Duration::from_secs(3)));
        rt.shutdown_timeout(Duration::from_secs(1));
    }

    #[test]
    fn rest_and_switch_character_close_her_pc_preview_and_cancel_poller() {
        let ws = wife_core::TestWorkspace::new("lifecycle_r7_her_pc_cancel");
        let home = AppHome::from_root(&ws.path());
        ensure_portable_home(&home).unwrap();
        seed_test_character(&home, "Wife", "Wife");
        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = OutputBus::new();

        let alt_dir = home.characters_dir().join("Mika");
        seed_test_character(&home, "Mika", "Mika");

        let mut prepared = prepare_lifecycle(LifecycleConfig {
            home: home.clone(),
            manifest: None,
            enable_tts: false,
            addon_port: 0,
            bus: bus.clone(),
            rt_handle: rt.handle().clone(),
        })
        .unwrap();
        let channels = prepared.channels().unwrap();
        let ui_state = Arc::new(Mutex::new(WifeUiState::with_channels(
            home.root().to_path_buf(),
            home.root().join("wife.exe"),
            bus,
            channels,
            None,
        )));

        let mut actor = prepared.actor;
        actor.ui_state = Some(Arc::downgrade(&ui_state));

        fn spawn_tracked_preview_task(
            rt: &tokio::runtime::Runtime,
        ) -> (tokio::task::JoinHandle<()>, Arc<AtomicBool>) {
            let (started_tx, started_rx) = std::sync::mpsc::channel();
            let dropped = Arc::new(AtomicBool::new(false));
            let dropped_guard = Arc::clone(&dropped);
            let task = rt.spawn(async move {
                struct DropMark(Arc<AtomicBool>);
                impl Drop for DropMark {
                    fn drop(&mut self) {
                        self.0.store(true, Ordering::Release);
                    }
                }
                let _mark = DropMark(dropped_guard);
                let _ = started_tx.send(());
                let mut ticker = tokio::time::interval(Duration::from_millis(850));
                loop {
                    ticker.tick().await;
                }
            });
            started_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("preview task must start before abort test");
            (task, dropped)
        }

        // 1. handle_rest closes her_pc_preview and aborts its tracked Tokio preview task.
        let (rest_task, rest_dropped) = spawn_tracked_preview_task(&rt);
        actor.her_pc_preview_task = Some(rest_task);
        {
            let mut st = ui_state.lock();
            st.her_pc_preview.open = true;
            st.her_pc_preview.polling = true;
        }
        actor.handle_rest();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !rest_dropped.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(rest_dropped.load(Ordering::Acquire));
        assert!(actor.her_pc_preview_task.is_none());
        assert!(!ui_state.lock().her_pc_preview.open);
        assert!(!ui_state.lock().her_pc_preview.polling);

        // 2. handle_switch_character closes her_pc_preview and aborts its tracked Tokio task.
        let (switch_task, switch_dropped) = spawn_tracked_preview_task(&rt);
        actor.her_pc_preview_task = Some(switch_task);
        {
            let mut st = ui_state.lock();
            st.her_pc_preview.open = true;
            st.her_pc_preview.polling = true;
        }
        actor.handle_switch_character(&alt_dir);
        assert_eq!(actor.character.id, "Mika");
        let deadline2 = std::time::Instant::now() + Duration::from_secs(2);
        while !switch_dropped.load(Ordering::Acquire) && std::time::Instant::now() < deadline2 {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(switch_dropped.load(Ordering::Acquire));
        assert!(actor.her_pc_preview_task.is_none());
        assert!(!ui_state.lock().her_pc_preview.open);
        assert!(!ui_state.lock().her_pc_preview.polling);

        // 3. RuntimeCommand::CloseHerPc aborts the tracked Tokio task cleanly.
        let (close_task, close_dropped) = spawn_tracked_preview_task(&rt);
        actor.her_pc_preview_task = Some(close_task);
        {
            let mut st = ui_state.lock();
            st.her_pc_preview.open = true;
            st.her_pc_preview.polling = true;
        }
        actor.handle_command(RuntimeCommand::CloseHerPc);
        let deadline3 = std::time::Instant::now() + Duration::from_secs(2);
        while !close_dropped.load(Ordering::Acquire) && std::time::Instant::now() < deadline3 {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(close_dropped.load(Ordering::Acquire));
        assert!(actor.her_pc_preview_task.is_none());
        assert!(!ui_state.lock().her_pc_preview.open);
        assert!(!ui_state.lock().her_pc_preview.polling);

        actor.teardown_all();
        rt.shutdown_timeout(Duration::from_secs(1));
    }

    #[test]
    fn prepare_lifecycle_boots_clean_blank_canvas_without_fake_wife_character() {
        let ws = wife_core::TestWorkspace::new("lifecycle_blank_canvas");
        let home = AppHome::from_root(&ws.path());
        ensure_portable_home(&home).unwrap();
        let rt = tokio::runtime::Runtime::new().unwrap();
        let bus = OutputBus::new();

        let mut prepared = prepare_lifecycle(LifecycleConfig {
            home: home.clone(),
            manifest: None,
            enable_tts: false,
            addon_port: 0,
            bus,
            rt_handle: rt.handle().clone(),
        })
        .expect("fresh blank canvas must boot cleanly");
        let channels = prepared.channels().unwrap();
        let desk = channels.desktop_projection_rx.borrow().clone();
        assert!(desk.character.is_blank());
        assert_eq!(desk.character.id, "");
        assert_eq!(desk.character.name, "");
        assert!(!home.characters_dir().join("Wife").exists());

        let handle = prepared.spawn(None).unwrap();
        assert!(handle.shutdown(Duration::from_secs(5)));
        rt.shutdown_timeout(Duration::from_secs(1));
    }
}
