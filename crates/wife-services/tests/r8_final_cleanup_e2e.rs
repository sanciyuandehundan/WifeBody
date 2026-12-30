//! End-to-end verification tests for R8 final cleanup (Flaws #1-#6):
//! 1. `ToolRegistry` schemas (`her_box_open.what`, `her_box_install.url`, `her_box_key.key`/`times`,
//!    `calculate` arithmetic wire-format) match `her_sandbox_agent.ps1` 1:1; empty `$what` fails
//!    closed with `invalid_arg`; `HerSandbox::ask` propagates `error_code`.
//! 2. `SenseSimDriver` builds `"act"` and `"calculator"` aux prompts & schemas strictly from
//!    `ToolRegistry` (zero deleted `wife_mind::sandbox` references).
//! 3. `try_trigger_organic_her_life_errand` fires organically when idle/away with persisted DB
//!    cooldown and suppresses on `her_life_enabled=false`, DND, third-person privacy, sleep
//!    companion, short quiet gap, and active cooldown.
//! 4. `CameraSense` feeds live `PolicyAuthority` snapshots into `MicroExpressionGate` (emits when
//!    `camera_enabled == true`, rejects & clears stale micro-expression when `camera_enabled == false`).

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use chrono::FixedOffset;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use wife_core::character::Character;
use wife_core::output_bus::OutputBus;
use wife_mind::acting::{parse_plan_typed, ToolDescriptor};
use wife_mind::brain::{AuxRequest, BrainClient, Mind, TurnRequest};
use wife_mind::db::Database;
use wife_mind::emotions::{Emotions, Leanings};
use wife_mind::memory::Memory;
use wife_mind::policy::{
    CharacterPolicyOverrides, HardwareMasterPolicy, PolicyAuthority, PreferenceRow, Settings,
    SettingsState,
};
use wife_mind::slots::{ExpressionKind, SenseSlotId, SleepPhaseKind, SleepVoiceMode, SlotValue};
use wife_mind::threads::Threads;
use wife_services::drivers::waveout_sink::NullAudioSink;
use wife_services::mind_loop::affective_kernel::AffectiveKernel;
use wife_services::mind_loop::continuous_mind::{
    ContinuousMind, ContinuousMindConfig, ContinuousMindExtras, UserInputOptions,
};
use wife_services::mind_loop::proactive_arbiter::ProactiveArbiter;
use wife_services::mind_loop::schedulers::{
    try_trigger_organic_her_life_errand, HER_LIFE_COOLDOWN_SECS, HER_LIFE_LAST_ERRAND_KV,
};
use wife_services::mind_loop::subconscious::SubconsciousAttention;
use wife_services::models::rgb_frame::RgbFrame;
use wife_services::models::traits::ImageSemantic;
use wife_services::outputs::tools::her_sandbox::{HerSandbox, SandboxRunner, WsbCmdOutput};
use wife_services::outputs::tools::registry::{ToolRegistry, SANDBOX_KEY_ENUM};
use wife_services::outputs::tools::tool_dispatcher::{
    ToolExecutorBackend, ToolInvocation, ToolOutcome,
};
use wife_services::outputs::voice::voice_out::{VoiceOutConfig, VoiceOutPipeline};
use wife_services::senses::camera::{CameraFrameInput, CameraSense, CameraSenseConfig};
use wife_services::senses::SenseSocket;
use wife_services::senses::world_state::{LiveWorld, SleepCompanionState};
use wife_services::sim::driver::SenseSimDriver;
use wife_services::sim::protocol::{SimCommand, SimDriverOptions};

static R8_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_r8_temp(tag: &str) -> PathBuf {
    let seq = R8_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "wife_r8_{tag}_{}_{}",
        std::process::id(),
        seq
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

struct ScriptedBrain {
    aux_replies: Mutex<VecDeque<String>>,
    recorded_aux: Mutex<Vec<AuxRequest>>,
}

impl ScriptedBrain {
    fn new(aux_replies: Vec<&str>) -> Self {
        Self {
            aux_replies: Mutex::new(aux_replies.into_iter().map(str::to_string).collect()),
            recorded_aux: Mutex::new(Vec::new()),
        }
    }

    fn aux_calls(&self) -> Vec<AuxRequest> {
        self.recorded_aux.lock().clone()
    }
}

impl BrainClient for ScriptedBrain {
    fn stream_turn(
        &self,
        _req: &TurnRequest,
        _cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String> {
        on_piece(r#"{"inner_thought":"ok","voice":"hai"}"#);
        Ok(())
    }

    fn adapter_call(
        &self,
        req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        self.recorded_aux.lock().push(req.clone());
        Ok(self
            .aux_replies
            .lock()
            .pop_front()
            .unwrap_or_else(|| r#"{"action":null}"#.to_string()))
    }

    fn base_call(
        &self,
        _req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        Ok("ok".to_string())
    }
}

struct SpyToolBackend {
    executed: Mutex<Vec<String>>,
}

impl SpyToolBackend {
    fn new() -> Self {
        Self {
            executed: Mutex::new(Vec::new()),
        }
    }
}

impl ToolExecutorBackend for SpyToolBackend {
    fn execute(&self, req: &ToolInvocation) -> Result<ToolOutcome> {
        self.executed.lock().push(req.tool_name.clone());
        Ok(ToolOutcome {
            tool_name: req.tool_name.clone(),
            ok: true,
            summary: format!("ran:{}", req.tool_name),
            payload: json!({ "ok": true }),
        })
    }
}

struct MailboxErrorRunner {
    box_dir: PathBuf,
    reply_json: Mutex<String>,
}

impl SandboxRunner for MailboxErrorRunner {
    fn available(&self) -> bool {
        true
    }

    fn connect(&self, _sandbox_id: &str) -> Result<()> {
        Ok(())
    }

    fn run_wsb(&self, args: &[String]) -> Result<WsbCmdOutput> {
        let sub = args.first().map(String::as_str).unwrap_or("");
        match sub {
            "start" => {
                let alive = self.box_dir.join("alive");
                let _ = std::fs::create_dir_all(&self.box_dir);
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_secs();
                let _ = std::fs::write(&alive, now.to_string());
                Ok(WsbCmdOutput {
                    code: 0,
                    stdout: "Started sandbox 12345678-1234-1234-1234-123456789abc".into(),
                    stderr: String::new(),
                })
            }
            "list" => Ok(WsbCmdOutput {
                code: 0,
                stdout: r#"[{"Id":"r8-sb-id"}]"#.into(),
                stderr: String::new(),
            }),
            "stop" => Ok(WsbCmdOutput {
                code: 0,
                stdout: String::new(),
                stderr: String::new(),
            }),
            _ => Ok(WsbCmdOutput {
                code: 0,
                stdout: String::new(),
                stderr: String::new(),
            }),
        }
    }

    fn sleep(&self, _d: Duration) {
        let in_dir = self.box_dir.join("in");
        let out_dir = self.box_dir.join("out");
        let _ = std::fs::create_dir_all(&out_dir);
        if let Ok(entries) = std::fs::read_dir(&in_dir) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let dst = out_dir.join(&name);
                if !dst.exists() {
                    let body = self.reply_json.lock().clone();
                    let _ = std::fs::write(&dst, body);
                }
            }
        }
    }
}

fn pref_row(fields: Value) -> PreferenceRow {
    PreferenceRow {
        id: 1,
        kind: "preference".into(),
        content: "dnd".into(),
        her_text: String::new(),
        active: true,
        settings: Some(Settings::parse(fields).unwrap()),
        proposal: None,
        source_ids: vec![],
        settings_state: SettingsState::Ready,
        settings_at: None,
        created_at: 1.0,
        source_event_id: None,
    }
}

fn make_test_continuous_mind(
    rt_handle: tokio::runtime::Handle,
    brain: Arc<ScriptedBrain>,
    policy: Arc<PolicyAuthority>,
    world: Arc<LiveWorld>,
) -> Arc<ContinuousMind> {
    let db = Arc::new(Database::open(":memory:").unwrap());
    let emotions = Arc::new(Emotions::new(
        Arc::clone(&db),
        Arc::new(|| true),
        Arc::new(Leanings::default),
    ));
    let memory = Arc::new(Memory::new(Arc::clone(&db), None, true));
    let threads = Arc::new(Threads::new(Arc::clone(&db), 0));
    let character = Character {
        id: "r8_test".into(),
        name: "Yuki".into(),
        address: "Master".into(),
        initial_address: "Master".into(),
        intimate_address: "Master".into(),
        primary_language: "ja".into(),
        profile_path: PathBuf::new(),
        state_dir: PathBuf::new(),
        voice_dir: PathBuf::new(),
        profile: json!({
            "schema_version": 6,
            "runtime_persona": {
                "character_name": "Yuki",
                "husband_address": "Master",
                "summary": "Calm companion",
                "scenario": "Quiet home",
                "baseline_feeling": "happy",
                "emotion_leanings": {},
                "tags": {}
            }
        }),
    };
    let mind = Arc::new(Mind {
        character,
        db,
        policy: Arc::clone(&policy),
        memory,
        emotions,
        threads,
        tz: FixedOffset::east_opt(0).unwrap(),
    });
    let output_bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: output_bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt_handle.clone(),
    }));
    let tool_registry = Arc::new(ToolRegistry::with_backend(
        Arc::new(SpyToolBackend::new()),
        Arc::clone(&policy),
    ));
    let affective = Arc::new(AffectiveKernel::with_steering(
        Arc::clone(&world),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        Vec::new(),
        None,
    ));
    let subconscious = Arc::new(SubconsciousAttention::new(
        Arc::clone(&world),
        Arc::clone(&affective),
        None,
        None,
    ));
    let proactive_arbiter = Arc::new(ProactiveArbiter::new(
        Arc::clone(&policy),
        Arc::clone(&world),
        60.0,
    ));
    Arc::new(ContinuousMind::new(ContinuousMindConfig {
        mind,
        brain: brain as Arc<dyn BrainClient>,
        world,
        policy,
        affective,
        proactive_arbiter,
        subconscious,
        output_bus,
        voice_out,
        tool_registry,
        rt_handle,
        extras: ContinuousMindExtras {
            cvec_table: Vec::new(),
            sync_post_turn: false,
            ..ContinuousMindExtras::default()
        },
    }))
}

#[test]
fn r8_1_her_box_schemas_match_agent_ps1_and_error_code_propagates() {
    let open = ToolRegistry::builtin_descriptor("her_box_open").expect("her_box_open");
    assert_eq!(open.parameters["required"], json!(["what"]));
    assert_eq!(open.parameters["properties"]["what"]["type"], "string");
    assert_eq!(open.parameters["properties"]["what"]["minLength"], 1);
    assert!(open.parameters["properties"].get("app").is_none());

    let install = ToolRegistry::builtin_descriptor("her_box_install").expect("her_box_install");
    assert_eq!(install.parameters["required"], json!(["url"]));
    assert_eq!(install.parameters["properties"]["url"]["type"], "string");
    assert_eq!(install.parameters["properties"]["url"]["minLength"], 1);
    assert!(install.parameters["properties"].get("package").is_none());

    let key = ToolRegistry::builtin_descriptor("her_box_key").expect("her_box_key");
    assert_eq!(key.parameters["required"], json!(["key"]));
    assert_eq!(key.parameters["properties"]["key"]["enum"], json!(SANDBOX_KEY_ENUM));
    assert_eq!(key.parameters["properties"]["times"]["type"], "integer");
    assert_eq!(key.parameters["properties"]["times"]["minimum"], 1);
    assert_eq!(key.parameters["properties"]["times"]["maximum"], 10);

    // Schema rejects invalid key or stale arg names fail-closed.
    let descriptors = vec![open, install, key];
    assert!(parse_plan_typed(
        &json!({"action": "her_box_open", "args": {"what": "https://example.com"}}).to_string(),
        &descriptors
    )
    .is_some());
    assert!(parse_plan_typed(
        &json!({"action": "her_box_open", "args": {"app": "notepad"}}).to_string(),
        &descriptors
    )
    .is_none());
    assert!(parse_plan_typed(
        &json!({"action": "her_box_install", "args": {"url": "https://example.com/a.zip"}})
            .to_string(),
        &descriptors
    )
    .is_some());
    assert!(parse_plan_typed(
        &json!({"action": "her_box_install", "args": {"package": "a.zip"}}).to_string(),
        &descriptors
    )
    .is_none());
    assert!(parse_plan_typed(
        &json!({"action": "her_box_key", "args": {"key": "space", "times": 3}}).to_string(),
        &descriptors
    )
    .is_some());
    assert!(parse_plan_typed(
        &json!({"action": "her_box_key", "args": {"key": "f12"}}).to_string(),
        &descriptors
    )
    .is_none());
    assert!(parse_plan_typed(
        &json!({"action": "her_box_key", "args": {"key": "space", "times": 99}}).to_string(),
        &descriptors
    )
    .is_none());

    // Verify 1:1 parameter & empty-$what fail-closed alignment directly against her_sandbox_agent.ps1.
    let ps1 = include_str!("../src/outputs/tools/her_sandbox_agent.ps1");
    assert!(ps1.contains("$req.what"), "agent ps1 must read $req.what");
    assert!(ps1.contains("$req.url"), "agent ps1 must read $req.url");
    assert!(ps1.contains("$req.key"), "agent ps1 must read $req.key");
    assert!(ps1.contains("$req.times"), "agent ps1 must read $req.times");
    let guard_pos = ps1
        .find("IsNullOrWhiteSpace($what)")
        .expect("agent ps1 must guard empty $what");
    let invalid_arg_pos = ps1
        .find("error_code = \"invalid_arg\"")
        .expect("agent ps1 must return invalid_arg");
    let start_proc_pos = ps1
        .find("Start-Process")
        .expect("agent ps1 must contain Start-Process");
    assert!(
        guard_pos < invalid_arg_pos && invalid_arg_pos < start_proc_pos,
        "empty $what fail-closed guard must run BEFORE any Start-Process"
    );

    // Execute the real PowerShell agent function in-process (without entering the infinite loop)
    // to prove empty/whitespace `$what` returns `ok = false, error_code = "invalid_arg"`.
    #[cfg(windows)]
    {
        let loop_idx = ps1
            .find("while ($true)")
            .expect("agent ps1 must have main loop");
        let defs_only = &ps1[..loop_idx];
        let tmp = unique_r8_temp("ps1");
        let harness = tmp.join("test_open_guard.ps1");
        let script = format!(
            "{defs_only}\n$res = Invoke-SandboxAction ([pscustomobject]@{{ do = 'open'; what = '   ' }})\n$res | ConvertTo-Json -Compress\n"
        );
        std::fs::write(&harness, script).unwrap();
        let out = std::process::Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                harness.to_str().unwrap(),
                tmp.to_str().unwrap(),
            ])
            .output()
            .expect("powershell.exe must run agent guard test");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let parsed: Value = serde_json::from_str(stdout.trim())
            .unwrap_or_else(|e| panic!("invalid ps1 json '{stdout}': {e}"));
        assert_eq!(parsed["ok"], json!(false));
        assert_eq!(parsed["error_code"], json!("invalid_arg"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    // Verify HerSandbox::ask propagates `error_code` on `!ok`.
    let tmp = unique_r8_temp("sb");
    let sb_dir = tmp.join("sb");
    let body_dir = tmp.join("body");
    std::fs::create_dir_all(&body_dir).unwrap();
    let mut hw = HardwareMasterPolicy::default();
    hw.her_sandbox_enabled = true;
    hw.her_sandbox_install = true;
    let auth = Arc::new(PolicyAuthority::new(hw, Default::default()));
    let runner = MailboxErrorRunner {
        box_dir: sb_dir.join("box"),
        reply_json: Mutex::new(json!({"ok": false, "error_code": "invalid_arg"}).to_string()),
    };
    let sb = HerSandbox::with_runner(sb_dir, body_dir, auth, Box::new(runner));
    let err = sb.ask("open", Map::new(), 2.0).unwrap_err();
    assert!(
        err.to_string().contains("invalid_arg"),
        "HerSandbox::ask must propagate error_code, got: {err}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn r8_2_sim_driver_act_and_calculator_route_through_tool_registry() {
    let mut driver = SenseSimDriver::new(SimDriverOptions {
        render_only: true,
        ..Default::default()
    })
    .expect("render-only sim driver initializes");

    // 1. "act" with her_box_* tools pulls exact ToolRegistry descriptors ("what", "url", "key", "times").
    let act_resp = driver.step(SimCommand::AuxCall {
        step_id: "r8-act".into(),
        aux_kind: "act".into(),
        payload: json!({
            "tools": [
                {"name": "her_box_open"},
                {"name": "her_box_install"},
                {"name": "her_box_key"}
            ],
            "request": "open a page in her box"
        }),
        router_stats_group: None,
    });
    assert!(act_resp.ok, "act step failed: {:?}", act_resp.error);
    let assembled = act_resp.assembled.expect("assembled snapshot");
    let combined: String = assembled
        .messages
        .iter()
        .map(|(_, c)| c.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(combined.contains("her_box_open") && combined.contains("\"what\""));
    assert!(combined.contains("her_box_install") && combined.contains("\"url\""));
    assert!(combined.contains("her_box_key") && combined.contains("\"times\""));
    assert!(!combined.contains("\"app\""));
    assert!(!combined.contains("\"package\""));

    // 2. "calculator" uses canonical ToolRegistry "calculate" descriptor (with arithmetic wire-format).
    let calc_desc: ToolDescriptor =
        ToolRegistry::builtin_descriptor("calculate").expect("calculate builtin");
    assert_eq!(
        calc_desc.parameters["properties"]["expression"]["x-wire-format"],
        "arithmetic"
    );
    let calc_resp = driver.step(SimCommand::AuxCall {
        step_id: "r8-calc".into(),
        aux_kind: "calculator".into(),
        payload: json!({"trigger": "200 * 0.8"}),
        router_stats_group: None,
    });
    assert!(calc_resp.ok, "calculator step failed: {:?}", calc_resp.error);
    let extra = calc_resp
        .state
        .as_ref()
        .and_then(|s| s.extra.as_ref())
        .expect("extra snapshot");
    assert_eq!(extra["has_schema"], json!(true));
}

#[test]
fn r8_3_organic_her_life_errand_trigger_enforces_all_gates_and_cooldown() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut hw = HardwareMasterPolicy::default();
    hw.her_life_enabled = true;
    hw.her_pc = true;
    let policy = Arc::new(PolicyAuthority::new(
        hw.clone(),
        CharacterPolicyOverrides::default(),
    ));
    let world = Arc::new(LiveWorld::new());
    let brain = Arc::new(ScriptedBrain::new(vec![
        r#"{"action":"her_pc_status","args":{},"share":false}"#,
        r#"{"action":null}"#,
        r#"{"action":"her_pc_status","args":{},"share":false}"#,
        r#"{"action":null}"#,
    ]));
    let mind = make_test_continuous_mind(
        rt.handle().clone(),
        Arc::clone(&brain),
        Arc::clone(&policy),
        Arc::clone(&world),
    );

    // Anchor a recent turn and read its recorded timestamp.
    let mut opts = UserInputOptions::default();
    opts.voice = false;
    let _ = mind.handle_user_input("hi", opts).unwrap();
    let t0 = mind.last_turn_at();
    world.set_active_user_state("here");

    // 1. Short quiet gap (90s < 180s while user is at PC) -> suppressed.
    assert!(try_trigger_organic_her_life_errand(&mind, t0 + 90.0).is_none());

    // 2. her_life_enabled == false -> suppressed even when idle >= 180s.
    let mut hw_off = hw.clone();
    hw_off.her_life_enabled = false;
    policy.update_hardware(hw_off);
    assert!(try_trigger_organic_her_life_errand(&mind, t0 + 200.0).is_none());
    policy.update_hardware(hw.clone());

    // 3. DND covering local hour -> suppressed.
    let local_hr = mind.local_hour_at(t0 + 200.0);
    let ov_dnd = CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
        "proactive_enabled": true,
        "dnd_range": [local_hr, (local_hr + 2) % 24]
    }))]);
    policy.update_overrides(ov_dnd);
    assert!(try_trigger_organic_her_life_errand(&mind, t0 + 200.0).is_none());
    policy.update_overrides(CharacterPolicyOverrides::default());

    // 4. Third-person present -> suppressed during cooldown window, clears once elapsed.
    world.mark_third_person_present(5.0, t0 + 200.0);
    assert!(try_trigger_organic_her_life_errand(&mind, t0 + 202.0).is_none());
    let t_clear = t0 + 210.0;

    // 5. SleepCompanion active -> suppressed.
    world.record_sleep_companion(SleepCompanionState {
        mins: 5,
        sound: SleepVoiceMode::Whisper,
        phase: SleepPhaseKind::P1,
        at: t_clear,
    });
    assert!(try_trigger_organic_her_life_errand(&mind, t_clear).is_none());
    world.clear_sense_slot(SenseSlotId::SleepCompanion);

    // 6. All gates open + idle >= 180s -> triggers & persists cooldown in DB!
    let before_calls = brain.aux_calls().len();
    let fired = try_trigger_organic_her_life_errand(&mind, t_clear);
    assert!(
        fired.is_some(),
        "organic her_life errand must fire when idle and allowed"
    );
    let (_, active) = mind.active_snapshot();
    let persisted = active
        .db
        .get_kv(HER_LIFE_LAST_ERRAND_KV)
        .and_then(|v| v.as_f64())
        .expect("persisted her_life_last_errand_at timestamp");
    assert!(
        (persisted - t_clear).abs() < 1e-3,
        "persisted={persisted} expected~={t_clear}"
    );
    assert!(
        brain.aux_calls().len() > before_calls,
        "trigger must invoke run_autonomous_errand_tick"
    );

    // 7. During persisted cooldown (< 900s) -> suppressed!
    assert!(try_trigger_organic_her_life_errand(&mind, t_clear + 300.0).is_none());

    // 8. After cooldown elapses (>= 900s) -> triggers again!
    let after_cooldown = t_clear + HER_LIFE_COOLDOWN_SECS + 1.0;
    world.set_active_user_state("away");
    let fired_again = try_trigger_organic_her_life_errand(&mind, after_cooldown);
    assert!(
        fired_again
            .as_deref()
            .is_some_and(|s| s.contains("own_time_away")),
        "away errand must fire after cooldown with own_time_away tag, got: {fired_again:?}"
    );
}

struct StubCamVlm;

impl ImageSemantic for StubCamVlm {
    fn describe_rgb(&self, _frame: &Arc<RgbFrame>, _prompt: &str) -> Result<String> {
        Ok(r#"{"visible":true,"description":"sitting at desk","speaking":false,"occluded":false,"expression":"none","confidence":0.1}"#.into())
    }
}

#[test]
fn r8_4_camera_sense_passes_live_policy_snapshot_to_micro_expression_gate() {
    let mut hw = HardwareMasterPolicy::default();
    hw.camera = true;
    let policy = Arc::new(PolicyAuthority::new(
        hw.clone(),
        CharacterPolicyOverrides::default(),
    ));
    let world = Arc::new(LiveWorld::new());
    let sense = CameraSense::with_config(
        Arc::clone(&world),
        Some(Arc::new(StubCamVlm)),
        CameraSenseConfig {
            policy: Some(Arc::clone(&policy)),
            ..Default::default()
        },
    );
    sense.start().unwrap();

    let bright = Arc::new(RgbFrame {
        width: 8,
        height: 8,
        rgb: Arc::new(vec![180u8; 8 * 8 * 3]),
    });
    let smile_json = json!({
        "visible": true,
        "description": "sitting at desk smiling",
        "speaking": false,
        "occluded": false,
        "expression": "smile",
        "confidence": 0.95
    })
    .to_string();

    let t0 = 1_770_050_000.0;
    for i in 0..3 {
        let _ = sense
            .observe_frame(CameraFrameInput::desktop(
                Arc::clone(&bright),
                Some(smile_json.clone()),
                false,
                t0 + i as f64,
            ))
            .unwrap();
    }
    assert_eq!(
        world.get_sense_value(SenseSlotId::MicroExpr, t0 + 2.0),
        Some(SlotValue::MicroExpr(ExpressionKind::SilentSmile)),
        "live PolicyAuthority camera_enabled=true must allow micro-expression gate"
    );

    // Revoke camera in live PolicyAuthority -> gate & slot fail closed immediately.
    let mut hw_off = hw;
    hw_off.camera = false;
    policy.update_hardware(hw_off);
    let denied = sense
        .observe_frame(CameraFrameInput::desktop(
            Arc::clone(&bright),
            Some(smile_json),
            false,
            t0 + 10.0,
        ))
        .unwrap();
    assert!(
        denied.is_none(),
        "observe_frame must reject when camera_enabled == false"
    );
    assert!(
        world.get_sense_value(SenseSlotId::MicroExpr, t0 + 10.0).is_none(),
        "stale micro-expression slot must be cleared when camera_enabled == false"
    );
    sense.stop();
}
