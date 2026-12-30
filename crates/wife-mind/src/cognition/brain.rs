use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex};

use chrono::FixedOffset;
use serde_json::{json, Value};

use crate::cognition::input_assembler::AssembledBrainInput;
use crate::core_types::policy::{EffectivePolicy, PolicyAuthority};
use crate::core_types::protocol::{Control, GO_ON};
use crate::domain::emotions::{voice_of, Emotions, SomaticState};
use crate::domain::memory::Memory;
use crate::domain::relationship::RelationshipState;
use crate::domain::steering::ControlVectorScale;
use crate::domain::threads::Threads;
use crate::storage::db::Database;
use std::time::{SystemTime, UNIX_EPOCH};
use wife_core::character::Character;

pub use wife_infer::RUNAWAY_MAX_TOKENS;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: i32,
    pub presence_penalty: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub dry_penalty_last_n: usize,
    pub seed: Option<u64>,
}

impl SamplingParams {
    /// Greedy decoding: structured tasks (`listen` / `act` / `reflect` / `profile` / `episodic_bridge`) must not use high-temperature sampling.
    pub fn greedy() -> Self {
        Self { temperature: 0.0, min_p: 0.0, ..Self::default() }
    }

    /// Arithmetic is greedy. Repeated digits and operators retain their logits.
    pub fn calculator() -> Self {
        Self { temperature: 0.0, min_p: 0.0, dry_multiplier: 0.0, dry_base: 1.75, dry_allowed_length: 3, ..Self::default() }
    }

    /// Subtitle translation: low temperature with narrow nucleus and DRY disabled.
    pub fn subtitle() -> Self {
        Self { temperature: 0.15, top_p: 0.85, min_p: 0.0, top_k: 20, presence_penalty: 0.0, dry_multiplier: 0.0, ..Self::default() }
    }

    /// Single source of truth for per-task sampling parameters shared by production requests and `wife-eval`.
    pub fn for_task(task_id: &str) -> Self {
        match task_id {
            "subtitle" => Self::subtitle(),
            t if t.starts_with("subtitle_") => Self::subtitle(),
            "calculator" => Self::calculator(),
            "listen" | "act" | "reflect" | "profile" | "profile_single_pass" | "episodic_bridge" => Self::greedy(),
            _ => Self::default(),
        }
    }
}

/// All tasks share the same upper bound. Inference clamps it to the live context.
pub fn production_max_tokens(_task_id: &str) -> usize {
    RUNAWAY_MAX_TOKENS
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.65,
            top_p: 0.88,
            min_p: 0.08,
            top_k: 20,
            presence_penalty: 0.0,
            dry_multiplier: 0.0,
            dry_base: 1.0,
            dry_allowed_length: 2,
            dry_penalty_last_n: 4096,
            seed: None,
        }
    }
}

/// Zero-copy reference to an in-memory `RgbFrame`, passed directly into the native 27-layer ViT and M-RoPE.
#[derive(Debug, Clone)]
pub struct BrainImageRef {
    pub width: u32,
    pub height: u32,
    pub rgb: Arc<Vec<u8>>,
}

impl BrainImageRef {
    pub fn from_rgb(width: u32, height: u32, rgb: Arc<Vec<u8>>) -> Self {
        Self { width, height, rgb }
    }
}

/// Compile-time sealed dialogue turn request.
/// Dialogue turns MUST carry an `AssembledBrainInput` produced by
/// `SenseSlotStore -> SenseAssembler -> InputAssembler` and run 100% unconstrained (no JSON Schema FSM).
#[derive(Debug, Clone)]
pub struct TurnRequest {
    pub input: AssembledBrainInput,
    pub max_tokens: usize,
    pub think: bool,
    pub think_budget: Option<usize>,
    pub sampling: SamplingParams,
    pub adapter: String,
    /// Observational snapshot of L1-capped steering weights committed by `AffectiveKernel`
    /// (read-only telemetry; `AffectiveKernel` is the sole writer to `BrainClient::set_live_emotion`).
    pub control_vectors: Vec<ControlVectorScale>,
    /// Maps to the `ActiveUnionPlan` 256-bit task mask bitmap (e.g. `"speech_ja"` / `"vision"`).
    pub task_id: String,
    /// Zero-copy in-memory visual frame references (zero BMP / Base64 encoding/decoding).
    pub images: Vec<BrainImageRef>,
    /// Current dialogue epoch anchor ID used by the kernel to validate incremental consciousness-stream consistency.
    pub epoch_checkpoint_id: Option<u64>,
    /// Optional structured assistant opening prefix (`I1_prefill4`) prefilled after
    /// `<|im_start|>assistant\n<think></think>` and emitted verbatim ahead of sampled tokens.
    pub assistant_prefill: Option<String>,
}

impl TurnRequest {
    pub fn messages(&self) -> &[(String, String)] {
        self.input.messages()
    }
}

/// Strictly separate structured Aux / Subtitle request (JSON-Schema-constrained or standalone subtitle).
/// Cannot be submitted to `BrainClient::stream_turn`.
#[derive(Debug, Clone)]
pub struct AuxRequest {
    pub messages: Vec<(String, String)>,
    pub schema: Option<Value>,
    pub max_tokens: usize,
    pub think: bool,
    pub think_budget: Option<usize>,
    pub sampling: SamplingParams,
    pub adapter: String,
    pub control_vectors: Vec<ControlVectorScale>,
    /// Maps to the `ActiveUnionPlan` 256-bit task mask bitmap (e.g. `"listen"` / `"act"` / `"reflect"` / `"subtitle"`).
    pub task_id: String,
    /// Zero-copy in-memory visual frame references.
    pub images: Vec<BrainImageRef>,
}

/// Speculative GPU work uses the system message and confirmed history.
/// A partial transcript is never part of this cache.
pub struct SpeechPrefix {
    pub system: String,
    /// Previously accepted assistant wire text, never the incoming transcript.
    pub previous_reply: Option<String>,
    pub task: String,
    pub epoch: u64,
}

pub trait SpeechPrefixCache: Send + Sync {
    fn needs_prefix(&self) -> bool;
    fn prepare(&self, prefix: SpeechPrefix) -> Result<(), String>;
}

pub trait BrainClient: Send + Sync {
    fn speech_prefix_cache(&self) -> Option<&dyn SpeechPrefixCache> {
        None
    }

    fn feeling_enabled(&self) -> bool {
        false
    }
    fn serves(&self, _adapter: &str) -> bool {
        false
    }
    fn is_native_kernel(&self) -> bool {
        false
    }
    fn pending_episodic_spill(&self) -> Option<u64> {
        None
    }
    fn acknowledge_episodic_spill(&self, _ticket: u64) -> bool {
        false
    }
    fn has_vision(&self) -> bool {
        false
    }
    /// Returns exact main consciousness-stream token count in O(1) (`None` for non-native clients).
    fn exact_token_count(&self) -> Option<usize> {
        None
    }
    /// Returns available main consciousness-stream context capacity for the active tier (Daily 131K / Game 32K).
    fn slot_context(&self) -> Option<usize> {
        None
    }
    /// Appends a segment for the given layer (0=L1..=4=L5) to the incremental token-level 5-layer consciousness stream.
    fn append_context_segment(&self, _layer: u8, _text: &str) {}
    /// Prefills streaming finalized chunks from dual-path ASR while listening.
    fn speculative_prefill_asr(&self, _text: &str) {}
    /// Lock-free mid-turn emotion steering update (takes effect on the very next GPU token
    /// without recapturing CUDA Graphs).
    fn set_live_emotion(&self, _dim: usize, _value: f32) {}
    /// Opt-in Arch-7: install or clear a `.w4seka` bundle for one-shot QSA prefill L1 key editing.
    fn set_seka_bundle(
        &self,
        _bundle: Option<&wife_infer::arch7_seka::SekaBundle>,
    ) -> Result<(), String> {
        Ok(())
    }
    /// Opt-in Arch-7: pin the first `tokens` L1 prefix tokens in QSA sparse block selection.
    fn set_qsa_pin_prefix_tokens(&self, _tokens: usize) -> Result<(), String> {
        Ok(())
    }
    /// Opt-in Arch-7: enable or disable 30L GDN 64K DeltaS/DASC on-device bounded surprise prior.
    fn set_gdn_deltas_config(
        &self,
        _cfg: Option<wife_infer::arch7_seka::GdnDeltaSConfig>,
    ) -> Result<(), String> {
        Ok(())
    }
    /// Opt-in Arch-7: install or clear a `< 2 MiB` `.w4mem` Memory Inception pre-RoPE rule-slot bank.
    fn set_memory_inception_bank(
        &self,
        _bank: Option<&wife_infer::arch7_seka::MemoryInceptionBank>,
    ) -> Result<(), String> {
        Ok(())
    }
    /// Opt-in Arch-7: install or clear a unified `.w4cv v2` bundle (18-axis tangent-space angular steering).
    fn set_cvec_v2_bundle(
        &self,
        _bundle: Option<&wife_infer::arch7_seka::W4CvV2Bundle>,
    ) -> Result<(), String> {
        Ok(())
    }
    /// Opt-in Arch-7: update functional `.w4cv v2` axis weights without blocking active decode
    /// or recapturing CUDA Graphs.
    fn set_cvec_v2_axis_weights(
        &self,
        _weights: &std::collections::HashMap<String, f32>,
    ) -> Result<(), String> {
        Ok(())
    }
    /// Returns whether a `.w4cv v2` angular steering bundle is currently installed.
    fn has_cvec_v2_bundle(&self) -> bool {
        false
    }
    /// Lock-free read of the latest bounded GDN `DeltaS` surprise drift scalar in `[0.0, 1.0]`
    /// for bidirectional cognitive surprise coupling into Arch-8.
    fn last_gdn_surprise_drift(&self) -> f32 {
        0.0
    }
    /// Returns lightweight logit entropy & top-1-vs-top-2 confidence margin from the latest turn.
    fn last_turn_logit_telemetry(&self) -> Option<wife_infer::sampler::LogitTelemetry> {
        None
    }
    /// Exact interruption rollback: retains only the prefix tokens actually played out to eliminate KV pollution from unspoken tails.
    fn commit_delivered_text(&self, _full_generated: &str, _delivered_prefix: &str) {}
    /// Candidate mappings are estimates. Free memory comes from a live driver sample.
    fn tier_residency(&self) -> Option<wife_infer::vram_guard::TierResidency> {
        None
    }
    /// Switches VRAM tier (`true` = Game 40K, `false` = Daily 144K).
    fn set_vram_mode(&self, _game_mode: bool) -> Result<(), String> {
        Ok(())
    }
    /// Describes a frame via zero-copy in-memory RGB24 passed directly to ViT.
    fn describe_image_rgb(
        &self,
        _width: u32,
        _height: u32,
        _rgb: &[u8],
        _prompt: &str,
    ) -> Result<String, String> {
        Err("vision not supported".into())
    }
    /// Registers a foreground-turn preemption guard (wakes background preemptible waiters on drop).
    fn register_foreground_guard(&self) -> Option<Box<dyn Send>> {
        None
    }
    /// Waits for foreground turns to release (used by background tasks such as `listen` to yield).
    fn wait_for_foreground_idle(&self, _deadline: std::time::Instant) -> bool {
        true
    }
    fn stream_turn(
        &self,
        req: &TurnRequest,
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<(), String>;
    fn adapter_call(&self, req: &AuxRequest, cancel: &AtomicBool) -> Result<String, String>;
    fn base_call(&self, req: &AuxRequest, cancel: &AtomicBool) -> Result<String, String>;
    /// Route B standalone lightweight subtitle translation (native kernel hard-routes to prefix-free `preemptible = false` `subtitle` micro-branch).
    fn subtitle_call(&self, req: &AuxRequest, cancel: &AtomicBool) -> Result<String, String> {
        self.base_call(req, cancel)
    }
}

static NEXT_TURN_ID: AtomicI64 = AtomicI64::new(1);

/// Gives the UI a lower bound when switching characters to discard already-created old turns without allocating a new ID.
pub fn next_turn_id() -> i64 {
    NEXT_TURN_ID.load(Ordering::Acquire)
}

/// Device session where speech is played out. Headset wearing and audio routing are maintained by device events.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TurnRoute {
    pub channel: String,
    pub session: String,
}

impl Default for TurnRoute {
    fn default() -> Self {
        Self::new("desktop", "")
    }
}

impl TurnRoute {
    pub const DESKTOP_ONLY: &'static str = "desktop_only";

    pub fn new(channel: &str, session: &str) -> Self {
        Self { channel: channel.into(), session: session.into() }
    }

    /// Delivered locally only; not forwarded via companion desktop sync or away-audio subscriptions.
    pub fn desktop_only() -> Self {
        Self::new(Self::DESKTOP_ONLY, "")
    }

    pub fn is_desktop_only(&self) -> bool {
        self.channel == Self::DESKTOP_ONLY
    }

    pub fn is_mobile(&self) -> bool {
        matches!(self.channel.as_str(), "wife-mobile" | "mobile")
    }
}

pub struct Turn {
    pub id: i64,
    pub kind: String,
    pub text: String,
    pub event_id: Option<i64>,
    pub reason: String,
    pub follow_up_ids: Vec<i64>,
    /// True when the owner types or sends a photo. Playback devices and interaction surfaces cannot alter input medium.
    pub input_is_text: bool,
    pub voice: bool,
    pub cancel: Arc<AtomicBool>,
    pub output_started: AtomicBool,
    pub utterance_id: Option<i64>,
    pub context: Mutex<serde_json::Map<String, Value>>,
    pub failure: Mutex<String>,
    pub about: Option<String>,
    pub why: String,
    pub reckon: String,
    pub silent: bool,
}

impl Turn {
    pub fn set_route(&self, route: &TurnRoute) {
        let mut ctx = self.context.lock().unwrap_or_else(|e| e.into_inner());
        ctx.insert("channel".into(), json!(route.channel));
        ctx.insert("session".into(), json!(route.session));
    }

    pub fn route(&self) -> TurnRoute {
        let ctx = self.context.lock().unwrap_or_else(|e| e.into_inner());
        TurnRoute::new(
            ctx.get("channel").and_then(Value::as_str).unwrap_or("desktop"),
            ctx.get("session").and_then(Value::as_str).unwrap_or_default(),
        )
    }
    pub fn new(kind: &str, text: &str) -> Self {
        Self {
            id: NEXT_TURN_ID.fetch_add(1, Ordering::Relaxed),
            kind: kind.to_string(),
            text: text.to_string(),
            event_id: None,
            reason: String::new(),
            follow_up_ids: Vec::new(),
            input_is_text: kind == "user",
            voice: true,
            cancel: Arc::new(AtomicBool::new(false)),
            output_started: AtomicBool::new(false),
            utterance_id: None,
            context: Mutex::new(serde_json::Map::new()),
            failure: Mutex::new(String::new()),
            about: None,
            why: String::new(),
            reckon: String::new(),
            silent: false,
        }
    }
}

pub struct Mind {
    pub character: Character,
    pub db: Arc<Database>,
    pub policy: Arc<PolicyAuthority>,
    pub memory: Arc<Memory>,
    pub emotions: Arc<Emotions>,
    pub threads: Arc<Threads>,
    pub tz: FixedOffset,
}

impl Mind {
    pub fn clone_in_memory(&self) -> Result<Self, String> {
        let mem_db = Arc::new(self.db.copy_in_memory().map_err(|e| e.to_string())?);
        let emotions = Arc::new(self.emotions.clone_for_db(Arc::clone(&mem_db)));
        let mut memory = self.memory.clone_for_db(Arc::clone(&mem_db));
        let emo_for_mem = Arc::clone(&emotions);
        memory.emotion_values = Arc::new(move || emo_for_mem.values(None));
        Ok(Self {
            character: self.character.clone(),
            db: Arc::clone(&mem_db),
            policy: Arc::clone(&self.policy),
            memory: Arc::new(memory),
            emotions,
            threads: Arc::new(Threads::new(Arc::clone(&mem_db), self.threads.tz_offset_secs)),
            tz: self.tz,
        })
    }

    pub fn effective_policy(&self) -> Arc<EffectivePolicy> {
        self.policy.snapshot()
    }
}

pub fn default_control_at(mind: &Mind, follow_up_ids: &[i64], now: f64) -> Control {
    let mut somatic = SomaticState::load(&mind.db);
    somatic.decay_with_tz(now, mind.tz.local_minus_utc());
    let tz = mind.tz.local_minus_utc();
    let policy = mind.policy.snapshot();
    let stage = RelationshipState::load(&mind.db)
        .effective_stage(policy.preferences.relationship_stage_override);
    let vals = mind.emotions.values_for_stage_with_tz(stage, Some(now), tz);
    let mut voice_layers: Vec<(String, f64)> = Vec::new();
    for (feeling, _) in mind.emotions.mood_for_stage_with_tz(stage, Some(now), tz) {
        let tag = voice_of(&feeling);
        if tag == "aroused" && stage == 0 {
            continue;
        }
        if voice_layers.iter().any(|(name, _)| name == tag) {
            continue;
        }
        let level = vals.get(&feeling).copied().unwrap_or_default();
        voice_layers.push((tag.to_owned(), level));
    }
    let mut tts_emotion = voice_layers.first().map(|v| v.0.clone()).unwrap_or_else(|| "general".into());
    if somatic.sleepiness >= 0.45 {
        tts_emotion = "languid".to_string();
    } else if stage > 0
        && somatic.afterglow >= 0.35
        && matches!(tts_emotion.as_str(), "general" | "calm" | "soft" | "happy")
    {
        let shy = vals.get("shy").copied().unwrap_or(0.0);
        tts_emotion = if shy >= 0.25 { "shy" } else { "languid" }.to_string();
    }
    if !voice_layers.iter().any(|(tag, _)| tag == &tts_emotion) && tts_emotion != "general" {
        voice_layers.insert(0, (tts_emotion.clone(), somatic.sleepiness.max(somatic.afterglow)));
    }
    Control {
        voice_layers,
        speak: true,
        strategy: "gentle_companionship".to_string(),
        tts_emotion,
        reminds: follow_up_ids.iter().map(|i| format!("T{i}")).collect(),
    }
}

pub fn default_control(mind: &Mind, follow_up_ids: &[i64]) -> Control {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64();
    default_control_at(mind, follow_up_ids, now)
}

pub fn sampling_as_json(s: &SamplingParams) -> Value {
    json!({
        "temperature": s.temperature,
        "top_p": s.top_p,
        "min_p": s.min_p,
        "top_k": s.top_k,
        "presence_penalty": s.presence_penalty,
        "dry_multiplier": s.dry_multiplier,
        "dry_base": s.dry_base,
        "dry_allowed_length": s.dry_allowed_length,
        "dry_penalty_last_n": s.dry_penalty_last_n,
    })
}

pub fn quiet_mode_for(turn: &Turn, busy_now: bool) -> &'static str {
    if turn.kind != "auto" || !turn.follow_up_ids.is_empty() {
        return "";
    }
    match turn.reason.as_str() {
        "perception" => "perception",
        "timer" => {
            if busy_now {
                "busy"
            } else {
                "timer"
            }
        }
        r if r == GO_ON => GO_ON,
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::emotions::Leanings;
    use chrono::DateTime;

    fn make_test_mind(tz_offset_secs: i32) -> Mind {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let emotions = Arc::new(
            Emotions::new(
                Arc::clone(&db),
                Arc::new(|| false),
                Arc::new(Leanings::default),
            )
            .with_tz_offset(tz_offset_secs),
        );
        let memory = Arc::new(Memory::new(Arc::clone(&db), None, true));
        let threads = Arc::new(Threads::new(Arc::clone(&db), tz_offset_secs));
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/brain.json")).unwrap();
        let name = fx["name"].as_str().unwrap();
        let address = fx["address"].as_str().unwrap();
        let character = Character {
            id: "test".into(),
            name: name.into(),
            address: address.into(),
            initial_address: address.into(),
            intimate_address: address.into(),
            primary_language: "zh".into(),
            profile_path: std::path::PathBuf::new(),
            state_dir: std::path::PathBuf::new(),
            voice_dir: std::path::PathBuf::new(),
            profile: json!({"name": name, "address": address}),
        };
        Mind {
            character,
            db,
            policy: Arc::new(PolicyAuthority::default()),
            memory,
            emotions,
            threads,
            tz: FixedOffset::east_opt(tz_offset_secs).unwrap(),
        }
    }

    #[test]
    fn concern_and_joy_survive_a_change_of_stage() {
        let mind = make_test_mind(0);
        let at = DateTime::parse_from_rfc3339("2026-06-15T13:00:00Z").unwrap().timestamp() as f64;
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/brain.json")).unwrap();
        for item in fx["impulses"].as_array().unwrap() {
            let name = item[0].as_str().unwrap();
            let amount = item[1].as_f64().unwrap();
            mind.emotions.feel_impulse(name, amount, 1., Some(at));
        }
        let first = default_control_at(&mind, &[], at);
        assert_eq!(first.voice_emotion(), "worried");
        assert!(first.voice_layers.iter().any(|(k, _)| k == "happy"));
        assert!(!first.voice_layers.iter().any(|(k, _)| k == "aroused"));
        RelationshipState { stage: 3, ..Default::default() }.save(&mind.db);
        assert_eq!(default_control_at(&mind, &[], at).voice_emotion(), "aroused");
        assert!(default_control_at(&mind, &[], at).voice_layers.iter().any(|(k, _)| k == "happy"));
    }

    #[test]
    fn test_default_control_at_uses_mind_tz_for_somatic_sleepiness() {
        // 2026-06-15T02:00:00Z -> 02:00 late night in UTC (+00:00), 10:00 morning in +08:00
        let ts = DateTime::parse_from_rfc3339("2026-06-15T02:00:00Z")
            .unwrap()
            .timestamp() as f64;

        let mind_utc = make_test_mind(0);
        let mind_cn = make_test_mind(8 * 3600);

        let seeded = SomaticState {
            sleepiness: 0.30,
            night_company_secs: 7200.0,
            updated_at: ts - 900.0,
            ..Default::default()
        };
        seeded.save(&mind_utc.db);
        seeded.save(&mind_cn.db);

        let ctrl_utc = default_control_at(&mind_utc, &[], ts);
        let ctrl_cn = default_control_at(&mind_cn, &[], ts);
        assert_eq!(
            ctrl_utc.tts_emotion, "languid",
            "UTC 02:00 late-night somatic sleepiness must select languid"
        );
        assert_ne!(
            ctrl_cn.tts_emotion, "languid",
            "+08:00 10:00 daytime must decay sleepiness below 0.45 instead of drifting to OS tz"
        );
    }
    #[test]
    fn calculator_keeps_repeated_tokens_unpenalized() {
        let policy = SamplingParams::for_task("calculator");
        assert_eq!(policy.temperature, 0.0);
        assert_eq!(policy.dry_multiplier, 0.0);
        assert_eq!(policy.presence_penalty, 0.0);
    }
    #[test]
    fn every_generation_path_uses_the_runaway_limit() {
        for task in ["speech", "vision", "blind", "act", "calculator", "listen", "reflect",
                     "profile", "profile_single_pass", "episodic_bridge", "subtitle", "subtitle_ja_to_zh"] {
            assert_eq!(production_max_tokens(task), 8192);
        }
        assert_eq!(wife_infer::generation_budget(usize::MAX, 250, 16384), 8192);
        assert_eq!(wife_infer::generation_budget(8192, 16381, 16384), 3);
        assert_eq!(wife_infer::generation_budget(8192, 16384, 16384), 0);
        assert_eq!(wife_infer::generation_budget(8192, usize::MAX, 16384), 0);
        assert_eq!(wife_infer::generation_budget(2, 100, 4096), 2);
    }
}
