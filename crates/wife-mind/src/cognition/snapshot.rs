//! Layer 3 sole 5-layer KV-cache-optimal prompt assembler and structured turn context builder.
//! Imports ONLY Layers 0-2 (`core_types`, `storage`, `domain`); zero Layer 3 sibling imports.

use crate::core_types::capability::CapabilitySet;
use crate::core_types::clock::dt_of;
use crate::core_types::emotion_constants::FeelingId;
use crate::core_types::policy::PreferencePolicy;
use crate::core_types::protocol::{
    normalize_primary_language, BodyLimits, SpeechContract, SpeechContractOptions, RUNAWAY_MAX_TOKENS,
};
use crate::core_types::slots::{
    render_back_after, render_slot_value, render_spatiotemporal_cue, IntimacyPhaseKind,
    SensorySlotStore, SlotId, SlotValue, SpatiotemporalCue,
};
use crate::core_types::spec::MindSpec;
use crate::domain::context_epoch::ContextEpochState;
use crate::domain::daily_slices::load_today_lines;
use crate::domain::emotions::{leaning, Leanings};
use crate::domain::held_back::{HELD_BACK_MAX_TIMELINE, HELD_BACK_WINDOW_SECONDS};
pub use crate::domain::lived_attitudes::{
    format_lived_attitude, render_active_attitudes, render_active_attitudes_for_locale,
};
use crate::domain::memory::{Memory, MemoryQueryChannels, RecallRequest, VALID_AT};
use crate::domain::presence::{desktop_event, presence, PresenceQuery};
use crate::domain::relationship::{RelationshipState, SharedPhase};
use crate::domain::threads::Threads;
use crate::storage::db::{Database, EventRow, CURRENT_REQUIREMENT};
use chrono::DateTime;
use rusqlite::{params, OptionalExtension};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

pub use crate::core_types::clock::{
    absolute_title, ago, clock_str, date_str, day_period_key, day_str, format_clock_anchor,
    instant_rank, now_secs, render_timeline_line, run_started, should_emit_time_anchor, span,
    TimelineItem,
};
pub use crate::core_types::protocol::{BeatMode, GO_ON};
pub use crate::core_types::sanitize::{
    addon_name, approx_token_count, field_str, game_addon_for, has_prompt_injection_pattern,
    input_label, program_label, sanitize_untrusted_external_text,
};

fn snapshot_spec() -> &'static crate::core_types::spec::SnapshotSpec {
    &MindSpec::global().snapshot
}

fn is_non_empty_tag_value(val: &Value) -> bool {
    match val {
        Value::Null => false,
        Value::String(s) => !s.trim().is_empty(),
        Value::Array(a) => !a.is_empty() && a.iter().any(is_non_empty_tag_value),
        Value::Object(o) => !o.is_empty(),
        _ => true,
    }
}

fn persona_tags(profile: &Value) -> &Value {
    &profile["runtime_persona"]["tags"]
}

pub fn character_leanings(profile: &Value) -> Leanings {
    leaning(persona_tags(profile))
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DesktopOrigin {
    pub window_id: Option<i64>,
    pub media_boundary: Option<i64>,
    pub media_id: Option<i64>,
}

impl DesktopOrigin {
    pub fn at(db: &Database, now: f64) -> Self {
        let began = run_started(db);
        let window = desktop_event(db, "window", began, now, i64::MAX);
        let media = desktop_event(db, "media", began, now, i64::MAX);
        let attended = media.as_ref().is_some_and(|m| {
            m.meta["playing"] == true
                && m.meta["attended"] == true
                && window
                    .as_ref()
                    .is_none_or(|w| w.meta["active"] != false && (w.at, w.id) <= (m.at, m.id))
        });
        Self {
            window_id: window.as_ref().map(|w| w.id),
            media_boundary: media.as_ref().map(|m| m.id),
            media_id: media.filter(|_| attended).map(|m| m.id),
        }
    }

    pub fn tag(&self, meta: &mut serde_json::Map<String, Value>) {
        meta.insert("surface".into(), json!("desktop"));
        meta.insert("window_id".into(), json!(self.window_id));
        meta.insert("media_boundary".into(), json!(self.media_boundary));
        meta.insert("media_id".into(), json!(self.media_id));
    }

    fn matches(&self, meta: &Value) -> bool {
        self.window_id == meta["window_id"].as_i64()
            && self.media_boundary == meta["media_boundary"].as_i64()
            && self.media_id == meta["media_id"].as_i64()
    }
}

pub fn current_media(db: &Database, now: f64) -> Option<EventRow> {
    db.event(DesktopOrigin::at(db, now).media_id?)
}

pub fn running_game(db: &Database, now: f64) -> Option<EventRow> {
    desktop_event(db, "window", run_started(db), now, i64::MAX)
        .filter(|w| w.meta["active"] == true && w.meta["activity"] == "game")
}

fn window_label(w: &EventRow) -> String {
    let title = w.meta["title"].as_str().unwrap_or_default();
    if !title.is_empty() {
        title.to_owned()
    } else {
        program_label(w.meta["process"].as_str().unwrap_or_default())
    }
}

fn sound_source(db: &Database, event: &EventRow, policy: &PreferencePolicy) -> String {
    let visible = |e: &EventRow| {
        let app = e.meta["process"]
            .as_str()
            .or_else(|| e.meta["app"].as_str())
            .unwrap_or("");
        let title = e.meta["title"].as_str().unwrap_or("");
        policy.sees_screen
            && !policy.blocks_window(app, title)
            && policy.redact_window_title(title) == title
    };
    if let Some(m) = event.meta["media_id"].as_i64().and_then(|id| db.event(id)) {
        if m.at <= event.at
            && m.meta["modality"] == "media"
            && m.meta["attended"] == true
            && visible(&m)
        {
            if let Some(app) = m.meta["app"].as_str().filter(|s| !s.is_empty()) {
                return program_label(app);
            }
        }
    }
    if let Some(w) = event.meta["window_id"].as_i64().and_then(|id| db.event(id)) {
        if w.at <= event.at
            && w.meta["modality"] == "window"
            && w.meta["activity"] == "game"
            && visible(&w)
        {
            return format!("game:{}", window_label(&w));
        }
    }
    "pc".to_string()
}

const CLOUD_TITLE: u8 = 1;
const CLOUD_SCREEN: u8 = 2;
const CLOUD_MEDIA: u8 = 4;
const CLOUD_AUDIO: u8 = 8;
const CLOUD_MEMORY: u8 = 16;
const CLOUD_ALL: u8 = 31;

/// Tags the data categories actually cited by an answer so revoking a grant prevents historical replies from re-injecting it.
fn source_mask(gates: &Value) -> u8 {
    [
        ("title", CLOUD_TITLE),
        ("screen", CLOUD_SCREEN),
        ("media", CLOUD_MEDIA),
        ("audio", CLOUD_AUDIO),
        ("memory", CLOUD_MEMORY),
    ]
    .into_iter()
    .filter(|(name, _)| gates[*name] == true)
    .fold(0, |mask, (_, bit)| mask | bit)
}

fn public_profile_field(key: &str) -> bool {
    matches!(key, "language" | "capabilities" | "location")
}

pub fn then_named(db: &Database) -> Arc<dyn Fn(f64) -> String + Send + Sync> {
    let card = db.get_kv("card");
    let earlier = db
        .get_kv("earlier_cards")
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    Arc::new(move |at: f64| -> String {
        let Some(c_now) = card.as_ref().and_then(|v| v.as_object()) else {
            return String::new();
        };
        let Some(was) = earlier.iter().find(|c| {
            c.get("until")
                .and_then(|u| u.as_f64())
                .map(|u| at < u)
                .unwrap_or(false)
        }) else {
            return String::new();
        };
        let same = c_now.iter().all(|(k, v)| was.get(k) == Some(v));
        if same {
            String::new()
        } else {
            let n = was.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let a = was.get("address").and_then(|v| v.as_str()).unwrap_or("");
            format!(" (formerly {n}/{a})")
        }
    })
}

pub fn perceptions(db: &Database, now: f64) -> Vec<EventRow> {
    visible_perceptions(db, now, |_| true)
}

fn visible_perceptions(
    db: &Database,
    now: f64,
    allowed: impl Fn(&EventRow) -> bool,
) -> Vec<EventRow> {
    let origin = DesktopOrigin::at(db, now);
    let began = run_started(db);
    let in_scope = |e: &EventRow| {
        if e.at > now || e.text.is_empty() || !allowed(e) {
            return false;
        }
        if e.meta["surface"] == "desktop" && e.at < began {
            return false;
        }
        match e.meta["modality"].as_str() {
            Some("game_session") => false,
            Some("audio" | "ambient")
                if e.meta["source"] == "system_audio"
                    || e.meta["perception_kind"] == "computer_voice" =>
            {
                origin.matches(&e.meta)
            }
            _ => true,
        }
    };
    let snap = snapshot_spec();
    let since = now - snap.perception_window_secs;
    let all_recent = db.scene_events(&["perception"], since, now, 512);
    let fresh: Vec<_> = all_recent
        .into_iter()
        .filter(|e| in_scope(e) && e.meta["perception_kind"] != "ambient")
        .map(|mut e| {
            if e.meta["modality"] == "vision"
                && e.meta["surface"] == "desktop"
                && (origin.window_id != e.meta["window_id"].as_i64()
                    || origin.media_boundary != e.meta["media_boundary"].as_i64())
            {
                e.meta["past_frame"] = json!(true);
            }
            e
        })
        .collect();
    let mut always = Vec::new();
    let mut non_always = Vec::new();
    let mut told: HashMap<String, i64> = HashMap::new();
    for e in &fresh {
        let mod_s = e.meta.get("modality").and_then(|v| v.as_str()).unwrap_or("");
        let pk = e
            .meta
            .get("perception_kind")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if mod_s == "voice" || pk == "action_result" {
            always.push(e.clone());
        } else {
            if mod_s == "addon" {
                told.insert(e.text.clone(), e.id);
            }
            non_always.push(e.clone());
        }
    }
    let recent: Vec<EventRow> = non_always
        .into_iter()
        .filter(|e| told.get(&e.text).copied().unwrap_or(e.id) == e.id)
        .collect();
    let recent = if recent.len() > snap.max_perceptions {
        recent[recent.len() - snap.max_perceptions..].to_vec()
    } else {
        recent
    };

    let mut scene: Vec<_> = [origin.window_id, origin.media_id]
        .into_iter()
        .flatten()
        .filter_map(|id| db.event(id))
        .filter(in_scope)
        .collect();

    if let Some(picture) = fresh
        .iter()
        .rev()
        .find(|e| e.meta["modality"] == "vision" && e.meta["past_frame"] != true)
    {
        let frame = picture.meta["frame_id"].as_i64();
        scene.extend(
            fresh
                .iter()
                .filter(|e| {
                    e.id == picture.id
                        || (frame.is_some()
                            && e.meta["frame_id"].as_i64() == frame
                            && e.meta["modality"] == "vision"
                            && e.meta["past_frame"] != true)
                })
                .take(2)
                .cloned(),
        );
    }
    let scene_ids: HashSet<i64> = scene.iter().map(|e| e.id).collect();
    let other: Vec<EventRow> = recent
        .into_iter()
        .filter(|e| !scene_ids.contains(&e.id))
        .collect();
    let take_other = snap.max_perceptions.saturating_sub(scene.len());
    let tail_other = if other.len() > take_other {
        &other[other.len() - take_other..]
    } else {
        &other[..]
    };
    let mut combined = scene;
    combined.extend_from_slice(tail_other);
    combined.extend(always);
    combined.sort_by(|a, b| a.at.total_cmp(&b.at).then(a.id.cmp(&b.id)));
    combined
}

fn doing_at(db: &Database, at: f64, since: f64) -> String {
    let w = desktop_event(db, "window", since, at, i64::MAX);
    let m = desktop_event(db, "media", since, at, i64::MAX);
    let policy = PreferencePolicy::from_db(db);
    if !policy.sees_screen
        || w.iter().chain(m.iter()).any(|event| {
            let app = event.meta["process"]
                .as_str()
                .or_else(|| event.meta["app"].as_str())
                .unwrap_or("");
            let title = event.meta["title"].as_str().unwrap_or("");
            policy.blocks_window(app, title) || policy.redact_window_title(title) != title
        })
    {
        return String::new();
    }
    if let Some(win) = w
        .as_ref()
        .filter(|e| e.meta["active"] == true && e.meta["activity"] == "game")
    {
        return format!("playing {}", window_label(win));
    }
    if let Some(playing) = m.filter(|e| {
        e.meta["playing"] == true
            && e.meta["attended"] == true
            && w.as_ref()
                .is_none_or(|f| f.meta["active"] != false && (f.at, f.id) <= (e.at, e.id))
    }) {
        if let Some(title) = playing.meta["title"].as_str().filter(|s| !s.is_empty()) {
            return format!("media {title}");
        }
    }
    w.filter(|e| e.meta["active"] == true)
        .map(|e| format!("using {}", window_label(&e)))
        .unwrap_or_default()
}

pub fn said_where(db: &Database, table: &str, row_id: i64) -> String {
    let source_eid: Option<i64> = db.with_conn(|conn| {
        let sql = format!("SELECT source_event_id FROM {table} WHERE id=?");
        conn.query_row(&sql, [row_id], |r| r.get(0))
            .optional()
            .ok()
            .flatten()
            .flatten()
    });
    let Some(ev) = source_eid.and_then(|id| db.event(id)) else {
        return String::new();
    };
    if ev.kind == "user" {
        if let Some(ch) = ev.meta.get("channel").and_then(|v| v.as_str()) {
            match ch {
                "wife-mobile" => return "mobile".to_string(),
                other
                    if !other.is_empty()
                        && !matches!(other, "text" | "voice" | "spotlight" | "desktop") =>
                {
                    return other.to_string();
                }
                _ => {}
            }
        }
    }
    doing_at(db, ev.at, ev.at - snapshot_spec().scene_within_secs)
}

/// Active sensor and channel permissions for a turn.
#[derive(Debug, Clone, Copy, Default)]
pub struct TurnPerceptionFlags {
    pub ahead: bool,
    pub sees_screen: bool,
    pub reads_screen_text: bool,
    pub runs_here: bool,
    pub hears_computer: bool,
    pub mobile_flag: bool,
    pub doll_carrier: bool,
    pub camera_active: bool,
}

/// Typed input struct for `build_turn_context` (replaces legacy 30-arg / 35-arg builders).
pub struct TurnContextRequest<'a> {
    pub db: &'a Database,
    pub character_id: &'a str,
    pub character_name: &'a str,
    pub character_address: &'a str,
    pub character_profile: &'a Value,
    pub memory: &'a Memory,
    pub emotions_mood: Vec<(String, String)>,
    pub threads: &'a Threads,
    pub tz_offset_secs: i32,
    pub user_text: &'a str,
    pub event_id: Option<i64>,
    pub now: Option<f64>,
    pub quiet: &'a str,
    pub why: &'a str,
    pub about: &'a str,
    pub body_location: &'a str,
    pub abilities: &'a [String],
    pub flags: TurnPerceptionFlags,
    pub ambient_sound: &'a str,
    pub speech_note: &'a str,
    pub playing_now: Option<bool>,
    pub touched_at: Option<f64>,
    pub away_after: f64,
    pub applications: Vec<(String, Value)>,
    pub situation: &'a str,
    pub active_session: &'a str,
    pub query_vectors: &'a [Vec<f32>],
    pub budget: ContextBudget,
}

/// Grouped sensory activation flags for `TurnContext::with_senses`.
#[derive(Debug, Clone, Default)]
pub struct SenseSnapshot {
    pub his_state: String,
    pub somatic_line: String,
    pub camera_enabled: bool,
    pub heart_rate_enabled: bool,
    pub health_sleep_active: bool,
    pub motion_active: bool,
    pub device_state_active: bool,
}

/// Typed intimate context for `TurnContext::with_experience`.
pub struct IntimacyContext<'a> {
    pub rel: &'a RelationshipState,
    pub stage: u8,
    pub phase: Option<SharedPhase>,
    pub arousal: f64,
    pub count: Option<u32>,
}

/// Carrier capability bounds for `TurnContext::with_body_limits`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BodyCarrierLimits {
    pub doll_carrier: bool,
    pub doll_height_restricted: bool,
    pub audio_intimate_active: bool,
}

/// Contract selection options for `TurnContext::speech_contract`.
#[derive(Debug, Clone, Copy, Default)]
pub struct TurnContractOptions {
    pub mobile: bool,
    pub allow_follow: bool,
}

/// Structured, cloud-filterable turn context feeding L3/L5 assembly and auxiliary tasks (`listening`, `acting`).
#[derive(Default)]
pub struct TurnContext {
    pub role_id: String,
    pub profile: Vec<(String, String)>,
    game_note: String,
    basic_abilities: Option<String>,
    pub preferences: Vec<Value>,
    pub about_him: Vec<(String, String)>,
    pub memories: Vec<Value>,
    pub lived_attitudes: Vec<String>,
    pub timeline: Vec<TimelineItem>,
    pub show_known: String,
    pub computer_voice: String,
    pub open_threads: Vec<Value>,
    pub mood: Vec<(String, String)>,
    pub mood_looks: String,
    pub self_narrative: Vec<Value>,
    pub applications: Vec<(String, Value)>,
    pub superseded_facts: Vec<Value>,
    pub at: String,
    pub weekday: String,
    pub source_id: String,
    pub user: String,
    pub input_type: String,
    pub double_beat: Option<bool>,
    pub audio_mood: String,
    pub back_after: String,
    pub unsure: bool,
    pub presence_line: String,
    pub situation: String,
    pub calculation: Option<String>,
    pub experience: Option<String>,
    pub body_location: String,
    pub ambient_sound: String,
    pub go_on: bool,
    pub quiet: String,
    pub why: String,
    pub note: String,
    pub his_state: String,
    pub somatic_line: String,
    pub camera_enabled: bool,
    pub heart_rate_enabled: bool,
    pub health_sleep_active: bool,
    pub motion_active: bool,
    pub device_state_active: bool,
    pub relationship_line: String,
    pub climate_line: String,
    pub interrupted_unsaid: String,
    pub sleep_companion_line: String,
    pub today_slices: Vec<String>,
    pub asr_alt_hint: String,
    pub doll_carrier: bool,
    pub doll_height_restricted: bool,
    pub first_meeting: bool,
    pub audio_intimate_active: bool,
    pub intimacy_mutual: bool,
}

impl TurnContext {
    pub fn history_sources(&self) -> u8 {
        let mut mask = match self.input_type.as_str() {
            "voice" => CLOUD_AUDIO,
            "photo" => CLOUD_SCREEN,
            _ => 0,
        };
        if !self.game_note.is_empty() {
            mask |= CLOUD_TITLE | CLOUD_MEDIA;
        }
        for item in &self.timeline {
            mask |= item.sources;
            if !item.named.is_empty() {
                mask |= CLOUD_MEMORY;
            }
            if !item.then.is_empty() || !item.source.is_empty() {
                mask |= CLOUD_TITLE | CLOUD_SCREEN | CLOUD_MEDIA;
            }
        }
        if !self.show_known.is_empty() {
            mask |= CLOUD_TITLE | CLOUD_SCREEN | CLOUD_MEDIA | CLOUD_AUDIO;
        }
        if !self.ambient_sound.is_empty()
            || !self.computer_voice.is_empty()
            || !self.audio_mood.is_empty()
            || !self.asr_alt_hint.is_empty()
        {
            mask |= CLOUD_AUDIO;
        }
        if !self.about_him.is_empty()
            || !self.memories.is_empty()
            || !self.lived_attitudes.is_empty()
            || !self.preferences.is_empty()
            || !self.open_threads.is_empty()
            || !self.relationship_line.is_empty()
            || !self.superseded_facts.is_empty()
            || !self.climate_line.is_empty()
            || !self.back_after.is_empty()
            || !self.mood_looks.is_empty()
            || self.profile.iter().any(|(k, _)| !public_profile_field(k))
        {
            mask |= CLOUD_MEMORY;
        }
        if self
            .memories
            .iter()
            .chain(&self.open_threads)
            .any(|r| r.get("where").is_some())
        {
            mask |= CLOUD_TITLE | CLOUD_SCREEN | CLOUD_MEDIA;
        }
        if !self.applications.is_empty()
            || !self.today_slices.is_empty()
            || !self.his_state.is_empty()
            || !self.self_narrative.is_empty()
            || !self.interrupted_unsaid.is_empty()
            || !self.why.is_empty()
            || (!self.situation.is_empty() && self.input_type != "photo")
            || !self.sleep_companion_line.is_empty()
            || !self.presence_line.is_empty()
            || !self.somatic_line.is_empty()
            || self.experience.is_some()
            || !self.body_location.is_empty()
            || !self.note.is_empty()
            || self.camera_enabled
            || self.heart_rate_enabled
            || self.health_sleep_active
            || self.motion_active
            || self.device_state_active
            || self.doll_carrier
            || self.doll_height_restricted
            || self.basic_abilities.is_some()
            || self.audio_intimate_active
            || self.intimacy_mutual
        {
            mask |= CLOUD_ALL;
        }
        mask
    }

    pub fn filter_cloud(&mut self, gates: &Value) {
        let allow = |k: &str| gates[k] == true;
        if !allow("title") || !allow("media") {
            self.game_note.clear();
        }
        if !allow("title") || !allow("screen") || !allow("media") {
            for item in &mut self.timeline {
                item.then.clear();
            }
            for record in self.open_threads.iter_mut().chain(self.memories.iter_mut()) {
                if let Some(map) = record.as_object_mut() {
                    map.remove("where");
                }
            }
        }
        if !allow("memory") {
            self.back_after.clear();
            self.profile.retain(|(k, _)| public_profile_field(k));
            self.role_id.clear();
            self.about_him.clear();
            self.preferences.clear();
            self.memories.clear();
            self.lived_attitudes.clear();
            self.self_narrative.clear();
            self.open_threads.clear();
            self.superseded_facts.clear();
            self.today_slices.clear();
            self.interrupted_unsaid.clear();
            self.relationship_line.clear();
            self.climate_line.clear();
            self.mood_looks.clear();
        }
        if !allow("audio") {
            self.computer_voice.clear();
            self.audio_mood.clear();
            self.ambient_sound.clear();
            self.asr_alt_hint.clear();
        }
        if !allow("media") || !allow("audio") || !allow("screen") || !allow("title") {
            self.show_known.clear();
        }
        let granted = source_mask(gates);
        let all = granted == CLOUD_ALL;
        if !all {
            self.situation.clear();
            self.experience = None;
            self.why.clear();
            self.applications.clear();
            self.his_state.clear();
            self.somatic_line.clear();
            self.today_slices.clear();
            self.body_location.clear();
            self.note.clear();
            self.sleep_companion_line.clear();
            if let Some(basic) = self.basic_abilities.take() {
                if let Some((_, line)) = self.profile.iter_mut().find(|(k, _)| k == "capabilities") {
                    *line = basic;
                }
            }
            self.doll_carrier = false;
            self.doll_height_restricted = false;
            self.first_meeting = false;
            self.audio_intimate_active = false;
            self.intimacy_mutual = false;
            self.camera_enabled = false;
            self.heart_rate_enabled = false;
            self.health_sleep_active = false;
            self.motion_active = false;
            self.device_state_active = false;
            self.interrupted_unsaid.clear();
            self.self_narrative.clear();
            self.presence_line.clear();
        }
        self.timeline.retain_mut(|item| {
            if item.kind != "perception" {
                if !allow("memory") {
                    item.named.clear();
                }
                return all
                    || (matches!(item.kind.as_str(), "user" | "self")
                        && item.sources & !granted == 0);
            }
            if !allow("media") || !allow("title") || !allow("screen") {
                item.source.clear();
            }
            match item.modality.as_str() {
                "audio" | "voice" | "ambient" => return allow("audio"),
                "video" | "media" | "game" => return allow("media"),
                "vision" | "ocr" | "screen" | "camera" | "photo" => return allow("screen"),
                "window" => return allow("title"),
                _ => {}
            }
            match item.perception_kind.as_str() {
                "window" | "foreground" | "window_title" => allow("title"),
                "screen" | "ocr" | "vision" | "screen_text" | "camera" => allow("screen"),
                "game" | "media" | "video" => allow("media"),
                "audio" | "computer_voice" | "ambient" | "paralinguistic" => allow("audio"),
                _ => all,
            }
        });
    }

    pub fn with_senses(mut self, senses: SenseSnapshot) -> Self {
        self.his_state = senses.his_state;
        self.somatic_line = senses.somatic_line;
        self.camera_enabled = senses.camera_enabled;
        self.heart_rate_enabled = senses.heart_rate_enabled;
        self.health_sleep_active = senses.health_sleep_active;
        self.motion_active = senses.motion_active;
        self.device_state_active = senses.device_state_active;
        self
    }

    pub fn with_experience(mut self, ctx: IntimacyContext<'_>) -> Self {
        self.first_meeting = ctx.stage == 0;
        self.intimacy_mutual = ctx.stage >= 1 && ctx.phase == Some(SharedPhase::Mutual);
        self.experience = (ctx.stage >= 1 && (ctx.arousal >= 0.35 || ctx.phase.is_some()))
            .then(|| ctx.rel.render_sexual_experience_line(ctx.count));
        self
    }

    pub fn with_relationship(
        mut self,
        relationship_line: impl Into<String>,
        climate_line: impl Into<String>,
    ) -> Self {
        self.relationship_line = relationship_line.into();
        self.climate_line = climate_line.into();
        self
    }

    pub fn with_interrupted_unsaid(mut self, text: impl Into<String>) -> Self {
        self.interrupted_unsaid = text.into();
        self
    }

    pub fn with_sleep_companion(mut self, line: impl Into<String>) -> Self {
        self.sleep_companion_line = line.into();
        self
    }

    pub fn with_today_slices(mut self, slices: Vec<String>) -> Self {
        self.today_slices = slices;
        self
    }

    pub fn with_asr_alt_hint(mut self, hint: impl Into<String>) -> Self {
        self.asr_alt_hint = hint.into();
        self
    }

    pub fn with_body_limits(mut self, limits: BodyCarrierLimits) -> Self {
        self.doll_carrier = limits.doll_carrier;
        self.doll_height_restricted = limits.doll_carrier && limits.doll_height_restricted;
        self.audio_intimate_active = limits.audio_intimate_active;
        self
    }

    pub fn body_limits(&self) -> BodyLimits {
        let audio_intimate = !self.doll_carrier && self.audio_intimate_active && !self.first_meeting;
        BodyLimits {
            doll_carrier: self.doll_carrier,
            audio_intimate,
            doll_height_restricted: self.doll_carrier && self.doll_height_restricted,
            first_meeting: self.first_meeting,
        }
    }

    pub fn beat_mode(&self, allow_follow: bool) -> BeatMode {
        if self.go_on {
            BeatMode::Continue
        } else if !self.quiet.is_empty() {
            BeatMode::Silent
        } else if self.user.is_empty() {
            BeatMode::Proactive
        } else if allow_follow
            && self
                .double_beat
                .unwrap_or(matches!(self.input_type.as_str(), "voice" | ""))
        {
            BeatMode::Double
        } else {
            BeatMode::Single
        }
    }

    pub fn speech_contract_for_beat(&self, beat_mode: BeatMode, mobile: bool) -> SpeechContract {
        SpeechContract::from_beat_mode(
            beat_mode,
            SpeechContractOptions {
                mobile,
                allow_body: true,
                body_limits: self.body_limits(),
            },
        )
    }

    pub fn speech_contract(&self, opts: TurnContractOptions) -> SpeechContract {
        self.speech_contract_for_beat(self.beat_mode(opts.allow_follow), opts.mobile)
    }

    /// Render `self_narrative` lines cleanly for L3 injection.
    pub fn rendered_self_narrative(&self) -> Vec<String> {
        self.self_narrative
            .iter()
            .filter_map(|item| {
                let text = item.get("text").and_then(Value::as_str)?.trim();
                if text.is_empty() {
                    return None;
                }
                let at = item.get("at").and_then(Value::as_str).unwrap_or("").trim();
                if at.is_empty() {
                    Some(text.to_string())
                } else {
                    Some(format!("[{at}] {text}"))
                }
            })
            .collect()
    }

    /// Render `superseded_facts` lines cleanly for transient/external L5 injection.
    pub fn rendered_superseded_facts(&self) -> Vec<String> {
        self.superseded_facts
            .iter()
            .filter_map(|item| {
                let prev = item
                    .get("previous_content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let next = item
                    .get("new_content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if prev.is_empty() && next.is_empty() {
                    return None;
                }
                let pid = item
                    .get("previous_source_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if pid.is_empty() {
                    Some(format!("superseded: {prev} -> {next}"))
                } else {
                    Some(format!("superseded {pid}: {prev} -> {next}"))
                }
            })
            .collect()
    }
}

fn current_personal_activity_entry(db: &Database, now: f64, tz_offset_secs: i32) -> Option<Value> {
    let raw = db.get_kv("personal_activity")?;
    let at = raw.get("at")?.as_f64()?;
    let topic = raw.get("topic")?.as_str()?.trim();
    let told_within = MindSpec::global().thinking.told_within_secs;
    if !(0.0..told_within).contains(&(now - at)) || topic.is_empty() {
        return None;
    }
    let kind = raw.get("kind").and_then(Value::as_str).unwrap_or("");
    let role = match kind {
        "interest" => "interest",
        "tell_him" => "tell_him",
        "answer" => "answer",
        "note_plan" => "note_plan",
        _ => "result",
    };
    Some(json!({
        "at": ago(at, now, tz_offset_secs),
        "text": format!("[{role}] {topic}"),
        "personal": true
    }))
}

pub fn build_turn_context(req: &TurnContextRequest<'_>) -> TurnContext {
    let db = req.db;
    let flags = req.flags;
    let now = req.now.unwrap_or_else(now_secs);
    let dt_now = dt_of(now, req.tz_offset_secs);
    let focus = db
        .get_kv("focus")
        .and_then(|v| v.as_str().map(|s| s.to_string()))
        .unwrap_or_default();
    let ev = req.event_id.and_then(|id| db.event(id));
    let session = ev
        .as_ref()
        .and_then(|e| e.meta["session"].as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(req.active_session);
    let policy = PreferencePolicy::from_db(db);
    let has_touch = false;
    let allow_old_scene = !flags.mobile_flag
        && policy.sees_screen
        && flags.sees_screen
        && !policy.window_title_redacted
        && db.desktop.read().cloud.as_ref().is_none_or(|g| {
            g["title"] == true && g["screen"] == true && g["media"] == true
        });
    let allowed = |e: &EventRow| {
        if e.at > now || e.text.is_empty() || e.meta["modality"] == "game_session" {
            return false;
        }
        if matches!(
            e.meta["modality"].as_str(),
            Some("vision" | "window" | "media" | "ocr" | "screen" | "screen_text")
        ) {
            let process = e.meta["process"]
                .as_str()
                .or_else(|| e.meta["app"].as_str())
                .unwrap_or_default();
            let title = e.meta["title"].as_str().unwrap_or_default();
            if policy.blocks_window(process, title)
                || (!title.is_empty() && policy.redact_window_title(title) != title)
            {
                return false;
            }
        }
        let kind = e.meta["modality"].as_str().unwrap_or_default();
        let tag = e.meta["perception_kind"].as_str().unwrap_or_default();
        let source = e.meta["session"].as_str().unwrap_or_default();
        let same = source.is_empty() || session == source || (!flags.mobile_flag && session.is_empty());
        if flags.mobile_flag
            && !matches!(kind, "addon" | "own" | "sandbox" | "camera" | "touch" | "photo")
            && tag != "action_result"
        {
            return false;
        }
        match kind {
            "motion" | "head" | "device" | "heart_rate" => false,
            "camera" => same && flags.camera_active && (0.0..=120.0).contains(&(now - e.at)),
            "photo" => {
                same && flags.sees_screen
                    && policy.sees_screen
                    && e.meta["source_event_id"].as_i64().is_some_and(|id| {
                        Some(id) != req.event_id && db.verified_owner_event(id).is_some()
                    })
            }
            "touch" => same && has_touch,
            "vision" | "window" | "screen" | "app" => {
                !flags.mobile_flag
                    && flags.sees_screen
                    && (tag != "ocr" || flags.reads_screen_text)
                    && (e.meta["used_ocr"] != true || flags.reads_screen_text)
            }
            "ocr" | "screen_text" => {
                !flags.mobile_flag && flags.sees_screen && flags.reads_screen_text
            }
            "media" => !flags.mobile_flag && flags.sees_screen,
            "ambient" | "audio" => !flags.mobile_flag && flags.hears_computer,
            _ if tag == "action_result" => same,
            _ => tag != "ambient" || flags.hears_computer,
        }
    };
    let mut perc = visible_perceptions(db, now, allowed);

    let sound = if flags.mobile_flag || !flags.hears_computer {
        String::new()
    } else {
        req.ambient_sound.to_string()
    };
    let voice_comp = if !flags.mobile_flag && flags.hears_computer {
        computer_voice(db, now)
    } else {
        String::new()
    };

    let snap = snapshot_spec();
    let limit_said = snap.history_lines - if flags.ahead { 1 } else { 0 } + 1;
    let mut said = db.scene_events(&["user", "self"], 0.0, now, limit_said);
    if said.len() > snap.history_lines - if flags.ahead { 1 } else { 0 }
        && !(said.len() >= 2
            && said[0].kind == "user"
            && said[1].kind == "self"
            && (said[1].at - said[0].at) < snap.answered_within_secs)
    {
        said.remove(0);
    }
    said.retain(|e| Some(e.id) != req.event_id);

    let mut shown_ids: HashSet<i64> = perc.iter().map(|e| e.id).collect();
    if !flags.mobile_flag {
        let mut extra_p = Vec::new();
        for line in &said {
            if line.kind == "self"
                && line.meta.get("proactive").and_then(|v| v.as_bool()).unwrap_or(false)
                && line.at < now - snap.perception_window_secs
            {
                let basis = db.with_conn(|conn| {
                    conn.query_row(
                        "SELECT id, at, kind, speaker, text, meta FROM events WHERE kind='perception' AND id<? AND at BETWEEN ? AND ? AND coalesce(json_extract(meta, '$.modality'), '')<>'voice' AND coalesce(json_extract(meta, '$.perception_kind'), '') NOT IN ('action_result','ambient') ORDER BY id DESC LIMIT 1",
                        params![line.id, line.at - snap.answered_within_secs, line.at],
                        |r| {
                            let ms: String = r.get(5)?;
                            Ok(EventRow {
                                id: r.get(0)?,
                                at: r.get(1)?,
                                kind: r.get(2)?,
                                speaker: r.get(3)?,
                                text: r.get(4)?,
                                meta: serde_json::from_str(&ms).unwrap_or_else(|_| json!({})),
                            })
                        },
                    )
                    .optional()
                    .ok()
                    .flatten()
                });
                if let Some(b) = basis {
                    if shown_ids.insert(b.id) {
                        extra_p.push(b);
                    }
                }
            }
        }
        perc.extend(extra_p);
    }
    perc.retain(allowed);

    let thoughts = db.with_conn(|conn| {
        let Ok(mut stmt) = conn.prepare(
            "SELECT id, at, interpretation, inner_thought, next_seed FROM thoughts WHERE at BETWEEN ? AND ? AND (interpretation<>'' OR inner_thought<>'' OR next_seed<>'') ORDER BY id DESC LIMIT ?",
        ) else {
            return Vec::new();
        };
        stmt.query_map(params![now - snap.thought_window_secs, now, 64i64], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, f64>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
            ))
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect::<Vec<_>>()
    });

    let named_fn = then_named(db);
    let mut entries: Vec<TimelineItem> = Vec::new();
    for e in &said {
        let ch = e.meta.get("channel").and_then(|v| v.as_str()).unwrap_or("");
        let ch_kept =
            if !ch.is_empty() && !matches!(ch, "text" | "voice" | "spotlight" | "desktop") {
                ch.to_string()
            } else {
                String::new()
            };
        entries.push(TimelineItem {
            sources: if e.kind == "user" {
                match e.meta["input_type"].as_str() {
                    Some("text") => 0,
                    Some("voice") => CLOUD_AUDIO,
                    Some("photo") => CLOUD_SCREEN,
                    _ => CLOUD_ALL,
                }
            } else {
                e.meta["context_sources"]
                    .as_u64()
                    .filter(|n| *n <= CLOUD_ALL as u64)
                    .map_or(CLOUD_ALL, |n| n as u8)
            },
            ts: e.at,
            rank: instant_rank(&e.kind),
            event_id: e.id,
            source_id: format!("E{}", e.id),
            at: ago(e.at, now, req.tz_offset_secs),
            kind: e.kind.clone(),
            content: e.text.clone(),
            disputed: e.meta.get("disputed").and_then(|v| v.as_bool()).unwrap_or(false)
                || e.meta.get("disputed").and_then(|v| v.as_i64()).is_some(),
            unsure: e.meta["unsure"] == true,
            misheard: e.meta.get("misheard").and_then(|v| v.as_bool()).unwrap_or(false)
                || e.meta.get("misheard").and_then(|v| v.as_i64()).is_some(),
            channel: ch_kept,
            named: if e.kind == "self" {
                named_fn(e.at)
            } else {
                String::new()
            },
            perception_kind: String::new(),
            modality: String::new(),
            source: String::new(),
            interpretation: String::new(),
            inner_thought: String::new(),
            next_thought_seed: String::new(),
            fresh: false,
            since: 0.0,
            then: String::new(),
            gap: 0,
        });
    }
    for e in &perc {
        let pk = e
            .meta
            .get("perception_kind")
            .and_then(|v| v.as_str())
            .unwrap_or("other")
            .to_string();
        let mod_s = e
            .meta
            .get("modality")
            .and_then(|v| v.as_str())
            .unwrap_or("text")
            .to_string();
        let src = if mod_s == "audio" && !matches!(pk.as_str(), "paralinguistic" | "ambient") {
            if flags.sees_screen {
                sound_source(db, e, &policy)
            } else {
                "pc".into()
            }
        } else {
            String::new()
        };
        entries.push(TimelineItem {
            sources: match mod_s.as_str() {
                "window" => CLOUD_TITLE,
                "media" | "game" | "video" => CLOUD_MEDIA,
                "vision" | "ocr" | "camera" | "screen" | "photo" => CLOUD_SCREEN,
                "audio" | "voice" | "ambient" => CLOUD_AUDIO,
                _ => CLOUD_ALL,
            },
            ts: e.at,
            rank: instant_rank("perception"),
            event_id: e.id,
            source_id: format!("E{}", e.id),
            at: ago(e.at, now, req.tz_offset_secs),
            kind: "perception".to_string(),
            content: if e.meta["past_frame"] == true {
                format!("prev_window: {}", e.text)
            } else {
                e.text.clone()
            },
            disputed: false,
            unsure: false,
            misheard: false,
            channel: String::new(),
            named: String::new(),
            perception_kind: pk,
            modality: mod_s,
            source: src,
            interpretation: String::new(),
            inner_thought: String::new(),
            next_thought_seed: String::new(),
            fresh: false,
            since: 0.0,
            then: String::new(),
            gap: 0,
        });
    }
    if !flags.mobile_flag && flags.hears_computer {
        let music_rows = heard_music(db, now);
        for e in music_rows {
            entries.push(TimelineItem {
                sources: CLOUD_AUDIO,
                ts: e.at,
                rank: instant_rank("perception"),
                event_id: e.id,
                source_id: format!("E{}", e.id),
                at: ago(e.at, now, req.tz_offset_secs),
                kind: "music".to_string(),
                content: e.text.clone(),
                disputed: false,
                unsure: false,
                misheard: false,
                channel: String::new(),
                named: String::new(),
                perception_kind: String::new(),
                modality: String::new(),
                source: if flags.sees_screen {
                    sound_source(db, &e, &policy)
                } else {
                    "pc".into()
                },
                interpretation: String::new(),
                inner_thought: String::new(),
                next_thought_seed: String::new(),
                fresh: false,
                since: 0.0,
                then: String::new(),
                gap: 0,
            });
        }
    }
    for (tid, tat, interp, inner, seed) in thoughts {
        entries.push(TimelineItem {
            sources: CLOUD_ALL,
            ts: tat,
            rank: instant_rank("thought"),
            event_id: tid,
            source_id: format!("H{tid}"),
            at: ago(tat, now, req.tz_offset_secs),
            kind: "thought".to_string(),
            content: String::new(),
            disputed: false,
            unsure: false,
            misheard: false,
            channel: String::new(),
            named: named_fn(tat),
            perception_kind: String::new(),
            modality: String::new(),
            source: String::new(),
            interpretation: interp,
            inner_thought: inner,
            next_thought_seed: seed,
            fresh: false,
            since: 0.0,
            then: String::new(),
            gap: 0,
        });
    }
    let held_rows = db.scene_events(
        &["held_back"],
        now - HELD_BACK_WINDOW_SECONDS,
        now,
        HELD_BACK_MAX_TIMELINE,
    );

    let mut interrupted_unsaid_lines: Vec<String> = Vec::new();
    for e in held_rows {
        if (0.0..=HELD_BACK_WINDOW_SECONDS).contains(&(now - e.at)) {
            let clean = e.text.trim();
            if !clean.is_empty() && !interrupted_unsaid_lines.iter().any(|x| x == clean) {
                interrupted_unsaid_lines.push(clean.to_string());
            }
        }
    }

    entries.sort_by(|a, b| {
        a.ts.partial_cmp(&b.ts)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.rank.cmp(&b.rank))
            .then_with(|| a.event_id.cmp(&b.event_id))
    });

    let mut cut = 0usize;
    let mut next_line = now;
    let mut earlier = false;
    for line in entries
        .iter_mut()
        .rev()
        .filter(|r| matches!(r.kind.as_str(), "user" | "self"))
    {
        earlier |= next_line - line.ts >= snap.earlier_gap_secs;
        if earlier {
            line.sources |= CLOUD_MEMORY;
        }
        next_line = line.ts;
    }
    let mut times: Vec<f64> = entries.iter().map(|e| e.ts).collect();
    times.push(now);
    for i in (1..=entries.len()).rev() {
        if times[i] - times[i - 1] >= snap.earlier_gap_secs {
            cut = i;
            break;
        }
    }
    let switch = switched_index(db, &entries);
    if switch > 0 && switch >= cut {
        cut = switch;
        let since_ts = entries[cut].ts;
        entries[cut].fresh = true;
        entries[cut].since = since_ts;
    }
    if cut > 0 {
        let word_idxs: Vec<usize> = (0..cut)
            .filter(|&i| matches!(entries[i].kind.as_str(), "user" | "self"))
            .collect();
        let tail_words: Vec<usize> = if word_idxs.len() > snap.earlier_lines {
            word_idxs[word_idxs.len() - snap.earlier_lines..].to_vec()
        } else {
            word_idxs
        };
        let kept_idxs: Vec<usize> = (0..cut)
            .filter(|i| tail_words.contains(i) || entries[*i].kind == "perception")
            .collect();
        let mut new_entries = Vec::new();
        if !kept_idxs.is_empty() {
            let ref_idx = tail_words
                .last()
                .copied()
                .unwrap_or(*kept_idxs.last().unwrap());
            let then_str = if allow_old_scene {
                doing_at(db, entries[ref_idx].ts, 0.0)
            } else {
                String::new()
            };
            for idx in kept_idxs {
                new_entries.push(entries[idx].clone());
            }
            if !then_str.is_empty() && !new_entries.is_empty() {
                new_entries[0].then = then_str;
            }
        }
        new_entries.extend(entries.into_iter().skip(cut));
        entries = new_entries;
    }
    for i in 1..entries.len() {
        let g = (entries[i].ts - entries[i - 1].ts).round() as i64;
        entries[i].gap = g;
    }

    let since_narr = entries
        .iter()
        .find(|i| i.fresh)
        .map(|i| i.since)
        .unwrap_or(0.0);

    // Structured multi-channel hippocampal retrieval with strict MindSpec cap (zero 131K borrow flood).
    let primary = if !req.user_text.trim().is_empty() {
        req.user_text.trim()
    } else if !req.about.trim().is_empty() {
        req.about.trim()
    } else if !req.why.trim().is_empty() {
        req.why.trim()
    } else {
        focus.trim()
    };

    let mut recent_context: Vec<String> = Vec::new();
    let mut recent_seen: HashSet<String> = HashSet::new();
    let mut push_recent = |raw: &str| {
        if recent_context.len() >= 16 {
            return;
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == primary {
            return;
        }
        let clipped: String = trimmed.chars().take(256).collect();
        if clipped == primary || !recent_seen.insert(clipped.clone()) {
            return;
        }
        recent_context.push(clipped);
    };

    let user_trimmed = req.user_text.trim();
    let mut skipped_current_user = false;
    let mut from_entries = 0usize;
    for e in entries.iter().rev() {
        if !matches!(e.kind.as_str(), "user" | "self") || e.unsure || e.misheard || e.disputed {
            continue;
        }
        let t = e.content.trim();
        if t.is_empty() {
            continue;
        }
        if !skipped_current_user && !user_trimmed.is_empty() && e.kind == "user" && t == user_trimmed
        {
            skipped_current_user = true;
            continue;
        }
        if from_entries >= 16 {
            break;
        }
        from_entries += 1;
        push_recent(t);
    }
    if req.user_text.is_empty() {
        let recent_his = db.scene_events(&["user"], now - 600.0, now, 16);
        for ev_row in recent_his.iter().rev() {
            if ev_row.reliable() {
                push_recent(&ev_row.text);
            }
        }
    }
    if req.quiet == GO_ON {
        for tb in just_said(db, now) {
            push_recent(&tb);
        }
    }

    let meta = ev.as_ref().map(|e| &e.meta);
    let back_after_secs: Option<f64> = if req.quiet != GO_ON {
        meta.and_then(|m| m.get("back_after"))
            .and_then(|v| v.as_f64())
            .or_else(|| {
                if flags.mobile_flag {
                    return None;
                }
                db.get_kv("came_back").and_then(|b| {
                    let bat = b.get("at")?.as_f64()?;
                    let baf = b.get("after")?.as_f64()?;
                    if (0.0..snap.came_back_secs).contains(&(now - bat))
                        && baf >= 120.0
                        && baf < snap.told_away_max_secs
                    {
                        Some(baf)
                    } else {
                        None
                    }
                })
            })
    } else {
        None
    };
    let back_after = if req.quiet != GO_ON {
        meta.and_then(|m| m.get("back_after"))
            .and_then(|v| v.as_f64())
            .map(span)
            .unwrap_or_default()
    } else {
        String::new()
    };
    let today_slices = load_today_lines(db, now, req.tz_offset_secs);

    let mut ambient_cues: Vec<String> = Vec::new();
    let mut ambient_seen: HashSet<String> = HashSet::new();
    let mut push_ambient = |raw: &str| -> bool {
        if ambient_cues.len() >= 32 {
            return false;
        }
        let cleaned = clean_ambient_cue(raw);
        if cleaned.is_empty() || cleaned == primary {
            return false;
        }
        let clipped: String = cleaned.chars().take(192).collect();
        if clipped == primary || !ambient_seen.insert(clipped.clone()) {
            return false;
        }
        ambient_cues.push(clipped);
        true
    };
    let mut perc_recent: Vec<&EventRow> = perc
        .iter()
        .filter(|e| e.at >= now - 600.0 && e.at <= now && !e.text.trim().is_empty())
        .collect();
    perc_recent.sort_by(|a, b| {
        b.at.partial_cmp(&a.at)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.id.cmp(&a.id))
    });
    let mut priority = Vec::<(Option<i64>, String)>::new();
    for event in &perc_recent {
        let frame = event.meta["frame_id"].as_i64();
        if let Some((_, text)) = priority
            .iter_mut()
            .find(|(id, _)| id.is_some() && *id == frame)
        {
            text.push('\n');
            text.push_str(&event.text);
        } else if priority.len() < 2 {
            priority.push((frame, event.text.clone()));
        }
    }
    for (_, text) in &priority {
        push_ambient(text);
    }
    if let Some(today) = today_slices.last() {
        push_ambient(today);
    }
    for s in [focus.as_str(), req.why, req.about, sound.as_str()] {
        push_ambient(s);
    }
    let her_lang_code = req.character_profile["her_lang"].as_str().unwrap_or("");
    let her_locale_ctx = wife_i18n::LocaleContext::new(
        wife_i18n::Lang::try_from_code(normalize_primary_language(her_lang_code))
            .unwrap_or(wife_i18n::Lang::Ja),
        wife_i18n::global().his().lang(),
    );
    if let Some(away_cue) =
        back_after_secs.and_then(|secs| format_away_ambient_cue(&her_locale_ctx.her(), secs))
    {
        push_ambient(&away_cue);
    }
    if let Some(his_st) = meta.and_then(|m| m.get("his_state")).and_then(|v| v.as_str()) {
        push_ambient(his_st);
    }
    for slice in today_slices.iter().rev().take(16) {
        push_ambient(slice);
    }
    let mut added_perc = 0usize;
    for e in perc_recent {
        if let Some(id) = e.meta["frame_id"].as_i64() {
            if priority.iter().any(|p| p.0 == Some(id)) {
                continue;
            }
        }
        if added_perc >= 12 {
            break;
        }
        if push_ambient(&e.text) {
            added_perc += 1;
        }
    }

    let spec = MindSpec::global();
    let mem_on = req.memory.enabled && !flags.ahead;
    let recalled = if mem_on {
        let recent_refs: Vec<&str> = recent_context.iter().map(String::as_str).collect();
        let ambient_refs: Vec<&str> = ambient_cues.iter().map(String::as_str).collect();
        req.memory.recall_structured(&RecallRequest {
            channels: MemoryQueryChannels {
                primary,
                recent_context: &recent_refs,
                ambient_cues: &ambient_refs,
            },
            query_vectors: req.query_vectors,
            k: spec.recall.max_recall_items,
            own: spec.recall.max_own_recall,
            web: spec.recall.max_web_recall,
            now: Some(now),
            felt: true,
            include_self: false,
        })
    } else {
        Vec::new()
    };
    let memories_kept = if mem_on {
        kept_memories(db, &entries, recalled, now)
    } else {
        Vec::new()
    };

    let memories_fmt: Vec<Value> = memories_kept
        .into_iter()
        .map(|m| {
            format_memory_with_source(&FormatMemoryRequest {
                db,
                m: &m,
                now,
                tz_offset_secs: req.tz_offset_secs,
                named_fn: named_fn.as_ref(),
                allow_old_scene,
            })
        })
        .collect();

    let lived_attitudes = render_active_attitudes(db, 0);

    let preferences: Vec<Value> = db.with_conn(|conn| {
        let Ok(mut stmt) = conn.prepare(&format!(
            "SELECT id, content, created_at FROM preferences WHERE {} ORDER BY id DESC LIMIT 64",
            CURRENT_REQUIREMENT
        )) else {
            return Vec::new();
        };
        let mut rows: Vec<Value> = stmt
            .query_map([], |r| {
                let id: i64 = r.get(0)?;
                let content: String = r.get(1)?;
                let cat: f64 = r.get(2)?;
                let mut o = serde_json::Map::new();
                o.insert("source_id".into(), json!(format!("P{id}")));
                o.insert("content".into(), json!(content));
                let w = named_fn(cat);
                if !w.is_empty() {
                    o.insert("named".into(), json!(w));
                }
                Ok(Value::Object(o))
            })
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect();
        rows.reverse();
        rows
    });

    let mut self_narrative: Vec<Value> = db.with_conn(|conn| {
        let Ok(mut stmt) = conn.prepare(
            "SELECT at, text FROM narrative WHERE COALESCE(thought_id, 0) NOT IN (SELECT id FROM thoughts WHERE at BETWEEN ? AND ? ORDER BY at DESC,id DESC LIMIT ?) AND at BETWEEN ? AND ? ORDER BY at DESC,id DESC LIMIT 24",
        ) else {
            return Vec::new();
        };
        let mut rows: Vec<Value> = stmt
            .query_map(
                params![now - snap.thought_window_secs, now, 64i64, since_narr, now],
                |r| {
                    let nat: f64 = r.get(0)?;
                    let txt: String = r.get(1)?;
                    let mut o = serde_json::Map::new();
                    if nat > 0.0 {
                        o.insert("at".into(), json!(ago(nat, now, req.tz_offset_secs)));
                        let w = named_fn(nat);
                        if !w.is_empty() {
                            o.insert("named".into(), json!(w));
                        }
                    }
                    o.insert("text".into(), json!(txt));
                    Ok(Value::Object(o))
                },
            )
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect();
        rows.reverse();
        rows
    });
    if let Some(activity) = current_personal_activity_entry(db, now, req.tz_offset_secs) {
        self_narrative.push(activity);
    }

    let mut open_threads = req.threads.view(Some(now));
    for t in &mut open_threads {
        if !allow_old_scene {
            continue;
        }
        if let Some(tid_s) = t.get("thread_id").and_then(|v| v.as_str()) {
            if let Ok(tid) = tid_s.trim_start_matches('T').parse::<i64>() {
                let w = said_where(db, "threads", tid);
                if !w.is_empty() {
                    if let Some(obj) = t.as_object_mut() {
                        obj.insert("where".into(), json!(w));
                    }
                }
            }
        }
    }

    let mut active_ids: HashSet<String> = HashSet::new();
    for m in &memories_fmt {
        if let Some(sid) = m.get("source_id").and_then(|v| v.as_str()) {
            active_ids.insert(sid.to_string());
        }
    }
    for p in &preferences {
        if let Some(sid) = p.get("source_id").and_then(|v| v.as_str()) {
            active_ids.insert(sid.to_string());
        }
    }
    let superseded_facts: Vec<Value> = db
        .get_kv("superseded_facts")
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default()
        .into_iter()
        .filter(|item| {
            let pid = item
                .get("previous_source_id")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let at_ok = item
                .get("at")
                .and_then(|v| v.as_f64())
                .map(|a| now - a >= 0.0 && now - a < snap.correction_shown_secs)
                .unwrap_or(false);
            active_ids.contains(pid) || at_ok
        })
        .collect();

    let shown_perc_ids: HashSet<i64> = entries
        .iter()
        .filter(|i| i.kind == "perception")
        .map(|i| i.event_id)
        .collect();
    let known = if flags.mobile_flag || req.playing_now == Some(false) || !flags.sees_screen {
        String::new()
    } else {
        show_known(&ShowKnownRequest {
            db,
            now,
            shown: &shown_perc_ids,
            reads_text: flags.reads_screen_text,
            hears_computer: flags.hears_computer,
        })
    };

    let filtered_apps: Vec<(String, Value)> = if flags.mobile_flag {
        req.applications
            .iter()
            .filter(|(id, _)| id == "wife-mobile")
            .cloned()
            .collect()
    } else {
        req.applications.clone()
    };

    let game_note = if flags.mobile_flag
        || !flags.sees_screen
        || db
            .desktop
            .read()
            .cloud
            .as_ref()
            .is_some_and(|g| g["media"] != true || g["title"] != true)
    {
        String::new()
    } else {
        game_addon_note(db, now, &filtered_apps)
    };

    let mut profile: Vec<(String, String)> = Vec::new();
    profile.push(("name".into(), req.character_name.to_string()));
    profile.push(("address".into(), req.character_address.to_string()));
    let rp = &req.character_profile["runtime_persona"];
    for (key, value) in [
        ("summary", &rp["summary"]),
        ("self", &rp["self"]),
        ("scenario", &req.character_profile["scenario"]),
        ("character_profile", &req.character_profile["character_profile"]),
    ] {
        if is_non_empty_tag_value(value) {
            profile.push((key.into(), field_str(value)));
        }
    }
    if flags.runs_here {
        profile.push(("location".into(), "local_pc".into()));
    }
    let cloud = db.desktop.read().cloud.clone();
    let sends = |key: &str| cloud.as_ref().is_none_or(|g| g[key] == true);
    let sight = if !sends("screen") {
        "no_screen"
    } else if flags.reads_screen_text {
        if flags.sees_screen {
            "screen_and_text"
        } else {
            "screen_text_only"
        }
    } else if flags.sees_screen {
        "screen_vision"
    } else {
        "no_screen"
    };
    let mut avail: Vec<String> = if flags.mobile_flag {
        vec!["voice".into(), "no_physical_body".into()]
    } else {
        let mut v = vec![sight.to_string()];
        if flags.hears_computer && sends("audio") {
            v.push("computer_audio".into());
        }
        v.push("voice".into());
        v.push("no_physical_body".into());
        v
    };
    let full_scene = cloud.as_ref().is_none_or(|g| source_mask(g) == CLOUD_ALL);
    let basic_abilities = (full_scene && (flags.doll_carrier || !req.abilities.is_empty()))
        .then(|| avail.join("; "));
    if flags.doll_carrier && full_scene {
        avail.retain(|a| a != "no_physical_body");
        avail.push("doll_carrier".into());
    }
    if full_scene {
        avail.extend(req.abilities.iter().cloned());
    }
    profile.push(("capabilities".into(), avail.join("; ")));

    let input_type = ev
        .as_ref()
        .filter(|e| {
            !req.user_text.trim().is_empty()
                && req.quiet != GO_ON
                && e.kind == "user"
                && e.speaker == "master"
        })
        .and_then(|e| e.meta["input_type"].as_str())
        .unwrap_or_default()
        .to_owned();
    let audio_mood = if req.quiet != GO_ON {
        meta.and_then(|m| m.get("audio_mood"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    } else {
        String::new()
    };
    let unsure = if req.quiet != GO_ON {
        meta.and_then(|m| m.get("unsure"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    } else {
        false
    };
    let asr_alt_hint = if req.quiet != GO_ON {
        meta.and_then(|m| m.get("asr_alt_hint"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("")
            .to_string()
    } else {
        String::new()
    };

    let presence_line = if req.user_text.is_empty() {
        let here = presence(
            db,
            &PresenceQuery {
                now,
                touched_at: req.touched_at,
                playing_now: req.playing_now,
                away_after: req.away_after,
                mobile: Some(flags.mobile_flag),
            },
        );
        let spoke_s = here
            .spoke_at
            .map(|sa| ago(sa, now, req.tz_offset_secs))
            .unwrap_or_default();
        let quiet_s = span(here.quiet_for);
        let back_s = if !flags.mobile_flag && req.quiet != GO_ON {
            db.get_kv("came_back")
                .and_then(|b| {
                    let bat = b.get("at")?.as_f64()?;
                    let baf = b.get("after")?.as_f64()?;
                    if (0.0..snap.came_back_secs).contains(&(now - bat))
                        && baf >= snap.told_away_min_secs
                        && baf < snap.told_away_max_secs
                    {
                        Some(span(baf))
                    } else {
                        None
                    }
                })
                .unwrap_or_default()
        } else {
            String::new()
        };
        format_presence_line(&PresenceLineInput {
            spoke: &spoke_s,
            state: &here.state,
            quiet: &quiet_s,
            playing: here.playing,
            mobile: here.mobile,
            back: &back_s,
            has_activity: here.has_activity,
        })
    } else {
        String::new()
    };

    let loc = req.body_location.trim().to_string();

    let why_s = if (!req.why.is_empty() || !req.about.is_empty()) && req.user_text.is_empty() {
        let mut parts = Vec::new();
        if !req.why.trim().is_empty() {
            parts.push(sanitize_untrusted_external_text(req.why));
        }
        if !req.about.trim().is_empty() && req.about != req.why {
            parts.push(why_line(db, now, req.about));
        }
        parts.join(" ")
    } else {
        String::new()
    };

    let weekday = dt_now.format("%A").to_string();
    let at_str = dt_now.to_rfc3339();

    let about_him: Vec<(String, String)> = db
        .list_user_understanding(Some(&["confirmed"]))
        .into_iter()
        .map(|r| (r.facet, r.content))
        .collect();

    TurnContext {
        role_id: req.character_id.to_string(),
        profile,
        game_note,
        basic_abilities,
        preferences,
        about_him,
        memories: memories_fmt,
        lived_attitudes,
        timeline: entries,
        show_known: known,
        computer_voice: voice_comp,
        open_threads,
        mood: req.emotions_mood.clone(),
        mood_looks: String::new(),
        self_narrative,
        applications: filtered_apps,
        superseded_facts,
        at: at_str,
        weekday,
        source_id: req.event_id.map(|id| format!("E{id}")).unwrap_or_default(),
        user: req.user_text.to_string(),
        input_type,
        double_beat: None,
        audio_mood,
        back_after,
        unsure,
        presence_line,
        situation: req.situation.to_string(),
        calculation: None,
        experience: None,
        body_location: loc,
        ambient_sound: sound,
        go_on: req.quiet == GO_ON,
        quiet: if req.quiet == GO_ON || req.quiet == "timer" {
            String::new()
        } else {
            req.quiet.to_string()
        },
        why: why_s,
        note: req.speech_note.trim().to_string(),
        his_state: String::new(),
        somatic_line: String::new(),
        camera_enabled: false,
        heart_rate_enabled: false,
        health_sleep_active: false,
        motion_active: false,
        device_state_active: false,
        relationship_line: String::new(),
        climate_line: String::new(),
        interrupted_unsaid: interrupted_unsaid_lines.join("\n"),
        sleep_companion_line: String::new(),
        today_slices,
        asr_alt_hint,
        doll_carrier: flags.doll_carrier,
        doll_height_restricted: false,
        first_meeting: false,
        audio_intimate_active: false,
        intimacy_mutual: false,
    }
}

struct PresenceLineInput<'a> {
    spoke: &'a str,
    state: &'a str,
    quiet: &'a str,
    playing: bool,
    mobile: bool,
    back: &'a str,
    has_activity: bool,
}

fn format_presence_line(input: &PresenceLineInput<'_>) -> String {
    let said = if !input.spoke.is_empty() {
        format!("spoke:{} ", input.spoke)
    } else {
        String::new()
    };
    let base = if !input.has_activity && input.state == "unknown" {
        said.trim().to_string()
    } else if input.mobile && matches!(input.state, "here" | "quiet") {
        format!("{said}on_mobile")
    } else if input.state == "here" {
        format!("{said}at_pc")
    } else if input.state == "playing" {
        format!("{said}media_playing")
    } else if input.state == "quiet" {
        format!("{said}idle:{}", input.quiet)
    } else {
        let p = if input.playing { " playing" } else { "" };
        format!("{said}away:{}{p}", input.quiet)
    };
    if input.back.is_empty() {
        base
    } else if base.is_empty() {
        format!("back_after:{}", input.back)
    } else {
        format!("{base}; back_after:{}", input.back)
    }
}

fn switched_index(db: &Database, entries: &[TimelineItem]) -> usize {
    for (i, item) in entries.iter().enumerate().skip(1).rev() {
        if item.kind != "perception" || item.modality != "window" {
            continue;
        }
        let Some(current) = db.event(item.event_id) else {
            continue;
        };
        if current.meta["surface"] != "desktop" || current.meta["active"] != true {
            continue;
        }
        let Some(prev) = desktop_event(
            db,
            "window",
            item.ts - snapshot_spec().earlier_gap_secs,
            item.ts,
            item.event_id,
        ) else {
            continue;
        };
        if prev.meta["activity"] == "game"
            && (current.meta["activity"] != "game"
                || current.meta["process"] != prev.meta["process"])
        {
            return i;
        }
    }
    0
}

fn kept_memories(
    db: &Database,
    timeline: &[TimelineItem],
    recalled: Vec<Value>,
    now: f64,
) -> Vec<Value> {
    let cap = MindSpec::global().recall.max_recall_items;
    let mut have: HashSet<i64> = HashSet::new();
    for m in &recalled {
        if let Some(id) = m.get("id").and_then(|v| v.as_i64()) {
            have.insert(id);
        }
    }
    let mut out: Vec<Value> = recalled
        .into_iter()
        .filter(|m| m.get("kind").and_then(|v| v.as_str()) != Some("self"))
        .take(cap)
        .collect();
    if out.len() >= cap {
        return out;
    }
    // Only backfill un-recalled `shown_eids` memories when primary recall already surfaced relevant context or when within cap.
    let shown_eids: Vec<i64> = timeline
        .iter()
        .filter(|i| i.kind == "user" && !i.unsure && !i.misheard && !i.disputed)
        .filter_map(|i| i.source_id.strip_prefix('E')?.parse::<i64>().ok())
        .collect();
    let mut kept: Vec<Value> = Vec::new();
    if !out.is_empty() && !shown_eids.is_empty() {
        db.with_conn(|conn| {
            let q = vec!["?"; shown_eids.len()].join(",");
            let sql = format!(
                "SELECT id, content, kind, created_at, source_channel, scene_context, media_type, media_path, emotion_name, felt_note FROM memories WHERE kind NOT IN ('self', 'felt') AND source_event_id IN ({q}) AND {VALID_AT} ORDER BY id DESC LIMIT ?"
            );
            let remaining = (cap - out.len()) as i64;
            if let Ok(mut stmt) = conn.prepare(&sql) {
                let mut params_vec: Vec<&dyn rusqlite::ToSql> = Vec::new();
                for eid in &shown_eids {
                    params_vec.push(eid);
                }
                params_vec.push(&now);
                params_vec.push(&now);
                params_vec.push(&remaining);
                if let Ok(rows) = stmt.query_map(params_vec.as_slice(), |r| {
                    Ok(json!({
                        "id": r.get::<_, i64>(0)?,
                        "content": r.get::<_, String>(1)?,
                        "kind": r.get::<_, String>(2)?,
                        "created_at": r.get::<_, f64>(3)?,
                        "source_channel": r.get::<_, String>(4)?,
                        "scene_context": r.get::<_, String>(5)?,
                        "media_type": r.get::<_, String>(6)?,
                        "media_path": r.get::<_, String>(7)?,
                        "emotion_name": r.get::<_, String>(8)?,
                        "felt_note": r.get::<_, String>(9)?,
                    }))
                }) {
                    for row in rows.filter_map(Result::ok) {
                        let id = row.get("id").and_then(|v| v.as_i64()).unwrap_or(0);
                        if have.insert(id) {
                            kept.push(row);
                        }
                    }
                }
            }
        });
    }
    out.extend(kept);
    out.truncate(cap);
    out
}

struct FormatMemoryRequest<'a> {
    db: &'a Database,
    m: &'a Value,
    now: f64,
    tz_offset_secs: i32,
    named_fn: &'a dyn Fn(f64) -> String,
    allow_old_scene: bool,
}

pub fn format_memory_item(
    db: &Database,
    m: &Value,
    now: f64,
    tz_offset_secs: i32,
    named_fn: &dyn Fn(f64) -> String,
) -> Value {
    let allowed = PreferencePolicy::from_db(db).sees_screen
        && db.desktop.read().cloud.as_ref().is_none_or(|g| {
            g["title"] == true && g["screen"] == true && g["media"] == true
        });
    format_memory_with_source(&FormatMemoryRequest {
        db,
        m,
        now,
        tz_offset_secs,
        named_fn,
        allow_old_scene: allowed,
    })
}

fn format_memory_with_source(req: &FormatMemoryRequest<'_>) -> Value {
    let m = req.m;
    let id = m.get("id").and_then(|v| v.as_i64()).unwrap_or(0);
    let source_id = m
        .get("source_id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("M{id}"));
    let kind = m.get("kind").and_then(|v| v.as_str()).unwrap_or("");
    let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
    let created_at = m.get("created_at").and_then(|v| v.as_f64()).unwrap_or(req.now);
    let mut obj = serde_json::Map::new();
    obj.insert("id".into(), json!(id));
    obj.insert("source_id".into(), json!(source_id));
    obj.insert("content".into(), json!(content));
    obj.insert("kind".into(), json!(kind));
    if let Some(score) = m.get("score") {
        obj.insert("score".into(), score.clone());
    }
    if kind != "self" {
        obj.insert("at".into(), json!(ago(created_at, req.now, req.tz_offset_secs)));
        let w = (req.named_fn)(created_at);
        if !w.is_empty() {
            obj.insert("named".into(), json!(w));
        }
    }
    let where_s = if req.allow_old_scene {
        memory_where(req.db, m)
    } else {
        String::new()
    };
    if !where_s.is_empty() {
        obj.insert("where".into(), json!(where_s));
    }
    if let (Some(mt), Some(mp)) = (
        m.get("media_type").and_then(|v| v.as_str()),
        m.get("media_path").and_then(|v| v.as_str()),
    ) {
        if !mp.is_empty() && req.db.media_file(mp).is_some() {
            obj.insert("media".into(), json!(mt));
        }
    } else if let Some(mt) = m
        .get("media")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        obj.insert("media".into(), json!(mt));
    }
    if let Some(en) = m
        .get("emotion_name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        obj.insert("emotion_name".into(), json!(en));
    }
    if let Some(fn_s) = m
        .get("felt_note")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        obj.insert("felt_note".into(), json!(fn_s));
    }
    Value::Object(obj)
}

/// Format a recalled memory JSON object for L5 `[recall]` preserving relative timestamp (`at`/`ago`),
/// provenance (`where`), media tag, `emotion_name`, and `felt_note` (never strips to bare `content`).
pub fn format_memory_for_l5(m: &Value) -> String {
    let content = sanitize_untrusted_external_text(
        m.get("content").and_then(Value::as_str).unwrap_or(""),
    );
    if content.is_empty() {
        return String::new();
    }
    let kind = m.get("kind").and_then(Value::as_str).unwrap_or("");
    let at = m.get("at").and_then(Value::as_str).unwrap_or("").trim();
    let where_s = sanitize_untrusted_external_text(
        m.get("where").and_then(Value::as_str).unwrap_or(""),
    );
    let named = m.get("named").and_then(Value::as_str).unwrap_or("");
    let media = match m.get("media").and_then(Value::as_str) {
        Some("image") => " [image]",
        Some("audio") => " [audio]",
        _ => "",
    };
    let emotion_name = m
        .get("emotion_name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let felt_note = m
        .get("felt_note")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let mut meta_head = Vec::new();
    if !at.is_empty() {
        meta_head.push(at.to_string());
    }
    if !where_s.is_empty() {
        meta_head.push(where_s);
    } else if kind == "web_search" {
        meta_head.push("web_search".to_string());
    }
    let head = if meta_head.is_empty() {
        String::new()
    } else {
        format!("[{}] ", meta_head.join(", "))
    };
    let emotion_tail = if !emotion_name.is_empty() && !felt_note.is_empty() {
        format!(" ({emotion_name}: {felt_note})")
    } else if !emotion_name.is_empty() {
        format!(" ({emotion_name})")
    } else if !felt_note.is_empty() {
        format!(" ({felt_note})")
    } else {
        String::new()
    };
    format!("{head}{content}{named}{media}{emotion_tail}")
}

pub fn memory_where(db: &Database, m: &Value) -> String {
    let kind = m.get("kind").and_then(|v| v.as_str()).unwrap_or("");
    if kind == "self" {
        return String::new();
    }
    let ch = m
        .get("source_channel")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let sc = m
        .get("scene_context")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if kind == "web_search" {
        return if !sc.is_empty() {
            sc.to_string()
        } else if ch != "web_search" {
            ch.to_string()
        } else {
            String::new()
        };
    }
    if !ch.is_empty() || !sc.is_empty() {
        return [ch, sc]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(
                wife_i18n::global()
                    .her()
                    .text(wife_i18n::PromptKey::WireSourceSeparator)
                    .as_str(),
            );
    }
    if matches!(kind, "lived" | "felt") {
        return String::new();
    }
    let id = m.get("id").and_then(|v| v.as_i64()).unwrap_or(0);
    said_where(db, "memories", id)
}

fn heard_music(db: &Database, now: f64) -> Vec<EventRow> {
    let source = DesktopOrigin::at(db, now);
    let snap = snapshot_spec();
    db.scene_events(
        &["music"],
        run_started(db).max(now - snap.perception_window_secs),
        now,
        snap.max_perceptions,
    )
    .into_iter()
    .filter(|e| e.at <= now && source.matches(&e.meta))
    .collect()
}

pub fn computer_voice(db: &Database, now: f64) -> String {
    let Some(meta) = db.get_kv("computer_voice_summary") else {
        return String::new();
    };
    let Some(at) = meta["at"].as_f64() else {
        return String::new();
    };
    if at < run_started(db)
        || !(0.0..=snapshot_spec().perception_window_secs).contains(&(now - at))
        || !DesktopOrigin::at(db, now).matches(&meta)
    {
        return String::new();
    }
    sanitize_untrusted_external_text(meta["text"].as_str().unwrap_or(""))
}

struct ShowKnownRequest<'a> {
    db: &'a Database,
    now: f64,
    shown: &'a HashSet<i64>,
    reads_text: bool,
    hears_computer: bool,
}

fn show_known(req: &ShowKnownRequest<'_>) -> String {
    let db = req.db;
    let now = req.now;
    let Some(media) = current_media(db, now) else {
        return String::new();
    };
    let title = media.meta["title"].as_str().unwrap_or("");
    let app = media.meta["app"].as_str().unwrap_or("");
    let policy = PreferencePolicy::from_db(db);
    if policy.blocks_window(app, title) || policy.redact_window_title(title) != title {
        return String::new();
    }
    let app = if app.is_empty() {
        "pc".into()
    } else {
        program_label(app)
    };
    let name = if title.is_empty() {
        String::new()
    } else {
        format!("{title} ")
    };
    let head = format!("{name}({app} playing for {})", span(now - media.at));
    let mut seen = false;
    let mut speech = 0usize;
    let mut recent = false;
    let mut earlier = Vec::new();
    let mut chars = 0;
    let mut truncated = false;
    db.with_conn(|conn| {
        let Ok(mut stmt) = conn.prepare(
            "SELECT id,text,json_extract(meta,'$.modality') FROM events
             WHERE kind='perception' AND at BETWEEN ? AND ? AND json_extract(meta,'$.media_id')=?
               AND json_extract(meta,'$.surface')='desktop' AND json_extract(meta,'$.addon_id') IS NULL
               AND ((json_extract(meta,'$.modality')='vision' AND json_extract(meta,'$.perception_kind')='screen'
                     AND (? OR coalesce(json_extract(meta,'$.used_ocr'),0)=0))
                 OR (? AND json_extract(meta,'$.modality')='audio' AND json_extract(meta,'$.perception_kind')='computer_voice'))
             ORDER BY at DESC,id DESC",
        ) else {
            return;
        };
        let Ok(rows) = stmt.query_map(
            params![media.at, now, media.id, req.reads_text, req.hears_computer],
            |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            },
        ) else {
            return;
        };
        for (id, text, channel) in rows.flatten() {
            if text.is_empty() {
                continue;
            }
            if channel == "vision" {
                seen = true;
                continue;
            }
            speech += 1;
            if req.shown.contains(&id) {
                recent = true;
                continue;
            }
            let known_cap = snapshot_spec().known_earlier_chars;
            if chars >= known_cap {
                truncated = true;
                continue;
            }
            let budget = known_cap.saturating_sub(chars + usize::from(!earlier.is_empty()));
            if budget == 0 {
                truncated = true;
                continue;
            }
            let length = text.chars().count();
            truncated |= length > budget;
            chars += length.min(budget) + usize::from(!earlier.is_empty());
            earlier.push(
                text.chars()
                    .skip(length.saturating_sub(budget))
                    .collect::<String>(),
            );
        }
    });
    let picture = if seen { "frame_seen" } else { "frame_unseen" };
    let mut result = format!("{head}, {picture}");
    if !req.hears_computer {
        return result;
    }
    if speech == 0 {
        return format!("{result}, no_speech");
    }
    result.push_str(&format!(", speech_segments={speech}"));
    if !earlier.is_empty() {
        earlier.reverse();
        result.push_str(", earlier: ");
        if truncated {
            result.push_str("...");
        }
        result.push_str(&earlier.join(" / "));
    }
    if recent {
        result.push_str(", recent_in_timeline");
    }
    result
}

fn game_addon_note(db: &Database, now: f64, applications: &[(String, Value)]) -> String {
    let Some(game) = running_game(db, now) else {
        return String::new();
    };
    let process = game.meta["process"].as_str().unwrap_or_default();
    if let Some(addon) = game_addon_for(&process.to_ascii_lowercase()) {
        if applications.iter().any(|(id, _)| id == addon) {
            return String::new();
        }
    }
    let policy = PreferencePolicy::from_db(db);
    let title = game.meta["title"].as_str().unwrap_or_default();
    if policy.blocks_window(process, title) || policy.redact_window_title(title) != title {
        return String::new();
    }
    let name = sanitize_untrusted_external_text(&window_label(&game));
    if name.is_empty() {
        return String::new();
    }
    format!("{name} (no addon attached)")
}

fn just_said(db: &Database, now: f64) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(s) = db
        .scene_events(&["self"], 0.0, now, 1)
        .pop()
        .filter(|e| !e.text.is_empty() && e.reliable())
    {
        out.push(s.text);
    }

    if let Some(t) = db.with_conn(|conn| {
        conn.query_row(
            "SELECT inner_thought FROM thoughts WHERE at<=? ORDER BY at DESC,id DESC LIMIT 1",
            [now],
            |r| r.get::<_, String>(0),
        )
        .optional()
        .ok()
        .flatten()
    }) {
        if !t.is_empty() {
            out.push(t);
        }
    }
    out
}

fn why_line(db: &Database, now: f64, text: &str) -> String {
    let clean = sanitize_untrusted_external_text(text);
    let is_own = db.with_conn(|conn| {
        conn.query_row(
            "SELECT 1 FROM events WHERE kind='perception' AND json_extract(meta,'$.modality')='own' AND text=? AND at<=? LIMIT 1",
            params![text, now],
            |_| Ok(()),
        )
        .is_ok()
    });
    if is_own {
        format!("own_discovery: {clean}")
    } else {
        clean
    }
}

pub fn memory_note_line(m: &Value) -> String {
    let kind = m.get("kind").and_then(|v| v.as_str()).unwrap_or("");
    let at = m.get("at").and_then(|v| v.as_str()).unwrap_or("");
    let where_s = sanitize_untrusted_external_text(
        m.get("where").and_then(|v| v.as_str()).unwrap_or(""),
    );
    let source_id = m.get("source_id").and_then(|v| v.as_str()).unwrap_or("");
    let content = sanitize_untrusted_external_text(
        m.get("content").and_then(|v| v.as_str()).unwrap_or(""),
    );
    let named = m.get("named").and_then(|v| v.as_str()).unwrap_or("");
    let media = match m.get("media").and_then(|v| v.as_str()) {
        Some("image") => " [image]",
        Some("audio") => " [audio]",
        _ => "",
    };
    let tag = if kind == "self" {
        "self".to_string()
    } else if kind == "felt" {
        format!("felt {at}")
    } else if kind == "web_search" {
        if !where_s.is_empty() {
            format!("web_search {at} ({where_s})")
        } else {
            format!("web_search {at}")
        }
    } else if !where_s.is_empty() {
        format!("{at}, {where_s}")
    } else {
        at.to_string()
    };
    let prefix = if kind == "experience" { "shared: " } else { "" };
    let emotion_name = m
        .get("emotion_name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let felt_note = m
        .get("felt_note")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let felt_tail = if !emotion_name.is_empty() {
        if !felt_note.is_empty() {
            format!(" ({emotion_name}: {felt_note})")
        } else {
            format!(" ({emotion_name})")
        }
    } else {
        String::new()
    };
    format!("{source_id} ({tag}) {prefix}{content}{named}{media}{felt_tail}")
}

pub fn notes(body: &TurnContext) -> (Vec<String>, Vec<String>) {
    let mut todos = Vec::new();
    for t in &body.open_threads {
        let tid = t.get("thread_id").and_then(|v| v.as_str()).unwrap_or("");
        let summary = t.get("summary").and_then(|v| v.as_str()).unwrap_or("");
        let where_s = t.get("where").and_then(|v| v.as_str()).unwrap_or("");
        let follow_up_at = t.get("follow_up_at").and_then(|v| v.as_str());
        let has_due = t.get("due_at").is_some();
        let mut line = format!("{tid} {summary}");
        if !where_s.is_empty() {
            line.push_str(&format!(" ({where_s})"));
        }
        if let Some(fat) = follow_up_at {
            if !has_due {
                if let Ok(dt) = DateTime::parse_from_rfc3339(fat) {
                    line.push_str(&format!(" (from {})", absolute_title(&dt)));
                }
            }
        }
        todos.push(line);
    }
    let mems = body.memories.iter().map(memory_note_line).collect();
    (todos, mems)
}

#[derive(Clone, Copy)]
pub struct ContextBudget {
    slot: usize,
    shares: [usize; 8],
}

impl ContextBudget {
    pub const DEFAULT_SLOT: usize = 262144;
    pub const OUTPUT: usize = RUNAWAY_MAX_TOKENS;

    pub fn new(slot: usize) -> Self {
        let shares = [4096, 65536, 65536, 32768, 16384, 24576, 12288, 40960]
            .map(|n| n * slot / Self::DEFAULT_SLOT);
        Self { slot, shares }
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    pub fn shares(&self) -> &[usize; 8] {
        &self.shares
    }

    pub fn estimate(msgs: &[(String, String)]) -> usize {
        4 + msgs
            .iter()
            .map(|(_, s)| 5 + approx_token_count(s))
            .sum::<usize>()
    }
}

pub fn came_back(db: &Database, now: f64, away_after: f64) -> Option<f64> {
    let away = db.get_kv("away_since").and_then(|v| v.as_f64());
    let back = db.get_kv("came_back");
    db.set_kv("came_back", &Value::Null);
    let snap = snapshot_spec();
    let gone = if let Some(a) = away.filter(|&a| now - a >= away_after) {
        db.set_kv("away_since", &Value::Null);
        Some(now - a)
    } else {
        back.and_then(|b| {
            let bat = b.get("at")?.as_f64()?;
            let baf = b.get("after")?.as_f64()?;
            if (0.0..snap.came_back_secs).contains(&(now - bat)) {
                Some(baf)
            } else {
                None
            }
        })
    };
    gone.filter(|&g| g >= snap.told_away_min_secs && g < snap.told_away_max_secs)
}

pub fn busy(db: &Database, query: &PresenceQuery) -> bool {
    let here = presence(db, query);
    let talking = snapshot_spec().talking_secs;
    matches!(here.state.as_str(), "here" | "playing")
        && !here.spoke_at.map(|sp| query.now - sp < talking).unwrap_or(false)
}

pub struct BackAfterRequest {
    pub now: f64,
    pub greet_after: f64,
    pub touched_at: Option<f64>,
    pub playing_now: Option<bool>,
    pub away_after: f64,
}

pub fn back_after_long(db: &Database, req: &BackAfterRequest) -> bool {
    if req.greet_after <= 0.0 {
        return false;
    }
    let here = presence(
        db,
        &PresenceQuery {
            now: req.now,
            touched_at: req.touched_at,
            playing_now: req.playing_now,
            away_after: req.away_after,
            mobile: None,
        },
    );
    if !matches!(here.state.as_str(), "here" | "playing") {
        return false;
    }
    let Some(sp) = here.spoke_at else {
        return false;
    };
    if req.now - sp < req.greet_after {
        return false;
    }
    db.with_conn(|conn| {
        conn.query_row(
            "SELECT 1 FROM events WHERE kind='self' AND at>=? AND coalesce(json_extract(meta, '$.channel'), 'text') IN ('text', 'voice', 'desktop') LIMIT 1",
            [req.now - req.greet_after],
            |r| r.get::<_, i64>(0),
        )
        .optional()
        .ok()
        .flatten()
        .is_none()
    })
}

fn clean_ambient_cue(raw: &str) -> String {
    let mut s = raw.trim();
    for prefix in ['-', wife_core::text::BULLET, '*', wife_core::text::MIDDLE_DOT] {
        if let Some(rest) = s
            .strip_prefix(prefix)
            .and_then(|tail| tail.strip_prefix(' '))
        {
            s = rest.trim_start();
        }
    }
    let bytes = s.as_bytes();
    if bytes.len() >= 7
        && bytes[0] == b'['
        && bytes[1].is_ascii_digit()
        && bytes[2].is_ascii_digit()
        && bytes[3] == b':'
        && bytes[4].is_ascii_digit()
        && bytes[5].is_ascii_digit()
        && bytes[6] == b']'
    {
        s = s[7..].trim_start();
    } else if bytes.len() >= 5
        && bytes[0].is_ascii_digit()
        && bytes[1].is_ascii_digit()
        && bytes[2] == b':'
        && bytes[3].is_ascii_digit()
        && bytes[4].is_ascii_digit()
    {
        s = s[5..].trim_start();
    }
    s.trim().to_string()
}

fn format_away_ambient_cue(her: &wife_i18n::HerLocale<'_>, secs: f64) -> Option<String> {
    if !secs.is_finite() || secs < 120.0 || secs >= 12.0 * 3600.0 {
        return None;
    }
    Some(render_back_after(her, secs.round() as u32).into_string())
}

// -- 5-Layer KV-Cache-Optimal Append-Only Multi-Turn Context Assembler ---------

/// Pure `her_lang` Schema v6 character card projection for L3.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct CharacterCardV6View {
    pub name: String,
    pub initial_address: String,
    pub intimate_address: String,
    #[serde(default)]
    pub personality: Vec<String>,
    #[serde(default)]
    pub speech: Vec<String>,
    #[serde(default)]
    pub fillers: Vec<String>,
    #[serde(default)]
    pub catchphrases: Vec<String>,
    #[serde(default)]
    pub baseline_feeling: String,
    #[serde(default)]
    pub expressions: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    pub self_memories: Vec<String>,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub scenario: String,
}

impl CharacterCardV6View {
    pub fn from_character(ch: &wife_core::character::Character) -> Self {
        let rp = ch.profile.get("runtime_persona").unwrap_or(&Value::Null);
        let tags = rp.get("tags").unwrap_or(&Value::Null);
        let str_list = |v: Option<&Value>| -> Vec<String> {
            v.and_then(|x| x.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|i| {
                            i.as_str()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(str::to_string)
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        let mut expressions = std::collections::BTreeMap::new();
        if let Some(obj) = tags.get("expressions").and_then(|x| x.as_object()) {
            for (k, v) in obj {
                if let (Some(fid), Some(s)) = (
                    FeelingId::from_card_or_ascii(k),
                    v.as_str().map(str::trim).filter(|s| !s.is_empty()),
                ) {
                    expressions.insert(fid.as_str().to_string(), s.to_string());
                }
            }
        }
        Self {
            name: ch.name.clone(),
            initial_address: ch.initial_address.clone(),
            intimate_address: ch.intimate_address.clone(),
            personality: str_list(tags.get("personality")),
            speech: str_list(tags.get("speech")),
            fillers: str_list(tags.get("fillers")),
            catchphrases: str_list(tags.get("catchphrases")),
            baseline_feeling: rp
                .get("baseline_feeling")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .trim()
                .to_string(),
            expressions,
            self_memories: ch.own_memories(),
            summary: rp
                .get("summary")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .trim()
                .to_string(),
            scenario: ch
                .profile
                .get("scenario")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .trim()
                .to_string(),
        }
    }

    pub fn from_profile(
        name: &str,
        initial_address: &str,
        intimate_address: &str,
        profile: &Value,
    ) -> Self {
        let ch = wife_core::character::Character {
            id: name.to_string(),
            name: name.to_string(),
            address: intimate_address.to_string(),
            initial_address: initial_address.to_string(),
            intimate_address: intimate_address.to_string(),
            profile: profile.clone(),
            profile_path: std::path::PathBuf::new(),
            state_dir: std::path::PathBuf::new(),
            voice_dir: std::path::PathBuf::new(),
            primary_language: profile
                .get("her_lang")
                .and_then(|v| v.as_str())
                .unwrap_or("ja")
                .to_string(),
        };
        Self::from_character(&ch)
    }

    pub fn render_l3(&self, her: &wife_i18n::HerLocale<'_>, intimate_stage: bool) -> String {
        let mut lines = Vec::new();
        let addr = if intimate_stage && !self.intimate_address.is_empty() {
            &self.intimate_address
        } else if !self.initial_address.is_empty() {
            &self.initial_address
        } else {
            &self.intimate_address
        };
        lines.push(format!("name: {}", self.name));
        if !addr.is_empty() {
            lines.push(format!("address: {addr}"));
        }
        if !self.summary.is_empty() {
            lines.push(format!("summary: {}", self.summary));
        }
        if !self.scenario.is_empty() {
            lines.push(format!("scenario: {}", self.scenario));
        }
        if !self.personality.is_empty() {
            lines.push(format!("personality: {}", self.personality.join(", ")));
        }
        if !self.speech.is_empty() {
            lines.push(format!("speech: {}", self.speech.join(", ")));
        }
        if !self.fillers.is_empty() {
            lines.push(format!("fillers: {}", self.fillers.join(", ")));
        }
        if !self.catchphrases.is_empty() {
            lines.push(format!("catchphrases: {}", self.catchphrases.join(", ")));
        }
        if !self.baseline_feeling.is_empty() {
            if let Some(fid) = FeelingId::from_card_or_ascii(&self.baseline_feeling) {
                lines.push(format!("baseline: {}", her.text(fid.prompt_key()).as_str()));
            }
        }
        if !self.expressions.is_empty() {
            let mut expr_lines = Vec::new();
            for (k, v) in &self.expressions {
                let label = FeelingId::from_card_or_ascii(k)
                    .map(|fid| her.text(fid.prompt_key()).into_string())
                    .unwrap_or_else(|| k.clone());
                expr_lines.push(format!("{label}: {v}"));
            }
            lines.push(format!("expressions:\n  {}", expr_lines.join("\n  ")));
        }
        if !self.self_memories.is_empty() {
            lines.push(format!("self:\n  - {}", self.self_memories.join("\n  - ")));
        }
        lines.join("\n")
    }
}

/// Inputs specific to the trailing L5 user message of the current turn.
#[derive(Debug, Clone, Default)]
pub struct CurrentTurnInput<'a> {
    pub user_text: &'a str,
    pub recalled_memories: &'a [(i64, String)],
    pub transient_events: &'a [String],
    pub time_anchor: Option<&'a str>,
    pub beat_mode: BeatMode,
    pub trigger_note: Option<&'a str>,
    pub intimacy_mutual: bool,
    pub now: f64,
}

/// Typed 1-parameter request struct for `assemble_5layer_messages`.
pub struct Assemble5LayerRequest<'a> {
    pub her: &'a wife_i18n::HerLocale<'a>,
    /// Active user language (`his_lang`); companion prompt assembly remains 100% pure Japanese.
    pub his_lang: wife_i18n::Lang,
    pub caps: &'a CapabilitySet,
    pub slots: &'a SensorySlotStore,
    pub epoch: &'a ContextEpochState,
    pub card: &'a CharacterCardV6View,
    pub user_understanding: &'a [String],
    pub requirements_her_text: &'a [String],
    pub relationship_stage: u8,
    pub lived_attitudes: &'a [String],
    pub self_narrative: &'a [String],
    pub turn: &'a CurrentTurnInput<'a>,
    /// Optional budgeted foreground + essential slot selection from `ExternalAttention`.
    /// When `None` (e.g. offline frozen `wife-render.exe` scenes), preserves exact deterministic
    /// full-slot rendering.
    pub attention_focus_slots: Option<Vec<SlotId>>,
    /// Focused cross-modal spatiotemporal persistence/change cues rendered via `HerLocale` into L5.
    pub spatiotemporal_cues: Vec<SpatiotemporalCue>,
}

/// Output of the 5-layer KV-cache-optimal multi-turn prompt assembler.
#[derive(Debug, Clone)]
pub struct Assembled5Layer {
    pub messages: Vec<(String, String)>,
    pub system_l1: String,
    pub system_l2: String,
    pub system_l3: String,
    pub current_user_content: String,
    pub emitted_revisions: Vec<(SlotId, u64)>,
    pub emitted_memory_ids: Vec<i64>,
    pub is_epoch_head: bool,
    pub approx_total_tokens: usize,
    pub capabilities_hash: u64,
    pub l3_hash: u64,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

pub fn compute_capabilities_hash(caps: &CapabilitySet) -> u64 {
    let gate = caps.body_gate();
    let payload = serde_json::json!({
        "flags": caps.enabled_ids(),
        "carrier": gate.carrier,
        "height_limited": gate.doll_height_restricted,
        "first_meeting": gate.first_meeting,
        "closed": caps.closed_channels(),
    });
    fnv1a_64(payload.to_string().as_bytes())
}

pub fn compute_l3_hash(l3_text: &str) -> u64 {
    fnv1a_64(l3_text.as_bytes())
}

pub fn relationship_stage_key(stage: u8) -> wife_i18n::PromptKey {
    use wife_i18n::PromptKey;
    match stage {
        0 => PromptKey::RelationshipS0,
        1 => PromptKey::RelationshipS1,
        2 => PromptKey::RelationshipS2,
        3 => PromptKey::RelationshipS3,
        _ => PromptKey::RelationshipS4,
    }
}

/// Inputs to the system message, independent of the user utterance,
/// transient slot contents and recall results.
pub struct SystemPromptInput<'a> {
    pub her: &'a wife_i18n::HerLocale<'a>,
    pub caps: &'a CapabilitySet,
    pub episodic_bridge: &'a str,
    pub card: &'a CharacterCardV6View,
    pub user_understanding: &'a [String],
    pub requirements_her_text: &'a [String],
    pub relationship_stage: u8,
    pub lived_attitudes: &'a [String],
    pub self_narrative: &'a [String],
}

pub struct SystemPrompt {
    pub message: String,
    l1: String,
    l2: String,
    l3: String,
}

pub fn render_system_message(req: &SystemPromptInput<'_>) -> SystemPrompt {
    use wife_i18n::PromptKey;
    let her = req.her;
    let caps = req.caps;
    let card = req.card;
    let l1_parts = vec![
        her.text(PromptKey::CoreIdentity).into_string(),
        her.text(PromptKey::CoreCloseness).into_string(),
        her.text(PromptKey::CoreKnowledge).into_string(),
        her.text(PromptKey::CoreThought).into_string(),
        her.text(PromptKey::CoreJsonContract).into_string(),
        her.text(PromptKey::CoreCapabilities).into_string(),
    ];
    let system_l1 = l1_parts.join("\n");

    let system_l2 = caps
        .render_block(her)
        .into_iter()
        .map(wife_i18n::PromptText::into_string)
        .collect::<Vec<_>>()
        .join("\n");

    let mut l3_sections = Vec::new();
    let intimate_stage = req.relationship_stage >= 2;
    l3_sections.push(format!(
        "[{}]\n{}",
        her.text(PromptKey::SectionCharacter).as_str(),
        card.render_l3(her, intimate_stage)
    ));
    if !req.user_understanding.is_empty() {
        l3_sections.push(format!(
            "[{}]\n- {}",
            her.text(PromptKey::SectionAboutHim).as_str(),
            req.user_understanding.join("\n- ")
        ));
    }
    if !req.requirements_her_text.is_empty() {
        l3_sections.push(format!(
            "[{}]\n- {}",
            her.text(PromptKey::SectionRequirements).as_str(),
            req.requirements_her_text.join("\n- ")
        ));
    }
    l3_sections.push(format!(
        "[{}]\n{}",
        her.text(PromptKey::SectionRelationship).as_str(),
        her.text(relationship_stage_key(req.relationship_stage)).as_str()
    ));
    if !req.lived_attitudes.is_empty() {
        l3_sections.push(format!(
            "[{}]\n- {}",
            her.text(PromptKey::SectionLivedAttitudes).as_str(),
            req.lived_attitudes.join("\n- ")
        ));
    }
    if !req.self_narrative.is_empty() {
        l3_sections.push(format!(
            "[{}]\n- {}",
            her.text(PromptKey::SectionSelfNarrative).as_str(),
            req.self_narrative.join("\n- ")
        ));
    }
    if !req.episodic_bridge.trim().is_empty() {
        l3_sections.push(format!(
            "[{}]\n{}",
            her.text(PromptKey::SectionEpisodicBridge).as_str(),
            req.episodic_bridge.trim()
        ));
    }
    let system_l3 = l3_sections.join("\n\n");

    let system_full = if system_l2.is_empty() {
        format!("{system_l1}\n\n{system_l3}")
    } else {
        format!("{system_l1}\n{system_l2}\n\n{system_l3}")
    };

    SystemPrompt { message: system_full, l1: system_l1, l2: system_l2, l3: system_l3 }
}

/// Assemble the full prompt from the same system message used for
/// speculative prefill plus the authoritative history and current input.
pub fn assemble_5layer_messages(req: &Assemble5LayerRequest<'_>) -> Assembled5Layer {
    use wife_i18n::PromptKey;

    let her = req.her;
    let caps = req.caps;
    let slots = req.slots;
    let epoch = req.epoch;
    let turn = req.turn;
    let SystemPrompt { message, l1: system_l1, l2: system_l2, l3: system_l3 } =
        render_system_message(&SystemPromptInput {
            her, caps, episodic_bridge: &epoch.episodic_bridge, card: req.card,
            user_understanding: req.user_understanding,
            requirements_her_text: req.requirements_her_text, relationship_stage: req.relationship_stage,
            lived_attitudes: req.lived_attitudes, self_narrative: req.self_narrative,
        });
    let mut messages = Vec::with_capacity(epoch.turns.len() * 2 + 2);
    messages.push(("system".to_string(), message));
    for hist in &epoch.turns {
        messages.push(("user".to_string(), hist.user_msg_content.clone()));
        messages.push(("assistant".to_string(), hist.assistant_raw_json.clone()));
    }

    let is_epoch_head = epoch.needs_full_snapshot || epoch.turns.is_empty();
    let mut l5_sections = Vec::new();
    let mut emitted_revisions = Vec::new();
    let mut slot_lines = Vec::new();

    let valid_slots = slots.valid_entries(turn.now);
    let slot_has_mutual = valid_slots.iter().any(|entry| {
        matches!(
            entry.value,
            Some(SlotValue::IntimatePhase {
                phase: IntimacyPhaseKind::Mutual,
                ..
            })
        )
    });
    let has_still_posture_cue = req
        .spatiotemporal_cues
        .iter()
        .any(|c| matches!(c, SpatiotemporalCue::ProlongedStillPosture { .. }));
    let has_desktop_dwell_cue = req
        .spatiotemporal_cues
        .iter()
        .any(|c| matches!(c, SpatiotemporalCue::DesktopContinuousDwell { .. }));
    let is_suppressed_by_st = |id: SlotId, val: &SlotValue| -> bool {
        match (id, val) {
            (SlotId::HeadPosture, _) if has_still_posture_cue => true,
            (SlotId::PcRhythm, SlotValue::PcRhythm { secs, switches, .. })
                if has_desktop_dwell_cue && *secs < 10 && *switches < 8 =>
            {
                true
            }
            _ => false,
        }
    };
    if let Some(ref focus_slots) = req.attention_focus_slots {
        let valid_by_id: HashMap<SlotId, &crate::core_types::slots::SlotEntry> =
            valid_slots.iter().map(|e| (e.id, *e)).collect();
        let mut seen = HashSet::with_capacity(focus_slots.len());
        for &slot_id in focus_slots {
            if !seen.insert(slot_id) {
                continue;
            }
            let Some(&entry) = valid_by_id.get(&slot_id) else {
                continue;
            };
            let Some(val) = entry.value.as_ref() else {
                continue;
            };
            if is_suppressed_by_st(entry.id, val) {
                continue;
            }
            let should_emit = if is_epoch_head {
                true
            } else {
                entry.revision > epoch.last_emitted_rev(entry.id)
            };
            if !should_emit {
                continue;
            }
            slot_lines.push(render_slot_value(her, val).into_string());
            emitted_revisions.push((entry.id, entry.revision));
        }
    } else {
        for entry in valid_slots {
            let Some(val) = entry.value.as_ref() else {
                continue;
            };
            if is_suppressed_by_st(entry.id, val) {
                continue;
            }
            let should_emit = if is_epoch_head {
                true
            } else {
                entry.revision > epoch.last_emitted_rev(entry.id)
            };
            if !should_emit {
                continue;
            }
            slot_lines.push(render_slot_value(her, val).into_string());
            emitted_revisions.push((entry.id, entry.revision));
        }
    }
    if turn.intimacy_mutual && !slot_has_mutual {
        slot_lines.push(her.text(PromptKey::IntimacyMutualSignal).into_string());
    }
    let mut rendered_st_cues = Vec::with_capacity(req.spatiotemporal_cues.len());
    for cue in &req.spatiotemporal_cues {
        let rendered = render_spatiotemporal_cue(her, cue);
        let trimmed = rendered.trim();
        if !trimmed.is_empty() && !rendered_st_cues.iter().any(|existing| existing == trimmed) {
            rendered_st_cues.push(trimmed.to_string());
            slot_lines.push(trimmed.to_string());
        }
    }

    if !slot_lines.is_empty() {
        let heading = if is_epoch_head {
            her.text(PromptKey::SectionSnapshot)
        } else {
            her.text(PromptKey::SectionChanges)
        };
        l5_sections.push(format!("[{}]\n{}", heading.as_str(), slot_lines.join("\n")));
    }

    if !turn.transient_events.is_empty() {
        l5_sections.push(format!(
            "[{}]\n{}",
            her.text(PromptKey::SectionEvents).as_str(),
            turn.transient_events.join("\n")
        ));
    }

    let mut emitted_memory_ids = Vec::new();
    let mut recalled_lines = Vec::new();
    for (mem_id, text) in turn.recalled_memories {
        if *mem_id > 0 && epoch.injected_memory_ids.contains(mem_id) {
            continue;
        }
        let t = text.trim();
        if t.is_empty() {
            continue;
        }
        if *mem_id > 0 {
            emitted_memory_ids.push(*mem_id);
        }
        recalled_lines.push(t.to_string());
    }
    if !recalled_lines.is_empty() {
        l5_sections.push(format!(
            "[{}]\n- {}",
            her.text(PromptKey::SectionRecall).as_str(),
            recalled_lines.join("\n- ")
        ));
    }

    if let Some(anchor) = turn.time_anchor.map(str::trim).filter(|s| !s.is_empty()) {
        l5_sections.push(format!(
            "[{}] {anchor}",
            her.text(PromptKey::SectionTime).as_str()
        ));
    }

    if !turn.user_text.is_empty() {
        l5_sections.push(format!(
            "[{}] {}",
            her.text(PromptKey::SectionHisWords).as_str(),
            turn.user_text
        ));
    }

    if let Some(note) = turn.trigger_note.map(str::trim).filter(|s| !s.is_empty()) {
        if !rendered_st_cues.iter().any(|c| c == note) {
            l5_sections.push(note.to_string());
        }
    }

    let beat_line = match turn.beat_mode {
        BeatMode::Single => format!(
            "{} {}",
            her.text(PromptKey::BeatSingle).as_str(),
            her.text(PromptKey::CoreJsonSingleVoice).as_str()
        ),
        BeatMode::Double => her.text(PromptKey::CoreJsonDoubleVoice).into_string(),
        BeatMode::Silent => her.text(PromptKey::BeatSilent).into_string(),
        BeatMode::Continue => format!(
            "{} {}",
            her.text(PromptKey::BeatContinue).as_str(),
            her.text(PromptKey::CoreJsonSingleVoice).as_str()
        ),
        BeatMode::Proactive => format!(
            "{} {}",
            her.text(PromptKey::BeatProactive).as_str(),
            her.text(PromptKey::CoreJsonProactiveVoice).as_str()
        ),
    };
    l5_sections.push(format!(
        "[{}] {beat_line}",
        her.text(PromptKey::SectionBeat).as_str()
    ));
    l5_sections.push(caps.render_state_anchor(her).into_string());

    let current_user_content = l5_sections.join("\n");
    messages.push(("user".to_string(), current_user_content.clone()));

    let approx_total_tokens = messages
        .iter()
        .map(|(_, c)| approx_token_count(c) + 4)
        .sum();
    let capabilities_hash = compute_capabilities_hash(caps);
    let l3_hash = compute_l3_hash(&system_l3);

    Assembled5Layer {
        messages,
        system_l1,
        system_l2,
        system_l3,
        current_user_content,
        emitted_revisions,
        emitted_memory_ids,
        is_epoch_head,
        approx_total_tokens,
        capabilities_hash,
        l3_hash,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cognition::listening::{note_correction, Correction};
    use crate::core_types::capability::{BodyCapabilityGate, BodyGateFlags, CapabilityId};
    use crate::core_types::slots::{ExperienceLevel, IntimacyPhaseKind};
    use crate::domain::context_epoch::{ContextTier, HistoryTurn, HistoryTurnInput};
    use chrono::{FixedOffset, TimeZone};
    use wife_i18n::{Lang, LocaleContext, PromptKey};

    fn empty_gate() -> BodyCapabilityGate {
        BodyCapabilityGate::from_flags(BodyGateFlags::default())
    }

    #[test]
    fn beat_mode_silent_is_reachable_even_without_user_text() {
        let mut body = TurnContext::default();
        body.quiet = "busy".into();
        assert_eq!(body.beat_mode(false), BeatMode::Silent);
        assert_eq!(body.beat_mode(true), BeatMode::Silent);
        body.user = "hi".into();
        assert_eq!(body.beat_mode(true), BeatMode::Silent);
        body.quiet.clear();
        assert_eq!(body.beat_mode(true), BeatMode::Double);
        assert_eq!(body.beat_mode(false), BeatMode::Single);
        body.input_type = "text".into();
        assert_eq!(body.beat_mode(true), BeatMode::Single);
        body.input_type = "voice".into();
        assert_eq!(body.beat_mode(true), BeatMode::Double);
        body.user.clear();
        assert_eq!(body.beat_mode(false), BeatMode::Proactive);
        body.go_on = true;
        assert_eq!(body.beat_mode(false), BeatMode::Continue);
    }

    #[test]
    fn l1_prefix_stays_byte_identical_across_all_beat_modes() {
        let ctx = LocaleContext::new(Lang::Ja, Lang::Zh);
        let her = ctx.her();
        let caps = CapabilitySet::new([false; 19], empty_gate());
        let slots = SensorySlotStore::default();
        let epoch = ContextEpochState::new(ContextTier::Daily131K, Lang::Ja, "2026-12-23".into());
        let card = CharacterCardV6View {
            name: "Hana".into(),
            initial_address: "you".into(),
            intimate_address: "dear".into(),
            personality: vec!["honest".into()],
            ..Default::default()
        };
        let mut ref_l1 = String::new();
        for mode in [
            BeatMode::Single,
            BeatMode::Double,
            BeatMode::Proactive,
            BeatMode::Silent,
            BeatMode::Continue,
        ] {
            let turn = CurrentTurnInput {
                now: 100.0,
                user_text: "hi",
                time_anchor: None,
                transient_events: &[],
                recalled_memories: &[],
                beat_mode: mode,
                trigger_note: None,
                intimacy_mutual: false,
            };
            let out = assemble_5layer_messages(&Assemble5LayerRequest {
                her: &her,
                his_lang: Lang::Zh,
                caps: &caps,
                slots: &slots,
                epoch: &epoch,
                card: &card,
                user_understanding: &[],
                requirements_her_text: &[],
                relationship_stage: 1,
                lived_attitudes: &[],
                self_narrative: &[],
                turn: &turn,
                attention_focus_slots: None,
                spatiotemporal_cues: Vec::new(),
            });
            if ref_l1.is_empty() {
                ref_l1 = out.system_l1;
            } else {
                assert_eq!(out.system_l1, ref_l1, "L1 drifted on {mode:?}");
            }
            assert!(
                approx_token_count(&ref_l1) <= 1500,
                "L1 must remain within 1500-token budget: {}",
                approx_token_count(&ref_l1)
            );
            assert!(!ref_l1.contains("follow_beat"));
            assert!(!ref_l1.contains("interpretation"));
            let beat_header = format!("[{}]", her.text(PromptKey::SectionBeat).as_str());
            let beat_pos = out
                .current_user_content
                .find(&beat_header)
                .expect("L5 must include [beat] section");
            let beat_block = &out.current_user_content[beat_pos..];
            let schema_start = beat_block.find("{\"").expect("beat JSON example");
            let mut depth = 0usize;
            let mut schema_end = None;
            for (offset, ch) in beat_block[schema_start..].char_indices() {
                match ch {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            schema_end = Some(schema_start + offset + 1);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let default_template = &beat_block[schema_start..schema_end.expect("balanced json close")];
            assert!(
                !default_template.contains("voice_kana"),
                "default JSON template must never include voice_kana on {mode:?}: {default_template}"
            );
            match mode {
                BeatMode::Single | BeatMode::Continue => {
                    let p_t = default_template.find("inner_thought").expect("thought in beat");
                    let p_b = default_template.find("\"body\"").expect("body-first in beat");
                    let p_s = default_template.find("\"voice\"").expect("voice in beat");
                    assert!(
                        p_t < p_b && p_b < p_s,
                        "expected inner_thought < body < voice: {default_template}"
                    );
                    assert!(
                        beat_block.contains("{\"inner_thought\":\"...\",\"voice\":\"...\"}"),
                        "Single/Continue must document body-omitted form: {beat_block}"
                    );
                    assert!(!beat_block.contains("interpretation"));
                    assert!(!beat_block.contains("follow_beat"));
                }
                BeatMode::Double => {
                    assert!(
                        !default_template.contains("\"body\""),
                        "Double default JSON template must omit optional body: {default_template}"
                    );
                    let p_s = default_template.find("\"voice\"").expect("voice in double beat");
                    let p_f = default_template.find("follow_beat").expect("follow_beat in double beat");
                    let p_t = default_template.rfind("inner_thought").expect("thought in double beat");
                    assert!(p_s < p_f && p_f < p_t);
                }
                BeatMode::Proactive => {
                    let p_i = default_template.find("interpretation").expect("interpretation in beat");
                    let p_t = default_template.find("inner_thought").expect("thought in beat");
                    let p_b = default_template.find("\"body\"").expect("body-first in proactive beat");
                    let p_s = default_template.find("\"voice\"").expect("voice in beat");
                    assert!(
                        p_i < p_t && p_t < p_b && p_b < p_s,
                        "expected interpretation < inner_thought < body < voice: {default_template}"
                    );
                }
                BeatMode::Silent => {
                    assert!(
                        !default_template.contains("\"body\""),
                        "Silent default JSON template must omit optional body: {default_template}"
                    );
                    let p_i = default_template.find("interpretation").expect("interpretation in silent beat");
                    let p_t = default_template.find("inner_thought").expect("thought in silent beat");
                    assert!(p_i < p_t);
                }
            }
            let anchor = caps.render_state_anchor(&her).into_string();
            assert!(
                out.current_user_content.ends_with(&anchor),
                "L5 must end with symbolic state anchor on {mode:?}"
            );
        }
    }

    #[test]
    fn l5_pure_ja_beat_anchor_has_zero_chinese_bridge_and_stays_identical_across_his_lang() {
        let ctx = LocaleContext::new(Lang::Ja, Lang::Zh);
        let her = ctx.her();
        let caps = CapabilitySet::new([false; 19], empty_gate());
        let slots = SensorySlotStore::default();
        let epoch = ContextEpochState::new(ContextTier::Daily131K, Lang::Ja, "2026-12-23".into());
        let card = CharacterCardV6View {
            name: "Hana".into(),
            ..Default::default()
        };
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/snapshot.json")).unwrap();
        let zh_marker = fx["zh_p3_bridge_marker"].as_str().unwrap();
        let zh_phrase = fx["zh_p3_bridge_cn_phrase"].as_str().unwrap();

        for mode in [
            BeatMode::Single,
            BeatMode::Continue,
            BeatMode::Proactive,
            BeatMode::Silent,
            BeatMode::Double,
        ] {
            let turn = CurrentTurnInput {
                now: 100.0,
                user_text: if matches!(mode, BeatMode::Proactive | BeatMode::Continue) { "" } else { "hi" },
                beat_mode: mode,
                ..Default::default()
            };
            let run = |his_lang: Lang| {
                assemble_5layer_messages(&Assemble5LayerRequest {
                    her: &her,
                    his_lang,
                    caps: &caps,
                    slots: &slots,
                    epoch: &epoch,
                    card: &card,
                    user_understanding: &[],
                    requirements_her_text: &[],
                    relationship_stage: 2,
                    lived_attitudes: &[],
                    self_narrative: &[],
                    turn: &turn,
                    attention_focus_slots: None,
                    spatiotemporal_cues: Vec::new(),
                })
            };
            let zh = run(Lang::Zh);
            let en = run(Lang::En);
            let ja = run(Lang::Ja);

            assert_eq!(zh.system_l1, en.system_l1);
            assert_eq!(zh.system_l1, ja.system_l1);
            assert_eq!(zh.current_user_content, en.current_user_content);
            assert_eq!(en.current_user_content, ja.current_user_content);
            assert!(
                !zh.current_user_content.contains(zh_marker),
                "L5 must never contain retired Chinese P3 bridge marker on {mode:?}"
            );
            assert!(
                !zh.current_user_content.contains(zh_phrase),
                "L5 must never contain retired Chinese P3 prose on {mode:?}"
            );
        }
    }

    #[test]
    fn l5_pins_zero_ascii_symbolic_state_anchor_on_1_turn_and_200_turn_long_context() {
        let ctx = LocaleContext::new(Lang::Ja, Lang::Zh);
        let her = ctx.her();
        let mut flags = [false; 19];
        flags[CapabilityId::ScreenVision as usize] = true;
        flags[CapabilityId::AmbientAudio as usize] = true;
        let caps_daily = CapabilitySet::new(flags, empty_gate());
        let caps_doll = CapabilitySet::new(
            [false; 19],
            BodyCapabilityGate::from_flags(BodyGateFlags {
                doll_carrier: true,
                ..Default::default()
            }),
        );
        let slots = SensorySlotStore::default();
        let card = CharacterCardV6View {
            name: "Hana".into(),
            ..Default::default()
        };

        let mut epoch =
            ContextEpochState::new(ContextTier::Daily131K, Lang::Ja, "2026-12-30".into());

        // Turn 1 (short context)
        let t1 = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps_daily,
            slots: &slots,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &CurrentTurnInput {
                user_text: "hello",
                beat_mode: BeatMode::Single,
                now: 100.0,
                ..Default::default()
            },
            attention_focus_slots: None,
            spatiotemporal_cues: Vec::new(),
        });
        let daily_anchor = caps_daily.render_state_anchor(&her).into_string();
        assert!(!daily_anchor.bytes().any(|b| b.is_ascii()));
        assert!(t1.current_user_content.ends_with(&daily_anchor));

        // Simulate 200-turn long-context history
        for idx in 1..=200u32 {
            epoch.append_turn(HistoryTurn::new(HistoryTurnInput {
                event_id: Some(idx as i64),
                ts: 100.0 + (idx as f64) * 30.0,
                user_msg_content: format!("turn {idx} filler context"),
                assistant_raw_json: r#"{"inner_thought":"ok","voice":"ok"}"#.into(),
                memory_ids: Vec::new(),
                approx_tokens: 180,
                is_topic_boundary: false,
                is_epoch_head: idx == 1,
            }));
        }
        assert_eq!(epoch.turns.len(), 200);

        let t201_daily = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps_daily,
            slots: &slots,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &CurrentTurnInput {
                user_text: "turn 201",
                beat_mode: BeatMode::Single,
                now: 7000.0,
                ..Default::default()
            },
            attention_focus_slots: None,
            spatiotemporal_cues: Vec::new(),
        });
        assert!(!t201_daily.is_epoch_head);
        assert_eq!(t201_daily.messages.len(), 200 * 2 + 2);
        assert!(t201_daily.current_user_content.ends_with(&daily_anchor));

        let t201_doll = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps_doll,
            slots: &slots,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 3,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &CurrentTurnInput {
                user_text: "turn 201",
                beat_mode: BeatMode::Single,
                now: 7000.0,
                ..Default::default()
            },
            attention_focus_slots: None,
            spatiotemporal_cues: Vec::new(),
        });
        let doll_anchor = caps_doll.render_state_anchor(&her).into_string();
        assert!(!doll_anchor.bytes().any(|b| b.is_ascii()));
        assert_ne!(daily_anchor, doll_anchor);
        assert!(t201_doll.current_user_content.ends_with(&doll_anchor));
    }

    #[test]
    fn l5_sensory_and_spatiotemporal_cues_are_compact_pure_ja_without_telemetry_clutter() {
        use crate::core_types::slots::{
            AmbientSoundKind, EarbudStateKind, ExpressionKind, InputKind, PostureKind,
        };
        let ctx = LocaleContext::new(Lang::Ja, Lang::Zh);
        let her = ctx.her();
        let caps = CapabilitySet::new([false; 19], empty_gate());
        let epoch = ContextEpochState::new(ContextTier::Daily131K, Lang::Ja, "2026-12-30".into());
        let card = CharacterCardV6View {
            name: "Hana".into(),
            ..Default::default()
        };
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/snapshot.json")).unwrap();
        let mut slots = SensorySlotStore::new();
        slots.set(SlotId::InputMode, SlotValue::InputMode(InputKind::Voice), 100.0);
        slots.set(
            SlotId::CameraScene,
            SlotValue::CameraScene {
                description: "desk".into(),
            },
            100.0,
        );
        slots.set(
            SlotId::MicroExpr,
            SlotValue::MicroExpr(ExpressionKind::SilentSmile),
            100.0,
        );
        slots.set(
            SlotId::AmbientSound,
            SlotValue::AmbientSounds(vec![AmbientSoundKind::Rain]),
            100.0,
        );
        slots.set(
            SlotId::HeadPosture,
            SlotValue::HeadPosture {
                posture: PostureKind::Sitting,
                secs: 600,
            },
            100.0,
        );
        slots.set(
            SlotId::Earbud,
            SlotValue::Earbud(EarbudStateKind::Connected),
            100.0,
        );

        let all_st_cues = vec![
            SpatiotemporalCue::AmbientDarkening { mins: 45 },
            SpatiotemporalCue::ProlongedStillPosture { mins: 90 },
            SpatiotemporalCue::DesktopContinuousDwell { mins: 60 },
            SpatiotemporalCue::PcAudioLoop { mins: 30 },
            SpatiotemporalCue::PcAudioProlongedSilence { mins: 20 },
            SpatiotemporalCue::VoiceFatiguePersistence { count: 3, mins: 25 },
        ];
        for cue in &all_st_cues {
            let line = render_spatiotemporal_cue(&her, cue);
            assert!(
                !line.bytes().any(|b| b.is_ascii_alphabetic()),
                "spatiotemporal cue must contain zero ASCII letters: {line:?}"
            );
            assert!(
                !line.contains(fx["ja_telemetry_elapsed"].as_str().unwrap()),
                "spatiotemporal cue must not use raw telemetry elapsed wording: {line:?}"
            );
        }

        let out = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &slots,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &CurrentTurnInput {
                user_text: "hi",
                beat_mode: BeatMode::Single,
                now: 120.0,
                ..Default::default()
            },
            attention_focus_slots: None,
            spatiotemporal_cues: all_st_cues,
        });
        assert!(
            !out.current_user_content.contains(fx["ja_camera_jargon"].as_str().unwrap()),
            "L5 camera slot must avoid hardware jargon: {}",
            out.current_user_content
        );
        assert!(
            !out.current_user_content.contains(fx["ja_input_method_jargon"].as_str().unwrap()),
            "L5 input_mode slot must avoid telemetry label: {}",
            out.current_user_content
        );
    }

    #[test]
    fn character_card_from_profile_handles_missing_her_lang_as_ja() {
        let profile = json!({
            "runtime_persona": {
                "summary": "warm partner",
                "tags": {
                    "personality": ["gentle"]
                }
            }
        });
        let card = CharacterCardV6View::from_profile("Hana", "you", "dear", &profile);
        assert_eq!(card.name, "Hana");
        assert_eq!(card.summary, "warm partner");
        assert_eq!(card.personality, vec!["gentle"]);
        let ctx = LocaleContext::new(Lang::Ja, Lang::Zh);
        let rendered = card.render_l3(&ctx.her(), false);
        assert!(rendered.contains("name: Hana"));
        assert!(rendered.contains("address: you"));
    }

    #[test]
    fn assemble_5layer_kv_prefix_is_byte_stable_and_ja_has_zero_chinese_leak() {
        let ctx_ja = LocaleContext::new(Lang::Ja, Lang::Zh);
        let her_ja = ctx_ja.her();
        let caps = CapabilitySet::new([false; 19], empty_gate());
        let mut slots = SensorySlotStore::default();
        slots.set(
            SlotId::FgWindow,
            SlotValue::FgWindow {
                app: "code.exe".into(),
                title: "Code".into(),
            },
            100.0,
        );
        let mut epoch =
            ContextEpochState::new(ContextTier::Daily131K, Lang::Ja, "2026-12-23".into());
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/snapshot.json")).unwrap();
        let ja_name = fx["ja_name"].as_str().unwrap();
        let ja_mem_7 = fx["ja_mem_7"].as_str().unwrap();
        let ja_mem_8 = fx["ja_mem_8"].as_str().unwrap();
        let card = CharacterCardV6View {
            name: ja_name.into(),
            initial_address: fx["ja_initial_address"].as_str().unwrap().into(),
            intimate_address: fx["ja_intimate_address"].as_str().unwrap().into(),
            personality: vec![fx["ja_personality"].as_str().unwrap().into()],
            ..Default::default()
        };

        let turn1 = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her_ja,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &slots,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &CurrentTurnInput {
                user_text: fx["ja_turn1_user"].as_str().unwrap(),
                recalled_memories: &[(7, ja_mem_7.into())],
                beat_mode: BeatMode::Single,
                now: 100.0,
                ..Default::default()
            },
            attention_focus_slots: None,
            spatiotemporal_cues: Vec::new(),
        });
        assert!(turn1.is_epoch_head);
        assert!(!turn1.messages[0].1.contains(fx["zh_you_are"].as_str().unwrap()));
        assert!(!turn1.messages[0].1.contains(fx["zh_her_tag"].as_str().unwrap()));
        assert!(turn1.messages[0].1.contains(ja_name));
        assert_eq!(turn1.emitted_memory_ids, vec![7]);

        for &(slot, rev) in &turn1.emitted_revisions {
            epoch.record_emitted_rev(slot, rev);
        }
        epoch.append_turn(HistoryTurn::new(HistoryTurnInput {
            event_id: Some(1),
            ts: 100.0,
            user_msg_content: turn1.current_user_content.clone(),
            assistant_raw_json: fx["ja_turn1_reply"].as_str().unwrap().into(),
            memory_ids: turn1.emitted_memory_ids.clone(),
            approx_tokens: approx_token_count(&turn1.current_user_content) + 20,
            is_topic_boundary: false,
            is_epoch_head: true,
        }));

        let turn2 = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her_ja,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &slots,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &CurrentTurnInput {
                user_text: fx["ja_turn2_user"].as_str().unwrap(),
                recalled_memories: &[(7, ja_mem_7.into()), (8, ja_mem_8.into())],
                beat_mode: BeatMode::Single,
                now: 120.0,
                ..Default::default()
            },
            attention_focus_slots: None,
            spatiotemporal_cues: Vec::new(),
        });
        assert!(!turn2.is_epoch_head);
        assert_eq!(turn2.messages[0].1, turn1.messages[0].1);
        assert_eq!(turn2.messages[1].1, turn1.messages[1].1);
        assert!(turn2.emitted_revisions.is_empty());
        assert_eq!(turn2.emitted_memory_ids, vec![8]);
        assert!(turn2.current_user_content.contains(ja_mem_8));
        assert!(!turn2.current_user_content.contains(ja_mem_7));
    }

    #[test]
    fn sanitize_normalizes_control_chars_without_regex_word_filtering() {
        assert!(!has_prompt_injection_pattern("hello\nworld"));
        let cleaned = sanitize_untrusted_external_text("hello\n\t  world\r\nagain");
        assert_eq!(cleaned, "hello world again");
    }

    #[test]
    fn l1_never_carries_a_host_stop_entry_for_any_carrier() {
        let ctx = LocaleContext::new(Lang::En, Lang::En);
        let slots = SensorySlotStore::default();
        let epoch = ContextEpochState::new(ContextTier::Daily131K, Lang::En, "2026-12-23".into());
        let card = CharacterCardV6View {
            name: "Kai".into(),
            ..Default::default()
        };
        let mut audio_flags = [false; 19];
        audio_flags[CapabilityId::AudioIntimate as usize] = true;
        let mut doll_flags = [false; 19];
        doll_flags[CapabilityId::DollCarrier as usize] = true;
        for caps in [
            CapabilitySet::new([false; 19], empty_gate()),
            CapabilitySet::new(
                audio_flags,
                BodyCapabilityGate::from_flags(BodyGateFlags {
                    audio_intimate: true,
                    ..Default::default()
                }),
            ),
            CapabilitySet::new(
                doll_flags,
                BodyCapabilityGate::from_flags(BodyGateFlags {
                    doll_carrier: true,
                    ..Default::default()
                }),
            ),
        ] {
            let a = assemble_5layer_messages(&Assemble5LayerRequest {
                her: &ctx.her(),
                his_lang: Lang::En,
                caps: &caps,
                slots: &slots,
                epoch: &epoch,
                card: &card,
                user_understanding: &[],
                requirements_her_text: &[],
                relationship_stage: 2,
                lived_attitudes: &[],
                self_narrative: &[],
                turn: &CurrentTurnInput {
                    user_text: "hi",
                    now: 1.0,
                    ..Default::default()
                },
                attention_focus_slots: None,
                spatiotemporal_cues: Vec::new(),
            });
            assert!(!a.system_l1.contains("oral=\"none\""));
            assert!(!a.system_l1.contains("hand=\"none\""));
        }
    }

    #[test]
    fn note_correction_marks_disputed_and_misheard() {
        let db = Database::open(":memory:").unwrap();
        let u1 = db
            .add_event(
                "user",
                "orig",
                "master",
                Some(100.0),
                json!({"input_type": "voice"}).as_object().unwrap().clone(),
            )
            .unwrap();
        let u2 = db
            .add_event("user", "wrong", "master", Some(110.0), Default::default())
            .unwrap();
        assert!(note_correction(&db, u2, Correction::Transcript(u1)));
        assert_eq!(db.event(u1).unwrap().meta["misheard"], u2);
    }

    #[test]
    fn audio_intimate_limits_open_only_when_explicitly_active() {
        let daily = TurnContext::default();
        assert!(!daily.body_limits().audio_intimate);

        let active = || {
            TurnContext::default().with_body_limits(BodyCarrierLimits {
                audio_intimate_active: true,
                ..Default::default()
            })
        };
        assert!(active().body_limits().audio_intimate);
        assert!(
            !active()
                .with_body_limits(BodyCarrierLimits {
                    doll_carrier: true,
                    audio_intimate_active: true,
                    ..Default::default()
                })
                .body_limits()
                .audio_intimate
        );
        let mut first = active();
        first.first_meeting = true;
        assert!(!first.body_limits().audio_intimate);
    }

    #[test]
    fn intimate_address_activates_at_stage_2_matching_relationship_ssot() {
        let ctx = LocaleContext::new(Lang::En, Lang::En);
        let caps = CapabilitySet::new([false; 19], empty_gate());
        let slots = SensorySlotStore::default();
        let epoch = ContextEpochState::new(ContextTier::Daily131K, Lang::En, "2026-12-23".into());
        let card = CharacterCardV6View {
            name: "Kai".into(),
            initial_address: "INIT_ADDR".into(),
            intimate_address: "INTM_ADDR".into(),
            ..Default::default()
        };
        let turn = CurrentTurnInput {
            user_text: "hi",
            now: 1.0,
            ..Default::default()
        };
        let s1 = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &ctx.her(),
            his_lang: Lang::En,
            caps: &caps,
            slots: &slots,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 1,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &turn,
            attention_focus_slots: None,
            spatiotemporal_cues: Vec::new(),
        });
        let s2 = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &ctx.her(),
            his_lang: Lang::En,
            caps: &caps,
            slots: &slots,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &turn,
            attention_focus_slots: None,
            spatiotemporal_cues: Vec::new(),
        });
        assert!(s1.system_l3.contains("INIT_ADDR"));
        assert!(!s1.system_l3.contains("INTM_ADDR"));
        assert!(s2.system_l3.contains("INTM_ADDR"));
    }

    #[test]
    fn clock_anchor_renders_natural_day_periods_for_all_hours() {
        let tz = FixedOffset::east_opt(8 * 3600).unwrap();
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/snapshot.json")).unwrap();
        for case in fx["day_periods"].as_array().unwrap() {
            let hour = case[0].as_u64().unwrap() as u32;
            let dt = tz.with_ymd_and_hms(2026, 12, 23, hour, 15, 0).unwrap();
            for lang in [Lang::Zh, Lang::Ja, Lang::En] {
                let ctx = LocaleContext::new(lang, lang);
                let expected = ctx.her().text(day_period_key(hour)).into_string();
                let out = format_clock_anchor(&ctx.her(), &dt);
                assert!(out.contains(&format!("{hour:02}:15")));
                assert!(!expected.is_empty());
                assert!(out.contains(&expected));
            }
        }
    }

    #[test]
    fn intimacy_mutual_slot_renders_only_when_active_without_duplication() {
        let ctx = LocaleContext::new(Lang::Ja, Lang::Zh);
        let her = ctx.her();
        let caps = CapabilitySet::new([false; 19], empty_gate());
        let epoch = ContextEpochState::new(ContextTier::Daily131K, Lang::Ja, "2026-12-23".into());
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/snapshot.json")).unwrap();
        let card = CharacterCardV6View {
            name: fx["ja_name"].as_str().unwrap().into(),
            ..Default::default()
        };
        let marker = her
            .text(wife_i18n::PromptKey::IntimacyMutualSignal)
            .into_string();
        let mutual_word = her
            .text(wife_i18n::PromptKey::IntimacyMutual)
            .into_string();

        let daily = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &SensorySlotStore::default(),
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 3,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &CurrentTurnInput {
                user_text: fx["zh_are_you_there"].as_str().unwrap(),
                now: 100.0,
                ..Default::default()
            },
            attention_focus_slots: None,
            spatiotemporal_cues: Vec::new(),
        });
        assert!(!daily.current_user_content.contains(&marker));
        assert!(!daily.current_user_content.contains(&mutual_word));

        let mutual = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &SensorySlotStore::default(),
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 3,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &CurrentTurnInput {
                user_text: fx["zh_mm"].as_str().unwrap(),
                intimacy_mutual: true,
                now: 100.0,
                ..Default::default()
            },
            attention_focus_slots: None,
            spatiotemporal_cues: Vec::new(),
        });
        assert!(mutual.current_user_content.contains(&marker));

        let mut with_slot = SensorySlotStore::default();
        with_slot.set(
            SlotId::IntimatePhase,
            SlotValue::IntimatePhase {
                phase: IntimacyPhaseKind::Mutual,
                experience: ExperienceLevel::L1,
            },
            100.0,
        );
        let dedup = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &with_slot,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 3,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &CurrentTurnInput {
                user_text: fx["zh_mm"].as_str().unwrap(),
                intimacy_mutual: true,
                now: 100.0,
                ..Default::default()
            },
            attention_focus_slots: None,
            spatiotemporal_cues: Vec::new(),
        });
        assert!(dedup.current_user_content.contains(&mutual_word));
        assert!(!dedup.current_user_content.contains(&marker));
    }

    #[test]
    fn format_memory_for_l5_preserves_timestamp_provenance_and_emotion() {
        let m = json!({
            "content": "He loved the late-night ramen",
            "at": "2d_ago",
            "where": "desktop",
            "media": "image",
            "emotion_name": "happy",
            "felt_note": "warm evening"
        });
        let rendered = format_memory_for_l5(&m);
        assert!(rendered.contains("2d_ago"));
        assert!(rendered.contains("desktop"));
        assert!(rendered.contains("[image]"));
        assert!(rendered.contains("happy: warm evening"));
        assert!(rendered.contains("He loved the late-night ramen"));
    }

    #[test]
    fn l3_lived_attitudes_and_self_narrative_headers_are_localized() {
        use crate::domain::lived_attitudes::LivedAttitude;
        use wife_i18n::{Lang, LocaleContext, PromptKey};

        let att = LivedAttitude {
            id: 1,
            target: "cave_spider".into(),
            target_key: "cave_spider".into(),
            exposure_count: 3,
            arousal_intensity: 0.42,
            valence_bias: -0.2,
            dominant_emotion: "scared".into(),
            attitude_summary: "startling at first, calmer now".into(),
            source_event_ids: vec![10],
            embedding: None,
            created_at: 100.0,
            updated_at: 200.0,
        };
        let caps = CapabilitySet::default();
        let slots = SensorySlotStore::new();
        let card = CharacterCardV6View::default();

        for lang in Lang::ALL {
            let epoch = ContextEpochState::new(
                crate::domain::context_epoch::ContextTier::Daily131K,
                lang,
                "2026-12-28".into(),
            );
            let ctx = LocaleContext::new(lang, lang);
            let her = ctx.her();
            let att_line = format_lived_attitude(&her, &att);
            assert!(
                !att_line.contains("arousal=") && !att_line.contains("count="),
                "raw English key leaked for {lang:?}: {att_line}"
            );
            assert!(att_line.contains("cave_spider"));
            assert!(att_line.contains(her.text(FeelingId::Scared.prompt_key()).as_str()));

            let narrative = vec!["stayed up watching rain".to_string()];
            let attitudes = vec![att_line];
            let assembled = assemble_5layer_messages(&Assemble5LayerRequest {
                her: &her,
                his_lang: lang,
                caps: &caps,
                slots: &slots,
                epoch: &epoch,
                card: &card,
                user_understanding: &[],
                requirements_her_text: &[],
                relationship_stage: 2,
                lived_attitudes: &attitudes,
                self_narrative: &narrative,
                turn: &CurrentTurnInput {
                    user_text: "hi",
                    now: 250.0,
                    ..Default::default()
                },
                attention_focus_slots: None,
                spatiotemporal_cues: Vec::new(),
            });
            let sys = &assembled.messages[0].1;
            let exp_att_hdr = format!("[{}]", her.text(PromptKey::SectionLivedAttitudes));
            let exp_nar_hdr = format!("[{}]", her.text(PromptKey::SectionSelfNarrative));
            assert!(sys.contains(&exp_att_hdr), "missing {exp_att_hdr} for {lang:?}");
            assert!(sys.contains(&exp_nar_hdr), "missing {exp_nar_hdr} for {lang:?}");
            assert!(
                !sys.contains("[lived_attitudes]") && !sys.contains("[self_narrative]"),
                "raw English L3 header leaked for {lang:?}"
            );
        }
    }

    #[test]
    fn l5_dynamic_attention_focus_prunes_background_slots_and_preserves_l1_bytes() {
        use crate::core_types::slots::{EarbudStateKind, InputKind, StepsActivity};
        let ctx = LocaleContext::new(Lang::Ja, Lang::Zh);
        let her = ctx.her();
        let caps = CapabilitySet::new([false; 19], empty_gate());
        let epoch = ContextEpochState::new(ContextTier::Daily131K, Lang::Ja, "2026-12-28".into());
        let card = CharacterCardV6View {
            name: "Yuki".into(),
            ..Default::default()
        };
        let mut slots = SensorySlotStore::new();
        slots.set(SlotId::InputMode, SlotValue::InputMode(InputKind::Voice), 100.0);
        slots.set(
            SlotId::CameraScene,
            SlotValue::CameraScene {
                description: "sitting at desk".into(),
            },
            100.0,
        );
        slots.set(
            SlotId::Steps,
            SlotValue::Steps {
                steps: 2000,
                activity: StepsActivity::Sedentary,
            },
            100.0,
        );
        slots.set(
            SlotId::Earbud,
            SlotValue::Earbud(EarbudStateKind::Connected),
            100.0,
        );

        let turn = CurrentTurnInput {
            user_text: "hi",
            beat_mode: BeatMode::Single,
            now: 120.0,
            ..Default::default()
        };
        let full = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &slots,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &turn,
            attention_focus_slots: None,
            spatiotemporal_cues: Vec::new(),
        });
        let focused = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &slots,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &turn,
            attention_focus_slots: Some(vec![SlotId::InputMode, SlotId::CameraScene]),
            spatiotemporal_cues: vec![SpatiotemporalCue::AmbientDarkening { mins: 25 }],
        });

        // L1 and system prompt remain byte-for-byte identical.
        assert_eq!(full.system_l1, focused.system_l1);
        assert_eq!(full.messages[0].1, focused.messages[0].1);

        // Full mode emits all 4 valid slots; focused mode emits ONLY InputMode + CameraScene.
        assert_eq!(full.emitted_revisions.len(), 4);
        let focused_ids: Vec<SlotId> = focused.emitted_revisions.iter().map(|(id, _)| *id).collect();
        assert_eq!(focused_ids, vec![SlotId::InputMode, SlotId::CameraScene]);
        assert!(focused.current_user_content.contains("sitting at desk"));
        let expected_cue = render_spatiotemporal_cue(&her, &SpatiotemporalCue::AmbientDarkening { mins: 25 });
        assert!(focused.current_user_content.contains(&expected_cue));
        assert!(!focused.current_user_content.contains("2000"));
    }

    #[test]
    fn l5_humanized_slots_have_zero_raw_numbers_and_deduplicate_spatiotemporal_overlap() {
        use crate::core_types::slots::{
            PostureKind, SleepPhaseKind, SleepVoiceMode, StepsActivity, WorkoutKind,
        };
        let ctx = LocaleContext::new(Lang::Ja, Lang::Zh);
        let her = ctx.her();
        let caps = CapabilitySet::new([false; 19], empty_gate());
        let epoch = ContextEpochState::new(ContextTier::Daily131K, Lang::Ja, "2026-12-30".into());
        let card = CharacterCardV6View {
            name: "Hana".into(),
            ..Default::default()
        };

        let sample_slots = [
            SlotValue::HeadPosture { posture: PostureKind::Sitting, secs: 3600 },
            SlotValue::BackAfter { secs: 2400 },
            SlotValue::PcRhythm { mins: 45, secs: 12, switches: 4 },
            SlotValue::PcRhythm { mins: 10, secs: 2, switches: 10 },
            SlotValue::SleepRest { hours: 4.5 },
            SlotValue::SleepRest { hours: 6.0 },
            SlotValue::SleepRest { hours: 7.5 },
            SlotValue::SleepRest { hours: 10.0 },
            SlotValue::Steps { steps: 3200, activity: StepsActivity::Sedentary },
            SlotValue::Workout { mins: 40, kind: WorkoutKind::Running },
            SlotValue::MovingAway { meters: 6.5 },
            SlotValue::StairsClimbed { floors: 4 },
            SlotValue::SleepCompanion {
                mins: 55,
                sound: SleepVoiceMode::Whisper,
                phase: SleepPhaseKind::P2,
            },
        ];
        for val in &sample_slots {
            let rendered = render_slot_value(&her, val).into_string();
            assert!(
                !rendered.bytes().any(|b| b.is_ascii_digit()),
                "humanized slot must not expose raw dashboard digits: {rendered:?}"
            );
        }

        let mut slots = SensorySlotStore::new();
        slots.set(
            SlotId::HeadPosture,
            SlotValue::HeadPosture { posture: PostureKind::Sitting, secs: 1800 },
            100.0,
        );
        slots.set(
            SlotId::PcRhythm,
            SlotValue::PcRhythm { mins: 50, secs: 3, switches: 2 },
            100.0,
        );

        let turn = CurrentTurnInput {
            user_text: "hi",
            beat_mode: BeatMode::Single,
            now: 120.0,
            ..Default::default()
        };
        let deduped = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &slots,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &turn,
            attention_focus_slots: None,
            spatiotemporal_cues: vec![
                SpatiotemporalCue::ProlongedStillPosture { mins: 60 },
                SpatiotemporalCue::DesktopContinuousDwell { mins: 50 },
            ],
        });
        assert!(
            !deduped.emitted_revisions.iter().any(|(id, _)| *id == SlotId::HeadPosture),
            "ProlongedStillPosture must suppress redundant HeadPosture"
        );
        assert!(
            !deduped.emitted_revisions.iter().any(|(id, _)| *id == SlotId::PcRhythm),
            "DesktopContinuousDwell must suppress steady PcRhythm"
        );

        // Pause or restless switching adds distinct info -> keep PcRhythm alongside dwell cue.
        slots.set(
            SlotId::PcRhythm,
            SlotValue::PcRhythm { mins: 50, secs: 15, switches: 2 },
            110.0,
        );
        let kept_pause = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &slots,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &turn,
            attention_focus_slots: None,
            spatiotemporal_cues: vec![SpatiotemporalCue::DesktopContinuousDwell { mins: 50 }],
        });
        assert!(
            kept_pause.emitted_revisions.iter().any(|(id, _)| *id == SlotId::PcRhythm),
            "PcRhythm with pause (secs>=10) must be kept alongside DesktopContinuousDwell"
        );

        slots.set(
            SlotId::PcRhythm,
            SlotValue::PcRhythm { mins: 20, secs: 1, switches: 9 },
            115.0,
        );
        let kept_restless = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &slots,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &turn,
            attention_focus_slots: None,
            spatiotemporal_cues: vec![SpatiotemporalCue::DesktopContinuousDwell { mins: 50 }],
        });
        assert!(
            kept_restless.emitted_revisions.iter().any(|(id, _)| *id == SlotId::PcRhythm),
            "PcRhythm with restless switches (>=8) must be kept alongside DesktopContinuousDwell"
        );
    }
}
