//! Layer 3 sole 5-layer KV-cache-optimal prompt assembler and structured turn context builder.
//! Imports ONLY Layers 0-2 (`core_types`, `storage`, `domain`); zero Layer 3 sibling imports.

use crate::core_types::capability::CapabilitySet;
use crate::core_types::emotion_constants::FeelingId;
use crate::core_types::policy::PreferencePolicy;
use crate::core_types::protocol::RUNAWAY_MAX_TOKENS;
use crate::core_types::spec::MindSpec;
use crate::domain::emotions::{leaning, Leanings};
pub use crate::domain::lived_attitudes::{
    format_lived_attitude, render_active_attitudes, render_active_attitudes_for_locale,
};
use crate::domain::presence::{desktop_event, presence, PresenceQuery};
use crate::storage::db::{Database, EventRow, EventSourceTable};
use serde_json::{json, Value};
use std::sync::Arc;

pub use crate::core_types::clock::{
    absolute_title, ago, clock_str, date_str, day_period_key, day_str, format_clock_anchor,
    instant_rank, now_secs, render_timeline_line, run_started, should_emit_time_anchor, span,
    TimelineItem,
};
pub use crate::core_types::protocol::{BeatMode, GO_ON};
pub use crate::core_types::sanitize::{
    approx_token_count, field_str, input_label, program_label, sanitize_untrusted_external_text,
};

fn snapshot_spec() -> &'static crate::core_types::spec::SnapshotSpec {
    &MindSpec::global().snapshot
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
    let src_table = match table {
        "memories" => EventSourceTable::Memories,
        "preferences" => EventSourceTable::Preferences,
        "threads" => EventSourceTable::Threads,
        _ => return String::new(),
    };
    let Some(ev) = db.event_source_of(src_table, row_id).and_then(|id| db.event(id)) else {
        return String::new();
    };
    if ev.kind == "user" {
        if let Some(ch) = ev.meta.get("channel").and_then(|v| v.as_str()) {
            if !ch.is_empty() && !matches!(ch, "text" | "voice" | "spotlight" | "desktop") {
                return ch.to_string();
            }
        }
    }
    doing_at(db, ev.at, ev.at - snapshot_spec().scene_within_secs)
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
    let allowed = PreferencePolicy::from_db(db).sees_screen;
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
    !db.has_desktop_self_event_since(req.now - req.greet_after)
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
    pub beat_mode: BeatMode,
    pub now: f64,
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

pub fn render_system_message(
    req: &SystemPromptInput<'_>,
) -> crate::cognition::input_assembler::BrainSystemPrompt {
    use crate::cognition::input_assembler::{BrainSystemInput, InputAssembler};
    use crate::core_types::slots::SenseSlotStore;

    let slot_store = SenseSlotStore::from_capabilities(req.caps);
    InputAssembler::render_system(&BrainSystemInput {
        her: req.her,
        caps: req.caps,
        slots: &slot_store,
        episodic_bridge: req.episodic_bridge,
        card: req.card,
        user_understanding: req.user_understanding,
        requirements_her_text: req.requirements_her_text,
        relationship_stage: req.relationship_stage,
        lived_attitudes: req.lived_attitudes,
        self_narrative: req.self_narrative,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cognition::listening::{note_correction, Correction};
    use chrono::{FixedOffset, TimeZone};
    use wife_i18n::{Lang, LocaleContext};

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
        let ctx = LocaleContext::new(Lang::Zh);
        let rendered = card.render_l3(&ctx.her(), false);
        assert!(rendered.contains("name: Hana"));
        assert!(rendered.contains("address: you"));
    }

    #[test]
    fn sanitize_normalizes_control_chars_without_regex_word_filtering() {
        assert_eq!(sanitize_untrusted_external_text("hello\nworld"), "hello world");
        let cleaned = sanitize_untrusted_external_text("hello\n\t  world\r\nagain");
        assert_eq!(cleaned, "hello world again");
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
    fn clock_anchor_renders_natural_day_periods_for_all_hours() {
        let tz = FixedOffset::east_opt(8 * 3600).unwrap();
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/snapshot.json")).unwrap();
        for case in fx["day_periods"].as_array().unwrap() {
            let hour = case[0].as_u64().unwrap() as u32;
            let dt = tz.with_ymd_and_hms(2026, 12, 23, hour, 15, 0).unwrap();
            for lang in [Lang::Zh, Lang::Ja, Lang::En] {
                let ctx = LocaleContext::new(lang);
                let view = ctx.for_lang(lang);
                let expected = view.text(day_period_key(hour)).into_string();
                let out = format_clock_anchor(&view, &dt);
                assert!(out.contains(&format!("{hour:02}:15")));
                assert!(!expected.is_empty());
                assert!(out.contains(&expected));
            }
        }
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
}
