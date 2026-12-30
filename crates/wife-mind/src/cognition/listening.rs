use serde_json::{json, Value};
use std::collections::HashMap;
use wife_i18n::{HerLocale, Lang, LocaleContext, PromptKey};

use crate::cognition::reflection::recheck_portrait_source;
use crate::cognition::sense_assembler::{SenseAssembleRequest, SenseAssembler};
use crate::cognition::snapshot::memory_note_line;
use crate::core_types::clock::{now_secs, TimelineItem};
use crate::core_types::protocol::{task_object, RUNAWAY_MAX_CHARS};
use crate::core_types::provenance::VerifiedOwnerUtterance;
use crate::core_types::sanitize::{input_label, sanitize_untrusted_external_text};
use crate::core_types::slots::SenseSlotStore;
use crate::core_types::spec::MindSpec;
use crate::domain::daily_slices;
use crate::domain::emotions::{EmotionEvent, Emotions};
use crate::domain::memory::{HippocampalHints, Memory, SupersedeRequest};
use crate::domain::threads::{planned_time, Threads};
use crate::storage::db::Database;

pub use crate::core_types::protocol::TurnSignals;

/// Synchronous tool query intent extracted online before reply generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncToolIntent {
    Calculate,
    Search,
    Operate,
    Screen,
}

/// Asynchronous errand / note intent extracted online for post-turn or background handling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsyncErrandIntent {
    Fact,
    Request,
    Plan,
    Promise,
    Resolve,
}

/// Lightweight online turn signals parsed from Listen output:
/// correction / immediate emotion / `sync_tool_intent` / `async_errand_intent`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnlineTurnSignals {
    pub correction: Option<Correction>,
    pub immediate_emotion: Option<String>,
    pub sync_tool_intent: Option<SyncToolIntent>,
    pub async_errand_intent: Option<AsyncErrandIntent>,
    pub turn_signals: TurnSignals,
}

/// Extracts typed online turn signals from a validated Listen JSON payload.
pub fn extract_online_turn_signals(got: &Value) -> OnlineTurnSignals {
    let leave = got["leave"].as_str().unwrap_or("no");
    let turn_signals = TurnSignals {
        quiet: got["quiet"] == "always" || got["agreed_quiet"] == true,
        resume_voice: got["resume_voice"] == true,
        left: leave != "no" && LEAVE.contains(&leave),
        he_sleeps: leave == "sleep",
        she_sleeps: got["she_sleeps"] == true,
        intervention: match got["intervention"].as_str() {
            Some("allow") => Some(true),
            Some("deny") => Some(false),
            _ => None,
        },
    };

    let correction = if got["dispute"] == true {
        match got.get("misheard_id").and_then(Value::as_str) {
            None | Some("") => Some(Correction::LastReply),
            Some(key) => key
                .strip_prefix('E')
                .and_then(|v| v.parse::<i64>().ok())
                .map(Correction::Transcript),
        }
    } else {
        None
    };

    let immediate_emotion = got
        .get("feeling_impact")
        .and_then(Value::as_str)
        .filter(|&f| f != "none" && FEELINGS.contains(&f))
        .map(str::to_string);

    let sync_tool_intent = match (
        got["intent"].as_str().unwrap_or("other"),
        got["action_need"].as_str().unwrap_or("none"),
    ) {
        ("calculate", _) => Some(SyncToolIntent::Calculate),
        ("screen", _) => Some(SyncToolIntent::Screen),
        (_, "search") => Some(SyncToolIntent::Search),
        (_, "operate") => Some(SyncToolIntent::Operate),
        _ => None,
    };

    let async_errand_intent = match got["note_kind"].as_str().unwrap_or("none") {
        "fact" => Some(AsyncErrandIntent::Fact),
        "request" => Some(AsyncErrandIntent::Request),
        "plan" => Some(AsyncErrandIntent::Plan),
        _ if got["promise"].is_object() => Some(AsyncErrandIntent::Promise),
        _ if got["resolve"].as_array().is_some_and(|a| !a.is_empty()) => {
            Some(AsyncErrandIntent::Resolve)
        }
        _ => None,
    };

    OnlineTurnSignals {
        correction,
        immediate_emotion,
        sync_tool_intent,
        async_errand_intent,
        turn_signals,
    }
}

/// Clean canonical input for online Listen scene rendering: strictly takes
/// `SenseSlotStore` + `VerifiedOwnerUtterance` (ZERO `TurnContext` or `notes` backdoor!).
pub struct ListenSceneInput<'a> {
    pub utterance: &'a VerifiedOwnerUtterance,
    pub event_id: Option<i64>,
    pub slots: &'a SenseSlotStore,
    pub her: &'a HerLocale<'a>,
    pub now_label: &'a str,
    pub now: f64,
    pub timeline: &'a [TimelineItem],
    pub memories: &'a [Value],
    pub preferences: &'a [String],
    pub open_threads: &'a [Value],
    pub unsure: bool,
}

/// Corrections accept only structured targets emitted by Listening. Without an explicit correction,
/// no historical event is marked disputed or misheard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Correction {
    LastReply,
    Transcript(i64),
}

/// Cross-table domain cascade for marking a voice transcript misheard or disputing the last reply
/// (DB transaction + daily slices retraction + portrait recheck + replacement notice).
pub fn note_correction(db: &Database, event_id: i64, target: Correction) -> bool {
    let Some(his) = db.verified_owner_event(event_id) else {
        return false;
    };
    let from = his.at - MindSpec::global().snapshot.corrected_within_secs;
    let previous = |before: i64| {
        db.previous_dialogue_event_before(before)
            .filter(|e| (from..=his.at).contains(&e.at))
    };
    let Some(last) = previous(event_id) else {
        return false;
    };
    let first = if last.kind == "self" && last.meta["follow_beat"] == true {
        let Some(main) = previous(last.id) else {
            return false;
        };
        if main.kind != "self"
            || main.meta["follow_beat"] == true
            || last.meta["turn_id"].as_i64().is_none()
            || ["turn_id", "channel", "session"]
                .iter()
                .any(|key| main.meta[*key] != last.meta[*key])
        {
            return false;
        }
        main
    } else {
        last.clone()
    };
    let line = match target {
        Correction::LastReply => {
            if last.kind != "self" {
                return false;
            }
            if db.mark_self_events_disputed(first.id, last.id, event_id) == 0 {
                return false;
            }
            last
        }
        Correction::Transcript(id) => {
            if first.meta["proactive"] == true {
                return false;
            }
            let spoken = if first.kind == "user" {
                first
            } else {
                let Some(spoken) = previous(first.id) else {
                    return false;
                };
                spoken
            };
            if id != spoken.id
                || spoken.kind != "user"
                || spoken.speaker != "master"
                || !spoken.voice_input()
                || !db.mark_misheard_db_rows(id, &his)
            {
                return false;
            }
            daily_slices::retract_transcript(db, id);
            recheck_portrait_source(db, id, his.at);
            spoken
        }
    };
    db.note_replacement(&format!("E{}", line.id), &line.text, &his.text, Some(his.at));
    true
}

pub struct ListenApplyRequest<'a> {
    pub db: &'a Database,
    pub memory: &'a Memory,
    pub emotions: &'a Emotions,
    pub threads: &'a Threads,
    pub tz_offset_secs: i32,
    pub got: &'a Value,
    pub text: &'a str,
    pub event_id: Option<i64>,
    pub now: Option<f64>,
    pub hands: bool,
}

pub const TIMELINE_LINES: usize = 64;

pub const LEAVE: [&str; 5] = ["no", "short", "hours", "half_day", "sleep"];
pub const QUIET: [&str; 5] = ["no", "always", "gaming", "video", "busy"];
pub const FEELINGS: [&str; 8] = [
    "none",
    "affection",
    "intimate",
    "praise",
    "scold",
    "unwell",
    "apology",
    "spoil",
];
pub const CONFIRMED: [&str; 1] = ["spoil"];
pub const TAKEN: [&str; 5] = ["affection", "intimate", "praise", "unwell", "apology"];

pub fn system_prompt_with_locale(
    locale_ctx: &LocaleContext,
    his_lang: Lang,
    intimate_active: bool,
) -> String {
    let view = locale_ctx.for_lang(his_lang);
    let mut text = view.text(PromptKey::AuxListen).into_string();
    if intimate_active {
        text.push('\n');
        text.push_str(view.text(PromptKey::AuxListenFeedback).as_str());
    }
    text
}

pub fn system_prompt(his_lang: Lang, intimate_active: bool) -> String {
    let ctx = LocaleContext::new(his_lang);
    system_prompt_with_locale(&ctx, his_lang, intimate_active)
}

pub fn feedback_messages(prompt: String, active: bool) -> Vec<(String, String)> {
    feedback_messages_for_lang(Lang::Zh, prompt, active)
}

pub fn feedback_messages_with_locale(
    locale_ctx: &LocaleContext,
    his_lang: Lang,
    prompt: String,
    active: bool,
) -> Vec<(String, String)> {
    let mut out = vec![("system".into(), system_prompt_with_locale(locale_ctx, his_lang, active))];
    // Keep compact language-neutral ASCII JSON calibration examples.
    for (said, intent, note_kind, action_need) in [
        ("...", "other", "none", "none"),
        ("screen?", "screen", "none", "none"),
        ("bedtime", "bedtime", "none", "none"),
        ("search", "other", "none", "search"),
    ] {
        out.push((
            "user".into(),
            render(&json!({"his_utterance": said}), ""),
        ));
        out.push((
            "assistant".into(),
            json!({
                "intent": intent,
                "note_kind": note_kind,
                "action_need": action_need
            })
            .to_string(),
        ));
    }
    out.push(("user".into(), prompt));
    out
}

pub fn feedback_messages_for_lang(
    his_lang: Lang,
    prompt: String,
    active: bool,
) -> Vec<(String, String)> {
    let ctx = LocaleContext::new(his_lang);
    feedback_messages_with_locale(&ctx, his_lang, prompt, active)
}

pub fn messages(prompt: String) -> Vec<(String, String)> {
    feedback_messages_for_lang(Lang::Zh, prompt, false)
}

pub fn messages_for_lang(his_lang: Lang, prompt: String) -> Vec<(String, String)> {
    feedback_messages_for_lang(his_lang, prompt, false)
}

fn is_prefixed_digits(s: &str, prefix: u8) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && b[0] == prefix && b[1..].iter().all(|c| c.is_ascii_digit())
}

pub fn record_turn_signals(db: &Database, event: i64, got: &Value) -> Option<TurnSignals> {
    let leave = got["leave"].as_str().unwrap_or("no");
    let signals = TurnSignals {
        quiet: got["quiet"] == "always" || got["agreed_quiet"] == true,
        resume_voice: got["resume_voice"] == true,
        left: leave != "no" && LEAVE.contains(&leave),
        he_sleeps: leave == "sleep",
        she_sleeps: got["she_sleeps"] == true,
        intervention: match got["intervention"].as_str() {
            Some("allow") => Some(true),
            Some("deny") => Some(false),
            _ => None,
        },
    };
    if db.update_event_turn_signals(event, &json!(signals).to_string()) {
        Some(signals)
    } else {
        None
    }
}

pub fn intervention_blocked(db: &Database, now: f64) -> bool {
    db.latest_intervention_signal(now - 90.0, now) == Some(false)
}

const REQUIRED: [&str; 3] = ["intent", "note_kind", "action_need"];

/// Properties shared by both branches (everything except the scheduling `wake`).
fn base_properties() -> serde_json::Map<String, Value> {
    match json!({
        "intent": {"type": "string", "enum": ["other", "screen", "calculate", "bedtime", "cancel_bedtime", "sleepy", "settled", "acknowledge", "continue_bedtime"]},
        "note_kind": {"type": "string", "enum": ["none", "fact", "request", "plan"]},
        "action_need": {"type": "string", "enum": ["none", "search", "operate"]},
        "content": {"type": "string", "maxLength": RUNAWAY_MAX_CHARS},
        "time": {"type": "string"},
        "participation": {"type": "string", "enum": ["shared", "user"]},
        "replaces": {"type": "string"},
        "promise": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "minLength": 1, "maxLength": RUNAWAY_MAX_CHARS},
                "time": {"type": "string"}
            },
            "required": ["content", "time"],
            "additionalProperties": false
        },
        "resolve": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "status": {"type": "string", "enum": ["done", "cancelled", "changed"]}
                },
                "required": ["id", "status"],
                "additionalProperties": false
            }
        },
        "companion": {"type": "string", "enum": ["near", "stay", "away"]},
        "side": {"type": "string", "enum": ["left", "right"]},
        "concern": {"type": "boolean"},
        "drop_concerns": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
        "dispute": {"type": "boolean"},
        "misheard_id": {"type": "string"},
        "leave": {"type": "string", "enum": LEAVE},
        "quiet": {"type": "string", "enum": QUIET},
        "agreed_quiet": {"type": "boolean"},
        "resume_voice": {"type": "boolean"},
        "she_sleeps": {"type": "boolean"},
        "intervention": {"type": "string", "enum": ["none", "allow", "deny"]},
        "feeling_impact": {"type": "string", "enum": FEELINGS},
        "intimate_feedback": {"type": "string", "enum": ["mutual", "slower", "finished", "leave"]}
    }) {
        Value::Object(map) => map,
        _ => unreachable!(),
    }
}

/// Two branches: a plain note without `wake`, or a scheduled `plan` that carries `time` and `wake`.
pub fn schema() -> Value {
    let plain = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": Value::Object(base_properties()),
        "required": REQUIRED
    });
    let mut props = base_properties();
    props.insert("note_kind".into(), json!({"type": "string", "const": "plan"}));
    props.insert("wake".into(), json!({"type": "string", "enum": ["once", "daily"]}));
    let mut required = REQUIRED.to_vec();
    required.extend(["time", "wake"]);
    let scheduled = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": Value::Object(props),
        "required": required
    });
    json!({"type": "object", "anyOf": [plain, scheduled]})
}

pub fn feeling_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {"feeling_impact": {"type": "string", "enum": FEELINGS}},
        "required": ["feeling_impact"]
    })
}

/// Pure ASCII-keyed online Listen scene built strictly from `SenseSlotStore` + `VerifiedOwnerUtterance`.
pub fn build_scene(input: &ListenSceneInput<'_>) -> Value {
    let mut timeline = input
        .timeline
        .iter()
        .rev()
        .filter(|r| {
            matches!(r.kind.as_str(), "user" | "self")
                && !r.unsure
                && !r.misheard
                && !r.disputed
        })
        .take(TIMELINE_LINES)
        .map(|item| {
            json!({
                "id": item.source_id,
                "at": item.at,
                "source": item.kind,
                "channel": item.channel,
                "modality": item.modality,
                "content": item.content
            })
        })
        .collect::<Vec<_>>();
    timeline.reverse();

    let memories = input
        .memories
        .iter()
        .map(|m| sanitize_untrusted_external_text(&memory_note_line(m)))
        .collect::<Vec<_>>();

    let empty_revs = HashMap::new();
    let sense_block = SenseAssembler::assemble(
        input.slots,
        input.her,
        &SenseAssembleRequest::full_epoch_head(input.now, &empty_revs),
    );

    let open_thread_lines: Vec<String> = input
        .open_threads
        .iter()
        .filter_map(|t| {
            let tid = t["thread_id"].as_str().unwrap_or("");
            let summary = t["summary"].as_str().unwrap_or("").trim();
            if summary.is_empty() {
                None
            } else {
                Some(format!("{tid} {summary}").trim().to_string())
            }
        })
        .collect();

    let event_source_id = input
        .event_id
        .map(|id| format!("E{id}"))
        .unwrap_or_default();

    let mut result = json!({
        "now": input.now_label,
        "event_id": event_source_id,
        "timeline": timeline,
        "memories": memories,
        "preferences": input.preferences,
        "open_threads": open_thread_lines,
        "senses": sense_block.lines(),
        "his_utterance": input.utterance.text()
    });
    if let Some(label) = input_label(input.utterance.input_type_str()) {
        result["input_type"] = json!(label);
    }
    if input.unsure && !input.utterance.text().is_empty() {
        result["transcript_unsure"] = json!(true);
    }
    let wakes: Vec<_> = input
        .open_threads
        .iter()
        .filter(|t| matches!(t["wake"].as_str(), Some("once" | "daily")))
        .map(|t| json!({"id": t["thread_id"], "wake": t["wake"], "time": t["follow_up_at"]}))
        .collect();
    if !wakes.is_empty() {
        result["wakes"] = json!(wakes);
    }
    result
}

pub fn render(scene: &Value, reply: &str) -> String {
    #[derive(serde::Serialize)]
    struct Input<'a> {
        #[serde(flatten)]
        background: serde_json::Map<String, Value>,
        her_reply: &'a str,
        his_utterance: &'a Value,
    }
    let mut background = scene.as_object().cloned().unwrap_or_default();
    background.remove("her_reply");
    background.remove("his_utterance");
    serde_json::to_string(&Input {
        background,
        her_reply: reply,
        his_utterance: &scene["his_utterance"],
    })
    .unwrap()
}

/// Strict schema parser. No broken-JSON scraping or regex salvage.
pub fn parse(raw: &str) -> Option<Value> {
    let v = task_object(raw)?;
    (wife_infer::grammar::validate_against_schema(&v, &schema()) && wake_time_valid(&v)).then_some(v)
}

/// Validates the full object strictly first; if an optional side-effect field failed schema
/// validation, still preserves a valid `intent` signal so bedtime cancellation is never masked.
pub fn read_signals(raw: &str) -> Option<Value> {
    let v = task_object(raw)?;
    let contract = schema();
    let props = base_properties();
    let valid = wife_infer::grammar::validate_against_schema;
    if valid(&v, &contract) && wake_time_valid(&v) {
        return Some(v);
    }
    let intent = v.get("intent").filter(|s| valid(s, &props["intent"]))?;
    Some(json!({ "intent": intent }))
}

/// Plan type for `wake` and required `time` are enforced by the schema; here we only verify time format.
fn wake_time_valid(v: &Value) -> bool {
    v.get("wake").is_none()
        || v["time"].as_str().is_some_and(|s| {
            let value = s.trim();
            let Some(minute) = value.get(..16) else { return false };
            let Ok(stamp) = chrono::NaiveDateTime::parse_from_str(minute, "%Y-%m-%dT%H:%M") else { return false };
            if minute.starts_with("0000") || stamp.format("%Y-%m-%dT%H:%M").to_string() != minute {
                return false;
            }
            value.len() == 16 || (value.as_bytes().get(16) == Some(&b':')
                && value.get(17..19).is_some_and(|seconds| seconds < "60")
                && chrono::DateTime::parse_from_rfc3339(value).is_ok())
        })
}

fn plan_target(got: &Value, old: &str) -> Result<Option<i64>, ()> {
    let changed = got["resolve"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|entry| entry["status"] == "changed")
        .map(|entry| entry["id"].as_str().unwrap_or(""));
    let mut target = None;
    for key in std::iter::once(old).filter(|s| !s.is_empty()).chain(changed) {
        if !is_prefixed_digits(key, b'T') {
            return Err(());
        }
        let id = key[1..].parse::<i64>().map_err(|_| ())?;
        if target.is_some_and(|previous| previous != id) {
            return Err(());
        }
        target = Some(id);
    }
    Ok(target)
}

/// Summary of live runtime signals returned by `listening::apply`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Applied {
    pub quiet: bool,
    pub resume_voice: bool,
}

pub fn apply(req: &ListenApplyRequest<'_>) -> Applied {
    let ListenApplyRequest {
        db,
        memory,
        emotions,
        threads,
        tz_offset_secs,
        got,
        text,
        event_id,
        now,
        hands,
    } = *req;
    let Some(eid) = event_id else {
        return Applied::default();
    };
    let Some(event) = db.verified_owner_event(eid).filter(|e| e.text == text) else {
        return Applied::default();
    };
    let closed = got["drop_concerns"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| v.as_str()?.strip_prefix('E')?.parse::<i64>().ok())
        .collect::<Vec<_>>();
    if got["concern"] == true || !closed.is_empty() {
        daily_slices::apply_attention(
            db,
            event.id,
            got["concern"] == true,
            &closed,
            tz_offset_secs,
        );
    }

    let now = now.unwrap_or_else(now_secs);
    let old = got
        .get("replaces")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let kind = got
        .get("note_kind")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let content_raw = got
        .get("content")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(text);
    let mut skip_promise = got.get("wake").is_some();

    match kind {
        "fact" => {
            let changed = if is_prefixed_digits(old, b'M') {
                let id: i64 = old[1..].parse().unwrap_or(0);
                memory
                    .supersede_memory(&SupersedeRequest {
                        old_id: id,
                        new_content: content_raw,
                        source_event_id: event_id,
                        source_event_ids: &[],
                        hints: HippocampalHints::default(),
                        now: Some(now),
                        user_only: true,
                    })
                    .is_some()
            } else {
                false
            };
            if !changed {
                let _ = memory.remember(content_raw, "user_statement", event_id, Some(now), None);
            }
        }
        "request" => {
            let replaces = if is_prefixed_digits(old, b'P') {
                old[1..].parse::<i64>().ok()
            } else {
                None
            };
            db.add_preference(text, event_id, Some(now), replaces);
        }
        "plan" => {
            let follow_up_at = got
                .get("time")
                .filter(|v| v.is_string())
                .and_then(|v| planned_time(v, now, tz_offset_secs));
            let mut op = json!({
                "operation": "open",
                "subject_key": format!("E{eid}"),
                "summary": content_raw,
            });
            if let Some(owner) = got.get("participation") {
                op["owner"] = owner.clone();
            }
            if let Some(wake) = got.get("wake") {
                op["wake"] = wake.clone();
            }
            if let Some(fat) = follow_up_at {
                op["follow_up_at"] = json!(fat);
                op["due_at"] = json!(fat);
            }
            let saved = match plan_target(got, old) {
                Ok(Some(tid)) => {
                    let result = threads.reschedule(tid, &op, eid, now);
                    skip_promise |= result.unwrap_or(true);
                    result.is_some()
                }
                Ok(None) => !threads.apply(&[op], event_id, Some(now)).is_empty(),
                Err(()) => {
                    skip_promise = true;
                    false
                }
            };
            if saved {
                emotions.on_event(&EmotionEvent {
                    kind: "plan",
                    event_id,
                    now: Some(now),
                    stage_override: None,
                    allows: None,
                });
            }
        }
        _ => {}
    }

    if let (Some(eid), Some(obj)) = (event_id, got["promise"].as_object()) {
        let ptext = obj
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let time = obj
            .get("time")
            .filter(|v| v.is_string())
            .and_then(|v| planned_time(v, now, tz_offset_secs))
            .filter(|t| *t > now);
        if let Some(when) = time.filter(|_| {
            !skip_promise && hands && obj.len() == 2 && !ptext.is_empty() && ptext.chars().count() <= 200
        }) {
            let op = json!({
                "operation": "open",
                "owner": "her",
                "subject_key": format!("E{eid}"),
                "summary": ptext,
                "follow_up_at": when,
                "due_at": when
            });
            threads.apply(&[op], Some(eid), Some(now));
        }
    }

    if let Some(items) = got.get("resolve").and_then(|v| v.as_array()) {
        for item in items {
            let how_raw = item.get("status").and_then(|v| v.as_str()).unwrap_or("");
            let how = match how_raw {
                "done" => Some("resolve"),
                "cancelled" => Some("close"),
                _ => None,
            };
            let num = item.get("id").and_then(|v| v.as_str()).unwrap_or("");
            if let (Some(op_name), true) = (how, is_prefixed_digits(num, b'T')) {
                let resolved_pair: Option<(String, String)> = if how_raw == "done" {
                    num[1..]
                        .parse::<i64>()
                        .ok()
                        .and_then(|tid| db.get_open_thread(tid))
                        .map(|t| (t.owner, t.summary))
                } else {
                    None
                };
                let op = json!({"operation": op_name, "thread_id": num});
                let log = threads.apply(&[op], None, Some(now));
                if !log.is_empty() {
                    if let Some((owner, summary)) = resolved_pair {
                        let s = summary.trim();
                        if owner == "shared" && !s.is_empty() {
                            let _ = memory.remember(s, "experience", event_id, Some(now), None);
                        }
                    }
                }
            }
        }
    }

    if got["dispute"] == true {
        let target = match got.get("misheard_id").and_then(Value::as_str) {
            None | Some("") => Some(Correction::LastReply),
            Some(key) => key
                .strip_prefix('E')
                .and_then(|v| v.parse::<i64>().ok())
                .map(Correction::Transcript),
        };
        if let (Some(eid), Some(target)) = (event_id, target) {
            if note_correction(db, eid, target) {
                emotions.on_event(&EmotionEvent {
                    kind: "corrected",
                    event_id: Some(eid),
                    now: Some(now),
                    stage_override: None,
                    allows: None,
                });
            }
        }
    }

    if let Some(f) = got.get("feeling_impact").and_then(|v| v.as_str()) {
        if FEELINGS.contains(&f) {
            emotions.heard(f, event_id, false, Some(now));
        }
    }

    Applied {
        quiet: got["quiet"] == "always" || got["agreed_quiet"] == true,
        resume_voice: got["resume_voice"] == true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::emotions::Leanings;
    use std::sync::Arc;

    #[test]
    fn corrected_transcript_retracts_attention_and_timers_across_channels_and_beats() {
        use crate::daily_slices as slices;
        let now = 1_770_000_000.;
        let tz = 8 * 3600;
        for (channel, input, beats, expected) in [
            ("voice", "voice", 1, true),
            ("wife-mobile", "voice", 1, true),
            ("voice", "voice", 0, true),
            ("wife-mobile", "text", 0, false),
            ("wife-mobile", "voice", 2, true),
            ("voice", "voice", 2, true),
            ("touhou-little-maid", "voice", 2, true),
            ("voice", "text", 1, false),
            ("wife-mobile", "photo", 1, false),
        ] {
            let db = Arc::new(Database::open(":memory:").unwrap());
            let mem = Memory::new(db.clone(), None, true);
            let threads = Threads::new(db.clone(), tz);
            let emo = Emotions::new(db.clone(), Arc::new(|| false), Arc::new(Leanings::default));
            let meta = json!({"channel": channel, "input_type": input});
            let a = db
                .add_event("user", "U01", "master", Some(now), meta.as_object().unwrap().clone())
                .unwrap();
            assert!(slices::record_user(&db, Some(&mem), a, "", tz));
            slices::apply_attention(&db, a, true, &[], tz);
            let op = json!({"operation":"open","subject_key":format!("E{a}"),"summary":"U01",
                            "follow_up_at":now+100.,"due_at":now+100.});
            threads.apply(&[op.clone()], Some(a), Some(now));
            assert_eq!(slices::concerns(&db, now + 1., tz).len(), 1);
            for i in 0..beats {
                let beat = json!({"played":"full","turn_id":91,"follow_beat":i==1});
                db.add_event(
                    "self",
                    "A01",
                    "self",
                    Some(now + 2. + i as f64),
                    beat.as_object().unwrap().clone(),
                )
                .unwrap();
            }
            let id = db
                .add_event("user", "U02", "master", Some(now + 6.), Default::default())
                .unwrap();
            let raw = json!({
                "intent": "other",
                "action_need": "none",
                "note_kind": "none",
                "dispute": true,
                "misheard_id": format!("E{a}")
            });
            let fix = parse(&raw.to_string()).unwrap();
            apply(&ListenApplyRequest {
                db: &db,
                memory: &mem,
                emotions: &emo,
                threads: &threads,
                tz_offset_secs: tz,
                got: &fix,
                text: "U02",
                event_id: Some(id),
                now: Some(now + 6.),
                hands: false,
            });
            let event = db.event(a).unwrap();
            assert_eq!(event.text, "U01");
            assert_eq!(event.meta["misheard"] == id, expected, "{channel} {input} {beats}");
            assert_eq!(db.verified_owner_event(a).is_none(), expected);
            assert_eq!(slices::concerns(&db, now + 105., tz).is_empty(), expected);
            assert_eq!(slices::load_today_lines(&db, now + 105., tz).is_empty(), expected);
            assert_eq!(
                slices::peek_pending_care_followup(&db, now + 105., tz, 0).is_none(),
                expected
            );
            assert_eq!(threads.due(Some(now + 105.), false).is_empty(), expected);
            if expected {
                assert!(!slices::record_user(&db, Some(&mem), a, "", tz));
                assert!(threads.apply(&[op], Some(a), Some(now + 200.)).is_empty());
            }
        }
    }

    #[test]
    fn plan_change_requires_one_open_target_and_a_valid_new_time() {
        let now = 1_770_000_000.;
        let tz = 8 * 3600;
        for (old, how) in [("T1", "changed"), ("T1", "cancelled"), ("T1", ""), ("", "changed")] {
            let db = Arc::new(Database::open(":memory:").unwrap());
            let mem = Memory::new(db.clone(), None, true);
            let threads = Threads::new(db.clone(), tz);
            let emo = Emotions::new(db.clone(), Arc::new(|| false), Arc::new(Leanings::default));
            let send = |at: f64, time: &str, target: &str, action: &str| {
                let id = db
                    .add_event("user", time, "master", Some(at), Default::default())
                    .unwrap();
                let mut raw = json!({
                    "intent": "other",
                    "action_need": "none",
                    "note_kind": "plan",
                    "time": time,
                    "replaces": target
                });
                if at == now {
                    raw["participation"] = json!("shared");
                }
                if !action.is_empty() {
                    raw["resolve"] = json!([{"id": "T1", "status": action}]);
                }
                let valid = parse(&raw.to_string()).unwrap();
                apply(&ListenApplyRequest {
                    db: &db,
                    memory: &mem,
                    emotions: &emo,
                    threads: &threads,
                    tz_offset_secs: tz,
                    got: &valid,
                    text: time,
                    event_id: Some(id),
                    now: Some(at),
                    hands: true,
                });
                id
            };
            send(now, "2026-02-02T12:00", "", "");
            send(now + 10., "2026-02-30T13:00", "T1", "changed");
            send(now + 20., "2026-02-02T13:00", "T2", "changed");
            assert_eq!(threads.open_threads_at(10, Some(now + 25.))[0].id, 1);
            let id = send(now + 60., "2026-02-02T13:00", old, how);
            send(now + 65., "2026-02-02T14:00", "T1", "changed");
            let open = threads.open_threads_at(10, Some(now + 75.));
            assert_eq!(open.len(), 1);
            assert_eq!(
                (open[0].id, open[0].source_event_id, open[0].owner.as_str()),
                (2, Some(id), "shared")
            );
            assert!(threads.due(Some(1_770_004_800.), false).is_empty());
            assert_eq!(threads.due(Some(1_770_008_400.), false)[0].id, 2);
        }
    }

    #[test]
    fn test_resolved_shared_thread_writes_experience_memory() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let mem = Memory::new(Arc::clone(&db), None, true);
        let emo = Emotions::new(Arc::clone(&db), Arc::new(|| false), Arc::new(Leanings::default));
        let threads = Threads::new(Arc::clone(&db), 8 * 3600);
        let now = 1_770_000_000.0;

        threads.apply(
            &[
                json!({"operation": "open", "subject_key": "E1", "owner": "shared", "summary": "Hotpot tonight"}),
                json!({"operation": "open", "subject_key": "E2", "owner": "her", "summary": "Remind water"}),
                json!({"operation": "open", "subject_key": "E3", "owner": "user", "summary": "Internal task"}),
            ],
            None,
            Some(now - 60.0),
        );

        let got = json!({
            "resolve": [
                {"id": "T1", "status": "done"},
                {"id": "T2", "status": "done"},
                {"id": "T3", "status": "done"}
            ]
        });
        let user = db
            .add_event("user", "done", "master", Some(now), Default::default())
            .unwrap();
        apply(&ListenApplyRequest {
            db: &db,
            memory: &mem,
            emotions: &emo,
            threads: &threads,
            tz_offset_secs: 8 * 3600,
            got: &got,
            text: "done",
            event_id: Some(user),
            now: Some(now),
            hands: false,
        });

        let rows: Vec<(String, String)> = db
            .list_active_memories(now + 10.0, 50)
            .into_iter()
            .map(|m| (m.kind, m.content))
            .collect();
        assert_eq!(
            rows,
            vec![("experience".to_string(), "Hotpot tonight".to_string())]
        );
    }

    #[test]
    fn recurring_wake_preserves_frequency_when_moved_and_stays_cancelled() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let memory = Memory::new(db.clone(), None, true);
        let emotions = Emotions::new(db.clone(), Arc::new(|| false), Arc::new(Leanings::default));
        let threads = Threads::new(db.clone(), 28800);
        let start = 1_770_000_000.;
        let run = |at: f64, text: &str, mut fields: Value| {
            let source = db
                .add_event("user", text, "master", Some(at), Default::default())
                .unwrap();
            fields["intent"] = json!("other");
            fields["action_need"] = json!("none");
            let decision = parse(&fields.to_string()).unwrap();
            apply(&ListenApplyRequest {
                db: &db,
                memory: &memory,
                emotions: &emotions,
                threads: &threads,
                tz_offset_secs: 28800,
                got: &decision,
                text,
                event_id: Some(source),
                now: Some(at),
                hands: true,
            });
            (source, decision)
        };
        let (original, first) = run(
            start,
            "A1",
            json!({
                "note_kind": "plan",
                "time": "2026-02-02T11:00",
                "wake": "daily",
                "promise": {"content": "C1", "time": "2026-02-02T11:00"}
            }),
        );
        assert_eq!(threads.open_threads_at(10, Some(start)).len(), 1);
        run(
            start + 1.,
            "A2",
            json!({"note_kind": "plan", "replaces": "T1", "time": "2026-02-02T11:30"}),
        );
        assert!(threads.due(Some(start + 1200.), false).is_empty());
        let due = threads.due(Some(start + 3000.), false);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].wake, "daily");
        let id = due[0].id;
        threads.mark_asked(&[id], Some(start + 3000.));
        run(
            start + 3001.,
            "A3",
            json!({
                "note_kind": "none",
                "resolve": [{"id": format!("T{id}"), "status": "cancelled"}]
            }),
        );
        apply(&ListenApplyRequest {
            db: &db,
            memory: &memory,
            emotions: &emotions,
            threads: &threads,
            tz_offset_secs: 28800,
            got: &first,
            text: "A1",
            event_id: Some(original),
            now: Some(start),
            hands: true,
        });
        assert!(threads.open_threads_at(10, Some(start + 3002.)).is_empty());
        assert!(threads.due(Some(start + 3000. + 86400.), false).is_empty());
    }

    #[test]
    fn wake_requires_a_plan_and_an_actual_time_but_does_not_hide_an_intent() {
        let mut decision = json!({
            "intent": "cancel_bedtime",
            "note_kind": "plan",
            "action_need": "none",
            "wake": "daily",
            "time": "2026-02-03T07:30"
        });
        assert!(parse(&decision.to_string()).is_some());
        for (key, bad) in [
            ("wake", "often"),
            ("note_kind", "request"),
            ("time", "2026-02-31T08:45"),
            ("time", ""),
        ] {
            let old = decision[key].take();
            decision[key] = json!(bad);
            assert!(parse(&decision.to_string()).is_none());
            let signal = read_signals(&decision.to_string()).unwrap();
            assert_eq!(signal["intent"], "cancel_bedtime");
            assert!(signal.get("wake").is_none());
            decision[key] = old;
        }
    }

    #[test]
    fn malformed_side_effects_never_authorize_tasks_and_do_not_hide_intent() {
        let input = r#"{"intent":"cancel_bedtime","note_kind":"request","action_need":"operate","drop_concerns":"E9","concern":"true"}"#;
        assert!(parse(input).is_none());
        let expected = json!({"intent":"cancel_bedtime"});
        assert_eq!(read_signals(input), Some(expected));
        assert!(read_signals(&format!(" {input}")).is_none());
        assert!(read_signals(&format!("{}json\n{input}", "```")).is_none());
        assert!(read_signals(r#"{"intent":"resume"}"#).is_none());
        for bad in [
            r#"{"intent":"other","intent":"cancel_bedtime"}"#,
            r#"memo {"intent":"cancel_bedtime"}"#,
            r#"{"intent":"cancel_bedtime"}{}"#,
            r#"{"action_need":"operate"}"#,
            r#"{"promise":{"content":"x","time":"y"}}"#,
        ] {
            assert!(read_signals(bad).is_none());
        }
    }

    #[test]
    fn ja_and_en_listen_prompts_have_zero_chinese_leak() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/listening.json")).unwrap();
        let zh_source = fx["zh_source_word"].as_str().unwrap();
        let ja = system_prompt(Lang::Ja, true);
        assert!(ja.contains("his_utterance"));
        assert!(!ja.contains(zh_source));
        let en = system_prompt(Lang::En, true);
        assert!(en.contains("his_utterance"));
        assert!(en.contains("intimate_feedback"));
        assert!(!en.contains(zh_source));
    }

    #[test]
    fn wake_requires_plan_note_with_local_time() {
        let plan = |kind: &str, time: Option<&str>, wake: Option<&str>| {
            let mut v = json!({"intent": "other", "action_need": "none", "note_kind": kind});
            if let Some(t) = time {
                v["time"] = json!(t);
            }
            if let Some(w) = wake {
                v["wake"] = json!(w);
            }
            parse(&v.to_string())
        };
        assert!(plan("request", Some("2026-12-24T07:30"), Some("once")).is_none());
        assert!(plan("plan", None, Some("once")).is_none());
        assert!(plan("plan", Some("tomorrow morning"), Some("daily")).is_none());
        assert!(plan("plan", Some("2026-12-24T07:30"), Some("once")).is_some());
        assert!(plan("plan", Some("2026-12-24T07:30"), Some("daily")).is_some());
        assert!(plan("request", None, None).is_some());
        assert!(plan("plan", Some("2026-12-24T07:30"), None).is_some());
        for lang in [Lang::Zh, Lang::Ja, Lang::En] {
            let text = system_prompt(lang, false);
            assert!(text.contains("wake(once|daily)") && text.contains("plan"), "{lang:?}");
        }
    }
}
