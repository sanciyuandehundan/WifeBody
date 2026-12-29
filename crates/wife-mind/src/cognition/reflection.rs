use std::collections::{BTreeMap, BTreeSet};

use chrono::{FixedOffset, TimeZone};
use serde_json::{json, Value};
use wife_i18n::{HerLocale, PromptKey};
#[cfg(test)]
use wife_i18n::LocaleContext;

use crate::core_types::emotion_constants::canonical_emotion_name;
use crate::core_types::policy::PreferencePolicy;
use crate::core_types::protocol::RUNAWAY_MAX_CHARS;
use crate::core_types::sanitize::{
    clean_model_text, has_prompt_injection_pattern, sanitize_untrusted_external_text,
};
use crate::core_types::spec::MindSpec;
use crate::domain::memory::{
    HippocampalHints, HotIndexSnapshot, Memory, MemoryExtra, RememberRequest, SupersedeRequest,
    VALID_AT,
};
use crate::domain::threads::{planned_time, Threads};
use crate::storage::db::{
    Database, NewUserUnderstanding, UserUnderstandingPatch, UserUnderstandingRow,
    CURRENT_REQUIREMENT, DELIVERED_WORDS, OWNER_WORDS,
};

pub const GAP: f64 = 3600.0;
pub const LEAST: usize = 3;
pub const TRIES: i64 = 3;
pub const PART: usize = 12000;
pub const KNOWN: usize = 64;
const MAX_PERCEPTIONS_BG: usize = 48;

pub struct KeepItemRequest<'a> {
    pub db: &'a Database,
    pub memory: &'a Memory,
    pub threads: &'a Threads,
    pub tz_offset_secs: i32,
    pub item: &'a Value,
    pub his: &'a BTreeMap<i64, TalkEvent>,
}

pub struct ApplyReflectionRequest<'a> {
    pub db: &'a Database,
    pub memory: &'a Memory,
    pub threads: &'a Threads,
    pub tz_offset_secs: i32,
    pub parsed: &'a Value,
    pub his: &'a BTreeMap<i64, TalkEvent>,
    pub fallback_emotion_name: &'a str,
}

pub struct ProfilePromptRequest<'a> {
    pub db: &'a Database,
    pub tz: FixedOffset,
    pub char_name: &'a str,
    pub char_address: &'a str,
    pub since_event_id: i64,
    pub since_mem_at: f64,
    pub since_mem_id: i64,
    pub now: f64,
    pub events_limit: usize,
    pub memories_limit: usize,
    pub char_budget: usize,
}

pub struct ProfileApplyRequest<'a> {
    pub db: &'a Database,
    pub memory: &'a Memory,
    pub her: &'a HerLocale<'a>,
    pub stage: u8,
    pub parsed: &'a Value,
    pub now: f64,
}

fn parse_prefixed_id(s: &str, prefix: u8) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() < 2 || b[0] != prefix || !b[1..].iter().all(|c| c.is_ascii_digit()) {
        return None;
    }
    s[1..].parse::<i64>().ok()
}

pub fn system_prompt(her: &HerLocale<'_>) -> String {
    her.text(PromptKey::AuxReflection).into_string()
}

fn event_id_schema() -> Value {
    json!({"type": "string", "x-wire-format": "event-id"})
}

pub fn answer_schema() -> Value {
    json!({
        "type": "object",
        "required": ["items", "impression"],
        "additionalProperties": false,
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["category", "content", "evidence", "replaces"],
                    "additionalProperties": false,
                    "properties": {
                        "category": {"enum": ["fact", "plan", "todo", "requirement", "preference"]},
                        "content": {"type": "string", "minLength": 1, "maxLength": RUNAWAY_MAX_CHARS},
                        "evidence": {"type": "array", "items": event_id_schema()},
                        "replaces": {"type": "string"},
                        "when": {"type": "string", "x-wire-format": "local-minute"},
                        "participation": {"enum": ["shared", "user"]},
                        "entities": {"type": "array", "items": {"type": "string"}},
                        "trigger_cues": {"type": "string"}
                    }
                }
            },
            "impression": {"type": "string", "minLength": 4, "maxLength": RUNAWAY_MAX_CHARS}
        }
    })
}

#[derive(Debug, Clone)]
pub struct TalkEvent {
    pub id: i64,
    pub at: f64,
    pub kind: String,
    pub text: String,
    pub modality: String,
    pub emotion_peak: f64,
    pub emotion_name: String,
}

pub fn talks(db: &Database, after: i64, now: f64) -> Vec<Vec<TalkEvent>> {
    let policy = PreferencePolicy::from_db(db);
    let cloud = db.desktop.read().cloud.clone();
    let allow = |gate: &str| cloud.as_ref().is_none_or(|g| g[gate] == true);
    let sql = format!(
        "SELECT id,at,kind,text,meta FROM events WHERE id>? AND at<=?
        AND (({OWNER_WORDS}) OR ({DELIVERED_WORDS})
        OR (kind='perception' AND json_extract(meta,'$.modality') IN ('addon','vision','window','audio','media')
             AND coalesce(json_extract(meta,'$.perception_kind'),'')<>'ambient'
             AND (json_extract(meta,'$.modality')!='media' OR json_extract(meta,'$.attended')=1)))
        ORDER BY id"
    );

    let rows: Vec<TalkEvent> = db.with_conn(|conn| {
        let Ok(mut stmt) = conn.prepare(&sql) else {
            return Vec::new();
        };
        let mapped = stmt.query_map(rusqlite::params![after, now], |r| {
            let meta_str: String = r.get(4)?;
            let meta: Value = serde_json::from_str(&meta_str).unwrap_or_default();
            if r.get::<_, String>(2)? == "perception" {
                let process = meta["process"]
                    .as_str()
                    .or_else(|| meta["app"].as_str())
                    .unwrap_or_default();
                let title = meta["title"].as_str().unwrap_or_default();
                let allowed = match meta["modality"].as_str() {
                    Some("vision") => {
                        allow("screen")
                            && !policy.blocks_window(process, title)
                            && (policy.screen_text_enabled
                                || (meta["perception_kind"] != "ocr" && meta["used_ocr"] != true))
                    }
                    Some("window") => {
                        allow("title")
                            && !policy.blocks_window(process, title)
                            && meta["active"] == true
                            && policy.redact_window_title(title) == title
                    }
                    Some("media") => {
                        allow("media")
                            && allow("title")
                            && !policy.blocks_window(process, title)
                            && policy.redact_window_title(title) == title
                    }
                    Some("audio") => allow("audio") && policy.ambient_audio_enabled,
                    Some("addon") => cloud.is_none(),
                    _ => false,
                };
                if !allowed {
                    return Ok(None);
                }
            }
            Ok(Some(TalkEvent {
                id: r.get(0)?,
                at: r.get(1)?,
                kind: r.get(2)?,
                text: {
                    let raw_text: String = r.get(3)?;
                    let k: String = r.get(2)?;
                    if k == "perception" {
                        sanitize_untrusted_external_text(&raw_text)
                    } else {
                        raw_text
                    }
                },
                modality: meta
                    .get("modality")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                emotion_peak: meta
                    .get("emotion_peak")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
                emotion_name: meta
                    .get("emotion_name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
            }))
        });
        mapped
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .flatten()
            .collect()
    });

    let mut out = Vec::new();
    let mut talk: Vec<TalkEvent> = Vec::new();
    let mut last: Option<f64> = None;
    let mut background = std::collections::VecDeque::new();
    for ev in rows {
        if ev.kind == "perception" {
            if !ev.text.is_empty() {
                if background.len() >= MAX_PERCEPTIONS_BG {
                    background.pop_front();
                }
                background.push_back(ev);
            }
            continue;
        }
        if last.is_some_and(|at| ev.at - at > GAP) {
            out.push(std::mem::take(&mut talk));
        }
        last = Some(ev.at);
        talk.extend(
            background
                .drain(..)
                .filter(|frame| (0.0..=180.).contains(&(ev.at - frame.at))),
        );
        talk.push(ev);
    }

    if !talk.is_empty() {
        out.push(talk);
    }
    out
}

pub fn format_line(ev: &TalkEvent, tz: FixedOffset) -> String {
    let dt = tz
        .timestamp_opt(ev.at as i64, 0)
        .single()
        .unwrap_or_else(|| tz.timestamp_opt(0, 0).unwrap());
    let when = dt.format("%m-%d %H:%M").to_string();
    if ev.kind == "user" {
        return format!("[E{}] him ({}): {}", ev.id, when, ev.text);
    }
    if ev.kind == "self" {
        return format!("her ({}): {}", when, ev.text);
    }
    let label = match ev.modality.as_str() {
        "audio" => "audio",
        "media" => "media",
        "window" => "window",
        "addon" => "addon",
        "voice" => "bystander_voice",
        _ => "screen",
    };
    let clean = sanitize_untrusted_external_text(&ev.text);
    format!("[external:{label} {when}] {clean} [/external]")
}

pub fn parts(talk: &[TalkEvent], tz: FixedOffset) -> Vec<(Vec<String>, BTreeMap<i64, TalkEvent>)> {
    let mut out = Vec::new();
    let mut lines: Vec<String> = Vec::new();
    let mut lines_chars = 0usize;
    let mut his: BTreeMap<i64, TalkEvent> = BTreeMap::new();
    for ev in talk {
        let line = format_line(ev, tz);
        let l_chars = line.chars().count();
        if !lines.is_empty() && lines_chars + l_chars > PART {
            if !his.is_empty() {
                out.push((std::mem::take(&mut lines), std::mem::take(&mut his)));
            } else {
                lines.clear();
            }
            lines_chars = 0;
        }
        lines_chars += l_chars;
        lines.push(line);
        if ev.kind == "user" {
            his.insert(ev.id, ev.clone());
        }
    }
    if !his.is_empty() {
        out.push((lines, his));
    }
    out
}

pub fn keep_item(req: &KeepItemRequest<'_>) -> bool {
    let KeepItemRequest {
        db,
        memory,
        threads,
        tz_offset_secs,
        item,
        his,
    } = *req;
    let Some(raw_ids) = item["evidence"].as_array() else {
        return false;
    };
    let mut seen = BTreeSet::new();
    let mut cited = Vec::new();
    for value in raw_ids {
        let Some(id) = value
            .as_str()
            .and_then(canonical_evidence_id)
            .and_then(|s| s.strip_prefix('E')?.parse::<i64>().ok())
        else {
            return false;
        };
        let Some(ev) = his.get(&id).filter(|e| e.kind == "user") else {
            return false;
        };
        if db.verified_owner_event(id).is_none() {
            return false;
        }
        if seen.insert(id) {
            cited.push(ev.clone());
        }
    }
    cited.sort_by_key(|e| e.id);

    if cited.is_empty() {
        return false;
    }
    let ids: Vec<i64> = cited.iter().map(|e| e.id).collect();
    let marks = vec!["?"; ids.len()].join(",");
    let category = item.get("category").and_then(|v| v.as_str()).unwrap_or("");
    let table = match category {
        "requirement" => "preferences",
        "todo" | "plan" => "",
        "fact" | "preference" => "memories",
        _ => return false,
    };

    let explicit_entities: Vec<String> = item
        .get("entities")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str())
                .map(clean_model_text)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();
    let explicit_cues = item
        .get("trigger_cues")
        .and_then(|v| v.as_str())
        .map(clean_model_text)
        .unwrap_or("")
        .trim();
    let hints = HippocampalHints {
        entities: &explicit_entities,
        trigger_cues: explicit_cues,
    };

    if table == "preferences" {
        let already_pref = db.with_conn(|conn| {
            let sql = format!(
                "SELECT 1 FROM preferences WHERE source_event_id IN ({marks}) LIMIT 1"
            );
            conn.query_row(&sql, rusqlite::params_from_iter(ids.iter()), |_| Ok(()))
                .is_ok()
        });
        if already_pref {
            return false;
        }
    } else if table == "memories" {
        // Do NOT abandon events that already have a `user_statement`: enrich their entities/cues instead!
        let existing_mid: Option<i64> = db.with_conn(|conn| {
            let sql = format!(
                "SELECT id FROM memories WHERE source_event_id IN ({marks}) AND kind NOT IN ('felt','experience') ORDER BY id DESC LIMIT 1"
            );
            conn.query_row(&sql, rusqlite::params_from_iter(ids.iter()), |r| r.get::<_, i64>(0))
                .ok()
        });
        if let Some(mid) = existing_mid {
            if !explicit_entities.is_empty() || !explicit_cues.is_empty() {
                return memory.merge_hippocampal_hints(mid, hints);
            }
            return false;
        }
    }

    let raw_quote = if cited.len() == 1 {
        cited[0].text.clone()
    } else {
        cited
            .iter()
            .map(|e| e.text.as_str())
            .collect::<Vec<_>>()
            .join(" / ")
    };
    let refined_raw_orig = item.get("content").and_then(|v| v.as_str()).unwrap_or("").trim();
    if !refined_raw_orig.is_empty() && has_prompt_injection_pattern(refined_raw_orig) {
        return false;
    }
    let refined_clean = sanitize_untrusted_external_text(clean_model_text(refined_raw_orig));
    let refined_raw = refined_clean.as_str();

    let last_id = *ids.last().unwrap();
    let last_at = cited.last().unwrap().at;
    let replace_str = item
        .get("replaces")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();

    if category == "requirement" {
        let replaces = parse_prefixed_id(replace_str, b'P');
        return db.add_quoted_requirement(&ids, replaces);
    }
    if matches!(category, "plan" | "todo") {
        let follow_up_at = planned_time(&item["when"], last_at, tz_offset_secs);
        let summary = if !refined_raw.is_empty() {
            refined_raw
        } else {
            &raw_quote
        };
        let owner = if item["participation"] == "shared" {
            "shared"
        } else {
            "user"
        };
        return threads.reflect_plan(last_id, owner, summary, follow_up_at, last_at);
    }

    let words = if !refined_raw.is_empty() {
        refined_raw
    } else {
        raw_quote.as_str()
    };

    let old_m = parse_prefixed_id(replace_str, b'M');
    let superseded = old_m
        .and_then(|mid| {
            memory.supersede_memory(&SupersedeRequest {
                old_id: mid,
                new_content: words,
                source_event_id: Some(last_id),
                source_event_ids: &ids,
                hints: hints.clone(),
                now: Some(last_at),
                user_only: true,
            })
        })
        .is_some();
    if !superseded {
        let peak = cited.iter().map(|e| e.emotion_peak).fold(0.0_f64, f64::max);
        return memory
            .remember_hippocampal(&RememberRequest {
                content: words,
                kind: "reflected",
                source_event_id: Some(last_id),
                source_event_ids: &ids,
                at: Some(last_at),
                emotion_peak: Some(peak),
                extra: MemoryExtra::default(),
                hints,
                media: None,
            })
            .is_some();
    }
    true
}

/// Persist the reflection `impression` directly without mid-sentence truncation.
pub fn keep_impression(
    memory: &Memory,
    raw: &str,
    his: &BTreeMap<i64, TalkEvent>,
    fallback_emotion_name: &str,
) -> bool {
    if has_prompt_injection_pattern(raw) {
        return false;
    }
    let cleaned = sanitize_untrusted_external_text(clean_model_text(raw));
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return false;
    }
    let last_ev = his.values().last();
    let strongest = his
        .values()
        .max_by(|a, b| a.emotion_peak.total_cmp(&b.emotion_peak).then_with(|| a.id.cmp(&b.id)));
    let peak = strongest.map(|e| e.emotion_peak).unwrap_or(0.0);
    let raw_emo = strongest
        .map(|e| e.emotion_name.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback_emotion_name.trim());
    let emo_name = canonical_emotion_name(raw_emo);
    let src_ids: Vec<i64> = his.keys().copied().collect();
    memory
        .remember_rich(&RememberRequest {
            content: trimmed,
            kind: "experience",
            source_event_id: last_ev.map(|e| e.id),
            source_event_ids: &src_ids,
            at: last_ev.map(|e| e.at),
            emotion_peak: Some(peak),
            extra: MemoryExtra {
                scene_context: "",
                emotion_name: &emo_name,
                felt_note: "",
            },
            ..Default::default()
        })
        .is_some()
}

/// Apply a parsed reflection JSON object (`items` + `impression`).
pub fn apply_output(req: &ApplyReflectionRequest<'_>) -> Option<usize> {
    if !wife_infer::grammar::validate_against_schema(req.parsed, &answer_schema()) {
        return None;
    }
    let items = req.parsed.get("items")?.as_array()?;
    let impression = req.parsed.get("impression")?.as_str()?;
    if req.his.is_empty()
        || req
            .his
            .keys()
            .any(|&id| req.db.verified_owner_event(id).is_none())
    {
        return Some(0);
    }
    let mut kept = 0usize;
    for item in items {
        if keep_item(&KeepItemRequest {
            db: req.db,
            memory: req.memory,
            threads: req.threads,
            tz_offset_secs: req.tz_offset_secs,
            item,
            his: req.his,
        }) {
            kept += 1;
        }
    }
    if keep_impression(req.memory, impression, req.his, req.fallback_emotion_name) {
        kept += 1;
    }
    Some(kept)
}

pub fn known_summary(db: &Database, now: f64) -> Vec<String> {
    let limit = MindSpec::global().reflection.known_candidate_limit as i64;
    let mut out = Vec::new();
    db.with_conn(|conn| {
        let sql = format!(
            "SELECT id, content FROM memories WHERE kind NOT IN ('self', 'lived', 'felt') AND {VALID_AT} ORDER BY updated_at DESC LIMIT ?"
        );
        if let Ok(mut stmt) = conn.prepare(&sql) {
            if let Ok(rows) = stmt.query_map(rusqlite::params![now, now, limit], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
            }) {
                let mut list: Vec<(i64, String)> = rows.filter_map(Result::ok).collect();
                list.reverse();
                for (id, c) in list {
                    out.push(format!("M{id} {c}"));
                }
            }
        }
        let sql = format!(
            "SELECT id, content FROM preferences WHERE {CURRENT_REQUIREMENT} ORDER BY id DESC LIMIT ?"
        );
        if let Ok(mut stmt) = conn.prepare(&sql) {
            if let Ok(rows) = stmt.query_map([limit], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
            }) {
                let mut list: Vec<(i64, String)> = rows.filter_map(Result::ok).collect();
                list.reverse();
                for (id, c) in list {
                    out.push(format!("P{id} {c}"));
                }
            }
        }
    });
    out
}

/// Entity + vector candidate lookup across the full valid memory store so reflection can
/// accurately issue `replaces` even when the database contains far more than 64 memories.
pub fn known_summary_for_talk(
    db: &Database,
    memory: &Memory,
    talk_text: &str,
    now: f64,
) -> Vec<String> {
    let spec = &MindSpec::global().reflection;
    let recent_limit = spec.known_recent_limit as i64;
    let candidate_limit = spec.known_candidate_limit;
    let mut seen_m = BTreeSet::new();
    let mut mem_items: Vec<(i64, String)> = Vec::new();

    // 1. Entity + lexical + vector candidates across the ENTIRE valid memory store.
    for (id, content) in memory.lookup_candidates_for_reflection(talk_text, &[], candidate_limit, now) {
        if seen_m.insert(id) {
            mem_items.push((id, content));
        }
    }

    // 2. Always include the most recent valid memories for recency continuity.
    db.with_conn(|conn| {
        let sql = format!(
            "SELECT id, content FROM memories WHERE kind NOT IN ('self', 'lived', 'felt') AND {VALID_AT} ORDER BY updated_at DESC LIMIT ?"
        );
        if let Ok(mut stmt) = conn.prepare(&sql) {
            if let Ok(rows) = stmt.query_map(rusqlite::params![now, now, recent_limit], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
            }) {
                for (id, c) in rows.filter_map(Result::ok) {
                    if seen_m.insert(id) {
                        mem_items.push((id, c));
                    }
                }
            }
        }
    });

    let mut out: Vec<String> = mem_items
        .into_iter()
        .map(|(id, c)| format!("M{id} {c}"))
        .collect();

    db.with_conn(|conn| {
        let sql = format!(
            "SELECT id, content FROM preferences WHERE {CURRENT_REQUIREMENT} ORDER BY id DESC LIMIT ?"
        );
        if let Ok(mut stmt) = conn.prepare(&sql) {
            if let Ok(rows) = stmt.query_map([candidate_limit as i64], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
            }) {
                let mut list: Vec<(i64, String)> = rows.filter_map(Result::ok).collect();
                list.reverse();
                for (id, c) in list {
                    out.push(format!("P{id} {c}"));
                }
            }
        }
    });
    out
}

pub fn build_reflection_prompt(
    char_name: &str,
    char_address: &str,
    now_anchor: &str,
    known: &[String],
    lines: &[String],
) -> String {
    let mut parts = vec![format!("[self] {char_name} ({char_address})")];
    let anchor = now_anchor.trim();
    if !anchor.is_empty() {
        parts.push(format!("[now] {anchor}"));
    }
    parts.push(String::new());
    parts.push("[known]".to_string());
    if known.is_empty() {
        parts.push("-".to_string());
    } else {
        parts.extend(known.iter().cloned());
    }
    parts.push(String::new());
    parts.push("[talk]".to_string());
    parts.extend(lines.iter().cloned());
    parts.join("\n")
}

/// Persist a milestone sentence into `narrative` without mid-sentence truncation.
pub fn record_narrative_milestone(db: &Database, text: &str, now: f64) -> bool {
    let trimmed = clean_model_text(text).trim();
    if trimmed.is_empty() {
        return false;
    }
    let exists = db.with_conn(|conn| {
        conn.query_row(
            "SELECT 1 FROM narrative WHERE text=? LIMIT 1",
            [trimmed],
            |r| r.get::<_, i64>(0),
        )
        .is_ok()
    });
    if exists {
        return false;
    }
    db.execute(
        "INSERT INTO narrative(at, text, thought_id) VALUES(?, ?, 0)",
        &[&now, &trimmed],
    )
    .is_ok()
}

// -- Long-term user understanding (single-pass schema extraction) ------------

pub const UNDERSTANDING_FACETS: &[&str] = &["character", "likes", "dislikes", "habits"];
pub const UNDERSTANDING_MAX_CONFIRMED: usize = 48;
pub const UNDERSTANDING_MAX_PER_FACET: usize = 16;
pub const UNDERSTANDING_MAX_TOTAL_CHARS: usize = 2400;
pub const PROFILE_CONSOLIDATE_GAP_SECS: f64 = 6.0 * 3600.0;
pub const PROFILE_CONSOLIDATE_MIN_TALKS: usize = 3;

/// Canonical single-pass verified-owner profile extraction prompt, resolved via `wife-i18n`.
pub fn profile_single_pass_prompt(her: &HerLocale<'_>) -> String {
    her.text(PromptKey::AuxProfileSinglePass).into_string()
}

fn parse_profile_id(v: &Value) -> Option<i64> {
    let digits = v.as_str()?.strip_prefix('P')?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<i64>().ok()
}

pub fn profile_ops_schema() -> Value {
    let branch = |action: &str, id: bool, merge_id: bool, body: bool| -> Value {
        let mut props = serde_json::Map::new();
        let mut required = vec!["action"];
        props.insert("action".into(), json!({"const": action}));
        if id {
            props.insert("id".into(), json!({"type": "string", "x-wire-format": "profile-id"}));
            required.push("id");
        }
        if merge_id {
            props.insert("merge_id".into(), json!({"type": "string", "x-wire-format": "profile-id"}));
            required.push("merge_id");
        }
        if body {
            props.insert("facet".into(), json!({"enum": UNDERSTANDING_FACETS}));
            props.insert("content".into(), json!({"type": "string", "minLength": 1, "maxLength": RUNAWAY_MAX_CHARS}));
            required.extend(["facet", "content"]);
        }
        props.insert(
            "evidence_ids".into(),
            json!({"type": "array", "minItems": 1, "items": event_id_schema()}),
        );
        required.push("evidence_ids");
        json!({
            "type": "object",
            "required": required,
            "additionalProperties": false,
            "properties": Value::Object(props)
        })
    };
    json!({
        "type": "object",
        "required": ["ops"],
        "additionalProperties": false,
        "properties": {
            "ops": {
                "type": "array",
                "items": {
                    "anyOf": [
                        branch("add", false, false, true),
                        branch("confirm", true, false, false),
                        branch("update", true, false, true),
                        branch("merge", true, true, true),
                        branch("retire", true, false, false)
                    ]
                }
            }
        }
    })
}

#[derive(Debug, Clone)]
pub struct ProfilePass1Batch {
    pub prompt: String,
    pub max_event_id: i64,
    pub max_memory_at: f64,
    pub max_memory_id: i64,
    pub events_count: usize,
    pub memories_count: usize,
    pub has_more: bool,
    visible_evidence: BTreeSet<String>,
    visible_rows: BTreeSet<i64>,
}

fn profile_memory_condition() -> String {
    format!(
        "kind NOT IN ('self','lived','felt','portrait_history','web_search','perception','external','screen','vision','audio','media','addon')
        AND coalesce(source_channel,'') NOT IN ('web_search','perception','vision','audio','media','addon')
        AND (source_event_id IS NULL OR EXISTS(SELECT 1 FROM events WHERE id=memories.source_event_id AND {OWNER_WORDS}))
        AND {VALID_AT}"
    )
}

pub fn has_new_profile_memories(
    db: &Database,
    since_event_id: i64,
    since_mem_at: f64,
    since_mem_id: i64,
    now: f64,
) -> bool {
    db.with_conn(|conn| {
        let sql = format!(
            "SELECT 1 FROM memories \
             WHERE {} AND created_at<=? AND (updated_at > ? OR (updated_at = ? AND id > ?) OR COALESCE(source_event_id, 0) > ?) \
             LIMIT 1",
            profile_memory_condition()
        );
        conn.query_row(
            &sql,
            rusqlite::params![
                now,
                now,
                now,
                since_mem_at,
                since_mem_at,
                since_mem_id,
                since_event_id
            ],
            |r| r.get::<_, i64>(0),
        )
        .is_ok()
    })
}

pub fn build_profile_pass1_prompt_with_limits(
    req: &ProfilePromptRequest<'_>,
) -> Option<ProfilePass1Batch> {
    let ProfilePromptRequest {
        db,
        tz,
        char_name,
        char_address,
        since_event_id,
        since_mem_at,
        since_mem_id,
        now,
        events_limit,
        memories_limit,
        char_budget,
    } = *req;
    let events_limit = events_limit.max(1);
    let memories_limit = memories_limit.max(1);
    let char_budget = char_budget.max(120);

    let existing = db.list_user_understanding(Some(&["confirmed", "tentative"]));
    let dialog_events = db.profile_dialogue(since_event_id, now, events_limit);
    let new_memories: Vec<(i64, String, f64)> = db.with_conn(|conn| {
        let sql = format!(
            "SELECT id, content, updated_at FROM memories \
             WHERE {} AND created_at<=? AND (updated_at > ? OR (updated_at = ? AND id > ?) OR COALESCE(source_event_id, 0) > ?) \
             ORDER BY updated_at ASC, id ASC LIMIT ?",
            profile_memory_condition()
        );
        let Ok(mut stmt) = conn.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map(
            rusqlite::params![
                now,
                now,
                now,
                since_mem_at,
                since_mem_at,
                since_mem_id,
                since_event_id,
                memories_limit as i64
            ],
            |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?, r.get::<_, f64>(2)?)),
        )
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    });

    if dialog_events.is_empty() && new_memories.is_empty() {
        return None;
    }

    let mut packed_chars = 0usize;
    let mut included_events = Vec::new();
    let mut included_event_lines = Vec::new();
    let mut included_memories = Vec::new();
    let mut included_memory_lines = Vec::new();
    let mut truncated_by_budget = false;

    for ev in &dialog_events {
        let te = TalkEvent {
            id: ev.id,
            at: ev.at,
            kind: ev.kind.clone(),
            text: ev.text.clone(),
            modality: String::new(),
            emotion_peak: 0.0,
            emotion_name: String::new(),
        };
        let line = format_line(&te, tz);
        let len = line.chars().count();
        if (!included_events.is_empty() || !included_memories.is_empty())
            && packed_chars + len > char_budget
        {
            truncated_by_budget = true;
            break;
        }
        packed_chars += len;
        included_events.push(ev);
        included_event_lines.push(line);
    }

    if !truncated_by_budget {
        for (mid, content, uat) in &new_memories {
            let clean = sanitize_untrusted_external_text(content.trim());
            if clean.is_empty() {
                continue;
            }
            let line = format!("[M{mid}] {clean}");
            let len = line.chars().count();
            if (!included_events.is_empty() || !included_memories.is_empty())
                && packed_chars + len > char_budget
            {
                truncated_by_budget = true;
                break;
            }
            packed_chars += len;
            included_memories.push((*mid, *uat));
            included_memory_lines.push(line);
        }
    }

    let max_event_id = included_events
        .last()
        .map(|e| e.id)
        .unwrap_or(since_event_id)
        .max(since_event_id);
    let (max_memory_at, max_memory_id) = included_memories
        .last()
        .map(|(id, uat)| {
            if *uat > since_mem_at || (*uat == since_mem_at && *id > since_mem_id) {
                (*uat, *id)
            } else {
                (since_mem_at, since_mem_id)
            }
        })
        .unwrap_or((since_mem_at, since_mem_id));

    let mut visible_rows = BTreeSet::new();
    let mut parts = vec![
        format!("[self] {char_name} ({char_address})"),
        String::new(),
        "[existing_profile]".to_string(),
    ];
    if existing.is_empty() {
        parts.push("-".to_string());
    } else {
        let mut tentative_chars = 0usize;
        let mut tentative_truncated = false;
        for r in &existing {
            let lock_tag = if r.locked { "|locked" } else { "" };
            let evs = if r.evidence_ids.is_empty() {
                "-".to_string()
            } else {
                r.evidence_ids.join(",")
            };
            let line = format!(
                "P{} [{}|{}|seen={}{}] {} (evidence:{})",
                r.id, r.facet, r.status, r.seen_count, lock_tag, r.content, evs
            );
            if r.status == "tentative" {
                let lchars = line.chars().count();
                if tentative_chars + lchars > 6000 {
                    tentative_truncated = true;
                    continue;
                }
                tentative_chars += lchars;
            }
            visible_rows.insert(r.id);
            parts.push(line);
        }
        if tentative_truncated {
            parts.push("... (remaining tentative rows omitted)".to_string());
        }
    }

    parts.push(String::new());
    parts.push("[new_dialogue_and_memories]".to_string());
    parts.extend(included_event_lines);
    parts.extend(included_memory_lines);

    let has_more = truncated_by_budget
        || dialog_events.len() >= events_limit
        || new_memories.len() >= memories_limit;

    Some(ProfilePass1Batch {
        prompt: parts.join("\n"),
        max_event_id,
        max_memory_at,
        max_memory_id,
        events_count: included_events.len(),
        memories_count: included_memories.len(),
        visible_evidence: included_events
            .iter()
            .filter(|e| e.kind == "user")
            .map(|e| format!("E{}", e.id))
            .chain(included_memories.iter().map(|(id, _)| format!("M{id}")))
            .collect(),
        visible_rows,
        has_more,
    })
}

fn canonical_evidence_id(raw: &str) -> Option<String> {
    let s = raw.trim();
    let pfx = s.chars().next()?;
    let upper = pfx.to_ascii_uppercase();
    if !matches!(upper, 'E' | 'M' | 'P') {
        return None;
    }
    let num: i64 = s[pfx.len_utf8()..].trim().parse().ok()?;
    if num <= 0 {
        return None;
    }
    Some(format!("{upper}{num}"))
}

fn is_verified_user_event_eid(db: &Database, norm: &str) -> bool {
    let Some(rest) = norm.strip_prefix('E') else {
        return false;
    };
    let Ok(id) = rest.parse::<i64>() else {
        return false;
    };
    if id <= 0 {
        return false;
    }
    db.verified_owner_event(id).is_some()
}

fn is_valid_profile_evidence_id(db: &Database, norm: &str, now: f64) -> bool {
    if norm.starts_with('E') {
        return norm
            .strip_prefix('E')
            .and_then(|s| s.parse().ok())
            .and_then(|id| db.verified_owner_event(id))
            .is_some_and(|ev| ev.at <= now);
    }
    if let Some(rest) = norm.strip_prefix('M') {
        let Ok(mid) = rest.parse::<i64>() else {
            return false;
        };
        if mid <= 0 {
            return false;
        }
        let sql = format!("SELECT 1 FROM memories WHERE id=? AND {}", profile_memory_condition());
        return db.with_conn(|conn| {
            conn.query_row(&sql, rusqlite::params![mid, now, now], |_| Ok(()))
                .is_ok()
        });
    }
    if let Some(id) = norm.strip_prefix('P').and_then(|s| s.parse::<i64>().ok()) {
        let sql = format!(
            "SELECT 1 FROM preferences WHERE id=? AND {CURRENT_REQUIREMENT}"
        );
        return db.with_conn(|conn| conn.query_row(&sql, [id], |_| Ok(())).is_ok());
    }
    false
}

fn has_verified_user_event_evidence(db: &Database, eids: &[String]) -> bool {
    eids.iter().any(|e| is_verified_user_event_eid(db, e))
}

fn normalize_evidence_ids(db: &Database, op_val: &Value, now: f64) -> Vec<String> {
    let Some(arr) = op_val.get("evidence_ids").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for v in arr {
        let Some(raw) = v.as_str() else {
            continue;
        };
        let Some(norm) = canonical_evidence_id(raw) else {
            continue;
        };
        if seen.insert(norm.clone()) && is_valid_profile_evidence_id(db, &norm, now) {
            out.push(norm);
        }
    }
    out
}

fn merge_evidence_ids(
    db: &Database,
    existing: &[String],
    extra: &[String],
    now: f64,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for s in existing.iter().chain(extra.iter()) {
        let Some(norm) = canonical_evidence_id(s) else {
            continue;
        };
        if seen.insert(norm.clone()) && is_valid_profile_evidence_id(db, &norm, now) {
            out.push(norm);
        }
    }
    out
}

fn sanitize_profile_content(raw: &str) -> Option<String> {
    if has_prompt_injection_pattern(raw) {
        return None;
    }
    let clean = sanitize_untrusted_external_text(clean_model_text(raw));
    let trimmed = clean.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn can_fit_confirmed(
    rows: &[UserUnderstandingRow],
    target_facet: &str,
    new_chars: usize,
    replacing_id: Option<i64>,
    extra_retire_id: Option<i64>,
) -> bool {
    let mut total_count = 0usize;
    let mut facet_count = 0usize;
    let mut total_chars = 0usize;
    for r in rows {
        if r.status != "confirmed" {
            continue;
        }
        if Some(r.id) == replacing_id || Some(r.id) == extra_retire_id {
            continue;
        }
        total_count += 1;
        if r.facet == target_facet {
            facet_count += 1;
        }
        total_chars += r.content.chars().count();
    }
    total_count + 1 <= UNDERSTANDING_MAX_CONFIRMED
        && facet_count + 1 <= UNDERSTANDING_MAX_PER_FACET
        && total_chars + new_chars <= UNDERSTANDING_MAX_TOTAL_CHARS
}

fn record_portrait_history_update(
    memory: &Memory,
    her: &HerLocale<'_>,
    old: &UserUnderstandingRow,
    new_content: &str,
) {
    if old.status != "confirmed" || old.content == new_content {
        return;
    }
    let text = her
        .fmt_aux_portrait_history_updated(new_content, &old.content)
        .into_string();
    let _ = memory.remember(&text, "portrait_history", None, Some(old.created_at), None);
}

fn record_portrait_history_retire(
    memory: &Memory,
    her: &HerLocale<'_>,
    old: &UserUnderstandingRow,
) {
    if old.status != "confirmed" {
        return;
    }
    let text = her
        .fmt_aux_portrait_history_retired(&old.content)
        .into_string();
    let _ = memory.remember(&text, "portrait_history", None, Some(old.created_at), None);
}

impl ProfilePass1Batch {
    pub fn apply(
        &self,
        db: &Database,
        memory: &Memory,
        stage: u8,
        parsed: &Value,
        now: f64,
    ) -> Option<usize> {
        let her = wife_i18n::global().her();
        self.apply_with_locale(&ProfileApplyRequest {
            db,
            memory,
            her: &her,
            stage,
            parsed,
            now,
        })
    }

    pub fn apply_with_locale(&self, req: &ProfileApplyRequest<'_>) -> Option<usize> {
        if !wife_infer::grammar::validate_against_schema(req.parsed, &profile_ops_schema()) {
            return None;
        }
        let mut ops = Vec::new();
        for item in req.parsed["ops"].as_array()? {
            if ["id", "merge_id"]
                .iter()
                .any(|k| item.get(*k).is_some_and(|v| parse_profile_id(v).is_none_or(|i| !self.visible_rows.contains(&i))))
            {
                continue;
            }
            if let Some(ids) = item["evidence_ids"].as_array() {
                if !ids.iter().all(|v| {
                    v.as_str()
                        .and_then(canonical_evidence_id)
                        .is_some_and(|id| self.visible_evidence.contains(&id))
                }) {
                    continue;
                }
            }
            ops.push(item);
        }
        let filtered = json!({"ops": ops});
        apply_profile_ops_with_locale(&ProfileApplyRequest {
            db: req.db,
            memory: req.memory,
            her: req.her,
            stage: req.stage,
            parsed: &filtered,
            now: req.now,
        })
    }
}

fn confirmed_talks(db: &Database, ids: &[String]) -> i64 {
    let mut cited = BTreeMap::new();
    for id in ids.iter().filter_map(|s| s.strip_prefix('E')?.parse::<i64>().ok()) {
        if let Some(e) = db.verified_owner_event(id) {
            cited.insert(id, e.at);
        }
    }
    if cited.len() < 2 {
        return cited.len() as i64;
    }
    let first = cited.values().copied().fold(f64::INFINITY, f64::min);
    let last = cited.values().copied().fold(0., f64::max);
    if last - first <= GAP {
        return 1;
    }
    db.with_conn(|conn| {
        let sql = format!(
            "SELECT id,at FROM events WHERE at BETWEEN ? AND ? AND (({OWNER_WORDS}) OR ({DELIVERED_WORDS})) ORDER BY at,id"
        );
        let Ok(mut q) = conn.prepare(&sql) else {
            return 0;
        };
        let Ok(rows) = q.query_map([first, last], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))) else {
            return 0;
        };
        let (mut count, mut last_at, mut counted) = (0, first, false);
        for (id, at) in rows.flatten() {
            if at - last_at > GAP {
                counted = false;
            }
            if !counted && cited.contains_key(&id) {
                count += 1;
                counted = true;
            }
            last_at = at;
        }
        count
    })
}

pub(crate) fn recheck_portrait_source(db: &Database, source: i64, now: f64) {
    let mut affected = db
        .with_conn(|conn| {
            let mut q = conn.prepare(
                "SELECT 'M'||id FROM memories WHERE source_event_id=?1
                 UNION ALL SELECT 'P'||id FROM preferences WHERE source_event_id=?1 OR EXISTS (
                    SELECT 1 FROM json_each(CASE WHEN json_valid(source_ids) THEN source_ids ELSE '[]' END)
                    WHERE value=?1)",
            )?;
            let ids = q.query_map([source], |r| r.get::<_, String>(0))?;
            ids.collect::<rusqlite::Result<BTreeSet<_>>>()
        })
        .unwrap_or_default();
    affected.insert(format!("E{source}"));
    for row in db.list_user_understanding(Some(&["confirmed", "tentative"])) {
        if row.locked || !row.evidence_ids.iter().any(|k| affected.contains(k)) {
            continue;
        }
        let ids = merge_evidence_ids(db, &row.evidence_ids, &[], now.max(row.updated_at));
        let count = confirmed_talks(db, &ids);
        let status = match count {
            0 => "retired",
            1 if row.seen_count > 1 => "tentative",
            _ => &row.status,
        };
        let _ = db.update_user_understanding(&UserUnderstandingPatch {
            id: row.id,
            facet: None,
            content: None,
            status: Some(status),
            evidence_ids: Some(&ids),
            seen_count: Some(count),
            now,
        });
    }
}

#[cfg(test)]
fn apply_profile_ops(
    db: &Database,
    memory: &Memory,
    current_stage: u8,
    parsed: &Value,
    now: f64,
) -> Option<usize> {
    let ctx = LocaleContext::new(wife_i18n::Lang::Ja, wife_i18n::Lang::Zh);
    let her = ctx.her();
    apply_profile_ops_with_locale(&ProfileApplyRequest {
        db,
        memory,
        her: &her,
        stage: current_stage,
        parsed,
        now,
    })
}

fn apply_profile_ops_with_locale(req: &ProfileApplyRequest<'_>) -> Option<usize> {
    let ProfileApplyRequest {
        db,
        memory,
        her,
        stage: current_stage,
        parsed,
        now,
    } = *req;
    let ops = parsed.get("ops")?.as_array()?;
    let mut applied = 0usize;

    for op_val in ops {
        let Some(action) = op_val.get("action").and_then(|v| v.as_str()) else {
            continue;
        };
        match action {
            "add" => {
                let Some(facet) = op_val
                    .get("facet")
                    .and_then(|v| v.as_str())
                    .filter(|f| UNDERSTANDING_FACETS.contains(f))
                else {
                    continue;
                };
                let Some(content) = op_val
                    .get("content")
                    .and_then(|v| v.as_str())
                    .and_then(sanitize_profile_content)
                else {
                    continue;
                };
                let eids = normalize_evidence_ids(db, op_val, now);
                if eids.is_empty() || !has_verified_user_event_evidence(db, &eids) {
                    continue;
                }
                let rows = db.list_user_understanding(Some(&["confirmed", "tentative"]));
                if rows.iter().any(|r| r.facet == facet && r.content == content) {
                    continue;
                }
                let char_len = content.chars().count();
                let seen = confirmed_talks(db, &eids);
                let status = if seen >= 2
                    && can_fit_confirmed(&rows, facet, char_len, None, None)
                {
                    "confirmed"
                } else {
                    "tentative"
                };
                if db
                    .add_user_understanding(&NewUserUnderstanding {
                        facet,
                        content: &content,
                        status,
                        evidence_ids: &eids,
                        seen_count: seen,
                        locked: false,
                        created_stage: current_stage,
                        now,
                    })
                    .is_ok()
                {
                    applied += 1;
                }
            }
            "confirm" => {
                let Some(id) = op_val.get("id").and_then(parse_profile_id) else {
                    continue;
                };
                let Some(cur) = db.get_user_understanding(id) else {
                    continue;
                };
                if cur.locked || cur.status == "retired" {
                    continue;
                }
                let extra_eids = normalize_evidence_ids(db, op_val, now);
                let base_eids = merge_evidence_ids(db, &cur.evidence_ids, &[], now);
                let merged_eids = merge_evidence_ids(db, &base_eids, &extra_eids, now);
                let added_eids = merged_eids.len().saturating_sub(base_eids.len());
                if added_eids == 0
                    || !has_verified_user_event_evidence(db, &extra_eids)
                    || !has_verified_user_event_evidence(db, &merged_eids)
                {
                    continue;
                }
                let new_content = if let Some(raw_c) = op_val.get("content").and_then(|v| v.as_str())
                {
                    match sanitize_profile_content(raw_c) {
                        Some(c) => Some(c),
                        None => continue,
                    }
                } else {
                    None
                };
                let target_facet = op_val
                    .get("facet")
                    .and_then(|v| v.as_str())
                    .filter(|f| UNDERSTANDING_FACETS.contains(f))
                    .unwrap_or(&cur.facet);
                let eff_content = new_content.as_deref().unwrap_or(&cur.content);
                let next_seen = confirmed_talks(db, &merged_eids);
                let rows = db.list_user_understanding(Some(&["confirmed"]));
                let promote = (cur.status == "confirmed" || next_seen >= 2)
                    && can_fit_confirmed(
                        &rows,
                        target_facet,
                        eff_content.chars().count(),
                        Some(id),
                        None,
                    );
                if cur.status == "confirmed" && !promote {
                    continue;
                }
                let next_status = if promote { "confirmed" } else { "tentative" };
                if db
                    .update_user_understanding(&UserUnderstandingPatch {
                        id,
                        facet: Some(target_facet),
                        content: new_content.as_deref(),
                        status: Some(next_status),
                        evidence_ids: Some(&merged_eids),
                        seen_count: Some(next_seen),
                        now,
                    })
                    .unwrap_or(false)
                {
                    record_portrait_history_update(memory, her, &cur, eff_content);
                    applied += 1;
                }
            }
            "update" => {
                let Some(id) = op_val.get("id").and_then(parse_profile_id) else {
                    continue;
                };
                let Some(cur) = db.get_user_understanding(id) else {
                    continue;
                };
                if cur.locked || cur.status == "retired" {
                    continue;
                }
                let Some(content) = op_val
                    .get("content")
                    .and_then(|v| v.as_str())
                    .and_then(sanitize_profile_content)
                else {
                    continue;
                };
                let extra_eids = normalize_evidence_ids(db, op_val, now);
                let base_eids = merge_evidence_ids(db, &cur.evidence_ids, &[], now);
                let merged_eids = merge_evidence_ids(db, &base_eids, &extra_eids, now);
                if merged_eids.len() <= base_eids.len()
                    || !has_verified_user_event_evidence(db, &extra_eids)
                    || !has_verified_user_event_evidence(db, &merged_eids)
                {
                    continue;
                }
                let target_facet = op_val
                    .get("facet")
                    .and_then(|v| v.as_str())
                    .filter(|f| UNDERSTANDING_FACETS.contains(f))
                    .unwrap_or(&cur.facet);
                if cur.status == "confirmed" {
                    let rows = db.list_user_understanding(Some(&["confirmed"]));
                    if !can_fit_confirmed(
                        &rows,
                        target_facet,
                        content.chars().count(),
                        Some(id),
                        None,
                    ) {
                        continue;
                    }
                }
                if db
                    .update_user_understanding(&UserUnderstandingPatch {
                        id,
                        facet: Some(target_facet),
                        content: Some(&content),
                        status: None,
                        evidence_ids: Some(&merged_eids),
                        seen_count: Some(confirmed_talks(db, &merged_eids)),
                        now,
                    })
                    .unwrap_or(false)
                {
                    record_portrait_history_update(memory, her, &cur, &content);
                    applied += 1;
                }
            }
            "merge" => {
                let (Some(id), Some(merge_id)) = (
                    op_val.get("id").and_then(parse_profile_id),
                    op_val.get("merge_id").and_then(parse_profile_id),
                ) else {
                    continue;
                };
                if id == merge_id {
                    continue;
                }
                let (Some(keep_row), Some(drop_row)) = (
                    db.get_user_understanding(id),
                    db.get_user_understanding(merge_id),
                ) else {
                    continue;
                };
                if keep_row.locked
                    || drop_row.locked
                    || keep_row.status == "retired"
                    || drop_row.status == "retired"
                {
                    continue;
                }
                let new_content = if let Some(raw_c) = op_val.get("content").and_then(|v| v.as_str())
                {
                    match sanitize_profile_content(raw_c) {
                        Some(c) => Some(c),
                        None => continue,
                    }
                } else {
                    None
                };
                let target_facet = op_val
                    .get("facet")
                    .and_then(|v| v.as_str())
                    .filter(|f| UNDERSTANDING_FACETS.contains(f))
                    .unwrap_or(&keep_row.facet);
                let extra_eids = normalize_evidence_ids(db, op_val, now);
                let mut merged_eids =
                    merge_evidence_ids(db, &keep_row.evidence_ids, &drop_row.evidence_ids, now);
                merged_eids = merge_evidence_ids(db, &merged_eids, &extra_eids, now);
                let eff_content = new_content
                    .as_deref()
                    .unwrap_or(&keep_row.content)
                    .to_string();
                let next_seen = confirmed_talks(db, &merged_eids);
                if next_seen == 0 {
                    continue;
                }
                let rows = db.list_user_understanding(Some(&["confirmed"]));
                let can_conf = can_fit_confirmed(
                    &rows,
                    target_facet,
                    eff_content.chars().count(),
                    Some(id),
                    Some(merge_id),
                );
                let next_status = if (keep_row.status == "confirmed"
                    || drop_row.status == "confirmed"
                    || next_seen >= 2)
                    && can_conf
                {
                    "confirmed"
                } else {
                    "tentative"
                };
                let merged = UserUnderstandingRow {
                    facet: target_facet.to_owned(),
                    content: eff_content.clone(),
                    status: next_status.into(),
                    evidence_ids: merged_eids,
                    seen_count: next_seen,
                    updated_at: now,
                    ..keep_row.clone()
                };
                if db
                    .merge_understanding(&keep_row, &drop_row, &merged)
                    .unwrap_or(false)
                {
                    record_portrait_history_update(memory, her, &keep_row, &eff_content);
                    record_portrait_history_update(memory, her, &drop_row, &eff_content);
                    applied += 1;
                }
            }
            "retire" => {
                let Some(id) = op_val.get("id").and_then(parse_profile_id) else {
                    continue;
                };
                let Some(cur) = db.get_user_understanding(id) else {
                    continue;
                };
                if cur.locked || cur.status == "retired" {
                    continue;
                }
                if db
                    .update_user_understanding(&UserUnderstandingPatch {
                        id,
                        facet: None,
                        content: None,
                        status: Some("retired"),
                        evidence_ids: None,
                        seen_count: None,
                        now,
                    })
                    .unwrap_or(false)
                {
                    record_portrait_history_retire(memory, her, &cur);
                    applied += 1;
                }
            }
            _ => {}
        }
    }

    Some(applied)
}

/// Refreshes the deterministic idle hot index after reflection or profile consolidation commits
/// new facts, plans, or confirmed user understanding items.
pub fn refresh_hot_index_after_reflection(
    memory: &Memory,
    character_epoch: u64,
    now: f64,
) -> anyhow::Result<HotIndexSnapshot> {
    memory.rebuild_hot_index(character_epoch, Some(now))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::memory::Memory;
    use crate::domain::threads::Threads;
    use std::sync::Arc;

    #[test]
    fn test_keep_impression_stores_full_text_without_truncation() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let now = 1_770_000_000.0;
        let memory = Memory::new(Arc::clone(&db), None, true);
        let threads = Threads::new(Arc::clone(&db), 8 * 3600);
        let mut his = BTreeMap::new();
        his.insert(
            1,
            TalkEvent {
                id: 1,
                at: now - 10.0,
                kind: "user".into(),
                text: "late night".into(),
                modality: String::new(),
                emotion_peak: 0.72,
                emotion_name: "worried".into(),
            },
        );
        db.add_event("user", "late night", "master", Some(now - 10.), Default::default())
            .unwrap();
        let run_apply = |parsed: &Value| {
            apply_output(&ApplyReflectionRequest {
                db: &db,
                memory: &memory,
                threads: &threads,
                tz_offset_secs: 8 * 3600,
                parsed,
                his: &his,
                fallback_emotion_name: "",
            })
        };
        assert_eq!(run_apply(&json!({"items": []})), None);
        assert_eq!(run_apply(&json!({"items": [], "impression": ""})), None);
        assert_eq!(run_apply(&json!({"items": [], "impression": "ok"})), None);
        let long_imp = "He stayed up very late but still remembered to say goodnight warmly, which meant a lot to me today.";
        assert_eq!(run_apply(&json!({"items": [], "impression": long_imp})), Some(1));
        let (kind, content, peak, emo): (String, String, f64, String) = db.with_conn(|conn| {
            conn.query_row(
                "SELECT kind, content, emotion_peak, emotion_name FROM memories ORDER BY id DESC LIMIT 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .unwrap()
        });
        assert_eq!(kind, "experience");
        assert_eq!(content, long_imp);
        assert!((peak - 0.72).abs() < 1e-6);
        assert_eq!(emo, "worried");
    }

    #[test]
    fn test_keep_item_preserves_her_lang_without_wrapping_chinese_and_keeps_hints() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let mem = Memory::new(Arc::clone(&db), None, true);
        let threads = Threads::new(Arc::clone(&db), 8 * 3600);
        let now = 1_770_450_000.0;
        let eid = db
            .add_event("user", "moved ibuprofen to top drawer", "master", Some(now - 30.), Default::default())
            .unwrap();
        let mut his = BTreeMap::new();
        his.insert(
            eid,
            TalkEvent {
                id: eid,
                at: now - 30.0,
                kind: "user".into(),
                text: "moved ibuprofen to top drawer".into(),
                modality: String::new(),
                emotion_peak: 0.2,
                emotion_name: String::new(),
            },
        );
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/reflection.json")).unwrap();
        let ja_content = fx["ja_fact_content"].as_str().unwrap();
        let ja_entities = fx["ja_fact_entities"].clone();
        let ja_cues = fx["ja_fact_cues"].as_str().unwrap();
        let ja_ent_0 = fx["ja_fact_entities"][0].as_str().unwrap();
        let ja_ent_1 = fx["ja_fact_entities"][1].as_str().unwrap();
        let item = json!({
            "category": "fact",
            "content": ja_content,
            "evidence": [format!("E{eid}")],
            "replaces": "",
            "entities": ja_entities,
            "trigger_cues": ja_cues
        });
        assert!(keep_item(&KeepItemRequest {
            db: &db,
            memory: &mem,
            threads: &threads,
            tz_offset_secs: 8 * 3600,
            item: &item,
            his: &his,
        }));
        let (content, src_id, entities, cues): (String, Option<i64>, String, String) = db.with_conn(|c| {
            c.query_row(
                "SELECT content, source_event_id, entities, trigger_cues FROM memories ORDER BY id DESC LIMIT 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .unwrap()
        });
        assert_eq!(content, ja_content);
        assert!(!content.contains(fx["zh_source_word"].as_str().unwrap()));
        assert_eq!(src_id, Some(eid));
        assert!(entities.contains(ja_ent_0) && entities.contains(ja_ent_1));
        assert!(cues.contains(fx["ja_fact_cue_token"].as_str().unwrap()));
    }

    #[test]
    fn test_portrait_history_uses_her_locale_and_enforces_evidence_ids() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let mem = Memory::new(Arc::clone(&db), None, true);
        let now = 1_770_200_000.0;
        let old_at = now - 14.0 * 86400.0;
        let e_old = db
            .add_event("user", "only iced americano", "master", Some(old_at), Default::default())
            .unwrap();
        let e_new = db
            .add_event("user", "switched to hot latte", "master", Some(now - 60.0), Default::default())
            .unwrap();
        let id_early = db
            .add_user_understanding(&NewUserUnderstanding {
                facet: "likes",
                content: "iced americano",
                status: "confirmed",
                evidence_ids: &[format!("E{e_old}")],
                seen_count: 2,
                locked: false,
                created_stage: 1,
                now: old_at,
            })
            .unwrap();
        let ctx_ja = LocaleContext::new(wife_i18n::Lang::Ja, wife_i18n::Lang::Zh);
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/reflection.json")).unwrap();
        let ops = json!({
            "ops": [
                {"action": "update", "id": format!("P{id_early}"), "content": fx["ja_profile_update"], "evidence_ids": [format!("E{e_new}")]}
            ]
        });
        assert_eq!(
            apply_profile_ops_with_locale(&ProfileApplyRequest {
                db: &db,
                memory: &mem,
                her: &ctx_ja.her(),
                stage: 3,
                parsed: &ops,
                now,
            }),
            Some(1)
        );
        let hist: String = db.with_conn(|c| {
            c.query_row("SELECT content FROM memories WHERE kind='portrait_history'", [], |r| r.get(0))
                .unwrap()
        });
        let ja_expected = ctx_ja
            .her()
            .fmt_aux_portrait_history_updated(fx["ja_profile_update"].as_str().unwrap(), "x")
            .into_string();
        let ja_prefix = ja_expected.split("x").next().unwrap_or("");
        assert!(!ja_prefix.is_empty() && hist.contains(fx["ja_profile_update"].as_str().unwrap()), "{hist}");
        assert!(!hist.contains(fx["zh_assumed_marker"].as_str().unwrap()));
    }

    #[test]
    fn one_source_can_keep_distinct_plans_without_replaying_a_cancelled_one() {
        let tz = 8 * 3600;
        let db = Arc::new(Database::open(":memory:").unwrap());
        let mem = Memory::new(db.clone(), None, true);
        let threads = Threads::new(db.clone(), tz);
        let now = 1_770_000_000.;
        db.add_event("user", "U1", "master", Some(now - 2.), Default::default()).unwrap();
        db.add_event("user", "U2", "master", Some(now - 1.), Default::default()).unwrap();
        let id = db.add_event("user", "A12+B13+C13", "master", Some(now), Default::default()).unwrap();
        let plan = |kind: &str, time: &str, text: &str| {
            json!({"category": kind, "evidence": [format!("E{id}")], "replaces": "", "when": time, "content": text})
        };
        let raw = json!({
            "items": [
                plan("plan", "2026-02-02T12:00", "A12"),
                plan("todo", "2026-02-02T13:00", "B13"),
                plan("plan", "2026-02-02T13:00", "C13")
            ],
            "impression": "busy day ahead"
        });
        let all = talks(&db, 0, now + 1.);
        let batches = parts(&all[0], FixedOffset::east_opt(tz).unwrap());
        let apply = || {
            apply_output(&ApplyReflectionRequest {
                db: &db,
                memory: &mem,
                threads: &threads,
                tz_offset_secs: tz,
                parsed: &raw,
                his: &batches[0].1,
                fallback_emotion_name: "",
            })
        };
        let initial = json!({"operation": "open", "subject_key": format!("E{id}"), "owner": "user",
                             "summary": "A12+B13+C13", "follow_up_at": 1_770_008_400.});
        assert_eq!(threads.apply(&[initial.clone()], Some(id), Some(now)).len(), 1);
        assert_eq!(apply(), Some(4));
        assert_eq!(apply(), Some(1));
        assert!(threads.apply(&[initial], Some(id), Some(now)).is_empty());
        let active = threads.open_threads_at(10, Some(now + 2.));
        assert_eq!(active.len(), 3);
        let cancelled = active.iter().find(|t| t.summary == "B13").unwrap();
        let close = json!({"operation": "close", "thread_id": format!("T{}", cancelled.id)});
        assert_eq!(threads.apply(&[close], None, Some(now + 3.)).len(), 1);
        assert_eq!(apply(), Some(1));
        assert_eq!(threads.due(Some(1_770_004_800.), false).len(), 1);
        assert_eq!(threads.due(Some(1_770_008_400.), false).len(), 2);
    }

    #[test]
    fn ja_reflection_and_profile_prompts_have_zero_chinese_leak() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/reflection.json")).unwrap();
        let ctx = LocaleContext::new(wife_i18n::Lang::Ja, wife_i18n::Lang::Zh);
        let sys = system_prompt(&ctx.her());
        assert!(sys.contains("items"));
        assert!(!sys.contains(fx["zh_to_remember"].as_str().unwrap()));
        assert!(profile_single_pass_prompt(&ctx.her()).contains("ops"));
        assert!(!profile_single_pass_prompt(&ctx.her()).contains(fx["zh_long_term_fact"].as_str().unwrap()));
    }

    #[test]
    fn reflection_rejects_numbers_that_are_not_owner_event_ids() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let mem = Memory::new(db.clone(), None, true);
        let threads = Threads::new(db.clone(), 0);
        let id = db.add_event("user", "A1", "master", Some(100.), Default::default()).unwrap();
        let talk = talks(&db, 0, 110.).pop().unwrap();
        let (_, his) = parts(&talk, FixedOffset::east_opt(0).unwrap()).pop().unwrap();
        for invalid in [format!("M{id}"), format!("P{id}"), format!("x{id}"), "E99".into()] {
            let item = json!({"category": "requirement", "evidence": [invalid], "replaces": "", "content": "A1"});
            assert!(!keep_item(&KeepItemRequest {
                db: &db,
                memory: &mem,
                threads: &threads,
                tz_offset_secs: 0,
                item: &item,
                his: &his,
            }));
        }
        assert!(db.active_preferences().is_empty());
    }

    #[test]
    fn profile_evidence_must_be_in_the_extracted_batch() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let memory = Memory::new(db.clone(), None, true);
        let first = db.add_event("user", "U1", "master", Some(100.), Default::default()).unwrap();
        let second = db.add_event("user", "U2", "master", Some(101.), Default::default()).unwrap();
        let batch = build_profile_pass1_prompt_with_limits(&ProfilePromptRequest {
            db: &db,
            tz: FixedOffset::east_opt(0).unwrap(),
            char_name: "A",
            char_address: "B",
            since_event_id: 0,
            since_mem_at: 0.,
            since_mem_id: 0,
            now: 110.,
            events_limit: 1,
            memories_limit: 1,
            char_budget: 1000,
        })
        .unwrap();
        let add = |ids: Value| json!({"ops":[{"action":"add","facet":"likes","content":"item","evidence_ids":ids}]});
        let mixed = add(json!([format!("E{first}"), format!("E{second}")]));
        assert_eq!(batch.apply(&db, &memory, 1, &mixed, 110.), Some(0));
        assert_eq!(batch.apply(&db, &memory, 1, &add(json!([format!("E{first}")])), 110.), Some(1));
        assert_eq!(batch.apply(&db, &memory, 1, &json!({"ops":[{"action":"other"}]}), 110.), None);
    }

    #[test]
    fn malformed_reflection_cannot_partially_commit_or_report_an_unsaved_fact() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let memory = Memory::new(db.clone(), None, false);
        let threads = Threads::new(db.clone(), 0);
        let id = db.add_event("user", "U1", "master", Some(100.), Default::default()).unwrap();
        let talk = talks(&db, 0, 110.).pop().unwrap();
        let (_, his) = parts(&talk, FixedOffset::east_opt(0).unwrap()).pop().unwrap();
        let item = json!({"category":"requirement","content":"U1","evidence":[format!("E{id}")],"replaces":""});
        let malformed = json!({"items":[item,{}],"impression":""});
        assert_eq!(
            apply_output(&ApplyReflectionRequest {
                db: &db,
                memory: &memory,
                threads: &threads,
                tz_offset_secs: 0,
                parsed: &malformed,
                his: &his,
                fallback_emotion_name: "",
            }),
            None
        );
        assert!(db.active_preferences().is_empty());
        let mut fact = item;
        fact["category"] = json!("fact");
        assert!(!keep_item(&KeepItemRequest {
            db: &db,
            memory: &memory,
            threads: &threads,
            tz_offset_secs: 0,
            item: &fact,
            his: &his,
        }));
    }

    #[test]
    fn canonical_id_and_concurrent_edit_work() {
        assert_eq!(canonical_evidence_id("e012").as_deref(), Some("E12"));
        assert_eq!(canonical_evidence_id(" E+07 ").as_deref(), Some("E7"));
        assert_eq!(canonical_evidence_id("m0"), None);
        assert_eq!(canonical_evidence_id("P-3"), None);

        let db = Database::open(":memory:").unwrap();
        let row = |text: &str| {
            let id = db
                .add_user_understanding(&NewUserUnderstanding {
                    facet: "likes",
                    content: text,
                    status: "tentative",
                    evidence_ids: &["E1".into()],
                    seen_count: 1,
                    locked: false,
                    created_stage: 1,
                    now: 1.,
                })
                .unwrap();
            db.get_user_understanding(id).unwrap()
        };
        let a = row("A");
        let b = row("B");
        let merged = UserUnderstandingRow { content: "C".into(), updated_at: 4., ..a.clone() };
        db.update_user_understanding(&UserUnderstandingPatch {
            id: b.id,
            facet: None,
            content: Some("B2"),
            status: None,
            evidence_ids: None,
            seen_count: None,
            now: 3.,
        })
        .unwrap();
        assert!(!db.merge_understanding(&a, &b, &merged).unwrap());
        assert_eq!(db.get_user_understanding(a.id).unwrap(), a);
        assert_eq!(db.get_user_understanding(b.id).unwrap().content, "B2");
        assert_eq!(apply_profile_ops(&db, &Memory::new(Arc::new(Database::open(":memory:").unwrap()), None, true), 2, &json!({"ops": []}), 10.), Some(0));
    }

    #[test]
    fn profile_ops_schema_requires_the_fields_each_op_needs() {
        let schema = profile_ops_schema();
        let ok = |op: Value| wife_infer::grammar::validate_against_schema(&json!({"ops": [op]}), &schema);
        assert!(wife_infer::grammar::validate_against_schema(&json!({"ops": []}), &schema));
        for good in [
            json!({"action": "add", "facet": "likes", "content": "black coffee", "evidence_ids": ["E1"]}),
            json!({"action": "confirm", "id": "P3", "evidence_ids": ["E2", "E5"]}),
            json!({"action": "update", "id": "P3", "facet": "habits", "content": "sleeps late", "evidence_ids": ["E2"]}),
            json!({"action": "merge", "id": "P3", "merge_id": "P4", "facet": "likes", "content": "coffee", "evidence_ids": ["E2"]}),
            json!({"action": "retire", "id": "P3", "evidence_ids": ["E1"]}),
        ] {
            assert!(ok(good.clone()), "{good}");
        }
        for bad in [
            json!({"op": "add", "facet": "likes", "content": "black coffee", "evidence_ids": ["E1"]}),
            json!({"action": "add", "facet": "likes", "evidence_ids": ["E1"]}),
            json!({"action": "add", "facet": "likes", "content": "black coffee"}),
            json!({"action": "add", "facet": "likes", "content": "black coffee", "evidence_ids": []}),
            json!({"action": "add", "facet": "likes", "content": "", "evidence_ids": ["E1"]}),
            json!({"action": "add", "facet": "likes", "long_term_eid": "E1"}),
            json!({"action": "add", "facet": "likes", "content": "black coffee", "long_term_eid": "E1", "evidence_ids": ["E1"]}),
            json!({"action": "add", "id": "P1", "facet": "likes", "content": "black coffee", "evidence_ids": ["E1"]}),
            json!({"action": "add", "facet": "tastes", "content": "black coffee", "evidence_ids": ["E1"]}),
            json!({"action": "confirm", "id": 3, "evidence_ids": ["E2"]}),
            json!({"action": "confirm", "id": "3", "evidence_ids": ["E2"]}),
            json!({"action": "confirm", "id": "M3", "evidence_ids": ["E2"]}),
            json!({"action": "confirm", "id": "P3"}),
            json!({"action": "confirm", "id": "P3", "content": "x", "evidence_ids": ["E1"]}),
            json!({"action": "update", "id": "P3", "facet": "likes", "evidence_ids": ["E1"]}),
            json!({"action": "merge", "id": "P3", "merge_id": 4, "facet": "likes", "content": "c", "evidence_ids": ["E1"]}),
            json!({"action": "merge", "id": "P3", "facet": "likes", "content": "c", "evidence_ids": ["E1"]}),
            json!({"action": "retire", "evidence_ids": ["E1"]}),
        ] {
            assert!(!ok(bad.clone()), "{bad}");
        }
    }

    #[test]
    fn profile_and_reflection_evidence_require_event_ids() {
        let profile = profile_ops_schema();
        let reflection = answer_schema();
        for (id, valid) in [("E832", true), ("M5", false), ("P1", false), ("E832]}", false)] {
            let ops = json!({"ops": [{"action": "confirm", "id": "P3", "evidence_ids": ["E2", id]}]});
            let answer = json!({
                "items": [{"category": "fact", "content": "coffee", "evidence": ["E2", id], "replaces": ""}],
                "impression": "warm"
            });
            assert_eq!(wife_infer::grammar::validate_against_schema(&ops, &profile), valid, "{id}");
            assert_eq!(wife_infer::grammar::validate_against_schema(&answer, &reflection), valid, "{id}");
        }
    }

    #[test]
    fn reflection_prompt_names_the_when_field_the_schema_reads_and_validates_pattern() {
        let schema = answer_schema();
        let when_schema = schema["properties"]["items"]["items"]["properties"].get("when").unwrap();
        assert_eq!(when_schema["x-wire-format"], "local-minute");
        assert!(wife_infer::grammar::validate_against_schema(
            &json!({"items": [{"category": "plan", "content": "c", "evidence": ["E1"], "replaces": "", "when": "2026-12-23T20:30"}], "impression": "warm plan"}),
            &schema
        ));
        assert!(!wife_infer::grammar::validate_against_schema(
            &json!({"items": [], "impression": ""}),
            &schema
        ));
        assert!(!wife_infer::grammar::validate_against_schema(
            &json!({"items": [{"category": "plan", "content": "", "evidence": ["E1"], "replaces": ""}], "impression": "warm plan"}),
            &schema
        ));
        for bad_when in ["2026-12-23 20:30", "2026/12/23T20:30", "2026-12-23T20:30:00", "tomorrow", ""] {
            assert!(!wife_infer::grammar::validate_against_schema(
                &json!({"items": [{"category": "plan", "content": "c", "evidence": ["E1"], "replaces": "", "when": bad_when}], "impression": "warm plan"}),
                &schema
            ), "{bad_when}");
        }
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/reflection.json")).unwrap();
        let now_zh = fx["now_zh"].as_str().unwrap();
        let prompt = build_reflection_prompt("Hana", "you", now_zh, &[], &[]);
        assert!(prompt.contains(&format!("[now] {now_zh}")));
        for lang in [wife_i18n::Lang::Zh, wife_i18n::Lang::Ja, wife_i18n::Lang::En] {
            let ctx = LocaleContext::new(lang, lang);
            let text = system_prompt(&ctx.her());
            assert!(text.contains("when(YYYY-MM-DDTHH:MM)"), "{lang:?}");
            assert!(!text.contains("time(YYYY-MM-DDTHH:MM)"), "{lang:?}");
        }
    }
}
