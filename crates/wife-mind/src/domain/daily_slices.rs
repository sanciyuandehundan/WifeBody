//! Daily experience slices: rolls up to 48 key events and mood slices across morning/noon/evening per local calendar day (<= 6000 chars total).
//! Across midnight, automatically archives them into long-term memory `kind = "experience"` and clears today's slices.

use crate::core_types::clock::TimelineItem;
use crate::core_types::protocol::RUNAWAY_MAX_CHARS;
use crate::core_types::sanitize::approx_token_count;
use crate::domain::memory::Memory;
use crate::storage::db::{Database, OWNER_WORDS};
use chrono::{FixedOffset, NaiveDate, TimeZone, Timelike};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::{Mutex, OnceLock};

/// SQLite `kv` key storing today's experience slices.
pub const KV_KEY: &str = "daily_experience_slices";
/// SQLite `kv` key staging overnight archives pending insertion into long-term memory (prevents loss under FullPrivacy or write failures).
pub const PENDING_ARCHIVE_KV_KEY: &str = "daily_experience_pending_archive";

/// Maximum slices kept per calendar day (up to 48 across morning/noon/evening).
pub const MAX_SLICES: usize = 48;
/// Maximum combined character count across all slices in a day (6000-char ceiling).
pub const MAX_TOTAL_CHARS: usize = 6000;
/// Context-budget token limit for today's slices (budgeted cleanly via `ContextBudget::estimate`).
pub const MAX_TOTAL_TOKENS: usize = 2048;
/// Long-term memory kind used for overnight archives.
pub const EXPERIENCE_MEMORY_KIND: &str = "experience";
/// Maximum daily high-priority care slices (meals/weather/well-being) protected from budget trimming.
pub const MAX_PINNED_CARE_PROTECTED: usize = 12;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DailySlice {
    /// Localized day-period label (morning / noon / evening).
    pub period: String,
    /// Event and mood summary text.
    pub text: String,
    /// Record timestamp (Unix seconds).
    pub at: i64,
    /// Whether this slice is a high-priority care item (protected during budget trimming, up to 12 per day).
    #[serde(default)]
    pub pinned_care: bool,
    /// Whether she has already gently followed up today or the user reported it resolved (prevents nagging).
    #[serde(default)]
    pub care_followed_up: bool,
    #[serde(default)]
    pub source_event_id: Option<i64>,
}

/// Candidate item for two-phase care follow-up (peek reads only; consumed by exact `at + text` after actually spoken).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingCareFollowup {
    pub event: Option<i64>,
    pub at: i64,
    pub text: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DailySlicesState {
    /// Local calendar day `YYYY-MM-DD`.
    pub day_key: String,
    /// Slices for today (up to 48 items).
    pub slices: Vec<DailySlice>,
}

impl DailySlicesState {
    /// Formats slices as multi-line display lines for the today-experiences block.
    pub fn render_lines(&self) -> Vec<String> {
        self.slices
            .iter()
            .filter_map(|s| {
                let text = s.text.trim();
                if text.is_empty() {
                    return None;
                }
                let p = s.period.trim();
                if p.is_empty() {
                    Some(text.to_string())
                } else {
                    Some(format!("[{p}] {text}"))
                }
            })
            .collect()
    }

    /// Compacts slices into a single-paragraph archive summary.
    pub fn format_compact(&self) -> String {
        self.render_lines().join("; ")
    }

    /// Computes total character count across all slices (excluding rendering prefix).
    pub fn total_chars(&self) -> usize {
        self.slices.iter().map(|s| s.text.chars().count()).sum()
    }
}

/// Computes local calendar day key `YYYY-MM-DD` using the given timezone offset.
pub fn local_day_key(now: f64, tz_offset_secs: i32) -> String {
    let tz =
        FixedOffset::east_opt(tz_offset_secs).unwrap_or_else(|| *chrono::Local::now().offset());
    let dt =
        tz.timestamp_opt(now as i64, 0).single().unwrap_or_else(|| tz.timestamp_opt(0, 0).single().unwrap());
    dt.format("%Y-%m-%d").to_string()
}

/// Maps local hour to morning/noon/evening period label in the active `her_lang`.
pub fn period_of_timestamp(now: f64, tz_offset_secs: i32) -> String {
    let tz =
        FixedOffset::east_opt(tz_offset_secs).unwrap_or_else(|| *chrono::Local::now().offset());
    let hour = tz.timestamp_opt(now as i64, 0).single().map(|dt| dt.hour()).unwrap_or(12);
    let her = wife_i18n::global().her();
    let key = match hour {
        5..=11 => wife_i18n::PromptKey::DailySliceMorning,
        12..=17 => wife_i18n::PromptKey::DailySliceNoon,
        _ => wife_i18n::PromptKey::DailySliceEvening,
    };
    her.text(key).into_string()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    let keep = max_chars.saturating_sub(1);
    let mut out: String = s.chars().take(keep).collect();
    out.push(wife_core::text::ELLIPSIS);
    out
}

fn pick_evict_index(slices: &[DailySlice]) -> usize {
    let pinned_count = slices.iter().filter(|s| s.pinned_care).count();
    if pinned_count <= MAX_PINNED_CARE_PROTECTED {
        if let Some(idx) = slices.iter().position(|s| !s.pinned_care) {
            return idx;
        }
    }
    0
}

fn slice_tokens(slices: &[DailySlice]) -> usize {
    slices
        .iter()
        .map(|s| 9 + approx_token_count(&s.text))
        .sum()
}

fn enforce_budget(slices: &mut Vec<DailySlice>) {
    while slices.len() > MAX_SLICES
        || slices.iter().map(|s| s.text.chars().count()).sum::<usize>() > MAX_TOTAL_CHARS
        || slice_tokens(slices) > MAX_TOTAL_TOKENS
    {
        if slices.len() <= 1 {
            break;
        }
        slices.remove(pick_evict_index(slices));
    }
}

/// Loads today's experience slices state from SQLite `kv`.
pub fn load_state(db: &Database) -> DailySlicesState {
    let mut state = saved_state(db);
    // Fetch up to 48 sources in one query; corrected slices must not trigger care or be archived.
    let ids: Vec<_> = state.slices.iter().filter_map(|s| s.source_event_id).collect();
    if !ids.is_empty() {
        let valid = db.with_conn(|conn| {
            let sql = format!("SELECT id FROM events WHERE id IN (SELECT value FROM json_each(?))
                               AND {}", OWNER_WORDS);
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map([json!(ids).to_string()], |r| r.get::<_, i64>(0))?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        }).unwrap_or_default();
        state.slices.retain(|s| s.source_event_id.is_none_or(|id| valid.contains(&id)));
    }
    state
}

fn saved_state(db: &Database) -> DailySlicesState {
    db.get_kv(KV_KEY).and_then(|v| serde_json::from_value::<DailySlicesState>(v).ok()).unwrap_or_default()
}

/// Persists today's experience slices state to SQLite `kv`.
pub fn save_state(db: &Database, state: &DailySlicesState) {
    if let Ok(val) = serde_json::to_value(state) {
        db.set_kv(KV_KEY, &val);
    }
}

fn rollover_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
enum PendingArchive {
    Group(String),
    Voice { source_event_id: i64, text: String },
}

impl PendingArchive {
    fn parts(&self) -> (&str, Option<i64>) {
        match self {
            Self::Group(text) => (text, None),
            Self::Voice { source_event_id, text } => (text, Some(*source_event_id)),
        }
    }
}

fn load_pending_archives(db: &Database) -> Vec<PendingArchive> {
    match db.get_kv(PENDING_ARCHIVE_KV_KEY) {
        Some(serde_json::Value::Array(arr)) => arr
            .into_iter()
            .filter_map(|v| serde_json::from_value::<PendingArchive>(v).ok())
            .filter(|s| !s.parts().0.trim().is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

fn save_pending_archives(db: &Database, entries: &[PendingArchive]) {
    if entries.is_empty() {
        db.set_kv(PENDING_ARCHIVE_KV_KEY, &serde_json::Value::Null);
    } else {
        db.set_kv(PENDING_ARCHIVE_KV_KEY, &json!(entries));
    }
}

pub(crate) fn retract_transcript(db: &Database, source: i64) {
    let _guard = rollover_lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut state = saved_state(db);
    let old = state.slices.len();
    state.slices.retain(|s| s.source_event_id != Some(source));
    if state.slices.len() != old {
        save_state(db, &state);
    }
    let mut pending = load_pending_archives(db);
    let old = pending.len();
    pending.retain(|entry| entry.parts().1 != Some(source));
    if pending.len() != old {
        save_pending_archives(db, &pending);
    }
}

fn is_day_key_far_ahead(state_day_key: &str, today: &str) -> bool {
    let Ok(st_date) = NaiveDate::parse_from_str(state_day_key, "%Y-%m-%d") else {
        return false;
    };
    let Ok(today_date) = NaiveDate::parse_from_str(today, "%Y-%m-%d") else {
        return false;
    };
    (st_date - today_date).num_days() > 1
}

/// Checks whether the local calendar day rolled over; if yesterday had slices, stages them in `daily_experience_pending_archive` first,
/// then archives them into long-term memory `kind = "experience"` (clears staging only after confirmed write to avoid data loss).
/// If `state.day_key` is unexpectedly more than 1 day ahead of `today` (clock jumped forward then back), safely resets to avoid permanent freeze.
pub fn rollover_if_needed(
    db: &Database,
    memory: Option<&Memory>,
    now: f64,
    tz_offset_secs: i32,
) -> Option<String> {
    let today = local_day_key(now, tz_offset_secs);
    // Hold an in-process Mutex across rollover and archive flush to prevent concurrent threads from writing duplicate memories.
    let _guard = rollover_lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut pending = load_pending_archives(db);
    let mut state = load_state(db);
    let mut newly_archived: Option<String> = None;

    // 1. Persist pending archive payload to the KV staging slot first, then clear today's slices and advance day_key.
    if !state.day_key.is_empty() {
        if today.as_str() > state.day_key.as_str() || is_day_key_far_ahead(&state.day_key, &today) {
            let prev_day_key = std::mem::replace(&mut state.day_key, today);
            let prev_slices = std::mem::take(&mut state.slices);
            if !prev_slices.is_empty() {
                let prev_state = DailySlicesState { day_key: prev_day_key, slices: prev_slices };
                let lines = prev_state.render_lines();
                // Midnight rollover may run before Listen processes a correction; keep source IDs on transcripts to avoid affecting other items in the same group.
                let mut group = Vec::new();
                let her = wife_i18n::global().her();
                for (line, slice) in lines.iter().zip(prev_state.slices.iter().filter(|s| !s.text.trim().is_empty())) {
                    if let Some(source_event_id) = slice.source_event_id.filter(|&id| db.event(id).is_some_and(|e| e.voice_input())) {
                        let entry = PendingArchive::Voice {
                            source_event_id,
                            text: her
                                .fmt_daily_slice_archive_single(&prev_state.day_key, line)
                                .into_string(),
                        };
                        if !pending.contains(&entry) {
                            pending.push(entry);
                        }
                    } else {
                        group.push(line.as_str());
                    }
                }
                for chunk in group.chunks(8) {
                    let joined = chunk.join("; ");
                    let entry = PendingArchive::Group(
                        her.fmt_daily_slice_archive_group(&prev_state.day_key, &joined)
                            .into_string(),
                    );
                    if !pending.contains(&entry) {
                        pending.push(entry);
                    }
                }
                save_pending_archives(db, &pending);
                let joined_all = lines.join("; ");
                newly_archived = Some(
                    her.fmt_daily_slice_archive_group(&prev_state.day_key, &joined_all)
                        .into_string(),
                );
            }
            save_state(db, &state);
        }
    }

    // 2. Flush staged entries into long-term memory one by one; remove from staging only after confirmed write
    //    (under FullPrivacy / !mem.enabled, leave them staged until memory is re-enabled).
    if !pending.is_empty() {
        let can_persist = memory.map(|m| m.enabled).unwrap_or(true);
        if can_persist {
            let mut remaining = Vec::new();
            for entry in &pending {
                let (text, source) = entry.parts();
                if source.is_some_and(|id| db.verified_owner_event(id).is_none()) {
                    continue;
                }
                let persisted = if let Some(mem) = memory {
                    mem.remember(text, EXPERIENCE_MEMORY_KIND, source, Some(now), None).is_some()
                } else {
                    db.execute(
                        "INSERT INTO memories(kind, content, created_at, updated_at, source_channel, source_event_id) VALUES(?, ?, ?, ?, ?, ?)",
                        &[
                            &EXPERIENCE_MEMORY_KIND,
                            &text,
                            &now,
                            &now,
                            &"daily_slices",
                            &source,
                        ],
                    )
                    .is_ok()
                };
                if !persisted {
                    remaining.push(entry.clone());
                }
            }
            save_pending_archives(db, &remaining);
        }
    }

    newly_archived
}

#[derive(Debug, Clone)]
pub struct DailySliceInput<'a> {
    pub text: &'a str,
    pub mood: &'a str,
    pub now: f64,
    pub tz_offset_secs: i32,
    pub event_id: Option<i64>,
}

/// Records one key event and mood slice for today (handles rollover and the <=48 slices / <=6000 chars budget automatically).
/// Keeps the same owner utterance; Listen decides whether it deserves a later follow-up.
pub fn record_user(db: &Database, memory: Option<&Memory>, event: i64, mood: &str, tz: i32) -> bool {
    let Some(row) = db.verified_owner_event(event) else { return false };
    store_slice(
        db,
        memory,
        &DailySliceInput {
            text: &row.text,
            mood,
            now: row.at,
            tz_offset_secs: tz,
            event_id: Some(event),
        },
    );
    true
}

pub fn record_slice(db: &Database, memory: Option<&Memory>, input: &DailySliceInput<'_>) {
    store_slice(db, memory, input)
}

fn store_slice(db: &Database, memory: Option<&Memory>, input: &DailySliceInput<'_>) {
    let text = input.text;
    let mood = input.mood;
    let now = input.now;
    let tz_offset_secs = input.tz_offset_secs;
    let event = input.event_id;
    let cleaned = text.trim();

    if cleaned.is_empty() {
        return;
    }
    let _ = rollover_if_needed(db, memory, now, tz_offset_secs);

    let _guard = rollover_lock().lock().unwrap_or_else(|e| e.into_inner());
    if event.is_some_and(|id| db.verified_owner_event(id).is_none()) {
        return;
    }
    let today = local_day_key(now, tz_offset_secs);
    let period = period_of_timestamp(now, tz_offset_secs);
    let mut state = load_state(db);
    if state.day_key.is_empty() {
        state.day_key = today;
    } else if today.as_str() < state.day_key.as_str() {
        return;
    }

    let mood_clean = mood.trim();
    let calm_label = wife_i18n::global().her().text(wife_i18n::PromptKey::DailySliceCalm);
    let safe_body = truncate_chars(cleaned, RUNAWAY_MAX_CHARS);
    let entry_text = if !mood_clean.is_empty() && mood_clean != calm_label.as_str() && mood_clean != "calm" {
        format!("{safe_body} ({mood_clean})")
    } else {
        safe_body
    };

    if state.slices.iter().any(|slice| event.is_some() && slice.source_event_id == event) {
        return;
    }
    if event.is_none()
        && state
            .slices
            .last()
            .map(|last| last.source_event_id.is_none() && last.text == entry_text)
            .unwrap_or(false)
    {
        return;
    }

    state.slices.push(DailySlice {
        period,
        text: entry_text,
        at: now as i64,
        pinned_care: false,
        care_followed_up: false,
        source_event_id: event,
    });
    enforce_budget(&mut state.slices);
    save_state(db, &state);
}

/// The model may only pin care for the current utterance or resolve one item by its prior source ID. Never clears other concerns by keyword class.
pub fn apply_attention(db: &Database, event: i64, keep: bool, resolved: &[i64], tz: i32) {
    let _guard = rollover_lock().lock().unwrap_or_else(|e| e.into_inner());
    let Some(row) = db.verified_owner_event(event) else { return };
    let mut state = load_state(db);
    if state.day_key != local_day_key(row.at, tz) {
        return;
    }
    let mut changed = false;
    for s in &mut state.slices {
        let Some(id) = s.source_event_id else {
            continue;
        };
        if id == event && keep && !s.pinned_care && !s.care_followed_up {
            s.pinned_care = true;
            changed = true;
        } else if id < event && resolved.contains(&id) && !s.care_followed_up {
            s.care_followed_up = true;
            changed = true;
        }
    }
    if changed {
        save_state(db, &state);
    }
}

pub fn concerns(db: &Database, now: f64, tz: i32) -> Vec<serde_json::Value> {
    let state = load_state(db);
    if state.day_key != local_day_key(now, tz) {
        return vec![];
    }
    let her = wife_i18n::global().her();
    let id_key = her.text(wife_i18n::PromptKey::DailySliceConcernId).into_string();
    let text_key = her.text(wife_i18n::PromptKey::DailySliceConcernText).into_string();
    state
        .slices
        .iter()
        .rev()
        .filter(|s| s.pinned_care && !s.care_followed_up && s.at <= now as i64)
        .filter_map(|s| {
            s.source_event_id.map(|id| {
                let mut m = serde_json::Map::new();
                m.insert(id_key.clone(), json!(format!("E{id}")));
                m.insert(text_key.clone(), json!(s.text));
                serde_json::Value::Object(m)
            })
        })
        .take(MAX_PINNED_CARE_PROTECTED)
        .collect()
}

/// Read-only preview for two-phase care: returns the earliest slice matching `pinned_care && !care_followed_up && (now - at) >= min_age_secs`
/// without modifying the database, so the main loop calls `mark_care_followed_up` only after actually speaking.
pub fn peek_pending_care_followup(
    db: &Database,
    now: f64,
    tz_offset_secs: i32,
    min_age_secs: i64,
) -> Option<PendingCareFollowup> {
    let _guard = rollover_lock().lock().unwrap_or_else(|e| e.into_inner());
    let today = local_day_key(now, tz_offset_secs);
    let state = load_state(db);
    if state.day_key != today || state.slices.is_empty() {
        return None;
    }
    let now_ts = now as i64;
    let min_age = min_age_secs.max(0);
    state
        .slices
        .iter()
        .filter(|s| {
            s.pinned_care
                && !s.care_followed_up
                && !s.text.trim().is_empty()
                && now_ts.saturating_sub(s.at) >= min_age
        })
        .min_by_key(|s| s.at)
        .map(|s| PendingCareFollowup { event: s.source_event_id, at: s.at, text: s.text.trim().to_string() })
}

/// Exact confirmation for two-phase care: marks `care_followed_up = true` by `at + text` only when the proactive care turn was delivered uninterrupted.
pub fn mark_care_followed_up(
    db: &Database,
    candidate: &PendingCareFollowup,
    now: f64,
    tz_offset_secs: i32,
) -> bool {
    let target = candidate.text.trim();
    if target.is_empty() {
        return false;
    }
    let _guard = rollover_lock().lock().unwrap_or_else(|e| e.into_inner());
    let today = local_day_key(now, tz_offset_secs);
    let mut state = load_state(db);
    if state.day_key != today || state.slices.is_empty() {
        return false;
    }
    if let Some(s) = state.slices.iter_mut().find(|s| {
        s.pinned_care
            && !s.care_followed_up
            && s.source_event_id == candidate.event
            && s.at == candidate.at
            && s.text.trim() == target
    }) {
        s.care_followed_up = true;

        save_state(db, &state);
        return true;
    }
    false
}

/// Atomic pop-once API: finds the earliest slice matching `pinned_care && !care_followed_up && (now - at) >= min_age_secs`,
/// atomically sets `care_followed_up = true`, persists it, and returns the summary text (each item consumed at most once).
pub fn pop_pending_care_followup(
    db: &Database,
    now: f64,
    tz_offset_secs: i32,
    min_age_secs: i64,
) -> Option<String> {
    let _guard = rollover_lock().lock().unwrap_or_else(|e| e.into_inner());
    let today = local_day_key(now, tz_offset_secs);
    let mut state = load_state(db);
    if state.day_key != today || state.slices.is_empty() {
        return None;
    }
    let now_ts = now as i64;
    let min_age = min_age_secs.max(0);
    let best_idx = state
        .slices
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            s.pinned_care
                && !s.care_followed_up
                && !s.text.trim().is_empty()
                && now_ts.saturating_sub(s.at) >= min_age
        })
        .min_by_key(|(_, s)| s.at)
        .map(|(i, _)| i)?;

    state.slices[best_idx].care_followed_up = true;
    let summary = state.slices[best_idx].text.trim().to_string();
    save_state(db, &state);
    Some(summary)
}

/// Loads rendered lines for the current calendar day (never mixes yesterday's slices into today even before rollover).
pub fn load_today_lines(db: &Database, now: f64, tz_offset_secs: i32) -> Vec<String> {
    let today = local_day_key(now, tz_offset_secs);
    let state = load_state(db);
    if state.day_key != today || state.slices.is_empty() {
        return Vec::new();
    }
    state.render_lines()
}

/// Extracts morning/noon/evening slices from today's timeline (used by offline `wife_render` when `today_slices` is omitted).
pub fn extract_from_timeline(timeline: &[TimelineItem], now: f64, tz_offset_secs: i32) -> Vec<String> {
    let today = local_day_key(now, tz_offset_secs);
    let mut slices: Vec<DailySlice> = Vec::new();
    for item in timeline {
        if item.unsure || item.misheard || item.disputed
            || item.ts <= 0.0 || local_day_key(item.ts, tz_offset_secs) != today {
            continue;
        }
        let body = item.content.trim();
        if body.is_empty() {
            continue;
        }
        if !matches!(item.kind.as_str(), "user" | "self" | "perception") {
            continue;
        }
        let period = period_of_timestamp(item.ts, tz_offset_secs);
        let text = truncate_chars(body, RUNAWAY_MAX_CHARS);
        if slices.last().map(|s| s.text == text).unwrap_or(false) {
            continue;
        }
        slices.push(DailySlice {
            period,
            text,
            at: item.ts as i64,
            pinned_care: false,
            care_followed_up: false,
            source_event_id: Some(item.event_id),
        });
    }
    enforce_budget(&mut slices);
    let state = DailySlicesState { day_key: today, slices };
    state.render_lines()
}

/// Convenience writer for replacing the current day's slice snapshot (for tests or external injection).
pub fn set_today_slices_raw(db: &Database, lines: &[String], now: f64, tz_offset_secs: i32) {
    let _guard = rollover_lock().lock().unwrap_or_else(|e| e.into_inner());
    let today = local_day_key(now, tz_offset_secs);
    let period = period_of_timestamp(now, tz_offset_secs);
    let mut slices: Vec<DailySlice> = lines
        .iter()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .map(|l| DailySlice {
            period: period.clone(),
            text: l.to_string(),
            at: now as i64,
            pinned_care: false,
            care_followed_up: false,
            source_event_id: None,
        })
        .collect();
    enforce_budget(&mut slices);
    let val = json!({
        "day_key": today,
        "slices": slices,
    });
    db.set_kv(KV_KEY, &val);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    const TZ_SHANGHAI: i32 = 8 * 3600;

    fn ts_utc8(y: i32, m: u32, d: u32, h: u32, min: u32) -> f64 {
        let tz = FixedOffset::east_opt(TZ_SHANGHAI).unwrap();
        tz.with_ymd_and_hms(y, m, d, h, min, 0).single().unwrap().timestamp() as f64
    }

    fn daily_fx() -> &'static serde_json::Value {
        static FX: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
        FX.get_or_init(|| {
            serde_json::from_str(include_str!("../../tests/fixtures/daily_slices.json")).unwrap()
        })
    }

    #[test]
    fn test_daily_slices_budget_and_overnight_rollover_to_experience_memory() {
        let fx = daily_fx();
        let db = Arc::new(Database::open(":memory:").unwrap());
        let mem = Memory::new(Arc::clone(&db), None, true);

        // Insert 7 slices across morning/noon/evening on one day; verify <=48 items and <=6000 chars.
        let t_morn = ts_utc8(2026, 12, 9, 8, 30);
        let t_noon = ts_utc8(2026, 12, 9, 13, 15);
        let t_eve = ts_utc8(2026, 12, 9, 21, 0);

        for item in fx["budget_slices"].as_array().unwrap() {
            let at = match item["offset"].as_str().unwrap() {
                "morn_0" => t_morn,
                "morn_3600" => t_morn + 3600.0,
                "noon_0" => t_noon,
                "noon_7200" => t_noon + 7200.0,
                "eve_m3600" => t_eve - 3600.0,
                "eve_0" => t_eve,
                "eve_1800" => t_eve + 1800.0,
                other => panic!("unexpected offset: {other}"),
            };
            record_slice(
                &db,
                Some(&mem),
                &DailySliceInput {
                    text: item["text"].as_str().unwrap(),
                    mood: item["mood"].as_str().unwrap(),
                    now: at,
                    tz_offset_secs: TZ_SHANGHAI,
                    event_id: None,
                },
            );
        }

        let st = load_state(&db);
        assert_eq!(st.day_key, "2026-12-09");
        assert!(st.slices.len() <= MAX_SLICES, "slices len={}", st.slices.len());
        assert!(st.slices.len() >= 3);
        assert!(
            st.total_chars() <= MAX_TOTAL_CHARS,
            "total_chars={} exceeds {}",
            st.total_chars(),
            MAX_TOTAL_CHARS
        );
        let lines = load_today_lines(&db, t_eve + 2000.0, TZ_SHANGHAI);
        assert!(!lines.is_empty());
        let her = wife_i18n::global().her();
        let noon_prefix = format!("[{}]", her.text(wife_i18n::PromptKey::DailySliceNoon).as_str());
        let eve_prefix = format!("[{}]", her.text(wife_i18n::PromptKey::DailySliceEvening).as_str());
        assert!(lines.iter().any(|l| l.starts_with(&noon_prefix) || l.starts_with(&eve_prefix)));

        // Next calendar day (00:10): today's lines are empty; rollover archives into kind="experience" and clears slices.
        let next_day = ts_utc8(2026, 12, 10, 0, 10);
        assert!(load_today_lines(&db, next_day, TZ_SHANGHAI).is_empty());

        let archived = rollover_if_needed(&db, Some(&mem), next_day, TZ_SHANGHAI)
            .expect("overnight rollover must archive yesterday's slices");
        assert!(archived.contains("2026-12-09"));
        assert!(load_state(&db).slices.is_empty());
        assert_eq!(load_state(&db).day_key, "2026-12-10");

        // Verify memories table persisted kind="experience".
        let exp_rows: Vec<String> = db.with_conn(|conn| {
            let mut stmt = conn.prepare("SELECT content FROM memories WHERE kind = 'experience'").unwrap();
            stmt.query_map([], |r| r.get(0)).unwrap().filter_map(Result::ok).collect()
        });
        assert_eq!(exp_rows.len(), 1);
        assert!(exp_rows[0].contains("2026-12-09"));
    }

    #[test]
    fn test_rollover_ignores_late_older_day_and_is_atomic_under_concurrency() {
        let fx = daily_fx();
        let db = Arc::new(Database::open(":memory:").unwrap());
        let mem = Arc::new(Memory::new(Arc::clone(&db), None, true));

        let t_day1 = ts_utc8(2026, 12, 9, 23, 50);
        let t_day2 = ts_utc8(2026, 12, 10, 0, 5);
        record_slice(
            &db,
            Some(&mem),
            &DailySliceInput {
                text: fx["rollover_day1_text"].as_str().unwrap(),
                mood: fx["rollover_day1_mood"].as_str().unwrap(),
                now: t_day1,
                tz_offset_secs: TZ_SHANGHAI,
                event_id: None,
            },
        );

        // 1. Normal midnight rollover to 2026-12-10.
        let first = rollover_if_needed(&db, Some(&mem), t_day2, TZ_SHANGHAI);
        assert!(first.is_some());
        assert_eq!(load_state(&db).day_key, "2026-12-10");

        // 2. Late yesterday timestamp after midnight must not roll day_key backward or pollute today's slices.
        let late_ts = ts_utc8(2026, 12, 9, 23, 59);
        assert!(rollover_if_needed(&db, Some(&mem), late_ts, TZ_SHANGHAI).is_none());
        record_slice(
            &db,
            Some(&mem),
            &DailySliceInput {
                text: fx["rollover_late_text"].as_str().unwrap(),
                mood: fx["rollover_day1_mood"].as_str().unwrap(),
                now: late_ts,
                tz_offset_secs: TZ_SHANGHAI,
                event_id: None,
            },
        );
        let st_after_late = load_state(&db);
        assert_eq!(st_after_late.day_key, "2026-12-10");
        assert!(st_after_late.slices.is_empty());

        // 3. Concurrent rollovers archive only once without duplicating memories rows.
        record_slice(
            &db,
            Some(&mem),
            &DailySliceInput {
                text: fx["rollover_day2_text"].as_str().unwrap(),
                mood: fx["rollover_day2_mood"].as_str().unwrap(),
                now: t_day2 + 3600.0,
                tz_offset_secs: TZ_SHANGHAI,
                event_id: None,
            },
        );
        let t_day3 = ts_utc8(2026, 12, 11, 0, 2);
        let mut handles = Vec::new();
        for _ in 0..4 {
            let db_c = Arc::clone(&db);
            let mem_c = Arc::clone(&mem);
            handles.push(std::thread::spawn(move || {
                rollover_if_needed(&db_c, Some(&mem_c), t_day3, TZ_SHANGHAI)
            }));
        }
        let archived_count = handles.into_iter().filter_map(|h| h.join().ok().flatten()).count();
        assert_eq!(archived_count, 1, "concurrent rollover must archive exactly once");
        assert_eq!(load_state(&db).day_key, "2026-12-11");

        let day2_rows: Vec<String> = db.with_conn(|conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT content FROM memories WHERE kind = 'experience' AND content LIKE '2026-12-10%'",
                )
                .unwrap();
            stmt.query_map([], |r| r.get(0)).unwrap().filter_map(Result::ok).collect()
        });
        assert_eq!(day2_rows.len(), 1);
    }

    #[test]
    fn care_follows_the_model_and_source_even_for_identical_short_utterances() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let now = ts_utc8(2026, 12, 10, 12, 10);
        let insert = |text: &str, at: f64| {
            let id = db.add_event("user", text, "master", Some(at), Default::default()).unwrap();
            assert!(record_user(&db, None, id, "", TZ_SHANGHAI));
            id
        };
        let fx = daily_fx();
        let failed = fx["care_failed_again"].as_str().unwrap();
        let hungry = fx["care_hungry"].as_str().unwrap();
        let id_key = wife_i18n::global().her().text(wife_i18n::PromptKey::DailySliceConcernId).into_string();
        let a = insert(failed, now);
        let b = insert(failed, now + 5.);
        let c = insert(hungry, now + 8.);
        assert!(concerns(&db, now + 9., TZ_SHANGHAI).is_empty());
        apply_attention(&db, a, true, &[], TZ_SHANGHAI);
        apply_attention(&db, b, true, &[], TZ_SHANGHAI);
        assert_eq!(concerns(&db, now + 9., TZ_SHANGHAI).len(), 2);
        apply_attention(&db, c, false, &[a], TZ_SHANGHAI);
        assert_eq!(concerns(&db, now + 9., TZ_SHANGHAI)[0][id_key.as_str()], format!("E{b}"));
        for i in 0..MAX_SLICES {
            insert(&format!("{i}"), now + 30. + i as f64);
        }
        assert!(peek_pending_care_followup(&db, now + 100., TZ_SHANGHAI, 2700).is_none());
        let p = peek_pending_care_followup(&db, now + 3000., TZ_SHANGHAI, 2700).unwrap();
        assert_eq!(p.event, Some(b));
        assert!(mark_care_followed_up(&db, &p, now + 3010., TZ_SHANGHAI));
        assert!(!mark_care_followed_up(&db, &p, now + 3020., TZ_SHANGHAI));
        assert!(concerns(&db, now + 3050., TZ_SHANGHAI).is_empty());
    }

    #[test]
    fn legacy_text_is_never_interpreted_and_length_is_not_a_priority_signal() {
        let db = Database::open(":memory:").unwrap();
        let now = ts_utc8(2026, 12, 10, 12, 10);
        let fx = daily_fx();
        db.set_kv(
            KV_KEY,
            &json!({
                "day_key": "2026-12-10",
                "slices": [{
                    "period": fx["period_morning"],
                    "text": fx["care_hungry"],
                    "at": now as i64
                }]
            }),
        );
        let old = load_state(&db);
        assert!(!old.slices[0].pinned_care);
        let event = db.add_event("user", &"1".repeat(300), "master", Some(now), Default::default()).unwrap();
        record_user(&db, None, event, "", TZ_SHANGHAI);
        apply_attention(&db, event, true, &[], TZ_SHANGHAI);
        let pending = peek_pending_care_followup(&db, now + 3000., TZ_SHANGHAI, 2700).unwrap();
        assert_eq!(pending.event, Some(event));
        assert_eq!(db.event(event).unwrap().text.chars().count(), 300);
        // No tight 200-char scissor: full utterance is preserved and budgeted cleanly by ContextBudget.
        assert_eq!(pending.text.chars().count(), 300);
        let other = db.add_event("perception", "x", "speaker", Some(now + 1.), Default::default()).unwrap();
        assert!(!record_user(&db, None, other, "", TZ_SHANGHAI));
        apply_attention(&db, other, false, &[event], TZ_SHANGHAI);
        assert!(!concerns(&db, now + 9., TZ_SHANGHAI).is_empty());
    }

    #[test]
    fn test_rollover_full_privacy_pending_archive_and_future_clock_recovery() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let mem_off = Memory::new(Arc::clone(&db), None, false);
        let mem_on = Memory::new(Arc::clone(&db), None, true);

        let t_day1 = ts_utc8(2026, 12, 9, 20, 0);
        let t_day2 = ts_utc8(2026, 12, 10, 8, 0);
        let fx = daily_fx();
        record_slice(
            &db,
            Some(&mem_off),
            &DailySliceInput {
                text: fx["privacy_rain_text"].as_str().unwrap(),
                mood: fx["rollover_day1_mood"].as_str().unwrap(),
                now: t_day1,
                tz_offset_secs: TZ_SHANGHAI,
                event_id: None,
            },
        );

        // Under FullPrivacy (!mem.enabled), rollover does not write memories and instead stages into daily_experience_pending_archive.
        let archived = rollover_if_needed(&db, Some(&mem_off), t_day2, TZ_SHANGHAI);
        assert!(archived.is_some());
        assert!(!load_pending_archives(&db).is_empty());
        let count_while_private: i64 = db.with_conn(|conn| {
            conn.query_row("SELECT COUNT(*) FROM memories WHERE kind = 'experience'", [], |r| r.get(0))
                .unwrap()
        });
        assert_eq!(count_while_private, 0);

        // After memory is re-enabled, rollover_if_needed flushes and clears the staged archive.
        let _ = rollover_if_needed(&db, Some(&mem_on), t_day2 + 60.0, TZ_SHANGHAI);
        assert!(load_pending_archives(&db).is_empty());
        let count_after_flush: i64 = db.with_conn(|conn| {
            conn.query_row("SELECT COUNT(*) FROM memories WHERE kind = 'experience'", [], |r| r.get(0))
                .unwrap()
        });
        assert_eq!(count_after_flush, 1);

        // Clock jump forward then back: if state.day_key is >1 day ahead of today, recover safely instead of freezing.
        let future_state = DailySlicesState {
            day_key: "2027-02-01".to_string(),
            slices: vec![DailySlice {
                period: fx["period_morning"].as_str().unwrap().to_string(),
                text: fx["future_clock_text"].as_str().unwrap().to_string(),
                at: ts_utc8(2027, 2, 1, 9, 0) as i64,
                pinned_care: false,
                care_followed_up: false,
                source_event_id: None,
            }],
        };
        save_state(&db, &future_state);
        let recovered_text = fx["recovered_text"].as_str().unwrap();
        record_slice(
            &db,
            Some(&mem_on),
            &DailySliceInput {
                text: recovered_text,
                mood: fx["rollover_day2_mood"].as_str().unwrap(),
                now: t_day2 + 120.0,
                tz_offset_secs: TZ_SHANGHAI,
                event_id: None,
            },
        );
        let recovered = load_state(&db);
        assert_eq!(recovered.day_key, "2026-12-10");
        assert!(recovered.slices.iter().any(|s| s.text.contains(recovered_text)));
    }
}
