//! Layer 0 clock helpers, timeline formatting, and `KvStore` read abstraction.
//! Zero imports from Layers 1-3.

use crate::core_types::sanitize::sanitize_untrusted_external_text;
use chrono::{DateTime, Datelike, FixedOffset, Local, TimeZone, Timelike};
use serde_json::Value;
use std::time::{SystemTime, UNIX_EPOCH};

/// Minimal Layer-0 key-value lookup trait implemented by `storage::db::Database`.
pub trait KvStore {
    fn get_kv_value(&self, key: &str) -> Option<Value>;
}

impl<T: KvStore + ?Sized> KvStore for std::sync::Arc<T> {
    fn get_kv_value(&self, key: &str) -> Option<Value> {
        (**self).get_kv_value(key)
    }
}

pub fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn run_started(store: &impl KvStore) -> f64 {
    store
        .get_kv_value("run_started")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0)
}

pub fn dt_of(stamp: f64, tz_offset_secs: i32) -> DateTime<FixedOffset> {
    let offset = FixedOffset::east_opt(tz_offset_secs).unwrap_or_else(|| *Local::now().offset());
    let secs = stamp.floor() as i64;
    let nanos = ((stamp - stamp.floor()).max(0.0) * 1e9) as u32;
    offset
        .timestamp_opt(secs, nanos.min(999_999_999))
        .single()
        .unwrap_or_else(|| Local::now().with_timezone(&offset))
}

pub fn ago(stamp: f64, now: f64, tz_offset_secs: i32) -> String {
    let seconds = (now - stamp).max(0.0);
    if seconds < 60.0 {
        return "just_now".to_string();
    }
    if seconds < 3600.0 {
        return format!("{}m_ago", (seconds / 60.0) as i64);
    }
    if seconds < 24.0 * 3600.0 {
        return format!("{}h_ago", (seconds / 3600.0) as i64);
    }
    let then = dt_of(stamp, tz_offset_secs);
    let now_dt = dt_of(now, tz_offset_secs);
    let days = (now_dt.date_naive() - then.date_naive()).num_days();
    format!("{days}d_ago")
}

pub fn span(seconds: f64) -> String {
    let s = seconds.max(0.0) as i64;
    if s < 60 {
        format!("{s}s")
    } else if s < 3600 {
        format!("{}m", s / 60)
    } else if s < 2 * 86400 {
        format!("{}h", s / 3600)
    } else {
        format!("{}d", s / 86400)
    }
}

pub fn clock_str(dt: &DateTime<FixedOffset>) -> String {
    format!("{:02}:{:02}", dt.hour(), dt.minute())
}

pub fn date_str(dt: &DateTime<FixedOffset>) -> String {
    dt.format("%Y-%m-%d").to_string()
}

pub fn day_str(then: &DateTime<FixedOffset>, _now: &DateTime<FixedOffset>) -> String {
    then.format("%Y-%m-%d %H:%M").to_string()
}

pub fn absolute_title(dt: &DateTime<FixedOffset>) -> String {
    dt.format("%m-%d %H:%M").to_string()
}

pub fn day_period_key(hour: u32) -> wife_i18n::PromptKey {
    use wife_i18n::PromptKey;
    match hour {
        0..=4 => PromptKey::DayPeriodDawn,
        5..=7 => PromptKey::DayPeriodMorning,
        8..=10 => PromptKey::DayPeriodForenoon,
        11..=13 => PromptKey::DayPeriodNoon,
        14..=16 => PromptKey::DayPeriodAfternoon,
        17..=18 => PromptKey::DayPeriodEvening,
        19..=21 => PromptKey::DayPeriodNight,
        _ => PromptKey::DayPeriodLateNight,
    }
}

pub fn format_clock_anchor(her: &wife_i18n::HerLocale<'_>, dt: &DateTime<FixedOffset>) -> String {
    use wife_i18n::PromptKey;
    let wk = match dt.weekday() {
        chrono::Weekday::Mon => PromptKey::WeekdayMon,
        chrono::Weekday::Tue => PromptKey::WeekdayTue,
        chrono::Weekday::Wed => PromptKey::WeekdayWed,
        chrono::Weekday::Thu => PromptKey::WeekdayThu,
        chrono::Weekday::Fri => PromptKey::WeekdayFri,
        chrono::Weekday::Sat => PromptKey::WeekdaySat,
        chrono::Weekday::Sun => PromptKey::WeekdaySun,
    };
    let period = day_period_key(dt.hour());
    let date = dt.format("%Y-%m-%d").to_string();
    let time = dt.format("%H:%M").to_string();
    her.fmt_section_clock_anchor(
        &date,
        her.text(period).as_str(),
        &time,
        her.text(wk).as_str(),
    )
    .into_string()
}

pub fn should_emit_time_anchor(
    prev_turn_ts: Option<f64>,
    now: f64,
    has_due_thread: bool,
    tz_offset_secs: i32,
) -> bool {
    if has_due_thread {
        return true;
    }
    let Some(prev) = prev_turn_ts else {
        return true;
    };
    if (now - prev) >= 120.0 {
        return true;
    }
    let tz = FixedOffset::east_opt(tz_offset_secs).unwrap_or_else(|| FixedOffset::east_opt(0).unwrap());
    let prev_dt = tz.timestamp_opt(prev as i64, 0).single();
    let now_dt = tz.timestamp_opt(now as i64, 0).single();
    match (prev_dt, now_dt) {
        (Some(p), Some(n)) => p.date_naive() != n.date_naive() || p.hour() != n.hour(),
        _ => false,
    }
}

pub fn instant_rank(kind: &str) -> i32 {
    match kind {
        "thought" => 1,
        "self" => 2,
        "held_back" => 3,
        _ => 0,
    }
}

#[derive(Debug, Clone)]
pub struct TimelineItem {
    pub sources: u8,
    pub ts: f64,
    pub rank: i32,
    pub event_id: i64,
    pub source_id: String,
    pub at: String,
    pub kind: String,
    pub content: String,
    pub disputed: bool,
    pub misheard: bool,
    pub unsure: bool,
    pub channel: String,
    pub named: String,
    pub perception_kind: String,
    pub modality: String,
    pub source: String,
    pub interpretation: String,
    pub inner_thought: String,
    pub next_thought_seed: String,
    pub fresh: bool,
    pub since: f64,
    pub then: String,
    pub gap: i64,
}

pub fn via_labels(channel: &str) -> (&str, &str) {
    match channel {
        "wife-mobile" => ("mobile", "mobile"),
        "" => ("", ""),
        other => (other, other),
    }
}

pub fn render_timeline_line(item: &TimelineItem) -> String {
    let (his, hers) = via_labels(&item.channel);
    let his_s = if his.is_empty() {
        String::new()
    } else {
        format!(" ({his})")
    };
    let hers_s = if hers.is_empty() {
        String::new()
    } else {
        format!(" ({hers})")
    };
    match item.kind.as_str() {
        "user" => {
            let mm = if item.misheard {
                " [misheard]"
            } else if item.unsure {
                " [unsure]"
            } else {
                ""
            };
            format!("him{his_s} [{}]: {}{mm}", item.source_id, item.content)
        }
        "self" => {
            let disp = if item.disputed { " [disputed]" } else { "" };
            format!("her{hers_s}: {}{disp}{}", item.content, item.named)
        }
        "held_back" => format!("held_back: {}", item.content),
        "music" => {
            let clean_source = sanitize_untrusted_external_text(&item.source);
            let where_s = if !clean_source.is_empty() && clean_source != "pc" {
                format!("music({clean_source})")
            } else {
                "music".to_string()
            };
            let c = sanitize_untrusted_external_text(&item.content);
            if c.is_empty() {
                where_s
            } else {
                format!("{where_s}: {c}")
            }
        }
        "thought" => {
            let seed = if item.next_thought_seed.is_empty() {
                String::new()
            } else {
                format!(" (next: {})", item.next_thought_seed)
            };
            let body = if !item.inner_thought.is_empty() {
                &item.inner_thought
            } else {
                &item.interpretation
            };
            format!("thought: {body}{seed}{}", item.named)
        }
        _ => {
            let clean_content = sanitize_untrusted_external_text(&item.content);
            if item.perception_kind == "paralinguistic" {
                format!("audio: {clean_content}")
            } else if item.modality == "camera" {
                format!("camera: {clean_content}")
            } else if item.modality == "touch" {
                format!("touch: {clean_content}")
            } else if !item.source.is_empty() {
                let clean_source = sanitize_untrusted_external_text(&item.source);
                let where_s = if !clean_source.is_empty() && clean_source != "pc" {
                    format!("pc({clean_source})")
                } else {
                    "pc".to_string()
                };
                if item.perception_kind == "computer_voice" {
                    format!("{where_s} audio: {clean_content}")
                } else {
                    format!("{where_s} speech: {clean_content}")
                }
            } else if item.modality == "own" {
                format!("own: {clean_content}")
            } else {
                let label = if item.perception_kind == "action_result" {
                    "action_result"
                } else if matches!(item.modality.as_str(), "audio" | "voice") {
                    "audio"
                } else {
                    "vision"
                };
                format!("{label}: {clean_content}")
            }
        }
    }
}
