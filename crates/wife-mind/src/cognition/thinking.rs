use std::collections::BTreeMap;

use chrono::{FixedOffset, NaiveTime, TimeZone, Timelike};

use crate::cognition::snapshot::running_game;
use crate::core_types::clock::run_started;
use crate::core_types::emotion_constants::{format_feeling_for_locale, FeelingId};
use crate::core_types::policy::EffectivePolicy;
use crate::domain::presence::HERE_SECONDS;
use crate::domain::threads::Threads;
use crate::storage::db::{Database, DesktopPerceptionMatch};
use wife_i18n::PromptKey;

pub struct QuietReasonRequest<'a> {
    pub db: &'a Database,
    pub policy: &'a EffectivePolicy,
    pub threads: &'a Threads,
    pub now: f64,
    pub tz: FixedOffset,
    pub activity: &'a str,
    pub idle: f64,
    pub quiet: f64,
    pub mood: &'a BTreeMap<String, String>,
    pub away: bool,
    pub mobile: bool,
}

pub const SHARED: [&str; 2] = ["game", "video"];
pub const SETTLE_SECONDS: f64 = 4.0;
pub const SETTLE_MAX_SECONDS: f64 = 15.0;
pub const HUSH_SECONDS: f64 = 1800.0;
pub const VOICE_GAP_SECONDS: f64 = 3.0;
pub const VOICE_GAP_WAIT_SECONDS: f64 = 15.0;
pub const DRIFT_REWAKE_GAP: f64 = 60.0;
pub const QUIET_WAKES: [f64; 12] = [
    300.0, 900.0, 1800.0, 3600.0, 7200.0, 14400.0, 28800.0, 57600.0, 86400.0, 129600.0, 172800.0,
    259200.0,
];
pub const FOLLOW_UP_RETRY: f64 = 900.0;
pub const WAKE_UP_HINT: &str = "wake_up_due";
pub const SEEN_FOR: f64 = 3600.0;
pub const LEFT_AFTER: f64 = 300.0;
pub const SCREEN_FRESH: f64 = 600.0;
pub const LONGING: [&str; 3] = ["longing", "anxious", "scared"];
pub const QUIET_FREE: (f64, f64) = (1800.0, 3600.0);
pub const SOON: f64 = 1800.0;
pub const LONG_GAME: f64 = 3600.0;
pub const TOLD_WITHIN: f64 = 6.0 * 3600.0;
pub const MEALS: [(&str, &str, &str); 2] = [("11:30", "13:00", "lunch"), ("17:30", "19:00", "dinner")];
pub const SMALL_HOURS: (&str, &str) = ("00:00", "04:00");

pub fn phone_ok(config: &serde_json::Value) -> bool {
    config
        .get("phone_messages_enabled")
        .and_then(|v| v.as_bool())
        .unwrap_or(true)
}

pub fn next_clock(now: f64, clock: Option<&str>, tz: FixedOffset) -> f64 {
    let parsed = clock
        .and_then(|s| NaiveTime::parse_from_str(s.trim(), "%H:%M").ok())
        .unwrap_or_else(|| NaiveTime::from_hms_opt(7, 0, 0).unwrap());
    let dt = tz
        .timestamp_opt(now as i64, 0)
        .single()
        .unwrap_or_else(|| tz.timestamp_opt(0, 0).unwrap());
    let today_target = dt.date_naive().and_time(parsed);
    let candidate = tz
        .from_local_datetime(&today_target)
        .single()
        .unwrap_or(dt)
        .timestamp() as f64;
    if candidate > now {
        candidate
    } else {
        candidate + 86400.0
    }
}

pub fn remark_gap(nudge: f64) -> f64 {
    let n = nudge.clamp(0.0, 100.0) / 100.0;
    120.0 + 3480.0 * (1.0 - n).powi(3)
}

pub fn in_window(now_ts: f64, start: &str, end: &str, tz: FixedOffset) -> bool {
    let (Ok(s), Ok(e)) = (
        NaiveTime::parse_from_str(start, "%H:%M"),
        NaiveTime::parse_from_str(end, "%H:%M"),
    ) else {
        return false;
    };
    let t = tz
        .timestamp_opt(now_ts as i64, 0)
        .single()
        .unwrap_or_else(|| tz.timestamp_opt(0, 0).unwrap())
        .time();
    if s <= e {
        t >= s && t < e
    } else {
        t >= s || t < e
    }
}

pub fn quiet_wakes_count(elapsed: f64) -> usize {
    let days = if elapsed >= QUIET_WAKES[QUIET_WAKES.len() - 1] {
        ((elapsed - QUIET_WAKES[QUIET_WAKES.len() - 1]) / 86400.0).floor() as usize
    } else {
        0
    };
    QUIET_WAKES.iter().filter(|&&w| elapsed >= w).count() + days
}

/// Freshness compares structured objects; changing display text alone does not count as a new activity.
pub fn new_to_her(db: &Database, event_id: i64) -> bool {
    let Some(row) = db.event(event_id).filter(|r| r.kind == "perception") else { return false };
    let m = &row.meta;
    if m["perception_kind"] == "game" || m.get("addon_id").is_some() {
        return true;
    }
    let modality = m["modality"].as_str().unwrap_or("");
    let app = match modality {
        "vision" => return false,
        "media" if m["playing"] != true || m["attended"] != true => return false,
        "media" => m["app"].as_str().unwrap_or(""),
        "window" if m["active"] != true => return false,
        "window" => m["process"].as_str().unwrap_or(""),
        _ => return true,
    };
    let title = m["title"].as_str().unwrap_or("");
    let since = run_started(db).max(row.at - SEEN_FOR);
    !db.has_matching_desktop_perception(&DesktopPerceptionMatch {
        since,
        until: row.at,
        before_id: event_id,
        modality,
        app,
        title,
    })
}

fn said_since(db: &Database, at: f64, kinds: &[&str]) -> bool {
    db.has_event_since(kinds, at)
}

pub fn quiet_reason(req: &QuietReasonRequest<'_>) -> (String, bool) {
    let QuietReasonRequest {
        db,
        policy,
        threads,
        now,
        tz,
        activity,
        idle,
        quiet,
        mood,
        away,
        mobile,
    } = *req;
    let soon: Vec<_> = threads
        .open_threads_at(20, Some(now))
        .into_iter()
        .filter(|t| !t.is_wake() && t.follow_up_at.is_some_and(|f| now < f && f <= now + SOON))
        .collect();
    if let Some(first) = soon.first() {
        return (first.summary.clone(), false);
    }
    let own = db.latest_own_perception();
    if let Some((at, txt)) = own {
        if now - at < TOLD_WITHIN && !said_since(db, at, &["self", "user"]) {
            return (txt, false);
        }
    }
    let her = wife_i18n::global().her();
    if !mobile && activity == "game" && policy.preferences.sees_screen {
        if let Some(game) = running_game(db, now) {
            if now - game.at >= LONG_GAME && !said_since(db, game.at + LONG_GAME, &["self"]) {
                return (
                    her.fmt_proactive_trigger_kind_long_game(&game.text)
                        .into_string(),
                    false,
                );
            }
        }
    }

    let dt = tz
        .timestamp_opt(now as i64, 0)
        .single()
        .unwrap_or_else(|| tz.timestamp_opt(0, 0).unwrap());
    for (start, end, meal) in MEALS {
        let sh: u32 = start[..2].parse().unwrap_or(0);
        let sm: u32 = start[3..].parse().unwrap_or(0);
        let began_dt = dt.date_naive().and_hms_opt(sh, sm, 0).unwrap();
        let began = tz
            .from_local_datetime(&began_dt)
            .single()
            .unwrap_or(dt)
            .timestamp() as f64;
        if in_window(now, start, end, tz) && !said_since(db, began, &["self"]) {
            let key = if meal == "lunch" {
                PromptKey::ProactiveTriggerKindMealLunch
            } else {
                PromptKey::ProactiveTriggerKindMealDinner
            };
            return (her.text(key).into_string(), false);
        }
    }
    if !mobile
        && idle < HERE_SECONDS
        && in_window(now, SMALL_HOURS.0, SMALL_HOURS.1, tz)
        && !said_since(db, now - 4.0 * 3600.0, &["self"])
    {
        let hour = dt.hour().to_string();
        return (
            her.fmt_proactive_trigger_kind_late_night(&hour)
                .into_string(),
            true,
        );
    }
    let last_said_at = db.latest_self_event_at();
    if !mobile {
        let cutoff = (now - SCREEN_FRESH).max(last_said_at);
        let screen = db.latest_vision_text_after(cutoff);
        if let Some(s) = screen {
            return (s, false);
        }
    }
    let quiet_mins = (quiet.max(0.0) / 60.0).floor().min(u32::MAX as f64) as u32;
    if away {
        for (name, word) in mood {
            let ascii_key = FeelingId::from_card_or_ascii(name)
                .map(|f| f.as_str())
                .unwrap_or(name.as_str());
            if LONGING.contains(&ascii_key) {
                let localized_feeling = if !word.is_empty() && !word.is_ascii() {
                    word.clone()
                } else {
                    format_feeling_for_locale(&her, ascii_key, word)
                };
                return (
                    her.fmt_proactive_trigger_kind_quiet_absence_feeling(
                        &localized_feeling,
                        quiet_mins,
                    )
                    .into_string(),
                    false,
                );
            }
        }
    }
    if quiet >= QUIET_FREE.0 && quiet < QUIET_FREE.1 {
        (
            her.fmt_proactive_trigger_kind_quiet_absence(quiet_mins)
                .into_string(),
            false,
        )
    } else {
        (String::new(), false)
    }
}

/// Injectable idle-time provider so `wife-mind` stays 100% free of Win32 FFI.
pub trait IdleTimeSource: Send + Sync {
    fn idle_seconds(&self) -> f64;
}

static IDLE_TIME_SOURCE: std::sync::OnceLock<std::sync::Arc<dyn IdleTimeSource>> =
    std::sync::OnceLock::new();

pub fn set_idle_time_source(source: std::sync::Arc<dyn IdleTimeSource>) {
    let _ = IDLE_TIME_SOURCE.set(source);
}

pub fn idle_seconds() -> f64 {
    IDLE_TIME_SOURCE
        .get()
        .map(|s| s.idle_seconds())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn quiet_reason_emits_pure_ja_without_ascii_trigger_labels() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let policy = EffectivePolicy::default();
        let tz = FixedOffset::east_opt(8 * 3600).unwrap();
        let threads = Threads::new(Arc::clone(&db), 8 * 3600);

        // 15:00 local (outside meal and late-night windows) -> away + longing triggers pure JA call-out
        let ts = chrono::DateTime::parse_from_rfc3339("2026-12-10T15:00:00+08:00")
            .unwrap()
            .timestamp() as f64;
        let mut mood = BTreeMap::new();
        mood.insert("longing".to_string(), "quite".to_string());
        let (reason, late) = quiet_reason(&QuietReasonRequest {
            db: &db,
            policy: &policy,
            threads: &threads,
            now: ts,
            tz,
            activity: "idle",
            idle: 4000.0,
            quiet: 2400.0,
            mood: &mood,
            away: true,
            mobile: false,
        });
        assert!(!late);
        assert!(!reason.is_empty());
        assert!(
            !reason.contains("quiet_mins")
                && !reason.contains("feeling:")
                && !reason.contains("longing"),
            "quiet_reason must not emit raw ASCII labels: {reason}"
        );
        assert!(reason.chars().any(|c| !c.is_ascii()), "must be Japanese: {reason}");

        // 12:00 local -> lunch window pure JA
        let lunch_ts = chrono::DateTime::parse_from_rfc3339("2026-12-10T12:00:00+08:00")
            .unwrap()
            .timestamp() as f64;
        let (meal_reason, _) = quiet_reason(&QuietReasonRequest {
            db: &db,
            policy: &policy,
            threads: &threads,
            now: lunch_ts,
            tz,
            activity: "idle",
            idle: 10.0,
            quiet: 600.0,
            mood: &BTreeMap::new(),
            away: false,
            mobile: false,
        });
        assert!(!meal_reason.contains("meal_time") && !meal_reason.contains("lunch"));
        assert!(meal_reason.chars().any(|c| !c.is_ascii()));
    }
}
