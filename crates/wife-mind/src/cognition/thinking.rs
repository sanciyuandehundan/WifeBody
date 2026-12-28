use std::collections::BTreeMap;
use parking_lot::Mutex;

use chrono::{FixedOffset, NaiveTime, TimeZone, Timelike};
use rusqlite::OptionalExtension;

use crate::cognition::snapshot::running_game;
use crate::core_types::clock::{now_secs, run_started};
use crate::core_types::emotion_constants::FeelingId;
use crate::core_types::policy::PreferencePolicy;
use crate::core_types::protocol::TurnSignals;
use crate::domain::presence::HERE_SECONDS;
use crate::domain::threads::Threads;
use crate::storage::db::Database;

pub struct QuietReasonRequest<'a> {
    pub db: &'a Database,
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
    db.with_conn(|conn| {
        conn.query_row(
            "SELECT 1 FROM events WHERE kind='perception' AND at BETWEEN ? AND ? AND id<?
            AND json_extract(meta,'$.modality')=? AND json_extract(meta,'$.surface')='desktop'
            AND coalesce(json_extract(meta,'$.app'),json_extract(meta,'$.process'))=?
            AND json_extract(meta,'$.title')=? AND coalesce(json_extract(meta,'$.attended'),1)=1
            LIMIT 1",
            rusqlite::params![since, row.at, event_id, modality, app, title],
            |_| Ok(()),
        )
        .optional()
        .ok()
        .flatten()
        .is_none()
    })
}

fn said_since(db: &Database, at: f64, kinds: &[&str]) -> bool {
    let marks = vec!["?"; kinds.len()].join(",");
    let sql = format!("SELECT 1 FROM events WHERE kind IN ({marks}) AND at>? LIMIT 1");
    let mut params: Vec<&dyn rusqlite::ToSql> =
        kinds.iter().map(|k| k as &dyn rusqlite::ToSql).collect();
    params.push(&at);
    db.with_conn(|conn| {
        conn.prepare(&sql)
            .ok()
            .and_then(|mut s| s.query_row(params.as_slice(), |r| r.get::<_, i64>(0)).optional().ok().flatten())
            .is_some()
    })
}

pub fn quiet_reason(req: &QuietReasonRequest<'_>) -> (String, bool) {
    let QuietReasonRequest {
        db,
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
    let own: Option<(f64, String)> = db.with_conn(|conn| {
        conn.query_row(
            "SELECT at, text FROM events WHERE kind='perception' AND json_extract(meta, '$.modality')='own' ORDER BY id DESC LIMIT 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()
        .ok()
        .flatten()
    });
    if let Some((at, txt)) = own {
        if now - at < TOLD_WITHIN && !said_since(db, at, &["self", "user"]) {
            return (txt, false);
        }
    }
    if !mobile && activity == "game" && PreferencePolicy::from_db(db).sees_screen {
        if let Some(game) = running_game(db, now) {
            if now - game.at >= LONG_GAME && !said_since(db, game.at + LONG_GAME, &["self"]) {
                return (format!("long_game: {}", game.text), false);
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
            return (format!("meal_time: {meal}"), false);
        }
    }
    if !mobile
        && idle < HERE_SECONDS
        && in_window(now, SMALL_HOURS.0, SMALL_HOURS.1, tz)
        && !said_since(db, now - 4.0 * 3600.0, &["self"])
    {
        return (format!("late_night: {:02}:00", dt.hour()), true);
    }
    let last_said_at: f64 = db.with_conn(|conn| {
        conn.query_row("SELECT COALESCE(max(at), 0.0) FROM events WHERE kind='self'", [], |r| r.get(0))
            .unwrap_or(0.0)
    });
    if !mobile {
        let cutoff = (now - SCREEN_FRESH).max(last_said_at);
        let screen: Option<String> = db.with_conn(|conn| {
            conn.query_row(
                "SELECT text FROM events WHERE kind='perception' AND json_extract(meta,'$.modality')='vision' AND at>? ORDER BY id DESC LIMIT 1",
                [cutoff],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
        });
        if let Some(s) = screen {
            return (s, false);
        }
    }
    let minutes = format!("quiet_mins: {}", (quiet / 60.0).floor() as i64);
    if away {
        for (name, word) in mood {
            let ascii_key = FeelingId::from_card_or_ascii(name)
                .map(|f| f.as_str())
                .unwrap_or(name.as_str());
            if LONGING.contains(&ascii_key) {
                return (format!("{minutes}, feeling: {word} {ascii_key}"), false);
            }
        }
    }
    if quiet >= QUIET_FREE.0 && quiet < QUIET_FREE.1 {
        (minutes, false)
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

pub struct ProactivePolicy {
    pub inner: Mutex<ProactiveState>,
    pub tz: FixedOffset,
}

#[derive(Debug, Clone)]
pub struct ProactiveState {
    pub config: serde_json::Value,
    pub policy: Option<PreferencePolicy>,
    pub spoken: Vec<f64>,
    pub unanswered: f64,
    pub awaiting_reply_since: f64,
    pub user_state: String,
    pub activity: String,
    pub hushed_at: f64,
    pub current_event: Option<i64>,
    pub voice_heard_at: f64,
    pub asleep_until: f64,
    pub asleep_for: String,
    pub left: bool,
}

impl ProactiveState {
    pub fn apply_preference_policy(&mut self, policy: &PreferencePolicy) {
        self.policy = Some(policy.clone());
    }
}

impl ProactivePolicy {
    pub fn new(config: serde_json::Value, tz: FixedOffset) -> Self {
        Self {
            inner: Mutex::new(ProactiveState {
                config,
                policy: None,
                spoken: Vec::new(),
                unanswered: 1.0,
                awaiting_reply_since: 0.0,
                user_state: "work".to_string(),
                activity: "work".to_string(),
                hushed_at: 0.0,
                current_event: None,
                voice_heard_at: 0.0,
                asleep_until: 0.0,
                asleep_for: String::new(),
                left: false,
                }),
            tz,
        }
    }

    pub fn apply_preference_policy(&self, policy: &PreferencePolicy) {
        self.inner.lock().apply_preference_policy(policy);
    }

    fn local_hour(&self, now: f64) -> u8 {
        self.tz
            .timestamp_opt(now as i64, 0)
            .single()
            .unwrap_or_else(|| self.tz.timestamp_opt(0, 0).unwrap())
            .hour() as u8
    }

    pub fn away_after(&self) -> f64 {
        let mins = self
            .inner
            .lock()
            .config
            .get("away_minutes")
            .and_then(|v| v.as_f64())
            .unwrap_or(30.0);
        mins * 60.0
    }

    pub fn is_unanswered_quiet(&self) -> bool {
        self.inner.lock().unanswered >= 8.0
    }

    /// Scheduled wake-ups can bypass sleep and normal chitchat backoff, while still respecting explicit quiet requests.
    pub fn allows_wake(&self, now: f64) -> bool {
        let st = self.inner.lock();
        let Some(p) = &st.policy else { return false };
        // Ordinary chitchat also yields to busy-quiet when idle. Scheduled wake-ups yield only to explicit limits such as active work.
        let idle = st.user_state == "idle" || (st.user_state == "work" && st.activity == "idle");
        now - st.hushed_at >= HUSH_SECONDS
            && p.proactive_enabled
            && !p.is_dnd_at(self.local_hour(now))
            && !p.quiet_modes.always
            && (idle || !p.quiet_modes.is_quiet_for(&st.user_state))
    }

    pub fn blocked(&self, now: Option<f64>) -> bool {
        let now = now.unwrap_or_else(now_secs);
        let st = self.inner.lock();
        if st.unanswered >= 8.0 && now - st.awaiting_reply_since < 7200.0 {
            return true;
        }
        if now < st.asleep_until {
            return true;
        }
        if let Some(ref policy) = st.policy {
            let hour = self.local_hour(now);
            if !policy.allows_proactive(&st.user_state, hour) {
                return true;
            }
        } else {
            if !st.config.get("proactive_enabled").and_then(|v| v.as_bool()).unwrap_or(true) {
                return true;
            }
            let dnd_enabled = st.config.get("dnd_enabled").and_then(|v| v.as_bool()).unwrap_or(true);
            let dnd_start = st.config.get("dnd_start").and_then(|v| v.as_str()).unwrap_or("23:00");
            let dnd_end = st.config.get("dnd_end").and_then(|v| v.as_str()).unwrap_or("07:00");
            if dnd_enabled && in_window(now, dnd_start, dnd_end, self.tz) {
                return true;
            }
        }
        if now - st.hushed_at < HUSH_SECONDS {
            return true;
        }
        false
    }

    pub fn next_remark_in(&self, now: Option<f64>) -> f64 {
        let now = now.unwrap_or_else(now_secs);
        let st = self.inner.lock();
        let Some(&last) = st.spoken.last() else {
            return 0.0;
        };
        let nudge = st
            .policy
            .as_ref()
            .map(|p| p.nudge_level.to_frequency())
            .unwrap_or_else(|| {
                st.config
                    .get("nudge_frequency")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(50.0)
            });
        let gap = (remark_gap(nudge) * st.unanswered).min(7200.0);
        (last + gap - now).max(0.0)
    }

    pub fn allow(&self, now: Option<f64>) -> bool {
        let now = now.unwrap_or_else(now_secs);
        !self.blocked(Some(now)) && self.next_remark_in(Some(now)) == 0.0
    }

    /// Evaluates whether a gentle bedtime prelude offer may be spoken.
    /// Unlike general DND-blocked chatter, late-night bedtime preludes are allowed during night hours
    /// while still strictly respecting proactive off-switches, hushed state, active video/game/work,
    /// and explicit user quiet wishes.
    pub fn allows_bedtime_prelude(&self, now: Option<f64>, activity: &str, watching_video: bool) -> bool {
        let now = now.unwrap_or_else(now_secs);
        let st = self.inner.lock();
        if st.unanswered >= 8.0 && now - st.awaiting_reply_since < 7200.0 {
            return false;
        }
        if watching_video || matches!(activity, "video" | "game" | "coding" | "work") {
            return false;
        }
        if now < st.asleep_until {
            return false;
        }
        if now - st.hushed_at < HUSH_SECONDS {
            return false;
        }
        if let Some(ref policy) = st.policy {
            if !policy.proactive_enabled || policy.quiet_modes.is_quiet_for(&st.user_state) {
                return false;
            }
        } else if !st
            .config
            .get("proactive_enabled")
            .and_then(|v| v.as_bool())
            .unwrap_or(true)
        {
            return false;
        }
        true
    }

    pub fn spoke(&self) {
        self.spoke_at(now_secs());
    }

    pub fn spoke_at(&self, now: f64) {
        let mut st = self.inner.lock();
        if st.spoken.len() >= 10 {
            st.spoken.remove(0);
        }
        st.spoken.push(now);
        st.awaiting_reply_since = now;
        st.unanswered = (st.unanswered.max(1.0) * 2.0).min(16.0);
    }

    pub fn user_replied(&self, event: i64, channel: &str) {
        let mut st = self.inner.lock();
        st.user_state = if channel == "wife-mobile" {
            "mobile".to_string()
        } else {
            st.activity.clone()
        };
        st.unanswered = 1.0;
        st.awaiting_reply_since = 0.0;
        st.current_event=Some(event);
        // A new message resets only the current wait timer; temporary quiet and sleep must be cleared independently.
        st.left = false;
    }

    pub fn apply_turn_signals(&self, event: i64, signals: &TurnSignals, now: f64) {
        let mut st=self.inner.lock();
        if st.current_event!=Some(event){return;}
        if signals.resume_voice{st.hushed_at=0.0;st.asleep_until=0.0;st.asleep_for.clear();}
        if signals.quiet {st.hushed_at = now;}
        st.left=signals.left;
        let who=if signals.she_sleeps {"her"} else if signals.he_sleeps {"him"} else {""};

        if !who.is_empty() {
            let wake_owned = st
                .policy
                .as_ref()
                .and_then(|p| p.wake_hour)
                .map(|h| format!("{:02}:00", h % 24));
            let wake_clock = wake_owned
                .as_deref()
                .or_else(|| st.config.get("wake_time").and_then(|v| v.as_str()));
            st.asleep_until = next_clock(now, wake_clock, self.tz);
            st.asleep_for = who.to_string();
        }
    }

    pub fn is_duplicate(db: &Database, text: &str) -> bool {
        let his = db.events(Some(&["user"]), 0, 0.0, 1, None);
        let his_at = his.first().map(|e| e.at).unwrap_or(0.0);
        let since = (now_secs() - 600.0).min(his_at);
        let self_evs = db.events(Some(&["self"]), 0, since, 12, None);
        self_evs
            .iter()
            .any(|e| e.text == text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_types::policy::NudgeLevel;

    fn ts(hour: u32) -> f64 {
        let tz = FixedOffset::east_opt(8 * 3600).unwrap();
        tz.with_ymd_and_hms(2026, 6, 1, hour, 30, 0)
            .single()
            .unwrap()
            .timestamp() as f64
    }

    #[test]
    fn wake_idle_exception_never_relaxes_ordinary_quiet_or_explicit_gates() {
        let tz = FixedOffset::east_opt(8 * 3600).unwrap();
        let proactive = ProactivePolicy::new(serde_json::json!({}), tz);
        let mut policy = PreferencePolicy::default();
        policy.quiet_modes.busy = true;
        policy.dnd_range = Some((23, 7));
        proactive.apply_preference_policy(&policy);
        proactive.inner.lock().user_state = "idle".into();
        assert!(proactive.blocked(Some(ts(9))));
        assert!(proactive.allows_wake(ts(9)));
        assert!(!proactive.allows_wake(ts(5)));
        proactive.inner.lock().hushed_at = ts(9) - 30.;
        assert!(!proactive.allows_wake(ts(9)));
        policy.quiet_modes.always = true;
        proactive.apply_preference_policy(&policy);
        assert!(!proactive.allows_wake(ts(10)));
        policy.quiet_modes.always = false;
        policy.proactive_enabled = false;
        proactive.apply_preference_policy(&policy);
        assert!(!proactive.allows_wake(ts(10)));
    }

    #[test]
    fn test_preferences_do_not_expire_after_two_hours() {
        let tz = FixedOffset::east_opt(8 * 3600).unwrap();
        let proactive = ProactivePolicy::new(serde_json::json!({"dnd_enabled": false}), tz);
        let now = ts(14);
        let mut settings = PreferencePolicy::default();
        settings.quiet_modes.gaming = true;
        proactive.apply_preference_policy(&settings);

        proactive.inner.lock().user_state = "game".to_string();
        assert!(
            proactive.blocked(Some(now)),
            "active SQLite preference must stay effective indefinitely"
        );

        proactive.inner.lock().user_state = "work".to_string();
        assert!(!proactive.blocked(Some(now)));

        // Deleting/deactivating the preference immediately unblocks gaming.
        proactive.apply_preference_policy(&PreferencePolicy::default());
        proactive.inner.lock().user_state = "game".to_string();
        assert!(!proactive.blocked(Some(now)));
    }

    #[test]
    fn test_apply_preference_policy_direct_enforcement() {
        let tz = FixedOffset::east_opt(8 * 3600).unwrap();
        let proactive = ProactivePolicy::new(serde_json::json!({}), tz);

        let mut policy = PreferencePolicy::default();
        policy.dnd_range = Some((23, 7));
        policy.quiet_modes.gaming = true;
        policy.nudge_level = NudgeLevel::Frequent;
        proactive.apply_preference_policy(&policy);

        // Inside DND (01:30) -> blocked
        assert!(proactive.blocked(Some(ts(1))));
        // Outside DND (14:30), work -> allowed
        proactive.inner.lock().user_state = "work".to_string();
        assert!(!proactive.blocked(Some(ts(14))));
        // Outside DND (14:30), gaming -> blocked via quiet_modes
        proactive.inner.lock().user_state = "game".to_string();
        assert!(proactive.blocked(Some(ts(14))));

        // Nudge frequency comes directly from PreferencePolicy
        let now = ts(14);
        proactive.inner.lock().spoken.push(now - 10.0);
        let wait_freq = proactive.next_remark_in(Some(now));
        policy.nudge_level = NudgeLevel::Quiet;
        proactive.apply_preference_policy(&policy);
        let wait_quiet = proactive.next_remark_in(Some(now));
        assert!(wait_quiet > wait_freq);

        // Global disable via PreferencePolicy
        policy.proactive_enabled = false;
        proactive.apply_preference_policy(&policy);
        proactive.inner.lock().user_state = "work".to_string();
        assert!(proactive.blocked(Some(ts(14))));
    }

    #[test]
    fn test_allows_bedtime_prelude_respects_video_game_and_proactive_toggle() {
        let tz = FixedOffset::east_opt(8 * 3600).unwrap();
        let proactive = ProactivePolicy::new(serde_json::json!({}), tz);
        let mut policy = PreferencePolicy::default();
        policy.dnd_range = Some((23, 7));
        proactive.apply_preference_policy(&policy);
        proactive.inner.lock().user_state = "mobile".to_string();

        // Late at night within DND, allow a gentle prelude when idle or preparing to sleep on phone.
        assert!(proactive.allows_bedtime_prelude(Some(ts(23)), "mobile", false));
        // Strictly block while watching video or playing a game.
        assert!(!proactive.allows_bedtime_prelude(Some(ts(23)), "video", true));
        assert!(!proactive.allows_bedtime_prelude(Some(ts(23)), "game", false));
        // Strictly block when the proactive-speaking master switch is off.
        policy.proactive_enabled = false;
        proactive.apply_preference_policy(&policy);
        assert!(!proactive.allows_bedtime_prelude(Some(ts(23)), "mobile", false));
    }

    #[test]
    fn unrelated_input_does_not_clear_an_explicit_quiet_request() {
        let p = ProactivePolicy::new(
            serde_json::json!({"dnd_enabled":false}),
            FixedOffset::east_opt(28800).unwrap(),
        );
        let t = ts(13);
        p.user_replied(1, "desktop");
        p.apply_turn_signals(1, &TurnSignals { quiet: true, ..Default::default() }, t);
        p.user_replied(2, "wife-mobile");
        assert!(p.blocked(Some(t + 1.)));
        p.apply_turn_signals(
            1,
            &TurnSignals { resume_voice: true, ..Default::default() },
            t + 2.,
        );
        assert!(p.blocked(Some(t + 3.)));
        p.apply_turn_signals(
            2,
            &TurnSignals { resume_voice: true, ..Default::default() },
            t + 4.,
        );
        assert!(!p.blocked(Some(t + 5.)));
    }

    #[test]
    fn test_remark_gap_floor_and_exponential_unanswered_backoff() {
        assert!(remark_gap(100.0) >= 120.0);
        assert!((300.0..=700.0).contains(&remark_gap(50.0)));

        let tz = FixedOffset::east_opt(8 * 3600).unwrap();
        let proactive = ProactivePolicy::new(serde_json::json!({"nudge_frequency": 100, "dnd_enabled": false}), tz);
        let t0 = ts(14);
        assert_eq!(proactive.next_remark_in(Some(t0)), 0.0);
        assert!(!proactive.is_unanswered_quiet());

        // 1st proactive -> unanswered=2.0 (>= 240s wait)
        proactive.spoke_at(t0);
        let wait1 = proactive.next_remark_in(Some(t0 + 10.0));
        assert!(wait1 >= 220.0, "wait1={wait1}");
        assert!(!proactive.is_unanswered_quiet());

        // 2nd proactive -> unanswered=4.0 (>= 480s wait)
        proactive.spoke_at(t0 + 250.0);
        let wait2 = proactive.next_remark_in(Some(t0 + 260.0));
        assert!(wait2 >= 460.0, "wait2={wait2}");

        // Back off after consecutive unanswered attempts without permanently disabling future opportunities.
        proactive.spoke_at(t0 + 750.0);
        assert!(proactive.is_unanswered_quiet());
        assert!(proactive.blocked(Some(t0 + 800.)));
        assert!(!proactive.blocked(Some(t0 + 8000.)));
        assert!(!proactive.allows_bedtime_prelude(Some(t0 + 820.), "mobile", false));
        assert!(proactive.allows_bedtime_prelude(Some(ts(23)), "mobile", false));

        // User replies -> resets unanswered=1.0
        proactive.user_replied(1, "desktop");
        assert!(!proactive.is_unanswered_quiet());
        assert!(!proactive.blocked(Some(t0 + 8001.0)));
    }
}
