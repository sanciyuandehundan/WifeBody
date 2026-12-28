use crate::core_types::sanitize::sanitize_untrusted_external_text;
use crate::core_types::spec::MindSpec;
use crate::domain::threads::ThreadRecord;
use crate::storage::db::Database;
use chrono::{DateTime, Datelike, FixedOffset, TimeZone, Timelike};
use serde_json::{json, Value};

pub const AFTER_WAKING: f64 = 600.;
const DEFAULT_QUIET: f64 = 1200.;
pub const SHARE_WAIT: f64 = 1800.;

pub struct PersonalActivityInput<'a> {
    pub now: f64,
    pub topic: &'a str,
    pub kind: &'a str,
    pub share: bool,
    pub video: Option<String>,
    pub request: Option<i64>,
}

pub const OWN_TIME: &str = "own_time";
pub const OWN_TIME_AWAY: &str = "own_time_away";
pub const OWN_TIME_BUSY: &str = "own_time_busy";
pub const PC_TIME: &str = "her_pc";
pub const OWN_TIME_ABILITY: &str = "her_life_web";
pub const WORLD_ABILITY: &str = "her_world";

/// Her own activities and experiences shared by both are stored separately.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq)]
pub struct PersonalActivity {
    pub at: f64,
    pub topic: String,
    pub kind: String,
    pub wants_to_share: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<i64>,
    #[serde(default)]
    pub considered_at: Option<f64>,
}

impl PersonalActivity {
    const KEY: &'static str = "personal_activity";
    const OFFER: &'static str = "pending_share";

    pub fn pending(db: &Database, now: f64, own_enabled: bool) -> Option<Self> {
        let offer: Option<Self> = db.get_kv(Self::OFFER).and_then(|v| serde_json::from_value(v).ok());
        offer
            .filter(|m| {
                m.available(now)
                    && match m.request {
                        Some(id) => {
                            db.verified_owner_event(id).is_some()
                                && db.scene_events(&["user"], 0., now, 1).first().is_some_and(|e| e.id == id)
                        }
                        None => own_enabled && m.kind != "answer",
                    }
            })
            .or_else(|| if own_enabled { Self::current(db, now).filter(|m| m.available(now)) } else { None })
    }

    pub fn current(db: &Database, now: f64) -> Option<Self> {
        let v: Self = serde_json::from_value(db.get_kv(Self::KEY)?).ok()?;
        let told_within = MindSpec::global().thinking.told_within_secs;
        ((0.0..told_within).contains(&(now - v.at)) && !v.topic.is_empty()).then_some(v)
    }

    pub fn remember(db: &Database, now: f64, topic: &str, kind: &str, share: bool) {
        Self::save(
            db,
            PersonalActivityInput {
                now,
                topic,
                kind,
                share,
                video: None,
                request: None,
            },
        )
    }

    pub fn offer(
        db: &Database,
        now: f64,
        topic: &str,
        video: Option<String>,
        request: Option<i64>,
    ) {
        Self::save(
            db,
            PersonalActivityInput {
                now,
                topic,
                kind: if request.is_some() { "answer" } else { "tell_him" },
                share: true,
                video,
                request,
            },
        )
    }

    fn save(db: &Database, input: PersonalActivityInput<'_>) {
        let topic = sanitize_untrusted_external_text(input.topic);
        if topic.is_empty() {
            return;
        }
        let item = Self {
            at: input.now,
            topic: topic.chars().take(200).collect(),
            kind: input.kind.to_owned(),
            wants_to_share: input.share,
            video: input.video,
            request: input.request,
            considered_at: None,
        };
        db.set_kv(item.key(), &json!(item));
    }

    fn key(&self) -> &'static str {
        if matches!(self.kind.as_str(), "tell_him" | "answer") {
            Self::OFFER
        } else {
            Self::KEY
        }
    }

    pub fn available(&self, now: f64) -> bool {
        self.wants_to_share && self.considered_at.is_none() && (0.0..SHARE_WAIT).contains(&(now - self.at))
    }

    pub fn considered(&self, db: &Database, now: f64) {
        // Cancel only the current invitation; do not erase what she has done or later ideas.
        let mut revised = self.clone();
        revised.considered_at = Some(now);
        db.with_conn(|c| {
            c.execute(
                "UPDATE kv SET value=? WHERE key=? AND value=?",
                rusqlite::params![json!(revised).to_string(), self.key(), json!(self).to_string()],
            )
        })
        .ok();
    }

    pub fn describe(&self) -> String {
        let role = match self.kind.as_str() {
            "interest" => "interest",
            "tell_him" => "tell_him",
            "answer" => "answer",
            "note_plan" => "note_plan",
            _ => "result",
        };
        format!("[{role}] {}", self.topic)
    }
}

pub fn his_state(key: &str) -> &'static str {
    match key {
        "here" => "at_pc",
        "playing" => "watching_or_listening",
        "quiet" => "quiet",
        "away" => "away",
        _ => "at_pc",
    }
}

/// Compare owner utterance gaps only within the same interaction surface and nearby time of day. Long breaks are not mid-conversation pauses.
pub fn quiet_gap(db: &Database, now: f64, tz: FixedOffset, mobile: bool) -> f64 {
    let period = |ts: f64| tz.timestamp_opt(ts as i64, 0).single().map(|d| d.hour() / 6);
    let current = period(now);
    let rows = db.scene_events(&["user"], now - 14. * 86400., now, 256);
    let refl_gap = MindSpec::global().reflection.gap_secs;
    let here_secs = MindSpec::global().thinking.here_secs;
    let mut gaps = Vec::new();
    for pair in rows.windows(2) {
        if pair.iter().any(|e| {
            e.meta["unsure"] == true
                || e.meta["misheard"] != serde_json::Value::Null && e.meta["misheard"] != false
                || matches!(e.meta["channel"].as_str(), Some("wife-mobile" | "mobile")) != mobile
                || period(e.at) != current
        }) {
            continue;
        }
        let gap = pair[1].at - pair[0].at;
        if (1.0..refl_gap).contains(&gap) {
            gaps.push(gap);
        }
    }
    if gaps.len() < 4 {
        return DEFAULT_QUIET;
    }
    gaps.sort_by(f64::total_cmp);
    // After a normal reply gap passes for several turns, she goes back to her own activities without inferring mood from silence length.
    (3. * gaps[gaps.len() / 2]).clamp(here_secs, DEFAULT_QUIET)
}

pub fn due_trigger(plan: &ThreadRecord) -> String {
    format!("due_thread T{}: {}", plan.id, plan.summary)
}

pub fn can_remember_result(tool: &str) -> bool {
    matches!(
        tool,
        "weather"
            | "look_up"
            | "bilibili_feed"
            | "bilibili_search"
            | "bilibili_watch"
            | "her_pc_open"
            | "her_pc_click"
            | "her_world_status"
            | "her_world_start"
            | "her_world_stop"
    )
}

pub fn errand_state(now: DateTime<FixedOffset>, here: &str, mobile: bool) -> Value {
    json!({
        "time": now.format("%Y-%m-%dT%H:%M").to_string(),
        "weekday": now.weekday().num_days_from_monday() + 1,
        "user_state": if mobile { "on_phone" } else { his_state(here) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn an_answer_requires_the_same_unretracted_request() {
        let db = Database::open(":memory:").unwrap();
        let id = db.add_event("user", "x", "master", Some(1.), Default::default()).unwrap();
        PersonalActivity::offer(&db, 2., "y", None, Some(id));
        assert!(PersonalActivity::pending(&db, 3., false).is_some());
        db.add_event("user", "z", "master", Some(4.), Default::default()).unwrap();
        assert!(PersonalActivity::pending(&db, 5., true).is_none());
    }

    #[test]
    fn quiet_gap_uses_only_comparable_owner_utterances() {
        let db = Database::open(":memory:").unwrap();
        let tz = FixedOffset::east_opt(0).unwrap();
        let now = 14. * 3600.;
        assert_eq!(quiet_gap(&db, now, tz, false), DEFAULT_QUIET);
        for i in 0..6 {
            db.add_event("user", "u", "master", Some(now - 300. + i as f64 * 60.), Default::default())
                .unwrap();
        }
        for i in 1..8 {
            db.add_event("user", "u", "guest", Some(now - i as f64), Default::default()).unwrap();
        }
        assert_eq!(quiet_gap(&db, now, tz, false), 180.);
        assert_eq!(quiet_gap(&db, now, tz, true), DEFAULT_QUIET);
        assert_eq!(quiet_gap(&db, now + 21600., tz, false), DEFAULT_QUIET);
    }
}
