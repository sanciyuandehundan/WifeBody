use crate::core_types::spec::MindSpec;
use crate::domain::threads::ThreadRecord;
use crate::storage::db::Database;
use chrono::{FixedOffset, TimeZone, Timelike};

const DEFAULT_QUIET: f64 = 1200.;

pub const OWN_TIME: &str = "own_time";
pub const OWN_TIME_AWAY: &str = "own_time_away";
pub const OWN_TIME_BUSY: &str = "own_time_busy";
pub const OWN_TIME_ABILITY: &str = "her_life_web";

pub fn his_state(key: &str) -> &'static str {
    match key {
        "here" => "at_pc",
        "playing" => "watching_or_listening",
        "quiet" => "quiet",
        "away" => "away",
        "busy" => "busy",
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

#[cfg(test)]
mod tests {
    use super::*;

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
