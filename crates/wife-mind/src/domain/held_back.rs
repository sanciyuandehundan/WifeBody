//! Record incomplete utterances without turning undelivered content into shared memories or promises.
use crate::core_types::clock::{now_secs, run_started};
use crate::core_types::sanitize::clean_model_text;
use crate::storage::db::Database;

pub const HELD_BACK_WINDOW_SECONDS: f64 = 900.0;
pub const HELD_BACK_MAX_TIMELINE: usize = 8;

#[derive(Debug, Clone)]
pub struct HeldBackRecord<'a> {
    pub turn_id: i64,
    pub spoken: &'a str,
    pub unspoken: &'a str,
    pub channel: &'a str,
    pub session: &'a str,
    pub follow_beat: bool,
    pub at: Option<f64>,
}

pub fn record_held_back(db: &Database, rec: &HeldBackRecord<'_>) -> bool {
    let text = clean_model_text(rec.unspoken);
    if text.is_empty() {
        return false;
    }
    let now = rec.at.unwrap_or_else(now_secs);
    let started = run_started(db);
    let meta = serde_json::json!({
        "turn_id": rec.turn_id,
        "spoken": rec.spoken,
        "channel": rec.channel,
        "session": rec.session,
        "follow_beat": rec.follow_beat,
        "run_started": started
    });
    // Either the output thread or dialogue thread may notice the interruption first; persist only the first event carrying actual playback position.
    db.with_conn(|conn| {
        conn.execute(
            "INSERT INTO events(at,kind,speaker,text,meta)
         SELECT ?1,'held_back','self',?2,?3
         WHERE NOT EXISTS(SELECT 1 FROM events WHERE kind='held_back' AND at>=?4
             AND json_extract(meta,'$.turn_id')=?5 AND json_extract(meta,'$.channel')=?6
             AND json_extract(meta,'$.session')=?7
             AND coalesce(json_extract(meta,'$.run_started'),0)=?8)",
            rusqlite::params![
                now,
                text,
                meta.to_string(),
                now - HELD_BACK_WINDOW_SECONDS,
                rec.turn_id,
                rec.channel,
                rec.session,
                started
            ],
        )
    })
    .is_ok_and(|count| count == 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_turn_numbers_after_restart_are_independent() {
        let db = Database::open(":memory:").unwrap();
        for start in [100., 165.] {
            db.set_kv("run_started", &serde_json::json!(start));
            assert!(record_held_back(&db, &HeldBackRecord {
                turn_id: 1,
                spoken: "",
                unspoken: "A",
                channel: "text",
                session: "",
                follow_beat: false,
                at: Some(start + 1.),
            }));
            assert!(!record_held_back(&db, &HeldBackRecord {
                turn_id: 1,
                spoken: "",
                unspoken: "B",
                channel: "text",
                session: "",
                follow_beat: false,
                at: Some(start + 1.),
            }));
        }
        assert_eq!(db.events(Some(&["held_back"]), 0, 0., 10, None).len(), 2);
    }

    #[test]
    fn short_and_long_interruptions_remain_private_and_idempotent() {
        let db = Database::open(":memory:").unwrap();
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/held_back.json")).unwrap();
        for item in fx["interruptions"].as_array().unwrap() {
            let id = item[0].as_i64().unwrap();
            let text = item[1].as_str().unwrap();
            let rec = HeldBackRecord {
                turn_id: id,
                spoken: "",
                unspoken: text,
                channel: "desktop",
                session: "a",
                follow_beat: true,
                at: Some(100.),
            };
            assert!(record_held_back(&db, &rec));
            assert!(!record_held_back(&db, &rec));
        }
        assert_eq!(db.events(Some(&["held_back"]), 0, 0., 8, None).len(), 2);
        assert!(db.events(Some(&["self"]), 0, 0., 8, None).is_empty());
        let n: i64 =
            db.with_conn(|c| c.query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0)).unwrap());
        assert_eq!(n, 0);
    }
}
