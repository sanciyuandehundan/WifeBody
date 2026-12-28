use chrono::{FixedOffset, TimeZone};
use serde_json::json;
use std::sync::Arc;
use wife_mind::cognition::listening::{note_correction, Correction};
use wife_mind::daily_slices::{
    load_state, load_today_lines, record_slice, record_user, rollover_if_needed, DailySliceInput,
};
use wife_mind::db::Database;
use wife_mind::memory::Memory;

const TZ_SHANGHAI: i32 = 8 * 3600;

fn ts_utc8(y: i32, m: u32, d: u32, h: u32, min: u32) -> f64 {
    FixedOffset::east_opt(TZ_SHANGHAI)
        .unwrap()
        .with_ymd_and_hms(y, m, d, h, min, 0)
        .single()
        .unwrap()
        .timestamp() as f64
}

#[test]
fn end_of_month_correction_retracts_archived_and_pending_speech_only() {
    let before = ts_utc8(2026, 1, 31, 23, 59);
    let after = ts_utc8(2026, 2, 1, 0, 0);
    for enabled in [true, false] {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let first = Memory::new(db.clone(), None, enabled);
        let resume = Memory::new(db.clone(), None, true);
        record_slice(
            &db,
            Some(&first),
            &DailySliceInput {
                text: "K31",
                mood: "",
                now: before - 50.,
                tz_offset_secs: TZ_SHANGHAI,
                event_id: None,
            },
        );
        let meta = json!({"channel":"wife-mobile","input_type":"voice"});
        let a = db
            .add_event(
                "user",
                "X31",
                "master",
                Some(before),
                meta.as_object().unwrap().clone(),
            )
            .unwrap();
        assert!(record_user(&db, Some(&first), a, "", TZ_SHANGHAI));
        db.add_event("self", "S31", "self", Some(before + 2.), Default::default())
            .unwrap();
        let b = db
            .add_event("user", "Y01", "master", Some(after), Default::default())
            .unwrap();
        assert!(record_user(&db, Some(&first), b, "", TZ_SHANGHAI));
        let pending_empty = |db: &Database| {
            db.get_kv("daily_experience_pending_archive")
                .and_then(|v| v.as_array().map(|a| a.is_empty()))
                .unwrap_or(true)
        };
        assert_eq!(load_state(&db).day_key, "2026-02-01");
        assert_eq!(pending_empty(&db), enabled);
        let summary = |at| wife_mind::reflection::known_summary(&db, at).join("");
        assert_eq!(summary(after).contains("X31"), enabled);
        assert!(note_correction(&db, b, Correction::Transcript(a)));
        let _ = rollover_if_needed(&db, Some(&resume), after + 20., TZ_SHANGHAI);
        assert!(pending_empty(&db));
        assert!(summary(after + 20.).contains("K31"));
        assert!(!summary(after + 20.).contains("X31"));
        assert_eq!(db.event(a).unwrap().text, "X31");
        assert!(load_today_lines(&db, after + 20., TZ_SHANGHAI)
            .join("")
            .contains("Y01"));
    }
}
