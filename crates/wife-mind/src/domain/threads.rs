use crate::storage::db::{
    now_secs, Database, OpenThreadsQuery, ReflectPlanDb, RescheduleThreadDb, ThreadDbRow,
    UpsertThreadRow,
};
use chrono::{DateTime, FixedOffset, Local, TimeZone};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::Arc;

pub const DAILY_FOLLOW_UP_LIMIT: usize = 2;
pub const OVER_AFTER: f64 = 12.0 * 3600.0;
pub const UNTIMED_FOR: f64 = 7.0 * 86400.0;
/// The main brain provides local ISO timestamps. Items without a time are kept; the host never guesses a reminder time.
pub fn planned_time(value: &Value, now: f64, tz_offset_secs: i32) -> Option<f64> {
    let text = value.as_str()?;
    if !text.contains('T') {
        return None;
    }
    parse_time_val(value, now, tz_offset_secs).filter(|at| *at >= now)
}

pub fn iso_minutes(stamp: f64, tz_offset_secs: i32) -> String {
    let offset =
        FixedOffset::east_opt(tz_offset_secs).unwrap_or_else(|| *chrono::Local::now().offset());
    let dt =
        offset.timestamp_opt(stamp as i64, 0).single().unwrap_or_else(|| Local::now().with_timezone(&offset));
    dt.format("%Y-%m-%dT%H:%M%:z").to_string()
}

pub fn iso_seconds(stamp: f64, tz_offset_secs: i32) -> String {
    let offset =
        FixedOffset::east_opt(tz_offset_secs).unwrap_or_else(|| *chrono::Local::now().offset());
    let dt =
        offset.timestamp_opt(stamp as i64, 0).single().unwrap_or_else(|| Local::now().with_timezone(&offset));
    dt.format("%Y-%m-%dT%H:%M:%S%:z").to_string()
}

pub fn parse_time_val(value: &Value, now: f64, tz_offset_secs: i32) -> Option<f64> {
    let stamp = match value {
        Value::Number(n) => n.as_f64()?,
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.len() < 10 {
                return None;
            }
            if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
                dt.timestamp() as f64
            } else if let Ok(ndt) = chrono::NaiveDateTime::parse_from_str(trimmed, "%Y-%m-%dT%H:%M:%S") {
                let offset = FixedOffset::east_opt(tz_offset_secs)?;
                offset.from_local_datetime(&ndt).single()?.timestamp() as f64
            } else if let Ok(ndt) = chrono::NaiveDateTime::parse_from_str(trimmed, "%Y-%m-%dT%H:%M") {
                let offset = FixedOffset::east_opt(tz_offset_secs)?;
                offset.from_local_datetime(&ndt).single()?.timestamp() as f64
            } else if let Ok(nd) = chrono::NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
                let offset = FixedOffset::east_opt(tz_offset_secs)?;
                offset.from_local_datetime(&nd.and_hms_opt(0, 0, 0)?).single()?.timestamp() as f64
            } else {
                return None;
            }
        }
        _ => return None,
    };
    if !stamp.is_finite() || stamp < now - 3600.0 || stamp > now + 400.0 * 86400.0 {
        return None;
    }
    Some(stamp)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreadRecord {
    pub id: i64,
    pub subject: String,
    pub owner: String,
    pub summary: String,
    pub status: String,
    pub weight: f64,
    pub follow_up_at: Option<f64>,
    pub follow_up_until: Option<f64>,
    pub due_at: Option<f64>,
    pub created_at: f64,
    pub updated_at: f64,
    pub asked_at: Option<f64>,
    pub source_event_id: Option<i64>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub wake: String,
}

impl ThreadRecord {
    pub fn is_wake(&self) -> bool {
        matches!(self.wake.as_str(), "once" | "daily")
    }
}

pub struct Threads {
    pub db: Arc<Database>,
    pub tz_offset_secs: i32,
}

impl Threads {
    pub fn new(db: Arc<Database>, tz_offset_secs: i32) -> Self {
        Self { db, tz_offset_secs }
    }

    pub fn open_threads(&self, limit: usize) -> Vec<ThreadRecord> {
        self.open_threads_at(limit, None)
    }

    pub fn open_threads_at(&self, limit: usize, now: Option<f64>) -> Vec<ThreadRecord> {
        self.select_open(limit, now.unwrap_or_else(now_secs), None)
    }

    fn select_open(&self, limit: usize, now: f64, due_for: Option<bool>) -> Vec<ThreadRecord> {
        self.db
            .refresh_and_list_open_threads(&OpenThreadsQuery {
                now,
                limit,
                due_for_hers: due_for,
                over_after_secs: OVER_AFTER,
                untimed_for_secs: UNTIMED_FOR,
            })
            .into_iter()
            .map(thread_from_db_row)
            .collect()
    }

    pub fn due(&self, now: Option<f64>, hers: bool) -> Vec<ThreadRecord> {
        let now = now.unwrap_or_else(now_secs);
        self.select_open(20, now, Some(hers))
    }

    pub fn asked_today(&self, now: Option<f64>) -> usize {
        let now = now.unwrap_or_else(now_secs);
        let offset = FixedOffset::east_opt(self.tz_offset_secs)
            .unwrap_or_else(|| *chrono::Local::now().offset());
        let dt = offset
            .timestamp_opt(now as i64, 0)
            .single()
            .unwrap_or_else(|| Local::now().with_timezone(&offset));
        let start = offset
            .from_local_datetime(&dt.date_naive().and_hms_opt(0, 0, 0).unwrap())
            .single()
            .map(|d| d.timestamp() as f64)
            .unwrap_or(now);
        self.db.count_asked_threads_since(start)
    }

    pub fn view(&self, now: Option<f64>) -> Vec<Value> {
        let now = now.unwrap_or_else(now_secs);
        let can_ask = self.asked_today(Some(now)) < DAILY_FOLLOW_UP_LIMIT;
        let due_ids: HashSet<i64> = self.due(Some(now), false).into_iter()
            .filter(|t| can_ask || t.is_wake()).map(|t| t.id).collect();
        self.open_threads_at(32, Some(now))
            .into_iter()
            .map(|t| {
                let mut m = serde_json::Map::new();
                m.insert("thread_id".into(), json!(format!("T{}", t.id)));
                m.insert("summary".into(), json!(t.summary));
                m.insert("owner".into(), json!(t.owner));
                m.insert("status".into(), json!(t.status));
                if t.is_wake() {
                    m.insert("wake".into(), json!(t.wake));
                }
                m.insert(
                    "follow_up_at".into(),
                    t.follow_up_at.map(|s| json!(iso_minutes(s, self.tz_offset_secs))).unwrap_or(Value::Null),
                );
                m.insert(
                    "follow_up_until".into(),
                    t.follow_up_until
                        .map(|s| json!(iso_minutes(s, self.tz_offset_secs)))
                        .unwrap_or(Value::Null),
                );
                m.insert("follow_up_available".into(), json!(due_ids.contains(&t.id)));
                if let Some(d) = t.due_at {
                    m.insert("due_at".into(), json!(iso_seconds(d, self.tz_offset_secs)));
                }
                Value::Object(m)
            })
            .collect()
    }

    pub fn mark_asked(&self, thread_ids: &[i64], now: Option<f64>) {
        let stamp = now.unwrap_or_else(now_secs);
        let _ = self.db.mark_threads_asked(thread_ids, stamp);
    }

    /// Reflection may extract multiple items from one utterance. Deduplicate only matching items; resolved plans must not be reopened by replay.
    pub(crate) fn reflect_plan(
        &self,
        source: i64,
        owner: &str,
        summary: &str,
        when: Option<f64>,
        now: f64,
    ) -> bool {
        self.db.reflect_plan_tx(&ReflectPlanDb {
            source_event_id: source,
            owner,
            summary,
            follow_up_at: when,
            over_after_secs: OVER_AFTER,
            now,
        })
    }

    /// Rescheduling keeps the original record. Closing the old ID and inserting the new plan must succeed atomically.
    /// Returns whether a wake-up or promise from her already exists so no duplicate reminder is created.
    pub(crate) fn reschedule(&self, tid: i64, op: &Value, source: i64, now: f64) -> Option<bool> {
        let when = parse_time_val(&op["follow_up_at"], now, self.tz_offset_secs)
            .filter(|t| *t >= now)?;
        let summary: String = op["summary"].as_str()?.trim().chars().take(500).collect();
        if summary.is_empty() {
            return None;
        }
        self.db.reschedule_thread_tx(&RescheduleThreadDb {
            thread_id: tid,
            source_event_id: source,
            summary: &summary,
            follow_up_at: when,
            over_after_secs: OVER_AFTER,
            owner_override: op["owner"].as_str(),
            wake_override: op["wake"].as_str(),
            now,
        })
    }

    pub fn apply(&self, changes: &[Value], source_event_id: Option<i64>, now: Option<f64>) -> Vec<String> {
        let now = now.unwrap_or_else(now_secs);
        let mut log = Vec::new();
        for change in changes {
            let op = change.get("operation").and_then(|v| v.as_str()).unwrap_or("");
            if op == "open" {
                if source_event_id.and_then(|id| self.db.event(id)).is_some_and(|e| !e.reliable()) {
                    continue;
                }
                let summary: String = change
                    .get("summary")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .chars()
                    .take(500)
                    .collect();
                if summary.is_empty() {
                    continue;
                }
                let owner = match change.get("owner").and_then(Value::as_str) {
                    Some("her") => "her",
                    Some("shared") => "shared",
                    Some("user") | None => "user",
                    _ => continue,
                };
                let subject: String = change
                    .get("subject_key")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&summary)
                    .trim()
                    .chars()
                    .take(100)
                    .collect();
                let start =
                    change.get("follow_up_at").and_then(|v| parse_time_val(v, now, self.tz_offset_secs));
                // Retrying the same Listen output must not duplicate an already-processed, rescheduled, or cancelled plan.
                if let Some(source) = source_event_id.filter(|id| subject == format!("E{id}")) {
                    if self.db.dedup_thread_subject_exists(source, owner, &subject, start) {
                        continue;
                    }
                }
                let wake = match change.get("wake") {
                    None => "",
                    Some(value) => {
                        let Some(mode @ ("once" | "daily")) = value.as_str() else { continue };
                        let Some(source) = source_event_id.and_then(|id| self.db.verified_owner_event(id)) else {
                            continue;
                        };
                        if owner == "her" || start.is_none_or(|t| t < now) {
                            continue;
                        }
                        // Retrying the same utterance must not reactivate a wake-up that was cancelled, fired, or advanced to the next day.
                        if self.db.wake_thread_exists_for_source(source.id, &subject) {
                            continue;
                        }
                        mode
                    }
                };
                let end = match start {
                    None => None,
                    Some(st) => {
                        let e = change
                            .get("follow_up_until")
                            .and_then(|v| parse_time_val(v, now, self.tz_offset_secs));
                        Some(match e {
                            Some(ev) if ev > st => ev,
                            _ => st + 12.0 * 3600.0,
                        })
                    }
                };
                let due = if wake.is_empty() {
                    change.get("due_at").and_then(|v| parse_time_val(v, now, self.tz_offset_secs))
                } else {
                    start
                };
                let weight =
                    change.get("emotional_weight").and_then(|v| v.as_f64()).unwrap_or(0.5).clamp(0.0, 1.0);
                if let Ok((tid, created)) = self.db.upsert_thread(&UpsertThreadRow {
                    subject: &subject,
                    summary: &summary,
                    weight,
                    follow_up_at: start,
                    follow_up_until: end,
                    due_at: due,
                    now,
                    source_event_id,
                    owner,
                    wake,
                }) {
                    if created {
                        log.push(format!("open T{tid}"));
                    } else {
                        log.push(format!("update T{tid}"));
                    }
                }
                continue;
            }
            let tid_opt = change
                .get("thread_id")
                .and_then(|v| v.as_str())
                .and_then(|s| s.trim().strip_prefix('T'))
                .and_then(|s| s.parse::<i64>().ok());
            let Some(tid) = tid_opt else { continue };
            if (op == "close" || op == "resolve")
                && self.db.close_thread(tid, op == "resolve", now)
            {
                log.push(format!("{op} T{tid}"));
            }
        }
        log
    }
}

fn thread_from_db_row(r: ThreadDbRow) -> ThreadRecord {
    ThreadRecord {
        id: r.id,
        subject: r.subject,
        owner: r.owner,
        summary: r.summary,
        status: r.status,
        weight: r.weight,
        follow_up_at: r.follow_up_at,
        follow_up_until: r.follow_up_until,
        due_at: r.due_at,
        created_at: r.created_at,
        updated_at: r.updated_at,
        asked_at: r.asked_at,
        source_event_id: r.source_event_id,
        wake: r.wake,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wake_plans_require_confirmed_input_and_repeat_without_reopening_old_requests() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let threads = Threads::new(db.clone(), 28800);
        let t = 1_770_000_000.;
        let event = db.add_event("user", "A", "master", Some(t), Default::default()).unwrap();
        let bad = db.add_event("perception", "B", "camera", Some(t), Default::default()).unwrap();
        let daily = json!({"operation":"open","summary":"A","subject_key":"E1",
            "wake":"daily","follow_up_at":t+60.});
        assert!(threads.apply(&[daily.clone()], None, Some(t)).is_empty());
        assert!(threads.apply(&[daily.clone()], Some(bad), Some(t)).is_empty());
        for key in ["once", "daily", "bad", ""] {
            let invalid = json!({"operation":"open","summary":"B","wake":key});
            assert!(threads.apply(&[invalid], Some(event), Some(t)).is_empty());
        }
        assert_eq!(threads.apply(&[daily.clone()], Some(event), Some(t)).len(), 1);
        assert!(threads.due(Some(t + 59.), false).is_empty());
        let due = threads.due(Some(t + 60.), false);
        assert_eq!(due.len(), 1);
        let id = due[0].id;
        assert_eq!(due[0].wake, "daily");
        threads.mark_asked(&[id], Some(t + 69.));
        threads.mark_asked(&[id], Some(t + 70.));
        let first = threads.open_threads_at(1, Some(t + 71.)).pop().unwrap();
        assert_eq!(first.follow_up_at, Some(t + 60. + 86400.));
        assert_eq!(first.asked_at, Some(t + 69.));
        let later = t + 60. + 4. * 86400.;
        assert!(threads.due(Some(later - 1.), false).is_empty());
        let resumed = threads.due(Some(later + 90.), false);
        assert_eq!(resumed.len(), 1);
        assert_eq!(resumed[0].id, id);
        assert_eq!(resumed[0].due_at, Some(later));
        let cancel = json!({"operation":"close","thread_id":format!("T{id}")});
        assert_eq!(threads.apply(&[cancel], None, Some(later + 95.)).len(), 1);
        threads.mark_asked(&[id], Some(later + 96.));
        assert!(threads.apply(&[daily], Some(event), Some(t)).is_empty());
        assert!(threads.open_threads_at(32, Some(later + 86400.)).is_empty());
    }

    #[test]
    fn plans_use_explicit_owner_and_structured_time_only() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let threads = Threads::new(db, 28800);
        let now = 1_770_000_000.;
        for owner in ["her", "shared", "user"] {
            let item = json!({"operation":"open","owner":owner,"subject_key":"her:1","summary":"a","follow_up_at":now});
            assert_eq!(threads.apply(&[item], None, Some(now)).len(), 1);
        }
        assert_eq!(threads.due(Some(now), true).len(), 1);
        assert_eq!(threads.due(Some(now), false).len(), 2);
        assert_eq!(threads.due(Some(now), true)[0].owner, "her");
        assert_eq!(
            planned_time(&json!("2026-02-03T09:30"), now, 28800),
            planned_time(&json!("2026-02-03T01:30:00Z"), now, 28800)
        );
        assert!(planned_time(&json!("2026-02-03T09:30"), now, 28800).is_some());
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/threads.json")).unwrap();
        assert!(planned_time(&fx["tomorrow_evening"], now, 28800).is_none());
    }

    #[test]
    fn test_view_with_historical_timestamp_not_closed_by_wall_clock() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let threads = Threads::new(Arc::clone(&db), 8 * 3600);
        // 2024-06-15T10:00:00+08:00 (well in the past compared to host wall clock)
        let past_created = 1_718_416_800.0;
        let past_follow_up = past_created + 3600.0; // 11:00
        let past_until = past_created + 6.0 * 3600.0; // 16:00
        let past_now = past_created + 2.0 * 3600.0; // 12:00 (inside follow-up window)

        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/threads.json")).unwrap();
        let remind = fx["remind_checkup"].as_str().unwrap();
        let log = threads.apply(
            &[json!({
                "operation": "open",
                "subject_key": "doctor_visit",
                "summary": remind,
                "follow_up_at": past_follow_up,
                "follow_up_until": past_until,
                "due_at": past_follow_up
            })],
            None,
            Some(past_created),
        );
        assert_eq!(log.len(), 1);

        let items = threads.view(Some(past_now));
        assert_eq!(items.len(), 1, "historical thread must not be closed by host wall clock");
        assert_eq!(items[0].get("summary").and_then(Value::as_str), Some(remind));
        assert_eq!(items[0].get("follow_up_available").and_then(Value::as_bool), Some(true));
        assert!(items[0].get("due_at").and_then(Value::as_str).is_some());

        // Past OVER_AFTER beyond follow_up_until should close under simulated now
        let expired_now = past_until + OVER_AFTER + 60.0;
        let after_expired = threads.view(Some(expired_now));
        assert!(after_expired.is_empty());
    }
}
