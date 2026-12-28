use crate::storage::db::{now_secs, Database};
use chrono::{DateTime, FixedOffset, Local, TimeZone};
use rusqlite::OptionalExtension;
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
        self.db.with_conn(|conn| {
            // Daily wake-ups reuse the same thread ID. If offline past an entire validity window, advance to the latest still-valid day.
            let _ = conn.execute(
                "UPDATE threads SET
                    follow_up_at=follow_up_at+86400*(1+cast((?1-follow_up_until)/86400 AS INTEGER)),
                    due_at=follow_up_at+86400*(1+cast((?1-follow_up_until)/86400 AS INTEGER)),
                    follow_up_until=follow_up_until+86400*(1+cast((?1-follow_up_until)/86400 AS INTEGER))
                 WHERE status='open' AND wake='daily' AND follow_up_until<=?1",
                [now],
            );
            let _ = conn.execute(
                "UPDATE threads SET status='closed', updated_at=? WHERE status='open' AND wake<>'daily'
                 AND ((follow_up_until IS NOT NULL AND follow_up_until < ?) OR (follow_up_at IS NULL AND created_at < ?))",
                rusqlite::params![now, now - OVER_AFTER, now - UNTIMED_FOR],
            );
            let Ok(mut stmt) = conn.prepare(
                "SELECT id, subject, summary, status, weight, follow_up_at, follow_up_until, due_at, created_at, updated_at, asked_at, source_event_id, owner, wake FROM threads WHERE status='open'
                 AND NOT EXISTS (SELECT 1 FROM events e WHERE e.id=threads.source_event_id AND e.kind='user'
                    AND (coalesce(json_extract(e.meta,'$.misheard'),0)<>0
                        OR coalesce(json_extract(e.meta,'$.unsure'),0)<>0
                        OR coalesce(json_extract(e.meta,'$.disputed'),0)<>0))
                 AND (?2 IS NULL OR ((owner='her')=?2 AND follow_up_at<=?3
                     AND (follow_up_until IS NULL OR follow_up_until>?3)
                     AND (asked_at IS NULL OR asked_at<follow_up_at)))
                 ORDER BY (wake<>'') DESC, weight DESC, updated_at DESC LIMIT ?1",
            ) else {
                return Vec::new();
            };
            stmt.query_map(rusqlite::params![limit as i64, due_for, now], |r| {
                Ok(ThreadRecord {
                    id: r.get(0)?,
                    subject: r.get(1)?,
                    summary: r.get(2)?,
                    status: r.get(3)?,
                    weight: r.get(4)?,
                    follow_up_at: r.get(5)?,
                    follow_up_until: r.get(6)?,
                    due_at: r.get(7)?,
                    created_at: r.get(8)?,
                    updated_at: r.get(9)?,
                    asked_at: r.get(10)?,
                    source_event_id: r.get(11)?,
                    owner:r.get(12)?,
                    wake: r.get(13)?,
                })
            })
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect()
        })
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
        self.db.with_conn(|conn| {
            conn.query_row(
                "SELECT count(*) FROM threads WHERE asked_at >= ? AND owner<>'her' AND wake=''",
                [start],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0) as usize
        })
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
        for tid in thread_ids {
            // Settle only after actual delivery; duplicate receipts, cancelled items, or rescheduled items do not consume the next occurrence.
            let _ = self.db.execute(
                "UPDATE threads SET asked_at=?1,
                    status=CASE WHEN wake='once' THEN 'resolved' ELSE status END,
                    follow_up_at=CASE WHEN wake='daily' THEN follow_up_at+86400 ELSE follow_up_at END,
                    follow_up_until=CASE WHEN wake='daily' THEN follow_up_until+86400 ELSE follow_up_until END,
                    due_at=CASE WHEN wake='daily' THEN follow_up_at+86400 ELSE due_at END
                 WHERE id=?2 AND status='open' AND follow_up_at<=?1
                   AND (asked_at IS NULL OR asked_at<follow_up_at)",
                &[&stamp, tid],
            );
        }
    }

    /// Reflection may extract multiple items from one utterance. Deduplicate only matching items; resolved plans must not be reopened by replay.
    pub(crate) fn reflect_plan(
        &self, source: i64, owner: &str, summary: &str, when: Option<f64>, now: f64,
    ) -> bool {
        let summary: String = summary.trim().chars().take(500).collect();
        if summary.is_empty() || !matches!(owner, "shared" | "user") { return false; }
        let changed = self.db.with_conn(|conn| {
            if self.db.verified_owner_event(source).is_none() { return false; }
            let base = format!("E{source}");
            // Listen may already have recorded the whole utterance once. Refine it first with the matching-time item,
            // keeping its ID and reminded status; other items even at the same timestamp can still register independently.
            let claimed = conn.execute(
                "UPDATE threads SET subject=?1||':listen',summary=?3
                 WHERE source_event_id=?2 AND owner=?5 AND subject=?1 AND follow_up_at IS ?4
                   AND status='open' AND wake=''",
                rusqlite::params![base,source,summary,when,owner],
            );
            match claimed {
                Ok(0) => {}
                Ok(_) => return true,
                Err(_) => return false,
            }
            conn.execute(
                "INSERT INTO threads(subject,summary,status,weight,follow_up_at,follow_up_until,due_at,
                                     created_at,updated_at,source_event_id,owner)
                 SELECT ?1||':plan:'||(SELECT count(*)+1 FROM threads WHERE source_event_id=?2),
                        ?3,'open',0.5,?4,?5,?4,?6,?6,?2,?7
                 WHERE NOT EXISTS (
                    SELECT 1 FROM threads WHERE source_event_id=?2 AND owner=?7
                    AND ((wake='daily' AND cast(follow_up_at-?4 AS INTEGER)%86400=0)
                         OR (follow_up_at IS ?4 AND (summary=?3 OR subject=?1))))",
                rusqlite::params![base,source,summary,when,when.map(|t| t+OVER_AFTER),now,owner],
            ).is_ok_and(|rows| rows == 1)
        });
        if changed {
            self.db.notify_changed();
        }
        changed
    }

    /// Rescheduling keeps the original record. Closing the old ID and inserting the new plan must succeed atomically.
    /// Returns whether a wake-up or promise from her already exists so no duplicate reminder is created.
    pub(crate) fn reschedule(&self, tid: i64, op: &Value, source: i64, now: f64) -> Option<bool> {
        let when = parse_time_val(&op["follow_up_at"], now, self.tz_offset_secs).filter(|t| *t >= now)?;
        let summary: String = op["summary"].as_str()?.trim().chars().take(500).collect();
        if summary.is_empty() { return None; }
        let saved = self.db.with_conn(|conn| {
            let tx = conn.unchecked_transaction().ok()?;
            self.db.verified_owner_event(source)?;
            let (prior_owner, prior_wake, weight, prior_source) = tx.query_row(
                "SELECT owner,wake,weight,source_event_id FROM threads
                 WHERE id=?1 AND status='open' AND created_at<=?2
                   AND (source_event_id IS NULL OR source_event_id<?3)",
                rusqlite::params![tid,now,source],
                |r| Ok((r.get::<_,String>(0)?, r.get::<_,String>(1)?, r.get::<_,f64>(2)?, r.get::<_,Option<i64>>(3)?)),
            ).ok()?;
            if prior_source.and_then(|id| self.db.event(id)).is_some_and(|e| !e.reliable()) {
                return None;
            }
            let owner = op["owner"].as_str().unwrap_or(&prior_owner);
            let wake = op["wake"].as_str().unwrap_or(&prior_wake);
            if !matches!(owner, "user" | "shared" | "her")
                || !matches!(wake, "" | "once" | "daily") || (owner == "her" && !wake.is_empty())
            {
                return None;
            }
            tx.execute(
                "INSERT INTO threads(subject,summary,status,weight,follow_up_at,follow_up_until,due_at,
                                     created_at,updated_at,source_event_id,owner,wake)
                 VALUES(?1,?2,'open',?3,?4,?5,?4,?6,?6,?7,?8,?9)",
                rusqlite::params![format!("E{source}"),summary,weight,when,when+OVER_AFTER,now,source,owner,wake],
            ).ok()?;
            if tx.execute("UPDATE threads SET status='closed',updated_at=? WHERE id=? AND status='open'",
                          rusqlite::params![now,tid]).ok()? != 1 {
                return None;
            }
            tx.commit().ok()?;
            Some(!wake.is_empty() || owner == "her")
        });
        if saved.is_some() {
            self.db.notify_changed();
        }
        saved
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
                    if self.db.with_conn(|conn| conn.query_row(
                        "SELECT 1 FROM threads WHERE source_event_id=?1 AND owner=?2
                         AND (subject=?3 OR subject=?3||':listen'
                              OR (subject LIKE ?3||':plan:%' AND follow_up_at IS ?4)) LIMIT 1",
                        rusqlite::params![source,owner,subject,start], |_| Ok(()),
                    ).is_ok()) {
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
                        if self.db.with_conn(|conn| conn.query_row(
                            "SELECT 1 FROM threads WHERE source_event_id=? AND subject=? AND wake<>'' LIMIT 1",
                            rusqlite::params![source.id, subject], |_| Ok(())
                        ).is_ok()) {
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
                let existing: Option<i64> = self.db.with_conn(|conn| {
                    conn.query_row(
                        "SELECT id FROM threads WHERE subject=? AND owner=? AND status='open'",
                        rusqlite::params![subject, owner],
                        |r| r.get(0),
                    )
                    .optional()
                    .ok()
                    .flatten()
                });
                if let Some(eid) = existing {
                    if self.db.execute(
                        "UPDATE threads SET summary=?, weight=?, follow_up_at=?, follow_up_until=?, due_at=?, updated_at=?,
                         source_event_id=coalesce(?,source_event_id), wake=? WHERE id=? AND status='open'",
                        &[&summary, &weight, &start, &end, &due, &now, &source_event_id, &wake, &eid],
                    ).is_err(){continue;}
                    log.push(format!("update T{eid}"));
                } else if let Ok(new_id) = self.db.execute(
                    "INSERT INTO threads(subject, summary, status, weight, follow_up_at, follow_up_until, due_at, created_at, updated_at, source_event_id,owner,wake) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    &[&subject, &summary, &"open", &weight, &start, &end, &due, &now, &now, &source_event_id, &owner, &wake],
                ) {
                    log.push(format!("open T{new_id}"));
                }
                continue;
            }
            let tid_opt = change
                .get("thread_id")
                .and_then(|v| v.as_str())
                .and_then(|s| s.trim().strip_prefix('T'))
                .and_then(|s| s.parse::<i64>().ok());
            let Some(tid) = tid_opt else { continue };
            let exists = self.db.with_conn(|conn| {
                conn.query_row("SELECT id FROM threads WHERE id=? AND status='open'", [tid], |r| {
                    r.get::<_, i64>(0)
                })
                .optional()
                .ok()
                .flatten()
                .is_some()
            });
            if !exists {
                continue;
            }
            if op == "close" || op == "resolve" {
                let st = if op == "close" { "closed" } else { "resolved" };
                if self
                    .db
                    .execute(
                        "UPDATE threads SET status=?, updated_at=? WHERE id=? AND status='open'",
                        &[&st, &now, &tid],
                    )
                    .is_err()
                {
                    continue;
                }
                log.push(format!("{op} T{tid}"));
            }
        }
        log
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
