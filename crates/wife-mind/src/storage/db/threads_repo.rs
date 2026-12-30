//! Typed `threads` (reminders, promises, follow-ups, daily wakes) repository methods on `Database`.

use super::Database;
use rusqlite::{params, OptionalExtension, Row};

const DEFAULT_OVER_AFTER_SECS: f64 = 12.0 * 3600.0;
const DEFAULT_UNTIMED_FOR_SECS: f64 = 48.0 * 3600.0;

#[derive(Debug, Clone, PartialEq)]
pub struct ThreadDbRow {
    pub id: i64,
    pub subject: String,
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
    pub owner: String,
    pub wake: String,
}

#[derive(Debug, Clone, Copy)]
pub struct OpenThreadsQuery {
    pub now: f64,
    pub limit: usize,
    pub due_for_hers: Option<bool>,
    pub over_after_secs: f64,
    pub untimed_for_secs: f64,
}

impl OpenThreadsQuery {
    pub fn open(now: f64, limit: usize) -> Self {
        Self {
            now,
            limit,
            due_for_hers: None,
            over_after_secs: DEFAULT_OVER_AFTER_SECS,
            untimed_for_secs: DEFAULT_UNTIMED_FOR_SECS,
        }
    }

    pub fn due(now: f64, hers: bool, limit: usize) -> Self {
        Self {
            now,
            limit,
            due_for_hers: Some(hers),
            over_after_secs: DEFAULT_OVER_AFTER_SECS,
            untimed_for_secs: DEFAULT_UNTIMED_FOR_SECS,
        }
    }
}

#[derive(Debug, Clone)]
pub struct UpsertThreadRow<'a> {
    pub subject: &'a str,
    pub summary: &'a str,
    pub weight: f64,
    pub follow_up_at: Option<f64>,
    pub follow_up_until: Option<f64>,
    pub due_at: Option<f64>,
    pub now: f64,
    pub source_event_id: Option<i64>,
    pub owner: &'a str,
    pub wake: &'a str,
}

#[derive(Debug, Clone)]
pub struct ReflectPlanDb<'a> {
    pub source_event_id: i64,
    pub owner: &'a str,
    pub summary: &'a str,
    pub follow_up_at: Option<f64>,
    pub over_after_secs: f64,
    pub now: f64,
}

#[derive(Debug, Clone)]
pub struct RescheduleThreadDb<'a> {
    pub thread_id: i64,
    pub source_event_id: i64,
    pub summary: &'a str,
    pub follow_up_at: f64,
    pub over_after_secs: f64,
    pub owner_override: Option<&'a str>,
    pub wake_override: Option<&'a str>,
    pub now: f64,
}

fn thread_from_row(r: &Row<'_>) -> rusqlite::Result<ThreadDbRow> {
    Ok(ThreadDbRow {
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
        owner: r.get(12)?,
        wake: r.get(13)?,
    })
}

impl Database {
    pub fn refresh_and_list_open_threads(&self, query: &OpenThreadsQuery) -> Vec<ThreadDbRow> {
        let guard = self.conn.lock();
        let _ = guard.execute(
            "UPDATE threads SET \
                follow_up_at=follow_up_at+86400*(1+cast((?1-follow_up_until)/86400 AS INTEGER)), \
                due_at=follow_up_at+86400*(1+cast((?1-follow_up_until)/86400 AS INTEGER)), \
                follow_up_until=follow_up_until+86400*(1+cast((?1-follow_up_until)/86400 AS INTEGER)) \
             WHERE status='open' AND wake='daily' AND follow_up_until<=?1",
            [query.now],
        );
        let _ = guard.execute(
            "UPDATE threads SET status='closed', updated_at=? WHERE status='open' AND wake<>'daily' \
             AND ((follow_up_until IS NOT NULL AND follow_up_until < ?) OR (follow_up_at IS NULL AND created_at < ?))",
            params![
                query.now,
                query.now - query.over_after_secs,
                query.now - query.untimed_for_secs
            ],
        );
        let Ok(mut stmt) = guard.prepare(
            "SELECT id, subject, summary, status, weight, follow_up_at, follow_up_until, due_at, \
             created_at, updated_at, asked_at, source_event_id, owner, wake \
             FROM threads WHERE status='open' \
             AND NOT EXISTS (SELECT 1 FROM events e WHERE e.id=threads.source_event_id AND e.kind='user' \
                AND (coalesce(json_extract(e.meta,'$.misheard'),0)<>0 \
                    OR coalesce(json_extract(e.meta,'$.unsure'),0)<>0 \
                    OR coalesce(json_extract(e.meta,'$.disputed'),0)<>0)) \
             AND (?2 IS NULL OR ((owner='her')=?2 AND follow_up_at<=?3 \
                 AND (follow_up_until IS NULL OR follow_up_until>?3) \
                 AND (asked_at IS NULL OR asked_at<follow_up_at))) \
             ORDER BY (wake<>'') DESC, weight DESC, updated_at DESC LIMIT ?1",
        ) else {
            return Vec::new();
        };
        stmt.query_map(
            params![query.limit as i64, query.due_for_hers, query.now],
            thread_from_row,
        )
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn due_threads(&self, now: f64, hers: bool, limit: usize) -> Vec<ThreadDbRow> {
        self.refresh_and_list_open_threads(&OpenThreadsQuery::due(now, hers, limit))
    }

    pub fn open_threads(&self, now: f64, limit: usize) -> Vec<ThreadDbRow> {
        self.refresh_and_list_open_threads(&OpenThreadsQuery::open(now, limit))
    }

    pub fn count_asked_threads_since(&self, since_at: f64) -> usize {
        self.conn
            .lock()
            .query_row(
                "SELECT count(*) FROM threads WHERE asked_at >= ? AND owner<>'her' AND wake=''",
                [since_at],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0) as usize
    }

    pub fn mark_threads_asked(&self, thread_ids: &[i64], now: f64) -> usize {
        let mut updated = 0usize;
        for tid in thread_ids {
            let n = self
                .conn
                .lock()
                .execute(
                    "UPDATE threads SET asked_at=?1, \
                        status=CASE WHEN wake='once' THEN 'resolved' ELSE status END, \
                        follow_up_at=CASE WHEN wake='daily' THEN follow_up_at+86400 ELSE follow_up_at END, \
                        follow_up_until=CASE WHEN wake='daily' THEN follow_up_until+86400 ELSE follow_up_until END, \
                        due_at=CASE WHEN wake='daily' THEN follow_up_at+86400 ELSE due_at END \
                     WHERE id=?2 AND status='open' AND follow_up_at<=?1 \
                       AND (asked_at IS NULL OR asked_at<follow_up_at)",
                    params![now, tid],
                )
                .unwrap_or(0);
            updated += n;
        }
        if updated > 0 {
            self.notify_changed();
        }
        updated
    }

    pub fn close_thread(&self, thread_id: i64, resolved: bool, now: f64) -> bool {
        let status = if resolved { "resolved" } else { "closed" };
        let changed = self
            .conn
            .lock()
            .execute(
                "UPDATE threads SET status=?1, updated_at=?2 WHERE id=?3 AND status='open'",
                params![status, now, thread_id],
            )
            .is_ok_and(|n| n == 1);
        if changed {
            self.notify_changed();
        }
        changed
    }

    pub fn snooze_thread(
        &self,
        thread_id: i64,
        follow_up_at: f64,
        follow_up_until: Option<f64>,
        now: f64,
    ) -> bool {
        let changed = self
            .conn
            .lock()
            .execute(
                "UPDATE threads SET follow_up_at=?1, follow_up_until=COALESCE(?2, follow_up_until), \
                 updated_at=?3 WHERE id=?4 AND status='open'",
                params![follow_up_at, follow_up_until, now, thread_id],
            )
            .is_ok_and(|n| n == 1);
        if changed {
            self.notify_changed();
        }
        changed
    }

    pub fn upsert_thread(&self, row: &UpsertThreadRow<'_>) -> anyhow::Result<(i64, bool)> {
        let result = {
            let guard = self.conn.lock();
            let existing: Option<i64> = guard
                .query_row(
                    "SELECT id FROM threads WHERE subject=?1 AND owner=?2 AND status='open'",
                    params![row.subject, row.owner],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(eid) = existing {
                guard.execute(
                    "UPDATE threads SET summary=?1, weight=?2, follow_up_at=?3, follow_up_until=?4, \
                     due_at=?5, updated_at=?6, source_event_id=coalesce(?7, source_event_id), wake=?8 \
                     WHERE id=?9 AND status='open'",
                    params![
                        row.summary,
                        row.weight,
                        row.follow_up_at,
                        row.follow_up_until,
                        row.due_at,
                        row.now,
                        row.source_event_id,
                        row.wake,
                        eid
                    ],
                )?;
                (eid, false)
            } else {
                guard.execute(
                    "INSERT INTO threads(subject, summary, status, weight, follow_up_at, \
                     follow_up_until, due_at, created_at, updated_at, source_event_id, owner, wake) \
                     VALUES(?1, ?2, 'open', ?3, ?4, ?5, ?6, ?7, ?7, ?8, ?9, ?10)",
                    params![
                        row.subject,
                        row.summary,
                        row.weight,
                        row.follow_up_at,
                        row.follow_up_until,
                        row.due_at,
                        row.now,
                        row.source_event_id,
                        row.owner,
                        row.wake
                    ],
                )?;
                (guard.last_insert_rowid(), true)
            }
        };
        self.notify_changed();
        Ok(result)
    }

    pub fn dedup_thread_subject_exists(
        &self,
        source_event_id: i64,
        owner: &str,
        subject: &str,
        follow_up_at: Option<f64>,
    ) -> bool {
        self.conn
            .lock()
            .query_row(
                "SELECT 1 FROM threads WHERE source_event_id=?1 AND owner=?2 \
                 AND (subject=?3 OR subject=?3||':listen' \
                      OR (subject LIKE ?3||':plan:%' AND follow_up_at IS ?4)) LIMIT 1",
                params![source_event_id, owner, subject, follow_up_at],
                |_| Ok(()),
            )
            .is_ok()
    }

    pub fn wake_thread_exists_for_source(&self, source_event_id: i64, subject: &str) -> bool {
        self.conn
            .lock()
            .query_row(
                "SELECT 1 FROM threads WHERE source_event_id=?1 AND subject=?2 AND wake<>'' LIMIT 1",
                params![source_event_id, subject],
                |_| Ok(()),
            )
            .is_ok()
    }

    pub fn open_thread_exists(&self, thread_id: i64) -> bool {
        self.conn
            .lock()
            .query_row(
                "SELECT id FROM threads WHERE id=?1 AND status='open'",
                [thread_id],
                |r| r.get::<_, i64>(0),
            )
            .optional()
            .ok()
            .flatten()
            .is_some()
    }

    pub fn get_open_thread(&self, thread_id: i64) -> Option<ThreadDbRow> {
        self.conn
            .lock()
            .query_row(
                "SELECT id, subject, summary, status, weight, follow_up_at, follow_up_until, due_at, \
                 created_at, updated_at, asked_at, source_event_id, owner, wake \
                 FROM threads WHERE id=?1 AND status='open'",
                [thread_id],
                thread_from_row,
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn list_hot_open_threads(&self, limit: usize) -> Vec<ThreadDbRow> {
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(
            "SELECT id, subject, summary, status, weight, follow_up_at, follow_up_until, due_at, \
             created_at, updated_at, asked_at, source_event_id, owner, wake \
             FROM threads WHERE status='open' \
             AND NOT EXISTS (SELECT 1 FROM events e WHERE e.id=threads.source_event_id AND e.kind='user' \
                AND (coalesce(json_extract(e.meta,'$.misheard'),0)<>0 \
                    OR coalesce(json_extract(e.meta,'$.unsure'),0)<>0 \
                    OR coalesce(json_extract(e.meta,'$.disputed'),0)<>0)) \
             ORDER BY (wake<>'') DESC, (due_at IS NOT NULL) DESC, weight DESC, updated_at DESC, id DESC \
             LIMIT ?1",
        ) else {
            return Vec::new();
        };
        stmt.query_map([limit as i64], thread_from_row)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect()
    }

    /// Atomic claim-or-insert for reflection-extracted plans (`threads.rs::reflect_plan`).
    pub fn reflect_plan_tx(&self, req: &ReflectPlanDb<'_>) -> bool {
        let summary: String = req.summary.trim().chars().take(500).collect();
        if summary.is_empty() || !matches!(req.owner, "shared" | "user") {
            return false;
        }
        let changed = self.with_conn(|conn| {
            if self.verified_owner_event(req.source_event_id).is_none() {
                return false;
            }
            let base = format!("E{}", req.source_event_id);
            let claimed = conn.execute(
                "UPDATE threads SET subject=?1||':listen', summary=?3 \
                 WHERE source_event_id=?2 AND owner=?5 AND subject=?1 AND follow_up_at IS ?4 \
                   AND status='open' AND wake=''",
                params![base, req.source_event_id, summary, req.follow_up_at, req.owner],
            );
            match claimed {
                Ok(0) => {}
                Ok(_) => return true,
                Err(_) => return false,
            }
            conn.execute(
                "INSERT INTO threads(subject,summary,status,weight,follow_up_at,follow_up_until,due_at, \
                                     created_at,updated_at,source_event_id,owner) \
                 SELECT ?1||':plan:'||(SELECT count(*)+1 FROM threads WHERE source_event_id=?2), \
                        ?3,'open',0.5,?4,?5,?4,?6,?6,?2,?7 \
                 WHERE NOT EXISTS ( \
                    SELECT 1 FROM threads WHERE source_event_id=?2 AND owner=?7 \
                    AND ((wake='daily' AND cast(follow_up_at-?4 AS INTEGER)%86400=0) \
                         OR (follow_up_at IS ?4 AND (summary=?3 OR subject=?1))))",
                params![
                    base,
                    req.source_event_id,
                    summary,
                    req.follow_up_at,
                    req.follow_up_at.map(|t| t + req.over_after_secs),
                    req.now,
                    req.owner
                ],
            )
            .is_ok_and(|rows| rows == 1)
        });
        if changed {
            self.notify_changed();
        }
        changed
    }

    /// Atomic reschedule transaction: closes the prior open thread and inserts the replacement plan.
    /// Returns `Some(is_wake_or_hers)` on success, `None` when validation or state check fails.
    pub fn reschedule_thread_tx(&self, req: &RescheduleThreadDb<'_>) -> Option<bool> {
        let summary: String = req.summary.trim().chars().take(500).collect();
        if summary.is_empty() || !req.follow_up_at.is_finite() || req.follow_up_at < req.now {
            return None;
        }
        self.in_transaction(|tx_db| {
            if tx_db.verified_owner_event(req.source_event_id).is_none() {
                anyhow::bail!("unverified source event");
            }
            let (prior_owner, prior_wake, weight, prior_source) = tx_db.with_conn(|conn| {
                conn.query_row(
                    "SELECT owner, wake, weight, source_event_id FROM threads \
                     WHERE id=?1 AND status='open' AND created_at<=?2 \
                       AND (source_event_id IS NULL OR source_event_id<?3)",
                    params![req.thread_id, req.now, req.source_event_id],
                    |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, f64>(2)?,
                            r.get::<_, Option<i64>>(3)?,
                        ))
                    },
                )
            })?;
            if prior_source
                .and_then(|id| tx_db.event(id))
                .is_some_and(|e| !e.reliable())
            {
                anyhow::bail!("unreliable prior source event");
            }
            let owner = req.owner_override.unwrap_or(&prior_owner);
            let wake = req.wake_override.unwrap_or(&prior_wake);
            if !matches!(owner, "user" | "shared" | "her")
                || !matches!(wake, "" | "once" | "daily")
                || (owner == "her" && !wake.is_empty())
            {
                anyhow::bail!("invalid owner or wake override");
            }
            tx_db.with_conn(|conn| -> anyhow::Result<()> {
                conn.execute(
                    "INSERT INTO threads(subject,summary,status,weight,follow_up_at,follow_up_until,due_at, \
                                         created_at,updated_at,source_event_id,owner,wake) \
                     VALUES(?1,?2,'open',?3,?4,?5,?4,?6,?6,?7,?8,?9)",
                    params![
                        format!("E{}", req.source_event_id),
                        summary,
                        weight,
                        req.follow_up_at,
                        req.follow_up_at + req.over_after_secs,
                        req.now,
                        req.source_event_id,
                        owner,
                        wake
                    ],
                )?;
                let closed = conn.execute(
                    "UPDATE threads SET status='closed', updated_at=?1 WHERE id=?2 AND status='open'",
                    params![req.now, req.thread_id],
                )?;
                anyhow::ensure!(closed == 1, "prior thread already closed");
                Ok(())
            })?;
            tx_db.notify_changed();
            Ok(!wake.is_empty() || owner == "her")
        })
        .ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_repo_upsert_due_snooze_mark_asked_and_close() {
        let db = Database::open(":memory:").unwrap();
        let now = 1_770_000_000.0;
        let (tid, created) = db
            .upsert_thread(&UpsertThreadRow {
                subject: "exam",
                summary: "morning exam check-in",
                weight: 0.8,
                follow_up_at: Some(now + 60.0),
                follow_up_until: Some(now + 3600.0),
                due_at: Some(now + 60.0),
                now,
                source_event_id: None,
                owner: "user",
                wake: "",
            })
            .unwrap();
        assert!(created);
        assert!(db.open_thread_exists(tid));
        assert!(db.due_threads(now + 10.0, false, 10).is_empty());
        assert_eq!(db.due_threads(now + 120.0, false, 10).len(), 1);
        assert_eq!(db.open_threads(now + 120.0, 10).len(), 1);

        // Upsert same subject + owner updates in place
        let (tid2, created2) = db
            .upsert_thread(&UpsertThreadRow {
                subject: "exam",
                summary: "updated exam check-in",
                weight: 0.9,
                follow_up_at: Some(now + 60.0),
                follow_up_until: Some(now + 3600.0),
                due_at: Some(now + 60.0),
                now: now + 5.0,
                source_event_id: None,
                owner: "user",
                wake: "",
            })
            .unwrap();
        assert_eq!(tid, tid2);
        assert!(!created2);

        assert!(db.snooze_thread(tid, now + 300.0, None, now + 120.0));
        assert!(db.due_threads(now + 150.0, false, 10).is_empty());
        assert_eq!(db.due_threads(now + 350.0, false, 10).len(), 1);

        assert_eq!(db.mark_threads_asked(&[tid], now + 360.0), 1);
        assert_eq!(db.count_asked_threads_since(now), 1);
        assert!(db.close_thread(tid, true, now + 400.0));
        assert!(!db.open_thread_exists(tid));
    }

    #[test]
    fn threads_repo_get_open_reflect_plan_and_reschedule_tx() {
        let db = Database::open(":memory:").unwrap();
        let now = 1_770_000_000.0;
        let e1 = db
            .add_event("user", "meet at 3pm", "master", Some(now), Default::default())
            .unwrap();
        let e2 = db
            .add_event("user", "move to 5pm", "master", Some(now + 10.0), Default::default())
            .unwrap();
        assert!(db.reflect_plan_tx(&ReflectPlanDb {
            source_event_id: e1,
            owner: "user",
            summary: "meeting at 3pm",
            follow_up_at: Some(now + 3600.0),
            over_after_secs: 43200.0,
            now,
        }));
        // Duplicate reflection of same item is deduplicated
        assert!(!db.reflect_plan_tx(&ReflectPlanDb {
            source_event_id: e1,
            owner: "user",
            summary: "meeting at 3pm",
            follow_up_at: Some(now + 3600.0),
            over_after_secs: 43200.0,
            now: now + 1.0,
        }));
        let open = db.list_hot_open_threads(5);
        assert_eq!(open.len(), 1);
        let old_id = open[0].id;
        assert_eq!(db.get_open_thread(old_id).unwrap().summary, "meeting at 3pm");

        let rescheduled = db.reschedule_thread_tx(&RescheduleThreadDb {
            thread_id: old_id,
            source_event_id: e2,
            summary: "meeting moved to 5pm",
            follow_up_at: now + 7200.0,
            over_after_secs: 43200.0,
            owner_override: None,
            wake_override: Some("once"),
            now: now + 10.0,
        });
        assert_eq!(rescheduled, Some(true));
        assert!(db.get_open_thread(old_id).is_none());
        let open_after = db.open_threads(now + 10.0, 5);
        assert_eq!(open_after.len(), 1);
        assert_eq!(open_after[0].summary, "meeting moved to 5pm");
        assert_eq!(open_after[0].wake, "once");
    }
}
