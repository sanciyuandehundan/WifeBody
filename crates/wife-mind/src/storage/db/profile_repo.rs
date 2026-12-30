//! Typed `user_understanding`, `preferences`, `narrative`, and `life` repository methods on `Database`.

use super::{now_secs, Database, PreferenceRow, SettingsState, CURRENT_REQUIREMENT};
use crate::core_types::policy::Settings;
use crate::core_types::provenance::VerifiedOwnerUtterance;
use rusqlite::{params, OptionalExtension, Row};
use serde_json::{json, Map, Value};

#[derive(Debug, Clone)]
pub struct NewUserUnderstanding<'a> {
    pub facet: &'a str,
    pub content: &'a str,
    pub status: &'a str,
    pub evidence_ids: &'a [String],
    pub seen_count: i64,
    pub locked: bool,
    pub created_stage: u8,
    pub now: f64,
}

#[derive(Debug, Clone)]
pub struct UserUnderstandingPatch<'a> {
    pub id: i64,
    pub facet: Option<&'a str>,
    pub content: Option<&'a str>,
    pub status: Option<&'a str>,
    pub evidence_ids: Option<&'a [String]>,
    pub seen_count: Option<i64>,
    pub now: f64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct UserUnderstandingRow {
    pub id: i64,
    pub facet: String,
    pub content: String,
    pub status: String,
    pub evidence_ids: Vec<String>,
    pub seen_count: i64,
    pub locked: bool,
    pub created_stage: u8,
    pub created_at: f64,
    pub updated_at: f64,
}

/// Typed mutation operation on `user_understanding` applied via `Database::apply_profile_op`.
#[derive(Debug, Clone)]
pub enum ProfileOp<'a> {
    Add(NewUserUnderstanding<'a>),
    Update(UserUnderstandingPatch<'a>),
    Retire { id: i64, now: f64 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ActivePreferenceSummary {
    pub id: i64,
    pub content: String,
    pub created_at: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SelfNarrativeRow {
    pub at: f64,
    pub text: String,
}

#[derive(Debug, Clone, Copy)]
pub struct NarrativeWindowQuery {
    pub thought_from: f64,
    pub now: f64,
    pub thought_limit: usize,
    pub narrative_from: f64,
    pub narrative_limit: usize,
}

fn user_understanding_from_row(row: &Row<'_>) -> rusqlite::Result<UserUnderstandingRow> {
    let ev_str: String = row.get(4)?;
    let evidence_ids: Vec<String> = serde_json::from_str(&ev_str).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(4, rusqlite::types::Type::Text, Box::new(e))
    })?;
    Ok(UserUnderstandingRow {
        id: row.get(0)?,
        facet: row.get(1)?,
        content: row.get(2)?,
        status: row.get(3)?,
        evidence_ids,
        seen_count: row.get(5)?,
        locked: row.get::<_, i64>(6)? != 0,
        created_stage: (row.get::<_, i64>(7)?.clamp(0, 4)) as u8,
        created_at: row.get(8)?,
        updated_at: row.get(9)?,
    })
}

impl Database {
    pub fn note_replacement(&self, source_id: &str, previous: &str, current: &str, at: Option<f64>) {
        if previous == current {
            return;
        }
        let mut items = self
            .get_kv("superseded_facts")
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default();
        let mut entry = Map::new();
        entry.insert("previous_source_id".to_string(), json!(source_id));
        entry.insert("content".to_string(), json!(previous));
        entry.insert("replacement".to_string(), json!(current));
        entry.insert("status".to_string(), json!("superseded"));
        if let Some(ts) = at {
            entry.insert("at".to_string(), json!(ts));
        }
        items.push(Value::Object(entry));
        let start = items.len().saturating_sub(6);
        self.set_kv("superseded_facts", &Value::Array(items[start..].to_vec()));
    }

    /// Type-sealed owner preference write accepting ONLY a `VerifiedOwnerUtterance`.
    pub fn record_owner_preference(
        &self,
        utterance: &VerifiedOwnerUtterance,
        event_id: i64,
        replaces: Option<i64>,
    ) -> bool {
        self.add_preference(
            utterance.text(),
            Some(event_id),
            Some(utterance.at()),
            replaces,
        )
    }

    pub fn add_preference(
        &self,
        content: &str,
        source_event_id: Option<i64>,
        at: Option<f64>,
        replaces: Option<i64>,
    ) -> bool {
        self.save_requirement(content, source_event_id, at, replaces, None)
    }

    pub fn save_requirement(
        &self,
        content: &str,
        source_event_id: Option<i64>,
        at: Option<f64>,
        replaces: Option<i64>,
        settings: Option<&Settings>,
    ) -> bool {
        let ids = source_event_id.into_iter().collect::<Vec<_>>();
        self.write_requirement(content, &ids, at, replaces, settings)
    }

    pub fn add_quoted_requirement(&self, ids: &[i64], replaces: Option<i64>) -> bool {
        let mut ids = ids.to_vec();
        ids.sort_unstable();
        ids.dedup();
        let Some(content) = self.quoted_events(&ids) else {
            return false;
        };
        let at = ids.last().and_then(|i| self.event(*i)).map(|e| e.at);
        self.write_requirement(&content, &ids, at, replaces, None)
    }

    fn write_requirement(
        &self,
        content: &str,
        ids: &[i64],
        at: Option<f64>,
        replaces: Option<i64>,
        settings: Option<&Settings>,
    ) -> bool {
        let source_event_id = ids.last().copied();
        if content.trim().is_empty() || content.chars().count() > 600 {
            return false;
        }
        let source_ids = json!(ids).to_string();

        let stamp = at.unwrap_or_else(now_secs);
        let encoded = settings.map(|s| s.as_json().to_string());
        let state = i64::from(settings.is_some());
        let guard = self.conn.lock();
        if !ids.is_empty() && self.quoted_events(ids).is_none() {
            return false;
        }
        let prev = if let Some(id) = replaces {
            let Ok(old) = guard.query_row(
                "SELECT content FROM preferences WHERE id=? AND active=1",
                [id],
                |r| r.get::<_, String>(0),
            ) else {
                return false;
            };
            let updated = guard.execute(
                "UPDATE preferences SET content=?,her_text='',created_at=?,source_event_id=?,source_ids=?,
                 settings_json=COALESCE(?,settings_json),settings_state=?,proposal_json=NULL,
                 settings_at=COALESCE(?,settings_at,created_at) WHERE id=? AND active=1",
                params![
                    content,
                    stamp,
                    source_event_id,
                    source_ids,
                    encoded,
                    state,
                    settings.map(|_| stamp),
                    id
                ],
            );
            if !matches!(updated, Ok(1)) {
                return false;
            }
            Some((id, old))
        } else {
            let inserted = guard.execute(
                "INSERT INTO preferences(kind,content,created_at,source_event_id,settings_json,settings_state,source_ids)
                 SELECT 'preference',?1,?2,?3,COALESCE(?4,'{}'),?5,?6
                 WHERE NOT EXISTS (SELECT 1 FROM preferences WHERE active=1 AND (content=?1 OR source_event_id=?3))",
                params![content, stamp, source_event_id, encoded, state, source_ids],
            );
            if !matches!(inserted, Ok(1)) {
                return false;
            }
            None
        };
        drop(guard);
        if let Some((id, old)) = prev {
            if old != content {
                self.note_replacement(&format!("P{id}"), &old, content, Some(stamp));
            }
        }
        self.notify_changed();
        if settings.is_none() {
            self.request_settings();
        }
        true
    }

    pub fn finish_settings(&self, row: &PreferenceRow, settings: Option<&Settings>) -> bool {
        self.finish_settings_staged(row, settings, false)
    }

    pub fn finish_settings_staged(
        &self,
        row: &PreferenceRow,
        settings: Option<&Settings>,
        force_review: bool,
    ) -> bool {
        let (safe, pending) = match settings {
            Some(next) => {
                let Some(previous) = row.settings.as_ref() else {
                    return false;
                };
                let (staged_safe, staged_pending) = next.stage(previous);
                if force_review && staged_pending.is_none() && next != previous {
                    (Some(previous.clone()), Some(next.clone()))
                } else {
                    (staged_safe, staged_pending)
                }
            }
            None => Default::default(),
        };
        let state = if settings.is_none() {
            2
        } else if pending.is_some() {
            3
        } else {
            1
        };
        let updated = self.conn.lock().execute(
            &format!(
                "UPDATE preferences SET settings_json=COALESCE(?1,settings_json),settings_state=?2,
                 settings_at=CASE WHEN ?1 IS NOT NULL THEN created_at ELSE settings_at END,
                 proposal_json=?3,her_text=?8 WHERE id=?4 AND created_at=?5 AND content=?6
                 AND source_event_id IS ?7 AND active=1 AND settings_state=0
                 AND (?2=2 OR ({CURRENT_REQUIREMENT}))"
            ),
            params![
                safe.map(|s| s.as_json().to_string()),
                state,
                pending.map(|s| s.as_json().to_string()),
                row.id,
                row.created_at,
                row.content,
                row.source_event_id,
                row.her_text.trim()
            ],
        );
        if !matches!(updated, Ok(1)) {
            return false;
        }
        self.notify_changed();
        true
    }

    pub fn decide_settings(&self, row: &PreferenceRow, accept: bool) -> bool {
        let Some(patch) = &row.proposal else {
            return false;
        };
        if row.settings_state != SettingsState::Review {
            return false;
        }
        let updated = self.conn.lock().execute(
            "UPDATE preferences SET
             settings_json=CASE WHEN ?1 THEN proposal_json ELSE settings_json END,
             settings_at=CASE WHEN ?1 THEN created_at ELSE settings_at END,
             proposal_json=NULL,
             settings_state=CASE WHEN ?1 OR settings_json IS NOT NULL THEN 1 ELSE 2 END
             WHERE id=?2 AND created_at=?3 AND content=?4 AND source_event_id IS ?5
             AND active=1 AND settings_state=3 AND proposal_json=?6",
            params![
                accept,
                row.id,
                row.created_at,
                row.content,
                row.source_event_id,
                patch.as_json().to_string()
            ],
        );
        if !matches!(updated, Ok(1)) {
            return false;
        }
        self.notify_changed();
        true
    }

    pub fn active_preferences(&self) -> Vec<PreferenceRow> {
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(
            "SELECT id, kind, content, active, created_at, source_event_id,settings_json,settings_state,settings_at,proposal_json,source_ids,coalesce(her_text,'') \
             FROM preferences WHERE active=1 ORDER BY created_at ASC, id ASC",
        ) else {
            return Vec::new();
        };
        stmt.query_map([], |r| {
            let settings = r
                .get::<_, Option<String>>(6)?
                .and_then(|raw| serde_json::from_str(&raw).ok());
            let proposal = r
                .get::<_, Option<String>>(9)?
                .and_then(|raw| serde_json::from_str(&raw).ok());
            let settings_state = match r.get::<_, i64>(7)? {
                3 if proposal.is_some() => SettingsState::Review,
                0 => SettingsState::Pending,
                1 if settings.is_some() => SettingsState::Ready,
                _ => SettingsState::Failed,
            };
            let source_event_id: Option<i64> = r.get(5)?;
            let source_ids = r
                .get::<_, Option<String>>(10)?
                .and_then(|v| serde_json::from_str(&v).ok())
                .unwrap_or_else(|| source_event_id.into_iter().collect());
            Ok(PreferenceRow {
                source_ids,
                settings,
                proposal,
                settings_state,
                settings_at: r.get(8)?,
                id: r.get(0)?,
                kind: r.get(1)?,
                content: r.get(2)?,
                her_text: r.get::<_, String>(11)?,
                active: r.get::<_, i64>(3)? != 0,
                created_at: r.get(4)?,
                source_event_id: r.get(5)?,
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn list_active_preferences(&self, limit: usize) -> Vec<ActivePreferenceSummary> {
        let sql = format!(
            "SELECT id, content, created_at FROM preferences WHERE {CURRENT_REQUIREMENT} \
             ORDER BY id DESC LIMIT ?"
        );
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return Vec::new();
        };
        let mut rows: Vec<ActivePreferenceSummary> = stmt
            .query_map([limit as i64], |r| {
                Ok(ActivePreferenceSummary {
                    id: r.get(0)?,
                    content: r.get(1)?,
                    created_at: r.get(2)?,
                })
            })
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect();
        rows.reverse();
        rows
    }

    pub fn update_preference_her_text(&self, pref_id: i64, her_text: &str) -> bool {
        let changed = self
            .conn
            .lock()
            .execute(
                "UPDATE preferences SET her_text=?1 WHERE id=?2 AND active=1",
                params![her_text.trim(), pref_id],
            )
            .is_ok_and(|n| n == 1);
        if changed {
            self.notify_changed();
        }
        changed
    }

    pub fn has_preference_for_events(&self, event_ids: &[i64]) -> bool {
        if event_ids.is_empty() {
            return false;
        }
        let marks = vec!["?"; event_ids.len()].join(",");
        let sql = format!("SELECT 1 FROM preferences WHERE source_event_id IN ({marks}) LIMIT 1");
        self.conn
            .lock()
            .query_row(&sql, rusqlite::params_from_iter(event_ids.iter()), |_| Ok(()))
            .is_ok()
    }

    pub fn is_valid_active_preference(&self, pref_id: i64) -> bool {
        let sql =
            format!("SELECT 1 FROM preferences WHERE id=?1 AND ({CURRENT_REQUIREMENT}) LIMIT 1");
        self.conn
            .lock()
            .query_row(&sql, [pref_id], |_| Ok(()))
            .is_ok()
    }

    pub fn retry_requirement(&self, id: i64) -> bool {
        let changed = self.conn.lock().execute(
            "UPDATE preferences SET settings_state=0,proposal_json=NULL WHERE id=? AND settings_state IN (2,3) AND active=1",
            [id],
        );
        if !matches!(changed, Ok(1)) {
            return false;
        }
        self.notify_changed();
        self.request_settings();
        true
    }

    pub fn update_preference(&self, id: i64, new_content: &str) -> bool {
        self.save_requirement(new_content, None, None, Some(id), None)
    }

    pub fn deactivate_preference(&self, id: i64) -> bool {
        let updated = {
            let guard = self.conn.lock();
            guard
                .execute(
                    "UPDATE preferences SET active=0 WHERE id=? AND active=1",
                    [id],
                )
                .unwrap_or(0)
        };
        if updated > 0 {
            self.prune_evidence_id_from_user_understanding(&format!("P{id}"));
            self.notify_changed();
            true
        } else {
            false
        }
    }

    pub fn list_user_understanding(&self, statuses: Option<&[&str]>) -> Vec<UserUnderstandingRow> {
        let guard = self.conn.lock();
        if let Some(st) = statuses.filter(|s| !s.is_empty()) {
            let marks = vec!["?"; st.len()].join(",");
            let sql = format!(
                "SELECT id, facet, content, status, evidence_ids, seen_count, locked, created_stage, created_at, updated_at \
                 FROM user_understanding WHERE status IN ({marks}) ORDER BY id ASC"
            );
            let params_vec: Vec<&dyn rusqlite::ToSql> =
                st.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let Ok(mut stmt) = guard.prepare(&sql) else {
                return Vec::new();
            };
            return stmt
                .query_map(params_vec.as_slice(), user_understanding_from_row)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .collect();
        }
        let Ok(mut stmt) = guard.prepare(
            "SELECT id, facet, content, status, evidence_ids, seen_count, locked, created_stage, created_at, updated_at \
             FROM user_understanding ORDER BY id ASC",
        ) else {
            return Vec::new();
        };
        stmt.query_map([], user_understanding_from_row)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect()
    }

    pub fn get_user_understanding(&self, id: i64) -> Option<UserUnderstandingRow> {
        let guard = self.conn.lock();
        guard
            .query_row(
                "SELECT id, facet, content, status, evidence_ids, seen_count, locked, created_stage, created_at, updated_at \
                 FROM user_understanding WHERE id=?",
                [id],
                user_understanding_from_row,
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn add_user_understanding(&self, entry: &NewUserUnderstanding<'_>) -> anyhow::Result<i64> {
        let ev_json =
            serde_json::to_string(entry.evidence_ids).unwrap_or_else(|_| "[]".to_string());
        let locked_i = if entry.locked { 1i64 } else { 0i64 };
        let seen = entry.seen_count.max(1);
        let stage_i = entry.created_stage as i64;
        self.execute(
            "INSERT INTO user_understanding(facet, content, status, evidence_ids, seen_count, locked, created_stage, created_at, updated_at) \
             VALUES(?,?,?,?,?,?,?,?,?)",
            &[
                &entry.facet,
                &entry.content,
                &entry.status,
                &ev_json,
                &seen,
                &locked_i,
                &stage_i,
                &entry.now,
                &entry.now,
            ],
        )
    }

    pub fn update_user_understanding(
        &self,
        patch: &UserUnderstandingPatch<'_>,
    ) -> anyhow::Result<bool> {
        let updated = {
            let guard = self.conn.lock();
            let current: Option<UserUnderstandingRow> = guard
                .query_row(
                    "SELECT id, facet, content, status, evidence_ids, seen_count, locked, created_stage, created_at, updated_at \
                     FROM user_understanding WHERE id=?",
                    [patch.id],
                    user_understanding_from_row,
                )
                .optional()?;
            let Some(cur) = current else {
                return Ok(false);
            };
            if cur.locked {
                return Ok(false);
            }
            let new_facet = patch.facet.unwrap_or(&cur.facet);
            let new_content = patch.content.unwrap_or(&cur.content);
            let new_status = patch.status.unwrap_or(&cur.status);
            let new_eids = patch.evidence_ids.unwrap_or(&cur.evidence_ids);
            let new_ev_json =
                serde_json::to_string(new_eids).unwrap_or_else(|_| "[]".to_string());
            let new_seen = patch.seen_count.unwrap_or(cur.seen_count).max(1);
            guard.execute(
                "UPDATE user_understanding \
                 SET facet=?, content=?, status=?, evidence_ids=?, seen_count=?, updated_at=? \
                 WHERE id=? AND locked=0",
                params![
                    new_facet,
                    new_content,
                    new_status,
                    new_ev_json,
                    new_seen,
                    patch.now,
                    patch.id
                ],
            )?
        };
        if updated > 0 {
            self.notify_changed();
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Applies one typed profile mutation (`Add`, `Update`, or `Retire`) on `user_understanding`.
    pub fn apply_profile_op(&self, op: ProfileOp<'_>) -> anyhow::Result<Option<i64>> {
        match op {
            ProfileOp::Add(entry) => self.add_user_understanding(&entry).map(Some),
            ProfileOp::Update(patch) => {
                let id = patch.id;
                let ok = self.update_user_understanding(&patch)?;
                Ok(ok.then_some(id))
            }
            ProfileOp::Retire { id, now } => {
                let ok = self.update_user_understanding(&UserUnderstandingPatch {
                    id,
                    facet: None,
                    content: None,
                    status: Some("retired"),
                    evidence_ids: None,
                    seen_count: None,
                    now,
                })?;
                Ok(ok.then_some(id))
            }
        }
    }

    pub fn retire_stale_tentative_understanding(&self, now: f64, older_than: f64) -> usize {
        let changed = self
            .conn
            .lock()
            .execute(
                "UPDATE user_understanding SET status='retired', updated_at=?1 \
                 WHERE status='tentative' AND locked=0 AND seen_count <= 1 AND updated_at < ?2",
                params![now, older_than],
            )
            .unwrap_or(0);
        if changed > 0 {
            self.notify_changed();
        }
        changed
    }

    /// Merging portrait items must write kept and retired items together. If the user locks or edits any item during inference, preserve the whole group.
    pub fn merge_understanding(
        &self,
        keep: &UserUnderstandingRow,
        drop_row: &UserUnderstandingRow,
        merged: &UserUnderstandingRow,
    ) -> anyhow::Result<bool> {
        if keep.id == drop_row.id || keep.id != merged.id {
            return Ok(false);
        }
        let evidence = serde_json::to_string(&merged.evidence_ids)?;
        #[derive(Debug)]
        struct MergeConflict;
        impl std::fmt::Display for MergeConflict {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("understanding merge conflict")
            }
        }
        impl std::error::Error for MergeConflict {}

        match self.in_transaction(|tx_db| {
            let written = tx_db.with_conn(|conn| {
                conn.execute(
                    "UPDATE user_understanding SET facet=?,content=?,status=?,evidence_ids=?,seen_count=?,updated_at=?
                    WHERE id=? AND locked=0 AND status!='retired' AND updated_at=?",
                    params![
                        merged.facet,
                        merged.content,
                        merged.status,
                        evidence,
                        merged.seen_count,
                        merged.updated_at,
                        keep.id,
                        keep.updated_at
                    ],
                )
            })?;
            if written != 1 {
                return Err(anyhow::Error::new(MergeConflict));
            }
            let retired = tx_db.with_conn(|conn| {
                conn.execute(
                    "UPDATE user_understanding SET status='retired',updated_at=?
                    WHERE id=? AND locked=0 AND status!='retired' AND updated_at=?",
                    params![merged.updated_at, drop_row.id, drop_row.updated_at],
                )
            })?;
            if retired != 1 {
                return Err(anyhow::Error::new(MergeConflict));
            }
            tx_db.notify_changed();
            Ok(true)
        }) {
            Ok(ok) => Ok(ok),
            Err(err) if err.is::<MergeConflict>() => Ok(false),
            Err(err) => Err(err),
        }
    }

    /// Removes a deleted/deactivated evidence ID (e.g. `M12` or `P5`) from non-locked
    /// `user_understanding` rows so stale evidence cannot falsely promote rows to `confirmed`.
    pub fn prune_evidence_id_from_user_understanding(&self, target_eid: &str) {
        let target = target_eid.trim().to_ascii_uppercase();
        if target.is_empty() {
            return;
        }
        let guard = self.conn.lock();
        let rows: Vec<(i64, Vec<String>, i64)> = {
            let Ok(mut stmt) = guard.prepare(
                "SELECT id, evidence_ids, seen_count FROM user_understanding WHERE locked=0",
            ) else {
                return;
            };
            stmt.query_map([], |r| {
                let ev_str: String = r.get(1)?;
                let eids: Vec<String> = serde_json::from_str(&ev_str).unwrap_or_default();
                Ok((r.get::<_, i64>(0)?, eids, r.get::<_, i64>(2)?))
            })
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect()
        };
        for (id, eids, seen_count) in rows {
            let filtered: Vec<String> = eids
                .iter()
                .filter(|raw| {
                    let s = raw.trim();
                    let Some(pfx) = s.chars().next() else {
                        return false;
                    };
                    let Ok(num) = s[pfx.len_utf8()..].trim().parse::<i64>() else {
                        return false;
                    };
                    let canon = format!("{}{}", pfx.to_ascii_uppercase(), num);
                    canon != target
                })
                .cloned()
                .collect();
            if filtered.len() != eids.len() {
                let ev_json =
                    serde_json::to_string(&filtered).unwrap_or_else(|_| "[]".to_string());
                let next_seen = seen_count.min(filtered.len().max(1) as i64).max(1);
                let _ = guard.execute(
                    "UPDATE user_understanding SET evidence_ids=?, seen_count=? WHERE id=? AND locked=0",
                    params![ev_json, next_seen, id],
                );
            }
        }
    }

    pub fn list_self_narrative(&self, query: &NarrativeWindowQuery) -> Vec<SelfNarrativeRow> {
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(
            "SELECT at, text FROM narrative \
             WHERE COALESCE(thought_id, 0) NOT IN \
               (SELECT id FROM thoughts WHERE at BETWEEN ? AND ? ORDER BY at DESC, id DESC LIMIT ?) \
               AND at BETWEEN ? AND ? ORDER BY at DESC, id DESC LIMIT ?",
        ) else {
            return Vec::new();
        };
        let mut rows: Vec<SelfNarrativeRow> = stmt
            .query_map(
                params![
                    query.thought_from,
                    query.now,
                    query.thought_limit as i64,
                    query.narrative_from,
                    query.now,
                    query.narrative_limit as i64
                ],
                |r| {
                    Ok(SelfNarrativeRow {
                        at: r.get(0)?,
                        text: r.get(1)?,
                    })
                },
            )
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect();
        rows.reverse();
        rows
    }

    pub fn add_self_narrative(
        &self,
        at: f64,
        text: &str,
        thought_id: Option<i64>,
    ) -> anyhow::Result<i64> {
        self.execute(
            "INSERT INTO narrative(at, text, thought_id) VALUES(?, ?, ?)",
            &[&at, &text, &thought_id],
        )
    }

    /// Deduplicated milestone insert into `narrative` (replaces raw SQL in `reflection.rs:687-701`).
    pub fn insert_narrative_if_new(&self, at: f64, text: &str) -> bool {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return false;
        }
        let inserted = {
            let guard = self.conn.lock();
            let exists = guard
                .query_row("SELECT 1 FROM narrative WHERE text=? LIMIT 1", [trimmed], |r| {
                    r.get::<_, i64>(0)
                })
                .is_ok();
            if exists {
                false
            } else {
                guard
                    .execute(
                        "INSERT INTO narrative(at, text, thought_id) VALUES(?, ?, 0)",
                        params![at, trimmed],
                    )
                    .is_ok()
            }
        };
        if inserted {
            self.notify_changed();
        }
        inserted
    }

    pub fn record_life_activity(&self, key: &str, payload: &Value) -> anyhow::Result<()> {
        anyhow::ensure!(!key.trim().is_empty(), "life activity key must not be empty");
        self.set_kv(key, payload);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_repo_ops_preferences_and_narrative_roundtrip() {
        let db = Database::open(":memory:").unwrap();
        let now = 1_770_000_000.0;

        let id = db
            .apply_profile_op(ProfileOp::Add(NewUserUnderstanding {
                facet: "routine",
                content: "wakes up early",
                status: "tentative",
                evidence_ids: &["E1".into()],
                seen_count: 1,
                locked: false,
                created_stage: 1,
                now,
            }))
            .unwrap()
            .unwrap();
        assert_eq!(db.list_user_understanding(Some(&["tentative"])).len(), 1);

        let updated = db
            .apply_profile_op(ProfileOp::Update(UserUnderstandingPatch {
                id,
                facet: None,
                content: Some("wakes up at 7am"),
                status: Some("confirmed"),
                evidence_ids: Some(&["E1".into(), "E2".into()]),
                seen_count: Some(2),
                now: now + 10.0,
            }))
            .unwrap();
        assert_eq!(updated, Some(id));
        assert_eq!(
            db.get_user_understanding(id).unwrap().content,
            "wakes up at 7am"
        );

        let retired = db
            .apply_profile_op(ProfileOp::Retire {
                id,
                now: now + 20.0,
            })
            .unwrap();
        assert_eq!(retired, Some(id));
        assert_eq!(db.get_user_understanding(id).unwrap().status, "retired");

        assert!(db.add_preference("speak softly at night", None, Some(now), None));
        let prefs = db.list_active_preferences(10);
        assert_eq!(prefs.len(), 1);
        assert!(db.update_preference_her_text(prefs[0].id, "gentle voice at night"));
        assert!(db.is_valid_active_preference(prefs[0].id));

        db.add_self_narrative(now, "enjoyed watching the rain", None)
            .unwrap();
        let narr = db.list_self_narrative(&NarrativeWindowQuery {
            thought_from: now - 3600.0,
            now: now + 60.0,
            thought_limit: 64,
            narrative_from: now - 3600.0,
            narrative_limit: 24,
        });
        assert_eq!(narr.len(), 1);
        assert_eq!(narr[0].text, "enjoyed watching the rain");

        db.record_life_activity("life:tea", &json!({"topic": "green tea"}))
            .unwrap();
        assert_eq!(db.get_kv("life:tea"), Some(json!({"topic": "green tea"})));

        assert!(db.insert_narrative_if_new(now + 5.0, "first milestone"));
        assert!(!db.insert_narrative_if_new(now + 6.0, "first milestone"));
        assert!(!db.insert_narrative_if_new(now + 7.0, "   "));
    }
}
