//! Typed events, thoughts, unsaid, presence, and timeline repository methods on `Database`.

use super::{now_secs, Database, DELIVERED_WORDS, OWNER_WORDS};
use crate::core_types::provenance::{
    AddonInteraction, DeliveredSelfReply, TrustLevel, VerifiedOwnerUtterance,
};
use rusqlite::{params, OptionalExtension, Row};
use serde_json::{json, Map, Value};
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct VerbatimWindow {
    pub anchor_event_id: i64,
    pub events: Vec<EventRow>,
}

pub fn expand_event_window(db: &Database, event_ids: &[i64], radius: usize) -> Vec<VerbatimWindow> {
    db.expand_event_window(event_ids, radius)
}

#[derive(Debug, Clone)]
pub struct NewThought<'a> {
    pub trigger: &'a str,
    pub event_id: Option<i64>,
    pub speak: bool,
    pub strategy: &'a str,
    pub reply: &'a str,
    pub thought: &'a Value,
    pub at: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct EventRow {
    pub id: i64,
    pub at: f64,
    pub kind: String,
    pub speaker: String,
    pub text: String,
    pub meta: Value,
}

impl EventRow {
    pub(crate) fn reliable(&self) -> bool {
        ["unsure", "misheard", "disputed"].iter().all(|key| {
            let value = &self.meta[*key];
            value.is_null() || value == false || value.as_i64() == Some(0)
        })
    }

    pub(crate) fn voice_input(&self) -> bool {
        match self.meta["input_type"].as_str() {
            Some(kind) => kind == "voice",
            None => self.meta["channel"] == "voice",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ThoughtRow {
    pub id: i64,
    pub at: f64,
    pub trigger: String,
    pub event_id: Option<i64>,
    pub speak: i64,
    pub strategy: String,
    pub reply: String,
    pub interpretation: String,
    pub inner_thought: String,
    pub next_seed: String,
    pub raw: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ThoughtSummaryRow {
    pub id: i64,
    pub at: f64,
    pub interpretation: String,
    pub inner_thought: String,
    pub next_seed: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UnsaidRow {
    pub id: i64,
    pub at: f64,
    pub reason: String,
    pub text: String,
    pub about: String,
}

/// Typed table selector for `Database::event_source_of` (prevents arbitrary SQL table names).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventSourceTable {
    Memories,
    Preferences,
    Threads,
}

/// Typed query parameters for matching a prior desktop perception event.
#[derive(Debug, Clone, Copy)]
pub struct DesktopPerceptionMatch<'a> {
    pub since: f64,
    pub until: f64,
    pub before_id: i64,
    pub modality: &'a str,
    pub app: &'a str,
    pub title: &'a str,
}

/// Typed query parameters for listing media-linked perception rows in a window.
#[derive(Debug, Clone, Copy)]
pub struct MediaPerceptionQuery {
    pub media_at: f64,
    pub now: f64,
    pub media_id: i64,
    pub reads_text: bool,
    pub hears_computer: bool,
}

/// Typed delivery-state update for an existing `output`/`self` event row.
#[derive(Debug, Clone, Copy)]
pub struct EventDeliveryUpdate<'a> {
    pub id: i64,
    pub kind: &'a str,
    pub text: Option<&'a str>,
    pub played_status: &'a str,
    pub audio_status: &'a str,
    pub text_delivered: bool,
}

/// Typed insert parameters for idempotent `held_back` interruption logging.
#[derive(Debug, Clone)]
pub struct HeldBackInsert<'a> {
    pub now: f64,
    pub text: &'a str,
    pub meta_json: &'a str,
    pub window_since: f64,
    pub turn_id: i64,
    pub channel: &'a str,
    pub session: &'a str,
    pub run_started: f64,
}

pub(super) fn event_from_row(row: &Row<'_>) -> rusqlite::Result<EventRow> {
    let meta_str: String = row.get(5)?;
    let meta: Value = serde_json::from_str(&meta_str).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(5, rusqlite::types::Type::Text, Box::new(e))
    })?;
    Ok(EventRow {
        id: row.get(0)?,
        at: row.get(1)?,
        kind: row.get(2)?,
        speaker: row.get(3)?,
        text: row.get(4)?,
        meta,
    })
}

impl Database {
    pub fn add_unsaid(&self, reason: &str, text: &str, about: &str) {
        let about_clipped: String = about.chars().take(1200).collect();
        let guard = self.conn.lock();
        let _ = guard.execute(
            "INSERT INTO unsaid(at, reason, text, about) VALUES(?,?,?,?)",
            params![now_secs(), reason, text, about_clipped],
        );
    }

    pub fn recent_unsaid(&self, limit: usize) -> Vec<UnsaidRow> {
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard
            .prepare("SELECT id, at, reason, text, about FROM unsaid ORDER BY id DESC LIMIT ?")
        else {
            return Vec::new();
        };
        stmt.query_map([limit as i64], |r| {
            Ok(UnsaidRow {
                id: r.get(0)?,
                at: r.get(1)?,
                reason: r.get(2)?,
                text: r.get(3)?,
                about: r.get(4)?,
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    /// Compile-time sealed write boundary for verified owner utterances (Desktop or paired/voiceprint Mobile).
    /// Third-party `AddonInteraction` and external senses are compile-time impossible to pass here.
    pub fn record_owner_utterance(
        &self,
        utterance: &VerifiedOwnerUtterance,
    ) -> anyhow::Result<(i64, bool)> {
        let meta = utterance.to_event_meta();
        let msg_id = utterance.msg_id().unwrap_or("");
        self.add_message_once(msg_id, utterance.text(), utterance.at(), meta)
    }

    /// Compile-time sealed write boundary for her actually delivered reply text (post-barge-in truncation).
    pub fn record_delivered_reply(&self, reply: &DeliveredSelfReply) -> anyhow::Result<i64> {
        let meta = reply.to_event_meta();
        self.add_event("self", reply.delivered_text(), "self", Some(reply.at()), meta)
    }

    fn normalize_addon_meta(
        interaction: &AddonInteraction,
        mut meta: Map<String, Value>,
    ) -> Map<String, Value> {
        meta.insert("addon_interaction".into(), json!(true));
        meta.insert("addon_id".into(), json!(interaction.addon_id()));
        let trust_str = match interaction.trust() {
            TrustLevel::AppFact => "app_fact",
            TrustLevel::OwnerDirect | TrustLevel::UntrustedExternal => "untrusted_external",
        };
        meta.insert("trust".into(), json!(trust_str));
        if !interaction.session().is_empty() && !meta.contains_key("session") {
            meta.insert("session".into(), json!(interaction.session()));
        }
        meta
    }

    /// Hard-isolated write boundary for third-party addon interactions.
    /// Always persists `kind = 'addon_turn'` and `speaker = interaction.addon_id()` (NEVER
    /// `kind = 'user', speaker = 'master'`) with `meta.addon_interaction = true`.
    pub fn record_addon_interaction(
        &self,
        interaction: &AddonInteraction,
        at: f64,
        meta: Map<String, Value>,
    ) -> anyhow::Result<i64> {
        anyhow::ensure!(at.is_finite(), "addon interaction timestamp must be finite");
        let meta = Self::normalize_addon_meta(interaction, meta);
        self.add_event(
            "addon_turn",
            interaction.text(),
            interaction.addon_id(),
            Some(at),
            meta,
        )
    }

    /// Idempotent message-ID deduplicated write boundary for third-party addon interactions.
    /// Mirrors `add_message_once` retry semantics while keeping `kind = 'addon_turn'` and
    /// `speaker = interaction.addon_id()` strictly isolated from verified owner utterances.
    pub fn record_addon_interaction_once(
        &self,
        msg_id: &str,
        interaction: &AddonInteraction,
        at: f64,
        meta: Map<String, Value>,
    ) -> anyhow::Result<(i64, bool)> {
        anyhow::ensure!(at.is_finite(), "addon interaction timestamp must be finite");
        if msg_id.is_empty() {
            return self
                .record_addon_interaction(interaction, at, meta)
                .map(|eid| (eid, true));
        }
        let mut meta = Self::normalize_addon_meta(interaction, meta);
        meta.insert("msg_id".into(), json!(msg_id));
        let encoded = serde_json::to_string(&meta)?;
        let speaker = interaction.addon_id();
        let text = interaction.text();
        self.in_transaction(|tx_db| {
            let old = tx_db.with_conn(|conn| {
                conn.query_row(
                    "SELECT id,text,json_extract(meta,'$.input_type'),json_extract(meta,'$.content_id') FROM events
                     WHERE kind='addon_turn' AND speaker=?1 AND json_valid(meta)
                     AND json_extract(meta,'$.msg_id')=?2
                     AND json_extract(meta,'$.channel') IS json_extract(?3,'$.channel')
                     AND json_extract(meta,'$.session') IS json_extract(?3,'$.session') LIMIT 1",
                    params![speaker, msg_id, encoded],
                    |r| {
                        Ok((
                            r.get::<_, i64>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, Option<String>>(2)?,
                            r.get::<_, Option<String>>(3)?,
                        ))
                    },
                )
                .optional()
            })?;
            if let Some((eid, previous, kind, content)) = old {
                anyhow::ensure!(
                    previous == text
                        && kind.as_deref() == meta.get("input_type").and_then(Value::as_str)
                        && content
                            .as_deref()
                            .is_none_or(|old| Some(old) == meta.get("content_id").and_then(Value::as_str)),
                    "addon message ID reused with different content"
                );
                return Ok((eid, false));
            }
            let eid = tx_db.with_conn(|conn| -> rusqlite::Result<i64> {
                conn.execute(
                    "INSERT INTO events(at,kind,speaker,text,meta) VALUES(?1,'addon_turn',?2,?3,?4)",
                    params![at, speaker, text, encoded],
                )?;
                Ok(conn.last_insert_rowid())
            })?;
            tx_db.notify_changed();
            Ok((eid, true))
        })
    }

    pub fn add_event(
        &self,
        kind: &str,
        text: &str,
        speaker: &str,
        at: Option<f64>,
        meta: Map<String, Value>,
    ) -> anyhow::Result<i64> {
        let stamp = at.unwrap_or_else(now_secs);
        let meta_str = serde_json::to_string(&Value::Object(meta))?;
        self.execute(
            "INSERT INTO events(at, kind, speaker, text, meta) VALUES(?,?,?,?,?)",
            &[&stamp, &kind, &speaker, &text, &meta_str],
        )
    }

    /// A single message may retry after disconnect or generation failure. Character DB, source, session, and message ID uniquely identify the event.
    pub fn add_message_once(
        &self,
        id: &str,
        text: &str,
        at: f64,
        mut meta: Map<String, Value>,
    ) -> anyhow::Result<(i64, bool)> {
        if id.is_empty() {
            return self
                .add_event("user", text, "master", Some(at), meta)
                .map(|eid| (eid, true));
        }
        meta.insert("msg_id".into(), json!(id));
        let encoded = serde_json::to_string(&meta)?;
        self.in_transaction(|tx_db| {
            let old = tx_db.with_conn(|conn| {
                conn.query_row(
                    "SELECT id,text,json_extract(meta,'$.input_type'),json_extract(meta,'$.content_id') FROM events
                     WHERE kind='user' AND json_valid(meta) AND json_extract(meta,'$.msg_id')=?1
                     AND json_extract(meta,'$.channel')=json_extract(?2,'$.channel')
                     AND json_extract(meta,'$.session') IS json_extract(?2,'$.session') LIMIT 1",
                    params![id, encoded],
                    |r| {
                        Ok((
                            r.get::<_, i64>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, Option<String>>(2)?,
                            r.get::<_, Option<String>>(3)?,
                        ))
                    },
                )
                .optional()
            })?;
            if let Some((eid, previous, kind, content)) = old {
                anyhow::ensure!(
                    previous == text
                        && kind.as_deref() == meta["input_type"].as_str()
                        && content
                            .as_deref()
                            .is_none_or(|old| Some(old) == meta["content_id"].as_str()),
                    "message ID reused with different content"
                );
                return Ok((eid, false));
            }
            let eid = tx_db.with_conn(|conn| -> rusqlite::Result<i64> {
                conn.execute(
                    "INSERT INTO events(at,kind,speaker,text,meta) VALUES(?,'user','master',?,?)",
                    params![at, text, encoded],
                )?;
                Ok(conn.last_insert_rowid())
            })?;
            tx_db.notify_changed();
            Ok((eid, true))
        })
    }

    pub fn message_reply(&self, event_id: i64) -> anyhow::Result<Option<String>> {
        Ok(self
            .conn
            .lock()
            .query_row(
                "SELECT outcome FROM message_replies WHERE event_id=?",
                [event_id],
                |row| row.get(0),
            )
            .optional()?)
    }

    pub fn complete_message(&self, event_id: i64, outcome: &str) -> anyhow::Result<()> {
        self.conn.lock().execute(
            "INSERT INTO message_replies(event_id,outcome) VALUES(?,?)",
            params![event_id, outcome],
        )?;
        Ok(())
    }

    /// Updates the most recent matching `master` user event's transcript when an off-hot-path
    /// high-accuracy ASR pass produces a refined transcript, preserving `asr_refined_from` in
    /// `meta` without inserting a duplicate turn.
    pub fn repair_recent_user_event_text(
        &self,
        draft_text: &str,
        refined_text: &str,
    ) -> anyhow::Result<Option<i64>> {
        let draft = draft_text.trim();
        let refined = refined_text.trim();
        if draft.is_empty() || refined.is_empty() || draft == refined {
            return Ok(None);
        }
        let conn = self.conn.lock();
        let row = conn
            .query_row(
                "SELECT id, text, meta FROM events
                 WHERE kind='user' AND speaker='master'
                 ORDER BY id DESC LIMIT 1",
                [],
                |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                    ))
                },
            )
            .optional()?;
        let Some((eid, current_text, meta_raw)) = row else {
            return Ok(None);
        };
        if current_text.trim() != draft {
            return Ok(None);
        }
        let mut meta_obj =
            serde_json::from_str::<Map<String, Value>>(&meta_raw).unwrap_or_default();
        meta_obj.insert("asr_refined_from".into(), json!(draft));
        let meta_encoded = serde_json::to_string(&Value::Object(meta_obj))?;
        conn.execute(
            "UPDATE events SET text=?1, meta=?2 WHERE id=?3",
            params![refined, meta_encoded, eid],
        )?;
        drop(conn);
        self.notify_changed();
        Ok(Some(eid))
    }

    pub fn earliest_event_timestamp(&self) -> Option<f64> {
        let guard = self.conn.lock();
        guard
            .query_row("SELECT MIN(at) FROM events", [], |r| {
                r.get::<_, Option<f64>>(0)
            })
            .ok()
            .flatten()
    }

    pub fn events_in_window(
        &self,
        kinds: &[&str],
        from_at: f64,
        to_at: f64,
        limit: usize,
    ) -> Vec<EventRow> {
        if kinds.is_empty() || limit == 0 {
            return Vec::new();
        }
        let marks = vec!["?"; kinds.len()].join(",");
        let sql = format!(
            "SELECT id, at, kind, speaker, text, meta FROM events \
             WHERE at BETWEEN ? AND ? AND kind IN ({marks}) \
             ORDER BY at DESC, id DESC LIMIT ?"
        );
        let cap = limit as i64;
        let mut param_refs: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(kinds.len() + 3);
        param_refs.push(&from_at);
        param_refs.push(&to_at);
        for k in kinds {
            param_refs.push(k);
        }
        param_refs.push(&cap);
        let conn = self.conn.lock();
        let Ok(mut stmt) = conn.prepare(&sql) else {
            return Vec::new();
        };
        let mut rows: Vec<EventRow> = stmt
            .query_map(param_refs.as_slice(), event_from_row)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect();
        rows.reverse();
        rows
    }

    pub fn last_event_by_kinds(&self, kinds: &[&str], up_to_at: f64) -> Option<EventRow> {
        if kinds.is_empty() {
            return None;
        }
        let marks = vec!["?"; kinds.len()].join(",");
        let sql = format!(
            "SELECT id, at, kind, speaker, text, meta FROM events \
             WHERE at <= ? AND kind IN ({marks}) ORDER BY at DESC, id DESC LIMIT 1"
        );
        let mut param_refs: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(kinds.len() + 1);
        param_refs.push(&up_to_at);
        for k in kinds {
            param_refs.push(k);
        }
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(&sql).ok()?;
        let row = stmt
            .query_row(param_refs.as_slice(), event_from_row)
            .optional()
            .ok()
            .flatten();
        row
    }

    pub fn scene_events(&self, kinds: &[&str], since: f64, now: f64, limit: usize) -> Vec<EventRow> {
        if kinds.is_empty() {
            return Vec::new();
        }
        let marks = vec!["?"; kinds.len()].join(",");
        let sql = format!(
            "SELECT id,at,kind,speaker,text,meta FROM events
            WHERE at BETWEEN ? AND ? AND kind IN ({marks})
            AND (kind!='user' OR speaker='master')
            AND (kind!='self' OR coalesce(json_extract(meta,'$.played'),'text') IN ('full','text','done'))
            ORDER BY at DESC,id DESC LIMIT ?"
        );
        let cap = limit as i64;
        let mut params: Vec<&dyn rusqlite::ToSql> = vec![&since, &now];
        for k in kinds {
            params.push(k);
        }
        params.push(&cap);
        let conn = self.conn.lock();
        let Ok(mut stmt) = conn.prepare(&sql) else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map(params.as_slice(), event_from_row) else {
            return Vec::new();
        };
        let mut out = rows.flatten().collect::<Vec<_>>();
        out.reverse();
        out
    }

    pub fn events(
        &self,
        kinds: Option<&[&str]>,
        after_id: i64,
        since: f64,
        limit: usize,
        modality: Option<&str>,
    ) -> Vec<EventRow> {
        let mut where_clauses = vec!["id > ?".to_string(), "at >= ?".to_string()];
        let mut owned_strings: Vec<String> = Vec::new();
        if let Some(ks) = kinds {
            if !ks.is_empty() {
                let q = vec!["?"; ks.len()].join(",");
                where_clauses.push(format!("kind IN ({q})"));
                for k in ks {
                    owned_strings.push((*k).to_string());
                }
            }
        }
        if let Some(m) = modality {
            where_clauses.push("json_extract(meta, '$.modality')=?".to_string());
            owned_strings.push(m.to_string());
        }
        let sql = format!(
            "SELECT id, at, kind, speaker, text, meta FROM events WHERE {} ORDER BY id DESC LIMIT ?",
            where_clauses.join(" AND ")
        );
        let limit_i64 = limit as i64;
        let mut param_refs: Vec<&dyn rusqlite::ToSql> =
            Vec::with_capacity(3 + owned_strings.len());
        param_refs.push(&after_id);
        param_refs.push(&since);
        for s in &owned_strings {
            param_refs.push(s);
        }
        param_refs.push(&limit_i64);

        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return Vec::new();
        };
        let mut rows: Vec<EventRow> = stmt
            .query_map(param_refs.as_slice(), event_from_row)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect();
        rows.reverse();
        rows
    }

    pub fn profile_dialogue(&self, after: i64, now: f64, limit: usize) -> Vec<EventRow> {
        let sql = format!(
            "SELECT id,at,kind,speaker,text,meta FROM events WHERE id>? AND at<=?
            AND (({OWNER_WORDS}) OR ({DELIVERED_WORDS})) ORDER BY id LIMIT ?"
        );
        let conn = self.conn.lock();
        let Ok(mut stmt) = conn.prepare(&sql) else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map(params![after, now, limit as i64], event_from_row) else {
            return Vec::new();
        };
        rows.flatten().collect()
    }

    pub fn list_talk_events_after(&self, after_id: i64, up_to_at: f64) -> Vec<EventRow> {
        let sql = format!(
            "SELECT id, at, kind, speaker, text, meta FROM events \
             WHERE id > ?1 AND at <= ?2 AND (({OWNER_WORDS}) OR ({DELIVERED_WORDS})) \
             ORDER BY id ASC"
        );
        let conn = self.conn.lock();
        let Ok(mut stmt) = conn.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map(params![after_id, up_to_at], event_from_row)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect()
    }

    pub fn list_reflection_talk_events(&self, after_id: i64, up_to_at: f64) -> Vec<EventRow> {
        let sql = format!(
            "SELECT id, at, kind, speaker, text, meta FROM events \
             WHERE id > ?1 AND at <= ?2 \
             AND (({OWNER_WORDS}) OR ({DELIVERED_WORDS}) \
             OR (kind='perception' AND json_extract(meta,'$.modality') IN ('addon','vision','window','audio','media') \
                 AND coalesce(json_extract(meta,'$.perception_kind'),'')<>'ambient' \
                 AND (json_extract(meta,'$.modality')!='media' OR json_extract(meta,'$.attended')=1))) \
             ORDER BY id ASC"
        );
        let conn = self.conn.lock();
        let Ok(mut stmt) = conn.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map(params![after_id, up_to_at], event_from_row)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect()
    }

    pub fn verified_owner_event(&self, id: i64) -> Option<EventRow> {
        let sql =
            format!("SELECT id,at,kind,speaker,text,meta FROM events WHERE id=? AND {OWNER_WORDS}");
        self.conn.lock().query_row(&sql, [id], event_from_row).ok()
    }

    pub fn filter_verified_owner_event_ids(&self, ids: &[i64]) -> Vec<i64> {
        if ids.is_empty() {
            return Vec::new();
        }
        let encoded = json!(ids).to_string();
        let sql = format!(
            "SELECT id FROM events WHERE id IN (SELECT value FROM json_each(?)) AND {OWNER_WORDS}"
        );
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map([encoded], |r| r.get::<_, i64>(0))
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .collect()
    }

    pub fn quoted_events(&self, ids: &[i64]) -> Option<String> {
        if ids.is_empty() {
            return None;
        }
        let mut lines = Vec::new();
        for id in ids {
            let ev = self.verified_owner_event(*id)?;
            lines.push(ev.text);
        }
        Some(lines.join("\n"))
    }

    /// Pure SQLite transaction marking a voice transcript misheard and disabling derived rows.
    /// Cross-table domain cascades (daily slices & portrait recheck) run in Layer 3 (`listening`).
    pub(crate) fn mark_misheard_db_rows(&self, source: i64, correction: &EventRow) -> bool {
        let result = self.in_transaction(|tx_db| {
            if tx_db.verified_owner_event(correction.id).is_none() {
                return Ok(false);
            }
            let marked = tx_db.with_conn(|conn| {
                conn.execute(
                    "UPDATE events SET meta=json_set(meta,'$.misheard',?1)
                     WHERE id=?2 AND kind='user' AND speaker='master'
                     AND coalesce(json_extract(meta,'$.misheard'),0)=0",
                    params![correction.id, source],
                )
            })?;
            if marked != 1 {
                return Ok(false);
            }
            tx_db.with_conn(|conn| -> rusqlite::Result<()> {
                conn.execute(
                    "UPDATE threads SET status='closed',updated_at=?1 WHERE status='open' AND source_event_id=?2",
                    params![correction.at, source],
                )?;
                conn.execute(
                    "UPDATE memories SET valid_until=?1 WHERE source_event_id=?2
                     AND (valid_until IS NULL OR valid_until>?1)",
                    params![correction.at, source],
                )?;
                conn.execute(
                    "UPDATE preferences SET
                        active=CASE WHEN settings_json='{}' THEN 0 ELSE active END,
                        proposal_json=NULL, settings_state=CASE WHEN settings_state IN (0,3) THEN 1 ELSE settings_state END
                     WHERE active=1 AND (source_event_id=?1
                     OR EXISTS (SELECT 1 FROM json_each(CASE WHEN json_valid(source_ids) THEN source_ids ELSE '[]' END)
                                WHERE value=?1))",
                    [source],
                )?;
                Ok(())
            })?;
            tx_db.notify_changed();
            Ok(true)
        });
        matches!(result, Ok(true))
    }

    pub fn previous_dialogue_event_before(&self, before_id: i64) -> Option<EventRow> {
        let guard = self.conn.lock();
        guard
            .query_row(
                "SELECT id, at, kind, speaker, text, meta FROM events \
                 WHERE id < ?1 AND kind IN ('user','self') ORDER BY id DESC LIMIT 1",
                [before_id],
                event_from_row,
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn mark_self_events_disputed(
        &self,
        first_id: i64,
        last_id: i64,
        by_event_id: i64,
    ) -> usize {
        let changed = self
            .conn
            .lock()
            .execute(
                "UPDATE events SET meta=json_set(meta,'$.disputed',?1) \
                 WHERE id IN (?2,?3) AND kind='self' AND coalesce(json_extract(meta,'$.disputed'),0)=0",
                params![by_event_id, first_id, last_id],
            )
            .unwrap_or(0);
        if changed > 0 {
            self.notify_changed();
        }
        changed
    }

    pub fn update_event_turn_signals(&self, event_id: i64, signals_json: &str) -> bool {
        let sql = format!(
            "UPDATE events SET meta=json_set(meta,'$.turn_signals',json(?1)) \
             WHERE id=?2 AND {OWNER_WORDS}"
        );
        matches!(self.conn.lock().execute(&sql, params![signals_json, event_id]), Ok(1))
    }

    pub fn latest_intervention_signal(&self, from_at: f64, to_at: f64) -> Option<bool> {
        self.conn
            .lock()
            .query_row(
                "SELECT json_extract(meta,'$.turn_signals.intervention') FROM events \
                 WHERE kind='user' AND speaker='master' AND at BETWEEN ?1 AND ?2 \
                   AND json_type(meta,'$.turn_signals.intervention') IN ('true','false') \
                 ORDER BY id DESC LIMIT 1",
                params![from_at, to_at],
                |row| row.get::<_, bool>(0),
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn insert_held_back_once(&self, req: &HeldBackInsert<'_>) -> bool {
        let inserted = self
            .conn
            .lock()
            .execute(
                "INSERT INTO events(at,kind,speaker,text,meta)
                 SELECT ?1,'held_back','self',?2,?3
                 WHERE NOT EXISTS(SELECT 1 FROM events WHERE kind='held_back' AND at>=?4
                     AND json_extract(meta,'$.turn_id')=?5 AND json_extract(meta,'$.channel')=?6
                     AND json_extract(meta,'$.session')=?7
                     AND coalesce(json_extract(meta,'$.run_started'),0)=?8)",
                params![
                    req.now,
                    req.text,
                    req.meta_json,
                    req.window_since,
                    req.turn_id,
                    req.channel,
                    req.session,
                    req.run_started
                ],
            )
            .is_ok_and(|count| count == 1);
        if inserted {
            self.notify_changed();
        }
        inserted
    }

    pub fn list_game_perception_events(&self) -> anyhow::Result<Vec<(f64, String, Value)>> {
        let guard = self.conn.lock();
        let mut stmt = guard.prepare(
            "SELECT at, speaker, meta FROM events WHERE kind='perception' AND json_valid(meta)
            AND ((speaker='watcher' AND json_extract(meta,'$.modality')='game_session')
                OR json_extract(meta,'$.perception_kind')='game') ORDER BY at, id",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, f64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (at, speaker, raw) = row?;
            let meta: Value = serde_json::from_str(&raw)?;
            out.push((at, speaker, meta));
        }
        Ok(out)
    }

    /// Lossless drill-down over the append-only `events` ledger: returns exact verbatim surrounding
    /// dialogue turns (`radius` before and after each anchor event ID) without mutating or summarizing.
    pub fn expand_event_window(&self, event_ids: &[i64], radius: usize) -> Vec<VerbatimWindow> {
        let mut seen = HashSet::new();
        let mut windows = Vec::new();
        let rad = radius.min(32) as i64;
        for &anchor in event_ids {
            if anchor <= 0 || !seen.insert(anchor) {
                continue;
            }
            let events = self.with_conn(|conn| -> Vec<EventRow> {
                let mut before: Vec<EventRow> = {
                    let sql = format!(
                        "SELECT id, at, kind, speaker, text, meta FROM events \
                         WHERE id < ?1 AND (({OWNER_WORDS}) OR ({DELIVERED_WORDS})) \
                         ORDER BY id DESC LIMIT ?2"
                    );
                    let Ok(mut stmt) = conn.prepare(&sql) else {
                        return Vec::new();
                    };
                    stmt.query_map(params![anchor, rad], event_from_row)
                        .ok()
                        .into_iter()
                        .flatten()
                        .filter_map(Result::ok)
                        .collect()
                };
                before.reverse();
                let center: Option<EventRow> = conn
                    .query_row(
                        "SELECT id, at, kind, speaker, text, meta FROM events WHERE id=?1",
                        [anchor],
                        event_from_row,
                    )
                    .optional()
                    .ok()
                    .flatten()
                    .filter(|e| e.reliable());
                let Some(center_row) = center else {
                    return Vec::new();
                };
                let after: Vec<EventRow> = {
                    let sql = format!(
                        "SELECT id, at, kind, speaker, text, meta FROM events \
                         WHERE id > ?1 AND (({OWNER_WORDS}) OR ({DELIVERED_WORDS})) \
                         ORDER BY id ASC LIMIT ?2"
                    );
                    let Ok(mut stmt) = conn.prepare(&sql) else {
                        return Vec::new();
                    };
                    stmt.query_map(params![anchor, rad], event_from_row)
                        .ok()
                        .into_iter()
                        .flatten()
                        .filter_map(Result::ok)
                        .collect()
                };
                let mut combined = before;
                combined.push(center_row);
                combined.extend(after);
                combined
            });
            if !events.is_empty() {
                windows.push(VerbatimWindow {
                    anchor_event_id: anchor,
                    events,
                });
            }
        }
        windows
    }

    pub fn event(&self, event_id: i64) -> Option<EventRow> {
        let guard = self.conn.lock();
        guard
            .query_row(
                "SELECT id, at, kind, speaker, text, meta FROM events WHERE id=?",
                [event_id],
                event_from_row,
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn event_source_of(&self, table: EventSourceTable, row_id: i64) -> Option<i64> {
        let sql = match table {
            EventSourceTable::Memories => "SELECT source_event_id FROM memories WHERE id=?",
            EventSourceTable::Preferences => "SELECT source_event_id FROM preferences WHERE id=?",
            EventSourceTable::Threads => "SELECT source_event_id FROM threads WHERE id=?",
        };
        self.conn
            .lock()
            .query_row(sql, [row_id], |r| r.get::<_, Option<i64>>(0))
            .optional()
            .ok()
            .flatten()
            .flatten()
    }

    pub fn last_master_presence(&self, now: f64) -> (Option<f64>, bool) {
        self.conn
            .lock()
            .query_row(
                "SELECT at, COALESCE(json_extract(meta,'$.turn_signals.left'),0) \
                 FROM events WHERE kind='user' AND speaker='master' AND at<=? \
                 ORDER BY at DESC, id DESC LIMIT 1",
                [now],
                |r| Ok((Some(r.get::<_, f64>(0)?), r.get::<_, bool>(1)?)),
            )
            .unwrap_or((None, false))
    }

    pub fn desktop_event_before(
        &self,
        modality: &str,
        since: f64,
        now: f64,
        before_id: i64,
    ) -> Option<EventRow> {
        let id: i64 = self
            .conn
            .lock()
            .query_row(
                "SELECT id FROM events WHERE kind='perception' AND at BETWEEN ? AND ? AND id<? \
                 AND json_extract(meta,'$.modality')=? AND json_extract(meta,'$.surface')='desktop' \
                 AND json_extract(meta,'$.addon_id') IS NULL \
                 ORDER BY at DESC, id DESC LIMIT 1",
                params![since, now, before_id, modality],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()?;
        self.event(id)
    }

    pub fn latest_desktop_touch_at(&self, since: f64, now: f64) -> f64 {
        self.conn
            .lock()
            .query_row(
                "SELECT coalesce(max(CASE WHEN json_extract(meta,'$.user_activity')=1 THEN at \
                 ELSE json_extract(meta,'$.last_input_at') END), 0) \
                 FROM events WHERE kind='perception' AND at BETWEEN ? AND ? \
                 AND json_extract(meta,'$.surface')='desktop' AND json_extract(meta,'$.addon_id') IS NULL",
                params![since, now],
                |r| r.get::<_, f64>(0),
            )
            .unwrap_or(0.0)
            .min(now)
    }

    pub fn latest_master_channel(&self, now: f64) -> Option<(f64, Option<String>)> {
        self.conn
            .lock()
            .query_row(
                "SELECT at, json_extract(meta,'$.channel') FROM events \
                 WHERE kind='user' AND speaker='master' AND at<=? \
                 ORDER BY at DESC, id DESC LIMIT 1",
                [now],
                |r| Ok((r.get::<_, f64>(0)?, r.get::<_, Option<String>>(1)?)),
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn latest_master_event_at_channels(&self, now: f64, channels: &[&str]) -> Option<f64> {
        if channels.is_empty() {
            return None;
        }
        let marks = vec!["?"; channels.len()].join(",");
        let sql = format!(
            "SELECT max(at) FROM events WHERE kind='user' AND speaker='master' AND at<=? \
             AND coalesce(json_extract(meta, '$.channel'), 'text') IN ({marks})"
        );
        let mut param_refs: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(channels.len() + 1);
        param_refs.push(&now);
        for ch in channels {
            param_refs.push(ch);
        }
        let guard = self.conn.lock();
        let mut stmt = guard.prepare(&sql).ok()?;
        let ts = stmt
            .query_row(param_refs.as_slice(), |r| r.get::<_, Option<f64>>(0))
            .ok()
            .flatten();
        ts
    }

    pub fn has_matching_desktop_perception(&self, query: &DesktopPerceptionMatch<'_>) -> bool {
        self.conn
            .lock()
            .query_row(
                "SELECT 1 FROM events WHERE kind='perception' AND at BETWEEN ? AND ? AND id<? \
                 AND json_extract(meta,'$.modality')=? AND json_extract(meta,'$.surface')='desktop' \
                 AND coalesce(json_extract(meta,'$.app'),json_extract(meta,'$.process'))=? \
                 AND json_extract(meta,'$.title')=? AND coalesce(json_extract(meta,'$.attended'),1)=1 \
                 LIMIT 1",
                params![
                    query.since,
                    query.until,
                    query.before_id,
                    query.modality,
                    query.app,
                    query.title
                ],
                |_| Ok(()),
            )
            .optional()
            .ok()
            .flatten()
            .is_some()
    }

    pub fn has_event_since(&self, kinds: &[&str], after_at: f64) -> bool {
        if kinds.is_empty() {
            return false;
        }
        let marks = vec!["?"; kinds.len()].join(",");
        let sql = format!("SELECT 1 FROM events WHERE kind IN ({marks}) AND at>? LIMIT 1");
        let mut param_refs: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(kinds.len() + 1);
        for k in kinds {
            param_refs.push(k);
        }
        param_refs.push(&after_at);
        let guard = self.conn.lock();
        guard
            .prepare(&sql)
            .ok()
            .and_then(|mut s| {
                s.query_row(param_refs.as_slice(), |r| r.get::<_, i64>(0))
                    .optional()
                    .ok()
                    .flatten()
            })
            .is_some()
    }

    pub fn latest_own_perception(&self) -> Option<(f64, String)> {
        self.conn
            .lock()
            .query_row(
                "SELECT at, text FROM events WHERE kind='perception' \
                 AND json_extract(meta, '$.modality')='own' ORDER BY id DESC LIMIT 1",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn latest_self_event_at(&self) -> f64 {
        self.conn
            .lock()
            .query_row(
                "SELECT COALESCE(max(at), 0.0) FROM events WHERE kind='self'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0.0)
    }

    pub fn latest_vision_text_after(&self, after_at: f64) -> Option<String> {
        self.conn
            .lock()
            .query_row(
                "SELECT text FROM events WHERE kind='perception' \
                 AND json_extract(meta,'$.modality')='vision' AND at>? ORDER BY id DESC LIMIT 1",
                [after_at],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn latest_proactive_basis_perception(
        &self,
        before_id: i64,
        from_at: f64,
        to_at: f64,
    ) -> Option<EventRow> {
        self.conn
            .lock()
            .query_row(
                "SELECT id, at, kind, speaker, text, meta FROM events \
                 WHERE kind='perception' AND id<? AND at BETWEEN ? AND ? \
                 AND coalesce(json_extract(meta, '$.modality'), '')<>'voice' \
                 AND coalesce(json_extract(meta, '$.perception_kind'), '') NOT IN ('action_result','ambient') \
                 ORDER BY id DESC LIMIT 1",
                params![before_id, from_at, to_at],
                event_from_row,
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn list_media_linked_perceptions(
        &self,
        query: &MediaPerceptionQuery,
    ) -> Vec<(i64, String, String)> {
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(
            "SELECT id, text, json_extract(meta,'$.modality') FROM events
             WHERE kind='perception' AND at BETWEEN ? AND ? AND json_extract(meta,'$.media_id')=?
               AND json_extract(meta,'$.surface')='desktop' AND json_extract(meta,'$.addon_id') IS NULL
               AND ((json_extract(meta,'$.modality')='vision' AND json_extract(meta,'$.perception_kind')='screen'
                     AND (? OR coalesce(json_extract(meta,'$.used_ocr'),0)=0))
                 OR (? AND json_extract(meta,'$.modality')='audio' AND json_extract(meta,'$.perception_kind')='computer_voice'))
             ORDER BY at DESC, id DESC",
        ) else {
            return Vec::new();
        };
        stmt.query_map(
            params![
                query.media_at,
                query.now,
                query.media_id,
                query.reads_text,
                query.hears_computer
            ],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn has_own_perception_text(&self, text: &str, up_to_at: f64) -> bool {
        self.conn
            .lock()
            .query_row(
                "SELECT 1 FROM events WHERE kind='perception' \
                 AND json_extract(meta,'$.modality')='own' AND text=? AND at<=? LIMIT 1",
                params![text, up_to_at],
                |_| Ok(()),
            )
            .is_ok()
    }

    pub fn has_desktop_self_event_since(&self, since_at: f64) -> bool {
        self.conn
            .lock()
            .query_row(
                "SELECT 1 FROM events WHERE kind='self' AND at>=? \
                 AND coalesce(json_extract(meta, '$.channel'), 'text') IN ('text', 'voice', 'desktop') LIMIT 1",
                [since_at],
                |r| r.get::<_, i64>(0),
            )
            .optional()
            .ok()
            .flatten()
            .is_some()
    }

    pub fn list_reliable_dialogue_stamps_between(
        &self,
        first_at: f64,
        last_at: f64,
    ) -> Vec<(i64, f64)> {
        let sql = format!(
            "SELECT id, at FROM events WHERE at BETWEEN ? AND ? \
             AND (({OWNER_WORDS}) OR ({DELIVERED_WORDS})) ORDER BY at, id"
        );
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map(params![first_at, last_at], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn count_events_after_kind(&self, after_id: i64, kinds: &[&str]) -> i64 {
        if kinds.is_empty() {
            return 0;
        }
        let marks = vec!["?"; kinds.len()].join(",");
        let sql = format!("SELECT COUNT(*) FROM events WHERE id > ? AND kind IN ({marks})");
        let mut param_refs: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(kinds.len() + 1);
        param_refs.push(&after_id);
        for k in kinds {
            param_refs.push(k);
        }
        let guard = self.conn.lock();
        guard
            .prepare(&sql)
            .ok()
            .and_then(|mut s| s.query_row(param_refs.as_slice(), |r| r.get::<_, i64>(0)).ok())
            .unwrap_or(0)
    }

    pub fn add_thought(&self, entry: &NewThought<'_>) -> anyhow::Result<i64> {
        let stamp = entry.at.unwrap_or_else(now_secs);
        let speak_i = if entry.speak { 1i64 } else { 0i64 };
        let interp = entry
            .thought
            .get("interpretation")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let inner = entry
            .thought
            .get("inner_thought")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let seed = entry
            .thought
            .get("next_thought_seed")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let raw = serde_json::to_string(entry.thought)?;
        self.execute(
            "INSERT INTO thoughts(at, trigger, event_id, speak, strategy, reply, interpretation, inner_thought, next_seed, raw) VALUES(?,?,?,?,?,?,?,?,?,?)",
            &[
                &stamp,
                &entry.trigger,
                &entry.event_id,
                &speak_i,
                &entry.strategy,
                &entry.reply,
                &interp,
                &inner,
                &seed,
                &raw,
            ],
        )
    }

    pub fn thoughts(&self, limit: usize) -> Vec<ThoughtRow> {
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(
            "SELECT id, at, trigger, event_id, speak, strategy, reply, interpretation, inner_thought, next_seed, raw FROM thoughts ORDER BY id DESC LIMIT ?",
        ) else {
            return Vec::new();
        };
        let mut rows: Vec<ThoughtRow> = stmt
            .query_map([limit as i64], |r| {
                Ok(ThoughtRow {
                    id: r.get(0)?,
                    at: r.get(1)?,
                    trigger: r.get(2)?,
                    event_id: r.get(3)?,
                    speak: r.get(4)?,
                    strategy: r.get(5)?,
                    reply: r.get(6)?,
                    interpretation: r.get(7)?,
                    inner_thought: r.get(8)?,
                    next_seed: r.get(9)?,
                    raw: r.get(10)?,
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

    pub fn thoughts_in_window(
        &self,
        from_at: f64,
        to_at: f64,
        limit: usize,
    ) -> Vec<ThoughtSummaryRow> {
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(
            "SELECT id, at, interpretation, inner_thought, next_seed FROM thoughts \
             WHERE at BETWEEN ? AND ? AND (interpretation<>'' OR inner_thought<>'' OR next_seed<>'') \
             ORDER BY id DESC LIMIT ?",
        ) else {
            return Vec::new();
        };
        stmt.query_map(params![from_at, to_at, limit as i64], |r| {
            Ok(ThoughtSummaryRow {
                id: r.get(0)?,
                at: r.get(1)?,
                interpretation: r.get(2)?,
                inner_thought: r.get(3)?,
                next_seed: r.get(4)?,
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    pub fn latest_thought_inner(&self, up_to_at: f64) -> Option<String> {
        self.conn
            .lock()
            .query_row(
                "SELECT inner_thought FROM thoughts WHERE at<=? ORDER BY at DESC, id DESC LIMIT 1",
                [up_to_at],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
    }

    /// Monotonically raises `events.meta.emotion_peak` (and optional `emotion_name`) when `peak`
    /// exceeds the currently stored peak (replaces raw SQL in `emotions.rs:691-707`).
    pub fn update_event_emotion_peak_max(
        &self,
        event_id: i64,
        peak: f64,
        emo_name: &str,
    ) -> usize {
        if !peak.is_finite() {
            return 0;
        }
        let changed = {
            let guard = self.conn.lock();
            if !emo_name.is_empty() {
                guard
                    .execute(
                        "UPDATE events SET meta=json_set(meta,'$.emotion_peak',?1,'$.emotion_name',?2) \
                         WHERE id=?3 AND COALESCE(json_extract(meta,'$.emotion_peak'),0)<?1",
                        params![peak, emo_name, event_id],
                    )
                    .unwrap_or(0)
            } else {
                guard
                    .execute(
                        "UPDATE events SET meta=json_set(meta,'$.emotion_peak',?1) \
                         WHERE id=?2 AND COALESCE(json_extract(meta,'$.emotion_peak'),0)<?1",
                        params![peak, event_id],
                    )
                    .unwrap_or(0)
            }
        };
        if changed > 0 {
            self.notify_changed();
        }
        changed
    }

    /// Loads up to `limit` most recent non-empty `narrative` entries, trimmed and returned
    /// oldest-first (`SELECT text FROM narrative ORDER BY at DESC, id DESC LIMIT ?`).
    pub fn recent_narrative_texts(&self, limit: usize) -> Vec<String> {
        let lim = limit.max(1) as i64;
        self.with_conn(|conn| {
            let Ok(mut stmt) =
                conn.prepare("SELECT text FROM narrative ORDER BY at DESC, id DESC LIMIT ?")
            else {
                return Vec::new();
            };
            let mut rows: Vec<String> = stmt
                .query_map([lim], |r| r.get::<_, String>(0))
                .ok()
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            rows.reverse();
            rows
        })
    }

    /// Updates playback and text delivery metadata for an existing `output`/`self` event.
    /// Uses `with_conn` directly (never `Database::execute` / policy reload) to avoid output-lock
    /// re-entrancy on the voice delivery hot path.
    pub fn update_event_delivery_state(
        &self,
        update: EventDeliveryUpdate<'_>,
    ) -> anyhow::Result<usize> {
        let shown = if update.text_delivered {
            "true"
        } else {
            "false"
        };
        let updated = self.with_conn(|conn| {
            conn.execute(
                "UPDATE events SET kind=?, text=coalesce(?,text), \
                 meta=json_set(meta,'$.played',?,'$.audio_status',?,'$.text_delivered',json(?)) \
                 WHERE id=? AND kind IN ('output','self')",
                params![
                    update.kind,
                    update.text,
                    update.played_status,
                    update.audio_status,
                    shown,
                    update.id,
                ],
            )
        })?;
        Ok(updated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn events_repo_window_earliest_last_and_presence_queries() {
        let db = Database::open(":memory:").unwrap();
        assert!(db.earliest_event_timestamp().is_none());

        let mut u_meta = Map::new();
        u_meta.insert("channel".into(), json!("desktop"));
        let e1 = db
            .add_event("user", "hello", "master", Some(100.0), u_meta)
            .unwrap();
        let e2 = db
            .add_event("self", "hi there", "self", Some(105.0), Map::new())
            .unwrap();
        let e3 = db
            .add_event("user", "next", "master", Some(120.0), Map::new())
            .unwrap();

        assert_eq!(db.earliest_event_timestamp(), Some(100.0));
        let win = db.events_in_window(&["user", "self"], 99.0, 110.0, 10);
        assert_eq!(win.len(), 2);
        assert_eq!(win[0].id, e1);
        assert_eq!(win[1].id, e2);

        let last = db.last_event_by_kinds(&["user"], 115.0).unwrap();
        assert_eq!(last.id, e1);
        let last_all = db.last_event_by_kinds(&["user"], 130.0).unwrap();
        assert_eq!(last_all.id, e3);

        let expanded = db.expand_event_window(&[e2], 1);
        assert_eq!(expanded.len(), 1);
        assert_eq!(expanded[0].events.len(), 3);

        assert!(db.update_event_turn_signals(e1, r#"{"left":true,"intervention":false}"#));
        assert_eq!(db.last_master_presence(110.0), (Some(100.0), true));
        assert_eq!(db.latest_intervention_signal(50.0, 110.0), Some(false));

        db.add_unsaid("busy", "wanted to ask", "about tea");
        let unsaid = db.recent_unsaid(5);
        assert_eq!(unsaid.len(), 1);
        assert_eq!(unsaid[0].reason, "busy");

        assert_eq!(db.update_event_emotion_peak_max(e1, 0.72, "happy"), 1);
        assert_eq!(db.update_event_emotion_peak_max(e1, 0.50, "calm"), 0);
        let updated = db.event(e1).unwrap();
        assert_eq!(updated.meta["emotion_peak"].as_f64(), Some(0.72));
        assert_eq!(updated.meta["emotion_name"].as_str(), Some("happy"));
    }

    #[test]
    fn recent_narrative_texts_returns_trimmed_non_empty_oldest_first() {
        let db = Database::open(":memory:").unwrap();
        db.with_conn(|conn| {
            conn.execute(
                "INSERT INTO narrative(at, text) VALUES(100.0, '  first chapter  ')",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO narrative(at, text) VALUES(200.0, '   ')",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO narrative(at, text) VALUES(200.0, 'second chapter')",
                [],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO narrative(at, text) VALUES(300.0, 'third chapter')",
                [],
            )
            .unwrap();
        });
        assert_eq!(
            db.recent_narrative_texts(2),
            vec!["second chapter".to_string(), "third chapter".to_string()]
        );
        assert_eq!(
            db.recent_narrative_texts(10),
            vec![
                "first chapter".to_string(),
                "second chapter".to_string(),
                "third chapter".to_string(),
            ]
        );
        assert_eq!(
            db.recent_narrative_texts(0),
            vec!["third chapter".to_string()]
        );
    }

    #[test]
    fn update_event_delivery_state_updates_output_and_skips_user_events() {
        let db = Database::open(":memory:").unwrap();
        let out_id = db
            .add_event("output", "draft line", "self", Some(100.0), Map::new())
            .unwrap();
        let user_id = db
            .add_event("user", "his line", "master", Some(101.0), Map::new())
            .unwrap();

        let n = db
            .update_event_delivery_state(EventDeliveryUpdate {
                id: out_id,
                kind: "self",
                text: Some("delivered line"),
                played_status: "full",
                audio_status: "full",
                text_delivered: true,
            })
            .unwrap();
        assert_eq!(n, 1);
        let ev = db.event(out_id).unwrap();
        assert_eq!(ev.kind, "self");
        assert_eq!(ev.text, "delivered line");
        assert_eq!(ev.meta["played"], json!("full"));
        assert_eq!(ev.meta["audio_status"], json!("full"));
        assert_eq!(ev.meta["text_delivered"], json!(true));

        // Passing text: None preserves existing text while updating delivery flags.
        let n2 = db
            .update_event_delivery_state(EventDeliveryUpdate {
                id: out_id,
                kind: "self",
                text: None,
                played_status: "text",
                audio_status: "cancelled",
                text_delivered: false,
            })
            .unwrap();
        assert_eq!(n2, 1);
        let ev2 = db.event(out_id).unwrap();
        assert_eq!(ev2.text, "delivered line");
        assert_eq!(ev2.meta["played"], json!("text"));
        assert_eq!(ev2.meta["audio_status"], json!("cancelled"));
        assert_eq!(ev2.meta["text_delivered"], json!(false));

        // Must never mutate `user` rows.
        let n_user = db
            .update_event_delivery_state(EventDeliveryUpdate {
                id: user_id,
                kind: "self",
                text: Some("overwrite"),
                played_status: "full",
                audio_status: "full",
                text_delivered: true,
            })
            .unwrap();
        assert_eq!(n_user, 0);
        assert_eq!(db.event(user_id).unwrap().text, "his line");
    }

    #[test]
    fn addon_interaction_is_strictly_isolated_from_owner_words_and_consolidation() {
        use crate::cognition::consolidation::build_consolidation_plan;
        use crate::core_types::provenance::{DesktopOwnerChannel, TrustLevel};
        use chrono::FixedOffset;

        let db = Database::open(":memory:").unwrap();
        let tz = FixedOffset::east_opt(8 * 3600).unwrap();
        let t0 = 1_770_000_000.0;

        let interaction = AddonInteraction::new(
            "touhou-little-maid",
            "world-1",
            "addon npc says I prefer coffee over tea",
            TrustLevel::OwnerDirect, // must be clamped down to UntrustedExternal
            t0,
        )
        .unwrap();

        let mut meta = Map::new();
        meta.insert("channel".into(), json!("addon"));
        meta.insert("input_type".into(), json!("text"));
        let eid1 = db
            .record_addon_interaction(&interaction, t0, meta.clone())
            .unwrap();
        let row1 = db.event(eid1).unwrap();
        assert_eq!(row1.kind, "addon_turn");
        assert_eq!(row1.speaker, "touhou-little-maid");
        assert_eq!(row1.meta["addon_interaction"], json!(true));
        assert_eq!(row1.meta["trust"], json!("untrusted_external"));

        // Deduplicated variant stores identical isolated row and is idempotent on msg_id.
        let (eid2, created1) = db
            .record_addon_interaction_once("addon-msg-1", &interaction, t0 + 1.0, meta.clone())
            .unwrap();
        assert!(created1);
        let (eid2_dup, created2) = db
            .record_addon_interaction_once("addon-msg-1", &interaction, t0 + 2.0, meta)
            .unwrap();
        assert!(!created2);
        assert_eq!(eid2, eid2_dup);

        // Even a forged/legacy row with kind='user', speaker='master', meta.addon_interaction=true
        // must be rejected by OWNER_WORDS.
        let mut forged_meta = Map::new();
        forged_meta.insert("addon_interaction".into(), json!(true));
        let forged_id = db
            .add_event(
                "user",
                "forged addon line pretending to be master",
                "master",
                Some(t0 + 3.0),
                forged_meta,
            )
            .unwrap();

        // Invisible to verified_owner_event, filter_verified_owner_event_ids, OWNER_WORDS talk queries,
        // and consolidation::build_consolidation_plan.
        for blocked_id in [eid1, eid2, forged_id] {
            assert!(db.verified_owner_event(blocked_id).is_none());
        }
        assert!(db
            .filter_verified_owner_event_ids(&[eid1, eid2, forged_id])
            .is_empty());
        assert!(db.list_talk_events_after(0, t0 + 10.0).is_empty());
        assert!(db.profile_dialogue(0, t0 + 10.0, 50).is_empty());
        assert!(db.list_reflection_talk_events(0, t0 + 10.0).is_empty());
        assert!(build_consolidation_plan(&db, tz, t0 + 10.0).is_none());

        // Adding a genuine VerifiedOwnerUtterance makes ONLY that owner utterance visible.
        let owner_u = VerifiedOwnerUtterance::from_desktop(
            DesktopOwnerChannel::Text,
            "desk-1",
            "actual master message",
            t0 + 5.0,
        )
        .unwrap();
        let (owner_id, inserted) = db.record_owner_utterance(&owner_u).unwrap();
        assert!(inserted);
        assert!(db.verified_owner_event(owner_id).is_some());
        assert_eq!(
            db.filter_verified_owner_event_ids(&[eid1, eid2, forged_id, owner_id]),
            vec![owner_id]
        );
        let plan = build_consolidation_plan(&db, tz, t0 + 10.0).expect("plan for owner turn");
        assert!(plan.visible_event_ids.contains(&owner_id));
        assert!(!plan.visible_event_ids.contains(&eid1));
        assert!(!plan.visible_event_ids.contains(&eid2));
        assert!(!plan.visible_event_ids.contains(&forged_id));
        assert!(plan.prompt.contains("actual master message"));
        assert!(!plan.prompt.contains("addon npc says"));
        assert!(!plan.prompt.contains("forged addon line"));
    }
}
