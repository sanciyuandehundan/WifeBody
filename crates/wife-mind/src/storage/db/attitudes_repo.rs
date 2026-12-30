//! Typed `lived_attitudes` (including folded per-scope surprise momentum trackers) repository methods on `Database`.

use super::Database;
use rusqlite::{params, OptionalExtension, Row};
use std::collections::HashMap;

const SCOPE_TRACKER_PREFIX: &str = "__scope__:";

fn scope_tracker_key(scope_key: &str) -> String {
    format!("{SCOPE_TRACKER_PREFIX}{scope_key}")
}

#[derive(Debug, Clone, PartialEq)]
pub struct SurpriseStateRow {
    pub scope_key: String,
    pub momentum: f64,
    pub ema_embedding: Option<Vec<u8>>,
    pub ema_emotion_peak: f64,
    pub ema_valence: f64,
    pub sample_count: i64,
    pub updated_at: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LivedAttitudeRecord {
    pub id: i64,
    pub target: String,
    pub target_key: String,
    pub exposure_count: i64,
    pub arousal_intensity: f64,
    pub valence_bias: f64,
    pub dominant_emotion: String,
    pub attitude_summary: String,
    pub source_event_ids: Vec<i64>,
    pub embedding: Option<Vec<u8>>,
    pub scope: String,
    pub surprise_momentum: f64,
    pub created_at: f64,
    pub updated_at: f64,
}

#[derive(Debug, Clone)]
pub struct UpsertAttitudeRecord<'a> {
    pub target: &'a str,
    pub target_key: &'a str,
    pub exposure_count: i64,
    pub arousal_intensity: f64,
    pub valence_bias: f64,
    pub dominant_emotion: &'a str,
    pub attitude_summary: &'a str,
    pub source_event_ids: &'a [i64],
    pub embedding: Option<&'a [u8]>,
    pub scope: &'a str,
    pub surprise_momentum: f64,
    pub now: f64,
}

fn attitude_from_row(r: &Row<'_>) -> rusqlite::Result<LivedAttitudeRecord> {
    let ev_raw: String = r.get(8)?;
    let source_event_ids: Vec<i64> = serde_json::from_str(&ev_raw).unwrap_or_default();
    Ok(LivedAttitudeRecord {
        id: r.get(0)?,
        target: r.get(1)?,
        target_key: r.get(2)?,
        exposure_count: r.get(3)?,
        arousal_intensity: r.get(4)?,
        valence_bias: r.get(5)?,
        dominant_emotion: r.get(6)?,
        attitude_summary: r.get(7)?,
        source_event_ids,
        embedding: r.get(9)?,
        scope: r.get(10)?,
        surprise_momentum: r.get(11)?,
        created_at: r.get(12)?,
        updated_at: r.get(13)?,
    })
}

impl Database {
    pub fn get_attitude_by_key(&self, target_key: &str) -> Option<LivedAttitudeRecord> {
        let guard = self.conn.lock();
        guard
            .query_row(
                "SELECT id, target, target_key, exposure_count, arousal_intensity, valence_bias, \
                 dominant_emotion, attitude_summary, source_event_ids, embedding, scope, \
                 surprise_momentum, created_at, updated_at \
                 FROM lived_attitudes WHERE target_key=?1 AND is_scope_tracker=0",
                [target_key],
                attitude_from_row,
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn upsert_attitude(&self, record: &UpsertAttitudeRecord<'_>) -> anyhow::Result<i64> {
        let events_json =
            serde_json::to_string(record.source_event_ids).unwrap_or_else(|_| "[]".to_string());
        let id = {
            let guard = self.conn.lock();
            guard.execute(
                "INSERT INTO lived_attitudes(target, target_key, exposure_count, arousal_intensity, \
                 valence_bias, dominant_emotion, attitude_summary, source_event_ids, embedding, \
                 scope, surprise_momentum, is_scope_tracker, created_at, updated_at) \
                 VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, 0, ?12, ?12) \
                 ON CONFLICT(target_key) DO UPDATE SET \
                 target=excluded.target, \
                 exposure_count=excluded.exposure_count, \
                 arousal_intensity=excluded.arousal_intensity, \
                 valence_bias=excluded.valence_bias, \
                 dominant_emotion=excluded.dominant_emotion, \
                 attitude_summary=excluded.attitude_summary, \
                 source_event_ids=excluded.source_event_ids, \
                 embedding=COALESCE(excluded.embedding, lived_attitudes.embedding), \
                 scope=excluded.scope, \
                 surprise_momentum=excluded.surprise_momentum, \
                 is_scope_tracker=0, \
                 updated_at=excluded.updated_at",
                params![
                    record.target,
                    record.target_key,
                    record.exposure_count,
                    record.arousal_intensity,
                    record.valence_bias,
                    record.dominant_emotion,
                    record.attitude_summary,
                    events_json,
                    record.embedding,
                    record.scope,
                    record.surprise_momentum,
                    record.now,
                ],
            )?;
            guard.query_row(
                "SELECT id FROM lived_attitudes WHERE target_key=?1",
                [record.target_key],
                |r| r.get::<_, i64>(0),
            )?
        };
        self.notify_changed();
        Ok(id)
    }

    pub fn list_scoped_attitude_records(
        &self,
        scope: Option<&str>,
        limit: usize,
    ) -> Vec<LivedAttitudeRecord> {
        let cap = limit.max(1) as i64;
        let guard = self.conn.lock();
        if let Some(sc) = scope {
            let Ok(mut stmt) = guard.prepare(
                "SELECT id, target, target_key, exposure_count, arousal_intensity, valence_bias, \
                 dominant_emotion, attitude_summary, source_event_ids, embedding, scope, \
                 surprise_momentum, created_at, updated_at \
                 FROM lived_attitudes WHERE is_scope_tracker=0 AND scope=?1 \
                 ORDER BY updated_at DESC, id DESC LIMIT ?2",
            ) else {
                return Vec::new();
            };
            stmt.query_map(params![sc, cap], attitude_from_row)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .collect()
        } else {
            let Ok(mut stmt) = guard.prepare(
                "SELECT id, target, target_key, exposure_count, arousal_intensity, valence_bias, \
                 dominant_emotion, attitude_summary, source_event_ids, embedding, scope, \
                 surprise_momentum, created_at, updated_at \
                 FROM lived_attitudes WHERE is_scope_tracker=0 \
                 ORDER BY updated_at DESC, id DESC LIMIT ?1",
            ) else {
                return Vec::new();
            };
            stmt.query_map([cap], attitude_from_row)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .collect()
        }
    }

    pub fn load_surprise_state(&self, scope_key: &str) -> Option<SurpriseStateRow> {
        let key = scope_tracker_key(scope_key);
        let guard = self.conn.lock();
        guard
            .query_row(
                "SELECT scope, surprise_momentum, ema_embedding, ema_emotion_peak, ema_valence, sample_count, updated_at \
                 FROM lived_attitudes WHERE target_key=?1 AND is_scope_tracker=1",
                [key],
                |r| {
                    Ok(SurpriseStateRow {
                        scope_key: r.get(0)?,
                        momentum: r.get(1)?,
                        ema_embedding: r.get(2)?,
                        ema_emotion_peak: r.get(3)?,
                        ema_valence: r.get(4)?,
                        sample_count: r.get(5)?,
                        updated_at: r.get(6)?,
                    })
                },
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn save_surprise_state(&self, row: &SurpriseStateRow) -> anyhow::Result<()> {
        let key = scope_tracker_key(&row.scope_key);
        let guard = self.conn.lock();
        guard.execute(
            "INSERT INTO lived_attitudes(\
                target, target_key, exposure_count, arousal_intensity, valence_bias, \
                dominant_emotion, attitude_summary, source_event_ids, embedding, scope, \
                surprise_momentum, is_scope_tracker, ema_embedding, ema_emotion_peak, \
                ema_valence, sample_count, created_at, updated_at) \
             VALUES(?1, ?2, ?6, 0.0, ?5, '', '', '[]', NULL, ?1, ?3, 1, ?4, ?7, ?5, ?6, ?8, ?8) \
             ON CONFLICT(target_key) DO UPDATE SET \
                scope=excluded.scope, \
                surprise_momentum=excluded.surprise_momentum, \
                is_scope_tracker=1, \
                ema_embedding=excluded.ema_embedding, \
                ema_emotion_peak=excluded.ema_emotion_peak, \
                ema_valence=excluded.ema_valence, \
                sample_count=excluded.sample_count, \
                exposure_count=excluded.sample_count, \
                updated_at=excluded.updated_at",
            params![
                row.scope_key,
                key,
                row.momentum,
                row.ema_embedding,
                row.ema_valence,
                row.sample_count,
                row.ema_emotion_peak,
                row.updated_at,
            ],
        )?;
        Ok(())
    }

    pub fn load_attitude_embeddings_by_ids(&self, ids: &[i64]) -> HashMap<i64, Vec<u8>> {
        let mut uniq: Vec<i64> = Vec::with_capacity(ids.len());
        for &id in ids {
            if id > 0 && !uniq.contains(&id) {
                uniq.push(id);
            }
        }
        if uniq.is_empty() {
            return HashMap::new();
        }
        let marks = vec!["?"; uniq.len()].join(",");
        let sql = format!(
            "SELECT id, embedding FROM lived_attitudes WHERE is_scope_tracker=0 AND id IN ({marks}) AND embedding IS NOT NULL"
        );
        let param_refs: Vec<&dyn rusqlite::ToSql> =
            uniq.iter().map(|id| id as &dyn rusqlite::ToSql).collect();
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return HashMap::new();
        };
        stmt.query_map(param_refs.as_slice(), |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?))
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attitudes_and_surprise_state_roundtrip() {
        let db = Database::open(":memory:").unwrap();
        let emb = vec![1u8, 2, 3, 4];
        let id1 = db
            .upsert_attitude(&UpsertAttitudeRecord {
                target: "late night coding",
                target_key: "daily::late_night_coding",
                exposure_count: 1,
                arousal_intensity: 0.7,
                valence_bias: -0.2,
                dominant_emotion: "worried",
                attitude_summary: "gently reminds him to rest",
                source_event_ids: &[10],
                embedding: Some(&emb),
                scope: "daily",
                surprise_momentum: 0.4,
                now: 100.0,
            })
            .unwrap();
        let id2 = db
            .upsert_attitude(&UpsertAttitudeRecord {
                target: "late night coding",
                target_key: "daily::late_night_coding",
                exposure_count: 2,
                arousal_intensity: 0.5,
                valence_bias: -0.1,
                dominant_emotion: "warm",
                attitude_summary: "calmly brings tea",
                source_event_ids: &[10, 12],
                embedding: None,
                scope: "daily",
                surprise_momentum: 0.2,
                now: 200.0,
            })
            .unwrap();
        assert_eq!(id1, id2);
        let row = db.get_attitude_by_key("daily::late_night_coding").unwrap();
        assert_eq!(row.exposure_count, 2);
        assert_eq!(row.embedding.as_deref(), Some(emb.as_slice()));
        assert_eq!(db.list_scoped_attitude_records(Some("daily"), 10).len(), 1);
        assert!(db.list_scoped_attitude_records(Some("intimate"), 10).is_empty());

        let srow = SurpriseStateRow {
            scope_key: "attitude_daily".into(),
            momentum: 0.35,
            ema_embedding: Some(vec![0, 0, 128, 63]),
            ema_emotion_peak: 0.6,
            ema_valence: 0.2,
            sample_count: 3,
            updated_at: 250.0,
        };
        db.save_surprise_state(&srow).unwrap();
        assert_eq!(db.load_surprise_state("attitude_daily"), Some(srow));
    }
}
