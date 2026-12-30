use crate::core_types::clock::KvStore;
use crate::core_types::policy::{PreferenceStore, Settings};
use parking_lot::{Mutex, ReentrantMutex};
use rusqlite::{params, Connection, OptionalExtension, Row};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub use crate::core_types::clock::now_secs;
pub use crate::core_types::policy::{DesktopPolicy, PreferenceRow, SettingsState};

pub const VALID_REL_TYPES: [&str; 5] = ["causes", "follows", "supersedes", "about_same", "related"];

pub fn normalize_rel_type(raw: &str) -> &'static str {
    match raw.trim() {
        "causes" => "causes",
        "follows" => "follows",
        "supersedes" => "supersedes",
        "about_same" => "about_same",
        _ => "related",
    }
}

pub const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS events(
    id INTEGER PRIMARY KEY, at REAL NOT NULL, kind TEXT NOT NULL,
    speaker TEXT NOT NULL DEFAULT '', text TEXT NOT NULL DEFAULT '', meta TEXT NOT NULL DEFAULT '{}');
CREATE INDEX IF NOT EXISTS events_at ON events(at);
CREATE INDEX IF NOT EXISTS events_input_id ON events(json_extract(meta,'$.msg_id'))
    WHERE kind='user' AND json_valid(meta) AND json_extract(meta,'$.msg_id') IS NOT NULL;
CREATE TABLE IF NOT EXISTS message_replies(
    event_id INTEGER PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
    outcome TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS thoughts(
    id INTEGER PRIMARY KEY, at REAL NOT NULL, trigger TEXT NOT NULL, event_id INTEGER,
    speak INTEGER NOT NULL, strategy TEXT NOT NULL, reply TEXT NOT NULL,
    interpretation TEXT NOT NULL, inner_thought TEXT NOT NULL, next_seed TEXT NOT NULL,
    raw TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS threads(
    id INTEGER PRIMARY KEY, subject TEXT NOT NULL, summary TEXT NOT NULL, status TEXT NOT NULL,
    weight REAL NOT NULL, follow_up_at REAL, follow_up_until REAL, due_at REAL,
    created_at REAL NOT NULL, updated_at REAL NOT NULL, asked_at REAL, source_event_id INTEGER,
    owner TEXT NOT NULL DEFAULT 'user', wake TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS memories(
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, content TEXT NOT NULL,
    created_at REAL NOT NULL, updated_at REAL NOT NULL, source_event_id INTEGER,
    source_event_ids TEXT NOT NULL DEFAULT '[]', embedding BLOB,
    source_channel TEXT NOT NULL DEFAULT '', scene_context TEXT NOT NULL DEFAULT '',
    media_type TEXT NOT NULL DEFAULT '', media_path TEXT NOT NULL DEFAULT '',
    media_meta TEXT NOT NULL DEFAULT '{}', media_embedding BLOB,
    emotion_peak REAL NOT NULL DEFAULT 0, emotion_name TEXT NOT NULL DEFAULT '',
    felt_note TEXT NOT NULL DEFAULT '', valid_from REAL, valid_until REAL,
    revision_of INTEGER REFERENCES memories(id) ON DELETE CASCADE,
    entities TEXT NOT NULL DEFAULT '[]', trigger_cues TEXT NOT NULL DEFAULT '',
    salience_boost REAL NOT NULL DEFAULT 0.0, recall_count INTEGER NOT NULL DEFAULT 0,
    last_recalled_at REAL, surprise_score REAL NOT NULL DEFAULT 0.0,
    retention_factor REAL NOT NULL DEFAULT 1.0);
CREATE INDEX IF NOT EXISTS memories_source ON memories(source_event_id);
CREATE INDEX IF NOT EXISTS memories_valid ON memories(valid_until, updated_at);
CREATE TABLE IF NOT EXISTS memory_links(
    src_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    dst_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    weight REAL NOT NULL,
    rel_type TEXT NOT NULL DEFAULT 'related',
    created_at REAL NOT NULL, PRIMARY KEY(src_id, dst_id));
CREATE INDEX IF NOT EXISTS memory_links_dst ON memory_links(dst_id);
CREATE TABLE IF NOT EXISTS memory_associations(
    src_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    dst_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    weight REAL NOT NULL,
    co_recall_count INTEGER NOT NULL DEFAULT 1,
    updated_at REAL NOT NULL,
    PRIMARY KEY(src_id, dst_id));
CREATE INDEX IF NOT EXISTS memory_associations_dst ON memory_associations(dst_id);
CREATE INDEX IF NOT EXISTS memory_associations_src_weight ON memory_associations(src_id, weight DESC);
CREATE TABLE IF NOT EXISTS surprise_state(
    scope_key TEXT PRIMARY KEY,
    momentum REAL NOT NULL DEFAULT 0.0,
    ema_embedding BLOB,
    ema_emotion_peak REAL NOT NULL DEFAULT 0.0,
    ema_valence REAL NOT NULL DEFAULT 0.0,
    sample_count INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS memory_hot_index(
    id INTEGER PRIMARY KEY CHECK(id = 1),
    character_epoch INTEGER NOT NULL DEFAULT 0,
    built_at REAL NOT NULL,
    payload_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS lived_attitudes(
    id INTEGER PRIMARY KEY,
    target TEXT NOT NULL,
    target_key TEXT NOT NULL UNIQUE,
    exposure_count INTEGER NOT NULL DEFAULT 1,
    arousal_intensity REAL NOT NULL,
    valence_bias REAL NOT NULL DEFAULT 0.0,
    dominant_emotion TEXT NOT NULL DEFAULT '',
    attitude_summary TEXT NOT NULL,
    source_event_ids TEXT NOT NULL DEFAULT '[]',
    embedding BLOB,
    scope TEXT NOT NULL DEFAULT 'daily',
    surprise_momentum REAL NOT NULL DEFAULT 0.0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS lived_attitudes_key ON lived_attitudes(target_key);
CREATE TABLE IF NOT EXISTS narrative(
    id INTEGER PRIMARY KEY, at REAL NOT NULL, text TEXT NOT NULL, thought_id INTEGER);
CREATE TABLE IF NOT EXISTS preferences(
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, content TEXT NOT NULL,
    her_text TEXT NOT NULL DEFAULT '',
    active INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL, source_event_id INTEGER,
    settings_json TEXT, settings_state INTEGER NOT NULL DEFAULT 0, settings_at REAL, proposal_json TEXT, source_ids TEXT);
CREATE TABLE IF NOT EXISTS episodic_bridges(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    epoch_id INTEGER NOT NULL DEFAULT 0,
    her_lang TEXT NOT NULL DEFAULT 'ja',
    bridge_text TEXT NOT NULL,
    entities TEXT NOT NULL DEFAULT '[]',
    open_threads TEXT NOT NULL DEFAULT '[]',
    cut_event_id INTEGER,
    created_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS episodic_bridges_lang ON episodic_bridges(her_lang, id DESC);
CREATE TABLE IF NOT EXISTS unsaid(
    id INTEGER PRIMARY KEY, at REAL NOT NULL, reason TEXT NOT NULL, text TEXT NOT NULL, about TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS user_understanding(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    facet TEXT NOT NULL,
    content TEXT NOT NULL,
    status TEXT NOT NULL,
    evidence_ids TEXT NOT NULL DEFAULT '[]',
    seen_count INTEGER NOT NULL DEFAULT 1,
    locked INTEGER NOT NULL DEFAULT 0,
    created_stage INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS user_understanding_status ON user_understanding(status, facet);
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_mem_ins AFTER INSERT ON memories BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_mem_upd AFTER UPDATE ON memories BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_mem_del AFTER DELETE ON memories BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_assoc_ins AFTER INSERT ON memory_associations BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_assoc_upd AFTER UPDATE ON memory_associations BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_assoc_del AFTER DELETE ON memory_associations BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_att_ins AFTER INSERT ON lived_attitudes BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_att_upd AFTER UPDATE ON lived_attitudes BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_att_del AFTER DELETE ON lived_attitudes BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_thr_ins AFTER INSERT ON threads BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_thr_upd AFTER UPDATE ON threads BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_thr_del AFTER DELETE ON threads BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_prof_ins AFTER INSERT ON user_understanding BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_prof_upd AFTER UPDATE ON user_understanding BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_prof_del AFTER DELETE ON user_understanding BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
CREATE TRIGGER IF NOT EXISTS hot_idx_inval_ev_upd AFTER UPDATE ON events BEGIN
    DELETE FROM memory_hot_index WHERE id = 1;
END;
";

fn ensure_column(conn: &Connection, table: &str, column: &str, definition: &str) -> rusqlite::Result<()> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let exists = stmt
        .query_map([], |r| r.get::<_, String>(1))?
        .filter_map(Result::ok)
        .any(|name| name == column);
    if !exists {
        conn.execute(
            &format!("ALTER TABLE {table} ADD COLUMN {column} {definition}"),
            [],
        )?;
    }
    Ok(())
}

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

#[derive(Debug, Clone)]
pub struct CommitEpisodicArchiveRow<'a> {
    pub epoch_state_json: &'a str,
    pub epoch_id: u64,
    pub her_lang: &'a str,
    pub bridge_text: &'a str,
    pub entities: &'a [String],
    pub open_threads: &'a [String],
    pub cut_event_id: Option<i64>,
    pub now: f64,
}

#[derive(Debug, Clone)]
pub struct MemoryLinkWrite<'a> {
    pub src_id: i64,
    pub dst_id: i64,
    pub weight: f64,
    pub rel_type: &'a str,
    pub now: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryAssociationRow {
    pub src_id: i64,
    pub dst_id: i64,
    pub weight: f64,
    pub co_recall_count: i64,
    pub updated_at: f64,
}

#[derive(Debug, Clone)]
pub struct ReconsolidationDbUpdate<'a> {
    pub memory_ids: &'a [i64],
    pub assoc_step: f64,
    pub assoc_max_weight: f64,
    pub assoc_half_life_secs: f64,
    pub salience_step: f64,
    pub salience_max_boost: f64,
    pub salience_half_life_secs: f64,
    pub strength_step: f64,
    pub strength_max: f64,
    pub feedback_gain: f64,
    pub max_co_recall_ids: usize,
    pub now: f64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReconsolidationDbStats {
    pub memories_boosted: usize,
    pub association_pairs_updated: usize,
    pub max_salience_after: f64,
    pub max_edge_weight_after: f64,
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
pub struct HotIndexRow {
    pub character_epoch: u64,
    pub built_at: f64,
    pub payload_json: String,
}

/// Portraits and post-hoc reflection rely only on verified owner utterances. Her own lines provide context only.
pub const OWNER_WORDS: &str = "kind='user' AND speaker='master'
  AND coalesce(json_extract(meta,'$.unsure'),0)=0
  AND coalesce(json_extract(meta,'$.misheard'),0)=0
  AND coalesce(json_extract(meta,'$.disputed'),0)=0";
pub const DELIVERED_WORDS: &str =
    "kind='self' AND coalesce(json_extract(meta,'$.played'),'text') IN ('full','text','done')
     AND coalesce(json_extract(meta,'$.disputed'),0)=0";

/// Permission enforcement is separate from prompts. Active restrictions keep applying, while corrected utterances are no longer shown as his requests.
pub(crate) const CURRENT_REQUIREMENT: &str = "active=1 AND NOT EXISTS (
    SELECT 1 FROM events e WHERE (e.id=preferences.source_event_id OR e.id IN (
        SELECT value FROM json_each(CASE WHEN json_valid(preferences.source_ids) THEN preferences.source_ids ELSE '[]' END)
    )) AND (coalesce(json_extract(e.meta,'$.misheard'),0)<>0
         OR coalesce(json_extract(e.meta,'$.unsure'),0)<>0
         OR coalesce(json_extract(e.meta,'$.disputed'),0)<>0))";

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

fn event_from_row(row: &Row<'_>) -> rusqlite::Result<EventRow> {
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

// Private to this connection. Mutations to unrelated event/clock tables
// leave decoded memory rows reusable. The counter participates in rollback
// and observes writes through every SQL entry point, including cascades.
const MEMORY_REVISIONS: &str = "
CREATE TEMP TABLE recall_revision (value INTEGER NOT NULL);
INSERT INTO recall_revision VALUES (0);
CREATE TEMP TABLE hot_revision (value INTEGER NOT NULL);
INSERT INTO hot_revision VALUES (0);
CREATE TEMP TRIGGER recall_insert AFTER INSERT ON main.memories BEGIN
    UPDATE recall_revision SET value=value+1;
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER recall_update AFTER UPDATE ON main.memories BEGIN
    UPDATE recall_revision SET value=value+1;
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER recall_delete AFTER DELETE ON main.memories BEGIN
    UPDATE recall_revision SET value=value+1;
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER hot_assoc_ins AFTER INSERT ON main.memory_associations BEGIN
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER hot_assoc_upd AFTER UPDATE ON main.memory_associations BEGIN
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER hot_assoc_del AFTER DELETE ON main.memory_associations BEGIN
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER hot_att_ins AFTER INSERT ON main.lived_attitudes BEGIN
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER hot_att_upd AFTER UPDATE ON main.lived_attitudes BEGIN
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER hot_att_del AFTER DELETE ON main.lived_attitudes BEGIN
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER hot_thr_ins AFTER INSERT ON main.threads BEGIN
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER hot_thr_upd AFTER UPDATE ON main.threads BEGIN
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER hot_thr_del AFTER DELETE ON main.threads BEGIN
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER hot_prof_ins AFTER INSERT ON main.user_understanding BEGIN
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER hot_prof_upd AFTER UPDATE ON main.user_understanding BEGIN
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER hot_prof_del AFTER DELETE ON main.user_understanding BEGIN
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER hot_ev_upd AFTER UPDATE ON main.events BEGIN
    UPDATE hot_revision SET value=value+1;
END;
CREATE TEMP TRIGGER hot_idx_del AFTER DELETE ON main.memory_hot_index BEGIN
    UPDATE hot_revision SET value=value+1;
END;";

pub type ChangedCallback = Arc<dyn Fn() + Send + Sync>;

pub struct Database {
    pub path: PathBuf,
    media_root: Option<PathBuf>,
    conn: ReentrantMutex<Connection>,
    changed: Mutex<Option<ChangedCallback>>,
    requirement_changed: Mutex<Option<ChangedCallback>>,
    pub(crate) memory_write: Mutex<()>,
    hot_index_gen: AtomicU64,
    pub desktop: parking_lot::RwLock<DesktopPolicy>,
}

impl KvStore for Database {
    fn get_kv_value(&self, key: &str) -> Option<Value> {
        self.get_kv(key)
    }
}

impl PreferenceStore for Database {
    fn active_preferences_list(&self) -> Vec<PreferenceRow> {
        self.active_preferences()
    }

    fn desktop_policy_snapshot(&self) -> DesktopPolicy {
        self.desktop.read().clone()
    }
}

impl Database {
    pub fn configure_desktop(&self,cfg:&wife_core::config::WifeConfig){
        let local=cfg.get_str("cognition_execution_mode")!="full_cloud";
        let mut senses=serde_json::Map::new();
        for key in [
            "sees_screen", "screen_text_enabled", "microphone_enabled", "mic_recordings_enabled",
            "voiceprint_check", "system_audio_enabled", "camera", "heart_rate", "health_sleep",
            "motion_activity", "device_state", "location_enabled", "asr_language",
            "system_audio_focus_only", "doll_carrier", "her_life_enabled",
            "her_pc", "his_pc_control", "her_sandbox_install", "addons_acting_allowed",
            "phone_messages_enabled", "window_title_redacted",
            "reply_subtitles", "voice_subtitles", "voice_confirm_before_send", "backchannels_enabled",
        ] {
            if let Some(v)=cfg.values.get(key){senses.insert(key.into(),v.clone());}
        }
        *self.desktop.write()=DesktopPolicy {
            senses:senses.into(),local,disabled_addons:cfg.get_string_list("disabled_addons"),
            cloud: (!local).then(|| cfg.values.get("cloud_permissions")
                .filter(|v| v.is_object()).cloned().unwrap_or(serde_json::Value::Null)),
        };
    }
    pub fn open(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let p = path.as_ref().to_path_buf();
        let is_mem = p.as_os_str() == ":memory:";
        let media_root = if !is_mem {
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent)?;
                let canon = std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
                let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                Some(canon.join("media").join(stem))
            } else {
                None
            }
        } else {
            None
        };

        let conn = if is_mem {
            Connection::open_in_memory()?
        } else {
            Connection::open(&p)?
        };
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;")?;
        conn.execute_batch(SCHEMA)?;
        ensure_column(&conn, "memories", "source_event_ids", "TEXT NOT NULL DEFAULT '[]'")?;
        ensure_column(&conn, "memories", "salience_boost", "REAL NOT NULL DEFAULT 0.0")?;
        ensure_column(&conn, "memories", "recall_count", "INTEGER NOT NULL DEFAULT 0")?;
        ensure_column(&conn, "memories", "last_recalled_at", "REAL")?;
        ensure_column(&conn, "memories", "surprise_score", "REAL NOT NULL DEFAULT 0.0")?;
        ensure_column(&conn, "memories", "retention_factor", "REAL NOT NULL DEFAULT 1.0")?;
        ensure_column(&conn, "memory_links", "rel_type", "TEXT NOT NULL DEFAULT 'related'")?;
        ensure_column(&conn, "lived_attitudes", "scope", "TEXT NOT NULL DEFAULT 'daily'")?;
        ensure_column(&conn, "lived_attitudes", "surprise_momentum", "REAL NOT NULL DEFAULT 0.0")?;
        conn.execute_batch(MEMORY_REVISIONS)?;

        Ok(Self {
            path: p,
            media_root,
            conn: ReentrantMutex::new(conn),
            desktop:Default::default(),
            changed: Mutex::new(None),
            requirement_changed: Mutex::new(None),
            memory_write: Mutex::new(()),
            hot_index_gen: AtomicU64::new(1),
        })
    }

    pub fn set_requirement_changed(&self, cb: Option<ChangedCallback>) {
        *self.requirement_changed.lock() = cb;
    }

    pub fn request_settings(&self) {
        let notify = self.requirement_changed.lock().clone();
        if let Some(cb) = notify {
            cb();
        }
    }

    pub fn set_changed(&self, cb: Option<ChangedCallback>) {
        *self.changed.lock() = cb;
    }

    pub fn notify_changed(&self) {
        let callback = self.changed.lock().clone();
        if let Some(cb) = callback {
            cb();
        }
    }

    pub fn copy_in_memory(&self) -> anyhow::Result<Self> {
        let mut dst = Connection::open_in_memory()?;
        {
            let src = self.conn.lock();
            let backup = rusqlite::backup::Backup::new(&src, &mut dst)?;
            backup.run_to_completion(1000, std::time::Duration::from_millis(0), None)?;
        }
        dst.execute_batch("PRAGMA foreign_keys=ON;")?;
        dst.execute_batch(MEMORY_REVISIONS)?;
        Ok(Self {
            path: PathBuf::from(":memory:"),
            media_root: self.media_root.clone(),
            conn: ReentrantMutex::new(dst),
            desktop:parking_lot::RwLock::new(self.desktop.read().clone()),
            changed: Mutex::new(None),
            requirement_changed: Mutex::new(None),
            memory_write: Mutex::new(()),
            hot_index_gen: AtomicU64::new(1),
        })
    }

    pub fn with_conn<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&Connection) -> R,
    {
        let guard = self.conn.lock();
        f(&guard)
    }

    pub fn execute(&self, sql: &str, params: &[&dyn rusqlite::ToSql]) -> anyhow::Result<i64> {
        let row_id = {
            let guard = self.conn.lock();
            guard.execute(sql, params)?;
            guard.last_insert_rowid()
        };
        if !sql.contains(" INTO kv") {
            self.notify_changed();
        }
        Ok(row_id)
    }

    pub fn get_kv(&self, key: &str) -> Option<Value> {
        let guard = self.conn.lock();
        let val: Option<String> = guard
            .query_row("SELECT value FROM kv WHERE key=?", [key], |r| r.get(0))
            .optional()
            .ok()
            .flatten();
        val.and_then(|s| serde_json::from_str(&s).ok())
    }

    pub fn set_kv(&self, key: &str, value: &Value) {
        let encoded = serde_json::to_string(value).unwrap_or_else(|_| "null".to_string());
        let guard = self.conn.lock();
        let _ = guard.execute(
            "INSERT INTO kv(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            params![key, encoded],
        );
    }

    pub fn add_unsaid(&self, reason: &str, text: &str, about: &str) {
        let about_clipped: String = about.chars().take(1200).collect();
        let guard = self.conn.lock();
        let _ = guard.execute(
            "INSERT INTO unsaid(at, reason, text, about) VALUES(?,?,?,?)",
            params![now_secs(), reason, text, about_clipped],
        );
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
        &self, id: &str, text: &str, at: f64, mut meta: Map<String, Value>,
    ) -> anyhow::Result<(i64, bool)> {
        if id.is_empty() {
            return self.add_event("user", text, "master", Some(at), meta).map(|eid| (eid, true));
        }
        meta.insert("msg_id".into(), json!(id));
        let encoded = serde_json::to_string(&meta)?;
        let conn = self.conn.lock();
        let tx = conn.unchecked_transaction()?;
        let old = tx.query_row(
            "SELECT id,text,json_extract(meta,'$.input_type'),json_extract(meta,'$.content_id') FROM events
             WHERE kind='user' AND json_valid(meta) AND json_extract(meta,'$.msg_id')=?1
             AND json_extract(meta,'$.channel')=json_extract(?2,'$.channel')
             AND json_extract(meta,'$.session') IS json_extract(?2,'$.session') LIMIT 1",
            params![id, encoded],
            |r| Ok((r.get::<_,i64>(0)?, r.get::<_,String>(1)?, r.get::<_,Option<String>>(2)?, r.get::<_,Option<String>>(3)?)),
        ).optional()?;
        if let Some((eid, previous, kind, content)) = old {
            anyhow::ensure!(
                previous == text && kind.as_deref() == meta["input_type"].as_str()
                    && content.as_deref().is_none_or(|old| Some(old) == meta["content_id"].as_str()),
                "message ID reused with different content"
            );
            return Ok((eid, false));
        }
        tx.execute("INSERT INTO events(at,kind,speaker,text,meta) VALUES(?,'user','master',?,?)",
            params![at, text, encoded])?;
        let eid = tx.last_insert_rowid();
        tx.commit()?;
        drop(conn);
        self.notify_changed();
        Ok((eid, true))
    }

    /// Input acceptance and successful generation are different durable facts.
    /// Only the latter is replayable. The reply is not evidence of delivery.
    pub fn message_reply(&self, event_id: i64) -> anyhow::Result<Option<String>> {
        Ok(self.conn.lock().query_row(
            "SELECT outcome FROM message_replies WHERE event_id=?",
            [event_id], |row| row.get(0),
        ).optional()?)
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
        let mut meta_obj = serde_json::from_str::<Map<String, Value>>(&meta_raw).unwrap_or_default();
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

    /// When building a scene for a specific timestamp, constrain time and actual delivery first before selecting recent events.
    /// Other reads still consume by write ID so late events are not skipped by the queue.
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
        let Ok(mut stmt) = conn.prepare(&sql) else { return Vec::new() };
        let Ok(rows) = stmt.query_map(params.as_slice(), event_from_row) else { return Vec::new() };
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
        let mut param_refs: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(3 + owned_strings.len());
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
        let Ok(mut stmt) = conn.prepare(&sql) else { return Vec::new() };
        let Ok(rows) = stmt.query_map(params![after, now, limit as i64], event_from_row) else {
            return Vec::new();
        };
        rows.flatten().collect()
    }

    pub fn verified_owner_event(&self, id: i64) -> Option<EventRow> {
        let sql = format!("SELECT id,at,kind,speaker,text,meta FROM events WHERE id=? AND {OWNER_WORDS}");
        self.conn.lock().query_row(&sql, [id], event_from_row).ok()
    }

    /// Pure SQLite transaction marking a voice transcript misheard and disabling derived rows.
    /// Cross-table domain cascades (daily slices & portrait recheck) run in Layer 3 (`listening`).
    pub(crate) fn mark_misheard_db_rows(&self, source: i64, correction: &EventRow) -> bool {
        let _write = self.memory_write.lock();
        let result = self.with_conn(|conn| -> rusqlite::Result<bool> {
            let tx = conn.unchecked_transaction()?;
            if self.verified_owner_event(correction.id).is_none() {
                return Ok(false);
            }
            let marked = tx.execute(
                "UPDATE events SET meta=json_set(meta,'$.misheard',?1)
                 WHERE id=?2 AND kind='user' AND speaker='master'
                 AND coalesce(json_extract(meta,'$.misheard'),0)=0",
                params![correction.id, source],
            )?;
            if marked != 1 {
                return Ok(false);
            }
            tx.execute(
                "UPDATE threads SET status='closed',updated_at=?1 WHERE status='open' AND source_event_id=?2",
                params![correction.at, source],
            )?;
            tx.execute(
                "UPDATE memories SET valid_until=?1 WHERE source_event_id=?2
                 AND (valid_until IS NULL OR valid_until>?1)",
                params![correction.at, source],
            )?;
            // Correction revokes pending requests and permission-widening proposals, but never lifts active device restrictions.
            tx.execute(
                "UPDATE preferences SET
                    active=CASE WHEN settings_json='{}' THEN 0 ELSE active END,
                    proposal_json=NULL, settings_state=CASE WHEN settings_state IN (0,3) THEN 1 ELSE settings_state END
                 WHERE active=1 AND (source_event_id=?1
                 OR EXISTS (SELECT 1 FROM json_each(CASE WHEN json_valid(source_ids) THEN source_ids ELSE '[]' END)
                            WHERE value=?1))",
                [source],
            )?;
            tx.commit()?;
            Ok(true)
        });
        drop(_write);
        if matches!(result, Ok(true)) {
            self.notify_changed();
            true
        } else {
            false
        }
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

    /// Original text is saved alongside settings. When the model has not yet produced settings, record only the pending text.
    pub fn add_preference(
        &self, content: &str, source_event_id: Option<i64>, at: Option<f64>, replaces: Option<i64>,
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

    pub fn add_quoted_requirement(&self, ids: &[i64], replaces: Option<i64>) -> bool {
        let mut ids = ids.to_vec();
        ids.sort_unstable();
        ids.dedup();
        let Some(content) = self.quoted_events(&ids) else { return false };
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
                [id], |r| r.get::<_,String>(0),
            ) else { return false };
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
            if !matches!(updated, Ok(1)) { return false; }
            Some((id, old))
        } else {
            let inserted = guard.execute(
                "INSERT INTO preferences(kind,content,created_at,source_event_id,settings_json,settings_state,source_ids)
                 SELECT 'preference',?1,?2,?3,COALESCE(?4,'{}'),?5,?6
                 WHERE NOT EXISTS (SELECT 1 FROM preferences WHERE active=1 AND (content=?1 OR source_event_id=?3))",
                params![content,stamp,source_event_id,encoded,state,source_ids],
            );
            if !matches!(inserted, Ok(1)) { return false; }
            None
        };
        drop(guard);
        if let Some((id, old)) = prev {
            if old != content {
                self.note_replacement(&format!("P{id}"), &old, content, Some(stamp));
            }
        }
        self.notify_changed();
        if settings.is_none() { self.request_settings(); }
        true
    }

    /// Only still-active pending items with the same text revision may accept results. Keep the previous effective value on failure.
    pub fn finish_settings(
        &self, row:&PreferenceRow, settings:Option<&Settings>,
    )->bool {
        let (safe,pending)=match settings{
            Some(next)=>{
                let Some(previous)=row.settings.as_ref() else{return false};
                next.stage(previous)
            }
            None=>Default::default(),
        };
        let state=if settings.is_none(){2}else if pending.is_some(){3}else{1};
        let updated=self.conn.lock().execute(
            &format!(
            "UPDATE preferences SET settings_json=COALESCE(?1,settings_json),settings_state=?2,
             settings_at=CASE WHEN ?1 IS NOT NULL THEN created_at ELSE settings_at END,
             proposal_json=?3,her_text=?8 WHERE id=?4 AND created_at=?5 AND content=?6
             AND source_event_id IS ?7 AND active=1 AND settings_state=0
             AND (?2=2 OR ({CURRENT_REQUIREMENT}))"),
            params![safe.map(|s|s.as_json().to_string()),state,pending.map(|s|s.as_json().to_string()),
                    row.id,row.created_at,row.content,row.source_event_id,row.her_text.trim()],
        );
        if !matches!(updated,Ok(1)){return false;}
        self.notify_changed();
        true
    }

    /// Confirmation applies only to the revision currently shown in the UI. Stale receipts must not overwrite later edits, tightenings, or deletions.
    pub fn decide_settings(&self,row:&PreferenceRow,accept:bool)->bool{
        let Some(patch)=&row.proposal else{return false};
        if row.settings_state!=SettingsState::Review{return false;}
        let updated=self.conn.lock().execute(
            "UPDATE preferences SET
             settings_json=CASE WHEN ?1 THEN proposal_json ELSE settings_json END,
             settings_at=CASE WHEN ?1 THEN created_at ELSE settings_at END,
             proposal_json=NULL,
             settings_state=CASE WHEN ?1 OR settings_json IS NOT NULL THEN 1 ELSE 2 END
             WHERE id=?2 AND created_at=?3 AND content=?4 AND source_event_id IS ?5
             AND active=1 AND settings_state=3 AND proposal_json=?6",
            params![accept,row.id,row.created_at,row.content,row.source_event_id,patch.as_json().to_string()],
        );
        if !matches!(updated,Ok(1)){return false;}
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
            let settings = r.get::<_, Option<String>>(6)?.and_then(|raw| {
                serde_json::from_str(&raw).ok()
            });
            let proposal=r.get::<_,Option<String>>(9)?.and_then(|raw|serde_json::from_str(&raw).ok());
            let settings_state = match r.get::<_,i64>(7)? {
                3 if proposal.is_some()=>SettingsState::Review,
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
                settings,proposal,settings_state,settings_at:r.get(8)?,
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

    /// Commit the bridge and its exact history revision as a single unit.
    pub fn commit_episodic_archive(&self, req: &CommitEpisodicArchiveRow<'_>) -> anyhow::Result<()> {
        let entities_json = serde_json::to_string(req.entities)?;
        let threads_json = serde_json::to_string(req.open_threads)?;
        let conn = self.conn.lock();
        let tx = conn.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO episodic_bridges(epoch_id, her_lang, bridge_text, entities, open_threads, cut_event_id, created_at) \
             VALUES(?,?,?,?,?,?,?)",
            params![
                req.epoch_id,
                req.her_lang,
                req.bridge_text,
                entities_json,
                threads_json,
                req.cut_event_id,
                req.now
            ],
        )?;
        tx.execute(
            "INSERT INTO kv(key, value) VALUES('context_epoch_state', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            params![req.epoch_state_json],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn latest_episodic_bridge(&self, her_lang: &str) -> Option<String> {
        let guard = self.conn.lock();
        guard
            .query_row(
                "SELECT bridge_text FROM episodic_bridges WHERE her_lang=? ORDER BY id DESC LIMIT 1",
                [her_lang],
                |r| r.get::<_, String>(0),
            )
            .optional()
            .ok()
            .flatten()
            .filter(|s| !s.trim().is_empty())
    }

    pub fn retry_requirement(&self, id: i64) -> bool {
        let changed = self.conn.lock().execute(
            "UPDATE preferences SET settings_state=0,proposal_json=NULL WHERE id=? AND settings_state IN (2,3) AND active=1", [id]);
        if !matches!(changed,Ok(1)) { return false; }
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
                .execute("UPDATE preferences SET active=0 WHERE id=? AND active=1", [id])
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

    pub fn update_user_understanding(&self, patch: &UserUnderstandingPatch<'_>) -> anyhow::Result<bool> {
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
            let new_ev_json = serde_json::to_string(new_eids).unwrap_or_else(|_| "[]".to_string());
            let new_seen = patch.seen_count.unwrap_or(cur.seen_count).max(1);
            guard.execute(
                "UPDATE user_understanding \
                 SET facet=?, content=?, status=?, evidence_ids=?, seen_count=?, updated_at=? \
                 WHERE id=? AND locked=0",
                params![new_facet, new_content, new_status, new_ev_json, new_seen, patch.now, patch.id],
            )?
        };
        if updated > 0 {
            self.notify_changed();
            Ok(true)
        } else {
            Ok(false)
        }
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
        {
            let conn = self.conn.lock();
            let tx = conn.unchecked_transaction()?;
            let written=tx.execute(
                "UPDATE user_understanding SET facet=?,content=?,status=?,evidence_ids=?,seen_count=?,updated_at=?
                WHERE id=? AND locked=0 AND status!='retired' AND updated_at=?",
                params![merged.facet,merged.content,merged.status,evidence,merged.seen_count,merged.updated_at,keep.id,keep.updated_at])?;
            if written != 1
                || tx.execute(
                    "UPDATE user_understanding SET status='retired',updated_at=?
                WHERE id=? AND locked=0 AND status!='retired' AND updated_at=?",
                    params![merged.updated_at, drop_row.id, drop_row.updated_at],
                )? != 1
            {
                return Ok(false);
            }
            tx.commit()?;
        }
        self.notify_changed();
        Ok(true)
    }

    pub fn evidence_id_exists(&self, eid: &str) -> bool {
        let s = eid.trim();
        let Some(prefix) = s.chars().next() else {
            return false;
        };
        let Ok(num) = s[prefix.len_utf8()..].trim().parse::<i64>() else {
            return false;
        };
        if num <= 0 {
            return false;
        }
        let sql = match prefix.to_ascii_uppercase() {
            'E' => "SELECT 1 FROM events WHERE id=? LIMIT 1",
            'M' => "SELECT 1 FROM memories WHERE id=? LIMIT 1",
            'P' => "SELECT 1 FROM preferences WHERE id=? AND active=1 LIMIT 1",
            _ => return false,
        };
        let guard = self.conn.lock();
        guard.query_row(sql, [num], |r| r.get::<_, i64>(0)).is_ok()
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
                let ev_json = serde_json::to_string(&filtered).unwrap_or_else(|_| "[]".to_string());
                let next_seen = seen_count.min(filtered.len().max(1) as i64).max(1);
                let _ = guard.execute(
                    "UPDATE user_understanding SET evidence_ids=?, seen_count=? WHERE id=? AND locked=0",
                    params![ev_json, next_seen, id],
                );
            }
        }
    }

    /// Bidirectional typed upsert into `memory_links`, keeping `max(weight, new_weight)`.
    pub fn upsert_memory_link_typed(&self, edge: &MemoryLinkWrite<'_>) -> rusqlite::Result<()> {
        if edge.src_id == edge.dst_id || !edge.weight.is_finite() || edge.weight <= 0.0 {
            return Ok(());
        }
        let w = edge.weight.clamp(0.0, 1.0);
        let rel = normalize_rel_type(edge.rel_type);
        let conn = self.conn.lock();
        let guard = conn.unchecked_transaction()?;
        let sql = "INSERT INTO memory_links(src_id, dst_id, weight, rel_type, created_at) \
                   VALUES(?, ?, ?, ?, ?) \
                   ON CONFLICT(src_id, dst_id) DO UPDATE SET \
                   weight = max(weight, excluded.weight), \
                   rel_type = CASE WHEN excluded.weight >= weight THEN excluded.rel_type ELSE rel_type END, \
                   created_at = excluded.created_at";
        guard.execute(sql, params![edge.src_id, edge.dst_id, w, rel, edge.now])?;
        guard.execute(sql, params![edge.dst_id, edge.src_id, w, rel, edge.now])?;
        guard.commit()
    }

    /// Directed typed upsert into `memory_links` (used for directed `"supersedes"` revisions).
    pub fn upsert_directed_memory_link(&self, edge: &MemoryLinkWrite<'_>) -> rusqlite::Result<()> {
        if edge.src_id == edge.dst_id || !edge.weight.is_finite() || edge.weight <= 0.0 {
            return Ok(());
        }
        let w = edge.weight.clamp(0.0, 1.0);
        let rel = normalize_rel_type(edge.rel_type);
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO memory_links(src_id, dst_id, weight, rel_type, created_at) \
             VALUES(?, ?, ?, ?, ?) \
             ON CONFLICT(src_id, dst_id) DO UPDATE SET \
             weight = max(weight, excluded.weight), \
             rel_type = excluded.rel_type, \
             created_at = excluded.created_at",
            params![edge.src_id, edge.dst_id, w, rel, edge.now],
        )?;
        Ok(())
    }

    /// Bidirectional upsert into `memory_links`, keeping `max(weight, new_weight)`.
    pub fn upsert_memory_link(&self, src_id: i64, dst_id: i64, weight: f64, now: f64) -> rusqlite::Result<()> {
        self.upsert_memory_link_typed(&MemoryLinkWrite {
            src_id,
            dst_id,
            weight,
            rel_type: "related",
            now,
        })
    }

    /// Replaces all outgoing/incoming non-`supersedes` `memory_links` for `memory_id` with typed bidirectional edges.
    pub fn replace_memory_links_typed(
        &self,
        memory_id: i64,
        links: &[(i64, f64, &str)],
        now: f64,
    ) -> rusqlite::Result<()> {
        let conn = self.conn.lock();
        let guard = conn.unchecked_transaction()?;
        guard.execute(
            "DELETE FROM memory_links WHERE (src_id=? OR dst_id=?) AND rel_type<>'supersedes'",
            params![memory_id, memory_id],
        )?;
        let sql = "INSERT INTO memory_links(src_id, dst_id, weight, rel_type, created_at) \
                   VALUES(?, ?, ?, ?, ?) \
                   ON CONFLICT(src_id, dst_id) DO UPDATE SET \
                   weight = max(weight, excluded.weight), \
                   rel_type = CASE WHEN rel_type='supersedes' THEN rel_type WHEN excluded.weight >= weight THEN excluded.rel_type ELSE rel_type END, \
                   created_at = excluded.created_at";
        for &(other_id, weight, raw_rel) in links {
            if other_id == memory_id || !weight.is_finite() || weight <= 0.0 {
                continue;
            }
            let w = weight.clamp(0.0, 1.0);
            let rel = normalize_rel_type(raw_rel);
            guard.execute(sql, params![memory_id, other_id, w, rel, now])?;
            guard.execute(sql, params![other_id, memory_id, w, rel, now])?;
        }
        guard.commit()
    }

    /// Replaces all outgoing/incoming `memory_links` for `memory_id` with bidirectional edges.
    pub fn replace_memory_links_for(&self, memory_id: i64, links: &[(i64, f64)], now: f64) -> rusqlite::Result<()> {
        let typed: Vec<(i64, f64, &str)> = links.iter().map(|&(id, w)| (id, w, "related")).collect();
        self.replace_memory_links_typed(memory_id, &typed, now)
    }

    /// Batch-loads adjacent typed `memory_links` edges `(src_id, dst_id, weight, rel_type)` for a set of seed IDs.
    pub fn memory_links_typed_for_seeds(&self, seed_ids: &[i64]) -> Vec<(i64, i64, f64, String)> {
        if seed_ids.is_empty() {
            return Vec::new();
        }
        let mut uniq: Vec<i64> = Vec::with_capacity(seed_ids.len());
        for &id in seed_ids {
            if !uniq.contains(&id) {
                uniq.push(id);
            }
        }
        let marks = vec!["?"; uniq.len()].join(",");
        let sql = format!(
            "SELECT src_id, dst_id, weight, rel_type FROM memory_links WHERE src_id IN ({marks}) OR dst_id IN ({marks})"
        );
        let mut param_refs: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(uniq.len() * 2);
        for id in &uniq {
            param_refs.push(id);
        }
        for id in &uniq {
            param_refs.push(id);
        }
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map(param_refs.as_slice(), |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, f64>(2)?,
                r.get::<_, String>(3)?,
            ))
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    /// Batch-loads adjacent `memory_links` edges `(src_id, dst_id, weight)` for a set of seed IDs.
    pub fn memory_links_for_seeds(&self, seed_ids: &[i64]) -> Vec<(i64, i64, f64)> {
        self.memory_links_typed_for_seeds(seed_ids)
            .into_iter()
            .map(|(s, d, w, _)| (s, d, w))
            .collect()
    }

    /// Atomically applies post-retrieval reconsolidation (REALM):
    /// 1. Refreshes bounded time-decayed `salience_boost`, `recall_count`, and `last_recalled_at` on recalled memories.
    /// 2. Strengthens symmetric co-retrieval edges in `memory_associations` along a bounded asymptotic curve.
    /// 3. Updates `kv["memory_strength"]` inside the exact same SQLite transaction under `memory_write` lock.
    pub fn apply_reconsolidation_tx(
        &self,
        req: &ReconsolidationDbUpdate<'_>,
    ) -> anyhow::Result<ReconsolidationDbStats> {
        let mut uniq: Vec<i64> = Vec::with_capacity(req.memory_ids.len());
        for &id in req.memory_ids {
            if id > 0 && !uniq.contains(&id) {
                uniq.push(id);
            }
        }
        if uniq.is_empty() {
            return Ok(ReconsolidationDbStats::default());
        }
        let eff_gain = if req.feedback_gain.is_finite() {
            req.feedback_gain.clamp(0.0, 2.0)
        } else {
            1.0
        };
        let max_sal = if req.salience_max_boost.is_finite() {
            req.salience_max_boost.clamp(0.01, 2.0)
        } else {
            0.60
        };
        let sal_step = if req.salience_step.is_finite() {
            req.salience_step.clamp(0.0, max_sal)
        } else {
            0.12
        };
        let sal_hl = if req.salience_half_life_secs.is_finite() {
            req.salience_half_life_secs.max(60.0)
        } else {
            7.0 * 86400.0
        };
        let max_w = if req.assoc_max_weight.is_finite() {
            req.assoc_max_weight.clamp(0.01, 1.0)
        } else {
            1.0
        };
        let assoc_step = if req.assoc_step.is_finite() {
            req.assoc_step.clamp(0.0, max_w)
        } else {
            0.22
        };
        let assoc_hl = if req.assoc_half_life_secs.is_finite() {
            req.assoc_half_life_secs.max(60.0)
        } else {
            14.0 * 86400.0
        };
        let str_step = if req.strength_step.is_finite() {
            (req.strength_step * eff_gain).clamp(0.0, 4.0)
        } else {
            0.25
        };
        let str_max = if req.strength_max.is_finite() {
            req.strength_max.clamp(1.0, 16.0)
        } else {
            4.0
        };
        let now = if req.now.is_finite() {
            req.now
        } else {
            now_secs()
        };

        let _write = self.memory_write.lock();
        let stats = {
            let conn = self.conn.lock();
            let tx = conn.unchecked_transaction()?;

            // Update `kv["memory_strength"]` atomically inside the same transaction.
            let prev_kv: Option<String> = tx
                .query_row(
                    "SELECT value FROM kv WHERE key='memory_strength'",
                    [],
                    |r| r.get(0),
                )
                .optional()?;
            let mut strength: HashMap<String, f64> = prev_kv
                .as_deref()
                .and_then(|s| serde_json::from_str(s).ok())
                .unwrap_or_default();
            for &id in &uniq {
                let entry = strength.entry(id.to_string()).or_insert(1.0);
                *entry = ((*entry + str_step).min(str_max) * 1000.0).round() / 1000.0;
            }
            let encoded_strength = serde_json::to_string(&strength)?;
            tx.execute(
                "INSERT INTO kv(key, value) VALUES('memory_strength', ?1) \
                 ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                params![encoded_strength],
            )?;

            let mut valid_ids = Vec::with_capacity(uniq.len());
            let mut out = ReconsolidationDbStats::default();

            for &id in &uniq {
                let row: Option<(f64, Option<f64>, f64)> = tx
                    .query_row(
                        "SELECT salience_boost, last_recalled_at, updated_at FROM memories WHERE id=?1",
                        [id],
                        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                    )
                    .optional()?;
                let Some((prev_sal, last_at, updated_at)) = row else {
                    continue;
                };
                valid_ids.push(id);
                let dt = (now - last_at.unwrap_or(updated_at)).max(0.0);
                let prev_clean = if prev_sal.is_finite() {
                    prev_sal.clamp(0.0, max_sal)
                } else {
                    0.0
                };
                let decayed = prev_clean * 2.0f64.powf(-dt / sal_hl);
                let delta = sal_step * eff_gain * (1.0 - decayed / max_sal).max(0.0);
                let next_sal = (((decayed + delta).clamp(0.0, max_sal)) * 10000.0).round() / 10000.0;
                tx.execute(
                    "UPDATE memories SET salience_boost=?1, recall_count=recall_count+1, last_recalled_at=?2 WHERE id=?3",
                    params![next_sal, now, id],
                )?;
                out.memories_boosted += 1;
                if next_sal > out.max_salience_after {
                    out.max_salience_after = next_sal;
                }
            }

            let pair_cap = req.max_co_recall_ids.max(2).min(valid_ids.len());
            let co_ids = &valid_ids[..pair_cap];
            for i in 0..co_ids.len() {
                for j in (i + 1)..co_ids.len() {
                    let a = co_ids[i];
                    let b = co_ids[j];
                    let prev: Option<(f64, i64, f64)> = tx
                        .query_row(
                            "SELECT weight, co_recall_count, updated_at FROM memory_associations WHERE src_id=?1 AND dst_id=?2",
                            params![a, b],
                            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                        )
                        .optional()?;
                    let (decayed_w, next_count) = match prev {
                        Some((w, cnt, prev_at)) => {
                            let dt = (now - prev_at).max(0.0);
                            let w_clean = if w.is_finite() { w.clamp(0.0, max_w) } else { 0.0 };
                            (w_clean * 2.0f64.powf(-dt / assoc_hl), cnt.saturating_add(1))
                        }
                        None => (0.0, 1),
                    };
                    let delta = assoc_step * eff_gain * (1.0 - decayed_w / max_w).max(0.0);
                    let next_w = (((decayed_w + delta).clamp(0.0, max_w)) * 10000.0).round() / 10000.0;
                    let upsert_sql = "INSERT INTO memory_associations(src_id, dst_id, weight, co_recall_count, updated_at) \
                                      VALUES(?1, ?2, ?3, ?4, ?5) \
                                      ON CONFLICT(src_id, dst_id) DO UPDATE SET \
                                      weight=excluded.weight, co_recall_count=excluded.co_recall_count, updated_at=excluded.updated_at";
                    tx.execute(upsert_sql, params![a, b, next_w, next_count, now])?;
                    tx.execute(upsert_sql, params![b, a, next_w, next_count, now])?;
                    out.association_pairs_updated += 1;
                    if next_w > out.max_edge_weight_after {
                        out.max_edge_weight_after = next_w;
                    }
                }
            }

            tx.commit()?;
            out
        };
        drop(_write);
        if stats.memories_boosted > 0 {
            self.hot_index_gen.fetch_add(1, Ordering::Release);
            self.notify_changed();
        }
        Ok(stats)
    }

    /// Batch-loads 1-hop co-retrieval edges from `memory_associations` originating at `seed_ids`.
    pub fn memory_associations_for_seeds(&self, seed_ids: &[i64]) -> Vec<MemoryAssociationRow> {
        if seed_ids.is_empty() {
            return Vec::new();
        }
        let mut uniq: Vec<i64> = Vec::with_capacity(seed_ids.len());
        for &id in seed_ids {
            if id > 0 && !uniq.contains(&id) {
                uniq.push(id);
            }
        }
        if uniq.is_empty() {
            return Vec::new();
        }
        let marks = vec!["?"; uniq.len()].join(",");
        let sql = format!(
            "SELECT src_id, dst_id, weight, co_recall_count, updated_at \
             FROM memory_associations WHERE src_id IN ({marks}) \
             ORDER BY weight DESC, updated_at DESC, dst_id ASC"
        );
        let param_refs: Vec<&dyn rusqlite::ToSql> = uniq.iter().map(|id| id as &dyn rusqlite::ToSql).collect();
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(&sql) else {
            return Vec::new();
        };
        stmt.query_map(param_refs.as_slice(), |r| {
            Ok(MemoryAssociationRow {
                src_id: r.get(0)?,
                dst_id: r.get(1)?,
                weight: r.get(2)?,
                co_recall_count: r.get(3)?,
                updated_at: r.get(4)?,
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    /// Loads strongest co-retrieval association edges across currently valid, reliable, non-`self`/`felt`
    /// memories for hot-index anchor synthesis.
    pub fn top_memory_associations(&self, now: f64, limit: usize) -> Vec<MemoryAssociationRow> {
        let when = if now.is_finite() { now } else { now_secs() };
        let cap = limit.max(1) as i64;
        let guard = self.conn.lock();
        let Ok(mut stmt) = guard.prepare(
            "SELECT a.src_id, a.dst_id, a.weight, a.co_recall_count, a.updated_at \
             FROM memory_associations a \
             JOIN memories s ON s.id = a.src_id \
               AND s.kind NOT IN ('self', 'felt') \
               AND (s.valid_from IS NULL OR s.valid_from <= ?1) \
               AND (s.valid_until IS NULL OR s.valid_until > ?1) \
               AND (s.source_event_id IS NULL OR NOT EXISTS ( \
                    SELECT 1 FROM events e WHERE e.id = s.source_event_id AND e.kind IN ('user', 'self') \
                    AND (coalesce(json_extract(e.meta,'$.unsure'),0)<>0 \
                      OR coalesce(json_extract(e.meta,'$.misheard'),0)<>0 \
                      OR coalesce(json_extract(e.meta,'$.disputed'),0)<>0))) \
             JOIN memories d ON d.id = a.dst_id \
               AND d.kind NOT IN ('self', 'felt') \
               AND (d.valid_from IS NULL OR d.valid_from <= ?1) \
               AND (d.valid_until IS NULL OR d.valid_until > ?1) \
               AND (d.source_event_id IS NULL OR NOT EXISTS ( \
                    SELECT 1 FROM events e WHERE e.id = d.source_event_id AND e.kind IN ('user', 'self') \
                    AND (coalesce(json_extract(e.meta,'$.unsure'),0)<>0 \
                      OR coalesce(json_extract(e.meta,'$.misheard'),0)<>0 \
                      OR coalesce(json_extract(e.meta,'$.disputed'),0)<>0))) \
             ORDER BY a.weight DESC, a.updated_at DESC, a.src_id ASC, a.dst_id ASC \
             LIMIT ?2",
        ) else {
            return Vec::new();
        };
        stmt.query_map(params![when, cap], |r| {
            Ok(MemoryAssociationRow {
                src_id: r.get(0)?,
                dst_id: r.get(1)?,
                weight: r.get(2)?,
                co_recall_count: r.get(3)?,
                updated_at: r.get(4)?,
            })
        })
        .ok()
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .collect()
    }

    /// Decays stale `memory_associations` weights using half-life and prunes edges below `min_weight`.
    pub fn decay_and_prune_memory_associations(
        &self,
        now: f64,
        half_life_secs: f64,
        min_weight: f64,
    ) -> usize {
        let eff_now = if now.is_finite() { now } else { now_secs() };
        let hl = if half_life_secs.is_finite() {
            half_life_secs.max(60.0)
        } else {
            14.0 * 86400.0
        };
        let floor = if min_weight.is_finite() {
            min_weight.clamp(0.0, 0.5)
        } else {
            0.02
        };
        let _write = self.memory_write.lock();
        let changed = self
            .with_conn(|conn| -> rusqlite::Result<usize> {
                let tx = conn.unchecked_transaction()?;
                let rows: Vec<(i64, i64, f64, f64)> = {
                    let mut stmt = tx.prepare(
                        "SELECT src_id, dst_id, weight, updated_at FROM memory_associations WHERE updated_at < ?1",
                    )?;
                    let collected = stmt
                        .query_map([eff_now], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
                        .filter_map(Result::ok)
                        .collect();
                    collected
                };
                let mut touched = 0usize;
                for (src_id, dst_id, weight, updated_at) in rows {
                    let dt = (eff_now - updated_at).max(0.0);
                    if dt < 3600.0 {
                        continue;
                    }
                    let w_clean = if weight.is_finite() { weight.clamp(0.0, 1.0) } else { 0.0 };
                    let next_w = ((w_clean * 2.0f64.powf(-dt / hl)) * 10000.0).round() / 10000.0;
                    if next_w < floor {
                        touched += tx.execute(
                            "DELETE FROM memory_associations WHERE src_id=?1 AND dst_id=?2",
                            params![src_id, dst_id],
                        )?;
                    } else if (next_w - weight).abs() >= 1e-4 {
                        touched += tx.execute(
                            "UPDATE memory_associations SET weight=?1, updated_at=?2 WHERE src_id=?3 AND dst_id=?4",
                            params![next_w, eff_now, src_id, dst_id],
                        )?;
                    }
                }
                tx.commit()?;
                Ok(touched)
            })
            .unwrap_or(0);
        drop(_write);
        if changed > 0 {
            self.hot_index_gen.fetch_add(1, Ordering::Release);
            self.notify_changed();
        }
        changed
    }

    pub fn load_surprise_state(&self, scope_key: &str) -> Option<SurpriseStateRow> {
        let guard = self.conn.lock();
        guard
            .query_row(
                "SELECT scope_key, momentum, ema_embedding, ema_emotion_peak, ema_valence, sample_count, updated_at \
                 FROM surprise_state WHERE scope_key=?1",
                [scope_key],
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
        let guard = self.conn.lock();
        guard.execute(
            "INSERT INTO surprise_state(scope_key, momentum, ema_embedding, ema_emotion_peak, ema_valence, sample_count, updated_at) \
             VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7) \
             ON CONFLICT(scope_key) DO UPDATE SET \
             momentum=excluded.momentum, ema_embedding=excluded.ema_embedding, \
             ema_emotion_peak=excluded.ema_emotion_peak, ema_valence=excluded.ema_valence, \
             sample_count=excluded.sample_count, updated_at=excluded.updated_at",
            params![
                row.scope_key,
                row.momentum,
                row.ema_embedding,
                row.ema_emotion_peak,
                row.ema_valence,
                row.sample_count,
                row.updated_at,
            ],
        )?;
        Ok(())
    }

    /// Read-only revision stamp combining external SQLite `data_version`, connection-local
    /// `temp.hot_revision` (incremented by triggers on all hot-index source tables), and the
    /// in-process `hot_index_gen` counter. Zero write locks, zero side effects.
    pub fn hot_index_revision(&self) -> (i64, i64, u64) {
        let guard = self.conn.lock();
        let gen = self.hot_index_gen.load(Ordering::Acquire);
        let external: i64 = guard
            .query_row("PRAGMA main.data_version", [], |r| r.get(0))
            .unwrap_or(0);
        let local: i64 = guard
            .query_row("SELECT value FROM temp.hot_revision", [], |r| r.get(0))
            .unwrap_or(0);
        (external, local, gen)
    }

    /// Read-only batch lookup of memory embeddings by ID for consistent cold hot-index hydration.
    pub fn load_memory_embeddings_by_ids(&self, ids: &[i64]) -> HashMap<i64, Vec<u8>> {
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
            "SELECT id, embedding FROM memories WHERE id IN ({marks}) AND embedding IS NOT NULL"
        );
        let param_refs: Vec<&dyn rusqlite::ToSql> = uniq.iter().map(|id| id as &dyn rusqlite::ToSql).collect();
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

    /// Read-only batch lookup of lived-attitude embeddings by ID for consistent cold hot-index hydration.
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
            "SELECT id, embedding FROM lived_attitudes WHERE id IN ({marks}) AND embedding IS NOT NULL"
        );
        let param_refs: Vec<&dyn rusqlite::ToSql> = uniq.iter().map(|id| id as &dyn rusqlite::ToSql).collect();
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

    pub fn save_hot_index(
        &self,
        character_epoch: u64,
        built_at: f64,
        payload_json: &str,
    ) -> anyhow::Result<()> {
        let epoch_i = character_epoch as i64;
        let when = if built_at.is_finite() { built_at } else { now_secs() };
        let guard = self.conn.lock();
        guard.execute(
            "INSERT INTO memory_hot_index(id, character_epoch, built_at, payload_json) \
             VALUES(1, ?1, ?2, ?3) \
             ON CONFLICT(id) DO UPDATE SET \
             character_epoch=excluded.character_epoch, built_at=excluded.built_at, payload_json=excluded.payload_json",
            params![epoch_i, when, payload_json],
        )?;
        Ok(())
    }

    pub fn load_hot_index(&self) -> Option<HotIndexRow> {
        let guard = self.conn.lock();
        guard
            .query_row(
                "SELECT character_epoch, built_at, payload_json FROM memory_hot_index WHERE id=1",
                [],
                |r| {
                    Ok(HotIndexRow {
                        character_epoch: r.get::<_, i64>(0)?.max(0) as u64,
                        built_at: r.get(1)?,
                        payload_json: r.get(2)?,
                    })
                },
            )
            .optional()
            .ok()
            .flatten()
    }

    pub fn clear_hot_index(&self) -> anyhow::Result<()> {
        let guard = self.conn.lock();
        guard.execute("DELETE FROM memory_hot_index WHERE id=1", [])?;
        self.hot_index_gen.fetch_add(1, Ordering::Release);
        Ok(())
    }

    pub fn media_file(&self, name: &str) -> Option<PathBuf> {
        let valid = name.len() == 68
            && (name.ends_with(".jpg") || name.ends_with(".wav"))
            && name[..64].chars().all(|c| matches!(c, '0'..='9' | 'a'..='f'));
        if !valid {
            return None;
        }
        let root = self.media_root.as_ref()?;
        let path = root.join(name);
        path.is_file().then_some(path)
    }

    pub fn media_directory(&self, create: bool) -> Option<PathBuf> {
        let root = self.media_root.as_ref()?;
        if create {
            std::fs::create_dir_all(root).ok()?;
        }
        root.is_dir().then_some(root.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archive_bridge_and_epoch_change_are_atomic() {
        let db = Database::open(":memory:").unwrap();
        let epoch_json = r#"{"epoch_id":7,"tier":"daily131k"}"#;
        let req = CommitEpisodicArchiveRow {
            epoch_state_json: epoch_json,
            epoch_id: 7,
            her_lang: "ja",
            bridge_text: "abc",
            entities: &[],
            open_threads: &[],
            cut_event_id: Some(1),
            now: 100.0,
        };
        let save = || db.commit_episodic_archive(&req);
        db.with_conn(|c| c.execute_batch(
            "CREATE TRIGGER block_epoch BEFORE INSERT ON kv WHEN NEW.key='context_epoch_state'
             BEGIN SELECT RAISE(ABORT,'blocked'); END"
        )).unwrap();
        assert!(save().is_err());
        assert!(db.latest_episodic_bridge("ja").is_none());
        db.with_conn(|c| c.execute_batch("DROP TRIGGER block_epoch")).unwrap();
        save().unwrap();
        assert_eq!(db.latest_episodic_bridge("ja").as_deref(), Some("abc"));
        assert_eq!(db.get_kv("context_epoch_state"), Some(serde_json::from_str(epoch_json).unwrap()));
    }

    #[test]
    fn desktop_recording_gate_is_independent_of_microphone_and_refreshes() {
        use crate::core_types::policy::PreferencePolicy;
        let db = Database::open(":memory:").unwrap();
        let mut cfg = wife_core::config::WifeConfig {
            project_root: Default::default(),
            data_dir: Default::default(),
            logs_dir: Default::default(),
            config_file: Default::default(),
            values: wife_core::config::default_config_map(),
        };
        for (mic, recording) in [(true, false), (true, true), (false, true)] {
            cfg.values.insert("microphone_enabled".into(), json!(mic));
            cfg.values.insert("mic_recordings_enabled".into(), json!(recording));
            db.configure_desktop(&cfg);
            let policy = PreferencePolicy::from_db(&db);
            assert_eq!(policy.mic_enabled, mic);
            assert_eq!(policy.mic_recordings_enabled, mic && recording);
        }
    }

    #[test]
    fn test_evidence_id_exists_rejects_zero_negative_and_accepts_canonical_positive() {
        let db = Database::open(":memory:").unwrap();
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/db.json")).unwrap();
        let e1 = db
            .add_event("user", fx["user_tea"].as_str().unwrap(), "master", Some(1_770_000_000.0), Default::default())
            .unwrap();
        assert!(db.evidence_id_exists(&format!("E{e1}")));
        assert!(db.evidence_id_exists(&format!("e0{e1}")));
        assert!(db.evidence_id_exists(&format!("E+{e1}")));
        assert!(!db.evidence_id_exists("E0"));
        assert!(!db.evidence_id_exists("E-1"));
        assert!(!db.evidence_id_exists("M0"));
        assert!(!db.evidence_id_exists("P-2"));
    }

    #[test]
    fn test_memory_links_bidirectional_max_weight_and_cascade() {
        let db = Database::open(":memory:").unwrap();
        let now = 1_770_000_000.0;
        let m1 = db
            .execute(
                "INSERT INTO memories(kind, content, created_at, updated_at) VALUES('reflected', 'A', ?, ?)",
                &[&now, &now],
            )
            .unwrap();
        let m2 = db
            .execute(
                "INSERT INTO memories(kind, content, created_at, updated_at) VALUES('reflected', 'B', ?, ?)",
                &[&now, &now],
            )
            .unwrap();
        db.upsert_memory_link(m1, m2, 0.62, now).unwrap();
        assert!(db.replace_memory_links_for(m1, &[(i64::MAX, 0.9)], now).is_err());
        assert_eq!(db.memory_links_for_seeds(&[m1]).len(), 2);
        db.upsert_memory_link(m1, m2, 0.55, now + 10.0).unwrap();
        let edges = db.memory_links_for_seeds(&[m1]);
        assert!(edges.iter().any(|&(s, d, w)| s == m1 && d == m2 && (w - 0.62).abs() < 1e-6));
        assert!(edges.iter().any(|&(s, d, w)| s == m2 && d == m1 && (w - 0.62).abs() < 1e-6));

        // Higher weight updates via max(weight, new_weight)
        db.upsert_memory_link(m1, m2, 0.85, now + 20.0).unwrap();
        let edges2 = db.memory_links_for_seeds(&[m2]);
        assert!(edges2.iter().any(|&(s, d, w)| s == m2 && d == m1 && (w - 0.85).abs() < 1e-6));

        // Deleting m1 cascades its links
        let _ = db.execute("DELETE FROM memories WHERE id=?", &[&m1]).unwrap();
        assert!(db.memory_links_for_seeds(&[m2]).is_empty());
    }
}
