//! Typed SQLite storage layer (`storage::db`).
//!
//! Organized by repository domain (`events_repo`, `memory_repo`, `attitudes_repo`,
//! `threads_repo`, `profile_repo`) so every consumer across `wife-mind` and `wife-ui`
//! accesses persistent state through typed methods instead of raw SQL.

pub mod attitudes_repo;
pub mod events_repo;
pub mod memory_repo;
pub mod profile_repo;
pub mod threads_repo;

pub use attitudes_repo::{LivedAttitudeRecord, SurpriseStateRow, UpsertAttitudeRecord};
pub use events_repo::{
    expand_event_window, DesktopPerceptionMatch, EventRow, EventSourceTable, HeldBackInsert,
    MediaPerceptionQuery, NewThought, ThoughtRow, ThoughtSummaryRow, UnsaidRow, VerbatimWindow,
};
pub use memory_repo::{
    ActiveMemorySummary, CommitEpisodicArchiveRow, ConsistentRecallRead, EligibleRecallQuery,
    EmotionPeakDecayParams, ExistingMemoryQuery, ExistingMemorySnapshot, HabituatedDupQuery,
    HotIndexRow, MemoryAssociationRow, MemoryBackfillRow, MemoryEditSnapshot, MemoryEditUpdate,
    MemoryHabituatedUpdate, MemoryInsertRow, MemoryLinkCandidateRow, MemoryLinkWrite,
    MemoryMergeUpdate, MemoryReviseTx, MemorySupersedeSnapshot, ProfileMemoryCursor, RecallDbRow,
    ReconsolidationDbStats, ReconsolidationDbUpdate, SurpriseRetentionUpdate,
};
pub use profile_repo::{
    ActivePreferenceSummary, NarrativeWindowQuery, NewUserUnderstanding, ProfileOp,
    SelfNarrativeRow, UserUnderstandingPatch, UserUnderstandingRow,
};
pub use threads_repo::{
    OpenThreadsQuery, ReflectPlanDb, RescheduleThreadDb, ThreadDbRow, UpsertThreadRow,
};

use crate::core_types::clock::KvStore;
use crate::core_types::policy::PreferenceStore;
use parking_lot::{Mutex, ReentrantMutex};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::ThreadId;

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

/// Excludes expired memories and those derived from unreliable (`unsure`/`misheard`/`disputed`) source events.
pub(super) const VALID_MEMORY_AT: &str =
    "(valid_from IS NULL OR valid_from <= ?) AND (valid_until IS NULL OR valid_until > ?) \
     AND (source_event_id IS NULL OR NOT EXISTS ( \
         SELECT 1 FROM events e WHERE e.id = memories.source_event_id AND e.kind IN ('user','self') \
           AND (coalesce(json_extract(e.meta,'$.unsure'),0) <> 0 \
             OR coalesce(json_extract(e.meta,'$.misheard'),0) <> 0 \
             OR coalesce(json_extract(e.meta,'$.disputed'),0) <> 0)))";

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

fn ensure_column(
    conn: &Connection,
    table: &str,
    column: &str,
    definition: &str,
) -> rusqlite::Result<()> {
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

pub type ChangedCallback = Arc<dyn Fn() + Send + Sync>;

#[derive(Debug, Default, Clone, Copy)]
struct TxNotifyFrame {
    changed: bool,
    requirement_changed: bool,
}

#[derive(Debug, Default)]
struct TxNotifyState {
    owner: Option<ThreadId>,
    frames: Vec<TxNotifyFrame>,
}

pub struct Database {
    pub path: PathBuf,
    media_root: Option<PathBuf>,
    pub(super) conn: ReentrantMutex<Connection>,
    changed: Mutex<Option<ChangedCallback>>,
    requirement_changed: Mutex<Option<ChangedCallback>>,
    tx_notify: Mutex<TxNotifyState>,
    pub(crate) memory_write: ReentrantMutex<()>,
    pub(super) hot_index_gen: AtomicU64,
    tx_savepoint_seq: AtomicU64,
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
    pub fn configure_desktop(&self, cfg: &wife_core::config::WifeConfig) {
        let mut senses = serde_json::Map::new();
        for key in [
            "sees_screen",
            "screen_text_enabled",
            "microphone_enabled",
            "mic_recordings_enabled",
            "voiceprint_check",
            "system_audio_enabled",
            "camera",
            "heart_rate",
            "health_sleep",
            "motion_activity",
            "device_state",
            "location_enabled",
            "asr_language",
            "system_audio_focus_only",
            "doll_carrier",
            "her_life_enabled",
            "her_pc",
            "his_pc_control",
            "her_sandbox_install",
            "addons_acting_allowed",
            "phone_messages_enabled",
            "window_title_redacted",
            "reply_subtitles",
            "voice_subtitles",
            "voice_confirm_before_send",
            "backchannels_enabled",
        ] {
            if let Some(v) = cfg.values.get(key) {
                senses.insert(key.into(), v.clone());
            }
        }
        *self.desktop.write() = DesktopPolicy {
            senses: senses.into(),
            local: true,
            disabled_addons: cfg.get_string_list("disabled_addons"),
            cloud: None,
        };
    }

    pub fn open(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let p = path.as_ref().to_path_buf();
        let is_mem = p.as_os_str() == ":memory:";
        let media_root = if !is_mem {
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent)?;
                let canon = std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
                let stem = p
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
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
            desktop: Default::default(),
            changed: Mutex::new(None),
            requirement_changed: Mutex::new(None),
            tx_notify: Mutex::new(TxNotifyState::default()),
            memory_write: ReentrantMutex::new(()),
            hot_index_gen: AtomicU64::new(1),
            tx_savepoint_seq: AtomicU64::new(1),
        })
    }

    pub fn set_requirement_changed(&self, cb: Option<ChangedCallback>) {
        *self.requirement_changed.lock() = cb;
    }

    pub fn request_settings(&self) {
        {
            let mut state = self.tx_notify.lock();
            if state.owner == Some(std::thread::current().id()) {
                if let Some(frame) = state.frames.last_mut() {
                    frame.requirement_changed = true;
                    return;
                }
            }
        }
        self.fire_requirement_changed_now();
    }

    pub fn set_changed(&self, cb: Option<ChangedCallback>) {
        *self.changed.lock() = cb;
    }

    pub fn notify_changed(&self) {
        {
            let mut state = self.tx_notify.lock();
            if state.owner == Some(std::thread::current().id()) {
                if let Some(frame) = state.frames.last_mut() {
                    frame.changed = true;
                    return;
                }
            }
        }
        self.fire_changed_now();
    }

    fn fire_changed_now(&self) {
        let callback = self.changed.lock().clone();
        if let Some(cb) = callback {
            cb();
        }
    }

    fn fire_requirement_changed_now(&self) {
        let notify = self.requirement_changed.lock().clone();
        if let Some(cb) = notify {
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
            desktop: parking_lot::RwLock::new(self.desktop.read().clone()),
            changed: Mutex::new(None),
            requirement_changed: Mutex::new(None),
            tx_notify: Mutex::new(TxNotifyState::default()),
            memory_write: ReentrantMutex::new(()),
            hot_index_gen: AtomicU64::new(1),
            tx_savepoint_seq: AtomicU64::new(1),
        })
    }

    /// Temporary visibility kept during Stage 2 caller migration; becomes private once all
    /// consumers switch to the typed `storage::db` repository methods.
    pub fn with_conn<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&Connection) -> R,
    {
        let guard = self.conn.lock();
        f(&guard)
    }

    /// Executes `f` inside an atomic SQLite transaction without exposing `rusqlite` types.
    /// Guarantees universal lock order `memory_write -> conn`, supports nested `SAVEPOINT`s,
    /// rolls back automatically on error or panic, and defers `notify_changed()` /
    /// `request_settings()` until strictly AFTER top-level commit and lock release.
    pub fn in_transaction<F, R>(&self, f: F) -> anyhow::Result<R>
    where
        F: FnOnce(&Database) -> anyhow::Result<R>,
    {
        self.run_tx_inner(f)
    }

    pub(super) fn in_rusqlite_tx<F, R>(&self, f: F) -> rusqlite::Result<R>
    where
        F: FnOnce(&Database) -> rusqlite::Result<R>,
    {
        self.run_tx_inner(f)
    }

    fn run_tx_inner<E, F, R>(&self, f: F) -> Result<R, E>
    where
        E: From<rusqlite::Error>,
        F: FnOnce(&Database) -> Result<R, E>,
    {
        struct TxGuard<'a> {
            db: &'a Database,
            conn: parking_lot::ReentrantMutexGuard<'a, Connection>,
            savepoint: Option<String>,
            committed: bool,
        }

        impl Drop for TxGuard<'_> {
            fn drop(&mut self) {
                if self.committed {
                    return;
                }
                if let Some(ref sp) = self.savepoint {
                    let _ = self.conn.execute_batch(&format!(
                        "ROLLBACK TO SAVEPOINT {sp}; RELEASE SAVEPOINT {sp};"
                    ));
                } else {
                    let _ = self.conn.execute_batch("ROLLBACK;");
                }
                let mut state = self.db.tx_notify.lock();
                let _ = state.frames.pop();
                if state.frames.is_empty() {
                    state.owner = None;
                }
            }
        }

        // Universal lock order: ALWAYS `memory_write` BEFORE `conn`.
        // `_write_guard` is declared first so it drops strictly AFTER `TxGuard` (and `conn`).
        let _write_guard = self.memory_write.lock();
        let (out, fire_changed, fire_req) = {
            let conn = self.conn.lock();
            let savepoint = if conn.is_autocommit() {
                conn.execute_batch("BEGIN IMMEDIATE;")?;
                None
            } else {
                let seq = self.tx_savepoint_seq.fetch_add(1, Ordering::Relaxed);
                let sp = format!("wife_sp_{seq}");
                conn.execute_batch(&format!("SAVEPOINT {sp};"))?;
                Some(sp)
            };
            {
                let mut state = self.tx_notify.lock();
                if state.frames.is_empty() {
                    state.owner = Some(std::thread::current().id());
                }
                state.frames.push(TxNotifyFrame::default());
            }
            let mut guard = TxGuard {
                db: self,
                conn,
                savepoint,
                committed: false,
            };
            let out = f(self)?;
            if let Some(ref sp) = guard.savepoint {
                guard
                    .conn
                    .execute_batch(&format!("RELEASE SAVEPOINT {sp};"))?;
            } else {
                guard.conn.execute_batch("COMMIT;")?;
            }
            guard.committed = true;

            let (fire_changed, fire_req) = {
                let mut state = self.tx_notify.lock();
                let popped = state.frames.pop().unwrap_or_default();
                if let Some(parent) = state.frames.last_mut() {
                    parent.changed |= popped.changed;
                    parent.requirement_changed |= popped.requirement_changed;
                    (false, false)
                } else {
                    state.owner = None;
                    (popped.changed, popped.requirement_changed)
                }
            };
            (out, fire_changed, fire_req)
        };
        drop(_write_guard);

        if fire_changed {
            self.fire_changed_now();
        }
        if fire_req {
            self.fire_requirement_changed_now();
        }
        Ok(out)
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

    pub fn delete_kv(&self, key: &str) -> bool {
        let guard = self.conn.lock();
        matches!(guard.execute("DELETE FROM kv WHERE key=?", [key]), Ok(n) if n > 0)
    }

    /// Compare-and-swap update on `kv` (used by `life.rs` so stale invitations are never overwritten).
    pub fn compare_and_swap_kv(&self, key: &str, expected: &Value, next: &Value) -> bool {
        let expected_s = serde_json::to_string(expected).unwrap_or_else(|_| "null".to_string());
        let next_s = serde_json::to_string(next).unwrap_or_else(|_| "null".to_string());
        let guard = self.conn.lock();
        matches!(
            guard.execute(
                "UPDATE kv SET value=?1 WHERE key=?2 AND value=?3",
                params![next_s, key, expected_s],
            ),
            Ok(1)
        )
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
    use serde_json::json;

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
        db.with_conn(|c| {
            c.execute_batch(
                "CREATE TRIGGER block_epoch BEFORE INSERT ON kv WHEN NEW.key='context_epoch_state'
                 BEGIN SELECT RAISE(ABORT,'blocked'); END",
            )
        })
        .unwrap();
        assert!(save().is_err());
        assert!(db.latest_episodic_bridge("ja").is_none());
        db.with_conn(|c| c.execute_batch("DROP TRIGGER block_epoch"))
            .unwrap();
        save().unwrap();
        assert_eq!(db.latest_episodic_bridge("ja").as_deref(), Some("abc"));
        assert_eq!(
            db.get_kv("context_epoch_state"),
            Some(serde_json::from_str(epoch_json).unwrap())
        );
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
            cfg.values
                .insert("mic_recordings_enabled".into(), json!(recording));
            db.configure_desktop(&cfg);
            let policy = PreferencePolicy::from_db(&db);
            assert_eq!(policy.mic_enabled, mic);
            assert_eq!(policy.mic_recordings_enabled, mic && recording);
        }
        // Pure local brain: legacy execution-mode strings never enable cloud state.
        cfg.values
            .insert("cognition_execution_mode".into(), json!("full_cloud"));
        db.configure_desktop(&cfg);
        let snap = db.desktop.read().clone();
        assert!(snap.local);
        assert!(snap.cloud.is_none());
    }

    #[test]
    fn test_evidence_id_exists_rejects_zero_negative_and_accepts_canonical_positive() {
        let db = Database::open(":memory:").unwrap();
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/db.json")).unwrap();
        let e1 = db
            .add_event(
                "user",
                fx["user_tea"].as_str().unwrap(),
                "master",
                Some(1_770_000_000.0),
                Default::default(),
            )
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
        assert!(edges
            .iter()
            .any(|&(s, d, w)| s == m1 && d == m2 && (w - 0.62).abs() < 1e-6));
        assert!(edges
            .iter()
            .any(|&(s, d, w)| s == m2 && d == m1 && (w - 0.62).abs() < 1e-6));

        db.upsert_memory_link(m1, m2, 0.85, now + 20.0).unwrap();
        let edges2 = db.memory_links_for_seeds(&[m2]);
        assert!(edges2
            .iter()
            .any(|&(s, d, w)| s == m2 && d == m1 && (w - 0.85).abs() < 1e-6));

        let _ = db
            .execute("DELETE FROM memories WHERE id=?", &[&m1])
            .unwrap();
        assert!(db.memory_links_for_seeds(&[m2]).is_empty());
    }

    #[test]
    fn kv_delete_and_compare_and_swap_work_atomically() {
        let db = Database::open(":memory:").unwrap();
        let v1 = json!({"topic": "coffee", "considered_at": null});
        let v2 = json!({"topic": "coffee", "considered_at": 123.0});
        db.set_kv("life:test", &v1);
        assert!(!db.compare_and_swap_kv("life:test", &v2, &v1));
        assert!(db.compare_and_swap_kv("life:test", &v1, &v2));
        assert_eq!(db.get_kv("life:test"), Some(v2));
        assert!(db.delete_kv("life:test"));
        assert!(!db.delete_kv("life:test"));
        assert!(db.get_kv("life:test").is_none());
    }

    #[test]
    fn in_transaction_commits_rolls_back_and_supports_nested_savepoints() {
        let db = Database::open(":memory:").unwrap();

        // Rollback on top-level Err
        let err_res: anyhow::Result<()> = db.in_transaction(|tx_db| {
            tx_db.set_kv("tx_outer_fail", &json!(1));
            anyhow::bail!("abort outer");
        });
        assert!(err_res.is_err());
        assert!(db.get_kv("tx_outer_fail").is_none());

        // Nested savepoint rollback preserves outer writes without deadlock
        db.in_transaction(|outer_db| {
            outer_db.set_kv("tx_outer_ok", &json!("kept"));
            let inner: anyhow::Result<()> = outer_db.in_transaction(|inner_db| {
                inner_db.set_kv("tx_inner_fail", &json!("reverted"));
                anyhow::bail!("abort inner");
            });
            assert!(inner.is_err());
            assert!(outer_db.get_kv("tx_inner_fail").is_none());
            outer_db.in_transaction(|inner_ok| {
                inner_ok.set_kv("tx_inner_ok", &json!("committed"));
                Ok(())
            })?;
            Ok(())
        })
        .unwrap();
        assert_eq!(db.get_kv("tx_outer_ok"), Some(json!("kept")));
        assert!(db.get_kv("tx_inner_fail").is_none());
        assert_eq!(db.get_kv("tx_inner_ok"), Some(json!("committed")));
    }

    #[test]
    fn in_transaction_supports_nested_repo_txs_and_panic_rollback() {
        let db = Database::open(":memory:").unwrap();
        let now = 1_770_000_000.0;
        let m1 = db
            .insert_daily_slice_memory("experience", "coffee", now, None)
            .unwrap();
        let m2 = db
            .insert_daily_slice_memory("experience", "book", now + 1.0, None)
            .unwrap();

        // Nested repo transactions inside in_transaction (links, revise, reconsolidation)
        let revised_id = db
            .in_transaction(|tx_db| {
                tx_db.upsert_memory_link(m1, m2, 0.75, now + 2.0)?;
                let rev = tx_db
                    .revise_memory_tx(&MemoryReviseTx {
                        old_id: m1,
                        kind: "experience",
                        new_content: "hot coffee",
                        now: now + 3.0,
                        source_event_id: None,
                        source_event_ids_json: "[]",
                        embedding: None,
                        source_channel: "daily_slices",
                        scene_context: "",
                        emotion_peak: 0.2,
                        emotion_name: "",
                        felt_note: "",
                        entities_json: "[]",
                        trigger_cues: "",
                    })?
                    .expect("revise succeeds");
                let stats = tx_db.reinforce_associations_tx(&ReconsolidationDbUpdate {
                    memory_ids: &[rev, m2],
                    assoc_step: 0.25,
                    assoc_max_weight: 1.0,
                    assoc_half_life_secs: 86400.0,
                    salience_step: 0.1,
                    salience_max_boost: 0.6,
                    salience_half_life_secs: 86400.0,
                    strength_step: 0.2,
                    strength_max: 4.0,
                    feedback_gain: 1.0,
                    max_co_recall_ids: 6,
                    now: now + 4.0,
                })?;
                assert_eq!(stats.association_pairs_updated, 1);
                Ok(rev)
            })
            .unwrap();
        assert_eq!(db.memory_links_for_seeds(&[m1]).len(), 2);
        assert_eq!(db.memory_associations_for_seeds(&[revised_id]).len(), 1);

        // Top-level panic triggers automatic rollback
        let top_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = db.in_transaction(|tx_db| -> anyhow::Result<()> {
                tx_db.set_kv("panic_top", &json!("should_rollback"));
                panic!("boom top");
            });
        }));
        assert!(top_panic.is_err());
        assert!(db.get_kv("panic_top").is_none());

        // Nested savepoint panic rolls back ONLY inner savepoint; outer commits cleanly
        db.in_transaction(|outer| {
            outer.set_kv("panic_outer_kept", &json!("kept"));
            let inner_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = outer.in_transaction(|inner| -> anyhow::Result<()> {
                    inner.set_kv("panic_inner_reverted", &json!("reverted"));
                    panic!("boom inner");
                });
            }));
            assert!(inner_panic.is_err());
            assert!(outer.get_kv("panic_inner_reverted").is_none());
            Ok(())
        })
        .unwrap();
        assert_eq!(db.get_kv("panic_outer_kept"), Some(json!("kept")));
        assert!(db.get_kv("panic_inner_reverted").is_none());
    }

    #[test]
    fn deferred_notifications_fire_once_after_commit_with_locks_released_and_never_on_rollback_or_panic() {
        use std::sync::atomic::AtomicUsize;

        let db = Arc::new(Database::open(":memory:").unwrap());
        let changed_count = Arc::new(AtomicUsize::new(0));
        let req_count = Arc::new(AtomicUsize::new(0));
        let observed_count = Arc::new(AtomicUsize::new(0));

        let db_cb = Arc::clone(&db);
        let cc = Arc::clone(&changed_count);
        let oc = Arc::clone(&observed_count);
        db.set_changed(Some(Arc::new(move || {
            cc.fetch_add(1, Ordering::SeqCst);
            // Callback re-enters DB across thread boundary to prove BOTH memory_write and conn are released!
            let db_bg = Arc::clone(&db_cb);
            let n = std::thread::spawn(move || {
                let _w = db_bg.memory_write.lock();
                db_bg.list_active_memories(1_770_000_100.0, 10).len()
            })
            .join()
            .expect("background lock check must not deadlock");
            oc.store(n, Ordering::SeqCst);
        })));
        let rc = Arc::clone(&req_count);
        db.set_requirement_changed(Some(Arc::new(move || {
            rc.fetch_add(1, Ordering::SeqCst);
        })));

        let now = 1_770_000_000.0;

        // 1. Rolled-back transaction fires 0 callbacks
        let _: anyhow::Result<()> = db.in_transaction(|tx_db| {
            let _ = tx_db.insert_daily_slice_memory("experience", "rolled back", now, None)?;
            tx_db.request_settings();
            anyhow::bail!("rollback");
        });
        assert_eq!(changed_count.load(Ordering::SeqCst), 0);
        assert_eq!(req_count.load(Ordering::SeqCst), 0);

        // 2. Panicked transaction fires 0 callbacks
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = db.in_transaction(|tx_db| -> anyhow::Result<()> {
                let _ = tx_db.insert_daily_slice_memory("experience", "panicked", now, None)?;
                tx_db.request_settings();
                panic!("boom");
            });
        }));
        assert_eq!(changed_count.load(Ordering::SeqCst), 0);
        assert_eq!(req_count.load(Ordering::SeqCst), 0);

        // 3. Committed transaction with multiple mutations + aborted inner savepoint fires ONCE strictly AFTER commit
        db.in_transaction(|outer| {
            let _ = outer.insert_daily_slice_memory("experience", "first", now, None)?;
            let _ = outer.insert_daily_slice_memory("experience", "second", now + 1.0, None)?;
            outer.request_settings();
            let _: anyhow::Result<()> = outer.in_transaction(|inner| {
                let _ = inner.insert_daily_slice_memory("experience", "aborted inner", now + 2.0, None)?;
                anyhow::bail!("abort inner");
            });
            // Still 0 while inside outer transaction!
            assert_eq!(changed_count.load(Ordering::SeqCst), 0);
            assert_eq!(req_count.load(Ordering::SeqCst), 0);
            Ok(())
        })
        .unwrap();
        assert_eq!(changed_count.load(Ordering::SeqCst), 1);
        assert_eq!(req_count.load(Ordering::SeqCst), 1);
        assert_eq!(observed_count.load(Ordering::SeqCst), 2);
    }
}
