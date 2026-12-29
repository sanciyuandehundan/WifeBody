//! Resolve the former split store before either desktop or runtime creates wife.db.
//! Never merge two independent event ID spaces or overwrite an existing media tree.

use anyhow::{ensure, Context, Result};
use rusqlite::{backup::Backup, Connection, OpenFlags};
use std::fs;
use std::path::Path;

fn nonempty_file(path: &Path) -> Result<bool> {
    if !path.try_exists()? {
        return Ok(false);
    }
    let meta = fs::symlink_metadata(path)?;
    ensure!(meta.is_file(), "Expected a regular file at {}", path.display());
    Ok(meta.len() != 0)
}

fn copy_media(from: &Path, to: &Path) -> Result<()> {
    ensure!(fs::symlink_metadata(from)?.is_dir(), "Invalid media directory {}", from.display());
    fs::create_dir(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let dest = to.join(entry.file_name());
        let ty = entry.file_type()?;
        if ty.is_dir() {
            copy_media(&entry.path(), &dest)?;
        } else {
            ensure!(ty.is_file(), "Cannot import linked media {}", entry.path().display());
            let size = entry.metadata()?.len();
            ensure!(fs::copy(entry.path(), &dest)? == size, "Incomplete media copy");
        }
    }
    Ok(())
}

pub(super) fn prepare(path: &Path) -> Result<()> {
    let state = path.parent().context("Character database requires a directory")?;
    let legacy = state.join("mind.db");
    let media = state.join("media");
    let source = media.join("mind");
    let target = media.join("wife");
    if !nonempty_file(&legacy)? {
        ensure!(
            !nonempty_file(&state.join("mind.db-wal"))?
                && !nonempty_file(&state.join("mind.db-journal"))?
                && (!source.try_exists()? || fs::read_dir(&source)?.next().is_none()),
            "Orphaned mind.db journal or media at {}. Recover it before opening wife.db",
            state.display()
        );
        return Ok(());
    }

    // Serialize concurrent UI and runtime opens. The originals remain a backup,
    // including WAL state. An interrupted copy is never accepted as a new store.
    static IMPORT: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    let _guard = IMPORT.lock();
    if nonempty_file(path)? {
        let current = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        let imported = current.query_row(
            "SELECT EXISTS(SELECT 1 FROM kv WHERE key='imported_mind_db' AND value='true')",
            [],
            |row| row.get::<_, bool>(0),
        ).unwrap_or(false);
        ensure!(
            imported,
            "Independent mind.db and wife.db in {}. Preserve both and reconcile their event IDs and media/mind and media/wife offline",
            state.display()
        );
        return Ok(());
    }
    ensure!(
        !target.try_exists()?
            && !state.join("wife.db-wal").try_exists()?
            && !state.join("wife.db-journal").try_exists()?
            && !state.join("wife.db-shm").try_exists()?,
        "Existing wife.db sidecars or media/wife in {}. Inspect both stores before import",
        state.display()
    );
    let staging = state.join("mind-import");
    fs::create_dir(&staging)
        .with_context(|| format!("Inspect unfinished import at {}", staging.display()))?;
    let snapshot = staging.join("wife.db");
    {
        let old = Connection::open_with_flags(&legacy, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        let mut new = Connection::open(&snapshot)?;
        Backup::new(&old, &mut new)?.run_to_completion(256, std::time::Duration::ZERO, None)?;
        new.execute_batch("PRAGMA journal_mode=DELETE;")?;
        let integrity: String = new.query_row("PRAGMA quick_check", [], |row| row.get(0))?;
        ensure!(integrity == "ok", "Invalid mind.db snapshot: {integrity}");
        new.execute("INSERT INTO kv(key,value) VALUES('imported_mind_db','true')", [])?;
    }
    if source.try_exists()? {
        let staged_media = staging.join("media");
        copy_media(&source, &staged_media)?;
        fs::rename(staged_media, &target)?;
    }
    ensure!(!nonempty_file(path)?, "wife.db appeared during import");
    fs::rename(snapshot, path)?;
    fs::remove_dir(staging)?;
    tracing::warn!(directory = %state.display(), "Imported mind.db and media into wife.db; originals retained as backup");
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::db::Database;
    use serde_json::json;
    use std::fs;

    #[test]
    fn imports_a_live_wal_and_media_once_without_modifying_the_original() {
        let state = std::env::temp_dir().join(format!("store_import_{}", rand::random::<u64>()));
        let old = Database::open(state.join("mind.db")).unwrap();
        old.set_kv("before", &json!(1));
        let media = old.media_directory(true).unwrap();
        let name = format!("{}.jpg", "1".repeat(64));
        fs::write(media.join(&name), b"original").unwrap();
        let path = state.join("wife.db");
        let new = Database::open(&path).unwrap();
        assert_eq!(new.get_kv("before"), Some(json!(1)));
        let file = new.media_file(&name).unwrap();
        assert_eq!(fs::read(&file).unwrap(), b"original");
        fs::write(file, b"new").unwrap();
        new.set_kv("before", &json!(2));
        drop(new);
        assert_eq!(Database::open(&path).unwrap().get_kv("before"), Some(json!(2)));
        assert_eq!(old.get_kv("before"), Some(json!(1)));
        assert_eq!(fs::read(media.join(name)).unwrap(), b"original");
        drop(old);
        fs::remove_dir_all(state).unwrap();
    }

    #[test]
    fn independent_databases_are_left_intact_for_offline_reconciliation() {
        let state = std::env::temp_dir().join(format!("store_conflict_{}", rand::random::<u64>()));
        let path = state.join("wife.db");
        let desktop = Database::open(&path).unwrap();
        let old = Database::open(state.join("mind.db")).unwrap();
        for (db, value) in [(&desktop, "desktop"), (&old, "host")] {
            db.set_kv("tag", &json!(value));
            fs::write(db.media_directory(true).unwrap().join("sample"), value).unwrap();
        }
        let err = Database::open(&path).err().unwrap();
        assert!(err.to_string().contains("Independent mind.db and wife.db"));
        for (db, value) in [(&desktop, "desktop"), (&old, "host")] {
            assert_eq!(db.get_kv("tag"), Some(json!(value)));
            assert_eq!(fs::read_to_string(db.media_directory(false).unwrap().join("sample")).unwrap(), value);
        }
        drop((old, desktop));
        fs::remove_dir_all(state).unwrap();
    }
}
