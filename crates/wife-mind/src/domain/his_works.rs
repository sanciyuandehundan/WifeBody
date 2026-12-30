use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::storage::db::Database;

pub fn header() -> String {
    wife_i18n::his().text(wife_i18n::UiKey::HisWorksHeader).into_string()
}
// Pure ASCII filenames under `data/his_works/`.
pub const RECORD: &str = "his_works_auto.json";
pub const WORKS_FILE: &str = "his_works.txt";
pub const EVERY: f64 = 24.0 * 3600.0;
pub const GAME_MINUTES: i64 = 30;
pub const ADDON_DAYS: usize = 2;

// Work lines use a fixed comment separator. Titles are kept verbatim without guessing game, tool, or watched status from the title.
fn work_key(name: &str) -> Option<String> {
    let name = name.trim();
    (!name.is_empty() && !name.contains('#') && !name.chars().any(char::is_control)).then(|| name.to_owned())
}

pub fn grow(db: &Database, folder: Option<&Path>, today: Option<&str>) -> Result<Vec<String>> {
    let tz_offset_secs = chrono::Local::now().offset().local_minus_utc();
    grow_with_tz(db, folder, today, tz_offset_secs)
}

pub fn grow_with_tz(
    db: &Database,
    folder: Option<&Path>,
    today: Option<&str>,
    tz_offset_secs: i32,
) -> Result<Vec<String>> {
    let offset = chrono::FixedOffset::east_opt(tz_offset_secs)
        .context("invalid timezone offset seconds")?;
    let default_dir = PathBuf::from("data").join("his_works");
    let dir: PathBuf = folder.unwrap_or(&default_dir).to_path_buf();
    let mut found: Vec<(String, String)> = Vec::new();
    let mut played: BTreeMap<String, f64> = BTreeMap::new();
    let mut days: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    db.with_conn(|conn| -> Result<()> {
        let mut stmt = conn.prepare(
            "SELECT at,speaker,meta FROM events WHERE kind='perception' AND json_valid(meta)
            AND ((speaker='watcher' AND json_extract(meta,'$.modality')='game_session')
                OR json_extract(meta,'$.perception_kind')='game') ORDER BY at,id",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((r.get::<_, f64>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?))
        })?;
        let mut visits = BTreeSet::new();
        for row in rows {
            let (at, speaker, raw) = row?;
            let meta: serde_json::Value =
                serde_json::from_str(&raw).context("corrupt perception event meta JSON")?;
            if speaker == "watcher"
                && meta["surface"] == "desktop"
                && meta["modality"] == "game_session"
                && meta.get("addon_id").is_none()
            {
                let (Some(title), Some(process), Some(start), Some(end), Some(secs)) = (
                    meta["title"].as_str().and_then(work_key),
                    meta["process"].as_str(),
                    meta["started"].as_f64(),
                    meta["ended"].as_f64(),
                    meta["duration_s"].as_f64(),
                ) else {
                    continue;
                };
                if !process.is_empty()
                    && (end - at).abs() < 0.001
                    && secs > 0.
                    && secs <= end - start + 0.001
                    && visits.insert((process.to_ascii_lowercase(), start.to_bits(), end.to_bits()))
                {
                    *played.entry(title).or_default() += secs;
                }
            } else if meta["perception_kind"] == "game" {
                if let Some(id) = meta["app_context"]["name"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    if let Some(dt) = chrono::DateTime::from_timestamp(at as i64, 0) {
                        let day = dt.with_timezone(&offset).format("%Y-%m-%d").to_string();
                        days.entry(id.to_ascii_lowercase()).or_default().insert(day);
                    }
                }
            }
        }
        Ok(())
    })?;
    let his = wife_i18n::his();
    for (title, secs) in played {
        let mins = (secs / 60.).floor() as i64;
        if mins >= GAME_MINUTES {
            found.push((
                title,
                his.fmt_his_works_played_mins(mins.max(0) as u32)
                    .into_string(),
            ));
        }
    }

    for (game, seen) in days {
        if seen.len() >= ADDON_DAYS {
            found.push((
                game,
                his.fmt_his_works_addon_days(seen.len() as u32).into_string(),
            ));
        }
    }
    if found.is_empty() {
        return Ok(Vec::new());
    }
    let path = dir.join(WORKS_FILE);
    let record_path = dir.join(RECORD);
    let existing = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    let mut present: BTreeSet<String> =
        existing.lines().filter_map(|l| work_key(l.split('#').next()?)).collect();
    let mut record: BTreeMap<String, String> = match std::fs::read_to_string(&record_path) {
        Ok(s) => serde_json::from_str(&s)
            .with_context(|| format!("parse corrupt {}", record_path.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
        Err(e) => return Err(e).with_context(|| format!("read {}", record_path.display())),
    };
    present.extend(record.values().cloned());

    let today_str = today
        .map(str::to_string)
        .unwrap_or_else(|| chrono::Utc::now().with_timezone(&offset).format("%m-%d").to_string());
    let mut added = Vec::new();
    let mut lines = Vec::new();
    for (work, why) in found {
        let Some(k) = work_key(&work) else { continue };
        if !present.insert(k.clone()) || record.contains_key(&k) {
            continue;
        }
        record.insert(k, work.clone());
        added.push(work.clone());
        lines.push(his.fmt_his_works_auto_line(&today_str, &why, &work).into_string());
    }
    if !lines.is_empty() {
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("create {}", dir.display()))?;
        let header_line = header();
        let nl = if !existing.is_empty() && !existing.ends_with('\n') { "\n" } else { "" };
        let head = if existing.lines().any(|s| s == header_line) { String::new() } else { format!("{header_line}\n") };
        let chunk = format!("{nl}{head}{}\n", lines.join("\n"));
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("open {}", path.display()))?;
        file.write_all(chunk.as_bytes())
            .with_context(|| format!("write {}", path.display()))?;
        let json_str = serde_json::to_string_pretty(&record)?;
        std::fs::write(&record_path, json_str)
            .with_context(|| format!("write {}", record_path.display()))?;
    }

    Ok(added)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_verified_observed_game_seconds_accumulate() {
        let db = Database::open(":memory:").unwrap();
        let folder = std::env::temp_dir().join(format!("works-observed-{}", std::process::id()));
        let observe = |start: f64, length: f64, speaker: &str, title: &str| {
            let meta = json!({"modality":"game_session","surface":"desktop","started":start,"ended":start+length,
                "duration_s":length,"title":title,"process":"app.exe"});
            db.add_event("perception", "", speaker, Some(start + length), meta.as_object().unwrap().clone())
                .unwrap();
        };
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/his_works.json")).unwrap();
        db.add_event(
            "perception",
            fx["ended_session"].as_str().unwrap(),
            "watcher",
            Some(0.),
            json!({"title":"X"}).as_object().unwrap().clone(),
        )
        .unwrap();
        observe(1., 901.25, "watcher", "G");
        observe(1., 901.25, "watcher", "G");
        observe(1000., 898.5, "watcher", "G");
        observe(2000., 3000., "addon", "A");
        observe(5000., 3000., "watcher", "B\nC");
        assert!(grow(&db, Some(&folder), None).unwrap().is_empty());
        observe(9000., 0.25, "watcher", "G");
        assert_eq!(grow(&db, Some(&folder), None).unwrap(), vec!["G"]);
        let list = folder.join(WORKS_FILE);
        std::fs::write(&list, "").unwrap();
        assert!(grow(&db, Some(&folder), None).unwrap().is_empty());
        // Corrupt record JSON must fail closed instead of silently returning empty.
        std::fs::write(folder.join(RECORD), "{not-valid-json").unwrap();
        assert!(grow(&db, Some(&folder), None).is_err());
        std::fs::remove_file(list).unwrap();
        std::fs::remove_file(folder.join(RECORD)).unwrap();
        std::fs::remove_dir(folder).unwrap();
    }

    #[test]
    fn test_grow_with_tz_deterministic_calendar_day_boundary() {
        let db = Database::open(":memory:").unwrap();
        // 2026-12-09T15:30:00Z = 2026-12-09 23:30 +08:00
        // 2026-12-09T16:30:00Z = 2026-12-10 00:30 +08:00
        // Under UTC+0 both timestamps fall on 2026-12-09 (1 day -> below ADDON_DAYS=2).
        // Under UTC+8 they span 2026-12-09 and 2026-12-10 (2 days -> triggers the localized Minecraft title).
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/his_works.json")).unwrap();
        let playing = fx["playing_minecraft"].as_str().unwrap();
        let t1 = 1_796_830_200.0;
        let t2 = 1_796_833_800.0;
        let mut meta = serde_json::Map::new();
        meta.insert("perception_kind".into(), json!("game"));
        meta.insert("app_context".into(), json!({"name": "Minecraft"}));
        db.add_event("perception", playing, "", Some(t1), meta.clone()).unwrap();
        db.add_event("perception", playing, "", Some(t2), meta).unwrap();

        let dir_utc = std::env::temp_dir().join(format!("wife_his_works_utc_{}", std::process::id()));
        let dir_cn = std::env::temp_dir().join(format!("wife_his_works_cn_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir_utc);
        let _ = std::fs::remove_dir_all(&dir_cn);

        let added_utc = grow_with_tz(&db, Some(&dir_utc), Some("12-10"), 0).unwrap();
        assert!(added_utc.is_empty(), "UTC+0 should see 1 day, got: {added_utc:?}");

        let added_cn = grow_with_tz(&db, Some(&dir_cn), Some("12-10"), 8 * 3600).unwrap();
        assert_eq!(added_cn, vec!["minecraft".to_string()]);

        let _ = std::fs::remove_dir_all(&dir_utc);
        let _ = std::fs::remove_dir_all(&dir_cn);
    }
}
