use crate::config::{resolve_project_path, write_text_atomic, WifeConfig};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use wife_i18n::Lang;

pub const CHARACTER_SCHEMA_VERSION: u64 = 6;

const BUILTIN_CARD_KEYS: &[&str] = &[
    "schema_version",
    "her_lang",
    "scenario",
    "ui_display",
    "runtime_persona",
    "backchannel_lines",
];

pub fn default_address(lang: Lang) -> String {
    wife_i18n::LocaleContext::new(lang)
        .his()
        .text(wife_i18n::UiKey::ProfileDefaultAddress)
        .into_string()
}

#[derive(Debug, Clone)]
pub struct Character {
    pub id: String,
    pub name: String,
    pub address: String,
    pub initial_address: String,
    pub intimate_address: String,
    pub profile: Value,
    pub profile_path: PathBuf,
    pub state_dir: PathBuf,
    pub voice_dir: PathBuf,
    pub primary_language: String,
}

impl Character {
    pub fn db_path(&self) -> PathBuf {
        self.state_dir.join("wife.db")
    }

    pub fn backchannel_dir(&self) -> PathBuf {
        self.state_dir.join("backchannel_cache")
    }

    pub fn own_memories(&self) -> Vec<String> {
        self.profile
            .get("runtime_persona")
            .and_then(|rp| rp.get("self"))
            .and_then(|s| s.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn her_lang(&self) -> Lang {
        Lang::Ja
    }

    pub fn ui_display_name(&self, lang: Lang) -> &str {
        self.profile
            .get("ui_display")
            .and_then(|u| u.get(lang.code()))
            .and_then(|l| l.get("name"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.name)
    }

    pub fn ui_display_summary(&self, lang: Lang) -> Option<&str> {
        self.profile
            .get("ui_display")
            .and_then(|u| u.get(lang.code()))
            .and_then(|l| l.get("summary"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
    }
}

fn is_missing_or_empty(val: Option<&Value>) -> bool {
    match val {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.trim().is_empty(),
        Some(Value::Array(a)) => a.is_empty(),
        Some(Value::Object(m)) => m.is_empty(),
        _ => false,
    }
}

/// Materializes the internal bootstrap character directory without injecting any stock built-in avatar
/// (character avatars are strictly user-upload only).
pub fn ensure_default_character(home: &crate::home::AppHome) -> anyhow::Result<PathBuf> {
    let default_root = home.characters_dir().join("Wife");
    let state_dir = default_root.join("state");
    std::fs::create_dir_all(&state_dir)?;
    builtin_profile(home.root())
}

pub fn builtin_profile(project_root: &Path) -> anyhow::Result<PathBuf> {
    let default_root = project_root.join("data").join("characters").join("Wife");
    let path = default_root.join("character_profile.json");
    let card: Map<String, Value> =
        serde_json::from_str(crate::embedded_assets::DEFAULT_WIFE_PROFILE_JSON)?;
    let stored: Map<String, Value> = if path.exists() {
        let text = std::fs::read_to_string(&path)?;
        let clean = text.trim_start_matches(crate::text::BOM);
        serde_json::from_str(clean).map_err(|e| {
            anyhow::anyhow!("corrupt character profile {}: {e}", path.display())
        })?
    } else {
        card.clone()
    };
    let mut profile = stored.clone();
    for key in BUILTIN_CARD_KEYS {
        if is_missing_or_empty(profile.get(*key)) {
            if let Some(val) = card.get(*key) {
                profile.insert((*key).to_string(), val.clone());
            }
        }
    }
    if profile != stored || !path.exists() {
        let formatted = serde_json::to_string_pretty(&Value::Object(profile))?;
        write_text_atomic(&path, &formatted)?;
    }
    std::fs::create_dir_all(default_root.join("state"))?;
    Ok(path)
}

pub fn character_avatar_path(profile: &Path, project_root: &Path) -> PathBuf {
    resolve_project_path(profile, project_root)
        .parent()
        .map(|p| p.join("state").join("avatar.png"))
        .unwrap_or_else(|| PathBuf::from("state/avatar.png"))
}

pub fn avatar_picture(profile: &Path, project_root: &Path) -> Option<PathBuf> {
    let path = character_avatar_path(profile, project_root);
    if path.is_file() {
        return Some(path);
    }
    None
}

pub fn load_character(config: &WifeConfig) -> anyhow::Result<Character> {
    let selected = config.get_str("active_character_profile").trim();
    let path = if selected.is_empty() {
        builtin_profile(&config.project_root)?
    } else {
        let p = PathBuf::from(selected);
        let candidate = if p.is_absolute() {
            p
        } else {
            config.project_root.join(p)
        };
        let default_builtin = config
            .project_root
            .join("data")
            .join("characters")
            .join("Wife")
            .join("character_profile.json");
        if !candidate.exists() {
            if candidate == default_builtin {
                builtin_profile(&config.project_root)?
            } else {
                anyhow::bail!(
                    "configured active_character_profile does not exist: {}",
                    candidate.display()
                );
            }
        } else if candidate == default_builtin {
            builtin_profile(&config.project_root)?
        } else {
            candidate
        }
    };
    let text = std::fs::read_to_string(&path)?;
    let profile: Value = serde_json::from_str(text.trim_start_matches(crate::text::BOM))?;
    if let Some(hl) = profile.get("her_lang").and_then(Value::as_str) {
        if wife_i18n::Lang::try_from_code(hl) != Some(Lang::Ja) {
            anyhow::bail!(
                "character profile {} has unsupported her_lang {:?} (strictly \"ja\" only)",
                path.display(),
                hl
            );
        }
    }
    let runtime = profile.get("runtime_persona");
    let dir = path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| config.data_dir.join("characters").join("Wife"));
    let id = dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Wife".to_string());
    let name = runtime
        .and_then(|r| r.get("character_name"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&id)
        .to_string();
    let her_lang = Lang::Ja;
    let primary_language = her_lang.code().to_string();
    let address = runtime
        .and_then(|r| r.get("husband_address"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| default_address(her_lang));
    let initial_address = runtime
        .and_then(|r| r.get("initial_address"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| address.clone());
    let intimate_address = runtime
        .and_then(|r| r.get("intimate_address"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| address.clone());
    let state_dir = dir.join("state");
    std::fs::create_dir_all(&state_dir)?;
    Ok(Character {
        id,
        name,
        address,
        initial_address,
        intimate_address,
        profile,
        profile_path: path,
        state_dir,
        voice_dir: dir.join("voice"),
        primary_language,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "wife_core_char_{}_{}_{}",
            tag,
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn card_defaults_use_character_language() {
        let workspace = crate::TestWorkspace::new("character_language");
        let root = workspace.path();
        let cfg = WifeConfig::load(&root, None).unwrap();
        let path = root.join("data/characters/Wife/character_profile.json");
        let profile = json!({"schema_version": 6, "her_lang": "ja", "runtime_persona": {}});
        write_text_atomic(&path, &format!("{}{profile}", crate::text::BOM)).unwrap();
        let ch = load_character(&cfg).unwrap();
        assert_eq!(ch.primary_language, "ja");
        assert_eq!(ch.address, default_address(Lang::Ja));
        assert_ne!(ch.address, default_address(Lang::Zh));

        // Corrupt JSON fails closed instead of silently overwriting with default card.
        std::fs::write(&path, "{ broken json").unwrap();
        assert!(builtin_profile(&root).is_err());

        // Missing configured non-default active_character_profile fails closed.
        let mut missing_cfg = cfg.clone();
        missing_cfg.values.insert(
            "active_character_profile".into(),
            json!("data/characters/Ghost/character_profile.json"),
        );
        assert!(load_character(&missing_cfg).is_err());
    }

    #[test]
    fn test_builtin_profile_preserves_user_edits_and_fills_missing() {
        let root = temp_root("preserve_edits");
        let template_path = root
            .join("resources")
            .join("characters")
            .join("default_wife")
            .join("character_profile.json");
        let fx: Value =
            serde_json::from_str(include_str!("../tests/fixtures/character_cjk.json")).unwrap();
        let template = fx["template"].clone();
        write_text_atomic(&template_path, &serde_json::to_string_pretty(&template).unwrap())
            .unwrap();

        // First call seeds from builtin template
        let profile_path = builtin_profile(&root).unwrap();
        assert!(profile_path.exists());

        // Simulate user editing name / address / scenario / runtime_persona in profile UI
        // while leaving backchannel_lines missing and schema_version null.
        let edited = fx["edited"].clone();
        write_text_atomic(&profile_path, &serde_json::to_string_pretty(&edited).unwrap()).unwrap();

        // Reload via builtin_profile & load_character: edits must NOT be overwritten
        builtin_profile(&root).unwrap();
        let cfg = WifeConfig::load(&root, None).unwrap();
        let loaded = load_character(&cfg).unwrap();

        assert_eq!(loaded.name, edited["runtime_persona"]["character_name"].as_str().unwrap());
        assert_eq!(loaded.address, edited["runtime_persona"]["husband_address"].as_str().unwrap());
        assert_eq!(loaded.profile["runtime_persona"]["character_name"], edited["runtime_persona"]["character_name"]);
        assert_eq!(loaded.profile["runtime_persona"]["husband_address"], edited["runtime_persona"]["husband_address"]);
        assert_eq!(loaded.profile["scenario"], edited["scenario"]);
        assert_eq!(
            loaded.own_memories(),
            vec![edited["runtime_persona"]["self"][0].as_str().unwrap().to_string()]
        );
        // Missing/null fields are backfilled from compile-time embedded v6 card.
        assert_eq!(loaded.profile["schema_version"], json!(6));
        assert!(loaded.profile["backchannel_lines"].as_array().is_some_and(|a| !a.is_empty()));

        let _ = std::fs::remove_dir_all(&root);
    }
}
