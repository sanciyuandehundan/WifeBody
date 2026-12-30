use crate::config::{resolve_project_path, WifeConfig};
use serde_json::Value;
use std::path::{Path, PathBuf};
use wife_i18n::Lang;

pub const CHARACTER_SCHEMA_VERSION: u64 = 6;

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
    /// Blank-canvas sentinel character used strictly before the user creates their first companion.
    pub fn blank_canvas() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            address: String::new(),
            initial_address: String::new(),
            intimate_address: String::new(),
            profile: serde_json::json!({}),
            profile_path: PathBuf::new(),
            state_dir: PathBuf::new(),
            voice_dir: PathBuf::new(),
            primary_language: "ja".into(),
        }
    }

    pub fn is_blank(&self) -> bool {
        self.id.trim().is_empty()
    }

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
    if selected.is_empty() {
        anyhow::bail!("no active_character_profile configured");
    }
    let p = PathBuf::from(selected);
    let path = if p.is_absolute() {
        p
    } else {
        config.project_root.join(p)
    };
    if !path.is_file() {
        anyhow::bail!(
            "configured active_character_profile does not exist: {}",
            path.display()
        );
    }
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
    use crate::config::write_text_atomic;
    use serde_json::json;

    #[test]
    fn card_defaults_use_character_language() {
        let workspace = crate::TestWorkspace::new("character_language");
        let root = workspace.path();
        let mut cfg = WifeConfig::load(&root, None).unwrap();
        // Default fresh config starts as a blank canvas with empty active_character_profile.
        assert_eq!(cfg.get_str("active_character_profile"), "");
        assert!(load_character(&cfg).is_err());

        let path = root.join("data/characters/Hana/character_profile.json");
        let profile = json!({"schema_version": 6, "her_lang": "ja", "runtime_persona": {}});
        write_text_atomic(&path, &format!("{}{profile}", crate::text::BOM)).unwrap();
        cfg.values.insert(
            "active_character_profile".into(),
            json!("data/characters/Hana/character_profile.json"),
        );
        let ch = load_character(&cfg).unwrap();
        assert_eq!(ch.primary_language, "ja");
        assert_eq!(ch.address, default_address(Lang::Ja));
        assert_ne!(ch.address, default_address(Lang::Zh));

        // Missing configured active_character_profile fails closed.
        let mut missing_cfg = cfg.clone();
        missing_cfg.values.insert(
            "active_character_profile".into(),
            json!("data/characters/Ghost/character_profile.json"),
        );
        assert!(load_character(&missing_cfg).is_err());
    }
}
