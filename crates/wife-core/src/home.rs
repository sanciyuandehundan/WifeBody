//! Single source of truth for the portable `Wife.exe` runtime layout.
//!
//! Resolution priority:
//!   1. CLI `--home <dir>`
//!   2. Environment variable `WIFE_HOME`
//!   3. Parent directory of `std::env::current_exe()`
//!
//! Never falls back to `std::env::current_dir()` or `CARGO_MANIFEST_DIR`.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct AppHome {
    root: PathBuf,
    extra_model_dirs: Vec<PathBuf>,
}

impl AppHome {
    pub fn resolve(cli_home: Option<&Path>) -> Result<Self> {
        let root = if let Some(p) = cli_home {
            p.to_path_buf()
        } else if let Ok(v) = std::env::var("WIFE_HOME") {
            let trimmed = v.trim();
            if trimmed.is_empty() {
                Self::exe_dir()?
            } else {
                PathBuf::from(trimmed)
            }
        } else {
            Self::exe_dir()?
        };
        let extra_model_dirs = std::env::var("WIFE_EXTRA_MODEL_DIRS")
            .ok()
            .map(|s| {
                std::env::split_paths(&s)
                    .filter(|p| !p.as_os_str().is_empty())
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self {
            root,
            extra_model_dirs,
        })
    }

    pub fn from_root(root: impl Into<PathBuf>) -> Self {
        let extra_model_dirs = std::env::var("WIFE_EXTRA_MODEL_DIRS")
            .ok()
            .map(|s| {
                std::env::split_paths(&s)
                    .filter(|p| !p.as_os_str().is_empty())
                    .collect()
            })
            .unwrap_or_default();
        Self {
            root: root.into(),
            extra_model_dirs,
        }
    }

    fn exe_dir() -> Result<PathBuf> {
        let exe = std::env::current_exe().context("failed to resolve current_exe path")?;
        exe.parent()
            .map(Path::to_path_buf)
            .context("current_exe has no parent directory")
    }

    /// Idempotent first-launch bootstrap. Dropping `Wife.exe` into any empty folder must succeed.
    pub fn bootstrap(&self) -> Result<()> {
        for dir in [
            self.data_dir(),
            self.characters_dir(),
            self.his_works_dir(),
            self.mobile_data_dir(),
            self.recordings_dir(),
            self.config_dir(),
            self.models_dir(),
            self.models_brains_dir(),
            self.models_asr_dir(),
            self.models_tts_dir(),
            self.models_ocr_dir(),
            self.models_vision_dir(),
            self.models_embedding_dir(),
            self.models_foley_dir(),
            self.speakers_dir(),
            self.logs_dir(),
            self.cache_dir(),
            self.addons_dir(),
        ] {
            std::fs::create_dir_all(&dir)
                .with_context(|| format!("failed to create directory {}", dir.display()))?;
        }
        Ok(())
    }

    pub fn with_extra_model_dirs(mut self, dirs: Vec<PathBuf>) -> Self {
        for d in dirs {
            if !self.extra_model_dirs.contains(&d) {
                self.extra_model_dirs.push(d);
            }
        }
        self
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn extra_model_dirs(&self) -> &[PathBuf] {
        &self.extra_model_dirs
    }
    pub fn data_dir(&self) -> PathBuf {
        self.root.join("data")
    }
    pub fn characters_dir(&self) -> PathBuf {
        self.data_dir().join("characters")
    }
    pub fn his_works_dir(&self) -> PathBuf {
        self.data_dir().join("his_works")
    }
    pub fn mobile_data_dir(&self) -> PathBuf {
        self.data_dir().join("mobile")
    }
    pub fn recordings_dir(&self) -> PathBuf {
        self.data_dir().join("recordings")
    }
    pub fn config_dir(&self) -> PathBuf {
        self.root.join("config")
    }
    pub fn config_file(&self) -> PathBuf {
        self.config_dir().join("wife_config.json")
    }
    pub fn models_dir(&self) -> PathBuf {
        self.root.join("models")
    }
    pub fn models_brains_dir(&self) -> PathBuf {
        self.models_dir().join("brains")
    }
    pub fn models_asr_dir(&self) -> PathBuf {
        self.models_dir().join("asr")
    }
    pub fn models_tts_dir(&self) -> PathBuf {
        self.models_dir().join("tts")
    }
    pub fn models_ocr_dir(&self) -> PathBuf {
        self.models_dir().join("ocr")
    }
    pub fn models_vision_dir(&self) -> PathBuf {
        self.models_dir().join("vision_semantic")
    }
    pub fn models_embedding_dir(&self) -> PathBuf {
        self.models_dir().join("embedding")
    }
    pub fn models_foley_dir(&self) -> PathBuf {
        self.models_dir().join("foley")
    }
    pub fn speakers_dir(&self) -> PathBuf {
        self.root.join("speakers")
    }
    pub fn logs_dir(&self) -> PathBuf {
        self.root.join("logs")
    }
    pub fn cache_dir(&self) -> PathBuf {
        self.root.join("cache")
    }
    pub fn addons_dir(&self) -> PathBuf {
        self.root.join("addons")
    }

    /// Resolve a relative model asset path under `<AppHome>/models/<rel>`, then read-only
    /// `extra_model_dirs` (such as a developer's shared read-only model shelf).
    pub fn find_model_path(&self, rel: impl AsRef<Path>) -> Option<PathBuf> {
        let rel = rel.as_ref();
        let local = self.models_dir().join(rel);
        if local.exists() {
            return Some(local);
        }
        for base in &self.extra_model_dirs {
            let cand = base.join(rel);
            if cand.exists() {
                return Some(cand);
            }
        }
        None
    }

    /// All brain manifest search directories (`<AppHome>/models/brains` first, then overlays).
    pub fn brain_search_dirs(&self) -> Vec<PathBuf> {
        let mut out = vec![self.models_brains_dir()];
        for base in &self.extra_model_dirs {
            let cand = base.join("brains");
            if !out.contains(&cand) {
                out.push(cand);
            }
            if !out.contains(base) {
                out.push(base.clone());
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_creates_portable_tree_in_empty_dir() {
        let tmp = std::env::temp_dir().join(format!(
            "wife_home_test_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let home = AppHome::resolve(Some(&tmp)).unwrap();
        home.bootstrap().unwrap();
        for name in ["addons", "cache", "config", "data", "logs", "models", "speakers"] {
            assert!(tmp.join(name).is_dir(), "missing {name}");
        }
        assert!(home.models_brains_dir().is_dir());
        assert!(home.models_asr_dir().is_dir());
        assert!(home.models_vision_dir().ends_with("vision_semantic"));
        assert!(home.models_vision_dir().is_dir());
        assert!(home.data_dir().join("characters").is_dir());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
