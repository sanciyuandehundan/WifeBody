//! A locale view pins one language and one catalog for the whole render.
//! Obtain a fresh view after switching languages or reloading.
//!
//! ```compile_fail
//! use wife_i18n::*;
//! LocaleContext::default().her().text(UiKey::MainSend);
//! ```
//! ```compile_fail
//! use wife_i18n::*;
//! LocaleContext::default().his().text(PromptKey::CoreIdentity);
//! ```
//! ```compile_fail
//! use wife_i18n::*;
//! let _: UiText = LocaleContext::default().her().text(PromptKey::CoreIdentity);
//! ```
//! ```compile_fail
//! use wife_i18n::*;
//! LocaleContext::default().her().fmt_slot_workout("running");
//! ```

mod catalog;
pub use catalog::I18nError;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::{
    fmt,
    path::Path,
    sync::{
        atomic::{AtomicU8, Ordering},
        Arc, OnceLock,
    },
};

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lang {
    Zh,
    Ja,
    En,
}

impl Lang {
    pub const ALL: [Self; 3] = [Self::Zh, Self::Ja, Self::En];
    pub const fn code(self) -> &'static str {
        catalog::LANGS[self as usize]
    }
    pub fn from_code(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ja" | "jp" | "ja-jp" | "japanese" => Self::Ja,
            "en" | "eng" | "en-us" | "en-gb" | "english" => Self::En,
            _ => Self::Zh,
        }
    }
    pub fn try_from_code(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "zh" | "zh-cn" | "zh-tw" | "zh-hans" | "zh-hant" => Some(Self::Zh),
            "ja" | "jp" | "ja-jp" => Some(Self::Ja),
            "en" | "en-us" | "en-gb" => Some(Self::En),
            _ => None,
        }
    }
    pub fn native_label(self) -> &'static str {
        DATA[UiKey::LanguageNative as usize].patterns[self as usize].0[0]
    }
    pub fn from_alias(raw: &str) -> Self {
        let trimmed = raw.trim();
        if let Some(lang) = Self::try_from_code(trimmed) {
            return lang;
        }
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "japanese" | "jp" => return Self::Ja,
            "english" | "eng" => return Self::En,
            "chinese" => return Self::Zh,
            _ => {}
        }
        for target in [Self::Ja, Self::En, Self::Zh] {
            let key = match target {
                Self::Ja => UiKey::LanguageAliasesJa,
                Self::En => UiKey::LanguageAliasesEn,
                Self::Zh => UiKey::LanguageAliasesZh,
            };
            for view_lang in Self::ALL {
                let s = DATA[key as usize].patterns[view_lang as usize].0[0];
                if s.split('|').any(|alias| trimmed.eq_ignore_ascii_case(alias.trim())) {
                    return target;
                }
            }
        }
        Self::Zh
    }
}

macro_rules! text_type {
    ($name:ident) => {
        #[derive(Clone, Debug, PartialEq, Eq, Hash)]
        pub struct $name(String);
        impl $name {
            pub fn as_str(&self) -> &str {
                &self.0
            }
            pub fn into_string(self) -> String {
                self.0
            }
        }
        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
    };
}
text_type!(PromptText);
text_type!(UiText);

type Pattern = (&'static [&'static str], &'static [usize]);
struct Entry {
    path: &'static str,
    args: &'static [&'static str],
    patterns: [Pattern; 3],
}

include!(concat!(env!("OUT_DIR"), "/locales.rs"));

struct Override {
    hash: String,
    languages: [Vec<catalog::Template>; 3],
}

pub struct LocaleContext {
    her_lang: AtomicU8,
    his_lang: AtomicU8,
    store: RwLock<Option<Arc<Override>>>,
}

impl Default for LocaleContext {
    fn default() -> Self {
        Self::new(Lang::Ja, Lang::Zh)
    }
}

pub fn global() -> &'static LocaleContext {
    static GLOBAL: OnceLock<LocaleContext> = OnceLock::new();
    GLOBAL.get_or_init(LocaleContext::default)
}

pub fn his() -> HisLocale<'static> {
    global().his()
}

pub fn her() -> HerLocale<'static> {
    global().her()
}

impl LocaleContext {
    pub fn new(_her_lang: Lang, his_lang: Lang) -> Self {
        Self {
            her_lang: AtomicU8::new(Lang::Ja as u8),
            his_lang: AtomicU8::new(his_lang as u8),
            store: RwLock::new(None),
        }
    }
    pub fn set_her_lang(&self, _lang: Lang) {
        self.her_lang.store(Lang::Ja as u8, Ordering::Relaxed);
    }
    pub fn set_his_lang(&self, lang: Lang) {
        self.his_lang.store(lang as u8, Ordering::Relaxed);
    }
    pub fn her(&self) -> HerLocale<'_> {
        let _ = self.her_lang.load(Ordering::Relaxed);
        self.for_lang(Lang::Ja)
    }
    pub fn his(&self) -> HisLocale<'_> {
        HisLocale {
            view: self.view(Lang::ALL[self.his_lang.load(Ordering::Relaxed) as usize]),
        }
    }
    /// Explicit prompt language for offline rendering, input analysis and translation.
    pub fn for_lang(&self, lang: Lang) -> HerLocale<'_> {
        HerLocale {
            view: self.view(lang),
        }
    }
    fn view(&self, lang: Lang) -> View<'_> {
        View {
            lang,
            data: DATA,
            store: self.store.read().clone(),
        }
    }
    pub fn reload_from_dir(&self, dir: &Path) -> Result<String, I18nError> {
        let loaded = catalog::load(dir)?;
        catalog::validate(
            "ja",
            DATA.iter().map(|entry| (entry.path, entry.args)),
            &loaded.languages[Lang::Ja as usize],
        )?;
        let languages = loaded
            .languages
            .map(|entries| entries.into_values().collect());
        let hash = loaded.hash;
        *self.store.write() = Some(Arc::new(Override {
            languages,
            hash: hash.clone(),
        }));
        Ok(hash)
    }
    pub fn prompt_locales_hash(&self) -> String {
        self.store
            .read()
            .as_ref()
            .map_or_else(|| PROMPT_LOCALES_BLAKE3.to_owned(), |s| s.hash.clone())
    }
}

struct View<'a> {
    lang: Lang,
    data: &'a [Entry],
    store: Option<Arc<Override>>,
}
pub struct HerLocale<'a> {
    view: View<'a>,
}
pub struct HisLocale<'a> {
    view: View<'a>,
}

impl HerLocale<'_> {
    pub fn lang(&self) -> Lang {
        self.view.lang
    }
    pub fn text(&self, key: PromptKey) -> PromptText {
        PromptText(self.view.render(key as usize, &[]))
    }
    pub fn prompt_locales_hash(&self) -> &str {
        self.view
            .store
            .as_ref()
            .map_or(PROMPT_LOCALES_BLAKE3, |s| s.hash.as_str())
    }
}
impl HisLocale<'_> {
    pub fn lang(&self) -> Lang {
        self.view.lang
    }
    pub fn text(&self, key: UiKey) -> UiText {
        UiText(self.view.render(key as usize, &[]))
    }
    pub fn error(&self, key: ErrKey) -> UiText {
        UiText(self.view.render(key as usize, &[]))
    }
    pub fn subtitle_language_name(&self) -> UiText {
        self.text(match self.lang() {
            Lang::Zh => UiKey::LanguageZh,
            Lang::Ja => UiKey::LanguageJa,
            Lang::En => UiKey::LanguageEn,
        })
    }
    /// Exports every UI and error string template for the active `his_lang` keyed by
    /// `section.key` (e.g. `main.companion`, `spotlight.her_fallback`, `settings.theme_mode`)
    /// so WebView UIs receive 100% localized text with zero hardcoded CJK in web assets.
    pub fn export_ui_catalog(&self) -> std::collections::BTreeMap<String, String> {
        let mut map = std::collections::BTreeMap::new();
        let lang_idx = self.view.lang as usize;
        for (index, entry) in self.view.data.iter().enumerate() {
            if !entry.path.starts_with("ui_") && !entry.path.starts_with("errors.") {
                continue;
            }
            let Some((_, key)) = entry.path.split_once(':') else {
                continue;
            };
            let rendered = if let Some(store) = &self.view.store {
                let t = &store.languages[lang_idx][index];
                let mut out = t.literals[0].clone();
                for (&slot, lit) in t.slots.iter().zip(&t.literals[1..]) {
                    out.push('{');
                    out.push_str(entry.args[slot]);
                    out.push('}');
                    out.push_str(lit);
                }
                out
            } else {
                let (literals, slots) = entry.patterns[lang_idx];
                let mut out = literals[0].to_owned();
                for (&slot, lit) in slots.iter().zip(&literals[1..]) {
                    out.push('{');
                    out.push_str(entry.args[slot]);
                    out.push('}');
                    out.push_str(lit);
                }
                out
            };
            map.insert(key.to_owned(), rendered);
        }
        map
    }
}

impl View<'_> {
    fn render(&self, key: usize, args: &[&str]) -> String {
        let index = self.lang as usize;
        if let Some(store) = &self.store {
            let t = &store.languages[index][key];
            interpolate(&t.literals, &t.slots, args)
        } else {
            let (literals, slots) = self.data[key].patterns[index];
            interpolate(literals, slots, args)
        }
    }
}

fn interpolate(literals: &[impl AsRef<str>], slots: &[usize], args: &[&str]) -> String {
    let mut out = literals[0].as_ref().to_owned();
    for (&slot, literal) in slots.iter().zip(&literals[1..]) {
        out.push_str(args[slot]);
        out.push_str(literal.as_ref());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_embedded_templates_match_reloaded_translations() {
        let embedded = LocaleContext::default();
        let disk = LocaleContext::default();
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locales");
        assert_eq!(disk.reload_from_dir(&path).unwrap(), PROMPT_LOCALES_BLAKE3);
        for lang in Lang::ALL {
            let (a, b) = (embedded.view(lang), disk.view(lang));
            for (index, entry) in DATA.iter().enumerate() {
                let expected = a.render(index, entry.args);
                assert!(!expected.trim().is_empty());
                assert_eq!(
                    expected,
                    b.render(index, entry.args),
                    "{lang:?}/{}",
                    entry.path
                );
            }
        }
    }

    #[test]
    fn protocol_sections_have_the_expected_cardinality() {
        for (section, count) in [
            ("prompt_capabilities.toml:capability.", 19),
            ("prompt_capabilities.toml:body.", 12),
            ("prompt_slots.toml:slot.", 38),
            ("prompt_aux.toml:feeling.", 15),
            ("prompt_aux.toml:aux.", 19),
        ] {
            assert_eq!(
                DATA.iter().filter(|e| e.path.starts_with(section)).count(),
                count,
                "{section}"
            );
        }
    }
}
