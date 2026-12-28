//! Headless character persona and emotion label helpers (zero `egui` dependency).

use serde_json::{json, Map, Value};
use wife_i18n::{his, UiKey};

pub fn mood_label(name: &str, degree: &str) -> String {
    let view = wife_i18n::global().for_lang(his().lang());
    wife_mind::emotions::format_feeling_for_locale(&view, name, degree)
}

pub fn language(_value: &str) -> &'static str {
    "ja"
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PersonaDraft {
    pub summary: String,
    pub tags: Value,
    pub baseline_feeling: Value,
    pub emotion_leanings: Value,
    pub words: [String; 5],
    loaded_words: [String; 5],
}

const WORD_KEYS: [&str; 5] = ["personality", "speech", "fillers", "catchphrases", "self"];

fn string(v: &Value) -> String {
    v.as_str().unwrap_or_default().to_owned()
}

impl PersonaDraft {
    pub fn load(profile: &Value) -> Self {
        let rp = &profile["runtime_persona"];
        let mut tags = rp.get("tags").cloned().unwrap_or(json!({}));
        if tags.is_null() {
            tags = json!({});
        }
        let words = std::array::from_fn(|i| {
            let key = WORD_KEYS[i];
            let v = if key == "self" { &rp[key] } else { &tags[key] };
            v.as_array()
                .map(|a| {
                    a.iter()
                        .map(string)
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .unwrap_or_else(|| string(v))
        });
        Self {
            summary: string(&rp["summary"]),
            tags,
            baseline_feeling: json!(string(&rp["baseline_feeling"])),
            emotion_leanings: rp
                .get("emotion_leanings")
                .cloned()
                .unwrap_or_else(|| json!({})),
            loaded_words: words.clone(),
            words,
        }
    }

    pub fn merge(&self, rp: &mut Map<String, Value>) -> anyhow::Result<()> {
        rp.insert("summary".into(), json!(self.summary.trim()));
        let mut tags = self.tags.clone();
        anyhow::ensure!(
            tags.is_object() && self.emotion_leanings.is_object(),
            "{}",
            his().text(UiKey::ProfileTagFormatError)
        );
        rp.insert("baseline_feeling".into(), self.baseline_feeling.clone());
        rp.insert("emotion_leanings".into(), self.emotion_leanings.clone());
        for (i, key) in WORD_KEYS.iter().enumerate() {
            // Preserve original tag array untouched unless explicitly edited, and split on
            // newlines only so Japanese commas inside tag sentences are never corrupted.
            if self.words[i] == self.loaded_words[i] {
                continue;
            }
            let list: Vec<_> = self.words[i]
                .split('\n')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if *key == "self" {
                rp.insert("self".into(), json!(list));
            } else {
                tags[*key] = json!(list);
            }
        }
        let dest = rp.entry("tags").or_insert(json!({}));
        if dest.is_null() {
            *dest = json!({});
        }
        if let Some(map) = tags.as_object() {
            dest.as_object_mut()
                .ok_or_else(|| anyhow::anyhow!("{}", his().text(UiKey::ProfileTagFormatError)))?
                .extend(map.clone());
        }
        Ok(())
    }
}
