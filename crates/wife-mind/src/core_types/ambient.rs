use std::collections::HashMap;
use std::sync::Mutex;

pub const AMBIENT_TTL: f64 = 600.0;

#[derive(Debug, Clone)]
pub struct Sound {
    pub key: String,
    pub text: String,
    pub started_at: f64,
    pub updated_at: f64,
    pub desktop_woken: bool,
}

#[derive(Debug, Default)]
pub struct Ambient {
    sources: Mutex<HashMap<String, Sound>>,
}

impl Ambient {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&self) {
        self.sources.lock().unwrap().clear();
    }

    pub fn clear_source(&self, source: &str) {
        self.sources.lock().unwrap().remove(source);
    }

    fn expire(sources: &mut HashMap<String, Sound>, now: f64) {
        sources.retain(|_, s| now - s.updated_at < AMBIENT_TTL);
    }

    /// Returns `(is_new_key, needs_first_desktop_wake)`.
    pub fn hear(&self, key: &str, text: &str, now: f64, source: &str, desktop: bool) -> (bool, bool) {
        let mut sources = self.sources.lock().unwrap();
        Self::expire(&mut sources, now);
        if sources.get(source).is_some_and(|s| s.updated_at > now) {
            return (false, false);
        }
        let same = sources.values().find(|s| s.key == key && s.updated_at <= now).cloned();
        let woken = same.as_ref().map(|s| s.desktop_woken).unwrap_or(false);
        let started_at = same.as_ref().map(|s| s.started_at).unwrap_or(now);
        sources.insert(
            source.to_string(),
            Sound {
                key: key.to_string(),
                text: text.to_string(),
                started_at,
                updated_at: now,
                desktop_woken: woken,
            },
        );
        let wake = desktop && !woken;
        if wake {
            for s in sources.values_mut() {
                if s.key == key {
                    s.desktop_woken = true;
                }
            }
        }
        (same.is_none(), wake)
    }

    pub fn text(&self, now: f64) -> String {
        let mut sources = self.sources.lock().unwrap();
        Self::expire(&mut sources, now);
        let mut list: Vec<&Sound> = sources.values().filter(|s| s.updated_at <= now).collect();
        list.sort_by(|a, b| a.updated_at.total_cmp(&b.updated_at));
        let mut seen = HashMap::<&str, &str>::new();
        let mut order = Vec::<&str>::new();
        for s in list {
            if !seen.contains_key(s.key.as_str()) {
                order.push(s.key.as_str());
            }
            seen.insert(s.key.as_str(), s.text.as_str());
        }
        order
            .into_iter()
            .filter_map(|k| seen.get(k).copied())
            .collect::<Vec<_>>()
            .join("; ")
    }
}
