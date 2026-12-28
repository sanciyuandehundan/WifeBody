use crate::core_types::clock::now_secs;
use crate::domain::presence::{last_presence, playing, PLAYING_HOLD};
use crate::domain::relationship::RelationshipState;
use crate::storage::db::Database;
use chrono::{DateTime, FixedOffset, Local, Timelike};
use parking_lot::{Mutex, ReentrantMutex};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;
use wife_i18n::{HerLocale, PromptKey};

pub use crate::core_types::emotion_constants::{
    canonical_emotion_name, degree_prompt_key, format_feeling_for_locale, half_life_hours,
    normalize_feeling_id, voice_of, FeelingId, AFTERGLOW_HALF_LIFE, AFTERGLOW_RENDER_MIN,
    AROUSED_STATE, AROUSED_USER, CARRIED, DEGREES, FEELINGS, HIGH_AROUSAL_SLEEP_SUPPRESS_MAX,
    HIGH_AROUSAL_SLEEP_SUPPRESS_START, INERTIA_FEELINGS, INERTIA_MAX_SECS, INERTIA_MIN_SECS,
    INERTIA_PEAK_MIN, LET_DOWN, OWN_GLAD, OWN_GLAD_UP_TO, POSTURE_HOLD_SECS, SCARED, SET_BACK,
    SLEEPINESS_RENDER_MIN, THOUGHT_LIFT,
};

pub fn sight_prefix() -> String {
    wife_i18n::global()
        .her()
        .text(PromptKey::EmotionExtraSightPrefix)
        .into_string()
}

pub fn moves_for(feeling: &str) -> &'static [(&'static str, f64)] {
    match feeling {
        "affection" => &[("shy", 0.5), ("happy", 0.4)],
        "intimate" => &[("aroused", 0.65), ("shy", 0.3)],
        "praise" => &[("happy", 0.5)],
        "scold" => &[("aggrieved", 0.35), ("angry", 0.08)],
        "unwell" => &[("worried", 0.3)],
        "spoil" => &[("sad", LET_DOWN)],
        "apology" => &[("happy", 0.45), ("shy", 0.25)],
        _ => &[],
    }
}

pub const DONE_TOOLS: &[&str] = &[
    "note_done",
    "weather",
    "look_up",
    "tell_him",
    "message_phone",
    "calculate",
];
pub const DONE_TOOL_PREFIXES: &[&str] = &["her_pc_", "her_box_", "pc_", "game_"];

#[derive(Debug, Clone, Default)]
pub struct Leanings {
    pub times: HashMap<String, f64>,
    pub carries: String,
}

impl Leanings {
    pub fn is_empty(&self) -> bool {
        self.times.is_empty() && self.carries.is_empty()
    }
}

/// Faithfully reads the character card's canonical v6 `runtime_persona` emotion leaning multipliers.
pub fn leaning(persona: &Value) -> Leanings {
    let mut times = HashMap::new();
    if let Some(map) = persona.get("emotion_leanings").and_then(|v| v.as_object()) {
        for (k, v) in map {
            if let (Some(id), Some(m)) = (FeelingId::from_card_or_ascii(k), v.as_f64()) {
                if m.is_finite() && m >= 0.0 {
                    times.insert(id.as_str().to_string(), m);
                }
            }
        }
    }
    let carries = persona
        .get("baseline_feeling")
        .and_then(|v| v.as_str())
        .and_then(FeelingId::from_card_or_ascii)
        .map(|id| id.as_str().to_string())
        .unwrap_or_default();
    Leanings { times, carries }
}

pub fn local_tz_offset_secs() -> i32 {
    Local::now().offset().local_minus_utc()
}

pub fn local_hour_with_tz(now: f64, tz_offset_secs: i32) -> f64 {
    let secs = now as i64;
    let fallback = FixedOffset::east_opt(local_tz_offset_secs())
        .unwrap_or_else(|| FixedOffset::east_opt(0).unwrap());
    let offset = FixedOffset::east_opt(tz_offset_secs).unwrap_or(fallback);
    let dt = DateTime::from_timestamp(secs, 0)
        .map(|u| u.with_timezone(&offset))
        .unwrap_or_else(|| Local::now().with_timezone(&offset));
    dt.hour() as f64 + dt.minute() as f64 / 60.0
}

fn sleepy_with_tz(now: f64, tz_offset_secs: i32) -> f64 {
    let hour = local_hour_with_tz(now, tz_offset_secs);
    let late = (hour - 23.0).rem_euclid(24.0);
    if late <= 4.0 {
        0.15 * late
    } else if late <= 6.0 {
        0.6
    } else {
        (0.3 * (8.0 - late)).max(0.0)
    }
}

fn grow(hours: f64, half: f64) -> f64 {
    1.0 - 2.0f64.powf(-hours.max(0.0) / half)
}

fn clamp01(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

fn glad(v: &mut HashMap<String, f64>, by: f64) {
    let key = FeelingId::Happy.as_str();
    let cur = *v.get(key).unwrap_or(&0.0);
    v.insert(key.to_string(), cur.max((cur + by).min(OWN_GLAD_UP_TO)));
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviewEntry {
    pub at: f64,
    pub changes: HashMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmotionsState {
    pub values: HashMap<String, f64>,
    pub updated_at: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seen_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub let_down_by: Option<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heard_events: Vec<i64>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub heard_previews: HashMap<String, PreviewEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_impulse: Option<(String, f64, f64)>,
}

impl Default for EmotionsState {
    fn default() -> Self {
        let mut values = HashMap::new();
        for f in FEELINGS {
            values.insert(f.to_string(), 0.0);
        }
        Self {
            values,
            updated_at: 0.0,
            seen_at: None,
            let_down_by: None,
            heard_events: Vec::new(),
            heard_previews: HashMap::new(),
            thought_impulse: None,
        }
    }
}

pub struct Emotions {
    pub db: Arc<Database>,
    pub own: Arc<dyn Fn() -> bool + Send + Sync>,
    pub lean: Arc<dyn Fn() -> Leanings + Send + Sync>,
    tz_offset_secs: Option<i32>,
    lock: ReentrantMutex<()>,
    state: Mutex<EmotionsState>,
}

impl Emotions {
    pub fn new(
        db: Arc<Database>,
        own: Arc<dyn Fn() -> bool + Send + Sync>,
        lean: Arc<dyn Fn() -> Leanings + Send + Sync>,
    ) -> Self {
        let state = db
            .get_kv("emotions")
            .and_then(|v| serde_json::from_value::<EmotionsState>(v).ok())
            .unwrap_or_default();
        Self {
            db,
            own,
            lean,
            tz_offset_secs: None,
            lock: ReentrantMutex::new(()),
            state: Mutex::new(state),
        }
    }

    pub fn with_tz_offset(mut self, tz_offset_secs: i32) -> Self {
        self.tz_offset_secs = Some(tz_offset_secs);
        self
    }

    pub fn set_tz_offset(&mut self, tz_offset_secs: i32) {
        self.tz_offset_secs = Some(tz_offset_secs);
    }

    fn effective_tz_offset_secs(&self) -> i32 {
        self.tz_offset_secs.unwrap_or_else(local_tz_offset_secs)
    }

    pub fn clone_for_db(&self, db: Arc<Database>) -> Self {
        let state_copy = self.state.lock().clone();
        Self {
            db,
            own: self.own.clone(),
            lean: self.lean.clone(),
            tz_offset_secs: self.tz_offset_secs,
            lock: ReentrantMutex::new(()),
            state: Mutex::new(state_copy),
        }
    }

    fn decayed(&self, now: f64) -> HashMap<String, f64> {
        let s = self.state.lock();
        let hours = ((now - s.updated_at).max(0.0)) / 3600.0;
        let mut v = HashMap::with_capacity(FEELINGS.len());
        for f in FEELINGS {
            let base = *s.values.get(f).unwrap_or(&0.0);
            v.insert(f.to_string(), base * 2.0f64.powf(-hours / half_life_hours(f)));
        }
        let lean = (self.lean)();
        if let Some(id) = normalize_feeling_id(&lean.carries) {
            let key = id.as_str().to_string();
            let cur = *v.get(&key).unwrap_or(&0.0);
            v.insert(key, cur.max(CARRIED));
        }
        v
    }

    fn leaned(
        &self,
        before: &HashMap<String, f64>,
        after: &HashMap<String, f64>,
    ) -> HashMap<String, f64> {
        let lean = (self.lean)();
        let mut out = HashMap::with_capacity(after.len());
        for (k, &val) in after {
            let b = *before.get(k).unwrap_or(&0.0);
            if let Some(&t) = lean.times.get(k) {
                if val > b {
                    out.insert(k.clone(), b + (val - b) * t);
                    continue;
                }
            }
            out.insert(k.clone(), val);
        }
        out
    }

    fn absence(&self, now: f64) -> HashMap<String, f64> {
        self.absence_for_stage(2, now)
    }

    pub fn absence_for_stage(&self, stage: u8, now: f64) -> HashMap<String, f64> {
        let s = self.state.lock();
        let Some(mut since) = s.seen_at else {
            return HashMap::new();
        };
        drop(s);
        if !last_presence(&self.db, now).1 && playing(&self.db, now) {
            since = since.max(now.min(since + PLAYING_HOLD));
        }

        let scale = if stage <= 1 { 2.5 } else { 1.0 };
        let hours = (now - since) / 3600.0;
        let mut m = HashMap::new();
        m.insert(FeelingId::Longing.as_str().to_string(), grow(hours, 6.0 * scale));
        m.insert(FeelingId::Anxious.as_str().to_string(), 0.0);
        m.insert(FeelingId::Scared.as_str().to_string(), 0.0);
        m
    }

    pub fn values(&self, now: Option<f64>) -> HashMap<String, f64> {
        self.values_for_stage(2, now)
    }

    pub fn values_for_stage(&self, stage: u8, now: Option<f64>) -> HashMap<String, f64> {
        self.values_for_stage_with_tz(stage, now, self.effective_tz_offset_secs())
    }

    pub fn values_typed(
        &self,
        stage: u8,
        now: Option<f64>,
        tz_offset_secs: i32,
    ) -> HashMap<FeelingId, f64> {
        self.values_for_stage_with_tz(stage, now, tz_offset_secs)
            .into_iter()
            .filter_map(|(k, v)| FeelingId::from_ascii_id(&k).map(|id| (id, v)))
            .collect()
    }

    pub fn values_for_stage_with_tz(
        &self,
        stage: u8,
        now: Option<f64>,
        tz_offset_secs: i32,
    ) -> HashMap<String, f64> {
        let now = now.unwrap_or_else(now_secs);
        let mut v = self.decayed(now);
        let mut rises: HashMap<String, f64> = FEELINGS
            .iter()
            .map(|f| ((*f).to_string(), 0.0))
            .collect();
        for (k, val) in self.absence_for_stage(stage, now) {
            rises.insert(k, val);
        }
        *rises.get_mut(FeelingId::Sleepy.as_str()).unwrap() += sleepy_with_tz(now, tz_offset_secs);
        let lean = (self.lean)();
        if !lean.is_empty() {
            let zeros: HashMap<String, f64> = FEELINGS
                .iter()
                .map(|f| ((*f).to_string(), 0.0))
                .collect();
            rises = self.leaned(&zeros, &rises);
        }
        for (k, extra) in rises {
            *v.entry(k).or_insert(0.0) += extra;
        }
        if (self.own)() {
            let imp = self.state.lock().thought_impulse.clone();
            if let Some((name, at, mut lift)) = imp {
                if now >= at {
                    lift *= 2.0f64.powf(-(now - at) / 300.0);
                    let cur = *v.get(&name).unwrap_or(&0.0);
                    let cap = (0.90 - cur).max(0.0);
                    *v.entry(name).or_insert(0.0) += lift.min(cap);
                }
            }
        }
        // High arousal suppresses mild physiological sleepiness (severe late-night sleepiness can still show through).
        let aroused = v.get(FeelingId::Aroused.as_str()).copied().unwrap_or(0.0);
        if aroused >= HIGH_AROUSAL_SLEEP_SUPPRESS_START {
            let ratio = ((aroused - HIGH_AROUSAL_SLEEP_SUPPRESS_START) / 0.25).clamp(0.0, 1.0);
            let suppress = 0.18 + ratio * (HIGH_AROUSAL_SLEEP_SUPPRESS_MAX - 0.18);
            if let Some(sl) = v.get_mut(FeelingId::Sleepy.as_str()) {
                *sl = (*sl - suppress).max(0.0);
            }
        }
        for val in v.values_mut() {
            *val = (clamp01(*val) * 1000.0).round() / 1000.0;
        }
        v
    }

    /// Returns the top 4 `(feeling_ascii_id, degree_ascii_id)` pairs ordered by intensity.
    pub fn mood(&self, now: Option<f64>) -> Vec<(String, String)> {
        self.mood_for_stage(2, now)
    }

    pub fn mood_for_stage(&self, stage: u8, now: Option<f64>) -> Vec<(String, String)> {
        self.mood_for_stage_with_tz(stage, now, self.effective_tz_offset_secs())
    }

    pub fn mood_for_stage_with_tz(
        &self,
        stage: u8,
        now: Option<f64>,
        tz_offset_secs: i32,
    ) -> Vec<(String, String)> {
        let now = now.unwrap_or_else(now_secs);
        let soft = if (self.own)() {
            self.state
                .lock()
                .thought_impulse
                .as_ref()
                .filter(|(_, at, _)| now >= *at && now - *at < 80.0)
                .map(|(n, _, _)| n.clone())
                .unwrap_or_default()
        } else {
            String::new()
        };
        let vals = self.values_for_stage_with_tz(stage, Some(now), tz_offset_secs);
        let mut felt: Vec<(f64, String)> = vals
            .into_iter()
            .filter(|(name, v)| *v >= if *name == soft { 0.10 } else { DEGREES[3].0 })
            .map(|(n, v)| (v, n))
            .collect();
        felt.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.cmp(&a.1))
        });
        felt.into_iter()
            .take(4)
            .map(|(v, name)| {
                let word = DEGREES
                    .iter()
                    .find(|(floor, _)| v >= *floor)
                    .map(|(_, w)| *w)
                    .unwrap_or("slight");
                (name, word.to_string())
            })
            .collect()
    }

    pub fn mood_for_locale(
        &self,
        her: &HerLocale<'_>,
        stage: u8,
        now: Option<f64>,
        tz_offset_secs: i32,
    ) -> Vec<(String, String)> {
        self.mood_for_stage_with_tz(stage, now, tz_offset_secs)
            .into_iter()
            .map(|(feeling, deg)| {
                let f = normalize_feeling_id(&feeling)
                    .map(|id| her.text(id.prompt_key()).into_string())
                    .unwrap_or(feeling);
                let d = her.text(degree_prompt_key(&deg)).into_string();
                (f, d)
            })
            .collect()
    }

    pub fn voice(&self, now: Option<f64>) -> &'static str {
        let felt = self.mood(now);
        felt.first()
            .map(|(name, _)| voice_of(name))
            .unwrap_or("general")
    }

    pub fn spatial_proximity(&self, now: Option<f64>) -> (f64, &'static str) {
        self.spatial_proximity_with_tz(now, self.effective_tz_offset_secs())
    }

    pub fn spatial_proximity_with_tz(
        &self,
        now: Option<f64>,
        tz_offset_secs: i32,
    ) -> (f64, &'static str) {
        let ts = now.unwrap_or_else(now_secs);
        let v = self.values_for_stage_with_tz(2, Some(ts), tz_offset_secs);
        let h = local_hour_with_tz(ts, tz_offset_secs).floor() as u32;
        let late_night = h >= 23 || h < 5;
        let night_bonus = if late_night { 0.20 } else { 0.0 };

        let get = |id: FeelingId| *v.get(id.as_str()).unwrap_or(&0.0);
        let aroused = get(FeelingId::Aroused);
        let angry = get(FeelingId::Angry);
        let tender = get(FeelingId::Longing)
            .max(get(FeelingId::Shy))
            .max(get(FeelingId::Relaxed))
            .max(get(FeelingId::Sleepy));
        let hurt = get(FeelingId::Aggrieved)
            .max(get(FeelingId::Sad))
            .max(get(FeelingId::Scared))
            .max(get(FeelingId::Anxious));
        let has_negative = angry >= 0.25 || hurt >= 0.20;
        if aroused >= 0.15 && !has_negative {
            let val = (0.88 + 0.12 * aroused + if late_night { 0.04 } else { 0.0 }).min(1.0);
            return ((val * 1000.0).round() / 1000.0, "right");
        }
        if hurt >= 0.20 && hurt >= tender {
            let val = (0.35 + 0.42 * hurt + 0.5 * night_bonus).min(0.82);
            return ((val * 1000.0).round() / 1000.0, "left");
        }
        let base = if late_night { 0.88 } else { 0.85 };
        let val = (base + 0.10 * tender + 0.12 * aroused).min(0.98);
        ((val * 1000.0).round() / 1000.0, "right")
    }

    fn save(&self, values: HashMap<String, f64>, now: f64) {
        let mut s = self.state.lock();
        s.values = values.into_iter().map(|(k, v)| (k, clamp01(v))).collect();
        s.updated_at = now;
        if let Ok(val) = serde_json::to_value(&*s) {
            self.db.set_kv("emotions", &val);
        }
    }

    pub fn heard(&self, feeling: &str, event_id: Option<i64>, provisional: bool, now: Option<f64>) {
        let _guard = self.lock.lock();
        let moves = moves_for(feeling);
        let is_valid = !moves.is_empty() || feeling == "apology";
        let has_preview = event_id
            .map(|id| self.state.lock().heard_previews.contains_key(&id.to_string()))
            .unwrap_or(false);
        if !is_valid && !(feeling == "none" && has_preview) {
            return;
        }
        let occurred = now.unwrap_or_else(now_secs);
        let now = self.state.lock().updated_at.max(occurred);
        let mut v = self.decayed(now);
        {
            let mut s = self.state.lock();
            if let Some(eid) = event_id {
                if s.heard_events.contains(&eid) {
                    return;
                }
                if let Some(preview) = s.heard_previews.get(&eid.to_string()).cloned() {
                    if provisional {
                        return;
                    }
                    for (name, diff) in preview.changes {
                        let dec =
                            diff * 2.0f64.powf(-(now - preview.at) / 3600.0 / half_life_hours(&name));
                        let cur = *v.get(&name).unwrap_or(&0.0);
                        v.insert(name, clamp01(cur - dec));
                    }
                    s.heard_previews.remove(&eid.to_string());
                }
                if !provisional {
                    if s.heard_events.len() >= 64 {
                        let keep_from = s.heard_events.len() - 63;
                        s.heard_events = s.heard_events[keep_from..].to_vec();
                    }
                    s.heard_events.push(eid);
                }
            }
        }
        let before = v.clone();
        let let_down_by = self.state.lock().let_down_by;
        for &(name, by) in moves {
            let by = by * 2.0f64.powf(-(now - occurred) / 3600.0 / half_life_hours(name));
            if name != FeelingId::Sad.as_str() {
                *v.entry(name.to_string()).or_insert(0.0) += by;
            } else if event_id.is_none() || let_down_by != event_id {
                *v.entry(name.to_string()).or_insert(0.0) += by;
                if !provisional {
                    self.state.lock().let_down_by = event_id;
                }
            }
        }
        if feeling == "apology" && now == occurred {
            for id in [
                FeelingId::Aggrieved,
                FeelingId::Frustrated,
                FeelingId::Angry,
                FeelingId::Anxious,
                FeelingId::Sad,
            ] {
                if let Some(val) = v.get_mut(id.as_str()) {
                    *val *= 0.15;
                }
            }
        }
        let after = self.leaned(&before, &v);
        if provisional {
            if let Some(eid) = event_id {
                let mut changes = HashMap::new();
                for f in FEELINGS {
                    let av = *after.get(f).unwrap_or(&0.0);
                    let bv = *before.get(f).unwrap_or(&0.0);
                    if (av - bv).abs() > f64::EPSILON {
                        changes.insert(f.to_string(), clamp01(av) - bv);
                    }
                }
                let mut s = self.state.lock();
                s.heard_previews
                    .insert(eid.to_string(), PreviewEntry { at: now, changes });
            }
        }
        self.save(after, now);
        if let Some(eid) = event_id {
            self.mark_peak(eid, Some(now));
        }
    }

    pub fn feel_impulse(&self, feeling: &str, strength: f64, cap: f64, now: Option<f64>) -> bool {
        let Some(id) = normalize_feeling_id(feeling) else {
            return false;
        };
        self.impulse(id.as_str(), strength, cap, now.unwrap_or_else(now_secs), None)
    }

    pub fn preview_input(&self, event: i64, feeling: &str, strength: f64, at: f64) -> bool {
        let Some(id) = normalize_feeling_id(feeling) else {
            return false;
        };
        self.impulse(id.as_str(), strength, 0.45, at, Some(event))
    }

    fn impulse(&self, feeling: &str, strength: f64, cap: f64, at: f64, event: Option<i64>) -> bool {
        let _guard = self.lock.lock();
        if !FEELINGS.contains(&feeling) || strength <= 0.0 {
            return false;
        }
        let now = {
            let s = self.state.lock();
            if event.is_some_and(|id| {
                s.heard_events.contains(&id) || s.heard_previews.contains_key(&id.to_string())
            }) {
                return false;
            }
            at.max(s.updated_at)
        };
        let mut v = self.decayed(now);
        let before = v.clone();
        let target = cap.min(strength.max(0.0))
            * 2.0f64.powf(-(now - at) / 3600.0 / half_life_hours(feeling));
        if *v.get(feeling).unwrap_or(&0.0) >= target {
            return false;
        }
        v.insert(feeling.to_string(), target);
        let mut leaned = self.leaned(&before, &v);
        if let Some(val) = leaned.get_mut(feeling) {
            *val = val.min(cap);
        }
        if let Some(event) = event {
            let delta = leaned[feeling] - before[feeling];
            let mut s = self.state.lock();
            if s.heard_previews.len() >= 64 {
                let oldest = s
                    .heard_previews
                    .iter()
                    .min_by(|a, b| a.1.at.total_cmp(&b.1.at))
                    .map(|(k, _)| k.clone());
                if let Some(k) = oldest {
                    s.heard_previews.remove(&k);
                }
            }
            s.heard_previews.insert(
                event.to_string(),
                PreviewEntry {
                    at: now,
                    changes: HashMap::from([(feeling.to_owned(), delta)]),
                },
            );
        }
        self.save(leaned, now);
        true
    }

    pub fn keep_preview(&self, event: i64) {
        let _guard = self.lock.lock();
        let mut s = self.state.lock();
        if s.heard_previews.remove(&event.to_string()).is_none() {
            return;
        }
        if s.heard_events.len() >= 64 {
            s.heard_events.remove(0);
        }
        s.heard_events.push(event);
        if let Ok(value) = serde_json::to_value(&*s) {
            self.db.set_kv("emotions", &value);
        }
    }

    pub fn reflect_thought(&self, _text: &str, at: f64, feeling: &str) -> bool {
        if !(self.own)() {
            return false;
        }
        let Some(id) = normalize_feeling_id(feeling) else {
            return false;
        };
        let name = id.as_str();
        let _guard = self.lock.lock();
        let mut s = self.state.lock();
        if let Some((_, prev_at, _)) = s.thought_impulse {
            if prev_at >= at {
                return false;
            }
        }
        let lean = (self.lean)();
        let mul = *lean.times.get(name).unwrap_or(&1.0);
        let mut lift = THOUGHT_LIFT.min(THOUGHT_LIFT * mul);
        if !lean.carries.is_empty() && lean.carries != name && lift > 0.0 {
            lift = lift.max(CARRIED + 0.01);
        }
        s.thought_impulse = Some((name.to_string(), at, lift));
        if let Ok(val) = serde_json::to_value(&*s) {
            self.db.set_kv("emotions", &val);
        }
        true
    }

    pub fn mark_peak(&self, event_id: i64, at: Option<f64>) {
        let peak = self.values(at).into_values().fold(0.0f64, f64::max);
        if peak <= 0.0 {
            return;
        }
        let her = wife_i18n::global().her();
        let emo_name = if peak >= 0.35 {
            self.mood(at)
                .into_iter()
                .next()
                .map(|(name, deg)| format_feeling_for_locale(&her, &name, &deg))
                .unwrap_or_default()
        } else {
            String::new()
        };
        if !emo_name.is_empty() {
            let _ = self.db.execute(
                "UPDATE events SET meta=json_set(meta,'$.emotion_peak',?,'$.emotion_name',?) WHERE id=? AND COALESCE(json_extract(meta,'$.emotion_peak'),0)<?",
                &[&peak, &emo_name, &event_id, &peak],
            );
            let _ = self.db.execute(
                "UPDATE memories SET emotion_peak=?, emotion_name=? WHERE source_event_id=? AND emotion_peak<?",
                &[&peak, &emo_name, &event_id, &peak],
            );
        } else {
            let _ = self.db.execute(
                "UPDATE events SET meta=json_set(meta,'$.emotion_peak',?) WHERE id=? AND COALESCE(json_extract(meta,'$.emotion_peak'),0)<?",
                &[&peak, &event_id, &peak],
            );
            let _ = self.db.execute(
                "UPDATE memories SET emotion_peak=? WHERE source_event_id=? AND emotion_peak<?",
                &[&peak, &event_id, &peak],
            );
        }
    }

    fn apply_spontaneous_arousal_locked(
        &self,
        v: &mut HashMap<String, f64>,
        req: &SpontaneousArousalRequest<'_>,
        now: f64,
        tz_offset_secs: i32,
    ) -> f64 {
        let stage = req.stage;
        let clinging = req.clinging;
        let is_auto_turn = req.is_auto_turn;
        let allows = req.allows;
        let aroused_k = FeelingId::Aroused.as_str();
        let cur = *v.get(aroused_k).unwrap_or(&0.0);
        let allow_arousal = allows.map(|f| f(aroused_k)).unwrap_or(true);
        if !allow_arousal || stage < 2 {
            return cur;
        }
        let get = |m: &HashMap<String, f64>, id: FeelingId| *m.get(id.as_str()).unwrap_or(&0.0);
        let angry = get(v, FeelingId::Angry);
        let hurt = get(v, FeelingId::Aggrieved);
        let sad = get(v, FeelingId::Sad);
        if angry >= 0.25 || hurt >= 0.25 || sad >= 0.35 {
            return cur;
        }
        let hour = local_hour_with_tz(now, tz_offset_secs);
        let evening_or_night = hour >= 19.0 || hour < 5.0;
        let warm = get(v, FeelingId::Longing)
            .max(get(v, FeelingId::Shy))
            .max(get(v, FeelingId::Happy))
            .max(get(v, FeelingId::Relaxed));
        let lean = (self.lean)();
        let arousal_mult = lean
            .times
            .get(aroused_k)
            .copied()
            .unwrap_or(1.0)
            .clamp(0.4, 2.2);
        let leans_arousal = arousal_mult > 1.05 || lean.carries == aroused_k;
        let mut somatic = SomaticState::load(&self.db);
        somatic.decay_with_tz(now, tz_offset_secs);
        let afterglow = somatic.afterglow.clamp(0.0, 1.0);

        if !(evening_or_night
            || (clinging && (is_auto_turn || warm >= 0.15 || leans_arousal || afterglow >= 0.15)))
        {
            return cur;
        }

        let mut push = 0.05;
        if evening_or_night {
            push += 0.09;
        }
        if clinging {
            push += 0.05;
        }
        if is_auto_turn {
            push += 0.04;
        }
        push += 0.08 * warm.min(1.0);
        push += 0.10 * afterglow;
        push *= arousal_mult;
        if lean.carries == aroused_k {
            push *= 1.25;
        }
        let ceiling = 1.0;
        if cur < ceiling {
            let next = (cur + push).min(ceiling);
            v.insert(aroused_k.into(), next);
            let shy = get(v, FeelingId::Shy);
            if shy < 0.45 {
                v.insert(FeelingId::Shy.as_str().into(), (shy + 0.06).min(0.45));
            }
            return next;
        }
        cur
    }

    pub fn spontaneous_arousal_nudge(&self, req: &SpontaneousArousalRequest<'_>) -> f64 {
        let _guard = self.lock.lock();
        let now = req.now.unwrap_or_else(now_secs);
        let tz = req
            .tz_offset_secs
            .unwrap_or_else(|| self.effective_tz_offset_secs());
        let mut v = self.decayed(now);
        let next = self.apply_spontaneous_arousal_locked(&mut v, req, now, tz);
        self.save(v, now);
        next
    }

    pub fn on_event(
        &self,
        kind: &str,
        _text: &str,
        event_id: Option<i64>,
        now: Option<f64>,
        allows: Option<&dyn Fn(&str) -> bool>,
    ) {
        let _guard = self.lock.lock();
        let now = now.unwrap_or_else(now_secs);
        let mut v = self.decayed(now);
        let before = v.clone();
        if kind == "user" || kind == "seen" {
            let away = self.absence(now);
            *v.entry(FeelingId::Happy.as_str().into()).or_insert(0.0) +=
                0.6 * *away.get(FeelingId::Longing.as_str()).unwrap_or(&0.0);
            *v.entry(FeelingId::Aggrieved.as_str().into()).or_insert(0.0) +=
                0.5 * *away.get(FeelingId::Scared.as_str()).unwrap_or(&0.0)
                    + 0.2 * *away.get(FeelingId::Anxious.as_str()).unwrap_or(&0.0);
            *v.entry(FeelingId::Anxious.as_str().into()).or_insert(0.0) +=
                0.3 * *away.get(FeelingId::Anxious.as_str()).unwrap_or(&0.0);

            let mut leaned = self.leaned(&before, &v);
            {
                let tz = self.effective_tz_offset_secs();
                let rel_stage = RelationshipState::load(&self.db).stage;
                let clinging = leaned.get(FeelingId::Angry.as_str()).copied().unwrap_or(0.0) < 0.25
                    && leaned
                        .get(FeelingId::Aggrieved.as_str())
                        .copied()
                        .unwrap_or(0.0)
                        < 0.25;
                let req = SpontaneousArousalRequest {
                    stage: rel_stage,
                    clinging,
                    is_auto_turn: false,
                    now: Some(now),
                    tz_offset_secs: Some(tz),
                    allows,
                };
                self.apply_spontaneous_arousal_locked(&mut leaned, &req, now, tz);
            }
            {
                let mut s = self.state.lock();
                s.seen_at = Some(now);
            }
            self.save(leaned, now);
            if kind == "user" {
                if let Some(eid) = event_id {
                    self.mark_peak(eid, Some(now));
                }
            }
            return;
        }
        match kind {
            "auto" => {
                let tz = self.effective_tz_offset_secs();
                let rel_stage = RelationshipState::load(&self.db).stage;
                let mut next = v;
                let req = SpontaneousArousalRequest {
                    stage: rel_stage,
                    clinging: true,
                    is_auto_turn: true,
                    now: Some(now),
                    tz_offset_secs: Some(tz),
                    allows,
                };
                self.apply_spontaneous_arousal_locked(&mut next, &req, now, tz);
                self.save(next, now);
                return;
            }
            "proactive_output" => {
                if *self
                    .absence(now)
                    .get(FeelingId::Anxious.as_str())
                    .unwrap_or(&0.0)
                    > 0.0
                {
                    *v.entry(FeelingId::Aggrieved.as_str().into()).or_insert(0.0) += 0.08;
                }
                let tz = self.effective_tz_offset_secs();
                let rel_stage = RelationshipState::load(&self.db).stage;
                let mut leaned = self.leaned(&before, &v);
                let req = SpontaneousArousalRequest {
                    stage: rel_stage,
                    clinging: true,
                    is_auto_turn: true,
                    now: Some(now),
                    tz_offset_secs: Some(tz),
                    allows,
                };
                self.apply_spontaneous_arousal_locked(&mut leaned, &req, now, tz);
                self.save(leaned, now);
                return;
            }
            "plan" => *v.entry(FeelingId::Excited.as_str().into()).or_insert(0.0) += 0.3,
            "corrected" | "failed" => {
                *v.entry(FeelingId::Frustrated.as_str().into()).or_insert(0.0) += SET_BACK
            }
            "done" | "liked" if (self.own)() => glad(&mut v, OWN_GLAD),
            "perception" => return,
            _ => return,
        }
        let leaned = self.leaned(&before, &v);
        self.save(leaned, now);
    }
}

pub fn json_mood(mood: &[(String, String)]) -> Value {
    let mut map = serde_json::Map::new();
    for (k, v) in mood {
        map.insert(k.clone(), json!(v));
    }
    Value::Object(map)
}

// -- Sense 6: her somatic continuity (SomaticState, persisted to SQLite kv("somatic")) --

#[derive(Clone, Copy)]
pub struct SpontaneousArousalRequest<'a> {
    pub stage: u8,
    pub clinging: bool,
    pub is_auto_turn: bool,
    pub now: Option<f64>,
    pub tz_offset_secs: Option<i32>,
    pub allows: Option<&'a dyn Fn(&str) -> bool>,
}

fn late_night_offset_from_2330_with_tz(now: f64, tz_offset_secs: i32) -> f64 {
    (local_hour_with_tz(now, tz_offset_secs) - 23.5).rem_euclid(24.0)
}

fn is_late_night_ramp_with_tz(now: f64, tz_offset_secs: i32) -> bool {
    late_night_offset_from_2330_with_tz(now, tz_offset_secs) <= 3.5
}

fn inertia_duration(peak: f64) -> f64 {
    let t = ((peak - INERTIA_PEAK_MIN) / (1.0 - INERTIA_PEAK_MIN)).clamp(0.0, 1.0);
    INERTIA_MIN_SECS + t * (INERTIA_MAX_SECS - INERTIA_MIN_SECS)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SomaticState {
    pub afterglow: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mood_inertia: Option<(String, f64, f64)>,
    pub sleepiness: f64,
    #[serde(default)]
    pub posture_label: String,
    #[serde(default)]
    pub posture_since: f64,
    #[serde(default)]
    pub updated_at: f64,
    #[serde(default)]
    pub night_company_secs: f64,
}

impl SomaticState {
    pub fn load(db: &Database) -> Self {
        db.get_kv("somatic")
            .and_then(|v| serde_json::from_value::<Self>(v).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, db: &Database) {
        if let Ok(val) = serde_json::to_value(self) {
            db.set_kv("somatic", &val);
        }
    }

    fn compute_sleepiness_with_tz(&self, now: f64, tz_offset_secs: i32) -> f64 {
        let base = sleepy_with_tz(now, tz_offset_secs);
        let late = late_night_offset_from_2330_with_tz(now, tz_offset_secs);
        if late <= 3.5 {
            let progress = late / 3.5;
            let company_bonus = (self.night_company_secs / 7200.0).clamp(0.0, 1.0) * 0.35;
            clamp01(base + 0.25 * progress + company_bonus)
        } else {
            clamp01(base)
        }
    }

    pub fn decay(&mut self, now: f64) {
        self.decay_with_tz(now, local_tz_offset_secs());
    }

    pub fn decay_with_tz(&mut self, now: f64, tz_offset_secs: i32) {
        let dt = if self.updated_at > 0.0 && now > self.updated_at {
            now - self.updated_at
        } else {
            0.0
        };
        if dt > 0.0 {
            self.afterglow = clamp01(self.afterglow * 2.0f64.powf(-dt / AFTERGLOW_HALF_LIFE));
            if self.afterglow < 0.01 {
                self.afterglow = 0.0;
            }
        }
        if let Some((_, peak, started_at)) = &self.mood_inertia {
            if *peak < INERTIA_PEAK_MIN || (now - *started_at).max(0.0) >= inertia_duration(*peak) {
                self.mood_inertia = None;
            }
        }
        let target_sleep = self.compute_sleepiness_with_tz(now, tz_offset_secs);
        if target_sleep == 0.0 && !is_late_night_ramp_with_tz(now, tz_offset_secs) {
            self.night_company_secs = 0.0;
            if dt > 0.0 {
                self.sleepiness = clamp01(self.sleepiness * 2.0f64.powf(-dt / 1800.0));
                if self.sleepiness < 0.01 {
                    self.sleepiness = 0.0;
                }
            }
        } else {
            let carried = if dt > 0.0 {
                self.sleepiness * 2.0f64.powf(-dt / 3600.0)
            } else {
                self.sleepiness
            };
            self.sleepiness = clamp01(target_sleep.max(carried));
        }
        self.updated_at = now;
    }

    pub fn record_turn(
        &mut self,
        emotion_values: &HashMap<String, f64>,
        intimate_peak: f64,
        posture: Option<&str>,
        now: f64,
    ) {
        self.record_turn_with_tz(
            emotion_values,
            intimate_peak,
            posture,
            now,
            local_tz_offset_secs(),
        );
    }

    pub fn record_turn_with_tz(
        &mut self,
        emotion_values: &HashMap<String, f64>,
        intimate_peak: f64,
        posture: Option<&str>,
        now: f64,
        tz_offset_secs: i32,
    ) {
        if self.updated_at > 0.0
            && now > self.updated_at
            && is_late_night_ramp_with_tz(now, tz_offset_secs)
        {
            self.night_company_secs =
                (self.night_company_secs + (now - self.updated_at).min(1800.0)).min(14400.0);
        }
        self.decay_with_tz(now, tz_offset_secs);

        if intimate_peak > 0.0 {
            self.afterglow = clamp01(self.afterglow.max(intimate_peak));
        }
        if let Some(&arousal) = emotion_values.get(FeelingId::Aroused.as_str()) {
            if arousal >= AROUSED_USER {
                self.afterglow = clamp01(self.afterglow.max(arousal * 0.85));
            }
        }

        let top_inertia = INERTIA_FEELINGS
            .iter()
            .filter_map(|&name| emotion_values.get(name).copied().map(|v| (name, v)))
            .filter(|(_, v)| *v >= INERTIA_PEAK_MIN)
            .max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((name, val)) = top_inertia {
            let peak = clamp01(val);
            let next_peak = match &self.mood_inertia {
                Some((prev_name, prev_peak, _)) if prev_name == name => prev_peak.max(peak),
                Some((_, prev_peak, _)) if *prev_peak > peak => *prev_peak,
                _ => peak,
            };
            let keep_existing = matches!(
                &self.mood_inertia,
                Some((prev_name, prev_peak, _)) if prev_name != name && *prev_peak > peak
            );
            if !keep_existing {
                self.mood_inertia = Some((name.to_string(), next_peak, now));
            }
        }

        self.sleepiness =
            clamp01(self.sleepiness.max(self.compute_sleepiness_with_tz(now, tz_offset_secs)));

        if let Some(label) = posture {
            let clean = label.trim();
            if clean.is_empty() {
                self.posture_label.clear();
                self.posture_since = 0.0;
            } else if self.posture_label != clean {
                self.posture_label = clean.to_string();
                self.posture_since = now;
            } else if self.posture_since <= 0.0 {
                self.posture_since = now;
            }
        }
    }

    pub fn render_line(&self, now: f64) -> String {
        self.render_line_with_tz(now, local_tz_offset_secs())
    }

    pub fn render_line_with_tz(&self, now: f64, tz_offset_secs: i32) -> String {
        let dt = if self.updated_at > 0.0 && now > self.updated_at {
            now - self.updated_at
        } else {
            0.0
        };
        let mut parts: Vec<String> = Vec::new();

        let her = wife_i18n::global().her();
        let ag = if dt > 0.0 {
            clamp01(self.afterglow * 2.0f64.powf(-dt / AFTERGLOW_HALF_LIFE))
        } else {
            clamp01(self.afterglow)
        };
        if ag >= AFTERGLOW_RENDER_MIN {
            let key = if ag >= 0.65 {
                PromptKey::SomaticAfterglowHigh
            } else if ag >= 0.35 {
                PromptKey::SomaticAfterglowMid
            } else {
                PromptKey::SomaticAfterglowLow
            };
            parts.push(her.text(key).into_string());
        }

        if let Some((name, peak, started_at)) = &self.mood_inertia {
            if *peak >= INERTIA_PEAK_MIN {
                let dur = inertia_duration(*peak);
                let elapsed = (now - *started_at).max(0.0);
                if elapsed < dur {
                    let rem = 1.0 - elapsed / dur;
                    let key = match normalize_feeling_id(name) {
                        Some(FeelingId::Aggrieved) => Some(if rem > 0.5 {
                            PromptKey::SomaticInertiaAggrievedHigh
                        } else {
                            PromptKey::SomaticInertiaAggrievedLow
                        }),
                        Some(FeelingId::Angry) => Some(if rem > 0.5 {
                            PromptKey::SomaticInertiaAngryHigh
                        } else {
                            PromptKey::SomaticInertiaAngryLow
                        }),
                        Some(FeelingId::Sad) => Some(if rem > 0.5 {
                            PromptKey::SomaticInertiaSadHigh
                        } else {
                            PromptKey::SomaticInertiaSadLow
                        }),
                        Some(FeelingId::Shy) => Some(if rem > 0.5 {
                            PromptKey::SomaticInertiaShyHigh
                        } else {
                            PromptKey::SomaticInertiaShyLow
                        }),
                        _ => None,
                    };
                    if let Some(k) = key {
                        parts.push(her.text(k).into_string());
                    } else {
                        let label = normalize_feeling_id(name)
                            .map(|id| her.text(id.prompt_key()).into_string())
                            .unwrap_or_else(|| name.clone());
                        parts.push(her.fmt_somatic_inertia_generic(&label).into_string());
                    }
                }
            }
        }

        let sl = if dt > 0.0 {
            let half = if is_late_night_ramp_with_tz(now, tz_offset_secs) {
                3600.0
            } else {
                1800.0
            };
            clamp01(self.sleepiness * 2.0f64.powf(-dt / half))
        } else {
            clamp01(self.sleepiness)
        };
        if sl >= SLEEPINESS_RENDER_MIN {
            let key = if sl >= 0.65 {
                PromptKey::SomaticSleepHigh
            } else if sl >= 0.45 {
                PromptKey::SomaticSleepMid
            } else {
                PromptKey::SomaticSleepLow
            };
            parts.push(her.text(key).into_string());
        }

        if !self.posture_label.is_empty() && self.posture_since > 0.0 {
            let held = now - self.posture_since;
            if held >= POSTURE_HOLD_SECS {
                let mins = (held / 60.0).floor().max(0.0) as u32;
                parts.push(
                    her.fmt_somatic_posture_held(mins, &self.posture_label)
                        .into_string(),
                );
            }
        }

        parts.join("; ")
    }
}

#[cfg(test)]
mod somatic_tests {
    use super::*;
    use chrono::TimeZone;

    fn local_ts(hour: u32, min: u32) -> f64 {
        Local
            .with_ymd_and_hms(2026, 6, 15, hour, min, 0)
            .single()
            .unwrap()
            .timestamp() as f64
    }

    fn emotions_fx() -> &'static serde_json::Value {
        static FX: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
        FX.get_or_init(|| {
            serde_json::from_str(include_str!("../../tests/fixtures/emotions.json")).unwrap()
        })
    }

    #[test]
    fn test_somatic_below_thresholds_returns_empty() {
        let now = local_ts(14, 0);
        let s = SomaticState::default();
        assert_eq!(s.render_line(now), "");

        let mut low = SomaticState::default();
        low.afterglow = 0.14;
        low.mood_inertia = Some(("aggrieved".into(), 0.50, now));
        low.sleepiness = 0.24;
        low.posture_label = emotions_fx()["leaning_shoulder"].as_str().unwrap().into();
        low.posture_since = now - 179.0;
        low.updated_at = now;
        assert_eq!(low.render_line(now), "");
    }

    #[test]
    fn test_somatic_afterglow_half_life_and_persistence() {
        let db = Database::open(":memory:").unwrap();
        let t0 = local_ts(15, 0);
        let mut s = SomaticState::default();
        s.record_turn(&HashMap::new(), 0.80, None, t0);
        s.save(&db);

        let her = wife_i18n::global().her();
        let mut loaded = SomaticState::load(&db);
        assert!((loaded.afterglow - 0.80).abs() < 1e-6);
        assert!(loaded.render_line(t0).contains(her.text(wife_i18n::PromptKey::SomaticAfterglowHigh).as_str()));

        loaded.decay(t0 + 720.0);
        assert!((loaded.afterglow - 0.40).abs() < 1e-4);
        assert!(loaded.render_line(t0 + 720.0).contains(her.text(wife_i18n::PromptKey::SomaticAfterglowMid).as_str()));

        loaded.decay(t0 + 2160.0);
        assert!(loaded.afterglow < AFTERGLOW_RENDER_MIN);
        assert_eq!(loaded.render_line(t0 + 2160.0), "");
    }

    #[test]
    fn test_somatic_mood_inertia_and_posture_hold() {
        let fx = emotions_fx();
        let posture = fx["leaning_shoulder"].as_str().unwrap();
        let her = wife_i18n::global().her();
        let aggrieved_high = her.text(wife_i18n::PromptKey::SomaticInertiaAggrievedHigh).into_string();
        let aggrieved_low = her.text(wife_i18n::PromptKey::SomaticInertiaAggrievedLow).into_string();
        let t0 = local_ts(16, 0);
        let mut s = SomaticState::default();
        let mut vals = HashMap::new();
        vals.insert("aggrieved".to_string(), 0.775);
        s.record_turn(&vals, 0.0, Some(posture), t0);

        let early = s.render_line(t0 + 120.0);
        assert!(early.contains(&aggrieved_high));
        assert!(!early.contains(posture));

        let mid = s.render_line(t0 + 240.0);
        assert!(mid.contains(&aggrieved_high));
        assert!(mid.contains(her.fmt_somatic_posture_held(4, posture).as_str()));

        let warming = s.render_line(t0 + 600.0);
        assert!(warming.contains(&aggrieved_low));

        let after = s.render_line(t0 + 900.0);
        assert!(!after.contains(&aggrieved_high) && !after.contains(&aggrieved_low));
        assert!(after.contains(her.fmt_somatic_posture_held(15, posture).as_str()));
    }

    #[test]
    fn test_somatic_late_night_sleepiness_ramp() {
        let t1 = local_ts(23, 40);
        let t2 = t1 + 3600.0;
        let t3 = t2 + 3600.0;
        let mut s = SomaticState::default();
        s.record_turn(&HashMap::new(), 0.0, None, t1);
        let s1 = s.sleepiness;
        s.record_turn(&HashMap::new(), 0.0, None, t2);
        let s2 = s.sleepiness;
        s.record_turn(&HashMap::new(), 0.0, None, t3);
        let s3 = s.sleepiness;
        assert!(s2 > s1 && s3 > s2);
        assert!(s3 >= SLEEPINESS_RENDER_MIN);
        let her = wife_i18n::global().her();
        let line = s.render_line(t3);
        assert!(
            line.contains(her.text(wife_i18n::PromptKey::SomaticSleepLow).as_str())
                || line.contains(her.text(wife_i18n::PromptKey::SomaticSleepMid).as_str())
                || line.contains(her.text(wife_i18n::PromptKey::SomaticSleepHigh).as_str()),
            "unexpected sleep line: {line}"
        );
    }

    #[test]
    fn a_delayed_interpretation_corrects_only_its_own_input_once() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let e = Emotions::new(db.clone(), Arc::new(|| false), Arc::new(Leanings::default));
        let t = local_ts(14, 0);
        assert!(e.preview_input(1, "worried", 0.44, t));
        assert!(!e.preview_input(1, "worried", 0.45, t));
        e.heard("unwell", Some(1), false, Some(t));
        assert!((e.decayed(t)["worried"] - 0.30).abs() < 1e-6);
        assert!(!e.preview_input(1, "worried", 0.45, t));
        assert!(e.preview_input(2, "worried", 0.42, t + 2.));
        e.feel_impulse("happy", 0.39, 0.45, Some(t + 30.));
        e.heard("none", Some(2), false, Some(t + 2.));
        assert_eq!(e.state.lock().updated_at, t + 30.);
        assert!((e.decayed(t + 30.)["happy"] - 0.39).abs() < 1e-6);
        let initial = 0.30 * 2_f64.powf(-30. / 3600. / half_life_hours("worried"));
        assert!((e.decayed(t + 30.)["worried"] - initial).abs() < 1e-6);
        assert!(e.preview_input(3, "shy", 0.35, t + 30.));
        e.keep_preview(3);
        e.heard("affection", Some(3), false, Some(t + 30.));
        assert!((e.decayed(t + 30.)["shy"] - 0.35).abs() < 1e-6);
        assert!(e.state.lock().heard_previews.is_empty());
    }

    #[test]
    fn test_mark_peak_writes_emotion_name_and_stage_absence_scaling() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let emotions =
            Emotions::new(Arc::clone(&db), Arc::new(|| false), Arc::new(Leanings::default));
        let t0 = local_ts(14, 0);
        let fx = emotions_fx();
        let eid = db
            .add_event("user", fx["stop_bothering"].as_str().unwrap(), "user", Some(t0), serde_json::Map::new())
            .unwrap();
        let mem = crate::memory::Memory::new(Arc::clone(&db), None, true);
        let mid = mem
            .remember(fx["he_said_stop_bothering"].as_str().unwrap(), "user_statement", Some(eid), Some(t0), Some(0.0))
            .unwrap();

        emotions.heard("scold", Some(eid), false, Some(t0));
        let ev = db.event(eid).unwrap();
        let her = wife_i18n::global().her();
        let quite_aggrieved = format_feeling_for_locale(&her, "aggrieved", "quite");
        assert_eq!(
            ev.meta.get("emotion_name").and_then(|v| v.as_str()),
            Some(quite_aggrieved.as_str())
        );
        let mem_emo: String = db.with_conn(|conn| {
            conn.query_row("SELECT emotion_name FROM memories WHERE id=?", [mid], |r| r.get(0))
                .unwrap()
        });
        assert_eq!(mem_emo, quite_aggrieved);

        emotions.on_event("user", fx["busy_first"].as_str().unwrap(), None, Some(t0), None);
        let away_s0 = emotions.absence_for_stage(0, t0 + 12.0 * 3600.0);
        let away_s2 = emotions.absence_for_stage(2, t0 + 12.0 * 3600.0);
        assert!(away_s0["longing"] < away_s2["longing"] * 0.7);
        assert_eq!(away_s0["anxious"], 0.0);
        assert_eq!(away_s0["scared"], 0.0);
        assert_eq!(away_s2["anxious"], 0.0);
        assert_eq!(away_s2["scared"], 0.0);
    }

    #[test]
    fn test_high_arousal_suppresses_mild_sleepiness_in_dynamics() {
        let ts = DateTime::parse_from_rfc3339("2026-12-10T00:30:00+08:00")
            .unwrap()
            .timestamp() as f64;
        let db = Arc::new(Database::open(":memory:").unwrap());
        let emo = Emotions::new(Arc::clone(&db), Arc::new(|| true), Arc::new(Leanings::default))
            .with_tz_offset(28800);
        let base_sleepy = emo.values_for_stage_with_tz(2, Some(ts), 28800)["sleepy"];
        assert!(base_sleepy >= 0.15 && base_sleepy < 0.35);

        emo.feel_impulse("aroused", 0.90, 0.95, Some(ts));
        let vals = emo.values_for_stage_with_tz(2, Some(ts), 28800);
        assert!(vals["sleepy"] < 0.15, "high arousal must suppress mild sleepiness, got {}", vals["sleepy"]);

        // Deep late-night sleepiness remains visible
        let deep_ts = DateTime::parse_from_rfc3339("2026-12-10T03:30:00+08:00")
            .unwrap()
            .timestamp() as f64;
        emo.feel_impulse("aroused", 0.90, 0.95, Some(deep_ts));
        let deep_vals = emo.values_for_stage_with_tz(2, Some(deep_ts), 28800);
        assert!(deep_vals["sleepy"] >= 0.25, "deep late-night sleepiness should remain visible, got {}", deep_vals["sleepy"]);
    }

    #[test]
    fn test_leaning_preserves_character_card_multipliers_without_clamping() {
        let tags = json!({
            "emotion_leanings": {
                "angry": 1.6,
                "aggrieved": 1.5,
                "shy": 1.4,
                "happy": 0.5
            }
        });
        let lean = leaning(&tags);
        assert_eq!(lean.times["angry"], 1.6);
        assert_eq!(lean.times["aggrieved"], 1.5);
        assert_eq!(lean.times["shy"], 1.4);
        assert_eq!(lean.times["happy"], 0.5);
    }
}
