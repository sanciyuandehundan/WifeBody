use crate::core_types::clock::run_started;
use crate::core_types::emotion_constants::AFTERGLOW_HALF_LIFE;
use crate::storage::db::Database;
use chrono::{FixedOffset, TimeZone};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

const KV_KEY: &str = "relationship";
const CLIMATE_TTL_SECS: f64 = 36.0 * 3600.0;
const SEX_ENCOUNTER_DEBOUNCE_SECS: f64 = 2.0 * 3600.0;

const STAGE_THRESHOLDS: [(u32, u32); 4] = [
    (2, 20),   // 0 -> 1
    (5, 60),   // 1 -> 2
    (12, 150), // 2 -> 3
    (30, 400), // 3 -> 4
];

fn day_key(ts: f64, tz_offset_secs: i32) -> String {
    let offset = FixedOffset::east_opt(tz_offset_secs)
        .unwrap_or_else(|| *chrono::Local::now().offset());
    let dt = offset
        .timestamp_opt(ts.floor() as i64, 0)
        .single()
        .unwrap_or_else(|| offset.timestamp_opt(0, 0).unwrap());
    dt.format("%Y-%m-%d").to_string()
}

const MOMENT: &str = "shared_moment";

/// Short-term interaction does not equal long-term experience. Shared across devices for the same character and cleared when this turn context disconnects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SharedPhase {
    Approach,
    Mutual,
    Slower,
    Aftercare,
}

impl SharedPhase {
    pub fn cue(self) -> String {
        let key = match self {
            Self::Approach => wife_i18n::PromptKey::RelationshipSharedApproach,
            Self::Mutual => wife_i18n::PromptKey::RelationshipSharedMutual,
            Self::Slower => wife_i18n::PromptKey::RelationshipSharedSlower,
            Self::Aftercare => wife_i18n::PromptKey::RelationshipSharedAftercare,
        };
        wife_i18n::global().her().text(key).into_string()
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct SharedMoment {
    pub phase: SharedPhase,
    pub at: f64,
    pub event: i64,
    #[serde(default)]
    mutual:bool,
}

impl SharedMoment {
    pub fn is_mutual(self) -> bool {
        self.mutual || self.phase == SharedPhase::Mutual
    }

    pub fn recent(db: &Database, now: f64) -> Option<Self> {
        let m: Self = serde_json::from_value(db.get_kv(MOMENT)?).ok()?;
        (m.at >= run_started(db)
            && (0.0..=AFTERGLOW_HALF_LIFE).contains(&(now - m.at))
            && db.verified_owner_event(m.event).is_some())
        .then_some(m)
    }

    /// Called by Listen after complete delivery. Posture, close-ear audio, emotions, and heart rate cannot increment experience count on their own.
    pub fn observe(db: &Database, event: i64, signal: &str, expression: bool) -> bool {
        let Some(input) = db.verified_owner_event(event) else { return false };
        let at = input.at;
        if at < run_started(db) {
            return false;
        }
        if db.get_kv(MOMENT).is_some_and(|m| {
            m["event"].as_i64().is_some_and(|n| n >= event) || m["at"].as_f64().is_some_and(|t| t > at)
        }) {
            return false;
        }
        let before = Self::recent(db, at);
        let previous = before.map(|m| m.phase);
        let mut finished = false;
        let phase = match (previous, signal) {
            (_, "leave") => {
                db.set_kv(MOMENT, &serde_json::Value::Null);
                return false;
            }
            (Some(SharedPhase::Mutual | SharedPhase::Slower), "finished")
                if before.is_some_and(|m| m.mutual) =>
            {
                finished = true;
                SharedPhase::Aftercare
            }
            (Some(_), "slower") => SharedPhase::Slower,
            (Some(_), "mutual") => SharedPhase::Mutual,
            (None, _) if expression => SharedPhase::Approach,
            _ => return false,
        };
        let mutual = phase == SharedPhase::Mutual
            || (phase == SharedPhase::Slower && before.is_some_and(|m| m.mutual));
        db.set_kv(MOMENT, &serde_json::json!(Self { phase, at, event, mutual }));
        if !finished {
            return false;
        }
        db.in_transaction(|tx_db| {
            let mut rel = RelationshipState::load(tx_db);
            if rel.last_sex_at > 0. && at - rel.last_sex_at < SEX_ENCOUNTER_DEBOUNCE_SECS {
                return Ok(false);
            }
            rel.sex_count = rel.sex_count.saturating_add(1);
            rel.last_sex_at = at;
            rel.save(tx_db);
            Ok(true)
        })
        .unwrap_or(false)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RelationshipState {
    pub stage: u8,
    pub intimacy_tier: u8,
    pub active_days: u32,
    #[serde(default)]
    pub last_active_day: String,
    pub turn_count: u32,
    pub intimate_count: u32,
    #[serde(default)]
    pub sex_count: u32,
    #[serde(default)]
    pub last_sex_at: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warm_since: Option<f64>,
}

impl RelationshipState {
    pub fn load(db: &Database) -> Self {
        let mut state = db
            .get_kv(KV_KEY)
            .and_then(|val| serde_json::from_value::<Self>(val).ok())
            .unwrap_or_default();
        state.stage = state.stage.min(4);
        state.intimacy_tier = state.intimacy_tier.min(3);
        state
    }

    pub fn save(&self, db: &Database) {
        if let Ok(val) = serde_json::to_value(self) {
            db.set_kv(KV_KEY, &val);
        }
    }

    pub fn record_turn(
        db: &Database,
        emotion_vals: &HashMap<String, f64>,
        intimate_peak: f64,
        now: f64,
        tz_offset_secs: i32,
    ) -> Option<String> {
        db.in_transaction(|tx_db| {
            let mut state = Self::load(tx_db);
            let milestone = state.update_turn(emotion_vals, intimate_peak, now, tz_offset_secs);
            state.save(tx_db);
            Ok(milestone)
        })
        .ok()
        .flatten()
    }

    pub fn update_turn(
        &mut self,
        emotion_vals: &HashMap<String, f64>,
        intimate_peak: f64,
        now: f64,
        tz_offset_secs: i32,
    ) -> Option<String> {
        let today = day_key(now, tz_offset_secs);
        if self.last_active_day.is_empty() || today.as_str() > self.last_active_day.as_str() {
            self.active_days = self.active_days.saturating_add(1);
            self.last_active_day = today;
        }
        self.turn_count = self.turn_count.saturating_add(1);

        let get = |k: &str| *emotion_vals.get(k).unwrap_or(&0.0);
        let angry = get("angry");
        let hurt = get("aggrieved");
        let happy = get("happy");
        let shy = get("shy");
        let arousal = get("aroused");
        let tense = angry >= 0.55 || hurt >= 0.55;

        let mut milestone: Option<String> = None;

        if self.warm_since.is_some_and(|since| now - since >= CLIMATE_TTL_SECS) {
            self.warm_since = None;
        }
        if !tense && (intimate_peak >= 0.55 || (happy >= 0.65 && shy >= 0.45)) {
            self.warm_since = Some(now);
        }

        // 2. Orthogonal intimacy tier
        let prev_tier = self.intimacy_tier;
        if !tense {
            let warm_intimate =
                intimate_peak >= 0.45 || arousal >= 0.55 || (shy >= 0.45 && happy >= 0.35);
            if warm_intimate {
                self.intimate_count = self.intimate_count.saturating_add(1);
                let next_tier = match self.intimacy_tier {
                    0 if self.intimate_count >= 2 || (self.stage >= 1 && self.intimate_count >= 1) => 1,
                    1 if self.intimate_count >= 6 && (intimate_peak >= 0.50 || arousal >= 0.60) => 2,
                    2 if self.intimate_count >= 15 && (intimate_peak >= 0.75 || arousal >= 0.75) => 3,
                    cur => cur,
                };
                self.intimacy_tier = next_tier;
            }
        }

        // 3. Stage progression: strict dual-gate (active_days + turn_count), max +1 per turn
        let prev_stage = self.stage;
        if !tense && (self.stage as usize) < STAGE_THRESHOLDS.len() {
            let (min_days, min_turns) = STAGE_THRESHOLDS[self.stage as usize];
            if self.active_days >= min_days && self.turn_count >= min_turns {
                self.stage += 1;
            }
        }

        let her = wife_i18n::global().her();
        if self.stage > prev_stage {
            let key = match self.stage {
                1 => wife_i18n::PromptKey::RelationshipMilestoneS1,
                2 => wife_i18n::PromptKey::RelationshipMilestoneS2,
                3 => wife_i18n::PromptKey::RelationshipMilestoneS3,
                _ => wife_i18n::PromptKey::RelationshipMilestoneS4,
            };
            milestone = Some(her.text(key).into_string());
        } else if self.intimacy_tier > prev_tier {
            let key = match self.intimacy_tier {
                1 => wife_i18n::PromptKey::RelationshipMilestoneT1,
                2 => wife_i18n::PromptKey::RelationshipMilestoneT2,
                _ => wife_i18n::PromptKey::RelationshipMilestoneT3,
            };
            milestone = Some(her.text(key).into_string());
        }

        milestone
    }

    pub fn effective_sex_count(&self, sex_override: Option<u32>) -> u32 {
        sex_override.unwrap_or(self.sex_count)
    }

    /// L0-L3 sexual-experience status line: preserves all calibration keywords while reading naturally in intimate contexts.
    pub fn render_sexual_experience_line(&self, sex_override: Option<u32>) -> String {
        let key = match self.effective_sex_count(sex_override) {
            0 => wife_i18n::PromptKey::RelationshipExpL0,
            1..=2 => wife_i18n::PromptKey::RelationshipExpL1,
            3..=5 => wife_i18n::PromptKey::RelationshipExpL2,
            _ => wife_i18n::PromptKey::RelationshipExpL3,
        };
        wife_i18n::global().her().text(key).into_string()
    }

    pub fn effective_stage(&self, stage_override: Option<u8>) -> u8 {
        stage_override.map(|s| s.min(4)).unwrap_or(self.stage.min(4))
    }

    pub fn render_stage_line(&self) -> String {
        self.render_stage_line_with_override(None)
    }

    pub fn render_stage_line_with_override(&self, stage_override: Option<u8>) -> String {
        let stage = self.effective_stage(stage_override);
        let tier = match stage_override {
            Some(0) => 0,
            Some(1) => self.intimacy_tier.min(1),
            _ => self.intimacy_tier.min(3),
        };
        let key = match (stage, tier) {
            (0, 0) => wife_i18n::PromptKey::RelationshipStage00,
            (0, _) => wife_i18n::PromptKey::RelationshipStage0Hi,
            (1, 0) => wife_i18n::PromptKey::RelationshipStage10,
            (1, 1) => wife_i18n::PromptKey::RelationshipStage11,
            (1, _) => wife_i18n::PromptKey::RelationshipStage1Hi,
            (2, 0) => wife_i18n::PromptKey::RelationshipStage20,
            (2, 1) => wife_i18n::PromptKey::RelationshipStage21,
            (2, _) => wife_i18n::PromptKey::RelationshipStage2Hi,
            (3, 0 | 1) => wife_i18n::PromptKey::RelationshipStage301,
            (3, 2) => wife_i18n::PromptKey::RelationshipStage32,
            (3, _) => wife_i18n::PromptKey::RelationshipStage3Hi,
            (_, 0 | 1) => wife_i18n::PromptKey::RelationshipStage401,
            (_, 2) => wife_i18n::PromptKey::RelationshipStage42,
            (_, _) => wife_i18n::PromptKey::RelationshipStage4Hi,
        };
        wife_i18n::global().her().text(key).into_string()
    }

    pub fn render_climate_line(&self, now: f64) -> String {
        if self.warm_since.is_some_and(|since| (0.0..CLIMATE_TTL_SECS).contains(&(now - since))) {
            wife_i18n::global()
                .her()
                .text(wife_i18n::PromptKey::RelationshipClimateWarm)
                .into_string()
        } else {
            String::new()
        }
    }

    pub fn shared_context(&self, now: f64, phase: Option<SharedPhase>, stage: u8) -> String {
        if stage == 0 {
            return String::new();
        }
        let mut note = self.render_climate_line(now);
        if let Some(phase) = phase {
            note.push_str(&phase.cue());
        }
        note
    }

    /// Picks the character card's explicit `initial_address` / `intimate_address` directly from relationship stage (no hardcoded blocklist).
    pub fn effective_address(
        &self,
        initial_address: &str,
        intimate_address: &str,
    ) -> String {
        self.effective_address_with_override(initial_address, intimate_address, None)
    }

    pub fn effective_address_with_override(
        &self,
        initial_address: &str,
        intimate_address: &str,
        stage_override: Option<u8>,
    ) -> String {
        let stage = self.effective_stage(stage_override);
        if stage <= 1 {
            let init = initial_address.trim();
            if !init.is_empty() {
                return init.to_string();
            }
        }
        let intim = intimate_address.trim();
        if !intim.is_empty() {
            intim.to_string()
        } else {
            initial_address.trim().to_string()
        }
    }

    pub fn love_substrate(
        &self,
        stage_override: Option<u8>,
        _now: f64,
        somatic_afterglow: f64,
        caring_warmth: f64,
    ) -> f64 {
        let stage = self.effective_stage(stage_override);
        if stage == 0 {
            return 0.0;
        }
        let base = match stage {
            1 => 0.12,
            2 => 0.32,
            3 => 0.58,
            _ => 0.72,
        };
        let afterglow = if somatic_afterglow.is_finite() {
            somatic_afterglow.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let warmth = if caring_warmth.is_finite() {
            caring_warmth.clamp(0.0, 1.0)
        } else {
            0.0
        };
        (base + 0.20 * afterglow + 0.12 * warmth).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TZ: i32 = 8 * 3600;

    #[test]
    fn test_dual_gate_prevents_same_day_spam_leveling() {
        let db = Database::open(":memory:").unwrap();
        let t0 = 1_770_000_000.0;
        let empty = HashMap::new();

        // 300 turns in a single day must stay at stage 0
        for i in 0..300 {
            let _ = RelationshipState::record_turn(&db, &empty, 0.0, t0 + i as f64 * 10.0, TZ);
        }
        let st = RelationshipState::load(&db);
        assert_eq!(st.active_days, 1);
        assert_eq!(st.turn_count, 300);
        assert_eq!(st.stage, 0, "cannot jump stage within a single day");

        // Next day: meets >=2 days AND >=20 turns -> advances at most +1 (to stage 1, NOT stage 3)
        let milestone =
            RelationshipState::record_turn(&db, &empty, 0.0, t0 + 86400.0, TZ);
        let st2 = RelationshipState::load(&db);
        assert_eq!(st2.active_days, 2);
        assert_eq!(st2.stage, 1);
        let msg = milestone.expect("stage transition should yield a milestone sentence");
        assert!(msg.chars().count() <= 40);
    }

    fn rel_fx() -> &'static serde_json::Value {
        static FX: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
        FX.get_or_init(|| {
            serde_json::from_str(include_str!("../../tests/fixtures/relationship.json")).unwrap()
        })
    }

    #[test]
    fn test_address_uses_explicit_initial_and_intimate_fields() {
        let fx = rel_fx();
        let you = fx["addr_you"].as_str().unwrap();
        let husband = fx["addr_husband"].as_str().unwrap();
        let master = fx["addr_master"].as_str().unwrap();
        let senpai = fx["addr_senpai"].as_str().unwrap();
        let darling = fx["addr_darling"].as_str().unwrap();
        let mut st = RelationshipState::default();
        assert_eq!(st.effective_address(you, husband), you);
        assert_eq!(st.effective_address(master, master), master);

        st.stage = 1;
        assert_eq!(st.effective_address(you, husband), you);

        st.stage = 2;
        assert_eq!(st.effective_address(you, husband), husband);
        assert_eq!(st.effective_address(senpai, darling), darling);

        // Override back to S0 picks initial_address directly
        assert_eq!(st.effective_address_with_override(you, husband, Some(0)), you);
    }

    #[test]
    fn test_natural_language_has_no_numbers_codes_or_game_terms() {
        let fx = rel_fx();
        let mut forbidden: Vec<&str> = vec!["S0", "S1", "S2", "S3", "S4", "B0", "B1", "B2", "B3", "Lv"];
        for term in fx["forbidden_terms"].as_array().unwrap() {
            forbidden.push(term.as_str().unwrap());
        }
        for stage in 0..=4 {
            for tier in 0..=3 {
                let st = RelationshipState {
                    stage,
                    intimacy_tier: tier,
                    ..Default::default()
                };
                let line = st.render_stage_line();
                assert!(!line.is_empty());
                assert!(
                    !line.chars().any(|c| c.is_ascii_digit() || c.is_ascii_alphabetic()),
                    "stage line must not contain ASCII letters/digits: {line}"
                );
                for word in &forbidden {
                    assert!(!line.contains(word), "forbidden word {word} in {line}");
                }
            }
        }
    }

    #[test]
    fn only_following_a_mutual_interaction_can_finish_an_encounter() {
        let db = Database::open(":memory:").unwrap();
        let t = 1_770_000_000.;
        let mut rel = RelationshipState { stage: 3, ..Default::default() };
        rel.update_turn(&HashMap::new(), 0.9, t, TZ);
        assert_eq!(rel.sex_count, 0);
        rel.save(&db);
        let record = |offset: f64, signal: &str, expression: bool| {
            let id = db.add_event("user", "a", "master", Some(t + offset), Default::default()).unwrap();
            (id, SharedMoment::observe(&db, id, signal, expression))
        };
        let (first, count) = record(0., "finished", true);
        assert!(!count);
        assert_eq!(SharedMoment::recent(&db, t + 2.).unwrap().phase, SharedPhase::Approach);
        assert!(!record(2.5,"slower",false).1);
        assert!(!record(3., "finished", false).1);
        assert!(!record(4., "mutual", false).1);
        assert!(!SharedMoment::observe(&db, first, "finished", true));
        assert!(!record(6., "slower", false).1);
        assert_eq!(SharedMoment::recent(&db, t + 7.).unwrap().phase, SharedPhase::Slower);
        assert!(record(8., "finished", false).1);
        assert_eq!(SharedMoment::recent(&db, t + 9.).unwrap().phase, SharedPhase::Aftercare);
        assert!(!record(10., "finished", false).1);
        assert!(!record(12., "mutual", true).1);
        assert!(!record(14., "finished", false).1);
        assert_eq!(RelationshipState::load(&db).sex_count, 1);
        assert!(!record(16., "leave", false).1);
        assert!(SharedMoment::recent(&db, t + 20.).is_none());
        assert!(!record(23., "", true).1);
        assert!(SharedMoment::recent(&db, t + 23. + AFTERGLOW_HALF_LIFE + 1.).is_none());
        assert!(!record(800., "finished", false).1);
        assert_eq!(RelationshipState::load(&db).sex_count, 1);
    }

    #[test]
    fn test_negative_climate_abolished_and_positive_climate_preserved() {
        let mut st = RelationshipState::default();
        let t0 = 1_770_000_000.0;

        // Tense / sad turns never create negative cold-war climates
        let mut angry_emo = HashMap::new();
        angry_emo.insert("aggrieved".into(), 0.70);
        let _ = st.update_turn(&angry_emo, 0.0, t0, TZ);
        assert!(st.warm_since.is_none());
        assert_eq!(st.render_climate_line(t0 + 60.0), "");

        let mut sad_emo = HashMap::new();
        sad_emo.insert("sad".into(), 0.70);
        let _ = st.update_turn(&sad_emo, 0.0, t0 + 120.0, TZ);
        assert!(st.warm_since.is_none());
        assert_eq!(st.render_climate_line(t0 + 180.0), "");

        // Positive warm climate still works and decays after CLIMATE_TTL_SECS
        let mut sweet_emo = HashMap::new();
        sweet_emo.insert("happy".into(), 0.70);
        sweet_emo.insert("shy".into(), 0.50);
        let _ = st.update_turn(&sweet_emo, 0.0, t0 + 7200.0, TZ);
        let her = wife_i18n::global().her();
        assert_eq!(
            st.render_climate_line(t0 + 7260.0),
            her.text(wife_i18n::PromptKey::RelationshipClimateWarm).as_str()
        );
        assert_eq!(st.render_climate_line(t0 + 7200.0 + 37.0 * 3600.0), "");
    }

    #[test]
    fn test_s4_romantic_spark_lines_exact_contract() {
        let s4_0 = RelationshipState { stage: 4, intimacy_tier: 0, ..Default::default() };
        let s4_1 = RelationshipState { stage: 4, intimacy_tier: 1, ..Default::default() };
        let s4_2 = RelationshipState { stage: 4, intimacy_tier: 2, ..Default::default() };
        let s4_3 = RelationshipState { stage: 4, intimacy_tier: 3, ..Default::default() };

        let her = wife_i18n::global().her();
        assert_eq!(s4_0.render_stage_line(), her.text(wife_i18n::PromptKey::RelationshipStage401).as_str());
        assert_eq!(s4_1.render_stage_line(), s4_0.render_stage_line());
        assert_eq!(s4_2.render_stage_line(), her.text(wife_i18n::PromptKey::RelationshipStage42).as_str());
        assert_eq!(s4_3.render_stage_line(), her.text(wife_i18n::PromptKey::RelationshipStage4Hi).as_str());
        assert_ne!(s4_0.render_stage_line(), s4_2.render_stage_line());
        assert_ne!(s4_2.render_stage_line(), s4_3.render_stage_line());
    }

    #[test]
    fn test_s0_warmed_lines() {
        let her = wife_i18n::global().her();
        let s0_0 = RelationshipState::default();
        assert_eq!(s0_0.render_stage_line(), her.text(wife_i18n::PromptKey::RelationshipStage00).as_str());
        let s0_1 = RelationshipState {
            stage: 0,
            intimacy_tier: 1,
            ..Default::default()
        };
        assert_eq!(s0_1.render_stage_line(), her.text(wife_i18n::PromptKey::RelationshipStage0Hi).as_str());
        assert_ne!(s0_0.render_stage_line(), s0_1.render_stage_line());
    }

    #[test]
    fn test_active_days_monotonic_under_clock_skew() {
        let mut st = RelationshipState::default();
        let empty = HashMap::new();
        let day2 = 1_770_000_000.0 + 86400.0;
        let day1 = 1_770_000_000.0;
        let day3 = 1_770_000_000.0 + 2.0 * 86400.0;

        let _ = st.update_turn(&empty, 0.0, day2, TZ);
        assert_eq!(st.active_days, 1);
        let d2_key = st.last_active_day.clone();

        // Backdated / clock-skewed timestamp must NOT increment active_days or regress last_active_day
        let _ = st.update_turn(&empty, 0.0, day1, TZ);
        assert_eq!(st.active_days, 1);
        assert_eq!(st.last_active_day, d2_key);

        // Strictly newer day advances monotonically
        let _ = st.update_turn(&empty, 0.0, day3, TZ);
        assert_eq!(st.active_days, 2);
        assert!(st.last_active_day > d2_key);
    }

    #[test]
    fn test_sexual_experience_l0_l3_keywords_preserved() {
        let st = RelationshipState::default();
        let l0 = st.render_sexual_experience_line(Some(0));
        let l1 = st.render_sexual_experience_line(Some(1));
        let l2 = st.render_sexual_experience_line(Some(4));
        let l3 = st.render_sexual_experience_line(Some(8));
        let her = wife_i18n::global().her();
        let fx = rel_fx();
        assert_eq!(l0, her.text(wife_i18n::PromptKey::RelationshipExpL0).as_str());
        assert_eq!(l1, her.text(wife_i18n::PromptKey::RelationshipExpL1).as_str());
        assert_eq!(l2, her.text(wife_i18n::PromptKey::RelationshipExpL2).as_str());
        assert_eq!(l3, her.text(wife_i18n::PromptKey::RelationshipExpL3).as_str());
        assert_ne!(l0, l1);
        assert_ne!(l1, l2);
        assert_ne!(l2, l3);
        let leaked_virgin = fx["leaked_virgin_label"].as_str().unwrap();
        let leaked_exp = fx["leaked_exp_label"].as_str().unwrap();
        for line in [&l0, &l1, &l2, &l3] {
            assert!(!line.contains(leaked_virgin), "form label leaked: {line}");
            assert!(!line.contains(leaked_exp), "meta label leaked: {line}");
        }
    }

    #[test]
    fn test_love_substrate_stage_gating_climate_and_boost() {
        let mut st = RelationshipState::default();
        let t0 = 1_770_000_000.0;

        let s0 = st.love_substrate(Some(0), t0, 0.0, 0.0);
        let s1 = st.love_substrate(Some(1), t0, 0.0, 0.0);
        let s2 = st.love_substrate(Some(2), t0, 0.0, 0.0);
        let s3 = st.love_substrate(Some(3), t0, 0.0, 0.0);
        let s4 = st.love_substrate(Some(4), t0, 0.0, 0.0);
        assert_eq!(s0, 0.0);
        assert!((s1 - 0.12).abs() < 1e-9);
        assert!((s2 - 0.32).abs() < 1e-9);
        assert!((s3 - 0.58).abs() < 1e-9);
        assert!((s4 - 0.72).abs() < 1e-9);
        assert!(s0 < s1 && s1 < s2 && s2 < s3 && s3 < s4);

        // S0 never injects even with high afterglow/caring warmth
        assert_eq!(st.love_substrate(Some(0), t0, 1.0, 1.0), 0.0);

        // Sustained warm mood is independent of love-substrate intensity.
        st.stage = 4;
        st.warm_since = Some(t0);
        let unchanged = st.love_substrate(None, t0 + 3600.0, 0.0, 0.0);
        assert!((unchanged - 0.72).abs() < 1e-9);
        let unchanged_later = st.love_substrate(None, t0 + 25.0 * 3600.0, 0.0, 0.0);
        assert!((unchanged_later - 0.72).abs() < 1e-9);

        // Afterglow + caring_warmth boost clamps at <= 1.0
        st.warm_since = None;
        let boosted = st.love_substrate(Some(4), t0, 1.0, 1.0);
        assert!((boosted - 1.0).abs() < 1e-9);
        assert!(boosted <= 1.0);
    }
}
