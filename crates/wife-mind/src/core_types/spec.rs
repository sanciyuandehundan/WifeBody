//! Single-source `MindSpec` loaded from `resources/runtime_spec.toml` via `include_str!`.
//! Layer 0 module with zero dependencies on Layers 1-3 or external TOML crates.

use std::collections::HashMap;
use std::sync::OnceLock;

pub const DEFAULT_SPEC_TOML: &str = include_str!("../../../../resources/runtime_spec.toml");

#[derive(Debug, Clone)]
pub struct RecallSpec {
    pub max_recall_items: usize,
    pub max_lived_recall: usize,
    pub max_web_recall: usize,
    pub max_own_recall: usize,
    pub own_expansion_cap: usize,
    pub web_expansion_cap: usize,
    pub about_him_floor: f64,
    pub sensory_at_most: usize,
    pub link_threshold: f64,
    pub links_at_most: usize,
    pub silence_bm25_floor: f64,
    pub silence_dense_floor: f64,
    pub primary_bm25_min: f64,
    pub primary_dense_min: f64,
    pub cross_modal_text_to_image: f64,
    pub cross_modal_text_to_audio: f64,
    pub cross_modal_image_to_image: f64,
    pub cross_modal_audio_to_audio: f64,
    pub cross_modal_media_to_text: f64,
    pub temporal_link_window_secs: f64,
    pub ppr_alpha: f64,
    pub rrf_k: f64,
    pub event_drilldown_default_radius: usize,
    pub gemma_threshold_low: f64,
    pub gemma_threshold_mid: f64,
    pub gemma_threshold_high: f64,
}

#[derive(Debug, Clone)]
pub struct MemoryDecaySpec {
    pub half_life_days: f64,
    pub fade_days: f64,
    pub faded_threshold: f64,
    pub web_search_days: f64,
    pub felt_after_secs: f64,
    pub reinforcement_step: f64,
    pub reinforcement_max: f64,
    pub reconsolidation_decay_rate: f64,
    pub emotion_peak_decay_rate: f64,
}

#[derive(Debug, Clone)]
pub struct HabituationSpec {
    pub decay_k: f64,
    pub min_arousal_floor: f64,
    pub novelty_recovery: f64,
    pub recovery_half_life_secs: f64,
    pub valence_ema_alpha: f64,
    pub max_source_event_ids: usize,
    pub max_active_attitudes: usize,
    pub match_cosine_threshold: f64,
}

#[derive(Debug, Clone)]
pub struct ReflectionSpec {
    pub gap_secs: f64,
    pub min_user_turns: usize,
    pub max_tries: i64,
    pub part_char_budget: usize,
    pub known_recent_limit: usize,
    pub known_candidate_limit: usize,
    pub understanding_max_confirmed: usize,
    pub understanding_max_per_facet: usize,
    pub understanding_max_total_chars: usize,
    pub profile_consolidate_gap_secs: f64,
    pub profile_consolidate_min_talks: usize,
    pub profile_events_limit: usize,
    pub profile_memories_limit: usize,
    pub profile_char_budget: usize,
}

#[derive(Debug, Clone)]
pub struct ConsolidationSpec {
    pub tentative_prune_days: f64,
    pub max_slices_per_theme: usize,
    pub max_duplicate_candidates: usize,
    pub min_slices_for_theme: usize,
}

#[derive(Debug, Clone)]
pub struct EpochSpec {
    pub daily_soft_watermark: usize,
    pub daily_hard_watermark: usize,
    pub daily_keep_recent: usize,
    pub game_soft_watermark: usize,
    pub game_hard_watermark: usize,
    pub game_keep_recent: usize,
    pub silence_gap_secs: f64,
    pub max_episodic_bridge_chars: usize,
    pub max_episodic_bridge_segments: usize,
}

#[derive(Debug, Clone)]
pub struct SlotsSpec {
    pub steps_small_band: u32,
    pub steps_large_band: u32,
    pub steps_large_threshold: u32,
    pub posture_bucket_1_secs: u32,
    pub posture_bucket_2_secs: u32,
    pub posture_bucket_3_secs: u32,
    pub posture_bucket_4_secs: u32,
    pub posture_bucket_5_secs: u32,
}

#[derive(Debug, Clone)]
pub struct DailySlicesSpec {
    pub max_slices: usize,
    pub max_total_chars: usize,
    pub max_total_tokens: usize,
    pub max_pinned_care: usize,
}

#[derive(Debug, Clone)]
pub struct EmotionsSpec {
    pub afterglow_half_life_secs: f64,
    pub afterglow_render_min: f64,
    pub inertia_peak_min: f64,
    pub inertia_min_secs: f64,
    pub inertia_max_secs: f64,
    pub sleepiness_render_min: f64,
    pub posture_hold_secs: f64,
}

#[derive(Debug, Clone)]
pub struct ThinkingSpec {
    pub here_secs: f64,
    pub away_secs: f64,
    pub playing_hold_secs: f64,
    pub hush_secs: f64,
    pub told_within_secs: f64,
    pub soon_secs: f64,
    pub long_game_secs: f64,
    pub screen_fresh_secs: f64,
    pub seen_for_secs: f64,
    pub go_on_max_added: usize,
}

#[derive(Debug, Clone)]
pub struct SnapshotSpec {
    pub history_lines: usize,
    pub answered_within_secs: f64,
    pub thought_window_secs: f64,
    pub corrected_within_secs: f64,
    pub correction_shown_secs: f64,
    pub earlier_gap_secs: f64,
    pub earlier_lines: usize,
    pub lived_shown_secs: f64,
    pub lived_at_most: usize,
    pub came_back_secs: f64,
    pub told_away_min_secs: f64,
    pub told_away_max_secs: f64,
    pub perception_window_secs: f64,
    pub max_perceptions: usize,
    pub plays_on_secs: f64,
    pub known_earlier_chars: usize,
    pub talking_secs: f64,
    pub greet_after_secs: f64,
    pub scene_within_secs: f64,
}

#[derive(Debug, Clone)]
pub struct LivingMemorySpec {
    pub assoc_step: f64,
    pub assoc_max_weight: f64,
    pub assoc_half_life_secs: f64,
    pub assoc_ppr_floor: f64,
    pub assoc_hop_boost_max: f64,
    pub assoc_prune_min_weight: f64,
    pub assoc_max_co_recall_ids: usize,
    pub salience_step: f64,
    pub salience_max_boost: f64,
    pub salience_half_life_secs: f64,
    pub surprise_eta: f64,
    pub surprise_ema_beta: f64,
    pub surprise_momentum_half_life_secs: f64,
    pub surprise_high_threshold: f64,
    pub surprise_habituation_threshold: f64,
    pub surprise_inflection_emotion_floor: f64,
    pub surprise_duplicate_cosine_floor: f64,
    pub surprise_protected_retention_min: f64,
    pub surprise_protected_retention_max: f64,
    pub surprise_habituated_retention_min: f64,
    pub surprise_dishabituation_gain: f64,
    pub hot_index_max_threads: usize,
    pub hot_index_max_episodes: usize,
    pub hot_index_max_anchors: usize,
    pub hot_index_max_attitudes: usize,
    pub hot_index_max_profiles: usize,
    pub hot_index_default_limit: usize,
    pub hot_index_max_anchor_neighbors: usize,
}

#[derive(Debug, Clone)]
pub struct MindSpec {
    pub recall: RecallSpec,
    pub memory_decay: MemoryDecaySpec,
    pub habituation: HabituationSpec,
    pub reflection: ReflectionSpec,
    pub consolidation: ConsolidationSpec,
    pub epoch: EpochSpec,
    pub slots: SlotsSpec,
    pub daily_slices: DailySlicesSpec,
    pub emotions: EmotionsSpec,
    pub thinking: ThinkingSpec,
    pub snapshot: SnapshotSpec,
    pub living_memory: LivingMemorySpec,
}

fn parse_flat_toml(raw: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut section = String::new();
    for raw_line in raw.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim().trim_matches('"');
            if !key.is_empty() {
                let full_key = if section.is_empty() {
                    key.to_string()
                } else {
                    format!("{section}.{key}")
                };
                map.insert(full_key, val.to_string());
            }
        }
    }
    map
}

fn req_usize(m: &HashMap<String, String>, key: &str) -> Result<usize, String> {
    let raw = m.get(key).ok_or_else(|| format!("missing runtime_spec.toml key: {key}"))?;
    raw.parse::<usize>()
        .map_err(|e| format!("invalid usize for {key} ({raw:?}): {e}"))
}

fn req_u32(m: &HashMap<String, String>, key: &str) -> Result<u32, String> {
    let raw = m.get(key).ok_or_else(|| format!("missing runtime_spec.toml key: {key}"))?;
    raw.parse::<u32>()
        .map_err(|e| format!("invalid u32 for {key} ({raw:?}): {e}"))
}

fn req_i64(m: &HashMap<String, String>, key: &str) -> Result<i64, String> {
    let raw = m.get(key).ok_or_else(|| format!("missing runtime_spec.toml key: {key}"))?;
    raw.parse::<i64>()
        .map_err(|e| format!("invalid i64 for {key} ({raw:?}): {e}"))
}

fn req_f64(m: &HashMap<String, String>, key: &str) -> Result<f64, String> {
    let raw = m.get(key).ok_or_else(|| format!("missing runtime_spec.toml key: {key}"))?;
    let val = raw
        .parse::<f64>()
        .map_err(|e| format!("invalid f64 for {key} ({raw:?}): {e}"))?;
    if !val.is_finite() {
        return Err(format!("non-finite f64 for {key} ({raw:?})"));
    }
    Ok(val)
}

impl MindSpec {
    pub fn try_parse_toml(raw: &str) -> Result<Self, String> {
        let m = parse_flat_toml(raw);
        Ok(Self {
            recall: RecallSpec {
                max_recall_items: req_usize(&m, "recall.max_recall_items")?,
                max_lived_recall: req_usize(&m, "recall.max_lived_recall")?,
                max_web_recall: req_usize(&m, "recall.max_web_recall")?,
                max_own_recall: req_usize(&m, "recall.max_own_recall")?,
                own_expansion_cap: req_usize(&m, "recall.own_expansion_cap")?,
                web_expansion_cap: req_usize(&m, "recall.web_expansion_cap")?,
                about_him_floor: req_f64(&m, "recall.about_him_floor")?,
                sensory_at_most: req_usize(&m, "recall.sensory_at_most")?,
                link_threshold: req_f64(&m, "recall.link_threshold")?,
                links_at_most: req_usize(&m, "recall.links_at_most")?,
                silence_bm25_floor: req_f64(&m, "recall.silence_bm25_floor")?,
                silence_dense_floor: req_f64(&m, "recall.silence_dense_floor")?,
                primary_bm25_min: req_f64(&m, "recall.primary_bm25_min")?,
                primary_dense_min: req_f64(&m, "recall.primary_dense_min")?,
                cross_modal_text_to_image: req_f64(&m, "recall.cross_modal_text_to_image")?,
                cross_modal_text_to_audio: req_f64(&m, "recall.cross_modal_text_to_audio")?,
                cross_modal_image_to_image: req_f64(&m, "recall.cross_modal_image_to_image")?,
                cross_modal_audio_to_audio: req_f64(&m, "recall.cross_modal_audio_to_audio")?,
                cross_modal_media_to_text: req_f64(&m, "recall.cross_modal_media_to_text")?,
                temporal_link_window_secs: req_f64(&m, "recall.temporal_link_window_secs")?,
                ppr_alpha: req_f64(&m, "recall.ppr_alpha")?,
                rrf_k: req_f64(&m, "recall.rrf_k")?,
                event_drilldown_default_radius: req_usize(
                    &m,
                    "recall.event_drilldown_default_radius",
                )?,
                gemma_threshold_low: req_f64(&m, "recall.gemma_threshold_low")?,
                gemma_threshold_mid: req_f64(&m, "recall.gemma_threshold_mid")?,
                gemma_threshold_high: req_f64(&m, "recall.gemma_threshold_high")?,
            },
            memory_decay: MemoryDecaySpec {
                half_life_days: req_f64(&m, "memory_decay.half_life_days")?,
                fade_days: req_f64(&m, "memory_decay.fade_days")?,
                faded_threshold: req_f64(&m, "memory_decay.faded_threshold")?,
                web_search_days: req_f64(&m, "memory_decay.web_search_days")?,
                felt_after_secs: req_f64(&m, "memory_decay.felt_after_secs")?,
                reinforcement_step: req_f64(&m, "memory_decay.reinforcement_step")?,
                reinforcement_max: req_f64(&m, "memory_decay.reinforcement_max")?,
                reconsolidation_decay_rate: req_f64(&m, "memory_decay.reconsolidation_decay_rate")?,
                emotion_peak_decay_rate: req_f64(&m, "memory_decay.emotion_peak_decay_rate")?,
            },
            habituation: HabituationSpec {
                decay_k: req_f64(&m, "habituation.decay_k")?,
                min_arousal_floor: req_f64(&m, "habituation.min_arousal_floor")?,
                novelty_recovery: req_f64(&m, "habituation.novelty_recovery")?,
                recovery_half_life_secs: req_f64(&m, "habituation.recovery_half_life_secs")?,
                valence_ema_alpha: req_f64(&m, "habituation.valence_ema_alpha")?,
                max_source_event_ids: req_usize(&m, "habituation.max_source_event_ids")?,
                max_active_attitudes: req_usize(&m, "habituation.max_active_attitudes")?,
                match_cosine_threshold: req_f64(&m, "habituation.match_cosine_threshold")?,
            },
            reflection: ReflectionSpec {
                gap_secs: req_f64(&m, "reflection.gap_secs")?,
                min_user_turns: req_usize(&m, "reflection.min_user_turns")?,
                max_tries: req_i64(&m, "reflection.max_tries")?,
                part_char_budget: req_usize(&m, "reflection.part_char_budget")?,
                known_recent_limit: req_usize(&m, "reflection.known_recent_limit")?,
                known_candidate_limit: req_usize(&m, "reflection.known_candidate_limit")?,
                understanding_max_confirmed: req_usize(
                    &m,
                    "reflection.understanding_max_confirmed",
                )?,
                understanding_max_per_facet: req_usize(
                    &m,
                    "reflection.understanding_max_per_facet",
                )?,
                understanding_max_total_chars: req_usize(
                    &m,
                    "reflection.understanding_max_total_chars",
                )?,
                profile_consolidate_gap_secs: req_f64(
                    &m,
                    "reflection.profile_consolidate_gap_secs",
                )?,
                profile_consolidate_min_talks: req_usize(
                    &m,
                    "reflection.profile_consolidate_min_talks",
                )?,
                profile_events_limit: req_usize(&m, "reflection.profile_events_limit")?,
                profile_memories_limit: req_usize(&m, "reflection.profile_memories_limit")?,
                profile_char_budget: req_usize(&m, "reflection.profile_char_budget")?,
            },
            consolidation: ConsolidationSpec {
                tentative_prune_days: req_f64(&m, "consolidation.tentative_prune_days")?,
                max_slices_per_theme: req_usize(&m, "consolidation.max_slices_per_theme")?,
                max_duplicate_candidates: req_usize(&m, "consolidation.max_duplicate_candidates")?,
                min_slices_for_theme: req_usize(&m, "consolidation.min_slices_for_theme")?,
            },
            epoch: EpochSpec {
                daily_soft_watermark: req_usize(&m, "epoch.daily_soft_watermark")?,
                daily_hard_watermark: req_usize(&m, "epoch.daily_hard_watermark")?,
                daily_keep_recent: req_usize(&m, "epoch.daily_keep_recent")?,
                game_soft_watermark: req_usize(&m, "epoch.game_soft_watermark")?,
                game_hard_watermark: req_usize(&m, "epoch.game_hard_watermark")?,
                game_keep_recent: req_usize(&m, "epoch.game_keep_recent")?,
                silence_gap_secs: req_f64(&m, "epoch.silence_gap_secs")?,
                max_episodic_bridge_chars: req_usize(&m, "epoch.max_episodic_bridge_chars")?,
                max_episodic_bridge_segments: req_usize(&m, "epoch.max_episodic_bridge_segments")?,
            },
            slots: SlotsSpec {
                steps_small_band: req_u32(&m, "slots.steps_small_band")?,
                steps_large_band: req_u32(&m, "slots.steps_large_band")?,
                steps_large_threshold: req_u32(&m, "slots.steps_large_threshold")?,
                posture_bucket_1_secs: req_u32(&m, "slots.posture_bucket_1_secs")?,
                posture_bucket_2_secs: req_u32(&m, "slots.posture_bucket_2_secs")?,
                posture_bucket_3_secs: req_u32(&m, "slots.posture_bucket_3_secs")?,
                posture_bucket_4_secs: req_u32(&m, "slots.posture_bucket_4_secs")?,
                posture_bucket_5_secs: req_u32(&m, "slots.posture_bucket_5_secs")?,
            },
            daily_slices: DailySlicesSpec {
                max_slices: req_usize(&m, "daily_slices.max_slices")?,
                max_total_chars: req_usize(&m, "daily_slices.max_total_chars")?,
                max_total_tokens: req_usize(&m, "daily_slices.max_total_tokens")?,
                max_pinned_care: req_usize(&m, "daily_slices.max_pinned_care")?,
            },
            emotions: EmotionsSpec {
                afterglow_half_life_secs: req_f64(&m, "emotions.afterglow_half_life_secs")?,
                afterglow_render_min: req_f64(&m, "emotions.afterglow_render_min")?,
                inertia_peak_min: req_f64(&m, "emotions.inertia_peak_min")?,
                inertia_min_secs: req_f64(&m, "emotions.inertia_min_secs")?,
                inertia_max_secs: req_f64(&m, "emotions.inertia_max_secs")?,
                sleepiness_render_min: req_f64(&m, "emotions.sleepiness_render_min")?,
                posture_hold_secs: req_f64(&m, "emotions.posture_hold_secs")?,
            },
            thinking: ThinkingSpec {
                here_secs: req_f64(&m, "thinking.here_secs")?,
                away_secs: req_f64(&m, "thinking.away_secs")?,
                playing_hold_secs: req_f64(&m, "thinking.playing_hold_secs")?,
                hush_secs: req_f64(&m, "thinking.hush_secs")?,
                told_within_secs: req_f64(&m, "thinking.told_within_secs")?,
                soon_secs: req_f64(&m, "thinking.soon_secs")?,
                long_game_secs: req_f64(&m, "thinking.long_game_secs")?,
                screen_fresh_secs: req_f64(&m, "thinking.screen_fresh_secs")?,
                seen_for_secs: req_f64(&m, "thinking.seen_for_secs")?,
                go_on_max_added: req_usize(&m, "thinking.go_on_max_added")?,
            },
            snapshot: SnapshotSpec {
                history_lines: req_usize(&m, "snapshot.history_lines")?,
                answered_within_secs: req_f64(&m, "snapshot.answered_within_secs")?,
                thought_window_secs: req_f64(&m, "snapshot.thought_window_secs")?,
                corrected_within_secs: req_f64(&m, "snapshot.corrected_within_secs")?,
                correction_shown_secs: req_f64(&m, "snapshot.correction_shown_secs")?,
                earlier_gap_secs: req_f64(&m, "snapshot.earlier_gap_secs")?,
                earlier_lines: req_usize(&m, "snapshot.earlier_lines")?,
                lived_shown_secs: req_f64(&m, "snapshot.lived_shown_secs")?,
                lived_at_most: req_usize(&m, "snapshot.lived_at_most")?,
                came_back_secs: req_f64(&m, "snapshot.came_back_secs")?,
                told_away_min_secs: req_f64(&m, "snapshot.told_away_min_secs")?,
                told_away_max_secs: req_f64(&m, "snapshot.told_away_max_secs")?,
                perception_window_secs: req_f64(&m, "snapshot.perception_window_secs")?,
                max_perceptions: req_usize(&m, "snapshot.max_perceptions")?,
                plays_on_secs: req_f64(&m, "snapshot.plays_on_secs")?,
                known_earlier_chars: req_usize(&m, "snapshot.known_earlier_chars")?,
                talking_secs: req_f64(&m, "snapshot.talking_secs")?,
                greet_after_secs: req_f64(&m, "snapshot.greet_after_secs")?,
                scene_within_secs: req_f64(&m, "snapshot.scene_within_secs")?,
            },
            living_memory: LivingMemorySpec {
                assoc_step: req_f64(&m, "living_memory.assoc_step")?,
                assoc_max_weight: req_f64(&m, "living_memory.assoc_max_weight")?,
                assoc_half_life_secs: req_f64(&m, "living_memory.assoc_half_life_secs")?,
                assoc_ppr_floor: req_f64(&m, "living_memory.assoc_ppr_floor")?,
                assoc_hop_boost_max: req_f64(&m, "living_memory.assoc_hop_boost_max")?,
                assoc_prune_min_weight: req_f64(&m, "living_memory.assoc_prune_min_weight")?,
                assoc_max_co_recall_ids: req_usize(&m, "living_memory.assoc_max_co_recall_ids")?,
                salience_step: req_f64(&m, "living_memory.salience_step")?,
                salience_max_boost: req_f64(&m, "living_memory.salience_max_boost")?,
                salience_half_life_secs: req_f64(&m, "living_memory.salience_half_life_secs")?,
                surprise_eta: req_f64(&m, "living_memory.surprise_eta")?,
                surprise_ema_beta: req_f64(&m, "living_memory.surprise_ema_beta")?,
                surprise_momentum_half_life_secs: req_f64(
                    &m,
                    "living_memory.surprise_momentum_half_life_secs",
                )?,
                surprise_high_threshold: req_f64(&m, "living_memory.surprise_high_threshold")?,
                surprise_habituation_threshold: req_f64(
                    &m,
                    "living_memory.surprise_habituation_threshold",
                )?,
                surprise_inflection_emotion_floor: req_f64(
                    &m,
                    "living_memory.surprise_inflection_emotion_floor",
                )?,
                surprise_duplicate_cosine_floor: req_f64(
                    &m,
                    "living_memory.surprise_duplicate_cosine_floor",
                )?,
                surprise_protected_retention_min: req_f64(
                    &m,
                    "living_memory.surprise_protected_retention_min",
                )?,
                surprise_protected_retention_max: req_f64(
                    &m,
                    "living_memory.surprise_protected_retention_max",
                )?,
                surprise_habituated_retention_min: req_f64(
                    &m,
                    "living_memory.surprise_habituated_retention_min",
                )?,
                surprise_dishabituation_gain: req_f64(
                    &m,
                    "living_memory.surprise_dishabituation_gain",
                )?,
                hot_index_max_threads: req_usize(&m, "living_memory.hot_index_max_threads")?,
                hot_index_max_episodes: req_usize(&m, "living_memory.hot_index_max_episodes")?,
                hot_index_max_anchors: req_usize(&m, "living_memory.hot_index_max_anchors")?,
                hot_index_max_attitudes: req_usize(&m, "living_memory.hot_index_max_attitudes")?,
                hot_index_max_profiles: req_usize(&m, "living_memory.hot_index_max_profiles")?,
                hot_index_default_limit: req_usize(&m, "living_memory.hot_index_default_limit")?,
                hot_index_max_anchor_neighbors: req_usize(
                    &m,
                    "living_memory.hot_index_max_anchor_neighbors",
                )?,
            },
        })
    }

    pub fn parse_toml(raw: &str) -> Self {
        Self::try_parse_toml(raw).unwrap_or_else(|e| panic!("invalid runtime_spec.toml: {e}"))
    }

    pub fn global() -> &'static Self {
        static SPEC: OnceLock<MindSpec> = OnceLock::new();
        SPEC.get_or_init(|| Self::parse_toml(DEFAULT_SPEC_TOML))
    }
}

impl Default for MindSpec {
    fn default() -> Self {
        Self::parse_toml(DEFAULT_SPEC_TOML)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_spec_toml_loads_all_sections() {
        let spec = MindSpec::global();
        assert_eq!(spec.recall.max_recall_items, 6);
        assert!((spec.recall.link_threshold - 0.55).abs() < 1e-9);
        assert!(spec.habituation.decay_k > 0.0);
        assert_eq!(spec.epoch.daily_soft_watermark, 72_000);
        assert_eq!(spec.slots.steps_large_band, 1000);
        assert!((spec.living_memory.assoc_step - 0.22).abs() < 1e-9);
        assert_eq!(spec.living_memory.hot_index_max_episodes, 24);
    }

    #[test]
    fn runtime_spec_toml_fails_fast_on_missing_key() {
        let err = MindSpec::try_parse_toml("[recall]\nmax_recall_items = 6\n").unwrap_err();
        assert!(err.contains("missing runtime_spec.toml key"), "unexpected error: {err}");
    }
}
