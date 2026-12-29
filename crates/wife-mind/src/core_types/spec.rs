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

fn get_usize(m: &HashMap<String, String>, key: &str, fallback: usize) -> usize {
    m.get(key).and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn get_u32(m: &HashMap<String, String>, key: &str, fallback: u32) -> u32 {
    m.get(key).and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn get_i64(m: &HashMap<String, String>, key: &str, fallback: i64) -> i64 {
    m.get(key).and_then(|v| v.parse().ok()).unwrap_or(fallback)
}

fn get_f64(m: &HashMap<String, String>, key: &str, fallback: f64) -> f64 {
    m.get(key)
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(fallback)
}

impl MindSpec {
    pub fn parse_toml(raw: &str) -> Self {
        let m = parse_flat_toml(raw);
        Self {
            recall: RecallSpec {
                max_recall_items: get_usize(&m, "recall.max_recall_items", 6),
                max_lived_recall: get_usize(&m, "recall.max_lived_recall", 2),
                max_web_recall: get_usize(&m, "recall.max_web_recall", 2),
                max_own_recall: get_usize(&m, "recall.max_own_recall", 0),
                own_expansion_cap: get_usize(&m, "recall.own_expansion_cap", 16),
                web_expansion_cap: get_usize(&m, "recall.web_expansion_cap", 8),
                about_him_floor: get_f64(&m, "recall.about_him_floor", 0.30),
                sensory_at_most: get_usize(&m, "recall.sensory_at_most", 12),
                link_threshold: get_f64(&m, "recall.link_threshold", 0.55),
                links_at_most: get_usize(&m, "recall.links_at_most", 24),
                silence_bm25_floor: get_f64(&m, "recall.silence_bm25_floor", 0.55),
                silence_dense_floor: get_f64(&m, "recall.silence_dense_floor", 0.08),
                primary_bm25_min: get_f64(&m, "recall.primary_bm25_min", 0.65),
                primary_dense_min: get_f64(&m, "recall.primary_dense_min", 0.14),
                cross_modal_text_to_image: get_f64(&m, "recall.cross_modal_text_to_image", 0.67),
                cross_modal_text_to_audio: get_f64(&m, "recall.cross_modal_text_to_audio", 0.665),
                cross_modal_image_to_image: get_f64(&m, "recall.cross_modal_image_to_image", 0.91),
                cross_modal_audio_to_audio: get_f64(&m, "recall.cross_modal_audio_to_audio", 0.96),
                cross_modal_media_to_text: get_f64(&m, "recall.cross_modal_media_to_text", 0.70),
                temporal_link_window_secs: get_f64(&m, "recall.temporal_link_window_secs", 1800.0),
                ppr_alpha: get_f64(&m, "recall.ppr_alpha", 0.38),
                rrf_k: get_f64(&m, "recall.rrf_k", 20.0),
                event_drilldown_default_radius: get_usize(
                    &m,
                    "recall.event_drilldown_default_radius",
                    3,
                ),
                gemma_threshold_low: get_f64(&m, "recall.gemma_threshold_low", 0.52),
                gemma_threshold_mid: get_f64(&m, "recall.gemma_threshold_mid", 0.56),
                gemma_threshold_high: get_f64(&m, "recall.gemma_threshold_high", 0.58),
            },
            memory_decay: MemoryDecaySpec {
                half_life_days: get_f64(&m, "memory_decay.half_life_days", 30.0),
                fade_days: get_f64(&m, "memory_decay.fade_days", 7.0),
                faded_threshold: get_f64(&m, "memory_decay.faded_threshold", 0.1),
                web_search_days: get_f64(&m, "memory_decay.web_search_days", 30.0),
                felt_after_secs: get_f64(&m, "memory_decay.felt_after_secs", 3600.0),
                reinforcement_step: get_f64(&m, "memory_decay.reinforcement_step", 0.25),
                reinforcement_max: get_f64(&m, "memory_decay.reinforcement_max", 4.0),
                reconsolidation_decay_rate: get_f64(
                    &m,
                    "memory_decay.reconsolidation_decay_rate",
                    0.08,
                ),
                emotion_peak_decay_rate: get_f64(&m, "memory_decay.emotion_peak_decay_rate", 0.05),
            },
            habituation: HabituationSpec {
                decay_k: get_f64(&m, "habituation.decay_k", 0.45),
                min_arousal_floor: get_f64(&m, "habituation.min_arousal_floor", 0.08),
                novelty_recovery: get_f64(&m, "habituation.novelty_recovery", 0.18),
                recovery_half_life_secs: get_f64(
                    &m,
                    "habituation.recovery_half_life_secs",
                    604800.0,
                ),
                valence_ema_alpha: get_f64(&m, "habituation.valence_ema_alpha", 0.35),
                max_source_event_ids: get_usize(&m, "habituation.max_source_event_ids", 16),
                max_active_attitudes: get_usize(&m, "habituation.max_active_attitudes", 6),
                match_cosine_threshold: get_f64(&m, "habituation.match_cosine_threshold", 0.60),
            },
            reflection: ReflectionSpec {
                gap_secs: get_f64(&m, "reflection.gap_secs", 3600.0),
                min_user_turns: get_usize(&m, "reflection.min_user_turns", 3),
                max_tries: get_i64(&m, "reflection.max_tries", 3),
                part_char_budget: get_usize(&m, "reflection.part_char_budget", 12000),
                known_recent_limit: get_usize(&m, "reflection.known_recent_limit", 32),
                known_candidate_limit: get_usize(&m, "reflection.known_candidate_limit", 64),
                understanding_max_confirmed: get_usize(
                    &m,
                    "reflection.understanding_max_confirmed",
                    48,
                ),
                understanding_max_per_facet: get_usize(
                    &m,
                    "reflection.understanding_max_per_facet",
                    16,
                ),
                understanding_max_total_chars: get_usize(
                    &m,
                    "reflection.understanding_max_total_chars",
                    2400,
                ),
                profile_consolidate_gap_secs: get_f64(
                    &m,
                    "reflection.profile_consolidate_gap_secs",
                    21600.0,
                ),
                profile_consolidate_min_talks: get_usize(
                    &m,
                    "reflection.profile_consolidate_min_talks",
                    3,
                ),
                profile_events_limit: get_usize(&m, "reflection.profile_events_limit", 512),
                profile_memories_limit: get_usize(&m, "reflection.profile_memories_limit", 192),
                profile_char_budget: get_usize(&m, "reflection.profile_char_budget", 32000),
            },
            consolidation: ConsolidationSpec {
                tentative_prune_days: get_f64(&m, "consolidation.tentative_prune_days", 14.0),
                max_slices_per_theme: get_usize(&m, "consolidation.max_slices_per_theme", 16),
                max_duplicate_candidates: get_usize(
                    &m,
                    "consolidation.max_duplicate_candidates",
                    32,
                ),
                min_slices_for_theme: get_usize(&m, "consolidation.min_slices_for_theme", 2),
            },
            epoch: EpochSpec {
                daily_soft_watermark: get_usize(&m, "epoch.daily_soft_watermark", 72000),
                daily_hard_watermark: get_usize(&m, "epoch.daily_hard_watermark", 96000),
                daily_keep_recent: get_usize(&m, "epoch.daily_keep_recent", 48000),
                game_soft_watermark: get_usize(&m, "epoch.game_soft_watermark", 18000),
                game_hard_watermark: get_usize(&m, "epoch.game_hard_watermark", 24000),
                game_keep_recent: get_usize(&m, "epoch.game_keep_recent", 12000),
                silence_gap_secs: get_f64(&m, "epoch.silence_gap_secs", 300.0),
                max_episodic_bridge_chars: get_usize(&m, "epoch.max_episodic_bridge_chars", 2400),
                max_episodic_bridge_segments: get_usize(
                    &m,
                    "epoch.max_episodic_bridge_segments",
                    4,
                ),
            },
            slots: SlotsSpec {
                steps_small_band: get_u32(&m, "slots.steps_small_band", 500),
                steps_large_band: get_u32(&m, "slots.steps_large_band", 1000),
                steps_large_threshold: get_u32(&m, "slots.steps_large_threshold", 2000),
                posture_bucket_1_secs: get_u32(&m, "slots.posture_bucket_1_secs", 60),
                posture_bucket_2_secs: get_u32(&m, "slots.posture_bucket_2_secs", 300),
                posture_bucket_3_secs: get_u32(&m, "slots.posture_bucket_3_secs", 900),
                posture_bucket_4_secs: get_u32(&m, "slots.posture_bucket_4_secs", 1800),
                posture_bucket_5_secs: get_u32(&m, "slots.posture_bucket_5_secs", 3600),
            },
            daily_slices: DailySlicesSpec {
                max_slices: get_usize(&m, "daily_slices.max_slices", 48),
                max_total_chars: get_usize(&m, "daily_slices.max_total_chars", 6000),
                max_total_tokens: get_usize(&m, "daily_slices.max_total_tokens", 2048),
                max_pinned_care: get_usize(&m, "daily_slices.max_pinned_care", 12),
            },
            emotions: EmotionsSpec {
                afterglow_half_life_secs: get_f64(&m, "emotions.afterglow_half_life_secs", 720.0),
                afterglow_render_min: get_f64(&m, "emotions.afterglow_render_min", 0.15),
                inertia_peak_min: get_f64(&m, "emotions.inertia_peak_min", 0.55),
                inertia_min_secs: get_f64(&m, "emotions.inertia_min_secs", 480.0),
                inertia_max_secs: get_f64(&m, "emotions.inertia_max_secs", 1200.0),
                sleepiness_render_min: get_f64(&m, "emotions.sleepiness_render_min", 0.25),
                posture_hold_secs: get_f64(&m, "emotions.posture_hold_secs", 180.0),
            },
            thinking: ThinkingSpec {
                here_secs: get_f64(&m, "thinking.here_secs", 120.0),
                away_secs: get_f64(&m, "thinking.away_secs", 1800.0),
                playing_hold_secs: get_f64(&m, "thinking.playing_hold_secs", 10800.0),
                hush_secs: get_f64(&m, "thinking.hush_secs", 1800.0),
                told_within_secs: get_f64(&m, "thinking.told_within_secs", 21600.0),
                soon_secs: get_f64(&m, "thinking.soon_secs", 1800.0),
                long_game_secs: get_f64(&m, "thinking.long_game_secs", 3600.0),
                screen_fresh_secs: get_f64(&m, "thinking.screen_fresh_secs", 600.0),
                seen_for_secs: get_f64(&m, "thinking.seen_for_secs", 3600.0),
                go_on_max_added: get_usize(&m, "thinking.go_on_max_added", 2),
            },
            snapshot: SnapshotSpec {
                history_lines: get_usize(&m, "snapshot.history_lines", 256),
                answered_within_secs: get_f64(&m, "snapshot.answered_within_secs", 180.0),
                thought_window_secs: get_f64(&m, "snapshot.thought_window_secs", 21600.0),
                corrected_within_secs: get_f64(&m, "snapshot.corrected_within_secs", 180.0),
                correction_shown_secs: get_f64(&m, "snapshot.correction_shown_secs", 7200.0),
                earlier_gap_secs: get_f64(&m, "snapshot.earlier_gap_secs", 3600.0),
                earlier_lines: get_usize(&m, "snapshot.earlier_lines", 32),
                lived_shown_secs: get_f64(&m, "snapshot.lived_shown_secs", 172800.0),
                lived_at_most: get_usize(&m, "snapshot.lived_at_most", 16),
                came_back_secs: get_f64(&m, "snapshot.came_back_secs", 600.0),
                told_away_min_secs: get_f64(&m, "snapshot.told_away_min_secs", 3600.0),
                told_away_max_secs: get_f64(&m, "snapshot.told_away_max_secs", 43200.0),
                perception_window_secs: get_f64(&m, "snapshot.perception_window_secs", 3600.0),
                max_perceptions: get_usize(&m, "snapshot.max_perceptions", 48),
                plays_on_secs: get_f64(&m, "snapshot.plays_on_secs", 3600.0),
                known_earlier_chars: get_usize(&m, "snapshot.known_earlier_chars", 2048),
                talking_secs: get_f64(&m, "snapshot.talking_secs", 600.0),
                greet_after_secs: get_f64(&m, "snapshot.greet_after_secs", 21600.0),
                scene_within_secs: get_f64(&m, "snapshot.scene_within_secs", 10800.0),
            },
            living_memory: LivingMemorySpec {
                assoc_step: get_f64(&m, "living_memory.assoc_step", 0.22),
                assoc_max_weight: get_f64(&m, "living_memory.assoc_max_weight", 1.0),
                assoc_half_life_secs: get_f64(&m, "living_memory.assoc_half_life_secs", 14.0 * 86400.0),
                assoc_ppr_floor: get_f64(&m, "living_memory.assoc_ppr_floor", 0.18),
                assoc_hop_boost_max: get_f64(&m, "living_memory.assoc_hop_boost_max", 0.35),
                assoc_prune_min_weight: get_f64(&m, "living_memory.assoc_prune_min_weight", 0.02),
                assoc_max_co_recall_ids: get_usize(&m, "living_memory.assoc_max_co_recall_ids", 12),
                salience_step: get_f64(&m, "living_memory.salience_step", 0.12),
                salience_max_boost: get_f64(&m, "living_memory.salience_max_boost", 0.60),
                salience_half_life_secs: get_f64(&m, "living_memory.salience_half_life_secs", 7.0 * 86400.0),
                surprise_eta: get_f64(&m, "living_memory.surprise_eta", 0.65),
                surprise_ema_beta: get_f64(&m, "living_memory.surprise_ema_beta", 0.25),
                surprise_momentum_half_life_secs: get_f64(&m, "living_memory.surprise_momentum_half_life_secs", 1800.0),
                surprise_high_threshold: get_f64(&m, "living_memory.surprise_high_threshold", 0.55),
                surprise_habituation_threshold: get_f64(&m, "living_memory.surprise_habituation_threshold", 0.22),
                surprise_inflection_emotion_floor: get_f64(&m, "living_memory.surprise_inflection_emotion_floor", 0.70),
                surprise_duplicate_cosine_floor: get_f64(&m, "living_memory.surprise_duplicate_cosine_floor", 0.90),
                surprise_protected_retention_min: get_f64(&m, "living_memory.surprise_protected_retention_min", 1.5),
                surprise_protected_retention_max: get_f64(&m, "living_memory.surprise_protected_retention_max", 3.5),
                surprise_habituated_retention_min: get_f64(&m, "living_memory.surprise_habituated_retention_min", 0.25),
                surprise_dishabituation_gain: get_f64(&m, "living_memory.surprise_dishabituation_gain", 0.42),
                hot_index_max_threads: get_usize(&m, "living_memory.hot_index_max_threads", 12),
                hot_index_max_episodes: get_usize(&m, "living_memory.hot_index_max_episodes", 24),
                hot_index_max_anchors: get_usize(&m, "living_memory.hot_index_max_anchors", 16),
                hot_index_max_attitudes: get_usize(&m, "living_memory.hot_index_max_attitudes", 12),
                hot_index_max_profiles: get_usize(&m, "living_memory.hot_index_max_profiles", 16),
                hot_index_default_limit: get_usize(&m, "living_memory.hot_index_default_limit", 6),
                hot_index_max_anchor_neighbors: get_usize(&m, "living_memory.hot_index_max_anchor_neighbors", 4),
            },
        }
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
    fn runtime_spec_toml_declares_all_living_memory_keys() {
        let parsed = parse_flat_toml(DEFAULT_SPEC_TOML);
        let required = [
            "living_memory.assoc_step",
            "living_memory.assoc_max_weight",
            "living_memory.assoc_half_life_secs",
            "living_memory.assoc_ppr_floor",
            "living_memory.assoc_hop_boost_max",
            "living_memory.assoc_prune_min_weight",
            "living_memory.assoc_max_co_recall_ids",
            "living_memory.salience_step",
            "living_memory.salience_max_boost",
            "living_memory.salience_half_life_secs",
            "living_memory.surprise_eta",
            "living_memory.surprise_ema_beta",
            "living_memory.surprise_momentum_half_life_secs",
            "living_memory.surprise_high_threshold",
            "living_memory.surprise_habituation_threshold",
            "living_memory.surprise_inflection_emotion_floor",
            "living_memory.surprise_duplicate_cosine_floor",
            "living_memory.surprise_protected_retention_min",
            "living_memory.surprise_protected_retention_max",
            "living_memory.surprise_habituated_retention_min",
            "living_memory.surprise_dishabituation_gain",
            "living_memory.hot_index_max_threads",
            "living_memory.hot_index_max_episodes",
            "living_memory.hot_index_max_anchors",
            "living_memory.hot_index_max_attitudes",
            "living_memory.hot_index_max_profiles",
            "living_memory.hot_index_default_limit",
            "living_memory.hot_index_max_anchor_neighbors",
        ];
        for key in required {
            assert!(
                parsed.contains_key(key),
                "missing declarative key in resources/runtime_spec.toml: {key}"
            );
        }
    }
}
