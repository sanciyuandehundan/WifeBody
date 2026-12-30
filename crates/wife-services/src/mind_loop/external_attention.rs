//! Layer 3 (`mind_loop/external_attention`): 0-VRAM Multi-Factor External Attention & Salience Router.
//!
//! Replaces flat "dump all 47 slots into L5" context stuffing with budgeted multi-factor salience
//! scoring across all active `SenseSlotId`s, cross-modal `SpatiotemporalObservation`s, recalled
//! `WifeMemory v2` memories, `lived_attitudes` habituation, and 16D `SensoryIntuition` deltas:
//!
//!   `salience = w_recency * recency
//!             + w_novelty * novelty_or_persistence
//!             + w_sim * semantic_similarity
//!             + w_intuition * intuition_16d_delta
//!             + w_care * urgency_or_care_priority`
//!
//! Outputs a budgeted `AttentionSelection` (`AttentionPacket`) with:
//! - `essential_slots`: always pinned (voice/input mode, mood/body/intimacy/sleep, privacy guard)
//! - `foreground_slots`: top-K highest-salience active sensory slots for this moment
//! - `spatiotemporal_focus`: top-M multi-hour persistence / cross-modal change observations
//! - `dropped_background_slots`: low-salience unchanged background noise withheld from L5
//! - `proactive_wake`: organic cross-modal proactive wake decision honoring third-person privacy
//!   guard (NEVER speaks aloud when third person is present), `PreferencePolicy::{proactive_enabled,
//!   quiet_modes, dnd_range}`, sleep companion, mid-video suppression, and anti-nagging cooldowns.
//!
//! Strictly Layer 3: ZERO regex, ZERO programmatic NLP/keyword lists, ZERO scattered magic
//! constants (all weights/thresholds in `resources/runtime_spec.toml`), ZERO `bootstrap` imports.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use parking_lot::Mutex;
use wife_i18n::HerLocale;
use wife_mind::context_epoch::ContextEpochState;
use wife_mind::db::Database;
use wife_mind::intuition::SensoryIntuition;
use wife_mind::lived_attitudes::match_attitudes;
use wife_mind::policy::PreferencePolicy;
use wife_mind::slots::{
    render_slot_value, AudioKind, HrLevel, MicroMotionKind, PhoneStateKind, RefreshMode,
    SensePayload, SenseSlot, SenseSlotId, SenseSlotStore, SlotValue, SpatiotemporalCue, VocalKind,
};
use wife_mind::snapshot::BeatMode;

use crate::models::traits::{ExternalAttentionSpec, MultimodalEmbedder, ServicesSpec};
use crate::mind_loop::subconscious::SubconsciousSnapshot;
use crate::senses::spatiotemporal::{
    domain_for_slot, SenseDomain, SpatiotemporalKind, SpatiotemporalObservation,
};
use crate::senses::world_state::{trend_slot_for_domain, LiveWorld};

/// One scored sensory slot in the attention routing decision.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredSlot {
    pub id: SenseSlotId,
    pub salience: f32,
    pub reason: String,
}

/// One scored cross-modal spatiotemporal observation selected for foreground context.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredSpatiotemporal {
    pub observation: SpatiotemporalObservation,
    pub salience: f32,
}

/// Organic cross-modal proactive wake decision produced by `ExternalAttention`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProactiveWakeDecision {
    pub should_wake: bool,
    pub beat_mode: BeatMode,
    pub reason: String,
    pub trigger_note: String,
    pub salience: f32,
    pub attach_camera: bool,
    pub attach_screen: bool,
}

/// Budgeted attention packet passed from `ExternalAttention` to dynamic L5 prompt assembly.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AttentionSelection {
    pub essential_slots: Vec<SenseSlotId>,
    pub foreground_slots: Vec<ScoredSlot>,
    pub spatiotemporal_focus: Vec<ScoredSpatiotemporal>,
    pub dropped_background_slots: Vec<ScoredSlot>,
    pub proactive_wake: ProactiveWakeDecision,
}

/// Canonical ergonomic alias (`AttentionPacket`).
pub type AttentionPacket = AttentionSelection;

impl AttentionSelection {
    /// Returns the ordered, deduplicated list of `SenseSlotId`s to render into L5
    /// (`essential_slots` first, followed by highest-salience `foreground_slots`).
    pub fn focused_slot_ids(&self) -> Vec<SenseSlotId> {
        let mut seen = HashSet::with_capacity(
            self.essential_slots.len() + self.foreground_slots.len(),
        );
        let mut out = Vec::with_capacity(
            self.essential_slots.len() + self.foreground_slots.len(),
        );
        for &id in &self.essential_slots {
            if seen.insert(id) {
                out.push(id);
            }
        }
        for s in &self.foreground_slots {
            if seen.insert(s.id) {
                out.push(s.id);
            }
        }
        out
    }

    /// Returns the deduplicated set of canonical 47-slot `SenseSlotId`s to allow through
    /// `SenseAssembler` (essential slots + foreground slots + active `*Trend` slots).
    pub fn focused_sense_slot_ids(&self) -> HashSet<SenseSlotId> {
        let mut out = HashSet::with_capacity(
            self.essential_slots.len()
                + self.foreground_slots.len()
                + self.spatiotemporal_focus.len(),
        );
        for &id in &self.essential_slots {
            out.insert(id);
        }
        for s in &self.foreground_slots {
            out.insert(s.id);
        }
        for s in &self.spatiotemporal_focus {
            out.insert(trend_slot_for_domain(s.observation.domain));
        }
        out
    }

    /// Returns structured `SpatiotemporalCue`s rendered via `HerLocale` in L5.
    pub fn spatiotemporal_cues(&self) -> Vec<SpatiotemporalCue> {
        self.spatiotemporal_focus
            .iter()
            .map(|s| s.observation.cue.clone())
            .collect()
    }

    /// Returns `(SenseDomain, subject_key)` identifiers to mark delivered AFTER turn completion.
    pub fn surfaced_spatiotemporal_keys(&self) -> Vec<(SenseDomain, String)> {
        self.spatiotemporal_focus
            .iter()
            .map(|s| (s.observation.domain, s.observation.subject_key.clone()))
            .collect()
    }
}

/// Typed request struct for `ExternalAttention::select` (<= 5 params).
pub struct AttentionSelectRequest<'a> {
    pub her: &'a HerLocale<'a>,
    pub slots: &'a SenseSlotStore,
    pub epoch: Option<&'a ContextEpochState>,
    pub query_text: &'a str,
    pub trigger_note: Option<&'a str>,
    pub recalled_memories: &'a [(i64, String)],
    pub subconscious: &'a SubconsciousSnapshot,
    pub policy: Option<&'a PreferencePolicy>,
    pub local_hour: u8,
    pub db: Option<&'a Arc<Database>>,
    pub now: f64,
}

#[derive(Clone, Default)]
struct Features {
    vector: Option<Arc<[f32]>>,
    intuition: Option<f32>,
}

#[derive(Default)]
struct SceneCache {
    generation: u64,
    entries: HashMap<String, Features>,
}

struct Scene {
    query: Option<Arc<[f32]>>,
    entries: HashMap<String, Features>,
}

impl Scene {
    fn similarity(&self, text: &str) -> Option<f32> {
        let query = self.query.as_deref()?;
        let vector = self.entries.get(text.trim())?.vector.as_deref()?;
        Some(((cosine_similarity_f32(query, vector) + 1.0) * 0.5).clamp(0.0, 1.0))
    }
}

/// 0-VRAM cross-modal external attention & salience router.
pub struct ExternalAttention {
    world: Arc<LiveWorld>,
    embedder: Option<Arc<dyn MultimodalEmbedder>>,
    intuition: Option<Arc<SensoryIntuition>>,
    spec: ExternalAttentionSpec,
    last_proactive_wake_at: Mutex<Option<f64>>,
    features: Mutex<SceneCache>,
}

impl ExternalAttention {
    pub fn new(
        world: Arc<LiveWorld>,
        embedder: Option<Arc<dyn MultimodalEmbedder>>,
        intuition: Option<Arc<SensoryIntuition>>,
    ) -> Self {
        Self::with_spec(
            world,
            embedder,
            intuition,
            ServicesSpec::global().external_attention.clone(),
        )
    }

    pub fn with_spec(
        world: Arc<LiveWorld>,
        embedder: Option<Arc<dyn MultimodalEmbedder>>,
        intuition: Option<Arc<SensoryIntuition>>,
        spec: ExternalAttentionSpec,
    ) -> Self {
        Self {
            world,
            embedder,
            intuition,
            spec,
            last_proactive_wake_at: Mutex::new(None),
            features: Mutex::new(SceneCache::default()),
        }
    }

    /// Records that a proactive cross-modal wake was dispatched, activating anti-nagging cooldown.
    pub fn record_proactive_wake(&self, at: f64) {
        if at.is_finite() {
            *self.last_proactive_wake_at.lock() = Some(at);
        }
    }

    /// Clears proactive cooldown state (called on character switch to prevent cross-character leak).
    pub fn reset_proactive_cooldown(&self) {
        *self.last_proactive_wake_at.lock() = None;
        let mut cache = self.features.lock();
        cache.generation += 1;
        cache.entries.clear();
    }

    /// Computes a budgeted `AttentionSelection` across all active sensory slots,
    /// cross-modal spatiotemporal observations, recalled memories, and subconscious state.
    pub fn select(&self, req: &AttentionSelectRequest<'_>) -> AttentionSelection {
        let now = req.now;
        let privacy_guarded =
            req.subconscious.privacy_guarded || self.world.third_person_present(now);
        let active_st = self.world.spatiotemporal().active_observations(now);

        let mut domain_st_peak: HashMap<SenseDomain, f32> = HashMap::new();
        for obs in &active_st {
            let entry = domain_st_peak.entry(obs.domain).or_insert(0.0);
            if obs.salience > *entry {
                *entry = obs.salience;
            }
        }

        let query_ctx = build_query_context(req.query_text, req.trigger_note, req.recalled_memories);
        let mut candidates = Vec::new();

        let mut essential_slots = Vec::new();
        let mut candidate_slots = Vec::new();

        for slot in req.slots.iter() {
            if !slot.is_payload_valid(now) {
                continue;
            }
            let slot_id = slot.spec.id;
            let Some(SensePayload::Value(val)) = slot.payload.as_ref() else {
                continue;
            };
            if is_essential_slot(slot_id, val, privacy_guarded) {
                essential_slots.push(slot_id);
                continue;
            }
            let rendered = render_slot_value(req.her, val).into_string();
            candidates.push((slot, slot_id, val, rendered));
        }
        let observations: Vec<_> = active_st.into_iter().map(|obs| {
            let rendered = obs.render_for_her(req.her);
            (obs, rendered)
        }).collect();
        let texts = candidates.iter().map(|(_, _, _, text)| text.as_str())
            .chain(observations.iter().map(|(_, text)| text.as_str()));
        let scene = self.scene(&query_ctx, texts);
        for (slot, slot_id, val, rendered) in candidates {
            let scored = self.score_slot_entry(&SlotScoreContext {
                slot,
                slot_id,
                value: val,
                rendered: &rendered,
                epoch: req.epoch,
                scene: &scene,
                subconscious: req.subconscious,
                db: req.db,
                domain_st_peak: &domain_st_peak,
                now,
            });
            candidate_slots.push(scored);
        }

        candidate_slots.sort_by(|a, b| {
            b.salience
                .total_cmp(&a.salience)
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut foreground_slots = Vec::new();
        let mut dropped_background_slots = Vec::new();
        for item in candidate_slots {
            if item.salience >= self.spec.min_foreground_salience
                && foreground_slots.len() < self.spec.max_foreground_slots
            {
                foreground_slots.push(item);
            } else {
                dropped_background_slots.push(item);
            }
        }

        let mut scored_st: Vec<ScoredSpatiotemporal> = observations
            .into_iter()
            .map(|(obs, rendered)| {
                let salience = self.score_spatiotemporal_obs(&ObsScoreContext {
                    obs: &obs,
                    rendered: &rendered,
                    scene: &scene,
                    sub: req.subconscious,
                    now,
                });
                ScoredSpatiotemporal {
                    observation: obs,
                    salience,
                }
            })
            .collect();
        scored_st.sort_by(|a, b| {
            b.salience
                .total_cmp(&a.salience)
                .then_with(|| b.observation.detected_at.total_cmp(&a.observation.detected_at))
        });
        let spatiotemporal_focus: Vec<ScoredSpatiotemporal> = scored_st
            .into_iter()
            .filter(|s| s.salience >= self.spec.min_foreground_salience)
            .take(self.spec.max_spatiotemporal_focus)
            .collect();

        let proactive_wake = self.evaluate_proactive_wake(&ProactiveEvalContext {
            slots: req.slots,
            spatiotemporal_focus: &spatiotemporal_focus,
            sub: req.subconscious,
            policy: req.policy,
            local_hour: req.local_hour,
            privacy_guarded,
            now,
        });

        AttentionSelection {
            essential_slots,
            foreground_slots,
            spatiotemporal_focus,
            dropped_background_slots,
            proactive_wake,
        }
    }

    // Retain only this selection's rendered values. Never hold the cache mutex
    // through an encoder call or reuse time-dependent salience and policy scores.
    fn scene<'a>(&self, query: &str, texts: impl Iterator<Item = &'a str>) -> Scene {
        let query = query.trim();
        let mut unique = HashSet::new();
        let candidates: Vec<_> = texts.map(str::trim)
            .filter(|text| !text.is_empty() && unique.insert(*text)).collect();
        let mut keys = candidates.clone();
        if !query.is_empty() && unique.insert(query) {
            keys.push(query);
        }
        let mut entries = HashMap::with_capacity(keys.len());
        let generation = {
            let cache = self.features.lock();
            for &key in &keys {
                entries.insert(key.to_owned(), cache.entries.get(key).cloned().unwrap_or_default());
            }
            cache.generation
        };
        if let Some(encoder) = self.embedder.as_ref().filter(|_| !query.is_empty()) {
            let missing: Vec<String> = keys.iter().filter(|key| entries[**key].vector.is_none())
                .map(|key| key.to_string()).collect();
            if !missing.is_empty() {
                match encoder.embed_texts(&missing) {
                    Ok(vectors) if vectors.len() == missing.len() => {
                        for (key, vector) in missing.iter().zip(vectors) {
                            if !vector.is_empty() {
                                entries.get_mut(key).unwrap().vector = Some(vector.into());
                            }
                        }
                    }
                    Ok(_) => tracing::warn!("Incomplete attention embedding batch"),
                    Err(err) => tracing::warn!("Attention embeddings unavailable: {err}"),
                }
            }
        }
        if let Some(intuition) = &self.intuition {
            let missing: Vec<_> = candidates.into_iter().filter(|key| entries[*key].intuition.is_none()).collect();
            if !missing.is_empty() {
                match intuition.match_texts(&missing, "") {
                    Ok(hits) => {
                        for (key, hit) in missing.into_iter().zip(hits) {
                            entries.get_mut(key).unwrap().intuition = Some(hit.map_or(0.0, |h| h.strength as f32));
                        }
                    }
                    Err(err) => tracing::warn!("Attention intuition unavailable: {err}"),
                }
            }
        }
        let query = entries.get(query).and_then(|f| f.vector.clone());
        let mut cache = self.features.lock();
        if cache.generation == generation {
            cache.entries = entries.clone();
        }
        Scene { query, entries }
    }

    fn intuition_strength(&self, text: &str, sub: &SubconsciousSnapshot, scene: &Scene) -> f32 {
        let peak = sub.live_emotions.iter().copied().fold(0.0f32, f32::max)
            * self.spec.live_emotion_intuition_scale;
        let strength = scene.entries.get(text.trim()).and_then(|f| f.intuition).unwrap_or_default();
        peak.max(strength).clamp(0.0, 1.0)
    }

    fn score_slot_entry(&self, ctx: &SlotScoreContext<'_>) -> ScoredSlot {
        let ch_state = self.world.spatiotemporal().channel_state(ctx.slot_id);
        let unchanged_secs = if ctx.slot.spec.refresh_mode == RefreshMode::Event {
            (ctx.now - ctx.slot.updated_at).max(0.0)
        } else {
            ch_state
                .as_ref()
                .map(|c| (ctx.now - c.last_changed_at).max(c.unchanged_secs).max(0.0))
                .unwrap_or_else(|| (ctx.now - ctx.slot.updated_at).max(0.0))
        };
        let half_life = self.spec.recency_half_life_secs.max(10.0);
        let recency = (-std::f64::consts::LN_2 * (unchanged_secs / half_life)).exp() as f32;

        let already_emitted = ctx.epoch.is_some_and(|ep| {
            !ep.needs_full_snapshot && ctx.slot.revision <= ep.last_emitted_sense_rev(ctx.slot_id)
        });

        let passive_stopped = matches!(
            ctx.value,
            SlotValue::MediaStopped
                | SlotValue::AmbientQuiet
                | SlotValue::PcAudio {
                    kind: AudioKind::Silence,
                    ..
                }
        );
        let domain_boost = if passive_stopped {
            0.0
        } else {
            domain_for_slot(ctx.slot_id)
                .and_then(|d| ctx.domain_st_peak.get(&d).copied())
                .unwrap_or(0.0)
        };

        let mut novelty_or_persistence =
            if !already_emitted && unchanged_secs <= self.spec.fresh_novelty_window_secs {
                self.spec.fresh_novelty_score
            } else if domain_boost > 0.0 {
                domain_boost
            } else {
                (self.spec.stale_novelty_scale * recency).clamp(0.0, self.spec.stale_novelty_cap)
            };

        if let Some(db) = ctx.db {
            if !ctx.rendered.trim().is_empty() {
                let floor = ServicesSpec::global().subconscious.habituation_arousal_floor;
                let matched = match_attitudes(db, &[ctx.rendered], None, 1);
                if let Some(first) = matched.first() {
                    let arousal = first.attitude.arousal_intensity.clamp(floor, 1.0) as f32;
                    novelty_or_persistence *= arousal;
                }
            }
        }

        let sem_sim = ctx.scene.similarity(ctx.rendered);
        let intuition_delta = self
            .intuition_strength(ctx.rendered, ctx.subconscious, ctx.scene)
            .max(slot_affective_prior(&self.spec, ctx.value));
        let care_priority = slot_care_priority(&self.spec, ctx.slot_id, ctx.value)
            .max(domain_boost * self.spec.domain_care_boost_scale);

        let salience = self.combine_factors(&SalienceFactors {
            recency,
            novelty_persistence: novelty_or_persistence,
            semantic_sim: sem_sim,
            intuition_delta,
            care_priority,
        });
        let reason = format!(
            "r={:.2} n={:.2} s={:.2} i={:.2} c={:.2}",
            recency,
            novelty_or_persistence,
            sem_sim.unwrap_or(0.0),
            intuition_delta,
            care_priority
        );
        ScoredSlot {
            id: ctx.slot_id,
            salience,
            reason,
        }
    }

    fn score_spatiotemporal_obs(&self, ctx: &ObsScoreContext<'_>) -> f32 {
        let age = (ctx.now - ctx.obs.detected_at).max(0.0);
        let half_life = (self.spec.recency_half_life_secs * self.spec.st_recency_half_life_mult)
            .max(self.spec.st_recency_half_life_min_secs);
        let recency = (-std::f64::consts::LN_2 * (age / half_life)).exp() as f32;
        let persistence_curve = ctx.obs.salience.clamp(0.0, 1.0);
        let sem_sim = ctx.scene.similarity(ctx.rendered).map(|sim| sim.max(self.spec.st_query_sim_floor));
        let intuition_delta = self
            .intuition_strength(ctx.rendered, ctx.sub, ctx.scene)
            .max(ctx.obs.care_priority * self.spec.st_care_intuition_scale);
        let care_priority = ctx.obs.care_priority.clamp(0.0, 1.0);

        self.combine_factors(&SalienceFactors {
            recency,
            novelty_persistence: persistence_curve,
            semantic_sim: sem_sim,
            intuition_delta,
            care_priority,
        })
    }

    fn combine_factors(&self, f: &SalienceFactors) -> f32 {
        let mut w_sum = self.spec.weight_recency
            + self.spec.weight_novelty_persistence
            + self.spec.weight_intuition_delta
            + self.spec.weight_care_priority;
        let mut raw = self.spec.weight_recency * f.recency.clamp(0.0, 1.0)
            + self.spec.weight_novelty_persistence * f.novelty_persistence.clamp(0.0, 1.0)
            + self.spec.weight_intuition_delta * f.intuition_delta.clamp(0.0, 1.0)
            + self.spec.weight_care_priority * f.care_priority.clamp(0.0, 1.0);
        if let Some(sim) = f.semantic_sim {
            w_sum += self.spec.weight_semantic_sim;
            raw += self.spec.weight_semantic_sim * sim.clamp(0.0, 1.0);
        }
        (raw / w_sum.max(1e-6)).clamp(0.0, 1.0)
    }

    fn evaluate_proactive_wake(&self, ctx: &ProactiveEvalContext<'_>) -> ProactiveWakeDecision {
        // Hard privacy invariant: while a third person is present, NEVER fall through to any
        // audible proactive branch regardless of attention_tension or spatiotemporal salience.
        if ctx.privacy_guarded {
            if ctx.sub.should_wake_conscious() {
                return ProactiveWakeDecision {
                    should_wake: true,
                    beat_mode: BeatMode::Silent,
                    reason: "privacy_guard".to_string(),
                    trigger_note: ctx.sub.third_person_reason.clone(),
                    salience: ctx.sub.attention_tension,
                    attach_camera: false,
                    attach_screen: false,
                };
            }
            return ProactiveWakeDecision::default();
        }

        // Enforce PreferencePolicy proactive_enabled, quiet_modes, and dnd_range.
        let user_state = self.world.active_user_state();
        if let Some(policy) = ctx.policy {
            if !policy.allows_proactive(&user_state, ctx.local_hour) {
                return ProactiveWakeDecision::default();
            }
        }

        // Global anti-nagging proactive cooldown.
        if let Some(last) = *self.last_proactive_wake_at.lock() {
            if ctx.now - last < self.spec.proactive_cooldown_secs {
                return ProactiveWakeDecision::default();
            }
        }

        let sleep_active = ctx
            .slots
            .slot(SenseSlotId::SleepCompanion)
            .is_payload_valid(ctx.now);
        let focused_dnd = ctx
            .slots
            .slot(SenseSlotId::PhonePowerFocus)
            .is_payload_valid(ctx.now)
            && matches!(
                ctx.slots.slot(SenseSlotId::PhonePowerFocus).payload.as_ref(),
                Some(SensePayload::Value(SlotValue::PhonePowerFocus(
                    PhoneStateKind::Focused
                )))
            );
        let watching_video = self.world.is_watching_video();

        if let Some(top) = ctx.spatiotemporal_focus.first() {
            let obs = &top.observation;
            let urgent_care = matches!(
                obs.kind,
                SpatiotemporalKind::MobileHrDrift | SpatiotemporalKind::AmbientVocalFatigue
            );
            if sleep_active && !urgent_care {
                return ProactiveWakeDecision::default();
            }
            if focused_dnd && !urgent_care {
                return ProactiveWakeDecision::default();
            }
            if watching_video && !urgent_care {
                return ProactiveWakeDecision::default();
            }
            if top.salience >= self.spec.proactive_wake_threshold {
                // Leave trigger_note empty so the cue enters L5 strictly ONCE via
                // `spatiotemporal_cues` (rendered through HerLocale), preventing double-injection.
                return ProactiveWakeDecision {
                    should_wake: true,
                    beat_mode: BeatMode::Proactive,
                    reason: format!("spatiotemporal:{}", obs.kind.as_str()),
                    trigger_note: String::new(),
                    salience: top.salience,
                    attach_camera: obs.domain == SenseDomain::Camera,
                    attach_screen: obs.domain == SenseDomain::Screen,
                };
            }
        }

        if ctx.sub.should_wake_conscious() && !sleep_active && !focused_dnd && !watching_video {
            let note = ctx
                .sub
                .last_proust_hit
                .clone()
                .unwrap_or_default();
            return ProactiveWakeDecision {
                should_wake: true,
                beat_mode: BeatMode::Proactive,
                reason: "subconscious_salience".to_string(),
                trigger_note: note,
                salience: ctx.sub.attention_tension,
                attach_camera: false,
                attach_screen: false,
            };
        }

        ProactiveWakeDecision::default()
    }
}

struct SalienceFactors {
    recency: f32,
    novelty_persistence: f32,
    semantic_sim: Option<f32>,
    intuition_delta: f32,
    care_priority: f32,
}

struct SlotScoreContext<'a> {
    slot: &'a SenseSlot,
    slot_id: SenseSlotId,
    value: &'a SlotValue,
    rendered: &'a str,
    epoch: Option<&'a ContextEpochState>,
    scene: &'a Scene,
    subconscious: &'a SubconsciousSnapshot,
    db: Option<&'a Arc<Database>>,
    domain_st_peak: &'a HashMap<SenseDomain, f32>,
    now: f64,
}

struct ObsScoreContext<'a> {
    obs: &'a SpatiotemporalObservation,
    rendered: &'a str,
    scene: &'a Scene,
    sub: &'a SubconsciousSnapshot,
    now: f64,
}

struct ProactiveEvalContext<'a> {
    slots: &'a SenseSlotStore,
    spatiotemporal_focus: &'a [ScoredSpatiotemporal],
    sub: &'a SubconsciousSnapshot,
    policy: Option<&'a PreferencePolicy>,
    local_hour: u8,
    privacy_guarded: bool,
    now: f64,
}

/// Returns true for core proprioceptive, conversational, and safety slots that are ALWAYS
/// pinned in L5 whenever valid.
pub fn is_essential_slot(id: SenseSlotId, _value: &SlotValue, privacy_guarded: bool) -> bool {
    match id {
        SenseSlotId::InputMode
        | SenseSlotId::AsrUnsure
        | SenseSlotId::VoiceProsody
        | SenseSlotId::HerMood
        | SenseSlotId::HerBody
        | SenseSlotId::HerSomatic
        | SenseSlotId::IntimatePhase
        | SenseSlotId::ClimateWarm
        | SenseSlotId::SleepCompanion
        | SenseSlotId::InterruptedUnsaid
        | SenseSlotId::BackAfter
        | SenseSlotId::HerActivity
        | SenseSlotId::DueThread
        | SenseSlotId::TimeAnchor
        | SenseSlotId::ProactiveTrigger
        | SenseSlotId::VisualObservation
        | SenseSlotId::Calculation
        | SenseSlotId::SupersededFact
        | SenseSlotId::AddonActionReceipts => true,
        SenseSlotId::CameraScene => privacy_guarded,
        _ => false,
    }
}

fn slot_affective_prior(spec: &ExternalAttentionSpec, value: &SlotValue) -> f32 {
    match value {
        SlotValue::MicroExpr(_) => spec.affective_micro_expr,
        SlotValue::VocalEvent(
            VocalKind::Sob | VocalKind::LongSigh | VocalKind::Cough | VocalKind::Gasp,
        ) => spec.affective_vocal_urgent,
        SlotValue::VocalEvent(_) => spec.affective_vocal_general,
        SlotValue::Hr(HrLevel::Spike) => spec.affective_hr_spike,
        SlotValue::Hr(HrLevel::Elevated) => spec.affective_hr_elevated,
        SlotValue::AudioExposureLoud => spec.affective_audio_loud,
        SlotValue::HeadMicro(MicroMotionKind::DeskHeadRest | MicroMotionKind::BedTossing) => {
            spec.affective_head_micro
        }
        SlotValue::PhoneNight(PhoneStateKind::DarkRoom | PhoneStateKind::LateWake) => {
            spec.affective_phone_night
        }
        _ => spec.affective_default,
    }
}

fn slot_care_priority(spec: &ExternalAttentionSpec, id: SenseSlotId, value: &SlotValue) -> f32 {
    match (id, value) {
        (SenseSlotId::Hr, SlotValue::Hr(HrLevel::Spike)) => spec.care_hr_spike,
        (SenseSlotId::Hr, SlotValue::Hr(HrLevel::Elevated)) => spec.care_hr_elevated,
        (SenseSlotId::AudioExposureLoud, _) => spec.care_audio_loud,
        (
            SenseSlotId::VocalEvent,
            SlotValue::VocalEvent(VocalKind::Sob | VocalKind::Cough | VocalKind::LongSigh),
        ) => spec.care_vocal_urgent,
        (SenseSlotId::VocalEvent, _) => spec.care_vocal_general,
        (SenseSlotId::MicroExpr, _) => spec.care_micro_expr,
        (
            SenseSlotId::HeadMicro,
            SlotValue::HeadMicro(MicroMotionKind::DeskHeadRest | MicroMotionKind::BedTossing),
        ) => spec.care_head_micro,
        (
            SenseSlotId::PhoneNight,
            SlotValue::PhoneNight(PhoneStateKind::DarkRoom | PhoneStateKind::LateWake),
        ) => spec.care_phone_night,
        (SenseSlotId::CameraScene, _) => spec.care_camera_scene,
        (SenseSlotId::ScreenVision, _) => spec.care_screen_vision,
        (SenseSlotId::ScreenOcr, _) => spec.care_screen_ocr,
        (SenseSlotId::ScreenDelta, _) => spec.care_screen_delta,
        (
            SenseSlotId::PcAudio,
            SlotValue::PcAudio {
                kind: AudioKind::Silence,
                ..
            },
        ) => spec.care_passive_stopped,
        (SenseSlotId::PcAudio, _) => spec.care_pc_audio,
        (SenseSlotId::MediaPlaying, SlotValue::MediaStopped) => spec.care_passive_stopped,
        (SenseSlotId::AmbientSound, SlotValue::AmbientQuiet) => spec.care_ambient_quiet,
        (SenseSlotId::Steps, _) => spec.care_steps,
        (SenseSlotId::PhonePowerFocus, _) => spec.care_phone_power,
        (SenseSlotId::Earbud, _) => spec.care_earbud,
        (SenseSlotId::Motion, _) => spec.care_motion,
        _ => spec.care_default,
    }
}

fn build_query_context(
    query_text: &str,
    trigger_note: Option<&str>,
    recalled_memories: &[(i64, String)],
) -> String {
    let mut parts = Vec::new();
    if !query_text.trim().is_empty() {
        parts.push(query_text.trim());
    }
    if let Some(note) = trigger_note.map(str::trim).filter(|s| !s.is_empty()) {
        parts.push(note);
    }
    for (_, mem) in recalled_memories.iter().take(2) {
        let t = mem.trim();
        if !t.is_empty() {
            parts.push(t);
        }
    }
    parts.join(" ")
}

fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wife_i18n::{Lang, LocaleContext};
    use wife_mind::slots::{EarbudStateKind, InputKind, MotionKind, PostureKind, StepsActivity};

    #[test]
    fn attention_batches_unique_misses_and_reuses_unchanged_slots() {
        #[derive(Default)]
        struct Recorder(Mutex<Vec<Vec<String>>>);
        impl MultimodalEmbedder for Recorder {
            fn embed_texts(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
                self.0.lock().push(texts.to_vec());
                Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
            }
            fn embed_image_rgb(&self, _: &crate::models::traits::RgbFrame) -> anyhow::Result<Vec<f32>> {
                unreachable!()
            }
        }
        let encoder = Arc::new(Recorder::default());
        let attn = ExternalAttention::new(Arc::new(LiveWorld::new()), Some(encoder.clone()), None);
        let first = attn.scene("query", ["one", "two", "one"].into_iter());
        assert_eq!(first.similarity("one"), Some(1.0));
        attn.scene("query", ["one", "two"].into_iter());
        attn.scene("query", ["one", "changed"].into_iter());
        assert_eq!(encoder.0.lock().as_slice(), &[vec!["one", "two", "query"], vec!["changed"]]);
        attn.reset_proactive_cooldown();
        attn.scene("query", ["one", "changed"].into_iter());
        assert_eq!(encoder.0.lock().len(), 3);
    }

    #[test]
    fn runtime_spec_external_attention_section_deserializes() {
        let spec = &ServicesSpec::global().external_attention;
        assert_eq!(spec.max_foreground_slots, 8);
        assert_eq!(spec.max_spatiotemporal_focus, 3);
        assert!((spec.min_foreground_salience - 0.25).abs() < 1e-6);
        assert!((spec.proactive_wake_threshold - 0.65).abs() < 1e-6);
        assert!((spec.care_hr_spike - 0.92).abs() < 1e-6);
    }

    #[test]
    fn external_attention_pins_essentials_ranks_salience_and_prunes_stale_background_noise() {
        let world = Arc::new(LiveWorld::new());
        let now = 4000.0;

        world.set_sense_value(
            SenseSlotId::Steps,
            SlotValue::Steps {
                steps: 3200,
                activity: StepsActivity::Sedentary,
            },
            100.0,
        );
        world.set_sense_value(
            SenseSlotId::PhonePowerFocus,
            SlotValue::PhonePowerFocus(PhoneStateKind::Charging),
            100.0,
        );
        world.set_sense_value(
            SenseSlotId::Earbud,
            SlotValue::Earbud(EarbudStateKind::Connected),
            100.0,
        );
        world.set_sense_value(SenseSlotId::MediaPlaying, SlotValue::MediaStopped, 100.0);
        world.set_sense_value(
            SenseSlotId::FgWindow,
            SlotValue::FgWindow {
                app: "notes.exe".into(),
                title: "todo".into(),
            },
            100.0,
        );

        world.set_sense_value(SenseSlotId::InputMode, SlotValue::InputMode(InputKind::Voice), now);
        world.set_sense_value(SenseSlotId::Hr, SlotValue::Hr(HrLevel::Spike), now);
        world.set_sense_value(
            SenseSlotId::VocalEvent,
            SlotValue::VocalEvent(VocalKind::Cough),
            now,
        );
        world.set_sense_value(
            SenseSlotId::ScreenVision,
            SlotValue::ScreenVision {
                description: "compiler error trace in main.rs".into(),
            },
            now,
        );

        let eval_now = 6000.0;
        // Refresh active desktop foreground heartbeat so DesktopOs stays live (not stale/away).
        world.set_sense_value(
            SenseSlotId::FgWindow,
            SlotValue::FgWindow {
                app: "notes.exe".into(),
                title: "todo".into(),
            },
            eval_now - 60.0,
        );
        world.set_sense_value(
            SenseSlotId::InputMode,
            SlotValue::InputMode(InputKind::Voice),
            eval_now,
        );
        world.set_sense_value(SenseSlotId::Hr, SlotValue::Hr(HrLevel::Spike), eval_now);
        world.set_sense_value(
            SenseSlotId::VocalEvent,
            SlotValue::VocalEvent(VocalKind::Cough),
            eval_now,
        );
        world.set_sense_value(
            SenseSlotId::ScreenVision,
            SlotValue::ScreenVision {
                description: "compiler error trace in main.rs".into(),
            },
            eval_now,
        );

        let slots = world.snapshot_sense_slots();
        let attn = ExternalAttention::new(Arc::clone(&world), None, None);
        let ctx = LocaleContext::new(Lang::Zh);
        let sub = SubconsciousSnapshot::default();
        let sel = attn.select(&AttentionSelectRequest {
            her: &ctx.her(),
            slots: &slots,
            epoch: None,
            query_text: "compiler error trace in main.rs",
            trigger_note: None,
            recalled_memories: &[],
            subconscious: &sub,
            policy: None,
            local_hour: 14,
            db: None,
            now: eval_now,
        });

        assert!(sel.essential_slots.contains(&SenseSlotId::InputMode));
        let fg_ids: Vec<SenseSlotId> = sel.foreground_slots.iter().map(|s| s.id).collect();
        assert!(fg_ids.contains(&SenseSlotId::Hr));
        assert!(fg_ids.contains(&SenseSlotId::VocalEvent));
        assert!(fg_ids.contains(&SenseSlotId::ScreenVision));

        let dropped_ids: Vec<SenseSlotId> = sel.dropped_background_slots.iter().map(|s| s.id).collect();
        assert!(dropped_ids.contains(&SenseSlotId::Steps));
        assert!(dropped_ids.contains(&SenseSlotId::PhonePowerFocus));
        assert!(dropped_ids.contains(&SenseSlotId::Earbud));
        assert!(dropped_ids.contains(&SenseSlotId::MediaPlaying));
        assert!(!sel.spatiotemporal_focus.is_empty());
        assert_eq!(
            sel.spatiotemporal_focus[0].observation.kind,
            SpatiotemporalKind::DesktopContinuousDwell
        );
    }

    #[test]
    fn privacy_guard_strictly_blocks_audible_proactive_wake_even_with_low_tension() {
        let world = Arc::new(LiveWorld::new());
        let fg = SlotValue::FgWindow {
            app: "editor".into(),
            title: "work".into(),
        };
        world.set_sense_value(SenseSlotId::FgWindow, fg.clone(), 100.0);
        world.set_sense_value(SenseSlotId::FgWindow, fg, 5940.0);
        // Third person is in the 60s privacy window, while attention_tension has already relaxed.
        world.mark_third_person_present(60.0, 5980.0);

        let attn = ExternalAttention::new(Arc::clone(&world), None, None);
        let ctx = LocaleContext::new(Lang::Zh);
        let mut sub = SubconsciousSnapshot::default();
        sub.privacy_guarded = true;
        sub.attention_tension = 0.15;
        let slots = world.snapshot_sense_slots();

        let sel = attn.select(&AttentionSelectRequest {
            her: &ctx.her(),
            slots: &slots,
            epoch: None,
            query_text: "",
            trigger_note: None,
            recalled_memories: &[],
            subconscious: &sub,
            policy: None,
            local_hour: 14,
            db: None,
            now: 6000.0,
        });
        assert!(!sel.spatiotemporal_focus.is_empty());
        assert!(
            !sel.proactive_wake.should_wake,
            "third-person guard with relaxed tension must NEVER fall through to audible proactive wake"
        );
    }

    #[test]
    fn proactive_wake_respects_policy_dnd_quiet_mid_video_and_cooldown() {
        let world = Arc::new(LiveWorld::new());
        let fg = SlotValue::FgWindow {
            app: "editor".into(),
            title: "work".into(),
        };
        world.set_sense_value(SenseSlotId::FgWindow, fg.clone(), 100.0);
        world.set_sense_value(SenseSlotId::FgWindow, fg, 5940.0);
        world.set_sense_value(
            SenseSlotId::HeadPosture,
            SlotValue::HeadPosture {
                posture: PostureKind::Sitting,
                secs: 300,
            },
            6000.0,
        );
        world.set_sense_value(
            SenseSlotId::Motion,
            SlotValue::Motion(MotionKind::Stationary),
            6000.0,
        );

        let attn = ExternalAttention::new(Arc::clone(&world), None, None);
        let ctx = LocaleContext::new(Lang::Zh);
        let sub = SubconsciousSnapshot::default();
        let slots = world.snapshot_sense_slots();

        // 1. proactive_enabled = false suppresses wake.
        let mut pol = PreferencePolicy::default();
        pol.proactive_enabled = false;
        let no_proactive = attn.select(&AttentionSelectRequest {
            her: &ctx.her(),
            slots: &slots,
            epoch: None,
            query_text: "",
            trigger_note: None,
            recalled_memories: &[],
            subconscious: &sub,
            policy: Some(&pol),
            local_hour: 14,
            db: None,
            now: 6000.0,
        });
        assert!(!no_proactive.proactive_wake.should_wake);

        // 2. dnd_range suppresses wake during quiet hours.
        pol.proactive_enabled = true;
        pol.dnd_range = Some((23, 7));
        let in_dnd = attn.select(&AttentionSelectRequest {
            her: &ctx.her(),
            slots: &slots,
            epoch: None,
            query_text: "",
            trigger_note: None,
            recalled_memories: &[],
            subconscious: &sub,
            policy: Some(&pol),
            local_hour: 2,
            db: None,
            now: 6000.0,
        });
        assert!(!in_dnd.proactive_wake.should_wake);

        // 3. quiet_modes.busy suppresses wake while working.
        pol.dnd_range = None;
        pol.quiet_modes.busy = true;
        world.set_active_user_state("work");
        let in_busy_quiet = attn.select(&AttentionSelectRequest {
            her: &ctx.her(),
            slots: &slots,
            epoch: None,
            query_text: "",
            trigger_note: None,
            recalled_memories: &[],
            subconscious: &sub,
            policy: Some(&pol),
            local_hour: 14,
            db: None,
            now: 6000.0,
        });
        assert!(!in_busy_quiet.proactive_wake.should_wake);

        // 4. Mid-video suppresses non-urgent wake.
        pol.quiet_modes.busy = false;
        world.set_watching_video(true);
        let mid_video = attn.select(&AttentionSelectRequest {
            her: &ctx.her(),
            slots: &slots,
            epoch: None,
            query_text: "",
            trigger_note: None,
            recalled_memories: &[],
            subconscious: &sub,
            policy: Some(&pol),
            local_hour: 14,
            db: None,
            now: 6000.0,
        });
        assert!(!mid_video.proactive_wake.should_wake);

        // 5. All clear -> wakes with empty trigger_note (single canonical injection via spatiotemporal_cues).
        world.set_watching_video(false);
        let woken = attn.select(&AttentionSelectRequest {
            her: &ctx.her(),
            slots: &slots,
            epoch: None,
            query_text: "",
            trigger_note: None,
            recalled_memories: &[],
            subconscious: &sub,
            policy: Some(&pol),
            local_hour: 14,
            db: None,
            now: 6000.0,
        });
        assert!(woken.proactive_wake.should_wake);
        assert_eq!(woken.proactive_wake.beat_mode, BeatMode::Proactive);
        assert!(woken.proactive_wake.trigger_note.is_empty());

        // 6. Cooldown blocks immediate re-wake, and reset_proactive_cooldown clears it cleanly.
        attn.record_proactive_wake(6000.0);
        let cooled = attn.select(&AttentionSelectRequest {
            her: &ctx.her(),
            slots: &slots,
            epoch: None,
            query_text: "",
            trigger_note: None,
            recalled_memories: &[],
            subconscious: &sub,
            policy: Some(&pol),
            local_hour: 14,
            db: None,
            now: 6100.0,
        });
        assert!(!cooled.proactive_wake.should_wake);
    }
}
