//! Pure-Rust lightweight speaker diarization clusterer (online cosine clustering over WeSpeaker CAM++ voiceprint embeddings).
//!
//! Zero heavy models, zero external dependencies; distinguishes master / roommate / narration in real time
//! so roommate speech or media narration does not accidentally trigger conversation.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex as StdMutex};
use std::thread::JoinHandle;
use wife_core::config::WifeConfig;

/// Audio capture origin: live microphone or system loopback (video/game/podcast narration).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioOrigin {
    Mic,
    SystemLoopback,
}

/// Diarization result role.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerRole {
    Master,
    Roommate(usize),
    Narration,
    Unknown,
}

impl SpeakerRole {
    /// Human-readable localized speaker label.
    pub fn label(&self) -> String {
        match self {
            Self::Master => wife_i18n::global().her().text(wife_i18n::PromptKey::DiarMaster).into_string(),
            Self::Roommate(id) => wife_i18n::global().her().fmt_diar_roommate(&id.to_string()).into_string(),
            Self::Narration => wife_i18n::global().her().text(wife_i18n::PromptKey::DiarNarration).into_string(),
            Self::Unknown => wife_i18n::global().her().text(wife_i18n::PromptKey::DiarUnknown).into_string(),
        }
    }
}

/// Lightweight online speaker diarization configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiarizationConfig {
    pub master_threshold: f32,
    pub cluster_threshold: f32,
    pub max_roommate_clusters: usize,
    pub narration_max_sim: f32,
    pub ema_alpha: f32,
    pub min_duration_secs: f32,
}

impl Default for DiarizationConfig {
    fn default() -> Self {
        let spec = ServicesSpec::global();
        Self {
            master_threshold: spec.mic_voice.speaker_threshold_default,
            cluster_threshold: spec.ambient.diarizer_cluster_threshold,
            max_roommate_clusters: spec.ambient.max_roommate_clusters,
            narration_max_sim: spec.ambient.narration_max_sim,
            ema_alpha: spec.ambient.ema_alpha,
            min_duration_secs: spec.ambient.min_duration_secs,
        }
    }
}

impl DiarizationConfig {
    /// Builds diarization config anchored to the live `SpeakerThresholdCalibrator` threshold and `WifeConfig`.
    pub fn from_threshold_and_wife_config(master_threshold: f32, cfg: &WifeConfig) -> Self {
        let spec = ServicesSpec::global();
        let d = Self::default();
        let thr = if master_threshold.is_finite() {
            master_threshold.clamp(
                spec.mic_voice.speaker_threshold_min,
                spec.mic_voice.speaker_threshold_max,
            )
        } else {
            d.master_threshold
        };
        Self {
            master_threshold: thr,
            cluster_threshold: (cfg.get_f64("diarization_cluster_threshold", d.cluster_threshold as f64) as f32)
                .clamp(0.40, 0.92),
            max_roommate_clusters: (cfg.get_u64("diarization_max_roommate_clusters", d.max_roommate_clusters as u64) as usize)
                .clamp(1, 16),
            narration_max_sim: (cfg.get_f64("diarization_narration_max_sim", d.narration_max_sim as f64) as f32)
                .clamp(0.15, 0.75),
            ema_alpha: (cfg.get_f64("diarization_ema_alpha", d.ema_alpha as f64) as f32)
                .clamp(0.05, 0.80),
            min_duration_secs: (cfg.get_f64("diarization_min_duration_secs", d.min_duration_secs as f64) as f32)
                .clamp(0.10, 2.0),
        }
    }
}

/// Classification outcome for a single speech segment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiarizationSegment {
    pub role: SpeakerRole,
    pub similarity: f32,
    pub duration_secs: f32,
    pub is_master: bool,
}

#[derive(Debug, Clone)]
struct RoommateCluster {
    id: usize,
    centroid: Vec<f32>,
    count: usize,
}

/// L2-normalize an arbitrary-dimension vector (AVX2/FMA SIMD); returns empty Vec for zero or non-finite input.
pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    if v.is_empty() || !v.iter().all(|x| x.is_finite()) {
        return Vec::new();
    }
    let norm = wife_infer::cpu_simd::l2_norm_f32_simd(v);
    if !norm.is_finite() || norm <= 1e-8 {
        return Vec::new();
    }
    let inv = 1.0 / norm;
    v.iter().map(|x| x * inv).collect()
}

/// Compute cosine similarity of two voiceprint vectors (AVX2/FMA SIMD); returns `0.0` for mismatched length, empty, non-finite, or zero norm.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    wife_infer::cpu_simd::cosine_similarity_f32_simd(a, b)
}

/// Online speaker diarization clusterer based on WeSpeaker CAM++ cosine similarity.
pub struct OnlineSpeakerDiarizer {
    config: DiarizationConfig,
    master_templates: Vec<Vec<f32>>,
    roommates: Vec<RoommateCluster>,
}

impl OnlineSpeakerDiarizer {
    /// Create a diarizer with the given config and master templates (auto-L2-normalizes and drops invalid vectors).
    pub fn new(config: DiarizationConfig, master_templates: Vec<Vec<f32>>) -> Self {
        let mut diarizer = Self {
            config,
            master_templates: Vec::new(),
            roommates: Vec::new(),
        };
        diarizer.set_master_templates(master_templates);
        diarizer
    }

    /// Update the master voiceprint template set and clear stale roommate clusters.
    pub fn set_master_templates(&mut self, templates: Vec<Vec<f32>>) {
        self.master_templates = templates
            .into_iter()
            .map(|t| l2_normalize(&t))
            .filter(|t| !t.is_empty())
            .collect();
        self.roommates.clear();
    }

    /// Return whether at least one valid master voiceprint anchor is enrolled.
    pub fn has_master_templates(&self) -> bool {
        !self.master_templates.is_empty()
    }

    /// Dynamically sync the master similarity threshold (e.g. from `SpeakerThresholdCalibrator`).
    pub fn set_master_threshold(&mut self, threshold: f32) {
        if threshold.is_finite() {
            self.config.master_threshold = threshold.clamp(0.20, 0.95);
        }
    }

    /// Return the number of clustered roommates discovered so far.
    pub fn roommate_count(&self) -> usize {
        self.roommates.len()
    }

    /// Clear online roommate clusters (e.g. on scene change or new session).
    pub fn reset_clusters(&mut self) {
        self.roommates.clear();
    }

    /// Classify a voiceprint embedding online into master, roommate cluster, or narration.
    pub fn classify(
        &mut self,
        embedding: &[f32],
        origin: AudioOrigin,
        duration_secs: f32,
    ) -> DiarizationSegment {
        if !duration_secs.is_finite() || duration_secs < self.config.min_duration_secs {
            return DiarizationSegment {
                role: SpeakerRole::Unknown,
                similarity: 0.0,
                duration_secs,
                is_master: false,
            };
        }

        let norm_emb = l2_normalize(embedding);
        if norm_emb.is_empty() {
            return DiarizationSegment {
                role: SpeakerRole::Unknown,
                similarity: 0.0,
                duration_secs,
                is_master: false,
            };
        }

        let master_sim = self
            .master_templates
            .iter()
            .map(|tpl| cosine_similarity(&norm_emb, tpl))
            .fold(0.0f32, f32::max);

        // System loopback audio (video/game/podcast) maps directly to narration so it is never mistaken for the user.
        if origin == AudioOrigin::SystemLoopback {
            return DiarizationSegment {
                role: SpeakerRole::Narration,
                similarity: master_sim,
                duration_secs,
                is_master: false,
            };
        }

        if self.master_templates.is_empty() {
            return DiarizationSegment {
                role: SpeakerRole::Unknown,
                similarity: 0.0,
                duration_secs,
                is_master: false,
            };
        }

        if master_sim >= self.config.master_threshold {
            return DiarizationSegment {
                role: SpeakerRole::Master,
                similarity: master_sim,
                duration_secs,
                is_master: true,
            };
        }

        // Find the most similar existing roommate cluster.
        let mut best_idx: Option<usize> = None;
        let mut best_sim = f32::NEG_INFINITY;
        for (idx, cluster) in self.roommates.iter().enumerate() {
            let sim = cosine_similarity(&norm_emb, &cluster.centroid);
            if sim > best_sim {
                best_sim = sim;
                best_idx = Some(idx);
            }
        }

        if let Some(idx) = best_idx {
            if best_sim >= self.config.cluster_threshold {
                let alpha = self.config.ema_alpha.clamp(0.05, 0.80);
                let cluster = &mut self.roommates[idx];
                if cluster.centroid.len() == norm_emb.len() {
                    let blended: Vec<f32> = cluster
                        .centroid
                        .iter()
                        .zip(norm_emb.iter())
                        .map(|(&old, &new)| old * (1.0 - alpha) + new * alpha)
                        .collect();
                    let updated = l2_normalize(&blended);
                    if !updated.is_empty() {
                        cluster.centroid = updated;
                    }
                }
                cluster.count += 1;
                return DiarizationSegment {
                    role: SpeakerRole::Roommate(cluster.id),
                    similarity: best_sim,
                    duration_secs,
                    is_master: false,
                };
            }
        }

        // No existing cluster hit: create a new cluster if below cap, otherwise merge or fall back to narration by similarity.
        if self.roommates.len() < self.config.max_roommate_clusters {
            let new_id = self.roommates.len() + 1;
            self.roommates.push(RoommateCluster {
                id: new_id,
                centroid: norm_emb,
                count: 1,
            });
            return DiarizationSegment {
                role: SpeakerRole::Roommate(new_id),
                similarity: 1.0,
                duration_secs,
                is_master: false,
            };
        }

        if let Some(idx) = best_idx {
            if best_sim >= self.config.narration_max_sim {
                return DiarizationSegment {
                    role: SpeakerRole::Roommate(self.roommates[idx].id),
                    similarity: best_sim,
                    duration_secs,
                    is_master: false,
                };
            }
        }

        DiarizationSegment {
            role: SpeakerRole::Narration,
            similarity: best_sim.max(0.0),
            duration_secs,
            is_master: false,
        }
    }
}


/// Map a `VocalEventKind` to its localized prompt key.
pub fn vocal_event_prompt_key(kind: VocalEventKind) -> wife_i18n::PromptKey {
    match kind {
        VocalEventKind::Laugh => wife_i18n::PromptKey::MicEventLaugh,
        VocalEventKind::Chuckle => wife_i18n::PromptKey::MicEventChuckle,
        VocalEventKind::Sigh => wife_i18n::PromptKey::MicEventSigh,
        VocalEventKind::LongSigh => wife_i18n::PromptKey::MicEventLongSigh,
        VocalEventKind::Cough => wife_i18n::PromptKey::MicEventCough,
        VocalEventKind::Sneeze => wife_i18n::PromptKey::MicEventSneeze,
        VocalEventKind::Sob => wife_i18n::PromptKey::MicEventSob,
        VocalEventKind::Sniff => wife_i18n::PromptKey::MicEventSniff,
        VocalEventKind::ThroatClear => wife_i18n::PromptKey::MicEventThroatClear,
        VocalEventKind::Yawn => wife_i18n::PromptKey::MicEventYawn,
        VocalEventKind::Gasp => wife_i18n::PromptKey::MicEventGasp,
    }
}

/// Localized description of a paralinguistic vocal event for a given companion locale.
pub fn vocal_event_description_for(kind: VocalEventKind, her: &wife_i18n::HerLocale<'_>) -> String {
    her.text(vocal_event_prompt_key(kind)).into_string()
}

/// Localized description of a paralinguistic vocal event using the active companion locale.
pub fn vocal_event_description(kind: VocalEventKind) -> String {
    vocal_event_description_for(kind, &wife_i18n::global().her())
}

/// Parse a raw AudioSet/paralinguistic label (pure ASCII) into a canonical `VocalEventKind`.
pub fn vocal_event_from_label(raw: &str) -> Option<VocalEventKind> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lowered = trimmed
        .to_ascii_lowercase()
        .replace('_', " ")
        .replace('-', " ");
    let key = lowered.split_whitespace().collect::<Vec<_>>().join(" ");
    match key.as_str() {
        "laugh" | "laughter" | "belly laugh" | "cackle" | "snicker" | "giggle" => {
            Some(VocalEventKind::Laugh)
        }
        "chuckle" | "chortle" | "chuckle chortle" => Some(VocalEventKind::Chuckle),
        "long sigh" | "deep sigh" => Some(VocalEventKind::LongSigh),
        "sigh" | "sighing" => Some(VocalEventKind::Sigh),
        "cough" | "coughing" => Some(VocalEventKind::Cough),
        "sneeze" | "sneezing" => Some(VocalEventKind::Sneeze),
        "sob" | "sobbing" | "cry" | "crying" | "crying sobbing" | "whimper" | "wail" => {
            Some(VocalEventKind::Sob)
        }
        "sniff" | "sniffle" | "snort" => Some(VocalEventKind::Sniff),
        "throat clear" | "throat clearing" | "clear throat" | "clearing throat" => {
            Some(VocalEventKind::ThroatClear)
        }
        "yawn" | "yawning" => Some(VocalEventKind::Yawn),
        "gasp" | "gasping" | "pant" | "panting" | "wheeze" => Some(VocalEventKind::Gasp),
        _ => None,
    }
}

/// 3-minute sliding window aggregator for paralinguistic bursts with cooldown.
#[derive(Debug, Clone)]
pub struct VocalEventWindowAggregator {
    window_secs: f64,
    cooldown_secs: f64,
    events: VecDeque<(f64, VocalEventKind)>,
    last_emitted: HashMap<&'static str, f64>,
}

impl Default for VocalEventWindowAggregator {
    fn default() -> Self {
        Self::new()
    }
}

impl VocalEventWindowAggregator {
    pub fn new() -> Self {
        let window = ServicesSpec::global().ambient.vocal_window_secs;
        Self::with_window_and_cooldown(window, window)
    }

    pub fn with_window_and_cooldown(window_secs: f64, cooldown_secs: f64) -> Self {
        Self {
            window_secs: window_secs.max(10.0),
            cooldown_secs: cooldown_secs.max(1.0),
            events: VecDeque::new(),
            last_emitted: HashMap::new(),
        }
    }

    fn prune(&mut self, now_secs: f64) {
        let cutoff = now_secs - self.window_secs;
        while let Some(&(ts, _)) = self.events.front() {
            if ts < cutoff {
                self.events.pop_front();
            } else {
                break;
            }
        }
    }

    fn count_kind(&self, kind: VocalEventKind) -> usize {
        self.events.iter().filter(|&&(_, k)| k == kind).count()
    }

    fn can_emit_rule(&self, rule: &'static str, now_secs: f64) -> bool {
        match self.last_emitted.get(rule) {
            Some(&last) => now_secs - last >= self.cooldown_secs,
            None => true,
        }
    }

    pub fn clear(&mut self) {
        self.events.clear();
        self.last_emitted.clear();
    }

    pub fn recent_count(&mut self, kind: VocalEventKind, now_secs: f64) -> usize {
        self.prune(now_secs);
        self.count_kind(kind)
    }

    /// Record a raw label, returning a single event line, burst summary, or `None` during cooldown.
    pub fn record(&mut self, raw_kind: &str, now_secs: f64) -> Option<String> {
        let kind = vocal_event_from_label(raw_kind)?;
        self.record_kind(kind, now_secs)
    }

    /// Record a parsed `VocalEventKind` event.
    pub fn record_kind(&mut self, kind: VocalEventKind, now_secs: f64) -> Option<String> {
        self.prune(now_secs);
        self.events.push_back((now_secs, kind));

        let coughs = self.count_kind(VocalEventKind::Cough);
        let throat_clears = self.count_kind(VocalEventKind::ThroatClear);
        let sneezes = self.count_kind(VocalEventKind::Sneeze);
        let sniffs = self.count_kind(VocalEventKind::Sniff);
        let yawns = self.count_kind(VocalEventKind::Yawn);

        let burst_key: Option<&'static str> = match kind {
            VocalEventKind::Sneeze | VocalEventKind::Sniff => {
                if sneezes >= 1 && sniffs >= 1 {
                    Some("sneeze_sniff")
                } else if kind == VocalEventKind::Sniff && sniffs >= 3 {
                    Some("sniff_burst")
                } else {
                    None
                }
            }
            VocalEventKind::Cough | VocalEventKind::ThroatClear => {
                if coughs + throat_clears >= 3 {
                    if coughs >= throat_clears {
                        Some("cough_burst")
                    } else {
                        Some("throat_clear_burst")
                    }
                } else {
                    None
                }
            }
            VocalEventKind::Yawn => {
                if yawns >= 2 {
                    Some("yawn_burst")
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some(rule) = burst_key {
            if self.can_emit_rule(rule, now_secs) {
                self.last_emitted.insert(rule, now_secs);
                let key = match rule {
                    "sneeze_sniff" => wife_i18n::PromptKey::MicEventSneezeSniff,
                    "sniff_burst" => wife_i18n::PromptKey::MicEventSniffBurst,
                    "cough_burst" => wife_i18n::PromptKey::MicEventCoughBurst,
                    "throat_clear_burst" => wife_i18n::PromptKey::MicEventThroatClearBurst,
                    "yawn_burst" => wife_i18n::PromptKey::MicEventYawnBurst,
                    _ => return Some(vocal_event_description(kind)),
                };
                return Some(wife_i18n::global().her().text(key).into_string());
            }
            return None;
        }

        Some(vocal_event_description(kind))
    }
}



use parking_lot::{Mutex, RwLock};
use wife_mind::policy::{EffectivePolicy, PolicyAuthority};
use wife_mind::slots::{AmbientSoundKind, SenseSlotId, SlotValue, VocalKind};

use crate::drivers::wasapi_in::{BreathingEnvelopeTracker, BreathingState};
use crate::models::audio_ced::{CedAudioTagger, CedEventKind};
use crate::models::traits::{AudioTagger, CapabilityHealth, ServicesSpec, VocalEventKind};
use crate::senses::spatiotemporal::SenseDomain;
use crate::senses::world_state::{LiveWorld, SensoryPulse};
use crate::senses::{SenseId, SenseSocket};

const AMBIENT_QUEUE_CAP: usize = 64;

/// Typed inbound frame routed into `AmbientSense`'s worker loop (zero cross-sense imports!).
#[derive(Debug, Clone)]
pub enum AmbientFrame {
    CedPcm16k {
        samples: Vec<f32>,
        at: f64,
    },
    BreathingPcm {
        pcm_i16: Vec<i16>,
        sample_rate_hz: u32,
        speech_active: bool,
        at: f64,
    },
    SpeakerEmbedding {
        embedding: Vec<f32>,
        voiced_secs: f32,
        origin: AudioOrigin,
        at: f64,
    },
    VocalEvent {
        kind: VocalEventKind,
        at: f64,
    },
}

struct AmbientQueue {
    frames: StdMutex<VecDeque<AmbientFrame>>,
    ready: Condvar,
}

impl AmbientQueue {
    fn new() -> Self {
        Self {
            frames: StdMutex::new(VecDeque::with_capacity(AMBIENT_QUEUE_CAP)),
            ready: Condvar::new(),
        }
    }

    fn push(&self, frame: AmbientFrame) {
        if let Ok(mut q) = self.frames.lock() {
            while q.len() >= AMBIENT_QUEUE_CAP {
                q.pop_front();
            }
            q.push_back(frame);
            self.ready.notify_one();
        }
    }

    fn clear(&self) {
        if let Ok(mut q) = self.frames.lock() {
            q.clear();
        }
        self.ready.notify_all();
    }
}

/// Clonable handle allowing `bootstrap.rs` / audio sources to feed `AmbientSense`
/// without creating any cross-sense module import.
#[derive(Clone)]
pub struct AmbientFrameSender {
    queue: Arc<AmbientQueue>,
}

impl AmbientFrameSender {
    pub fn send(&self, frame: AmbientFrame) {
        self.queue.push(frame);
    }
}

enum AmbientTaggerBackend {
    Ced(Arc<CedAudioTagger>),
    Generic(Arc<dyn AudioTagger>),
}

fn map_vocal_kind(k: VocalEventKind) -> VocalKind {
    match k {
        VocalEventKind::Laugh => VocalKind::Laugh,
        VocalEventKind::Chuckle => VocalKind::Chuckle,
        VocalEventKind::Sigh => VocalKind::Sigh,
        VocalEventKind::LongSigh => VocalKind::LongSigh,
        VocalEventKind::Cough => VocalKind::Cough,
        VocalEventKind::Sneeze => VocalKind::Sneeze,
        VocalEventKind::Sob => VocalKind::Sob,
        VocalEventKind::Sniff => VocalKind::Sniff,
        VocalEventKind::ThroatClear => VocalKind::ThroatClear,
        VocalEventKind::Yawn => VocalKind::Yawn,
        VocalEventKind::Gasp => VocalKind::Gasp,
    }
}

struct AmbientCore {
    world: Arc<LiveWorld>,
    tagger: Option<AmbientTaggerBackend>,
    policy: RwLock<Option<Arc<PolicyAuthority>>>,
    policy_enabled: AtomicBool,
    vocal_agg: Mutex<VocalEventWindowAggregator>,
    breathing: Mutex<BreathingEnvelopeTracker>,
    latest_breathing: RwLock<Option<(BreathingState, f64)>>,
    diarizer: Mutex<OnlineSpeakerDiarizer>,
    running: AtomicBool,
    health: RwLock<CapabilityHealth>,
}

impl AmbientCore {
    fn ambient_allowed(&self) -> bool {
        if let Some(ref auth) = *self.policy.read() {
            auth.snapshot().preferences.ambient_audio_enabled
        } else {
            self.policy_enabled.load(Ordering::Acquire)
        }
    }

    fn clear_ambient_state(&self) {
        self.vocal_agg.lock().clear();
        self.world.clear_sense_slot(SenseSlotId::AmbientSound);
        self.world.clear_sense_slot(SenseSlotId::VocalEvent);
        self.world.clear_sense_slot(SenseSlotId::AmbientTrend);
        self.world.spatiotemporal().clear_domain(SenseDomain::Ambient);
    }

    fn on_policy_update(&self, eff: &EffectivePolicy) {
        let allowed = eff.preferences.ambient_audio_enabled;
        self.policy_enabled.store(allowed, Ordering::Release);
        if !allowed {
            self.clear_ambient_state();
        }
        if !eff.preferences.mic_enabled {
            *self.latest_breathing.write() = None;
        }
    }

    fn observe_vocal_event(&self, kind: VocalEventKind, at: f64) -> Option<String> {
        if !self.ambient_allowed() {
            self.clear_ambient_state();
            return None;
        }
        let desc = self.vocal_agg.lock().record_kind(kind, at)?;
        self.world.set_sense_value(
            SenseSlotId::VocalEvent,
            SlotValue::VocalEvent(map_vocal_kind(kind)),
            at,
        );
        self.world.emit_pulse(SensoryPulse::VocalBurst {
            description: desc.clone(),
            kind,
            at,
        });
        Some(desc)
    }

    fn observe_ced_pcm16k(&self, samples: &[f32], at: f64) -> anyhow::Result<()> {
        if !self.ambient_allowed() {
            self.clear_ambient_state();
            return Ok(());
        }
        let Some(ref tagger) = self.tagger else {
            let reason = "ambient CED-Mini tagger unavailable";
            *self.health.write() = CapabilityHealth::unavailable(reason);
            self.world
                .set_health("sense.ambient", CapabilityHealth::unavailable(reason));
            anyhow::bail!("{reason}");
        };
        let min_prob = ServicesSpec::global().pc_audio.ced_gate_min_prob;
        let mut sounds = Vec::new();
        let mut likely_silence = false;
        match tagger {
            AmbientTaggerBackend::Ced(ced) => {
                let res = ced.tag_pcm(samples, 5, min_prob)?;
                if let Some((vk, _)) = res.strongest_vocal_event(0.30) {
                    let _ = self.observe_vocal_event(vk, at);
                }
                for &(ev, p) in &res.events {
                    if p < min_prob {
                        continue;
                    }
                    match ev {
                        CedEventKind::Rain => sounds.push(AmbientSoundKind::Rain),
                        CedEventKind::Wind => sounds.push(AmbientSoundKind::Wind),
                        CedEventKind::Thunder => sounds.push(AmbientSoundKind::Thunder),
                        CedEventKind::Music => sounds.push(AmbientSoundKind::LightMusic),
                        _ => {}
                    }
                }
                likely_silence = res.is_likely_silence();
            }
            AmbientTaggerBackend::Generic(generic) => {
                let tags = generic.tag_pcm16k(samples)?;
                for (label, p) in &tags {
                    if *p < min_prob {
                        continue;
                    }
                    let low = label.to_ascii_lowercase();
                    if let Some(vk) = vocal_event_from_label(&low) {
                        let _ = self.observe_vocal_event(vk, at);
                    }
                    if low.contains("rain") {
                        sounds.push(AmbientSoundKind::Rain);
                    } else if low.contains("wind") {
                        sounds.push(AmbientSoundKind::Wind);
                    } else if low.contains("thunder") {
                        sounds.push(AmbientSoundKind::Thunder);
                    } else if low.contains("music") {
                        sounds.push(AmbientSoundKind::LightMusic);
                    } else if low.contains("silence") {
                        likely_silence = true;
                    }
                }
            }
        }
        if !sounds.is_empty() {
            sounds.sort_by_key(|k| *k as u8);
            sounds.dedup();
            self.world.set_sense_value(
                SenseSlotId::AmbientSound,
                SlotValue::AmbientSounds(sounds),
                at,
            );
            self.world.emit_pulse(SensoryPulse::AmbientShift {
                description: "ambient_detected".into(),
                at,
            });
        } else if likely_silence {
            self.world
                .set_sense_value(SenseSlotId::AmbientSound, SlotValue::AmbientQuiet, at);
        } else {
            self.world.spatiotemporal().note_ambient_inactive();
        }
        *self.health.write() = CapabilityHealth::Active;
        self.world
            .set_health("sense.ambient", CapabilityHealth::Active);
        Ok(())
    }

    fn observe_breathing_frame_with_speech(
        &self,
        pcm_i16: &[i16],
        sample_rate_hz: u32,
        speech_active: bool,
        at: f64,
    ) -> BreathingState {
        let reading = self
            .breathing
            .lock()
            .push_pcm_chunk(pcm_i16, sample_rate_hz, speech_active);
        *self.latest_breathing.write() = Some((reading.state, at));
        reading.state
    }

    fn observe_speaker_embedding_with_origin(
        &self,
        embedding: &[f32],
        voiced_secs: f32,
        origin: AudioOrigin,
        at: f64,
    ) -> SpeakerRole {
        if !self.ambient_allowed() {
            return SpeakerRole::Unknown;
        }
        let (has_templates, obs) = {
            let mut diarizer = self.diarizer.lock();
            let has_templates = diarizer.has_master_templates();
            let obs = diarizer.classify(embedding, origin, voiced_secs);
            (has_templates, obs)
        };
        if !has_templates || matches!(obs.role, SpeakerRole::Unknown) {
            return SpeakerRole::Unknown;
        }
        self.world.emit_pulse(SensoryPulse::SpeakerChanged {
            role: obs.role.label(),
            similarity: obs.similarity,
            is_master: obs.is_master,
            at,
        });
        if let SpeakerRole::Roommate(id) = obs.role {
            let hold = ServicesSpec::global().ambient.third_person_hold_secs;
            self.world.mark_third_person_present(hold, at);
            self.world.emit_pulse(SensoryPulse::ThirdPersonAudio {
                speaker_cluster: format!("roommate_{id}"),
                at,
            });
        }
        obs.role
    }

    fn process_frame(&self, frame: AmbientFrame) {
        match frame {
            AmbientFrame::CedPcm16k { samples, at } => {
                if let Err(e) = self.observe_ced_pcm16k(&samples, at) {
                    tracing::debug!("ambient CED tagging skipped: {e}");
                }
            }
            AmbientFrame::BreathingPcm {
                pcm_i16,
                sample_rate_hz,
                speech_active,
                at,
            } => {
                let _ = self.observe_breathing_frame_with_speech(
                    &pcm_i16,
                    sample_rate_hz,
                    speech_active,
                    at,
                );
            }
            AmbientFrame::SpeakerEmbedding {
                embedding,
                voiced_secs,
                origin,
                at,
            } => {
                let _ = self.observe_speaker_embedding_with_origin(
                    &embedding,
                    voiced_secs,
                    origin,
                    at,
                );
            }
            AmbientFrame::VocalEvent { kind, at } => {
                let _ = self.observe_vocal_event(kind, at);
            }
        }
    }
}

/// Construction-time configuration for `AmbientSense` (zero post-init setter patches).
#[derive(Debug, Clone)]
pub struct AmbientSenseConfig {
    pub breathing_enabled: bool,
    pub master_templates: Vec<Vec<f32>>,
    pub diarization: DiarizationConfig,
}

impl Default for AmbientSenseConfig {
    fn default() -> Self {
        Self {
            breathing_enabled: true,
            master_templates: Vec::new(),
            diarization: DiarizationConfig::default(),
        }
    }
}

/// Plug-and-play ambient & paralinguistic sense (`CED-Mini` 527-class + `BreathingEnvelopeTracker`
/// + `VocalEventWindowAggregator` + `OnlineSpeakerDiarizer`) -> writes
/// `SlotId::{VocalEvent, AmbientSound}` + third-person audio pulse.
pub struct AmbientSense {
    core: Arc<AmbientCore>,
    queue: Arc<AmbientQueue>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl AmbientSense {
    pub fn new(world: Arc<LiveWorld>, tagger: Option<Arc<CedAudioTagger>>) -> Self {
        Self::with_config(world, tagger, AmbientSenseConfig::default())
    }

    pub fn with_config(
        world: Arc<LiveWorld>,
        tagger: Option<Arc<CedAudioTagger>>,
        cfg: AmbientSenseConfig,
    ) -> Self {
        Self::from_backend(world, tagger.map(AmbientTaggerBackend::Ced), cfg)
    }

    /// Construct `AmbientSense` backed by any Layer-0 `AudioTagger` implementation.
    pub fn with_audio_tagger(world: Arc<LiveWorld>, tagger: Arc<dyn AudioTagger>) -> Self {
        Self::with_audio_tagger_config(world, tagger, AmbientSenseConfig::default())
    }

    /// Construct `AmbientSense` with an explicit `AmbientSenseConfig` and `AudioTagger`.
    pub fn with_audio_tagger_config(
        world: Arc<LiveWorld>,
        tagger: Arc<dyn AudioTagger>,
        cfg: AmbientSenseConfig,
    ) -> Self {
        Self::from_backend(world, Some(AmbientTaggerBackend::Generic(tagger)), cfg)
    }

    fn from_backend(
        world: Arc<LiveWorld>,
        tagger: Option<AmbientTaggerBackend>,
        cfg: AmbientSenseConfig,
    ) -> Self {
        let health = if tagger.is_some() {
            CapabilityHealth::Active
        } else {
            CapabilityHealth::unavailable("ambient CED-Mini tagger unavailable")
        };
        world.set_health("sense.ambient", health.clone());
        let core = Arc::new(AmbientCore {
            world,
            tagger,
            policy: RwLock::new(None),
            policy_enabled: AtomicBool::new(true),
            vocal_agg: Mutex::new(VocalEventWindowAggregator::new()),
            breathing: Mutex::new(BreathingEnvelopeTracker::new(cfg.breathing_enabled)),
            latest_breathing: RwLock::new(None),
            diarizer: Mutex::new(OnlineSpeakerDiarizer::new(
                cfg.diarization,
                cfg.master_templates,
            )),
            running: AtomicBool::new(false),
            health: RwLock::new(health),
        });
        Self {
            core,
            queue: Arc::new(AmbientQueue::new()),
            worker: Mutex::new(None),
        }
    }

    /// Attach `PolicyAuthority` at construction time so `AmbientSense` enforces live
    /// `ambient_audio_enabled` policy revocation without post-init setter hacks.
    pub fn with_policy(self, policy: Arc<PolicyAuthority>) -> Self {
        let allowed = policy.snapshot().preferences.ambient_audio_enabled;
        self.core.policy_enabled.store(allowed, Ordering::Release);
        *self.core.policy.write() = Some(policy);
        if !allowed {
            self.core.clear_ambient_state();
        }
        self
    }

    /// Active revocation handler invoked whenever `PolicyAuthority` publishes a new policy.
    pub fn on_policy_update(&self, eff: &EffectivePolicy) {
        self.core.on_policy_update(eff);
    }

    /// Update live master voiceprint templates and clear stale roommate clusters cleanly.
    pub fn set_master_templates(&self, templates: Vec<Vec<f32>>) {
        let mut diarizer = self.core.diarizer.lock();
        diarizer.set_master_templates(templates);
        diarizer.reset_clusters();
    }

    /// Read-only snapshot of the latest breathing envelope state and timestamp for `BedtimeStateMachine`
    /// without ever mutating `SenseSlotId::SleepCompanion`.
    pub fn latest_breathing_state(&self) -> Option<(BreathingState, f64)> {
        *self.core.latest_breathing.read()
    }

    /// Returns a clonable inbound frame sender so `bootstrap.rs` can wire audio frames
    /// from mic/uplink streams into `AmbientSense`'s worker loop without cross-sense imports.
    pub fn frame_sender(&self) -> AmbientFrameSender {
        AmbientFrameSender {
            queue: Arc::clone(&self.queue),
        }
    }

    pub fn observe_vocal_event(&self, kind: VocalEventKind, at: f64) -> Option<String> {
        self.core.observe_vocal_event(kind, at)
    }

    pub fn observe_ced_pcm16k(&self, samples: &[f32], at: f64) -> anyhow::Result<()> {
        self.core.observe_ced_pcm16k(samples, at)
    }

    pub fn observe_breathing_frame(&self, pcm_i16: &[i16], sample_rate_hz: u32, at: f64) -> BreathingState {
        self.core
            .observe_breathing_frame_with_speech(pcm_i16, sample_rate_hz, false, at)
    }

    pub fn observe_speaker_embedding(
        &self,
        embedding: &[f32],
        voiced_secs: f32,
        at: f64,
    ) -> SpeakerRole {
        self.core
            .observe_speaker_embedding_with_origin(embedding, voiced_secs, AudioOrigin::Mic, at)
    }
}

impl SenseSocket for AmbientSense {
    fn id(&self) -> SenseId {
        SenseId::Ambient
    }

    fn name(&self) -> &'static str {
        "sense.ambient"
    }

    fn health(&self) -> CapabilityHealth {
        self.core.health.read().clone()
    }

    fn start(&self) -> anyhow::Result<()> {
        if self.core.tagger.is_none() {
            let reason = "ambient CED-Mini tagger unavailable";
            *self.core.health.write() = CapabilityHealth::unavailable(reason);
            self.core
                .world
                .set_health("sense.ambient", CapabilityHealth::unavailable(reason));
            anyhow::bail!("{reason}");
        }
        let mut guard = self.worker.lock();
        if guard.is_some() && self.core.running.load(Ordering::Acquire) {
            return Ok(());
        }
        self.core.running.store(true, Ordering::Release);
        let core = Arc::clone(&self.core);
        let queue = Arc::clone(&self.queue);
        let handle = std::thread::Builder::new()
            .name("ambient-sense".into())
            .spawn(move || {
                while core.running.load(Ordering::Acquire) {
                    let frame = {
                        let Ok(mut q) = queue.frames.lock() else {
                            break;
                        };
                        while q.is_empty() && core.running.load(Ordering::Acquire) {
                            let Ok(next) = queue.ready.wait(q) else {
                                return;
                            };
                            q = next;
                        }
                        if !core.running.load(Ordering::Acquire) {
                            break;
                        }
                        q.pop_front()
                    };
                    if let Some(f) = frame {
                        core.process_frame(f);
                    }
                }
            })?;
        *guard = Some(handle);
        *self.core.health.write() = CapabilityHealth::Active;
        self.core
            .world
            .set_health("sense.ambient", CapabilityHealth::Active);
        Ok(())
    }

    fn stop(&self) {
        self.core.running.store(false, Ordering::Release);
        self.queue.clear();
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
        self.core.clear_ambient_state();
        *self.core.latest_breathing.write() = None;
        *self.core.health.write() = CapabilityHealth::DisabledByUser;
        self.core
            .world
            .set_health("sense.ambient", CapabilityHealth::DisabledByUser);
    }
}

impl Drop for AmbientSense {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_master_roommate_and_narration_separation() {
        let master = vec![1.0, 0.0, 0.0, 0.0];
        let mut diarizer = OnlineSpeakerDiarizer::new(DiarizationConfig::default(), vec![master]);

        // Master speaking into microphone.
        let seg_m = diarizer.classify(&[0.98, 0.12, 0.0, 0.0], AudioOrigin::Mic, 1.4);
        assert_eq!(seg_m.role, SpeakerRole::Master);
        assert!(seg_m.is_master);
        assert_eq!(seg_m.role.label(), wife_i18n::global().her().text(wife_i18n::PromptKey::DiarMaster).as_str());
        assert!(seg_m.similarity > 0.95);

        // Two consecutive lines from roommate 1 should land in the same cluster.
        let seg_r1a = diarizer.classify(&[0.0, 1.0, 0.0, 0.0], AudioOrigin::Mic, 1.2);
        let seg_r1b = diarizer.classify(&[0.05, 0.99, 0.08, 0.0], AudioOrigin::Mic, 1.6);
        assert_eq!(seg_r1a.role, SpeakerRole::Roommate(1));
        assert_eq!(seg_r1b.role, SpeakerRole::Roommate(1));
        let her = wife_i18n::global().her();
        assert_eq!(seg_r1a.role.label(), her.fmt_diar_roommate("1").as_str());
        assert!(!seg_r1a.is_master);

        // Roommate 2 should form a new independent cluster.
        let seg_r2 = diarizer.classify(&[0.0, 0.0, 1.0, 0.0], AudioOrigin::Mic, 1.1);
        assert_eq!(seg_r2.role, SpeakerRole::Roommate(2));
        assert_eq!(diarizer.roommate_count(), 2);

        // System loopback audio must always be narration even when matching the master embedding.
        let seg_sys = diarizer.classify(&[1.0, 0.0, 0.0, 0.0], AudioOrigin::SystemLoopback, 2.0);
        assert_eq!(seg_sys.role, SpeakerRole::Narration);
        assert!(!seg_sys.is_master);
        assert_eq!(seg_sys.role.label(), her.text(wife_i18n::PromptKey::DiarNarration).as_str());
    }

    #[test]
    fn test_short_or_empty_segment_and_threshold_update() {
        let mut diarizer =
            OnlineSpeakerDiarizer::new(DiarizationConfig::default(), vec![vec![1.0, 0.0]]);

        let too_short = diarizer.classify(&[1.0, 0.0], AudioOrigin::Mic, 0.12);
        assert_eq!(too_short.role, SpeakerRole::Unknown);
        assert!(!too_short.is_master);

        let zero_vec = diarizer.classify(&[0.0, 0.0], AudioOrigin::Mic, 1.0);
        assert_eq!(zero_vec.role, SpeakerRole::Unknown);

        // After raising the threshold, medium similarity is no longer classified as master.
        diarizer.set_master_threshold(0.85);
        let borderline = diarizer.classify(&[0.75, 0.66], AudioOrigin::Mic, 1.0);
        assert_eq!(borderline.role, SpeakerRole::Roommate(1));
        assert!(!borderline.is_master);

        diarizer.reset_clusters();
        assert_eq!(diarizer.roommate_count(), 0);
    }

    #[test]
    fn test_cluster_cap_falls_back_to_narration_for_unrelated_background() {
        let cfg = DiarizationConfig {
            max_roommate_clusters: 1,
            ..DiarizationConfig::default()
        };
        let mut diarizer = OnlineSpeakerDiarizer::new(cfg, vec![vec![1.0, 0.0, 0.0]]);

        // Fill the single roommate cluster slot.
        let r1 = diarizer.classify(&[0.0, 1.0, 0.0], AudioOrigin::Mic, 1.0);
        assert_eq!(r1.role, SpeakerRole::Roommate(1));

        // Completely orthogonal background voice falls back to narration when full.
        let bg = diarizer.classify(&[0.0, 0.0, 1.0], AudioOrigin::Mic, 1.0);
        assert_eq!(bg.role, SpeakerRole::Narration);
        assert_eq!(diarizer.roommate_count(), 1);
    }

    #[test]
    fn ambient_spec_alignment_and_worker_channel_lifecycle() {
        let spec = ServicesSpec::global();
        let cfg = DiarizationConfig::default();
        assert!((cfg.master_threshold - spec.mic_voice.speaker_threshold_default).abs() < 1e-6);
        assert!(
            (cfg.cluster_threshold - spec.ambient.diarizer_cluster_threshold).abs() < 1e-6,
            "DiarizationConfig must source cluster_threshold=0.62 from runtime_spec.toml"
        );

        struct MockRainTagger;
        impl AudioTagger for MockRainTagger {
            fn tag_pcm16k(&self, _samples: &[f32]) -> anyhow::Result<Vec<(String, f32)>> {
                Ok(vec![("Rain".into(), 0.85), ("Cough".into(), 0.70)])
            }
        }

        let world = Arc::new(LiveWorld::new());
        let sense = AmbientSense::with_audio_tagger_config(
            Arc::clone(&world),
            Arc::new(MockRainTagger),
            AmbientSenseConfig {
                master_templates: vec![vec![1.0, 0.0, 0.0, 0.0]],
                ..AmbientSenseConfig::default()
            },
        );
        let tx = sense.frame_sender();
        sense.start().expect("ambient worker starts");
        assert!(sense.health().is_active());

        tx.send(AmbientFrame::CedPcm16k {
            samples: vec![0.1; 1600],
            at: 100.0,
        });
        tx.send(AmbientFrame::SpeakerEmbedding {
            embedding: vec![0.0, 1.0, 0.0, 0.0],
            voiced_secs: 1.5,
            origin: AudioOrigin::Mic,
            at: 101.0,
        });

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while std::time::Instant::now() < deadline {
            if world.get_sense_value(SenseSlotId::AmbientSound, 102.0).is_some()
                && world.third_person_present(102.0)
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
        assert!(
            matches!(
                world.get_sense_value(SenseSlotId::AmbientSound, 102.0),
                Some(SlotValue::AmbientSounds(ref list)) if list.contains(&AmbientSoundKind::Rain)
            ),
            "AmbientSense worker must populate SlotId::AmbientSound"
        );
        assert!(world.get_sense_value(SenseSlotId::VocalEvent, 102.0).is_some());
        assert!(world.third_person_present(102.0));
        sense.stop();
        assert_eq!(sense.health(), CapabilityHealth::DisabledByUser);
    }

    #[test]
    fn ambient_policy_revocation_clears_slots_and_exposes_breathing_read_only() {
        use wife_mind::policy::HardwareMasterPolicy;

        struct MockRainTagger;
        impl AudioTagger for MockRainTagger {
            fn tag_pcm16k(&self, _samples: &[f32]) -> anyhow::Result<Vec<(String, f32)>> {
                Ok(vec![("Rain".into(), 0.90), ("Cough".into(), 0.80)])
            }
        }

        let world = Arc::new(LiveWorld::new());
        let auth = Arc::new(PolicyAuthority::default());
        let sense = AmbientSense::with_audio_tagger(Arc::clone(&world), Arc::new(MockRainTagger))
            .with_policy(Arc::clone(&auth));

        // Permitted: CED populates AmbientSound and VocalEvent.
        sense.observe_ced_pcm16k(&vec![0.1; 1600], 100.0).unwrap();
        assert!(world.get_sense_value(SenseSlotId::AmbientSound, 100.5).is_some());
        assert!(world.get_sense_value(SenseSlotId::VocalEvent, 100.5).is_some());

        // Breathing updates latest_breathing_state() WITHOUT touching SleepCompanion.
        let state = sense.observe_breathing_frame(&vec![200i16; 1600], 16_000, 101.0);
        assert_eq!(sense.latest_breathing_state(), Some((state, 101.0)));
        assert!(world.get_sense_value(SenseSlotId::SleepCompanion, 101.0).is_none());

        // Revoking system/ambient audio immediately clears slots and blocks future CED/vocal writes.
        let mut hw = HardwareMasterPolicy::default();
        hw.system_audio_enabled = false;
        let eff_off = auth.update_hardware(hw);
        sense.on_policy_update(&eff_off);
        assert!(world.get_sense_value(SenseSlotId::AmbientSound, 102.0).is_none());
        assert!(world.get_sense_value(SenseSlotId::VocalEvent, 102.0).is_none());

        sense.observe_ced_pcm16k(&vec![0.1; 1600], 103.0).unwrap();
        assert!(sense.observe_vocal_event(VocalEventKind::Sigh, 103.0).is_none());
        assert!(world.get_sense_value(SenseSlotId::AmbientSound, 103.5).is_none());
        assert!(world.get_sense_value(SenseSlotId::VocalEvent, 103.5).is_none());
    }
}
