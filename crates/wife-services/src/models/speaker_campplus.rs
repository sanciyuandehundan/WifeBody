//! Layer 0 (`models/speaker_campplus`): Pure-CPU ONNX `WeSpeaker CAM++` speaker embedder
//! and multi-condition `SpeakerVerifier` (0 VRAM).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use wife_core::config::WifeConfig;
use wife_core::cpu_topology::CpuLane;
use wife_infer::onnx_simd::{NativeOnnxSession, OnnxInput};

use crate::models::audio_dsp::{
    cosine_pre_normed, fnv1a_f32, l2_normalize, read_npy_f32, trim_voice, write_npy_f32,
    KaldiFbankExtractor,
};
use crate::models::traits::{ServicesSpec, SpeakerEmbedder, ASR_SAMPLE_RATE};

/// WeSpeaker CAM++ speaker embedding dimension.
pub const SPEAKER_EMBED_DIM: usize = 192;
/// Filename prefix for auto-adapted voiceprint templates (manual anchors never use this prefix).
pub const AUTO_VOICEPRINT_PREFIX: &str = "auto_";
/// Filename prefix for guided multi-condition voiceprint slot samples.
pub const MULTI_CONDITION_SLOT_PREFIX: &str = "master_slot_";
/// Filename prefix for computed multi-condition clustered/averaged speaker centroids.
pub const MULTI_CONDITION_CLUSTER_PREFIX: &str = "master_cluster_";
/// Recommended number of multi-condition voiceprint enrollment prompts covering daily, whisper, quick, lively, and warm-close tones.
pub const VOICEPRINT_ENROLLMENT_PROMPTS: usize = 10;
/// Maximum number of auto-adapted voiceprint `.npy` templates retained via FIFO eviction.
pub const DEFAULT_MAX_AUTO_VOICEPRINTS: usize = 24;

/// Acoustic / prosodic enrollment condition for multi-condition voiceprint modeling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceprintCondition {
    NormalDaily,
    LateNightWhisper,
    ShortQuick,
    LivelyLoud,
    WarmCloseTired,
}

impl VoiceprintCondition {
    pub const ALL: [Self; 5] = [
        Self::NormalDaily,
        Self::LateNightWhisper,
        Self::ShortQuick,
        Self::LivelyLoud,
        Self::WarmCloseTired,
    ];

    pub const fn code(self) -> &'static str {
        match self {
            Self::NormalDaily => "daily",
            Self::LateNightWhisper => "whisper",
            Self::ShortQuick => "quick",
            Self::LivelyLoud => "lively",
            Self::WarmCloseTired => "warm_tired",
        }
    }

    pub fn from_code(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "daily" | "normal_daily" => Some(Self::NormalDaily),
            "whisper" | "late_night_whisper" => Some(Self::LateNightWhisper),
            "quick" | "short_quick" => Some(Self::ShortQuick),
            "lively" | "lively_loud" => Some(Self::LivelyLoud),
            "warm_tired" | "warm_close_tired" => Some(Self::WarmCloseTired),
            _ => None,
        }
    }

    /// Maps each of the 10 guided enrollment slots (`0..10`) to its acoustic/prosodic condition:
    /// - 0..=1: Normal relaxed daily speech
    /// - 2..=3: Quiet late-night soft / whispered voice
    /// - 4..=5: Short quick greetings / single-breath commands
    /// - 6..=7: Lively / slightly louder / exclamatory tone
    /// - 8..=9: Tired / low-energy slow & intimate close-to-mic warm phrases
    pub const fn from_slot_index(slot: usize) -> Self {
        match slot {
            0 | 1 => Self::NormalDaily,
            2 | 3 => Self::LateNightWhisper,
            4 | 5 => Self::ShortQuick,
            6 | 7 => Self::LivelyLoud,
            _ => Self::WarmCloseTired,
        }
    }
}

/// Kaldi-compatible CMVN statistics loaded from FunASR `am.mvn` (`<AddShift>` + `<Rescale>`).

/// Abstraction for speaker embedding extraction (implemented by `CamPlusPlusOrt` and mock tests).
pub trait VoiceprintExtractor: Send + Sync {
    fn extract_embedding(&self, pcm_f32: &[f32], min_voiced_secs: f32) -> Result<(Vec<f32>, f32)>;
}

/// Native CPU WeSpeaker CAM++ ONNX voiceprint extractor (`[1, T, 80]` Kaldi Fbank + utterance CMN -> 192-d L2 vector).
pub struct CamPlusPlusOrt {
    sess: NativeOnnxSession,
    fbank: KaldiFbankExtractor,
    input_name: String,
    output_name: String,
}

impl CamPlusPlusOrt {
    pub fn load(model_path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_io(model_path, "input", "output")
    }

    pub fn load_with_io(
        model_path: impl AsRef<Path>,
        input_name: impl Into<String>,
        output_name: impl Into<String>,
    ) -> Result<Self> {
        let sess = crate::models::load_onnx_session(model_path, CpuLane::Background, 2)?;
        // Feed unit-scale [-1, 1] float32 into kaldi.fbank + utterance CMN.
        let fbank = KaldiFbankExtractor::default().with_sample_scale(1.0);
        Ok(Self {
            sess,
            fbank,
            input_name: input_name.into(),
            output_name: output_name.into(),
        })
    }

    /// Computes `[T, 80]` utterance-CMN Fbank features for the speaker model.
    pub fn extract_fbank_cmn(&self, trimmed_pcm: &[f32]) -> (usize, Vec<f32>) {
        let (n_frames, mut fb) = self.fbank.compute_fbank(trimmed_pcm);
        if n_frames == 0 {
            return (0, fb);
        }
        let d = self.fbank.n_mels;
        let mut mean = vec![0.0f64; d];
        for row in fb.chunks_exact(d) {
            for i in 0..d {
                mean[i] += row[i] as f64;
            }
        }
        for m in &mut mean {
            *m /= n_frames as f64;
        }
        for row in fb.chunks_exact_mut(d) {
            for i in 0..d {
                row[i] -= mean[i] as f32;
            }
        }
        (n_frames, fb)
    }
}

impl VoiceprintExtractor for CamPlusPlusOrt {
    fn extract_embedding(&self, pcm_f32: &[f32], min_voiced_secs: f32) -> Result<(Vec<f32>, f32)> {
        let (trimmed, voiced) = trim_voice(pcm_f32, ASR_SAMPLE_RATE)?;
        self.extract_trimmed(&trimmed, voiced, min_voiced_secs, &|| false)
    }
}

impl CamPlusPlusOrt {
    pub(crate) fn extract_trimmed(
        &self, trimmed: &[f32], voiced: f32, min_voiced_secs: f32,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Vec<f32>, f32)> {
        anyhow::ensure!(!cancelled(), "obsolete speaker request");
        if voiced < min_voiced_secs {
            bail!("{}", wife_i18n::his().fmt_error_svc_asr_voiced_short(&format!("{voiced:.2}"), &format!("{min_voiced_secs:.2}")));
        }
        let (n_frames, feats) = self.extract_fbank_cmn(trimmed);
        if n_frames == 0 {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAsrFramesShort));
        }
        let shape = [1i64, n_frames as i64, self.fbank.n_mels as i64];
        let outs = self.sess.run_cancellable(
            &[OnnxInput::SharedF32 {
                name: &self.input_name,
                data: Arc::new(feats),
                shape: &shape,
            }],
            &[&self.output_name],
            cancelled,
        )?;
        let mut emb = outs
            .into_iter()
            .next()
            .context("WeSpeaker CAM++ returned empty output")?;
        if emb.len() != SPEAKER_EMBED_DIM || !valid_embedding(&emb) {
            bail!("invalid WeSpeaker CAM++ embedding");
        }
        l2_normalize(&mut emb);
        Ok((emb, voiced))
    }
}

pub(crate) fn valid_embedding(values: &[f32]) -> bool {
    let energy = values.iter().map(|x| x * x).sum::<f32>();
    energy.is_finite() && energy > 0.0
}

/// Single-source configuration for speaker verification & auto-collection guardrails.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpeakerVerificationConfig {
    pub min_voiced_secs: f32,
    pub short_min_voiced_secs: f32,
    pub recent_window_secs: f64,
    pub recent_min_threshold: f32,
    pub recent_anchor_min_voiced_secs: f32,
    pub recent_anchor_margin: f32,
    pub auto_collect_min_voiced_secs: f32,
    pub auto_collect_margin: f32,
    pub auto_collect_solo_offset: f32,
    pub auto_collect_solo_floor: f32,
    pub auto_collect_dedup_sim: f32,
}

impl Default for SpeakerVerificationConfig {
    fn default() -> Self {
        Self {
            min_voiced_secs: 0.25,
            short_min_voiced_secs: 0.12,
            recent_window_secs: 30.0,
            recent_min_threshold: 0.65,
            recent_anchor_min_voiced_secs: 1.0,
            recent_anchor_margin: 0.10,
            auto_collect_min_voiced_secs: 1.2,
            auto_collect_margin: 0.08,
            auto_collect_solo_offset: 0.05,
            auto_collect_solo_floor: 0.35,
            auto_collect_dedup_sim: 0.88,
        }
    }
}

impl SpeakerVerificationConfig {
    pub fn from_wife_config(cfg: &WifeConfig) -> Self {
        let d = Self::default();
        Self {
            min_voiced_secs: (cfg.get_f64("speaker_min_voiced_secs", d.min_voiced_secs as f64) as f32)
                .clamp(0.10, 1.0),
            short_min_voiced_secs: (cfg.get_f64("speaker_short_min_voiced_secs", d.short_min_voiced_secs as f64) as f32)
                .clamp(0.06, 0.50),
            recent_window_secs: cfg.get_f64("speaker_recent_window_secs", d.recent_window_secs).clamp(5.0, 120.0),
            recent_min_threshold: (cfg.get_f64("speaker_recent_min_threshold", d.recent_min_threshold as f64) as f32)
                .clamp(ServicesSpec::global().mic_voice.speaker_threshold_min, 0.90),
            recent_anchor_min_voiced_secs: (cfg.get_f64("speaker_recent_anchor_min_voiced_secs", d.recent_anchor_min_voiced_secs as f64) as f32)
                .clamp(0.4, 3.0),
            recent_anchor_margin: (cfg.get_f64("speaker_recent_anchor_margin", d.recent_anchor_margin as f64) as f32)
                .clamp(0.02, 0.30),
            auto_collect_min_voiced_secs: (cfg.get_f64("speaker_auto_collect_min_voiced_secs", d.auto_collect_min_voiced_secs as f64) as f32)
                .clamp(0.5, 4.0),
            auto_collect_margin: (cfg.get_f64("speaker_auto_collect_margin", d.auto_collect_margin as f64) as f32)
                .clamp(0.02, 0.25),
            auto_collect_solo_offset: (cfg.get_f64("speaker_auto_collect_solo_offset", d.auto_collect_solo_offset as f64) as f32)
                .clamp(0.0, 0.20),
            auto_collect_solo_floor: (cfg.get_f64("speaker_auto_collect_solo_floor", d.auto_collect_solo_floor as f64) as f32)
                .clamp(0.20, 0.65),
            auto_collect_dedup_sim: (cfg.get_f64("speaker_auto_collect_dedup_sim", d.auto_collect_dedup_sim as f64) as f32)
                .clamp(0.75, 0.98),
        }
    }
}

/// Rich speaker verification result preserving per-condition match scores and cosine drift.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerMatchDetail {
    pub accepted: bool,
    pub similarity: f32,
    pub source: &'static str,
    pub best_template: Option<String>,
    pub best_condition: Option<VoiceprintCondition>,
    pub condition_scores: Vec<(VoiceprintCondition, f32)>,
    pub recent_similarity: f32,
    /// Cosine drift relative to the recent-speaker anchor (or global cluster centroid when no recent anchor is active).
    pub cosine_drift: Option<f32>,
}

fn infer_template_condition(name: &str) -> Option<VoiceprintCondition> {
    if let Some(rest) = name.strip_prefix(MULTI_CONDITION_CLUSTER_PREFIX) {
        return VoiceprintCondition::from_code(rest);
    }
    if let Some(rest) = name.strip_prefix(MULTI_CONDITION_SLOT_PREFIX) {
        let mut parts = rest.splitn(2, '_');
        let slot_idx = parts.next().and_then(|s| s.parse::<usize>().ok());
        return parts
            .next()
            .and_then(VoiceprintCondition::from_code)
            .or_else(|| slot_idx.map(VoiceprintCondition::from_slot_index));
    }
    for cond in VoiceprintCondition::ALL {
        let suffix = format!("_{}", cond.code());
        if name.ends_with(&suffix) {
            return Some(cond);
        }
    }
    None
}

/// Pure-Rust NumPy `.npy` v1/v2 vector loader + L2-normalized WeSpeaker CAM++ voiceprint cosine verifier.
#[derive(Debug, Clone)]
pub struct SpeakerVerifier {
    pub prototypes: Vec<(String, Vec<f32>)>,
    recent: Option<(f64, Vec<f32>)>,
    config: SpeakerVerificationConfig,
}

impl SpeakerVerifier {
    pub fn with_config(mut self, config: SpeakerVerificationConfig) -> Self {
        self.config = config;
        self
    }

    pub fn set_config(&mut self, config: SpeakerVerificationConfig) {
        self.config = config;
    }

    pub fn config(&self) -> SpeakerVerificationConfig {
        self.config
    }

    pub fn forget_recent(&mut self) {
        self.recent = None;
    }

    pub fn minimum_voiced(&self, now: f64) -> f32 {
        if self
            .recent
            .as_ref()
            .is_some_and(|(at, _)| (0.0..=self.config.recent_window_secs).contains(&(now - at)))
        {
            self.config.short_min_voiced_secs
        } else {
            self.config.min_voiced_secs
        }
    }

    pub fn load_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let mut prototypes = Vec::new();
        let entries = match std::fs::read_dir(dir.as_ref()) {
            Ok(entries) => entries,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::from_vectors(Vec::new()));
            }
            Err(err) => return Err(err.into()),
        };
        let mut paths = Vec::new();
        for entry in entries {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("npy")) {
                paths.push(path);
            }
        }
        paths.sort();
        for path in paths {
            let mut vector = read_npy_f32(&path)?;
            anyhow::ensure!(valid_embedding(&vector), "invalid speaker template");
            l2_normalize(&mut vector);
            let name = path.file_stem().context("missing speaker template name")?;
            prototypes.push((name.to_string_lossy().into_owned(), vector));
        }
        Ok(Self {
            prototypes,
            recent: None,
            config: SpeakerVerificationConfig::default(),
        })
    }

    pub fn from_vectors(vecs: Vec<(String, Vec<f32>)>) -> Self {
        let normalized = vecs
            .into_iter()
            .map(|(n, mut v)| {
                l2_normalize(&mut v);
                (n, v)
            })
            .collect();
        Self {
            prototypes: normalized,
            recent: None,
            config: SpeakerVerificationConfig::default(),
        }
    }

    pub fn max_similarity(&self, probe: &[f32]) -> f32 {
        let mut norm_probe = probe.to_vec();
        l2_normalize(&mut norm_probe);
        self.prototypes
            .iter()
            .map(|(_, proto)| cosine_pre_normed(proto, &norm_probe))
            .fold(-1.0f32, f32::max)
    }

    pub fn verify(&self, probe: &[f32], threshold: f32) -> (bool, f32) {
        if self.prototypes.is_empty() {
            return (false, 0.0);
        }
        let sim = self.max_similarity(probe);
        (sim >= threshold, sim)
    }

    /// Detailed verification with short-reply recent-speaker confirmation, preserving per-condition
    /// (`daily`, `whisper`, `quick`, `lively`, `warm_tired`) scores and cosine drift metadata.
    pub fn verify_with_recent_detailed(
        &mut self,
        probe: &[f32],
        voiced_secs: f32,
        threshold: f32,
        now_secs: f64,
    ) -> SpeakerMatchDetail {
        if self.prototypes.is_empty() {
            return SpeakerMatchDetail {
                accepted: false,
                similarity: 0.0,
                source: "not_enrolled",
                best_template: None,
                best_condition: None,
                condition_scores: Vec::new(),
                recent_similarity: 0.0,
                cosine_drift: None,
            };
        }
        let mut norm_probe = probe.to_vec();
        l2_normalize(&mut norm_probe);
        let mut score = 0.0f32;
        let mut best_template: Option<String> = None;
        let mut best_condition: Option<VoiceprintCondition> = None;
        let mut cond_best: std::collections::BTreeMap<VoiceprintCondition, f32> =
            std::collections::BTreeMap::new();
        let mut global_centroid_sim: Option<f32> = None;
        let global_cluster_name = format!("{MULTI_CONDITION_CLUSTER_PREFIX}global");

        for (name, proto) in &self.prototypes {
            let sim = cosine_pre_normed(proto, &norm_probe);
            if name == &global_cluster_name {
                global_centroid_sim = Some(sim);
            }
            let cond = infer_template_condition(name);
            if let Some(c) = cond {
                let entry = cond_best.entry(c).or_insert(f32::NEG_INFINITY);
                if sim > *entry {
                    *entry = sim;
                }
            }
            if best_template.is_none() || sim > score {
                score = sim.max(0.0);
                best_template = Some(name.clone());
                best_condition = cond;
            }
        }
        if best_condition.is_none() {
            best_condition = cond_best
                .iter()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(&c, _)| c);
        }

        let recent_active = self
            .recent
            .as_ref()
            .filter(|(at, _)| (0.0..=self.config.recent_window_secs).contains(&(now_secs - *at)))
            .map(|(_, vec)| cosine_pre_normed(vec, &norm_probe));
        let recent_score = recent_active.unwrap_or(0.0);
        let cosine_drift = recent_active
            .map(|r| score - r)
            .or_else(|| global_centroid_sim.map(|g| score - g));

        let mut accepted = voiced_secs >= self.config.min_voiced_secs && score >= threshold;
        let mut source = "enrollment";
        if !accepted
            && (self.config.short_min_voiced_secs..1.5).contains(&voiced_secs)
            && recent_score >= threshold.max(self.config.recent_min_threshold)
        {
            accepted = true;
            source = "recent_confirmed";
        }
        if voiced_secs >= self.config.recent_anchor_min_voiced_secs {
            if score >= threshold + self.config.recent_anchor_margin {
                self.recent = Some((now_secs, norm_probe));
            } else {
                self.recent = None;
            }
        }
        let condition_scores: Vec<(VoiceprintCondition, f32)> = cond_best.into_iter().collect();
        SpeakerMatchDetail {
            accepted,
            similarity: score,
            source,
            best_template,
            best_condition,
            condition_scores,
            recent_similarity: recent_score,
            cosine_drift,
        }
    }

    /// Detailed verification with short-reply 30 s recent-speaker confirmation (`speaker_recognition.py:204`).
    pub fn verify_with_recent(
        &mut self,
        probe: &[f32],
        voiced_secs: f32,
        threshold: f32,
        now_secs: f64,
    ) -> (bool, f32, &'static str) {
        let d = self.verify_with_recent_detailed(probe, voiced_secs, threshold, now_secs);
        (d.accepted, d.similarity, d.source)
    }

    /// Saves a single L2-normalized embedding as standard `.npy` into `dir` and registers it in memory.
    pub fn enroll_embedding(
        &mut self,
        dir: impl AsRef<Path>,
        name: &str,
        embedding: &[f32],
    ) -> Result<PathBuf> {
        if !valid_embedding(embedding) {
            bail!("invalid speaker embedding");
        }
        let mut norm = embedding.to_vec();
        l2_normalize(&mut norm);
        std::fs::create_dir_all(dir.as_ref())?;
        let path = dir.as_ref().join(format!("{name}.npy"));
        write_npy_f32(&path, &norm)?;
        self.prototypes.retain(|(n, _)| n != name);
        self.prototypes.push((name.to_string(), norm));
        Ok(path)
    }

    /// Decides whether a voiceprint embedding should be auto-collected to improve recall
    /// across emotions and acoustic conditions without drifting on `recent_confirmed`.
    pub fn should_auto_collect(&self, input: &AutoCollectProbe<'_>) -> bool {
        if input.voiced_secs < self.config.auto_collect_min_voiced_secs
            || input.probe.is_empty()
            || !input.sim.is_finite()
            || !input.threshold.is_finite()
        {
            return false;
        }
        if !input.probe.iter().any(|&x| x.is_finite() && x.abs() > 1e-8) {
            return false;
        }
        let verified_ok = input.accepted
            && input.source == "enrollment"
            && input.sim >= input.threshold + self.config.auto_collect_margin;
        let solo_floor = (input.threshold - self.config.auto_collect_solo_offset)
            .max(self.config.auto_collect_solo_floor);
        let solo_ok = input.solo_confirmed && (self.prototypes.len() < 3 || input.sim >= solo_floor);
        if !verified_ok && !solo_ok {
            return false;
        }
        if self.prototypes.len() >= 3
            && self.max_similarity(input.probe) >= self.config.auto_collect_dedup_sim
        {
            return false;
        }
        true
    }

    /// Saves an auto-adapted `.npy` voiceprint template and enforces FIFO eviction strictly
    /// on `auto_*` templates (never touching manual `master_*` / `spk_*` / `phone_*` anchors).
    pub fn auto_collect_embedding(
        &mut self,
        dir: impl AsRef<Path>,
        embedding: &[f32],
        now_secs: u64,
        max_auto_templates: usize,
    ) -> Result<Option<PathBuf>> {
        if embedding.is_empty() {
            return Ok(None);
        }
        let mut norm = embedding.to_vec();
        l2_normalize(&mut norm);
        let name = format!(
            "{AUTO_VOICEPRINT_PREFIX}{now_secs}_{:08x}",
            fnv1a_f32(&norm) & 0xffff_ffff
        );
        let dir = dir.as_ref();
        let path = self.enroll_embedding(dir, &name, &norm)?;

        let limit = max_auto_templates.max(1);
        let mut auto_names: Vec<String> = self
            .prototypes
            .iter()
            .filter(|(n, _)| n.starts_with(AUTO_VOICEPRINT_PREFIX))
            .map(|(n, _)| n.clone())
            .collect();
        if auto_names.len() > limit {
            auto_names.sort_by(|a, b| {
                let ts = |s: &str| {
                    s.strip_prefix(AUTO_VOICEPRINT_PREFIX)
                        .and_then(|rest| rest.split('_').next())
                        .and_then(|t| t.parse::<u64>().ok())
                };
                ts(a).cmp(&ts(b)).then_with(|| a.cmp(b))
            });
            let excess = auto_names.len() - limit;
            let to_remove: std::collections::HashSet<String> =
                auto_names.into_iter().take(excess).collect();
            for old_name in &to_remove {
                let _ = std::fs::remove_file(dir.join(format!("{old_name}.npy")));
            }
            self.prototypes.retain(|(n, _)| !to_remove.contains(n));
        }
        Ok(Some(path))
    }

    /// Enrolls one or more audio clips via `extractor`, writing standard `.npy` files compatible with `load_dir`.
    pub fn enroll_clips<E: VoiceprintExtractor>(
        &mut self,
        extractor: &E,
        dir: impl AsRef<Path>,
        clips: &[&[f32]],
        min_voiced_secs: f32,
    ) -> Result<Vec<PathBuf>> {
        if clips.is_empty() {
            bail!("no audio clips provided for speaker enrollment");
        }
        let mut saved = Vec::with_capacity(clips.len());
        for (idx, clip) in clips.iter().enumerate() {
            let (emb, _voiced) = extractor.extract_embedding(clip, min_voiced_secs)?;
            let name = format!("spk_{:016x}_{idx}", fnv1a_f32(&emb));
            let path = self.enroll_embedding(dir.as_ref(), &name, &emb)?;
            saved.push(path);
        }
        Ok(saved)
    }

    /// Computes L2-normalized per-condition cluster centroids plus a global averaged centroid
    /// across all enrolled acoustic conditions. Pure deterministic math (zero randomness).
    pub fn compute_multi_condition_centroids(
        samples: &[(VoiceprintCondition, Vec<f32>)],
    ) -> Vec<(String, Vec<f32>)> {
        use std::collections::BTreeMap;
        let mut by_cond: BTreeMap<VoiceprintCondition, Vec<Vec<f32>>> = BTreeMap::new();
        let mut all_normed: Vec<Vec<f32>> = Vec::new();
        let mut dim: Option<usize> = None;

        for (cond, raw) in samples {
            if raw.is_empty() || !raw.iter().all(|x| x.is_finite()) {
                continue;
            }
            if let Some(d) = dim {
                if raw.len() != d {
                    continue;
                }
            } else {
                dim = Some(raw.len());
            }
            let mut v = raw.clone();
            l2_normalize(&mut v);
            by_cond.entry(*cond).or_default().push(v.clone());
            all_normed.push(v);
        }
        let Some(d) = dim else {
            return Vec::new();
        };

        let mean_unit = |vecs: &[Vec<f32>]| -> Vec<f32> {
            let mut acc = vec![0.0f32; d];
            for v in vecs {
                for (a, &x) in acc.iter_mut().zip(v.iter()) {
                    *a += x;
                }
            }
            let inv = 1.0 / (vecs.len().max(1) as f32);
            for a in &mut acc {
                *a *= inv;
            }
            l2_normalize(&mut acc);
            acc
        };

        let mut out = Vec::new();
        for (cond, vecs) in &by_cond {
            out.push((
                format!("{MULTI_CONDITION_CLUSTER_PREFIX}{}", cond.code()),
                mean_unit(vecs),
            ));
        }
        if !all_normed.is_empty() {
            out.push((
                format!("{MULTI_CONDITION_CLUSTER_PREFIX}global"),
                mean_unit(&all_normed),
            ));
        }
        out
    }

    /// Rebuilds all `master_cluster_*.npy` centroids from the currently stored `master_slot_*`
    /// prototypes on disk and in memory.
    pub fn rebuild_multi_condition_clusters(&mut self, dir: impl AsRef<Path>) -> Result<usize> {
        let dir = dir.as_ref();
        // Remove stale cluster files first
        if dir.is_dir() {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                        if stem.starts_with(MULTI_CONDITION_CLUSTER_PREFIX)
                            && p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("npy"))
                        {
                            let _ = std::fs::remove_file(&p);
                        }
                    }
                }
            }
        }
        self.prototypes
            .retain(|(name, _)| !name.starts_with(MULTI_CONDITION_CLUSTER_PREFIX));

        let mut slot_samples: Vec<(VoiceprintCondition, Vec<f32>)> = Vec::new();
        for (name, vec) in &self.prototypes {
            if let Some(rest) = name.strip_prefix(MULTI_CONDITION_SLOT_PREFIX) {
                let mut parts = rest.splitn(2, '_');
                let slot_idx = parts.next().and_then(|s| s.parse::<usize>().ok());
                let cond = parts
                    .next()
                    .and_then(VoiceprintCondition::from_code)
                    .or_else(|| slot_idx.map(VoiceprintCondition::from_slot_index));
                if let Some(c) = cond {
                    slot_samples.push((c, vec.clone()));
                }
            }
        }
        let centroids = Self::compute_multi_condition_centroids(&slot_samples);
        let count = centroids.len();
        for (cname, cvec) in centroids {
            self.enroll_embedding(dir, &cname, &cvec)?;
        }
        Ok(count)
    }

    /// Enrolls or replaces a specific multi-condition voiceprint slot (`0..10`),
    /// saves `master_slot_<idx>_<cond>.npy`, and recomputes per-condition + global cluster centroids.
    pub fn enroll_multi_condition_slot(
        &mut self,
        dir: impl AsRef<Path>,
        slot_index: usize,
        condition: VoiceprintCondition,
        embedding: &[f32],
    ) -> Result<PathBuf> {
        anyhow::ensure!(valid_embedding(embedding), "invalid speaker embedding");
        self.recent = None;
        let dir = dir.as_ref();
        // Remove any previous sample recorded for this exact slot index (supports clean re-recording).
        let slot_prefix = format!("{MULTI_CONDITION_SLOT_PREFIX}{slot_index:02}_");
        self.prototypes.retain(|(n, _)| !n.starts_with(&slot_prefix));
        if dir.is_dir() {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.file_stem()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.starts_with(&slot_prefix))
                    {
                        let _ = std::fs::remove_file(&p);
                    }
                }
            }
        }
        let name = format!("{MULTI_CONDITION_SLOT_PREFIX}{slot_index:02}_{}", condition.code());
        let saved = self.enroll_embedding(dir, &name, embedding)?;
        let _ = self.rebuild_multi_condition_clusters(dir)?;
        Ok(saved)
    }

    /// Removes a specific multi-condition slot sample and recomputes remaining cluster centroids.
    pub fn remove_multi_condition_slot(
        &mut self,
        dir: impl AsRef<Path>,
        slot_index: usize,
    ) -> Result<bool> {
        let dir = dir.as_ref();
        let slot_prefix = format!("{MULTI_CONDITION_SLOT_PREFIX}{slot_index:02}_");
        let before = self.prototypes.len();
        self.prototypes.retain(|(n, _)| !n.starts_with(&slot_prefix));
        let mut removed_disk = false;
        if dir.is_dir() {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.file_stem()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.starts_with(&slot_prefix))
                    {
                        if std::fs::remove_file(&p).is_ok() {
                            removed_disk = true;
                        }
                    }
                }
            }
        }
        let removed = removed_disk || self.prototypes.len() < before;
        if removed {
            self.recent = None;
            let _ = self.rebuild_multi_condition_clusters(dir)?;
        }
        Ok(removed)
    }
}


/// Typed probe for `SpeakerVerifier::should_auto_collect`.
#[derive(Debug, Clone, Copy)]
pub struct AutoCollectProbe<'a> {
    pub probe: &'a [f32],
    pub voiced_secs: f32,
    pub accepted: bool,
    pub sim: f32,
    pub source: &'a str,
    pub solo_confirmed: bool,
    pub threshold: f32,
}


impl SpeakerEmbedder for CamPlusPlusOrt {
    fn embed_speaker(&self, samples_16k: &[f32]) -> Result<Vec<f32>> {
        let (emb, _) = self.extract_embedding(samples_16k, 0.2)?;
        Ok(emb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::audio_dsp::{extract_acoustic_features, load_wav_mono_16k_f32};
    use std::f32::consts::PI;

    struct FakeVoiceprintExtractor;

    impl VoiceprintExtractor for FakeVoiceprintExtractor {
        fn extract_embedding(&self, pcm_f32: &[f32], min_voiced_secs: f32) -> Result<(Vec<f32>, f32)> {
            let (trimmed, voiced) = trim_voice(pcm_f32, ASR_SAMPLE_RATE)?;
            if voiced < min_voiced_secs {
                bail!("too short");
            }
            // Deterministic frequency-sensitive fake 192-d embedding
            let feat = extract_acoustic_features(&trimmed);
            let mut emb = vec![0.0f32; SPEAKER_EMBED_DIM];
            let hi = (feat.zcr * 2.0).clamp(0.0, 1.0);
            emb[0] = hi;
            emb[1] = 1.0 - hi;
            l2_normalize(&mut emb);
            Ok((emb, voiced))
        }
    }


    #[test]
    fn voicehost_empty_and_invalid_templates_cannot_verify() {
        let mut verifier = SpeakerVerifier::from_vectors(Vec::new());
        assert!(!verifier.verify(&[1.0], 0.55).0);
        assert_eq!(verifier.verify_with_recent(&[1.0], 1.0, 0.55, 5.0), (false, 0.0, "not_enrolled"));
        let mut verifier = SpeakerVerifier::from_vectors(vec![("A".into(), vec![1.0, 0.0])]);
        assert!(!verifier.verify(&[1.0], 0.55).0);
        assert!(verifier.verify_with_recent(&[1.0, 0.0], 1.0, 0.55, 5.0).0);
        assert!(!verifier.verify_with_recent(&[1.0, 0.0], 0.15, 0.55, 4.0).0);
        assert!(verifier.verify_with_recent(&[1.0, 0.0], 0.15, 0.55, 6.0).0);
        verifier.forget_recent();
        assert!(!verifier.verify_with_recent(&[1.0, 0.0], 0.15, 0.55, 7.0).0);
        let workspace = wife_core::TestWorkspace::new("bad_voiceprint");
        let template = workspace.path().join("A.npy");
        std::fs::write(&template, b"\x93NUMPY\x02\x00\x00\x00").unwrap();
        assert!(SpeakerVerifier::load_dir(workspace.path()).is_err());
        write_npy_f32(&template, &[f32::NAN]).unwrap();
        assert!(SpeakerVerifier::load_dir(workspace.path()).is_err());
    }


    #[test]
    fn speaker_verifier_preserves_condition_scores_and_cosine_drift() {
        let ws = wife_core::TestWorkspace::new("vp_cond_drift");
        let mut ver = SpeakerVerifier::from_vectors(Vec::new());
        ver.enroll_multi_condition_slot(ws.path(), 0, VoiceprintCondition::NormalDaily, &[1.0, 0.0, 0.0, 0.0])
            .unwrap();
        ver.enroll_multi_condition_slot(ws.path(), 2, VoiceprintCondition::LateNightWhisper, &[0.0, 1.0, 0.0, 0.0])
            .unwrap();
        let d1 = ver.verify_with_recent_detailed(&[0.99, 0.14, 0.0, 0.0], 1.2, 0.55, 100.0);
        assert!(d1.accepted);
        assert_eq!(d1.best_condition, Some(VoiceprintCondition::NormalDaily));
        assert!(d1.condition_scores.iter().any(|(c, s)| *c == VoiceprintCondition::NormalDaily && *s > 0.95));
        assert!(d1.condition_scores.iter().any(|(c, _)| *c == VoiceprintCondition::LateNightWhisper));
        assert!(d1.cosine_drift.is_some());

        // Second probe closer to whisper condition reports LateNightWhisper and non-zero drift against recent anchor.
        let d2 = ver.verify_with_recent_detailed(&[0.10, 0.99, 0.0, 0.0], 1.2, 0.55, 105.0);
        assert!(d2.accepted);
        assert_eq!(d2.best_condition, Some(VoiceprintCondition::LateNightWhisper));
        assert!(d2.cosine_drift.is_some_and(|drift| drift > 0.5));
    }


    #[test]
    #[ignore = "requires staged WeSpeaker CAM++ ONNX model and real WAVs"]
    fn test_real_campplus_onnx_smoke() -> Result<()> {
        let models_root = std::env::var_os("WIFE_BODY_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
        let model_path = models_root.join("asr").join("campplus").join("campplus.onnx");
        anyhow::ensure!(model_path.is_file(), "missing {}", model_path.display());

        let wav_a1 = PathBuf::from(
            std::env::var_os("WIFE_SPEECH_TEST_WAV")
                .ok_or_else(|| anyhow::anyhow!("set WIFE_SPEECH_TEST_WAV to a 16-bit PCM WAV file"))?,
        );
        let wav_a2 = std::env::var_os("WIFE_SPEECH_TEST_WAV_A2")
            .map(PathBuf::from)
            .unwrap_or_else(|| wav_a1.clone());
        let wav_b = std::env::var_os("WIFE_SPEECH_TEST_WAV_B").map(PathBuf::from);
        let pcm_a1 = load_wav_mono_16k_f32(&wav_a1)?;
        let pcm_a2 = load_wav_mono_16k_f32(&wav_a2)?;
        let pcm_b = if let Some(ref p) = wav_b {
            if p.is_file() {
                load_wav_mono_16k_f32(p)?
            } else {
                (0..ASR_SAMPLE_RATE * 2)
                    .map(|i| 0.25 * (2.0 * PI * 180.0 * (i as f32) / ASR_SAMPLE_RATE as f32).sin())
                    .collect()
            }
        } else {
            (0..ASR_SAMPLE_RATE * 2)
                .map(|i| 0.25 * (2.0 * PI * 180.0 * (i as f32) / ASR_SAMPLE_RATE as f32).sin())
                .collect()
        };

        let t_load = std::time::Instant::now();
        let spk = CamPlusPlusOrt::load(&model_path)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let t0 = std::time::Instant::now();
        let (emb_a1, _) = spk.extract_embedding(&pcm_a1, 0.2)?;
        let ms_a1 = t0.elapsed().as_secs_f64() * 1000.0;
        let (emb_a2, _) = spk.extract_embedding(&pcm_a2, 0.2)?;
        let (emb_b, _) = spk.extract_embedding(&pcm_b, 0.2)?;

        assert_eq!(emb_a1.len(), SPEAKER_EMBED_DIM);
        assert!(emb_a1.iter().all(|v| v.is_finite()));
        let norm_a1: f32 = emb_a1.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm_a1 - 1.0).abs() < 1e-3);

        let same_cos: f32 = emb_a1.iter().zip(&emb_a2).map(|(x, y)| x * y).sum();
        let diff_cos: f32 = emb_a1.iter().zip(&emb_b).map(|(x, y)| x * y).sum();
        println!(
            "[SMOKE WeSpeaker CAM++] load={load_ms:.1}ms infer={ms_a1:.1}ms dim={} norm={norm_a1:.4} same_cos={same_cos:.4} diff_cos={diff_cos:.4}",
            emb_a1.len()
        );
        assert!(
            same_cos > diff_cos,
            "expected same-speaker cos ({same_cos}) > diff-speaker cos ({diff_cos})"
        );
        Ok(())
    }

    #[test]
    fn test_voiceprint_npy_roundtrip_enroll_and_cosine_verify() {
        let dir = std::env::temp_dir().join("wife_re_p2b_spk_test");
        let _ = std::fs::remove_dir_all(&dir);

        // Synthesize 1.0 s 250 Hz voice clip (speaker A) and 1.0 s 3600 Hz clip (speaker B)
        let voice_a: Vec<f32> = (0..ASR_SAMPLE_RATE)
            .map(|i| 0.2 * (2.0 * PI * 250.0 * (i as f32) / ASR_SAMPLE_RATE as f32).sin())
            .collect();
        let voice_b: Vec<f32> = (0..ASR_SAMPLE_RATE)
            .map(|i| 0.2 * (2.0 * PI * 3600.0 * (i as f32) / ASR_SAMPLE_RATE as f32).sin())
            .collect();

        let ext = FakeVoiceprintExtractor;
        let mut verifier = SpeakerVerifier::from_vectors(Vec::new());
        let saved = verifier
            .enroll_clips(&ext, &dir, &[voice_a.as_slice()], 0.5)
            .expect("enroll speaker");
        assert_eq!(saved.len(), 1);
        assert!(saved[0].is_file());

        // Reload from disk (.npy roundtrip) and verify cosine match / reject
        let mut reloaded = SpeakerVerifier::load_dir(&dir).expect("reload npy dir");
        assert_eq!(reloaded.prototypes.len(), 1);
        assert_eq!(reloaded.prototypes[0].1.len(), SPEAKER_EMBED_DIM);

        let (probe_a, voiced_a) = ext.extract_embedding(&voice_a, 0.25).unwrap();
        let (probe_b, voiced_b) = ext.extract_embedding(&voice_b, 0.25).unwrap();
        let (ok_a, sim_a, src_a) = reloaded.verify_with_recent(&probe_a, voiced_a, 0.90, 100.0);
        assert!(ok_a && sim_a > 0.99 && src_a == "enrollment");

        let (ok_b, sim_b, _) = reloaded.verify_with_recent(&probe_b, voiced_b, 0.95, 105.0);
        assert!(!ok_b && sim_b < 0.95);

        // Write/read direct .npy verification
        let direct = dir.join("direct.npy");
        let raw_vec = vec![0.25f32, -0.5, 0.75, 1.0];
        write_npy_f32(&direct, &raw_vec).unwrap();
        assert_eq!(read_npy_f32(&direct).unwrap(), raw_vec);

        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn test_speaker_auto_collect_gates_diversity_and_fifo_eviction() {
        let dir = std::env::temp_dir().join(format!(
            "wife_auto_vp_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let mut verifier = SpeakerVerifier::from_vectors(Vec::new());
        // 3 manual anchor templates along distinct axes
        verifier.enroll_embedding(&dir, "master_anchor_0", &[1.0, 0.0, 0.0, 0.0]).unwrap();
        verifier.enroll_embedding(&dir, "spk_anchor_1", &[0.95, 0.31, 0.0, 0.0]).unwrap();
        verifier.enroll_embedding(&dir, "phone_anchor_2", &[0.95, 0.0, 0.31, 0.0]).unwrap();

        let threshold = 0.45f32;
        // Diverse probe (cosine ~0.70 with master_anchor_0, < 0.88 diversity cap)
        let diverse_probe = [0.70f32, 0.0, 0.0, 0.714];
        // Near-duplicate probe (cosine > 0.99 with master_anchor_0, >= 0.88 diversity cap)
        let dup_probe = [0.995f32, 0.05, 0.0, 0.05];

        // 1. Short voiced_secs (< 1.2s) rejected
        assert!(!verifier.should_auto_collect(&AutoCollectProbe { probe: &diverse_probe, voiced_secs: 1.1, accepted: true, sim: 0.70, source: "enrollment", solo_confirmed: false, threshold }));
        // 2. recent_confirmed strictly rejected (no chain drift)
        assert!(!verifier.should_auto_collect(&AutoCollectProbe { probe: &diverse_probe, voiced_secs: 2.0, accepted: true, sim: 0.75, source: "recent_confirmed", solo_confirmed: false, threshold }));
        // 3. enrollment below threshold + 0.08 rejected when not solo
        assert!(!verifier.should_auto_collect(&AutoCollectProbe { probe: &diverse_probe, voiced_secs: 2.0, accepted: true, sim: 0.50, source: "enrollment", solo_confirmed: false, threshold }));
        // 4. enrollment >= threshold + 0.08 with diversity accepted
        assert!(verifier.should_auto_collect(&AutoCollectProbe { probe: &diverse_probe, voiced_secs: 1.5, accepted: true, sim: 0.60, source: "enrollment", solo_confirmed: false, threshold }));
        // 5. diversity gate rejects already-covered timbre (max_sim >= 0.88)
        assert!(!verifier.should_auto_collect(&AutoCollectProbe { probe: &dup_probe, voiced_secs: 2.0, accepted: true, sim: 0.95, source: "enrollment", solo_confirmed: true, threshold }));
        // 6. solo_confirmed allows emotional/whisper variation above floor (threshold-0.05).max(0.35)=0.40
        assert!(verifier.should_auto_collect(&AutoCollectProbe { probe: &diverse_probe, voiced_secs: 1.5, accepted: false, sim: 0.42, source: "enrollment", solo_confirmed: true, threshold }));
        // 7. solo_confirmed still rejects stranger below floor
        assert!(!verifier.should_auto_collect(&AutoCollectProbe { probe: &diverse_probe, voiced_secs: 1.5, accepted: false, sim: 0.30, source: "enrollment", solo_confirmed: true, threshold }));

        // 8. Cold start (< 3 prototypes) allows solo_confirmed directly even with high similarity
        let cold = SpeakerVerifier::from_vectors(vec![("master_0".into(), vec![1.0, 0.0, 0.0, 0.0])]);
        assert!(cold.should_auto_collect(&AutoCollectProbe { probe: &dup_probe, voiced_secs: 1.5, accepted: false, sim: 0.20, source: "enrollment", solo_confirmed: true, threshold }));

        // 9. FIFO eviction caps auto_* at DEFAULT_MAX_AUTO_VOICEPRINTS (24) and preserves all manual anchors
        for i in 0..(DEFAULT_MAX_AUTO_VOICEPRINTS + 4) {
            let angle = (i as f32) * 0.11;
            let emb = [angle.cos(), angle.sin(), 0.25, 0.1 * ((i % 5) as f32)];
            let saved = verifier
                .auto_collect_embedding(&dir, &emb, 1_700_000_000 + (i as u64) * 120, DEFAULT_MAX_AUTO_VOICEPRINTS)
                .unwrap();
            assert!(saved.is_some());
        }

        let auto_names: Vec<&str> = verifier
            .prototypes
            .iter()
            .filter(|(n, _)| n.starts_with(AUTO_VOICEPRINT_PREFIX))
            .map(|(n, _)| n.as_str())
            .collect();
        assert_eq!(auto_names.len(), DEFAULT_MAX_AUTO_VOICEPRINTS);
        // Oldest 4 timestamps (0..4) must be evicted; newest (4..28) retained
        assert!(!auto_names.iter().any(|n| n.starts_with("auto_1700000000_")));
        assert!(!auto_names.iter().any(|n| n.starts_with("auto_1700000360_")));
        assert!(auto_names.iter().any(|n| n.starts_with("auto_1700000480_")));
        assert!(auto_names.iter().any(|n| n.starts_with("auto_1700003240_")));

        // Manual anchors strictly preserved in memory and on disk
        for anchor in ["master_anchor_0", "spk_anchor_1", "phone_anchor_2"] {
            assert!(verifier.prototypes.iter().any(|(n, _)| n == anchor));
            assert!(dir.join(format!("{anchor}.npy")).is_file());
        }
        // Disk count matches memory count (3 manual + 24 auto = 27)
        let disk_npy_count = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("npy"))
            .count();
        assert_eq!(disk_npy_count, 3 + DEFAULT_MAX_AUTO_VOICEPRINTS);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_multi_condition_10_slot_voiceprint_enrollment_and_clustering() {
        let dir = std::env::temp_dir().join(format!(
            "wife_vp_multi_cond_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut verifier = SpeakerVerifier::from_vectors(Vec::new());
        assert_eq!(VOICEPRINT_ENROLLMENT_PROMPTS, 10);

        // Enroll all 10 diverse slots across the 5 distinct acoustic/prosodic conditions.
        let condition_bases: [(VoiceprintCondition, [f32; 4]); 5] = [
            (VoiceprintCondition::NormalDaily, [1.0, 0.1, 0.0, 0.0]),
            (VoiceprintCondition::LateNightWhisper, [0.8, 0.6, 0.0, 0.0]),
            (VoiceprintCondition::ShortQuick, [0.9, 0.0, 0.4, 0.0]),
            (VoiceprintCondition::LivelyLoud, [0.85, 0.0, 0.0, 0.52]),
            (VoiceprintCondition::WarmCloseTired, [0.92, 0.25, 0.25, 0.1]),
        ];
        for slot in 0..VOICEPRINT_ENROLLMENT_PROMPTS {
            let cond = VoiceprintCondition::from_slot_index(slot);
            let base = condition_bases
                .iter()
                .find(|(c, _)| *c == cond)
                .unwrap()
                .1;
            let jitter = if slot % 2 == 0 { 0.02 } else { -0.02 };
            let emb = [base[0], base[1] + jitter, base[2] + jitter, base[3]];
            verifier
                .enroll_multi_condition_slot(&dir, slot, cond, &emb)
                .unwrap();
        }

        // Expect 10 individual slot samples + 5 per-condition centroids + 1 global mean centroid = 16
        let cluster_names: Vec<&str> = verifier
            .prototypes
            .iter()
            .filter(|(n, _)| n.starts_with(MULTI_CONDITION_CLUSTER_PREFIX))
            .map(|(n, _)| n.as_str())
            .collect();
        assert_eq!(cluster_names.len(), 6);
        assert!(cluster_names.contains(&"master_cluster_daily"));
        assert!(cluster_names.contains(&"master_cluster_whisper"));
        assert!(cluster_names.contains(&"master_cluster_quick"));
        assert!(cluster_names.contains(&"master_cluster_lively"));
        assert!(cluster_names.contains(&"master_cluster_warm_tired"));
        assert!(cluster_names.contains(&"master_cluster_global"));

        // Re-recording slot 2 replaces previous slot 2 without duplicating files
        verifier
            .enroll_multi_condition_slot(&dir, 2, VoiceprintCondition::LateNightWhisper, &[0.78, 0.62, 0.0, 0.0])
            .unwrap();
        let slot_count = verifier
            .prototypes
            .iter()
            .filter(|(n, _)| n.starts_with(MULTI_CONDITION_SLOT_PREFIX))
            .count();
        assert_eq!(slot_count, 10);

        // Removing/skipping slot 3 cleanly drops only slot 3 and preserves whisper cluster from slot 2
        assert!(verifier.remove_multi_condition_slot(&dir, 3).unwrap());
        assert_eq!(
            verifier
                .prototypes
                .iter()
                .filter(|(n, _)| n.starts_with(MULTI_CONDITION_SLOT_PREFIX))
                .count(),
            9
        );
        assert!(verifier
            .prototypes
            .iter()
            .any(|(n, _)| n == "master_cluster_whisper"));

        // Reloading from disk recovers all 9 slots + 6 clustered centroids cleanly
        let reloaded = SpeakerVerifier::load_dir(&dir).unwrap();
        assert_eq!(reloaded.prototypes.len(), 15);
        assert!(reloaded.verify(&[0.80, 0.60, 0.0, 0.0], 0.90).0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
