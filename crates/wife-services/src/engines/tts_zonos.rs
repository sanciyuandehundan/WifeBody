//! Layer 0 (`engines/tts_zonos`): Pure in-process Zonos3 TTS engine (`Zonos3Runtime`).
//!
//! Strictly Layer 0:
//! - ZERO imports of `binaural_physics`, `foley`, `spatial_presence`, or `tts_manager`.
//! - ZERO silent 5-tier fallback to stock `voices.json`: missing character voice assets return
//!   an explicit `Err(...)` so broken/missing character voice setups are never silently masked.
//! - Layer 2b (`outputs/voice/`) plugs in vocal-preset request planning (`TtsRequestPlanner`)
//!   and binaural/foley spatial rendering (`DryVoiceSpatializer`) via pure Layer-0 traits.

use anyhow::{bail, ensure, Result};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use wife_infer::zonos3_tts::{
    load_npy_f32_1d, load_npy_i32_2d, trim_leading_silence, Zonos3ControlSpan, Zonos3Runtime,
    Zonos3SynthRequest, Zonos3VoiceAssets, ZONOS3_SAMPLE_RATE,
};

pub use crate::engines::traits::{AudioChunk, SpatialTrack, SpeechTts};

/// Input passed to a pluggable Layer-2b `TtsRequestPlanner` to construct a `Zonos3SynthRequest`
/// with emotion presets, LACI decode overrides, and Japanese whisper curves.
pub struct ZonosRequestPlanInput<'a> {
    pub text: &'a str,
    pub opts: &'a TtsOptions,
    pub seed: Option<i64>,
    pub voice: Zonos3VoiceAssets,
    pub voice_revision: Option<Arc<()>>,
    pub meta: &'a VoiceAssetMeta,
}

/// Layer-0 hook implemented by `outputs/voice/vocal_presets.rs` (breaks `tts_client <-> tts_manager`).
pub trait TtsRequestPlanner: Send + Sync {
    fn build_request(&self, input: ZonosRequestPlanInput<'_>) -> Zonos3SynthRequest;
}

/// Streaming dry-to-stereo spatializer instance created per synthesis utterance.
pub trait DryVoiceStreamRenderer: Send {
    fn scene_metadata(&self) -> Option<Value>;
    fn render_packet(&mut self, dry: &[f32], is_final: bool, cancel: &AtomicBool) -> Vec<u8>;
}

/// Layer-0 hook implemented by `outputs/voice/spatial_presence.rs` (breaks `tts_client <-> spatial_presence`).
pub trait DryVoiceSpatializer: Send + Sync {
    fn create_renderer(&self, opts: &TtsOptions, voice_air: bool) -> Box<dyn DryVoiceStreamRenderer>;
}

/// Default dry mono->stereo PCM16 renderer when no spatializer hook is attached.
struct DryStereoPassThrough;

impl DryVoiceStreamRenderer for DryStereoPassThrough {
    fn scene_metadata(&self) -> Option<Value> {
        None
    }

    fn render_packet(&mut self, dry: &[f32], _is_final: bool, cancel: &AtomicBool) -> Vec<u8> {
        if cancel.load(Ordering::Acquire) || dry.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(dry.len() * 4);
        for &s in dry {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            let b = v.to_le_bytes();
            out.extend_from_slice(&b);
            out.extend_from_slice(&b);
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TtsSegmentLimits {
    pub target: usize,
    pub min: usize,
    pub max: usize,
    pub min_tail: usize,
}

impl Default for TtsSegmentLimits {
    fn default() -> Self {
        Self::cjk()
    }
}

impl TtsSegmentLimits {
    pub const fn cjk() -> Self {
        Self {
            target: 52,
            min: 32,
            max: 72,
            min_tail: 12,
        }
    }

    pub const fn latin() -> Self {
        Self {
            target: 112,
            min: 64,
            max: 160,
            min_tail: 24,
        }
    }
}

/// Resolve TTS segmentation character limits for a language tag (`en` uses wider Latin word budgets;
/// CJK languages `zh`/`ja`/`ko` use denser ideograph budgets).
pub fn tts_segment_limits(lang: &str) -> TtsSegmentLimits {
    let trimmed = lang.trim().to_ascii_lowercase();
    if trimmed == "en"
        || trimmed.starts_with("en-")
        || trimmed.starts_with("en_")
        || trimmed == "eng"
        || trimmed == "english"
    {
        TtsSegmentLimits::latin()
    } else {
        TtsSegmentLimits::cjk()
    }
}

#[derive(Deserialize)]
struct TtsPresetsMeta {
    emotions: Vec<TtsEmotionMeta>,
}
#[derive(Deserialize)]
struct TtsEmotionMeta {
    key: String,
    label: String,
    description: String,
}
pub fn tts_emotion_options() -> &'static [(&'static str, &'static str, &'static str)] {
    static OPTS: std::sync::OnceLock<&'static [(&'static str, &'static str, &'static str)]> = std::sync::OnceLock::new();
    OPTS.get_or_init(|| {
        let meta: TtsPresetsMeta = serde_json::from_str(wife_core::embedded_assets::TTS_PRESETS_JSON).expect("valid tts_presets.json");
        let v: Vec<(&'static str, &'static str, &'static str)> = meta.emotions.into_iter().map(|e| (
            Box::leak(e.key.into_boxed_str()) as &'static str,
            Box::leak(e.label.into_boxed_str()) as &'static str,
            Box::leak(e.description.into_boxed_str()) as &'static str,
        )).collect();
        Box::leak(v.into_boxed_slice())
    })
}

#[inline]
fn is_trailing_punct(c: char) -> bool {
    wife_core::text::is_trailing_punct_or_space(c)
}

fn is_forbidden_cut(chars: &[char], end: usize) -> bool {
    if end == 0 || end >= chars.len() {
        return false;
    }
    let prev = chars[end - 1];
    let next = chars[end];
    if wife_core::text::is_closing_punct(next) {
        return true;
    }
    if (prev == wife_core::text::ELLIPSIS && next == wife_core::text::ELLIPSIS) || (prev == wife_core::text::EM_DASH && next == wife_core::text::EM_DASH) {
        return true;
    }
    if (wife_core::text::is_strong_sentence_end(prev) || prev == wife_core::text::EM_DASH)
        && wife_core::text::is_chainable_punct(next)
    {
        return true;
    }
    false
}

fn is_combining_mark(ch: char) -> bool {
    let cp = ch as u32;
    (0x0300..=0x036F).contains(&cp)
        || (0x1AB0..=0x1AFF).contains(&cp)
        || (0x1DC0..=0x1DFF).contains(&cp)
        || (0x20D0..=0x20FF).contains(&cp)
        || (0xFE20..=0xFE2F).contains(&cp)
}

fn meaningful_length(text: &str) -> usize {
    text.chars().filter(|c| !is_trailing_punct(*c)).count()
}

fn is_decimal_point(chars: &[char], idx: usize) -> bool {
    chars[idx] == '.'
        && idx > 0
        && idx + 1 < chars.len()
        && chars[idx - 1].is_ascii_digit()
        && chars[idx + 1].is_ascii_digit()
}

fn boundary_rank(chars: &[char], end: usize) -> Option<u8> {
    if end == 0 || end > chars.len() || is_forbidden_cut(chars, end) {
        return None;
    }
    let mut idx = end - 1;
    while wife_core::text::is_closing_punct(chars[idx]) {
        if idx == 0 {
            return None;
        }
        idx -= 1;
    }
    let ch = chars[idx];
    if ch == '.' && is_decimal_point(chars, idx) {
        return None;
    }
    if ch == '\n' {
        Some(0)
    } else if wife_core::text::is_strong_sentence_end(ch) {
        Some(1)
    } else if wife_core::text::is_soft_boundary(ch) {
        Some(2)
    } else {
        None
    }
}

fn safe_hard_boundary(chars: &[char], proposed: usize, lower: usize, upper: usize) -> usize {
    let mut end = proposed.clamp(lower, upper);
    while end > lower {
        let prev = chars[end - 1];
        let next = chars.get(end).copied();
        let next_comb = next.map(is_combining_mark).unwrap_or(false);
        let next_vs = next.map(|c| (0xfe00..=0xfe0f).contains(&(c as u32))).unwrap_or(false);
        if prev != wife_core::text::JOINER
            && next != Some(wife_core::text::JOINER)
            && !next_comb
            && !next_vs
            && !is_forbidden_cut(chars, end)
        {
            break;
        }
        end -= 1;
    }
    while end < chars.len() && is_forbidden_cut(chars, end) {
        end += 1;
    }
    end
}

fn choose_boundary(chars: &[char], start: usize, limits: TtsSegmentLimits) -> usize {
    let remaining = chars.len() - start;
    if remaining <= limits.max {
        return chars.len();
    }
    let lower = start + limits.min;
    let upper = chars.len().min(start + limits.max);
    let upper_ext = chars.len().min(upper + 3);
    let target = upper.min(start + limits.target);

    let mut best: Option<(u8, usize, usize)> = None;
    for end in lower..=upper_ext {
        if end > upper
            && !wife_core::text::is_closing_punct(chars[end - 1])
            && !wife_core::text::is_chainable_punct(chars[end - 1])
        {
            break;
        }
        let Some(rank) = boundary_rank(chars, end) else {
            continue;
        };
        let tail: String = chars[end..].iter().collect();
        if !tail.is_empty() && meaningful_length(&tail) < limits.min_tail {
            continue;
        }
        let cand = (rank, end.abs_diff(target), end);
        if best.map_or(true, |b| cand < b) {
            best = Some(cand);
        }
    }
    if let Some((_, _, end)) = best {
        return end;
    }

    let mut word_best: Option<(usize, usize)> = None;
    for end in lower..=upper {
        if chars[end - 1].is_whitespace() && !is_forbidden_cut(chars, end) {
            let tail: String = chars[end..].iter().collect();
            if meaningful_length(&tail) >= limits.min_tail {
                let cand = (end.abs_diff(target), end);
                if word_best.map_or(true, |b| cand < b) {
                    word_best = Some(cand);
                }
            }
        }
    }
    if let Some((_, end)) = word_best {
        return end;
    }
    safe_hard_boundary(chars, target, lower, upper)
}

/// Deterministic punctuation-aware segmentation using explicit `TtsSegmentLimits`.
pub fn split_tts_text_with_limits(text: &str, limits: TtsSegmentLimits) -> Vec<String> {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let trimmed = normalized.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() <= limits.max {
        return vec![trimmed.to_string()];
    }

    let mut segments = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        let mut end = choose_boundary(&chars, start, limits);
        if end <= start {
            end = chars.len().min(start + limits.target);
        }
        let seg: String = chars[start..end].iter().collect();
        if !seg.is_empty() {
            segments.push(seg);
        }
        start = end;
    }

    if segments.len() > 1 && meaningful_length(segments.last().unwrap()) < limits.min_tail {
        let last = segments.pop().unwrap();
        segments.last_mut().unwrap().push_str(&last);
    }
    segments
}

/// Language-aware deterministic punctuation-aware segmentation.
pub fn split_tts_text_for_lang(text: &str, lang: &str) -> Vec<String> {
    split_tts_text_with_limits(text, tts_segment_limits(lang))
}

/// Deterministic punctuation-aware segmentation using default CJK limits.
pub fn split_tts_text(text: &str) -> Vec<String> {
    split_tts_text_with_limits(text, TtsSegmentLimits::default())
}

pub fn prepare_tts_inference_text_for_lang(text: &str, lang: &str) -> String {
    split_tts_text_for_lang(text, lang).join("\n")
}

pub fn prepare_tts_inference_text(text: &str) -> String {
    split_tts_text(text).join("\n")
}

#[derive(Clone, Default)]
pub struct TtsOptions {
    pub emotion: String,
    pub ref_text: String,
    pub ref_lang: String,
    pub text_lang: String,
    pub voice_dir: String,
    pub streaming_mode: u8,
    pub asmr_mode: bool,
    pub scene: String,
    pub closeness: Option<f64>,
    pub side: String,
    pub motion: Option<Value>,
    pub utterance: Option<i64>,
    pub head_pose: Option<Arc<wife_core::config::SharedListenerHeadPose>>,
}

impl std::fmt::Debug for TtsOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TtsOptions")
            .field("emotion", &self.emotion)
            .field("ref_lang", &self.ref_lang)
            .field("text_lang", &self.text_lang)
            .field("voice_dir", &self.voice_dir)
            .field("asmr_mode", &self.asmr_mode)
            .field("scene", &self.scene)
            .field("closeness", &self.closeness)
            .field("side", &self.side)
            .field("has_head_pose", &self.head_pose.is_some())
            .finish()
    }
}

impl TtsOptions {
    /// Construct streaming TTS options for an explicit language tag (`zh`, `ja`, `en`, `ko`).
    pub fn for_lang(lang: impl Into<String>, emotion: impl Into<String>) -> Self {
        let lang = lang.into();
        Self {
            emotion: emotion.into(),
            ref_lang: lang.clone(),
            text_lang: lang,
            streaming_mode: 3,
            ..Default::default()
        }
    }

    /// Construct streaming TTS options inheriting the active runtime `her_lang`.
    pub fn for_her(emotion: impl Into<String>) -> Self {
        Self::for_lang(wife_i18n::global().her().lang().code(), emotion)
    }
}

#[cfg(test)]
pub type TestSynthHandler = dyn Fn(&Value, &AtomicBool, &mut dyn FnMut(AudioChunk) -> Result<()>) -> Result<()>
    + Send
    + Sync;

#[derive(Clone)]


enum TtsBackend {
    InProcess(Arc<Zonos3Runtime>),
    Unavailable,
    #[cfg(test)]
    Mock(Arc<TestSynthHandler>),
}

/// Pure in-process TTS engine backed by `wife_infer::zonos3_tts::Zonos3Runtime`, with optional
/// plug-in hooks for vocal-preset planning and binaural spatialization injected from Layer 2b.
#[derive(Clone)]
pub struct TTSClient {
    assets: Arc<parking_lot::Mutex<Option<CachedVoice>>>,
    backend: TtsBackend,
    planner: Option<Arc<dyn TtsRequestPlanner>>,
    spatializer: Option<Arc<dyn DryVoiceSpatializer>>,
}

impl TTSClient {
    /// Wire directly to an in-process `Zonos3Runtime` (dry synthesis unless Layer-2b hooks are attached).
    pub fn in_process(runtime: Arc<Zonos3Runtime>) -> Self {
        Self {
            assets: Default::default(),
            backend: TtsBackend::InProcess(runtime),
            planner: None,
            spatializer: None,
        }
    }

    /// Attach plug-in vocal-preset planner and spatializer hooks from Layer 2b (`outputs/voice/`).
    pub fn with_voice_hooks(
        mut self,
        planner: Arc<dyn TtsRequestPlanner>,
        spatializer: Arc<dyn DryVoiceSpatializer>,
    ) -> Self {
        self.planner = Some(planner);
        self.spatializer = Some(spatializer);
        self
    }

    /// Create a disabled client that reports unready and fails synthesis cleanly with explicit errors.
    pub fn unavailable() -> Self {
        Self {
            assets: Default::default(),
            backend: TtsBackend::Unavailable,
            planner: None,
            spatializer: None,
        }
    }

    #[cfg(test)]
    pub fn with_mock(handler: Arc<TestSynthHandler>) -> Self {
        Self {
            assets: Default::default(),
            backend: TtsBackend::Mock(handler),
            planner: None,
            spatializer: None,
        }
    }

    pub fn runtime(&self) -> Option<&Arc<Zonos3Runtime>> {
        match &self.backend {
            TtsBackend::InProcess(rt) => Some(rt),
            _ => None,
        }
    }

    pub(crate) fn invalidate_voice(&self) {
        self.assets.lock().take();
    }

    /// Prepare only the selected character's reference, before text is
    /// available. Synthesis rechecks the file and final turn options.
    pub(crate) fn prepare_voice(
        &self, reference: &str, opts: &TtsOptions, cancel: &AtomicBool,
    ) -> Result<()> {
        let Some(rt) = self.runtime() else { return Ok(()) };
        if reference.trim().is_empty() && opts.voice_dir.trim().is_empty() {
            return Ok(());
        }
        rt.ensure_loaded_cancellable(cancel)?;
        let (voice, voice_revision, meta) = resolve_voice_assets(rt, &self.assets, cancel, reference, opts)?;
        if voice.reference_codes.is_none() { return Ok(()); }
        let Some(planner) = &self.planner else { return Ok(()) };
        // Only the voice and preset rows can be known before the clause.
        // The planner re-evaluates the full text and body for synthesis.
        let plan = planner.build_request(ZonosRequestPlanInput {
            text: "", opts, seed: None, voice, voice_revision, meta: &meta,
        });
        rt.prepare_reference(&plan, cancel)
    }

    pub fn is_ready_sync(&self) -> bool {
        match &self.backend {
            TtsBackend::InProcess(rt) => rt.is_available() || rt.is_loaded(),
            TtsBackend::Unavailable => false,
            #[cfg(test)]
            TtsBackend::Mock(_) => true,
        }
    }

    pub async fn health(&self) -> Result<Value> {
        match &self.backend {
            TtsBackend::InProcess(rt) => {
                let s = rt.stats();
                let loaded = rt.is_loaded();
                Ok(json!({
                    "status": if loaded || rt.is_available() { "ok" } else { "not_ready" },
                    "model_loaded": loaded,
                    "discovery_ms": s.discovery_ms,
                    "load_ms": s.load_ms,
                    "last_dry_ms": s.last_ttfa_ms,
                    "last_prefix_hit": s.last_prefix_hit,
                    "device": s.active_backend,
                    "text_encoder_device": s.active_backend,
                    "dtype": "bf16+f32",
                    "version": "zonos3-mini-rust-native",
                    "sample_rate": ZONOS3_SAMPLE_RATE,
                    "channels": 2,
                    "vram_bytes_used": s.vram_bytes_used,
                    "game_mode": s.game_mode,
                    "has_whisper_ja": s.has_whisper_ja,
                    "steering_controls_count": s.steering_controls_count,
                }))
            }
            TtsBackend::Unavailable => {
                bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcTtsUnavailable))
            }
            #[cfg(test)]
            TtsBackend::Mock(_) => Ok(json!({
                "status": "ok",
                "model_loaded": true,
                "device": "mock",
                "sample_rate": ZONOS3_SAMPLE_RATE,
                "channels": 2,
            })),
        }
    }

    pub async fn is_ready(&self) -> bool {
        self.is_ready_sync()
    }

    /// Extract a 192-d speaker embedding in-process via MECT-B2.
    pub fn embed_speaker(&self, wav_mono: &[f32], sample_rate: u32) -> Result<Vec<f32>> {
        match &self.backend {
            TtsBackend::InProcess(rt) => rt.embed_speaker(wav_mono, sample_rate),
            _ => bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcTtsUnavailable)),
        }
    }

    pub fn build_payload(text: &str, ref_audio_path: &str, opts: &TtsOptions, seed: Option<i64>) -> Value {
        let mut map = Map::new();
        map.insert("text".into(), json!(text));
        map.insert("ref_audio_path".into(), json!(ref_audio_path));
        if !opts.voice_dir.trim().is_empty() {
            map.insert("voice_dir".into(), json!(opts.voice_dir.trim()));
        }
        if !opts.emotion.is_empty() {
            map.insert("emotion".into(), json!(opts.emotion));
        }
        if !opts.ref_text.is_empty() {
            map.insert("ref_text".into(), json!(opts.ref_text));
        }
        if !opts.ref_lang.is_empty() {
            map.insert("ref_lang".into(), json!(opts.ref_lang));
        }
        if !opts.text_lang.is_empty() {
            map.insert("text_lang".into(), json!(opts.text_lang));
        }
        if let Some(s) = seed {
            map.insert("seed".into(), json!(s));
        } else {
            map.insert("streaming_mode".into(), json!(opts.streaming_mode));
        }
        if opts.asmr_mode {
            map.insert("asmr_mode".into(), json!(true));
        }
        if !opts.scene.is_empty() {
            map.insert("scene".into(), json!(opts.scene));
        }
        if let Some(c) = opts.closeness {
            let clamped = (c.clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
            map.insert("closeness".into(), json!(clamped));
        }
        if !opts.side.is_empty() {
            map.insert("side".into(), json!(opts.side));
        }
        if let Some(ref m) = opts.motion {
            let stationary = !opts.asmr_mode && m["carrier"] == "daily_no_body"
                && m["doll_carrier"] != true && m["sleep_mode"] != true
                && m["continuous"] != true && m["from_xyz"].is_null() && m["ear_pressure"].is_null()
                && m["from"] == m["head"] && m["to"] == m["head"]
                && m["from_lr"] == m["lr"] && m["from_sector"] == m["sector"]
                && m["from_hand"] == m["hand"] && m["hand"] == "none"
                && m["hand_act"] == "none" && m["oral"] == "none" && m["contact"] == "none"
                && m["tone"] == "normal" && m["pursue"] != "chase"
                && m["actions"].as_array().is_some_and(Vec::is_empty)
                && matches!(m["head"].as_str(), Some("beside" | "far_seat" | "far_lie"));
            if stationary {
                let mut pose = Map::new();
                for key in [
                    "head",
                    "sector",
                    "tone",
                    "explicit_voice",
                    "voice_mix",
                    "sfx_tier",
                    "ease_pace",
                    "mood",
                    "pace",
                    "whisper_tail",
                    "sustained_emotions",
                    "text_normalization",
                ] {
                    if let Some(value) = m.get(key) { pose.insert(key.to_owned(), value.clone()); }
                }
                map.insert("static_pose".into(), Value::Object(pose));
            } else {
                map.insert("motion".into(), m.clone());
            }
        }
        if let Some(u) = opts.utterance {
            map.insert("utterance".into(), json!(u));
        }
        Value::Object(map)
    }

    fn plan_request(
        &self,
        rt: &Zonos3Runtime,
        req_input: &SynthPlanRequest<'_>,
        cancel: &AtomicBool,
    ) -> Result<Zonos3SynthRequest> {
        make_synth_request(rt, &self.assets, req_input, self.planner.as_deref(), cancel)
    }

    fn make_renderer(&self, opts: &TtsOptions, voice_air: bool) -> Box<dyn DryVoiceStreamRenderer> {
        if let Some(ref sp) = self.spatializer {
            sp.create_renderer(opts, voice_air)
        } else {
            Box::new(DryStereoPassThrough)
        }
    }

    pub async fn synthesize(&self, text: &str, ref_audio_path: &str, opts: &TtsOptions, seed: i64) -> Result<Value> {
        let rt = match &self.backend {
            TtsBackend::InProcess(rt) => Arc::clone(rt),
            TtsBackend::Unavailable => {
                bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcTtsUnavailable))
            }
            #[cfg(test)]
            TtsBackend::Mock(handler) => {
                let payload = Self::build_payload(text, ref_audio_path, opts, Some(seed));
                let cancel = AtomicBool::new(false);
                let mut total_bytes = 0usize;
                handler(&payload, &cancel, &mut |chunk| {
                    total_bytes += chunk.pcm.len();
                    Ok(())
                })?;
                return Ok(json!({
                    "success": true,
                    "pcm_bytes": total_bytes,
                    "sample_rate": ZONOS3_SAMPLE_RATE,
                    "channels": 2,
                }));
            }
        };
        let client = self.clone();
        let (text, path, opts) = (text.to_owned(), ref_audio_path.to_owned(), opts.clone());
        let guard = CancelOnDrop::default();
        let cancel = guard.0.clone();
        let out_pcm = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
            let req = client.plan_request(
                &rt,
                &SynthPlanRequest {
                    text: &text,
                    ref_audio_path: &path,
                    opts: &opts,
                    seed: Some(seed),
                },
                &cancel,
            )?;
            let dry = rt.synthesize(&req, &cancel)?;
            let mut renderer = client.make_renderer(&opts, req.whisper_ja_dose <= 0.0);
            Ok(renderer.render_packet(&dry, true, &cancel))
        }).await??;
        let duration = (out_pcm.len() / 4) as f64 / ZONOS3_SAMPLE_RATE as f64;
        Ok(json!({
            "success": true,
            "pcm_bytes": out_pcm.len(),
            "audio_duration": (duration * 100.0).round() / 100.0,
            "sample_rate": ZONOS3_SAMPLE_RATE,
            "channels": 2,
        }))
    }

    /// Parses the 16-byte `WIFEPCM1` framing header (`"WIFEPCM1"` + `<u32 rate, u16 channels, u16 width>`).
    pub fn parse_wifepcm1_header(buf: &[u8]) -> Option<(u32, u16, u16, usize)> {
        if buf.len() < 16 || &buf[..8] != b"WIFEPCM1" {
            return None;
        }
        let sr = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        let ch = u16::from_le_bytes([buf[12], buf[13]]);
        let width = u16::from_le_bytes([buf[14], buf[15]]);
        Some((sr.max(8000), ch.max(1), width.max(2), 16))
    }

    pub async fn synthesize_stream(
        &self,
        text: &str,
        ref_audio_path: &str,
        opts: &TtsOptions,
        cancel: &AtomicBool,
        mut on_chunk: impl FnMut(AudioChunk) -> Result<()>,
    ) -> Result<()> {
        if cancel.load(Ordering::Acquire) {
            return Ok(());
        }
        let guard = CancelOnDrop::default();
        let flag = guard.0.clone();
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        let client = self.clone();
        let (text, path, opts) = (text.to_owned(), ref_audio_path.to_owned(), opts.clone());
        let worker = tokio::task::spawn_blocking(move || {
            client.stream_blocking(&text, &path, &opts, &flag, |chunk| {
                tx.blocking_send(chunk).map_err(|_| anyhow::anyhow!("tts receiver closed"))
            })
        });
        let mut callback = Ok(());
        while !cancel.load(Ordering::Acquire) {
            tokio::select! {
                item = rx.recv() => {
                    let Some(chunk) = item else { break };
                    if cancel.load(Ordering::Acquire) { break; }
                    callback = on_chunk(chunk);
                    if callback.is_err() { break; }
                }
                _ = tokio::time::sleep(std::time::Duration::from_millis(5)) => {}
            }
        }
        drop(guard);
        drop(rx);
        let result = worker.await?;
        callback?;
        if cancel.load(Ordering::Acquire) { Ok(()) } else { result }
    }

    pub(crate) fn stream_blocking(
        &self,
        text: &str,
        ref_audio_path: &str,
        opts: &TtsOptions,
        cancel: &AtomicBool,
        mut on_chunk: impl FnMut(AudioChunk) -> Result<()>,
    ) -> Result<()> {
        if cancel.load(Ordering::Acquire) {
            return Ok(());
        }
        let effective_lang = if !opts.text_lang.trim().is_empty() {
            opts.text_lang.as_str()
        } else if !opts.ref_lang.trim().is_empty() {
            opts.ref_lang.as_str()
        } else {
            wife_i18n::global().her().lang().code()
        };
        let prepared = prepare_tts_inference_text_for_lang(text, effective_lang);
        ensure!(!prepared.trim().is_empty(), "empty tts text");
        let rt = match &self.backend {
            TtsBackend::Unavailable => bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcTtsUnavailable)),
            #[cfg(test)]
            TtsBackend::Mock(handler) => {
                let payload = Self::build_payload(&prepared, ref_audio_path, opts, None);
                return handler(&payload, cancel, &mut on_chunk);
            }
            TtsBackend::InProcess(rt) => rt,
        };
        let turn = opts.utterance.unwrap_or_default();
        crate::engines::timing::mark(turn, "tts_start", "");
        let req = self.plan_request(
            rt,
            &SynthPlanRequest {
                text: &prepared,
                ref_audio_path,
                opts,
                seed: None,
            },
            cancel,
        )?;
        let mut renderer = self.make_renderer(opts, req.whisper_ja_dose <= 0.0);
        let scene_json = renderer.scene_metadata();
        let mut first = true;
        rt.synthesize_stream(&req, cancel, |dry, is_final| {
            if first {
                crate::engines::timing::mark(turn, "tts_dry", "");
            }
            let pcm = renderer.render_packet(dry, is_final, cancel);
            if !pcm.is_empty() && !cancel.load(Ordering::Acquire) {
                if first {
                    first = false;
                    crate::engines::timing::mark(turn, "tts_stereo", "");
                }
                on_chunk(AudioChunk {
                    pcm,
                    sample_rate: ZONOS3_SAMPLE_RATE,
                    channels: 2,
                    spatial: None,
                    scene: scene_json.clone(),
                })?;
            }
            Ok(())
        })
    }
}

impl SpeechTts for TTSClient {
    fn synthesize_dry(
        &self,
        text: &str,
        ref_audio_path: &str,
        cancel: &AtomicBool,
        on_chunk: &mut dyn FnMut(AudioChunk) -> Result<()>,
    ) -> Result<()> {
        let opts = TtsOptions::for_her("general");
        self.stream_blocking(text, ref_audio_path, &opts, cancel, on_chunk)
    }
}

#[derive(Default)]
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

pub fn is_japanese_lang(s: &str) -> bool {
    let l = s.trim().to_ascii_lowercase();
    l == "ja" || l == "jp" || l == "japanese" || wife_i18n::Lang::try_from_alias(s) == Some(wife_i18n::Lang::Ja)
}

#[derive(PartialEq)]
struct VoiceFile {
    path: PathBuf,
    voice_dir: String,
    reference: String,
    modified: std::time::SystemTime,
    created: Option<std::time::SystemTime>,
    bytes: u64,
}

impl VoiceFile {
    fn read(path: &Path, opts: &TtsOptions, reference: &str) -> Option<Self> {
        let meta = path.metadata().ok()?;
        if !meta.is_file() { return None; }
        Some(Self {
            path: path.to_owned(),
            voice_dir: opts.voice_dir.clone(),
            reference: reference.to_owned(),
            modified: meta.modified().ok()?,
            created: meta.created().ok(),
            bytes: meta.len(),
        })
    }
}

#[derive(PartialEq)]
enum VoiceSource {
    File(VoiceFile),
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ZonosProfileMeta {
    #[serde(default)]
    pub(crate) prefixes: Vec<String>,
    #[serde(default)]
    pub(crate) asmr_prefixes: Vec<String>,
    #[serde(default)]
    pub(crate) controls: BTreeMap<String, f32>,
    #[serde(default)]
    pub(crate) asmr_controls: BTreeMap<String, f32>,
    #[serde(default)]
    pub(crate) steer_hold: Option<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct VoiceAssetMeta {
    pub is_breath_prefix: bool,
    pub profile: Option<ZonosProfileMeta>,
}

fn read_zonos_profile(dir: &Path) -> Option<ZonosProfileMeta> {
    let raw = std::fs::read_to_string(dir.join("zonos_profile.json")).ok()?;
    serde_json::from_str::<ZonosProfileMeta>(&raw).ok()
}

struct CachedVoice {
    source: VoiceSource,
    assets: Zonos3VoiceAssets,
    revision: Arc<()>,
}

/// Minimal PCM16 mono WAV loader for speaker reference files (zero `foley` coupling in Layer 0).
fn load_wav_mono(path: &Path, target_sr: u32) -> Result<Vec<f64>> {
    let raw = std::fs::read(path)?;
    if raw.len() < 44 || &raw[0..4] != b"RIFF" || &raw[8..12] != b"WAVE" {
        bail!("invalid WAV file: {}", path.display());
    }
    let mut sr = target_sr;
    let mut channels = 1u16;
    let mut pos = 12usize;
    let mut data_slice: Option<&[u8]> = None;
    while pos + 8 <= raw.len() {
        let id = &raw[pos..pos + 4];
        let size = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]) as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(raw.len());
        if id == b"fmt " && end - pos >= 16 {
            channels = u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]).max(1);
            sr = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]).max(8000);
        } else if id == b"data" {
            data_slice = Some(&raw[pos..end]);
        }
        pos = end + (size & 1);
    }
    let bytes = data_slice.ok_or_else(|| anyhow::anyhow!("WAV missing data chunk"))?;
    let ch = channels as usize;
    let frame_bytes = ch * 2;
    let frames = bytes.len() / frame_bytes;
    let mut mono = Vec::with_capacity(frames);
    for f in bytes.chunks_exact(frame_bytes) {
        let mut acc = 0.0f64;
        for c in 0..ch {
            acc += i16::from_le_bytes([f[c * 2], f[c * 2 + 1]]) as f64 / 32768.0;
        }
        mono.push(acc / ch as f64);
    }
    if sr == target_sr || mono.len() < 2 {
        return Ok(mono);
    }
    let out_len = ((mono.len() as f64 * target_sr as f64) / sr as f64).round() as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = (i as f64) * (sr as f64 / target_sr as f64);
        let idx = (src.floor() as usize).min(mono.len() - 2);
        let frac = src - idx as f64;
        resampled.push(mono[idx] * (1.0 - frac) + mono[idx + 1] * frac);
    }
    Ok(resampled)
}

fn read_voice_file(path: &Path, rt: &Zonos3Runtime, cancel: &AtomicBool) -> Option<Zonos3VoiceAssets> {
    let mut voice = Zonos3VoiceAssets::default();
    if path.file_name().is_some_and(|s| s == "zonos_speaker.npy") {
        voice.speaker_embedding = Some(load_npy_f32_1d(path).ok()?);
    } else if path.extension().is_some_and(|s| s == "npy") {
        let (codes, cols) = load_npy_i32_2d(path).ok()?;
        if cols != 10 || codes.is_empty() || !codes.iter().all(|c| (0..4096).contains(c)) {
            return None;
        }
        let frames = codes.len() / cols;
        voice.reference_codes = Some((codes, frames));
        voice.speaker_mode = Some("reference".into());
        return Some(voice);
    } else {
        let wav: Vec<f32> = load_wav_mono(path, 16_000).ok()?.into_iter().map(|v| v as f32).collect();
        if wav.is_empty() || cancel.load(Ordering::Acquire) { return None; }
        let trim_cfg = rt.reference_trim_config(None);
        let prepared = trim_leading_silence(&wav, 16_000, trim_cfg);
        voice.speaker_embedding = Some(
            rt.embed_speaker_raw_cancellable(&prepared.samples, 16_000, cancel).ok()?,
        );
    }
    let embedding = voice.speaker_embedding.as_ref()?;
    if embedding.len() != 192 || !embedding.iter().all(|v| v.is_finite()) {
        return None;
    }
    voice.speaker_mode = Some("embedding".into());
    Some(voice)
}

fn is_breath_prefix_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .map(|n| n.to_ascii_lowercase().contains("breath"))
        .unwrap_or(false)
}

fn resolve_voice_assets(
    rt: &Zonos3Runtime,
    cache: &parking_lot::Mutex<Option<CachedVoice>>,
    cancel: &AtomicBool,
    ref_audio_path: &str,
    opts: &TtsOptions,
) -> Result<(Zonos3VoiceAssets, Option<Arc<()>>, VoiceAssetMeta)> {
    let emotion = if opts.emotion.trim().is_empty() {
        "general"
    } else {
        opts.emotion.trim()
    };
    let mut dirs = Vec::<PathBuf>::new();
    if !opts.voice_dir.trim().is_empty() {
        let base = PathBuf::from(opts.voice_dir.trim());
        dirs.push(base.join(emotion));
        if emotion != "general" {
            dirs.push(base.join("general"));
        }
        dirs.push(base);
    }
    if !ref_audio_path.trim().is_empty() {
        let rp = Path::new(ref_audio_path.trim());
        if let Some(parent) = rp.parent() {
            dirs.push(parent.to_path_buf());
        }
    }

    let motion_tone = opts
        .motion
        .as_ref()
        .and_then(|m| m.get("tone"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let sleep_mode = opts
        .motion
        .as_ref()
        .and_then(|m| m.get("sleep_mode"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let explicit_normal = opts
        .motion
        .as_ref()
        .and_then(|m| m.get("explicit_voice"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
        && motion_tone == "normal";
    let close = opts.asmr_mode
        || opts.closeness.is_some_and(|c| c >= 0.85)
        || opts
            .motion
            .as_ref()
            .and_then(|m| m.get("head"))
            .and_then(Value::as_str)
            == Some("ear");
    let wants_asmr_soft = !explicit_normal && (sleep_mode || motion_tone == "soft") && (close || sleep_mode);
    let wants_asmr_breath = !explicit_normal
        && !wants_asmr_soft
        && (opts.asmr_mode || close || matches!(motion_tone, "whisper" | "breathy" | "aroused"));
    let rotation_idx = opts.utterance.unwrap_or(0).unsigned_abs() as usize;

    // 4-state voice asset resolution:
    //   1. ASMR soft/sleep: zonos_prefix_asmr_soft.npy
    //   2. ASMR breath/whisper/aroused: zonos_prefix_asmr_breath.npy -> zonos_prefix_breath.npy
    //   3. Daily normal: deterministic rotation over zonos_profile.json `prefixes` / [zonos_prefix.npy, zonos_prefix_2.npy]
    //   4. Embedding fallback: zonos_speaker.npy -> reference.wav
    let mut candidates: Vec<(PathBuf, Option<ZonosProfileMeta>)> = Vec::new();
    for dir in dirs {
        let profile = read_zonos_profile(&dir);
        let mut push_unique = |p: PathBuf| {
            if !candidates.iter().any(|(existing, _)| existing == &p) {
                candidates.push((p, profile.clone()));
            }
        };
        if wants_asmr_soft {
            push_unique(dir.join("zonos_prefix_asmr_soft.npy"));
            if let Some(ref prof) = profile {
                for name in &prof.asmr_prefixes {
                    if name.to_ascii_lowercase().contains("soft") {
                        push_unique(dir.join(name));
                    }
                }
            }
            push_unique(dir.join("zonos_prefix_asmr_breath.npy"));
            push_unique(dir.join("zonos_prefix_breath.npy"));
        } else if wants_asmr_breath {
            push_unique(dir.join("zonos_prefix_asmr_breath.npy"));
            push_unique(dir.join("zonos_prefix_breath.npy"));
            if let Some(ref prof) = profile {
                for name in &prof.asmr_prefixes {
                    if name.to_ascii_lowercase().contains("breath") {
                        push_unique(dir.join(name));
                    }
                }
                for name in &prof.asmr_prefixes {
                    push_unique(dir.join(name));
                }
            }
            push_unique(dir.join("zonos_prefix_asmr_soft.npy"));
        }

        // Daily normal prefixes: rotate cleanly across available prefixes when multiple exist.
        let mut normal_names: Vec<String> = profile
            .as_ref()
            .map(|p| p.prefixes.clone())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec!["zonos_prefix.npy".into(), "zonos_prefix_2.npy".into()]);
        let existing_normal: Vec<String> = normal_names
            .iter()
            .filter(|n| dir.join(n).is_file())
            .cloned()
            .collect();
        if existing_normal.len() > 1 {
            let rot = rotation_idx % existing_normal.len();
            normal_names = existing_normal[rot..]
                .iter()
                .chain(&existing_normal[..rot])
                .cloned()
                .collect();
        }
        for name in normal_names {
            push_unique(dir.join(name));
        }
        push_unique(dir.join("zonos_prefix.npy"));
        push_unique(dir.join("zonos_prefix_2.npy"));
        push_unique(dir.join("zonos_speaker.npy"));
    }
    if !ref_audio_path.trim().is_empty() {
        candidates.push((PathBuf::from(ref_audio_path.trim()), None));
    }

    // Probe in priority order on every lookup so a newly published prefix
    // supersedes a previously cached embedding immediately.
    for (path, profile) in candidates {
        ensure!(!cancel.load(Ordering::Acquire), "tts cancelled");
        let Some(file) = VoiceFile::read(&path, opts, ref_audio_path) else { continue };
        let source = VoiceSource::File(file);
        // Steering profiles can change independently of the reference file,
        // including between speculative preparation and the first clause.
        let meta = VoiceAssetMeta { is_breath_prefix: is_breath_prefix_path(&path), profile };
        if let Some(hit) = cache.lock().as_ref().filter(|v| v.source == source) {
            return Ok((hit.assets.clone(), Some(Arc::clone(&hit.revision)), meta));
        }
        if let Some(assets) = read_voice_file(&path, rt, cancel) {
            ensure!(
                VoiceFile::read(&path, opts, ref_audio_path).is_some_and(|current| VoiceSource::File(current) == source),
                "voice changed during load"
            );
            let revision = Arc::new(());
            *cache.lock() = Some(CachedVoice {
                source,
                assets: assets.clone(),
                revision: Arc::clone(&revision),
            });
            return Ok((assets, Some(revision), meta));
        }
    }

    ensure!(!cancel.load(Ordering::Acquire), "tts cancelled");
    // ZERO silent fallback to stock voices.json: missing character voice assets MUST fail explicitly.
    bail!(
        "character voice assets missing (voice_dir={:?}, ref_audio={:?}); refusing silent fallback to stock voice bank",
        opts.voice_dir,
        ref_audio_path
    )
}

/// Typed request input keeping `make_synth_request` strictly <= 5 params.
pub struct SynthPlanRequest<'a> {
    pub text: &'a str,
    pub ref_audio_path: &'a str,
    pub opts: &'a TtsOptions,
    pub seed: Option<i64>,
}

fn make_synth_request(
    rt: &Zonos3Runtime,
    cache: &parking_lot::Mutex<Option<CachedVoice>>,
    plan_req: &SynthPlanRequest<'_>,
    planner: Option<&dyn TtsRequestPlanner>,
    cancel: &AtomicBool,
) -> Result<Zonos3SynthRequest> {
    rt.ensure_loaded_cancellable(cancel)?;
    if let Some(turn) = plan_req.opts.utterance {
        crate::engines::timing::mark(turn, "tts_loaded", "");
    }
    let (voice, voice_revision, meta) =
        resolve_voice_assets(rt, cache, cancel, plan_req.ref_audio_path, plan_req.opts)?;
    if let Some(p) = planner {
        return Ok(p.build_request(ZonosRequestPlanInput {
            text: plan_req.text,
            opts: plan_req.opts,
            seed: plan_req.seed,
            voice,
            voice_revision,
            meta: &meta,
        }));
    }
    Ok(Zonos3SynthRequest {
        text: plan_req.text.to_string(),
        language: if plan_req.opts.text_lang.trim().is_empty() {
            wife_i18n::global().her().lang().code().to_string()
        } else {
            plan_req.opts.text_lang.clone()
        },
        voice,
        voice_revision,
        seed: plan_req.seed.map(|s| s as u64),
        ..Default::default()
    })
}

/// Scan ellipsis restart positions via pure Unicode/ASCII char checks (zero regex, zero CJK literals)
/// and construct mid-utterance `control_spans` for cadence onset pitch.
pub fn ellipsis_onset_spans(text: &str, pitch_shift: f32, onset_frames: u8) -> Vec<Zonos3ControlSpan> {
    if pitch_shift.abs() < 1e-4 || onset_frames == 0 {
        return Vec::new();
    }
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut spans: Vec<Zonos3ControlSpan> = Vec::new();
    let mut i = 0usize;
    let scaled_pitch = (pitch_shift * 0.25).clamp(-1.0, 1.0);
    while i < n {
        let ell_end = if chars[i] == wife_core::text::ELLIPSIS {
            let mut e = i + 1;
            while e < n && chars[e] == wife_core::text::ELLIPSIS {
                e += 1;
            }
            Some(e)
        } else if i + 2 < n && chars[i] == '.' && chars[i + 1] == '.' && chars[i + 2] == '.' {
            let mut e = i + 3;
            while e < n && chars[e] == '.' {
                e += 1;
            }
            Some(e)
        } else {
            None
        };
        if let Some(mut start) = ell_end {
            while start < n && chars[start].is_whitespace() {
                start += 1;
            }
            if start < n {
                let end = (start + 6).min(n);
                if let Some(prev) = spans.last_mut() {
                    if prev.end_char > start {
                        prev.end_char = start;
                    }
                    if prev.start_char >= prev.end_char {
                        spans.pop();
                    }
                }
                spans.push(Zonos3ControlSpan {
                    start_char: start,
                    end_char: end,
                    controls: vec![("delivery.pitch".into(), scaled_pitch)],
                    frame_range: None,
                });
            }
            i = start.max(i + 1);
        } else {
            i += 1;
        }
    }
    spans
}

#[cfg(test)]
mod v59_payload_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn unchanged_reference_reloads_updated_profile_controls() -> Result<()> {
        let sandbox = wife_core::TestWorkspace::new("voice_profile_controls");
        let dir = sandbox.path().join("general");
        std::fs::create_dir_all(&dir)?;
        let header = "{'descr': '<i4', 'fortran_order': False, 'shape': (1, 10), }";
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend_from_slice(&118u16.to_le_bytes());
        bytes.extend_from_slice(format!("{header:<117}\n").as_bytes());
        bytes.extend_from_slice(&[0u8; 40]);
        std::fs::write(dir.join("zonos_prefix.npy"), bytes)?;
        let mut opts = TtsOptions::for_lang("ja", "general");
        opts.voice_dir = sandbox.path().to_string_lossy().into_owned();
        let rt = Zonos3Runtime::new(Default::default());
        let cache = parking_lot::Mutex::new(None);
        let cancel = AtomicBool::new(false);
        let read = |hold: f32| -> Result<_> {
            let profile = serde_json::json!({ "steer_hold": hold });
            std::fs::write(dir.join("zonos_profile.json"), profile.to_string())?;
            let (voice, revision, meta) = resolve_voice_assets(&rt, &cache, &cancel, "", &opts)?;
            assert_eq!(voice.reference_codes, Some((vec![0; 10], 1)));
            assert_eq!(meta.profile.unwrap().steer_hold, Some(hold));
            Ok(revision.unwrap())
        };
        let first = read(0.5)?;
        let second = read(0.75)?;
        assert!(Arc::ptr_eq(&first, &second));
        Ok(())
    }

    #[test]
    fn v59_p2_1_stationary_daily_payload_preserves_tier2_vocal_fields() {
        let mut opts = TtsOptions::for_lang("ja", "general");
        opts.motion = Some(json!({
            "carrier": "daily_no_body",
            "doll_carrier": false,
            "sleep_mode": false,
            "continuous": false,
            "from_xyz": null,
            "ear_pressure": null,
            "from": "beside",
            "to": "beside",
            "head": "beside",
            "from_lr": "right",
            "lr": "right",
            "from_sector": "flank",
            "sector": "flank",
            "from_hand": "none",
            "hand": "none",
            "hand_act": "none",
            "oral": "none",
            "contact": "none",
            "tone": "normal",
            "pursue": "stay",
            "actions": [],
            "mood": "warm",
            "pace": "slow",
            "whisper_tail": true,
            "sustained_emotions": { "happy": 0.6 },
            "text_normalization": false
        }));
        let payload = TTSClient::build_payload("hello", "ref.wav", &opts, Some(1));
        let pose = payload["static_pose"]
            .as_object()
            .expect("stationary daily turn emits static_pose");
        assert_eq!(pose.get("mood"), Some(&json!("warm")));
        assert_eq!(pose.get("pace"), Some(&json!("slow")));
        assert_eq!(pose.get("whisper_tail"), Some(&json!(true)));
        assert_eq!(pose.get("sustained_emotions"), Some(&json!({ "happy": 0.6 })));
        assert_eq!(pose.get("text_normalization"), Some(&json!(false)));
    }
}
