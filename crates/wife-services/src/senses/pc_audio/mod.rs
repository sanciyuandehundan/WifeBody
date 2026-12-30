//! Layer 2a (`senses/pc_audio`): Real WASAPI process loopback + CED-Mini gate +
//! VAD/energy-bounded speech segmentation + generation-versioned rolling semantic gist
//! via `TextCondenser`.
//!
//! Eliminates:
//! - Blind fixed 3-second audio slicing (uses real VAD/energy pause boundaries),
//! - 2,400-row movie/video transcript flooding,
//! - Out-of-order race overwrites (guarded by monotonic `generation: AtomicU64`),
//! - 300-char `fallback_truncate_computer_voice` scissor.
//!
//! Strictly Layer 2a: ZERO cross-sense imports, ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex as StdMutex};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use parking_lot::{Mutex, RwLock};
use wife_mind::policy::{EffectivePolicy, PolicyAuthority};
use wife_mind::slots::{AudioKind, SenseSlotId, SlotValue};

use crate::drivers::wasapi_endpoint::{HotSwapBackoff, HotSwapBackoffConfig};
use crate::drivers::wasapi_in::{
    aec_monotonic_us, audio_dbfs, global_aec_reference_ring, mix_and_resample_mono, AecRefSource,
    AecReferenceRing, AudioCaptureSource, LoopbackConfig, ProcessLoopbackCapture, VoiceInputGate,
};
use crate::drivers::win32_window::{foreground_window, ForegroundSnapshot};
use crate::models::traits::{
    AsrEngine, AudioTagger, CapabilityHealth, ServicesSpec, TextCondenser, VadEngine,
    ASR_SAMPLE_RATE,
};
use crate::senses::spatiotemporal::{SenseDomain, TextSemanticCheckpointInput};
use crate::senses::text_sanitize::{clamp_chars, clean_sensor_line};
use crate::senses::world_state::{LiveWorld, SensoryPulse};
use crate::senses::{SenseId, SenseSocket};

fn pc_audio_unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Optional custom loopback audio capture source factory (defaults to live WASAPI process loopback).
pub type LoopbackSourceFactory =
    Arc<dyn Fn(LoopbackConfig) -> Result<Box<dyn AudioCaptureSource>> + Send + Sync>;

/// Typed configuration for `PcAudioSense::with_config` (<= 5 nested sub-configs, zero positional bools).
pub struct PcAudioConfig {
    pub asr: Option<Arc<dyn AsrEngine>>,
    pub vad: Option<Arc<Mutex<dyn VadEngine>>>,
    pub policy: Option<Arc<PolicyAuthority>>,
    pub voice_in_gate: Option<Arc<RwLock<VoiceInputGate>>>,
    pub segmentation: LoopbackSegmentConfig,
    pub source_factory: Option<LoopbackSourceFactory>,
}

impl Default for PcAudioConfig {
    fn default() -> Self {
        Self {
            asr: None,
            vad: None,
            policy: None,
            voice_in_gate: None,
            segmentation: LoopbackSegmentConfig::default(),
            source_factory: None,
        }
    }
}

/// Energy/VAD-bounded loopback segmentation bounds (never blind fixed-interval slicing).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopbackSegmentConfig {
    pub min_secs: f32,
    pub max_secs: f32,
    pub pause_flush_secs: f32,
    pub min_dbfs: f32,
    pub vad_speech_threshold: f32,
}

impl Default for LoopbackSegmentConfig {
    fn default() -> Self {
        let flush = ServicesSpec::global().pc_audio.loopback_flush_secs as f32;
        Self {
            min_secs: 1.2,
            max_secs: flush.max(2.0).max(6.0),
            pause_flush_secs: 0.45,
            min_dbfs: -52.0,
            vad_speech_threshold: 0.35,
        }
    }
}

/// VAD + energy pause-bounded segmenter for continuous PC loopback audio.
/// Flushes on natural acoustic pauses after `min_secs` (or safety ceiling `max_secs`)
/// instead of blindly cutting sentences mid-word on a fixed timer.
#[derive(Debug)]
pub struct LoopbackSegmenter {
    cfg: LoopbackSegmentConfig,
    chunk_samples: usize,
    pending_vad: Vec<f32>,
    buffer: Vec<f32>,
    saw_active: bool,
    trailing_quiet_samples: usize,
}

impl LoopbackSegmenter {
    pub fn new(cfg: LoopbackSegmentConfig) -> Self {
        let chunk_samples = ServicesSpec::global()
            .mic_voice
            .vad_chunk_samples
            .max(256);
        Self {
            cfg,
            chunk_samples,
            pending_vad: Vec::with_capacity(chunk_samples * 2),
            buffer: Vec::with_capacity(ASR_SAMPLE_RATE * 6),
            saw_active: false,
            trailing_quiet_samples: 0,
        }
    }

    pub fn reset(&mut self) {
        self.pending_vad.clear();
        self.buffer.clear();
        self.saw_active = false;
        self.trailing_quiet_samples = 0;
    }

    /// Returns true while the segmenter is actively buffering above-threshold audio
    /// (prevents false silence ticks during continuous playback when `max_secs > flush_secs`).
    pub fn is_active(&self) -> bool {
        self.saw_active
    }

    /// Push mono 16 kHz float32 PCM samples; returns completed natural-boundary segments.
    pub fn push_samples(
        &mut self,
        samples_16k: &[f32],
        vad: Option<&Arc<Mutex<dyn VadEngine>>>,
    ) -> Vec<Vec<f32>> {
        let mut completed = Vec::new();
        if samples_16k.is_empty() {
            return completed;
        }
        let min_samples = (self.cfg.min_secs * ASR_SAMPLE_RATE as f32) as usize;
        let max_samples = (self.cfg.max_secs * ASR_SAMPLE_RATE as f32)
            .max(min_samples as f32 + self.chunk_samples as f32) as usize;
        let pause_samples = (self.cfg.pause_flush_secs * ASR_SAMPLE_RATE as f32) as usize;

        self.pending_vad.extend_from_slice(samples_16k);
        let chunk_sz = self.chunk_samples;
        let consumed = (self.pending_vad.len() / chunk_sz) * chunk_sz;
        for idx in (0..consumed).step_by(chunk_sz) {
            let frame = &self.pending_vad[idx..idx + chunk_sz];
            let frame_db = audio_dbfs(frame);
            let vad_prob = vad
                .and_then(|v| v.lock().speech_probability(frame).ok())
                .unwrap_or(0.0);
            let active = frame_db >= self.cfg.min_dbfs || vad_prob >= self.cfg.vad_speech_threshold;
            if active {
                self.saw_active = true;
                self.trailing_quiet_samples = 0;
                self.buffer.extend_from_slice(frame);
            } else if self.saw_active {
                self.trailing_quiet_samples += chunk_sz;
                self.buffer.extend_from_slice(frame);
            }

            let pause_reached = self.saw_active
                && self.buffer.len() >= min_samples
                && self.trailing_quiet_samples >= pause_samples;
            let cap_reached = self.saw_active && self.buffer.len() >= max_samples;
            if pause_reached || cap_reached {
                let seg = std::mem::take(&mut self.buffer);
                self.saw_active = false;
                self.trailing_quiet_samples = 0;
                if let Some(v) = vad {
                    v.lock().reset_state();
                }
                completed.push(seg);
            }
        }
        self.pending_vad.drain(..consumed);
        completed
    }
}

#[derive(Debug, Default)]
struct RollingGistState {
    gist: String,
    pending_lines: VecDeque<String>,
    last_kind: Option<AudioKind>,
    last_condensed_at: f64,
}

struct PcAudioCore {
    world: Arc<LiveWorld>,
    condenser: Option<Arc<dyn TextCondenser>>,
    tagger: Option<Arc<dyn AudioTagger>>,
    asr: Option<Arc<dyn AsrEngine>>,
    vad: Option<Arc<Mutex<dyn VadEngine>>>,
    policy: Option<Arc<PolicyAuthority>>,
    voice_in_gate: Option<Arc<RwLock<VoiceInputGate>>>,
    segmentation: LoopbackSegmentConfig,
    source_factory: Option<LoopbackSourceFactory>,
    aec_ring: RwLock<Arc<AecReferenceRing>>,
    generation: AtomicU64,
    state: Mutex<RollingGistState>,
    running: AtomicBool,
    cancel: Arc<AtomicBool>,
    health: RwLock<CapabilityHealth>,
}

impl PcAudioCore {
    fn mark_health(&self, status: CapabilityHealth) {
        *self.health.write() = status.clone();
        self.world.set_health("sense.pc_audio", status);
    }

    fn reset_stream(&self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        let mut st = self.state.lock();
        st.gist.clear();
        st.pending_lines.clear();
        st.last_kind = None;
        self.world.clear_sense_slot(SenseSlotId::PcAudio);
        self.world.clear_sense_slot(SenseSlotId::PcAudioTrend);
    }

    fn observe_loopback_pcm(&self, samples_16k: &[f32], at: f64) -> Result<AudioKind> {
        let Some(ref tagger) = self.tagger else {
            let reason = "pc_audio AudioTagger unavailable";
            self.mark_health(CapabilityHealth::unavailable(reason));
            bail!("{reason}");
        };
        let min_prob = ServicesSpec::global().pc_audio.ced_gate_min_prob;
        let tags = tagger.tag_pcm16k(samples_16k)?;
        let mut kind = AudioKind::Silence;
        for (label, prob) in &tags {
            if *prob < min_prob {
                continue;
            }
            let low = label.to_ascii_lowercase();
            if low.contains("speech") || low.contains("voice") {
                kind = AudioKind::Speech;
            } else if low.contains("music") {
                if kind == AudioKind::Silence {
                    kind = AudioKind::Music;
                }
            } else if low.contains("rain") || low.contains("wind") || low.contains("thunder") {
                kind = AudioKind::Ambient;
            } else if kind == AudioKind::Silence {
                kind = AudioKind::Sfx;
            }
        }
        let _ = at;
        Ok(kind)
    }

    fn ingest_transcript_line(
        &self,
        raw_line: &str,
        kind: AudioKind,
        at: f64,
        cancel: &AtomicBool,
    ) -> Result<Option<String>> {
        let Some(clean) = clean_sensor_line(raw_line) else {
            return Ok(None);
        };
        let Some(ref condenser) = self.condenser else {
            let reason =
                "pc_audio TextCondenser unavailable; refusing raw transcript scissor fallback";
            self.mark_health(CapabilityHealth::unavailable(reason));
            bail!("{reason}");
        };

        let spec = &ServicesSpec::global().pc_audio;
        let gen = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        let (prev_gist, batch): (String, Vec<String>) = {
            let mut st = self.state.lock();
            st.pending_lines.push_back(clean);
            while st.pending_lines.len() > spec.gist_max_lines.max(1) {
                st.pending_lines.pop_front();
            }
            st.last_kind = Some(kind);
            (st.gist.clone(), st.pending_lines.iter().cloned().collect())
        };

        let condensed = condenser.condense(&prev_gist, &batch, spec.gist_char_budget, cancel)?;
        let Some(clean_gist) = clean_sensor_line(&condensed) else {
            return Ok(None);
        };
        let bounded = clamp_chars(&clean_gist, spec.gist_char_budget);

        if self.generation.load(Ordering::Acquire) != gen {
            return Ok(None);
        }
        if self
            .policy
            .as_ref()
            .is_some_and(|p| !p.snapshot().preferences.ambient_audio_enabled)
        {
            return Ok(None);
        }
        {
            let mut st = self.state.lock();
            st.gist = bounded.clone();
            st.pending_lines.clear();
            st.last_condensed_at = at;
        }

        self.mark_health(CapabilityHealth::Active);
        self.world.set_sense_value(
            SenseSlotId::PcAudio,
            SlotValue::PcAudio {
                kind,
                content: bounded.clone(),
            },
            at,
        );
        self.world.emit_pulse(SensoryPulse::PcAudioGist {
            generation: gen,
            gist: bounded.clone(),
            kind,
            at,
        });
        if let Ok(Some(sem_obs)) =
            self.world
                .spatiotemporal()
                .evaluate_text_semantic_checkpoint(&TextSemanticCheckpointInput {
                    domain: SenseDomain::PcAudio,
                    current_summary: &bounded,
                    condenser: condenser.as_ref(),
                    cancel,
                    at,
                })
        {
            self.world.emit_spatiotemporal_observations(vec![sem_obs]);
        }
        Ok(Some(bounded))
    }

    fn process_segment(&self, segment: &[f32], at: f64) {
        let kind = if self.tagger.is_some() {
            match self.observe_loopback_pcm(segment, at) {
                Ok(k) => k,
                Err(e) => {
                    tracing::debug!("pc_audio CED tagging failed: {e}");
                    AudioKind::Speech
                }
            }
        } else {
            AudioKind::Speech
        };

        if matches!(kind, AudioKind::Silence) {
            let st_events = self.world.spatiotemporal().note_pc_audio_silence(at);
            if !st_events.is_empty() {
                self.world.emit_spatiotemporal_observations(st_events);
            }
            return;
        }

        if let Some(ref asr) = self.asr {
            if matches!(kind, AudioKind::Speech | AudioKind::Sfx) {
                match asr.transcribe_pcm16k(segment) {
                    Ok(line) if !line.trim().is_empty() => {
                        if let Err(e) =
                            self.ingest_transcript_line(&line, kind, at, &self.cancel)
                        {
                            tracing::debug!("pc_audio condense skipped: {e}");
                        }
                    }
                    Ok(_) => {}
                    Err(e) => {
                        tracing::debug!("pc_audio ASR failed: {e}");
                    }
                }
            }
        }
    }

    fn loopback_allowed(&self) -> (bool, Option<LoopbackConfig>) {
        let effective = self.policy.as_ref().map(|p| p.snapshot());
        if effective
            .as_ref()
            .is_some_and(|e| !e.hardware.system_audio_enabled)
        {
            return (false, None);
        }
        let policy = effective
            .as_ref()
            .map(|p| p.preferences.clone())
            .unwrap_or_default();
        let fg = foreground_window();
        let gate_guard = self.voice_in_gate.as_ref().map(|g| g.read());
        loopback_decision_for_window(
            &policy,
            gate_guard.as_deref(),
            &fg,
            std::process::id(),
        )
    }
}

/// Pure privacy and focus gate for PC loopback capture against a foreground window snapshot.
/// Enforces `blocked_processes`, `is_private_process`, and `VoiceInputGate` even when
/// `system_audio_focus_only == false`.
pub fn loopback_decision_for_window(
    policy: &wife_mind::policy::PreferencePolicy,
    voice_in_gate: Option<&VoiceInputGate>,
    fg: &ForegroundSnapshot,
    self_pid: u32,
) -> (bool, Option<LoopbackConfig>) {
    if !policy.ambient_audio_enabled {
        return (false, None);
    }
    if policy.is_process_blocked(&fg.process)
        || policy.is_process_blocked(&fg.title)
        || wife_core::privacy::is_private_process(&fg.process)
    {
        return (false, None);
    }
    if let Some(gate) = voice_in_gate {
        if !gate.allows_system_audio_process(policy, &fg.process) {
            return (false, None);
        }
    }
    if policy.system_audio_focus_only {
        if fg.pid == 0 || fg.pid == self_pid {
            return (false, None);
        }
        return (true, Some(LoopbackConfig::focus_pid(fg.pid)));
    }
    (true, Some(LoopbackConfig::exclude_pid(self_pid)))
}

fn should_emit_loopback_silence(
    segmenter_active: bool,
    now_s: f64,
    last_active_at: f64,
    last_silence_at: f64,
    flush_secs: f64,
) -> bool {
    !segmenter_active
        && (now_s - last_active_at) >= flush_secs
        && (now_s - last_silence_at) >= 1.0
}

fn open_default_loopback(
    cfg: LoopbackConfig,
    cancel: Arc<AtomicBool>,
) -> Result<Box<dyn AudioCaptureSource>> {
    let cap = ProcessLoopbackCapture::open_with_cancel(cfg, Some(cancel))?;
    Ok(Box::new(cap))
}

fn sleep_interruptible(running: &AtomicBool, wake: &(StdMutex<()>, Condvar), dur: Duration) {
    if !running.load(Ordering::Acquire) || dur.is_zero() {
        return;
    }
    if let Ok(g) = wake.0.lock() {
        let _ = wake
            .1
            .wait_timeout_while(g, dur, |_| running.load(Ordering::Acquire));
    }
}

struct LoopbackSegmentJob {
    pcm_16k: Vec<f32>,
    at: f64,
}

#[derive(Default)]
struct LatestSegmentState {
    pending: Option<LoopbackSegmentJob>,
    shutdown: bool,
}

/// Capacity-1 latest-wins queue decoupling WASAPI loopback capture from CED + ASR + TextCondenser
/// so loopback audio reads NEVER stall even if ASR or condensation takes longer than one frame.
struct LatestSegmentQueue {
    state: StdMutex<LatestSegmentState>,
    wake: Condvar,
}

impl LatestSegmentQueue {
    fn new() -> Self {
        Self {
            state: StdMutex::new(LatestSegmentState::default()),
            wake: Condvar::new(),
        }
    }

    fn reset(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.shutdown = false;
            st.pending = None;
        }
    }

    fn submit(&self, job: LoopbackSegmentJob) {
        if let Ok(mut st) = self.state.lock() {
            if st.shutdown {
                return;
            }
            st.pending = Some(job);
            self.wake.notify_one();
        }
    }

    fn recv(&self, running: &AtomicBool) -> Option<LoopbackSegmentJob> {
        let mut st = self.state.lock().ok()?;
        loop {
            if st.shutdown || !running.load(Ordering::Acquire) {
                return None;
            }
            if let Some(job) = st.pending.take() {
                return Some(job);
            }
            st = self.wake.wait(st).ok()?;
        }
    }

    fn shutdown(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.shutdown = true;
            st.pending = None;
            self.wake.notify_all();
        }
    }
}

/// Generation-versioned rolling semantic gist engine for continuous PC audio (movies, streams, music).
pub struct PcAudioSense {
    core: Arc<PcAudioCore>,
    wake: Arc<(StdMutex<()>, Condvar)>,
    segment_queue: Arc<LatestSegmentQueue>,
    worker: Mutex<Option<JoinHandle<()>>>,
    asr_worker: Mutex<Option<JoinHandle<()>>>,
}

impl PcAudioSense {
    pub fn new(
        world: Arc<LiveWorld>,
        condenser: Option<Arc<dyn TextCondenser>>,
        tagger: Option<Arc<dyn AudioTagger>>,
    ) -> Self {
        Self::with_config(world, condenser, tagger, PcAudioConfig::default())
    }

    /// Construct `PcAudioSense` with ASR, VAD, privacy policy, and loopback segmentation config.
    pub fn with_config(
        world: Arc<LiveWorld>,
        condenser: Option<Arc<dyn TextCondenser>>,
        tagger: Option<Arc<dyn AudioTagger>>,
        config: PcAudioConfig,
    ) -> Self {
        let health = if condenser.is_some() {
            CapabilityHealth::Active
        } else {
            CapabilityHealth::unavailable("pc_audio TextCondenser unavailable")
        };
        world.set_health("sense.pc_audio", health.clone());
        let core = Arc::new(PcAudioCore {
            world,
            condenser,
            tagger,
            asr: config.asr,
            vad: config.vad,
            policy: config.policy,
            voice_in_gate: config.voice_in_gate,
            segmentation: config.segmentation,
            source_factory: config.source_factory,
            aec_ring: RwLock::new(Arc::clone(global_aec_reference_ring())),
            generation: AtomicU64::new(0),
            state: Mutex::new(RollingGistState::default()),
            running: AtomicBool::new(false),
            cancel: Arc::new(AtomicBool::new(false)),
            health: RwLock::new(health),
        });
        Self {
            core,
            wake: Arc::new((StdMutex::new(()), Condvar::new())),
            segment_queue: Arc::new(LatestSegmentQueue::new()),
            worker: Mutex::new(None),
            asr_worker: Mutex::new(None),
        }
    }

    /// Overrides the AEC reference ring fed by loopback audio (defaults to `global_aec_reference_ring()`).
    pub fn with_aec_ring(self, ring: Arc<AecReferenceRing>) -> Self {
        *self.core.aec_ring.write() = ring;
        self
    }

    pub fn generation(&self) -> u64 {
        self.core.generation.load(Ordering::Acquire)
    }

    /// Reset rolling context (e.g., when switching media/window or character).
    pub fn reset_stream(&self) {
        self.core.reset_stream();
    }

    /// Active revocation handler invoked whenever `PolicyAuthority` publishes a new policy.
    /// Wakes the capture worker on every policy change and immediately clears `PcAudio` state
    /// whenever loopback capture is disallowed by policy or foreground privacy gates.
    pub fn on_policy_update(&self, eff: &EffectivePolicy) {
        let revoked = !eff.hardware.system_audio_enabled
            || !eff.preferences.ambient_audio_enabled
            || !self.core.loopback_allowed().0;
        if revoked {
            self.reset_stream();
            self.core
                .aec_ring
                .read()
                .clear_source(AecRefSource::SystemLoopback);
            self.core.world.clear_sense_slot(SenseSlotId::PcAudio);
            self.core.world.clear_sense_slot(SenseSlotId::PcAudioTrend);
            self.core
                .world
                .spatiotemporal()
                .clear_domain(SenseDomain::PcAudio);
        }
        self.wake.1.notify_all();
    }

    /// Gate raw 16 kHz loopback PCM via `AudioTagger` (CED-Mini) to classify loopback audio
    /// into `AudioKind` (owns ONLY `SenseSlotId::PcAudio`, never `SenseSlotId::AmbientSound`).
    pub fn observe_loopback_pcm(&self, samples_16k: &[f32], at: f64) -> Result<AudioKind> {
        self.core.observe_loopback_pcm(samples_16k, at)
    }

    /// Ingest a newly transcribed PC audio line and maintain a bounded generation-versioned
    /// rolling semantic gist via `TextCondenser` (never flooding `LiveWorld` or truncating blindly).
    pub fn ingest_transcript_line(
        &self,
        raw_line: &str,
        kind: AudioKind,
        at: f64,
        cancel: &AtomicBool,
    ) -> Result<Option<String>> {
        self.core.ingest_transcript_line(raw_line, kind, at, cancel)
    }

    pub fn current_gist(&self) -> String {
        self.core.state.lock().gist.clone()
    }

    /// Heartbeat invoked when loopback capture yields silence (`Ok(None)` or zero-energy frames).
    pub fn observe_idle_silence(&self, at: f64) {
        let st_events = self.core.world.spatiotemporal().note_pc_audio_silence(at);
        if !st_events.is_empty() {
            self.core.world.emit_spatiotemporal_observations(st_events);
        }
    }
}

impl SenseSocket for PcAudioSense {
    fn id(&self) -> SenseId {
        SenseId::PcAudio
    }

    fn name(&self) -> &'static str {
        "sense.pc_audio"
    }

    fn health(&self) -> CapabilityHealth {
        self.core.health.read().clone()
    }

    fn start(&self) -> Result<()> {
        if self.core.condenser.is_none() {
            let reason = "pc_audio cannot start without TextCondenser";
            self.core
                .mark_health(CapabilityHealth::unavailable(reason));
            bail!("{reason}");
        }
        let mut guard = self.worker.lock();
        if guard.is_some() && self.core.running.load(Ordering::Acquire) {
            return Ok(());
        }
        self.core.cancel.store(false, Ordering::Release);
        self.core.running.store(true, Ordering::Release);
        self.segment_queue.reset();
        self.core.mark_health(CapabilityHealth::Active);

        let asr_core = Arc::clone(&self.core);
        let asr_queue = Arc::clone(&self.segment_queue);
        let asr_handle = std::thread::Builder::new()
            .name("pc-audio-asr".into())
            .spawn(move || {
                while let Some(job) = asr_queue.recv(&asr_core.running) {
                    if !asr_core.running.load(Ordering::Acquire) {
                        break;
                    }
                    asr_core.process_segment(&job.pcm_16k, job.at);
                }
            })?;
        *self.asr_worker.lock() = Some(asr_handle);

        let core = Arc::clone(&self.core);
        let wake = Arc::clone(&self.wake);
        let seg_queue = Arc::clone(&self.segment_queue);
        let handle = std::thread::Builder::new()
            .name("pc-audio-loopback".into())
            .spawn(move || {
                let mut segmenter = LoopbackSegmenter::new(core.segmentation);
                let mut capture: Option<(LoopbackConfig, Box<dyn AudioCaptureSource>)> = None;
                let mut pcm_f32 = Vec::with_capacity(2048);
                let mut last_audio_segment_at = pc_audio_unix_now();
                let mut last_silence_tick_at = 0.0f64;
                let flush_secs = ServicesSpec::global().pc_audio.loopback_flush_secs.max(1.0);
                let mut backoff = HotSwapBackoff::new(HotSwapBackoffConfig {
                    initial_ms: 50,
                    max_ms: 1_200,
                    max_attempts: u32::MAX,
                });

                while core.running.load(Ordering::Acquire) {
                    let (allowed, desired_cfg) = core.loopback_allowed();
                    let Some(cfg) = desired_cfg.filter(|_| allowed) else {
                        if capture.is_some() {
                            if let Some((_, mut c)) = capture.take() {
                                c.stop();
                            }
                            core.aec_ring.read().clear_source(AecRefSource::SystemLoopback);
                            segmenter.reset();
                            core.reset_stream();
                            backoff.reset();
                        }
                        sleep_interruptible(&core.running, &wake, Duration::from_millis(120));
                        continue;
                    };

                    let need_reopen = capture
                        .as_ref()
                        .is_none_or(|(active_cfg, _)| active_cfg.mode != cfg.mode);
                    if need_reopen {
                        if let Some((_, mut old)) = capture.take() {
                            old.stop();
                        }
                        core.aec_ring.read().clear_source(AecRefSource::SystemLoopback);
                        segmenter.reset();
                        let open_res = match core.source_factory {
                            Some(ref factory) => factory(cfg),
                            None => open_default_loopback(cfg, Arc::clone(&core.cancel)),
                        };
                        match open_res {
                            Ok(src) => {
                                core.mark_health(CapabilityHealth::Active);
                                backoff.reset();
                                capture = Some((cfg, src));
                            }
                            Err(e) => {
                                core.mark_health(CapabilityHealth::unavailable(format!(
                                    "pc_audio loopback unavailable: {e}"
                                )));
                                let delay = backoff
                                    .next_delay()
                                    .unwrap_or_else(|| Duration::from_millis(500));
                                sleep_interruptible(&core.running, &wake, delay);
                                continue;
                            }
                        }
                    }

                    let read_res = capture.as_mut().unwrap().1.read_frame();
                    match read_res {
                        Ok(Some(raw)) if !raw.is_empty() => {
                            backoff.reset();
                            let (ch, sr) = {
                                let src = &capture.as_ref().unwrap().1;
                                (src.channels(), src.sample_rate())
                            };
                            let mono =
                                mix_and_resample_mono(&raw, ch, sr, ASR_SAMPLE_RATE as u32);
                            pcm_f32.clear();
                            pcm_f32.extend(mono.into_iter().map(|s| s as f32 / 32768.0));
                            core.aec_ring.read().push_f32(
                                AecRefSource::SystemLoopback,
                                &pcm_f32,
                                aec_monotonic_us(),
                            );
                            let segments = segmenter.push_samples(&pcm_f32, core.vad.as_ref());
                            let now_s = pc_audio_unix_now();
                            if !segments.is_empty() {
                                last_audio_segment_at = now_s;
                                for seg in segments {
                                    if !core.running.load(Ordering::Acquire) {
                                        break;
                                    }
                                    seg_queue.submit(LoopbackSegmentJob {
                                        pcm_16k: seg,
                                        at: now_s,
                                    });
                                }
                            } else if segmenter.is_active() {
                                // Continuous playback is being buffered (< max_secs); keep active clock fresh.
                                last_audio_segment_at = now_s;
                            } else if should_emit_loopback_silence(
                                segmenter.is_active(),
                                now_s,
                                last_audio_segment_at,
                                last_silence_tick_at,
                                flush_secs,
                            ) {
                                last_silence_tick_at = now_s;
                                let st_events =
                                    core.world.spatiotemporal().note_pc_audio_silence(now_s);
                                if !st_events.is_empty() {
                                    core.world.emit_spatiotemporal_observations(st_events);
                                }
                            }
                        }
                        Ok(_) => {
                            let now_s = pc_audio_unix_now();
                            if should_emit_loopback_silence(
                                false,
                                now_s,
                                last_audio_segment_at,
                                last_silence_tick_at,
                                flush_secs,
                            ) {
                                // No loopback packets arrived for >= flush_secs: clear any partial
                                // pre-pause buffer so silence transitions cleanly.
                                segmenter.reset();
                                last_silence_tick_at = now_s;
                                let st_events =
                                    core.world.spatiotemporal().note_pc_audio_silence(now_s);
                                if !st_events.is_empty() {
                                    core.world.emit_spatiotemporal_observations(st_events);
                                }
                            }
                            sleep_interruptible(&core.running, &wake, Duration::from_millis(20));
                        }
                        Err(e) => {
                            tracing::debug!("pc_audio loopback read ended: {e}");
                            if let Some((_, mut old)) = capture.take() {
                                old.stop();
                            }
                            core.aec_ring.read().clear_source(AecRefSource::SystemLoopback);
                            segmenter.reset();
                            let delay = backoff
                                .next_delay()
                                .unwrap_or_else(|| Duration::from_millis(250));
                            sleep_interruptible(&core.running, &wake, delay);
                        }
                    }
                }

                if let Some((_, mut c)) = capture.take() {
                    c.stop();
                }
                core.aec_ring.read().clear_source(AecRefSource::SystemLoopback);
            })?;
        *guard = Some(handle);
        Ok(())
    }

    fn stop(&self) {
        self.core.cancel.store(true, Ordering::Release);
        self.core.running.store(false, Ordering::Release);
        self.wake.1.notify_all();
        self.segment_queue.shutdown();
        if let Some(h) = self.worker.lock().take() {
            let _ = h.join();
        }
        if let Some(h) = self.asr_worker.lock().take() {
            let _ = h.join();
        }
        self.core.reset_stream();
        self.core.world.spatiotemporal().clear_domain(SenseDomain::PcAudio);
        self.core.mark_health(CapabilityHealth::DisabledByUser);
    }
}

impl Drop for PcAudioSense {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drivers::wasapi_in::MockAudioSource;
    use std::f32::consts::PI;

    struct FakeCondenser;
    impl TextCondenser for FakeCondenser {
        fn condense(
            &self,
            existing_gist: &str,
            new_lines: &[String],
            char_budget: usize,
            _cancel: &AtomicBool,
        ) -> Result<String> {
            let joined = new_lines.join(" | ");
            let out = if existing_gist.is_empty() {
                joined
            } else {
                format!("{existing_gist}; {joined}")
            };
            Ok(out.chars().take(char_budget).collect())
        }
    }

    struct FakeLoopbackTagger;
    impl AudioTagger for FakeLoopbackTagger {
        fn tag_pcm16k(&self, _samples: &[f32]) -> Result<Vec<(String, f32)>> {
            Ok(vec![("Speech".into(), 0.90), ("Music".into(), 0.50)])
        }
    }

    struct FakeLoopbackAsr;
    impl AsrEngine for FakeLoopbackAsr {
        fn transcribe_pcm16k(&self, _samples: &[f32]) -> Result<String> {
            Ok("detective explains the hidden key".into())
        }
    }

    #[test]
    fn loopback_segmenter_uses_natural_pause_boundaries() {
        let cfg = LoopbackSegmentConfig {
            min_secs: 0.5,
            max_secs: 4.0,
            pause_flush_secs: 0.2,
            min_dbfs: -45.0,
            vad_speech_threshold: 0.35,
        };
        let mut seg = LoopbackSegmenter::new(cfg);

        // Pure silence produces zero segments.
        let silence = vec![0.0f32; 16_000];
        assert!(seg.push_samples(&silence, None).is_empty());

        // 0.6s active speech + 0.25s pause produces 1 cleanly bounded segment (~0.85s, NOT fixed 3s).
        let active: Vec<f32> = (0..9_600)
            .map(|i| 0.25 * (2.0 * PI * 320.0 * i as f32 / 16_000.0).sin())
            .collect();
        assert!(seg.push_samples(&active, None).is_empty());
        let pause = vec![0.0f32; 4_608];
        let done = seg.push_samples(&pause, None);
        assert_eq!(done.len(), 1);
        assert!(done[0].len() >= 9_600 && done[0].len() < 16_000 * 2);
    }

    #[test]
    fn pc_audio_worker_captures_tags_transcribes_and_condenses_gist() {
        let world = Arc::new(LiveWorld::new());
        let policy = Arc::new(PolicyAuthority::new(
            wife_mind::policy::HardwareMasterPolicy {
                system_audio_enabled: true,
                system_audio_focus_only: false,
                ..Default::default()
            },
            Default::default(),
        ));

        let active_i16: Vec<i16> = (0..10_240)
            .map(|i| (6000.0 * (2.0 * PI * 300.0 * i as f32 / 16_000.0).sin()) as i16)
            .collect();
        let pause_i16 = vec![0i16; 5_120];
        let delivered = Arc::new(AtomicBool::new(false));
        let delivered_c = Arc::clone(&delivered);

        let sense = PcAudioSense::with_config(
            Arc::clone(&world),
            Some(Arc::new(FakeCondenser)),
            Some(Arc::new(FakeLoopbackTagger)),
            PcAudioConfig {
                asr: Some(Arc::new(FakeLoopbackAsr)),
                vad: None,
                policy: Some(policy),
                voice_in_gate: None,
                segmentation: LoopbackSegmentConfig {
                    min_secs: 0.5,
                    max_secs: 4.0,
                    pause_flush_secs: 0.2,
                    min_dbfs: -45.0,
                    vad_speech_threshold: 0.35,
                },
                source_factory: Some(Arc::new(move |_cfg| {
                    let mut mock = MockAudioSource::new(16_000, 1, "MockLoopback");
                    if !delivered_c.swap(true, Ordering::AcqRel) {
                        mock.push_frame(active_i16.clone());
                        mock.push_frame(pause_i16.clone());
                    }
                    Ok(Box::new(mock))
                })),
            },
        );

        sense.start().expect("pc_audio worker starts");
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while std::time::Instant::now() < deadline {
            let now = pc_audio_unix_now();
            if world.get_sense_value(SenseSlotId::PcAudio, now).is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        let now = pc_audio_unix_now();
        match world.get_sense_value(SenseSlotId::PcAudio, now) {
            Some(SlotValue::PcAudio { kind, content }) => {
                assert_eq!(kind, AudioKind::Speech);
                assert!(content.contains("detective"));
            }
            other => panic!("expected SlotValue::PcAudio, got {other:?}"),
        }
        assert!(world.get_sense_value(SenseSlotId::AmbientSound, now).is_none());
        sense.stop();
        assert_eq!(sense.health(), CapabilityHealth::DisabledByUser);
    }

    #[test]
    fn pc_audio_latest_segment_queue_overwrites_stale_pending_segments() {
        let q = LatestSegmentQueue::new();
        let running = AtomicBool::new(true);
        q.submit(LoopbackSegmentJob {
            pcm_16k: vec![0.1; 160],
            at: 1.0,
        });
        q.submit(LoopbackSegmentJob {
            pcm_16k: vec![0.2; 320],
            at: 2.0,
        });
        let got = q.recv(&running).expect("latest segment");
        assert_eq!(got.pcm_16k.len(), 320);
        assert_eq!(got.at, 2.0);
        q.shutdown();
        assert!(q.recv(&running).is_none());
    }

    #[test]
    fn pc_audio_feeds_aec_reference_ring_and_recovers_from_hotswap_disconnect() {
        use crate::drivers::wasapi_endpoint::AUDCLNT_E_DEVICE_INVALIDATED;
        use crate::drivers::wasapi_in::WasapiCaptureError;
        use std::sync::atomic::AtomicUsize;

        struct DisconnectOnceSource {
            frames: VecDeque<Vec<i16>>,
            fail_first: bool,
        }
        impl AudioCaptureSource for DisconnectOnceSource {
            fn sample_rate(&self) -> u32 {
                16_000
            }
            fn channels(&self) -> u16 {
                1
            }
            fn device_name(&self) -> &str {
                "DisconnectOnceLoopback"
            }
            fn read_frame(&mut self) -> Result<Option<Vec<i16>>> {
                if self.fail_first {
                    self.fail_first = false;
                    return Err(WasapiCaptureError {
                        op: "IAudioCaptureClient::GetNextPacketSize",
                        hr: AUDCLNT_E_DEVICE_INVALIDATED,
                    }
                    .into());
                }
                Ok(self.frames.pop_front())
            }
        }

        let world = Arc::new(LiveWorld::new());
        let policy = Arc::new(PolicyAuthority::new(
            wife_mind::policy::HardwareMasterPolicy {
                system_audio_enabled: true,
                system_audio_focus_only: false,
                ..Default::default()
            },
            Default::default(),
        ));
        let ring = Arc::new(AecReferenceRing::new());
        let opens = Arc::new(AtomicUsize::new(0));
        let opens_c = Arc::clone(&opens);

        let sense = PcAudioSense::with_config(
            Arc::clone(&world),
            Some(Arc::new(FakeCondenser)),
            None,
            PcAudioConfig {
                asr: None,
                vad: None,
                policy: Some(policy),
                voice_in_gate: None,
                segmentation: LoopbackSegmentConfig::default(),
                source_factory: Some(Arc::new(move |_cfg| {
                    let n = opens_c.fetch_add(1, Ordering::AcqRel);
                    let mut frames = VecDeque::new();
                    if n >= 1 {
                        frames.push_back(vec![8192i16; 640]);
                    }
                    Ok(Box::new(DisconnectOnceSource {
                        frames,
                        fail_first: n == 0,
                    }))
                })),
            },
        )
        .with_aec_ring(Arc::clone(&ring));

        sense.start().expect("pc_audio starts");
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while std::time::Instant::now() < deadline {
            if ring.buffered_samples(AecRefSource::SystemLoopback) >= 640 {
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(
            opens.load(Ordering::Acquire) >= 2,
            "expected hot-swap reopen after AUDCLNT_E_DEVICE_INVALIDATED"
        );
        let mut aligned = vec![0.0f32; 640];
        let status = ring.read_aligned(&mut aligned, aec_monotonic_us());
        assert!(status.has_reference);
        assert!((aligned[0] - 0.25).abs() < 0.01);
        sense.stop();
        assert_eq!(ring.buffered_samples(AecRefSource::SystemLoopback), 0);
    }

    #[test]
    fn pc_audio_idle_silence_heartbeat_triggers_prolonged_silence_without_loop() {
        use crate::senses::spatiotemporal::SpatiotemporalKind;

        let world = Arc::new(LiveWorld::new());
        let sense = PcAudioSense::new(Arc::clone(&world), Some(Arc::new(FakeCondenser)), None);
        world.set_sense_value(
            SenseSlotId::PcAudio,
            SlotValue::PcAudio {
                kind: AudioKind::Music,
                content: "acoustic track".into(),
            },
            100.0,
        );

        // Idle silence heartbeat after pausing playback transitions to silence (no false PcAudioLoop).
        sense.observe_idle_silence(200.0);
        let at_45m = world.spatiotemporal().active_observations(2800.0);
        assert!(at_45m
            .iter()
            .all(|o| o.kind != SpatiotemporalKind::PcAudioLoop));

        // 60+ minutes of idle silence triggers PcAudioProlongedSilence cleanly.
        sense.observe_idle_silence(3900.0);
        let at_65m = world.spatiotemporal().active_observations(3900.0);
        assert!(at_65m
            .iter()
            .any(|o| o.kind == SpatiotemporalKind::PcAudioProlongedSilence));
    }

    #[test]
    fn pc_audio_continuous_playback_between_flush_and_max_secs_never_triggers_false_silence() {
        let cfg = LoopbackSegmentConfig::default();
        assert!(cfg.max_secs >= 6.0);
        let flush_secs = ServicesSpec::global().pc_audio.loopback_flush_secs.max(1.0);
        let mut seg = LoopbackSegmenter::new(cfg);

        // Push 5.0s of continuous active audio (> flush_secs=4.0s, < max_secs=6.0s).
        let five_secs_active = vec![0.25f32; ASR_SAMPLE_RATE * 5];
        let out_mid = seg.push_samples(&five_secs_active, None);
        assert!(out_mid.is_empty(), "continuous 5s playback must still be buffering");
        assert!(seg.is_active(), "segmenter must report active while buffering continuous audio");
        assert!(
            !should_emit_loopback_silence(seg.is_active(), 105.0, 100.0, 0.0, flush_secs),
            "continuous playback must NEVER emit silence tick at t=flush_secs while segmenter is active"
        );

        // Push 1.0s of silence -> natural pause (> 0.45s) flushes the 5s segment and resets to inactive.
        let pause_silence = vec![0.0f32; ASR_SAMPLE_RATE];
        let out_flush = seg.push_samples(&pause_silence, None);
        assert_eq!(out_flush.len(), 1);
        assert!(!seg.is_active());

        // Once genuinely silent past flush_secs, silence tick is permitted.
        assert!(should_emit_loopback_silence(
            seg.is_active(),
            111.0,
            106.0,
            0.0,
            flush_secs,
        ));
    }

    #[test]
    fn pc_audio_on_policy_update_revokes_stream_and_clears_slot() {
        let world = Arc::new(LiveWorld::new());
        let auth = Arc::new(PolicyAuthority::default());
        let sense = PcAudioSense::with_config(
            Arc::clone(&world),
            Some(Arc::new(FakeCondenser)),
            None,
            PcAudioConfig {
                policy: Some(Arc::clone(&auth)),
                ..Default::default()
            },
        );
        let cancel = AtomicBool::new(false);
        let gist = sense
            .ingest_transcript_line("hello stream", AudioKind::Speech, 100.0, &cancel)
            .unwrap();
        assert!(gist.is_some());
        assert!(world.get_sense_value(SenseSlotId::PcAudio, 100.5).is_some());
        let gen_before = sense.generation();

        let mut hw = wife_mind::policy::HardwareMasterPolicy::default();
        hw.system_audio_enabled = false;
        let eff_off = auth.update_hardware(hw);
        sense.on_policy_update(&eff_off);

        assert!(sense.generation() > gen_before);
        assert!(sense.current_gist().is_empty());
        assert!(world.get_sense_value(SenseSlotId::PcAudio, 101.0).is_none());
        // Further transcript lines are dropped while revoked.
        let skipped = sense
            .ingest_transcript_line("should be dropped", AudioKind::Speech, 102.0, &cancel)
            .unwrap();
        assert!(skipped.is_none());
        assert!(world.get_sense_value(SenseSlotId::PcAudio, 102.5).is_none());
    }
}
