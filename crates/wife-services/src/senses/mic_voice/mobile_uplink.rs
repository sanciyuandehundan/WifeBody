//! Mobile audio uplink ingestion, per-stream isolated VAD/endpointing worker,
//! bounded-audio + non-lossy-control mailbox, and v1 mobile STT clip transcription.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex as StdMutex};
use std::thread::JoinHandle;

use anyhow::{bail, Result};
use wife_mind::brain::TurnRoute;

use crate::drivers::wasapi_in::{audio_dbfs, DuckLease};
use crate::models::turn_sense::{
    EndpointReason, PcmSpan, StreamingTurnTracker, TurnTrackerEvent,
};
use crate::models::timing::VoiceTiming;
use crate::models::traits::{CapabilityHealth, VadEngine, ASR_SAMPLE_RATE};
use crate::senses::world_state::SensoryPulse;

use super::duplex_gate::{
    BackchannelDecision, BackchannelDuckGate, BackchannelFrameInput, BargeInProbe,
    SustainedBargeInProbe,
};
use super::early_turn::{
    CachedTurn, EarlyTurnAction, EarlyTurnProbeOutcome, EarlyTurnProbeState, EarlyTurnStepInput,
    PreparedTurn,
};
use super::post_turn::PostTurnSubmission;
use super::speaker_verify::{SpeakerVerifyRequest, VoiceChannel};
use super::{chunk_rms, MicVoiceCore, MicVoiceSense, VoiceUtteranceEvent};

const MOBILE_UPLINK_QUEUE_CAP: usize = 512;

/// Typed mobile audio uplink ingestion request (zero positional bools).
#[derive(Debug, Clone)]
pub struct MobileUplinkPcmRequest {
    pub pcm_16k: Vec<f32>,
    pub route: TurnRoute,
    pub voiceprint_required: bool,
    pub at: f64,
}

/// Ordered per-stream mobile call PCM frame pushed through a bounded channel into
/// `MicVoiceSense`'s dedicated mobile VAD/endpointing worker (`pcm_16k.is_empty()` = EOF).
#[derive(Debug, Clone)]
pub struct MobileUplinkStreamChunk {
    pub peer_id: u64,
    pub stream_id: u64,
    pub pcm_16k: Vec<f32>,
    pub route: TurnRoute,
    pub voiceprint_required: bool,
    pub at: f64,
}

enum MobileUplinkCmd {
    Chunk(MobileUplinkStreamChunk),
    Eof {
        peer_id: u64,
        stream_id: u64,
        at: f64,
    },
    ClearPeer {
        peer_id: u64,
    },
    ClearAllPeers,
}

struct MobileUplinkStreamState {
    route: TurnRoute,
    voiceprint_required: bool,
    vad: Option<Box<dyn VadEngine>>,
    tracker: StreamingTurnTracker,
    flushed_any: bool,
    pending: Vec<f32>,
    vp_barge: BargeInProbe,
    barge_triggered: bool,
    sustained_barge: SustainedBargeInProbe,
    backchannel_gate: BackchannelDuckGate,
    active_duck: Option<DuckLease>,
    early_probe: EarlyTurnProbeState,
}

#[derive(Default)]
struct MobileUplinkMailboxState {
    queue: VecDeque<MobileUplinkCmd>,
    audio_chunk_count: usize,
    pending_clear_peers: HashSet<u64>,
    pending_clear_all: bool,
    pending_eof_streams: HashSet<(u64, u64)>,
    shutdown: bool,
}

/// Non-blocking bounded-audio + non-lossy-control mailbox for `wife-mobile-uplink`.
/// Audio chunks obey `MOBILE_UPLINK_QUEUE_CAP`; `ClearPeer`, 0-byte `Eof`, and `Shutdown`
/// are never dropped even if the audio queue is saturated during an ASR stall.
pub(super) struct MobileUplinkMailbox {
    state: StdMutex<MobileUplinkMailboxState>,
    wake: Condvar,
}

impl MobileUplinkMailbox {
    fn new() -> Self {
        Self {
            state: StdMutex::new(MobileUplinkMailboxState::default()),
            wake: Condvar::new(),
        }
    }

    fn push_chunk(&self, chunk: MobileUplinkStreamChunk) {
        let Ok(mut st) = self.state.lock() else {
            return;
        };
        if st.shutdown {
            return;
        }
        if chunk.pcm_16k.is_empty() {
            let key = (chunk.peer_id, chunk.stream_id);
            if st.pending_eof_streams.insert(key) {
                st.queue.push_back(MobileUplinkCmd::Eof {
                    peer_id: chunk.peer_id,
                    stream_id: chunk.stream_id,
                    at: chunk.at,
                });
                self.wake.notify_one();
            }
            return;
        }
        if st.audio_chunk_count >= MOBILE_UPLINK_QUEUE_CAP {
            return;
        }
        st.audio_chunk_count += 1;
        st.queue.push_back(MobileUplinkCmd::Chunk(chunk));
        self.wake.notify_one();
    }

    fn push_clear_peer(&self, peer_id: u64) {
        let Ok(mut st) = self.state.lock() else {
            return;
        };
        if st.shutdown {
            return;
        }
        // Drop any still-queued audio chunks or pending EOFs for this disconnected peer so
        // stale frames can never re-insert a stream entry after ClearPeer executes.
        let mut removed_audio = 0usize;
        st.queue.retain(|cmd| match cmd {
            MobileUplinkCmd::Chunk(c) if c.peer_id == peer_id => {
                removed_audio += 1;
                false
            }
            MobileUplinkCmd::Eof { peer_id: pid, .. } if *pid == peer_id => false,
            _ => true,
        });
        st.audio_chunk_count = st.audio_chunk_count.saturating_sub(removed_audio);
        st.pending_eof_streams.retain(|&(pid, _)| pid != peer_id);
        if st.pending_clear_peers.insert(peer_id) {
            st.queue.push_back(MobileUplinkCmd::ClearPeer { peer_id });
        }
        self.wake.notify_one();
    }

    fn push_clear_all(&self) {
        let Ok(mut st) = self.state.lock() else {
            return;
        };
        if st.shutdown {
            return;
        }
        // Drop all queued audio chunks, pending EOFs, and per-peer clears so stale frames
        // can never re-insert a stream entry after ClearAllPeers executes.
        st.queue.clear();
        st.audio_chunk_count = 0;
        st.pending_eof_streams.clear();
        st.pending_clear_peers.clear();
        st.pending_clear_all = true;
        st.queue.push_back(MobileUplinkCmd::ClearAllPeers);
        self.wake.notify_one();
    }

    pub(super) fn shutdown(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.shutdown = true;
            self.wake.notify_all();
        }
    }

    fn recv(&self, running: &AtomicBool) -> Option<MobileUplinkCmd> {
        let mut st = self.state.lock().ok()?;
        loop {
            if st.shutdown || !running.load(Ordering::Acquire) {
                return None;
            }
            if let Some(cmd) = st.queue.pop_front() {
                match &cmd {
                    MobileUplinkCmd::Chunk(_) => {
                        st.audio_chunk_count = st.audio_chunk_count.saturating_sub(1);
                    }
                    MobileUplinkCmd::Eof {
                        peer_id, stream_id, ..
                    } => {
                        st.pending_eof_streams.remove(&(*peer_id, *stream_id));
                    }
                    MobileUplinkCmd::ClearPeer { peer_id } => {
                        st.pending_clear_peers.remove(peer_id);
                    }
                    MobileUplinkCmd::ClearAllPeers => {
                        st.pending_clear_all = false;
                    }
                }
                return Some(cmd);
            }
            st = self.wake.wait(st).ok()?;
        }
    }
}

pub(super) struct MobileUplinkWorkerHandle {
    pub(super) mailbox: Arc<MobileUplinkMailbox>,
    pub(super) thread: Option<JoinHandle<()>>,
}

impl MicVoiceCore {
    pub(super) fn ingest_mobile_uplink_pcm_inner(
        self: &Arc<Self>,
        req: MobileUplinkPcmRequest,
    ) -> Result<Option<String>> {
        self.ingest_mobile_uplink_pcm_with_cache(req, None)
    }

    fn ingest_mobile_uplink_pcm_with_cache(
        self: &Arc<Self>,
        req: MobileUplinkPcmRequest,
        prepared: Option<PreparedTurn>,
    ) -> Result<Option<String>> {
        if !self.running.load(Ordering::Acquire) {
            bail!("mic_voice sense stopped");
        }
        if !self.has_any_asr() {
            let reason = "mic_voice ASR engine unavailable";
            self.mark_health(CapabilityHealth::unavailable(reason));
            bail!("{reason}");
        }
        if req.pcm_16k.is_empty() {
            return Ok(None);
        }
        let timing = VoiceTiming::segment();
        let lang = self.current_asr_language();
        let mut prepared = prepared.filter(|p| p.language == lang);
        if !self.verify_speaker_channel(SpeakerVerifyRequest {
            samples_16k: &req.pcm_16k,
            embedding: prepared.as_mut().and_then(|p| p.embedding.take()),
            channel: VoiceChannel::Phone,
            voiceprint_required: req.voiceprint_required,
            at: req.at,
        }) {
            return Ok(None);
        }
        let asr_out = match prepared {
            Some(p) => p.transcript,
            None => self.run_dual_asr(&req.pcm_16k, &lang)?,
        };
        let Some(asr_out) = asr_out else { return Ok(None) };
        let pcm_i16: Vec<i16> = req
            .pcm_16k
            .iter()
            .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0) as i16)
            .collect();
        let report = self.prosody.lock().analyze_utterance(
            &pcm_i16,
            ASR_SAMPLE_RATE as u32,
            Some(asr_out.text.chars().count()),
        );
        let ser_prosody = self.recognize_ser_hot_path(&req.pcm_16k);
        let transcript = asr_out.text.clone();
        let unsure = asr_out.unsure;
        let refine_lang = asr_out
            .detected_language
            .clone()
            .unwrap_or_else(|| self.current_asr_language());
        let gen = self.publish_utterance(VoiceUtteranceEvent {
            timing,
            transcript: asr_out.text,
            alt_hint: asr_out.alt_hint,
            unsure,
            prosody: Some(report.prosody),
            ser_prosody,
            route: req.route,
            at: req.at,
        });
        self.submit_post_turn_work(PostTurnSubmission {
            generation: gen,
            samples_16k: &req.pcm_16k,
            draft_text: &transcript,
            lang: &refine_lang,
            unsure,
            at: req.at,
        });
        self.mark_health(CapabilityHealth::Active);
        Ok(Some(transcript))
    }

    fn spawn_isolated_mobile_vad(&self) -> Option<Box<dyn VadEngine>> {
        self.engines
            .vad
            .as_ref()
            .and_then(|v| v.lock().spawn_isolated())
    }

    pub(super) fn run_mobile_uplink_worker(core: Arc<Self>, mailbox: Arc<MobileUplinkMailbox>) {
        let mut streams: HashMap<(u64, u64), MobileUplinkStreamState> = HashMap::new();
        while let Some(cmd) = mailbox.recv(&core.running) {
            match cmd {
                MobileUplinkCmd::ClearPeer { peer_id } => {
                    // Dropping stream entries naturally drops each stream's isolated VAD state
                    // and its RAII `DuckLease` without ever clobbering desktop or sibling streams.
                    streams.retain(|&(pid, _), _| pid != peer_id);
                    core.mobile_stream_count
                        .store(streams.len(), Ordering::Release);
                }
                MobileUplinkCmd::ClearAllPeers => {
                    // Dropping all stream entries releases every stream's isolated VAD state
                    // and RAII `DuckLease` immediately on `mic_enabled` policy revocation.
                    streams.clear();
                    core.mobile_stream_count.store(0, Ordering::Release);
                }
                MobileUplinkCmd::Eof {
                    peer_id,
                    stream_id,
                    at,
                } => {
                    let key = (peer_id, stream_id);
                    if let Some(mut entry) = streams.remove(&key) {
                        core.mobile_stream_count
                            .store(streams.len(), Ordering::Release);
                        let end_dec = entry
                            .backchannel_gate
                            .finish_on_utterance_end(&core.tuning.backchannel);
                        entry.active_duck = None;
                        let suppress_backchannel =
                            end_dec == BackchannelDecision::FinishBackchannelReleaseDuck;
                        let samples = match entry.tracker.stop_utterance() {
                            TurnTrackerEvent::SpeechEnded { reason, audio, .. }
                                if reason != EndpointReason::TurnInvalid =>
                            {
                                let mut assembled = audio.samples().into_owned();
                                assembled.extend_from_slice(&entry.pending);
                                assembled
                            }
                            _ => {
                                if !entry.flushed_any
                                    && !entry.pending.is_empty()
                                    && audio_dbfs(&entry.pending) >= -40.0
                                {
                                    std::mem::take(&mut entry.pending)
                                } else {
                                    Vec::new()
                                }
                            }
                        };
                        if !samples.is_empty() && !suppress_backchannel {
                            let _ = core.ingest_mobile_uplink_pcm_inner(MobileUplinkPcmRequest {
                                pcm_16k: samples,
                                route: entry.route,
                                voiceprint_required: entry.voiceprint_required,
                                at,
                            });
                        }
                    }
                }
                MobileUplinkCmd::Chunk(chunk) => {
                    let key = (chunk.peer_id, chunk.stream_id);
                    let mut completed: Vec<(Vec<f32>, TurnRoute, bool, Option<PreparedTurn>)> =
                        Vec::new();
                    {
                        let entry = streams.entry(key).or_insert_with(|| {
                            MobileUplinkStreamState {
                                route: chunk.route.clone(),
                                voiceprint_required: chunk.voiceprint_required,
                                vad: core.spawn_isolated_mobile_vad(),
                                tracker: StreamingTurnTracker::new(core.tuning.turn.clone()),
                                pending: Vec::with_capacity(1024),
                                vp_barge: BargeInProbe::default(),
                                sustained_barge: SustainedBargeInProbe::default(),
                                backchannel_gate: BackchannelDuckGate::default(),
                                active_duck: None,
                                barge_triggered: false,
                                flushed_any: false,
                                early_probe: EarlyTurnProbeState::default(),
                            }
                        });
                        entry.route = chunk.route;
                        entry.voiceprint_required = chunk.voiceprint_required;
                        entry.pending.extend_from_slice(&chunk.pcm_16k);

                        let consumed = (entry.pending.len() / 512) * 512;
                        for idx in (0..consumed).step_by(512) {
                            let frame = &entry.pending[idx..idx + 512];
                            let vad_prob = if let Some(ref mut vad) = entry.vad {
                                vad.speech_probability(frame).unwrap_or(0.0)
                            } else if audio_dbfs(frame) >= -40.0 {
                                0.85
                            } else {
                                0.05
                            };
                            let rms = chunk_rms(frame);
                            let soft_gate_ok = rms >= 0.010 || vad_prob >= 0.50;
                            let mut ev = entry.tracker.push_frame(frame, vad_prob, soft_gate_ok);
                            let mut cached_turn: Option<CachedTurn> = None;
                            let mut early_prepared: Option<(usize, PreparedTurn)> = None;

                            let tts_active = core
                                .gates
                                .tts_speaking
                                .as_ref()
                                .is_some_and(|f| f.load(Ordering::Acquire));
                            let frame_secs = frame.len() as f32 / ASR_SAMPLE_RATE as f32;
                            // Reset backchannel state BEFORE accumulating frame 0 of a new utterance
                            // so frame 0 is never erased by the post-frame `SpeechStarted` arm.
                            if matches!(ev, TurnTrackerEvent::SpeechStarted { .. }) {
                                entry.backchannel_gate.reset();
                                entry.active_duck = None;
                            }
                            let bc_decision = entry.backchannel_gate.on_frame(
                                BackchannelFrameInput {
                                    tts_active,
                                    is_speaking: entry.tracker.is_speaking(),
                                    speech_ended: matches!(ev, TurnTrackerEvent::SpeechEnded { .. }),
                                    frame_ms: frame_secs * 1000.0,
                                    vad_prob,
                                    rms,
                                },
                                &core.tuning.backchannel,
                            );
                            let mut suppressed_backchannel_end = false;
                            match bc_decision {
                                BackchannelDecision::SoftDuck => {
                                    if entry.active_duck.is_none() {
                                        entry.active_duck = core.acquire_duck_lease();
                                    }
                                }
                                BackchannelDecision::FinishBackchannelReleaseDuck => {
                                    entry.active_duck = None;
                                    suppressed_backchannel_end = true;
                                }
                                BackchannelDecision::ReleaseDuck
                                | BackchannelDecision::EscalateBargeIn => {
                                    entry.active_duck = None;
                                }
                                BackchannelDecision::Idle => {}
                            }
                            let allow_barge_escalation =
                                bc_decision == BackchannelDecision::EscalateBargeIn;
                            // Run barge-in check BEFORE early turn probe (matching desktop).
                            if tts_active
                                && entry.tracker.is_speaking()
                                && !entry.barge_triggered
                                && allow_barge_escalation
                            {
                                let vp_enabled = entry.voiceprint_required
                                    && core.has_any_speaker_embedder()
                                    && !core.phone_verifier.lock().prototypes.is_empty();
                                if vp_enabled {
                                    if let Some(win) =
                                        entry.vp_barge.next_window(entry.tracker.utterance_len())
                                    {
                                        let tail = entry.tracker.utterance_tail(win);
                                        if core.verify_phone_barge_in_tail(&tail, chunk.at) {
                                            entry.barge_triggered = true;
                                            entry.active_duck = None;
                                            core.world.emit_pulse(SensoryPulse::BargeIn {
                                                source: "mobile_call".into(),
                                                verified: true,
                                                at: chunk.at,
                                            });
                                        }
                                    }
                                } else if !entry.sustained_barge.exhausted() {
                                    let snr_est = (audio_dbfs(frame) + 60.0).max(0.0);
                                    if entry.sustained_barge.push_frame(vad_prob, snr_est, rms) {
                                        entry.barge_triggered = true;
                                        entry.active_duck = None;
                                        core.world.emit_pulse(SensoryPulse::BargeIn {
                                            source: "mobile_call".into(),
                                            verified: false,
                                            at: chunk.at,
                                        });
                                    }
                                }
                            }

                            let allow_early_probe = !(tts_active && !entry.barge_triggered);
                            match entry.early_probe.step(EarlyTurnStepInput {
                                speaking: entry.tracker.is_speaking(),
                                voiced_frame: entry.tracker.last_frame_voiced(),
                                allow_probe: allow_early_probe,
                                frame_secs,
                                event: &ev,
                                early: &core.tuning.early_launch,
                                turn: &core.tuning.turn,
                            }) {
                                EarlyTurnAction::SpeculativePrefill { utterance_id } => {
                                    let probe_len = entry.tracker.utterance_len();
                                    let probe_span =
                                        PcmSpan::from(entry.tracker.utterance_tail(probe_len));
                                    if let Some((prep, adaptive_secs)) = core
                                        .evaluate_speculative_prefill_probe(
                                            entry.tracker.previous_utterance(),
                                            &probe_span,
                                        )
                                    {
                                        if let Some(secs) = adaptive_secs {
                                            entry.early_probe.set_adaptive_eou_secs(
                                                secs,
                                                core.tuning.turn.turn_check_secs,
                                            );
                                        }
                                        if let Some(ref tr) = prep.transcript {
                                            core.notify_partial_asr_inner(
                                                utterance_id,
                                                &tr.text,
                                                chunk.at,
                                            );
                                        }
                                        entry.early_probe.store_speculative_cache(probe_len, prep);
                                    }
                                }
                                EarlyTurnAction::CancelSpeculative { utterance_id } => {
                                    core.cancel_speculative_prefill_inner(utterance_id, chunk.at);
                                }
                                EarlyTurnAction::ConfirmEndOfTurn { .. } => {
                                    let probe_len = entry.tracker.utterance_len();
                                    let probe_span =
                                        PcmSpan::from(entry.tracker.utterance_tail(probe_len));
                                    let cached_spec =
                                        entry.early_probe.take_speculative_cache(probe_len);
                                    if let EarlyTurnProbeOutcome::Finalize {
                                        prediction,
                                        prepared,
                                    } = core.evaluate_early_turn_probe_with_cache(
                                        entry.tracker.previous_utterance(),
                                        &probe_span,
                                        cached_spec,
                                    ) {
                                        if let Some(prep) = prepared {
                                            early_prepared = Some((probe_len, prep));
                                        }
                                        ev = entry.tracker.apply_turn_prediction(&prediction);
                                    }
                                }
                                EarlyTurnAction::None => {}
                            }

                            if let TurnTrackerEvent::PauseCheckNeeded { audio, .. } = &ev {
                                if let Some((pred, cached)) = core
                                    .evaluate_turn_endpoint_with_cache(
                                        entry.tracker.previous_utterance(),
                                        audio,
                                    )
                                {
                                    cached_turn = cached;
                                    ev = entry.tracker.apply_turn_prediction(&pred);
                                    if matches!(ev, TurnTrackerEvent::SpeechEnded { .. }) {
                                        let end_dec = entry
                                            .backchannel_gate
                                            .finish_on_utterance_end(&core.tuning.backchannel);
                                        entry.active_duck = None;
                                        if end_dec
                                            == BackchannelDecision::FinishBackchannelReleaseDuck
                                        {
                                            suppressed_backchannel_end = true;
                                        }
                                    }
                                }
                            }

                            match ev {
                                TurnTrackerEvent::SpeechStarted { utterance_id } => {
                                    entry.vp_barge.reset();
                                    entry.sustained_barge.reset();
                                    entry.barge_triggered = false;
                                    entry.early_probe.on_speech_started(utterance_id);
                                }
                                TurnTrackerEvent::SpeechEnded { reason, audio, .. } => {
                                    let end_dec = entry
                                        .backchannel_gate
                                        .finish_on_utterance_end(&core.tuning.backchannel);
                                    if end_dec == BackchannelDecision::FinishBackchannelReleaseDuck {
                                        suppressed_backchannel_end = true;
                                    }
                                    entry.active_duck = None;
                                    entry.vp_barge.reset();
                                    entry.sustained_barge.reset();
                                    entry.barge_triggered = false;
                                    entry.early_probe.reset();
                                    if reason != EndpointReason::TurnInvalid
                                        && !suppressed_backchannel_end
                                    {
                                        entry.flushed_any = true;
                                        let reused = early_prepared
                                            .filter(|(len, _)| *len == audio.len())
                                            .map(|(_, prep)| prep)
                                            .or_else(|| cached_turn.and_then(|c| c.for_audio(&audio)));
                                        completed.push((
                                            audio.samples().into_owned(),
                                            entry.route.clone(),
                                            entry.voiceprint_required,
                                            reused,
                                        ));
                                    }
                                }
                                _ => {}
                            }
                        }
                        entry.pending.drain(..consumed);
                    }
                    core.mobile_stream_count.store(streams.len(), Ordering::Release);
                    for (pcm_16k, route, voiceprint_required, reused_asr) in completed {
                        let _ = core.ingest_mobile_uplink_pcm_with_cache(
                            MobileUplinkPcmRequest {
                                pcm_16k,
                                route,
                                voiceprint_required,
                                at: chunk.at,
                            },
                            reused_asr,
                        );
                    }
                }
            }
        }
        streams.clear();
        core.mobile_stream_count.store(0, Ordering::Release);
    }
}

impl MicVoiceSense {
    /// Ingest a finalized mobile uplink 16 kHz PCM utterance using the dedicated per-channel phone
    /// `SpeakerThresholdCalibrator` + `SpeakerVerifier` + dual-ASR + prosody pipeline.
    pub fn ingest_mobile_uplink_pcm(&self, req: MobileUplinkPcmRequest) -> Result<Option<String>> {
        self.core.ingest_mobile_uplink_pcm_inner(req)
    }

    fn ensure_mobile_uplink_mailbox(&self) -> Option<Arc<MobileUplinkMailbox>> {
        if !self.core.running.load(Ordering::Acquire) {
            return None;
        }
        let mut guard = self.mobile_uplink.lock();
        if let Some(ref handle) = *guard {
            return Some(Arc::clone(&handle.mailbox));
        }
        let mailbox = Arc::new(MobileUplinkMailbox::new());
        let core = Arc::clone(&self.core);
        let worker_mailbox = Arc::clone(&mailbox);
        let thread = std::thread::Builder::new()
            .name("wife-mobile-uplink".into())
            .spawn(move || MicVoiceCore::run_mobile_uplink_worker(core, worker_mailbox))
            .ok()?;
        let cloned = Arc::clone(&mailbox);
        *guard = Some(MobileUplinkWorkerHandle {
            mailbox,
            thread: Some(thread),
        });
        Some(cloned)
    }

    /// Push one ordered raw PCM frame (or non-lossy 0-byte EOF) from a live mobile call into the
    /// dedicated per-stream VAD/endpointing worker (non-blocking, strict FIFO order).
    pub fn push_mobile_uplink_chunk(&self, chunk: MobileUplinkStreamChunk) {
        if let Some(mailbox) = self.ensure_mobile_uplink_mailbox() {
            mailbox.push_chunk(chunk);
        }
    }

    /// Cleanly drop any buffered mobile call uplink streams belonging to a disconnected peer
    /// via the non-lossy control path (never dropped even if the audio queue is full).
    pub fn clear_mobile_uplink_peer(&self, peer_id: u64) {
        let mailbox = self
            .mobile_uplink
            .lock()
            .as_ref()
            .map(|h| Arc::clone(&h.mailbox));
        if let Some(mailbox) = mailbox {
            mailbox.push_clear_peer(peer_id);
        }
    }

    /// Cleanly drop ALL buffered mobile call uplink streams across every peer via the
    /// non-lossy control path (used immediately when `mic_enabled` is revoked by policy).
    pub fn clear_all_mobile_uplink_peers(&self) {
        let mailbox = self
            .mobile_uplink
            .lock()
            .as_ref()
            .map(|h| Arc::clone(&h.mailbox));
        if let Some(mailbox) = mailbox {
            mailbox.push_clear_all();
        }
    }

    /// Number of currently open mobile call uplink stream buffers.
    pub fn active_mobile_uplink_streams(&self) -> usize {
        self.core.mobile_stream_count.load(Ordering::Acquire)
    }

    /// Transcribe a mobile audio buffer without publishing a live turn (used by v1 `stt` RPC).
    pub fn transcribe_mobile_clip(
        &self,
        pcm_16k: &[f32],
        voiceprint_required: bool,
        at: f64,
    ) -> Result<(bool, Option<String>)> {
        if !self.core.has_any_asr() {
            bail!("mic_voice ASR engine unavailable");
        }
        if pcm_16k.is_empty() {
            return Ok((true, None));
        }
        if voiceprint_required
            && !self.core.verify_speaker_channel(SpeakerVerifyRequest {
                samples_16k: pcm_16k,
                embedding: None,
                channel: VoiceChannel::Phone,
                voiceprint_required: true,
                at,
            })
        {
            return Ok((false, None));
        }
        let lang = self.core.current_asr_language();
        let out = self.core.run_dual_asr(pcm_16k, &lang)?;
        Ok((true, out.map(|o| o.text)))
    }
}
