//! Layer 2b (`outputs/mobile_relay`): Wireless/USB audio + status downlink `OutputSink`
//! and `ConfiguredAudioSink` (decoupled from `outputs/addons/` via `DownlinkAudioTransport`).
//! Strictly Layer 2b: ZERO cross-output imports, ZERO imports of `mind_loop/` or `bootstrap`.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::Result;
use parking_lot::{Mutex, RwLock};
use wife_mind::brain::TurnRoute;

use crate::drivers::wasapi_in::AecReferenceRing;
use crate::drivers::waveout_sink::AudioSink;
use crate::models::traits::{AudioChunk, Delivery};
use crate::outputs::{
    BusCapabilityHealth, DownlinkAudioPacket, DownlinkAudioTransport, OutputEvent, OutputId,
    OutputSink,
};

/// Configuration for constructing `ConfiguredAudioSink` (zero post-construction `.set_*()` wiring).
pub struct ConfiguredSinkConfig {
    pub inner: Arc<dyn AudioSink>,
    pub volume_gain: f32,
    pub relay_downlink: bool,
    pub sleep_track: bool,
    pub transport: Option<Arc<dyn DownlinkAudioTransport>>,
}

/// Phone and peripheral downlinks send raw PCM; the receiver controls voice and sleep-ambience volume.
/// Refuses to fall back from a missing private headset/mobile target onto local speakers.
pub struct ConfiguredAudioSink {
    inner: RwLock<Arc<dyn AudioSink>>,
    aec_ring: RwLock<Option<Arc<AecReferenceRing>>>,
    local_turns: Mutex<HashMap<i64, std::sync::Weak<dyn AudioSink>>>,
    volume_gain: RwLock<f32>,
    transport: RwLock<Option<Arc<dyn DownlinkAudioTransport>>>,
    forwarded_turns: Mutex<HashSet<i64>>,
    relay_downlink: bool,
    sleep_track: bool,
}

impl ConfiguredAudioSink {
    pub fn from_config(cfg: ConfiguredSinkConfig) -> Self {
        Self {
            inner: RwLock::new(cfg.inner),
            aec_ring: RwLock::new(None),
            local_turns: Mutex::new(HashMap::new()),
            volume_gain: RwLock::new(cfg.volume_gain.clamp(0.0, 1.0)),
            transport: RwLock::new(cfg.transport),
            forwarded_turns: Mutex::new(HashSet::new()),
            relay_downlink: cfg.relay_downlink,
            sleep_track: cfg.sleep_track,
        }
    }

    pub fn new(inner: Arc<dyn AudioSink>, volume_gain: f32, relay_downlink: bool) -> Self {
        Self::from_config(ConfiguredSinkConfig {
            inner,
            volume_gain,
            relay_downlink,
            sleep_track: false,
            transport: None,
        })
    }

    pub fn volume_gain(&self) -> f32 {
        *self.volume_gain.read()
    }

    pub fn update_volume_gain(&self, gain: f32) {
        *self.volume_gain.write() = gain.clamp(0.0, 1.0);
    }

    pub fn swap_local_sink(&self, inner: Arc<dyn AudioSink>) {
        // Strict lock order (`aec_ring` -> `inner`) guarantees concurrent `attach_aec_ring`
        // cannot miss a newly swapped local sink.
        let ring = self.aec_ring.read();
        if let Some(ref r) = *ring {
            let _ = inner.attach_aec_ring(Arc::clone(r));
        }
        *self.inner.write() = inner;
    }

    pub fn set_transport(&self, transport: Option<Arc<dyn DownlinkAudioTransport>>) {
        *self.transport.write() = transport;
    }
}

impl AudioSink for ConfiguredAudioSink {
    fn play_chunk(&self, chunk: &AudioChunk, cancel: &AtomicBool) -> Result<bool> {
        Ok(matches!(
            self.play_for(chunk, cancel, 0, &TurnRoute::default())?,
            Delivery::Played | Delivery::Forwarded
        ))
    }

    fn play_for(
        &self,
        chunk: &AudioChunk,
        cancel: &AtomicBool,
        turn: i64,
        route: &TurnRoute,
    ) -> Result<Delivery> {
        if cancel.load(Ordering::Acquire) {
            return Ok(Delivery::Skipped);
        }
        if self.relay_downlink {
            if let Some(transport) = self.transport.read().clone() {
                if self.sleep_track {
                    if transport.forward_sleep_pcm(chunk.sample_rate, chunk.channels, &chunk.pcm) {
                        return Ok(Delivery::Forwarded);
                    }
                } else {
                    let (sent, mute) = transport.forward_turn_pcm(&DownlinkAudioPacket {
                        sample_rate: chunk.sample_rate,
                        channels: chunk.channels,
                        pcm: &chunk.pcm,
                        turn_id: (turn > 0).then_some(turn),
                        channel: &route.channel,
                        session: &route.session,
                    });
                    if mute || route.is_mobile() {
                        if sent > 0 && turn > 0 {
                            self.forwarded_turns.lock().insert(turn);
                        }
                        return Ok(if sent > 0 {
                            Delivery::Forwarded
                        } else {
                            Delivery::Skipped
                        });
                    }
                }
            }
        }
        // Genuine privacy isolation: never leak mobile-routed audio onto desktop speakers.
        if route.is_mobile() {
            return Ok(Delivery::Skipped);
        }
        let device = self.inner.read().clone();
        if turn > 0 {
            let mut turns = self.local_turns.lock();
            let selected = turns
                .entry(turn)
                .or_insert_with(|| Arc::downgrade(&device));
            if !selected.ptr_eq(&Arc::downgrade(&device)) {
                return Ok(Delivery::Skipped);
            }
        }
        let result = device.play_for_with_gain(chunk, cancel, turn, route, self.volume_gain());
        if turn > 0 && !matches!(result, Ok(Delivery::Played | Delivery::Forwarded)) {
            self.local_turns.lock().remove(&turn);
        }
        result
    }

    fn drain(&self, turn: i64, cancel: &AtomicBool) -> Delivery {
        let local = self.local_turns.lock().remove(&turn);
        if turn > 0 && self.forwarded_turns.lock().remove(&turn) {
            let transport = self.transport.read().clone();
            let status = transport
                .map(|t| t.drain_turn(turn, cancel))
                .unwrap_or(Delivery::Forwarded);
            if local.is_none() {
                return status;
            }
            if !matches!(status, Delivery::Played) {
                return Delivery::Skipped;
            }
        }
        let device = self.inner.read().clone();
        if local.is_some_and(|old| !old.ptr_eq(&Arc::downgrade(&device))) {
            return Delivery::Skipped;
        }
        let result = device.drain(turn, cancel);
        if Arc::ptr_eq(&device, &self.inner.read()) {
            result
        } else {
            Delivery::Skipped
        }
    }

    fn cancel_turn(&self, turn: i64) {
        self.local_turns.lock().remove(&turn);
        self.forwarded_turns.lock().remove(&turn);
        if self.relay_downlink && !self.sleep_track {
            if let Some(transport) = self.transport.read().clone() {
                transport.finish_turn(Some(turn), false);
            }
        }
    }

    fn finish_turn(&self, turn: i64, completed: bool) {
        if self.relay_downlink && !self.sleep_track {
            if let Some(transport) = self.transport.read().clone() {
                transport.finish_turn(Some(turn), completed);
            }
        }
    }

    fn recover_device(&self, cancel: &AtomicBool) -> bool {
        let device = self.inner.read().clone();
        device.recover_device(cancel)
    }

    fn attach_aec_ring(&self, ring: Arc<AecReferenceRing>) -> bool {
        let mut guard = self.aec_ring.write();
        *guard = Some(Arc::clone(&ring));
        let device = self.inner.read().clone();
        drop(guard);
        device.attach_aec_ring(ring)
    }

    fn feeds_aec_reference_internally(&self) -> bool {
        let device = self.inner.read().clone();
        device.feeds_aec_reference_internally()
    }

    fn stop(&self) {
        if self.sleep_track {
            if let Some(transport) = self.transport.read().as_ref() {
                transport.finish_sleep();
            }
        }
        self.inner.read().stop();
    }
}

/// Plug-and-play mobile expression & status downlink `OutputSink`.
pub struct MobileRelayOutputSink {
    transport: Option<Arc<dyn DownlinkAudioTransport>>,
    health: RwLock<BusCapabilityHealth>,
}

impl MobileRelayOutputSink {
    pub fn new(transport: Option<Arc<dyn DownlinkAudioTransport>>) -> Self {
        let health = if transport.is_some() {
            BusCapabilityHealth::Active
        } else {
            BusCapabilityHealth::unavailable("mobile relay transport unavailable")
        };
        Self {
            transport,
            health: RwLock::new(health),
        }
    }
}

impl OutputSink for MobileRelayOutputSink {
    fn id(&self) -> OutputId {
        OutputId::MobileRelay
    }

    fn health(&self) -> BusCapabilityHealth {
        self.health.read().clone()
    }

    fn on_event(&self, event: &OutputEvent) -> Result<()> {
        let Some(ref transport) = self.transport else {
            anyhow::bail!("mobile relay transport unavailable");
        };
        // `AddonOutputSink` is the SINGLE authoritative publisher of WS reply/expression events
        // (eliminating duplicate `reply.final`/`expression.aura` broadcasts). `MobileRelayOutputSink`
        // handles only downlink audio stream cancellation on turn aborts/shutdown.
        match event {
            OutputEvent::TurnAborted { turn_id, .. } => {
                transport.finish_turn(Some(*turn_id), false);
            }
            OutputEvent::Shutdown => {
                transport.finish_sleep();
            }
            _ => {}
        }
        Ok(())
    }

    fn abort_turn(&self, turn_id: i64) {
        if let Some(ref transport) = self.transport {
            transport.finish_turn(Some(turn_id), false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drivers::waveout_sink::WaveOutPlayer;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn configured_audio_sink_forwards_aec_ring_attachment_and_hotswap_recovery() {
        let wave = Arc::new(WaveOutPlayer::new());
        let configured = ConfiguredAudioSink::new(wave.clone(), 0.85, false);
        assert!(!configured.feeds_aec_reference_internally());

        let ring = Arc::new(AecReferenceRing::new());
        assert!(configured.attach_aec_ring(Arc::clone(&ring)));
        assert!(configured.feeds_aec_reference_internally());
        assert!(wave.feeds_aec_reference_internally());

        // Swapping local sink automatically re-attaches the primary voice AEC ring
        let wave2 = Arc::new(WaveOutPlayer::new());
        assert!(!wave2.feeds_aec_reference_internally());
        configured.swap_local_sink(wave2.clone());
        assert!(wave2.feeds_aec_reference_internally());
        assert!(configured.feeds_aec_reference_internally());

        // recover_device forwards cleanly to the active inner sink
        struct RecoverSpy {
            calls: AtomicUsize,
        }
        impl AudioSink for RecoverSpy {
            fn play_chunk(&self, _: &AudioChunk, _: &AtomicBool) -> Result<bool> {
                Ok(true)
            }
            fn recover_device(&self, _: &AtomicBool) -> bool {
                self.calls.fetch_add(1, Ordering::AcqRel);
                true
            }
            fn stop(&self) {}
        }
        let spy = Arc::new(RecoverSpy {
            calls: AtomicUsize::new(0),
        });
        configured.swap_local_sink(spy.clone());
        assert!(!configured.feeds_aec_reference_internally());
        assert!(configured.recover_device(&AtomicBool::new(false)));
        assert_eq!(spy.calls.load(Ordering::Acquire), 1);
    }
}
