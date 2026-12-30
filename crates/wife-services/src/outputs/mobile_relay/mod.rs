//! Layer 2b (`outputs/mobile_relay`): Wireless/USB audio + status downlink `OutputSink`
//! and `ConfiguredAudioSink` (decoupled from `outputs/addons/` via `DownlinkAudioTransport`).
//! Strictly Layer 2b: ZERO cross-output imports, ZERO imports of `mind_loop/` or `bootstrap`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::Result;
use parking_lot::{Mutex, RwLock};
use wife_mind::brain::TurnRoute;
use wife_mobile::MobileBridgeHandle;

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

    fn output_device_selector(&self) -> Option<String> {
        let device = self.inner.read().clone();
        device.output_device_selector()
    }

    fn endpoint_attenuation_db(&self) -> f64 {
        let device = self.inner.read().clone();
        device.endpoint_attenuation_db()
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

/// High-bit tag separating sleep-ambience bed stream IDs from dialogue `turn_id` stream IDs.
const SLEEP_STREAM_ID_BIT: u64 = 1u64 << 62;
const COMPOSITE_TURN_RING_CAP: usize = 256;

/// Direct in-process `DownlinkAudioTransport` streaming TTS & sleep PCM straight into
/// `wife-mobile::MobileBridgeHandle` with ZERO localhost WebSocket hop.
pub struct DirectMobileDownlinkTransport {
    bridge: MobileBridgeHandle,
    active_turn_stream: Mutex<Option<(i64, u64)>>,
    active_sleep_stream: Mutex<Option<u64>>,
    next_stream_id: AtomicU64,
}

impl DirectMobileDownlinkTransport {
    pub fn new(bridge: MobileBridgeHandle) -> Self {
        Self {
            bridge,
            active_turn_stream: Mutex::new(None),
            active_sleep_stream: Mutex::new(None),
            next_stream_id: AtomicU64::new(1),
        }
    }

    pub fn bridge(&self) -> &MobileBridgeHandle {
        &self.bridge
    }
}

impl DownlinkAudioTransport for DirectMobileDownlinkTransport {
    fn forward_turn_pcm(&self, pkt: &DownlinkAudioPacket<'_>) -> (usize, bool) {
        if pkt.channel != "wife-mobile" && !pkt.channel.eq_ignore_ascii_case("mobile") {
            return (0, false);
        }
        let turn = pkt.turn_id.unwrap_or(0);
        let stream_id = {
            let mut active = self.active_turn_stream.lock();
            match *active {
                Some((t, sid)) if t == turn => sid,
                old => {
                    if let Some((_, old_sid)) = old {
                        self.bridge.push_audio_end(old_sid, false);
                    }
                    let sid = if turn > 0 {
                        turn as u64
                    } else {
                        self.next_stream_id.fetch_add(1, Ordering::AcqRel)
                    };
                    self.bridge
                        .push_audio_start(sid, pkt.sample_rate, pkt.channels as usize, false, 0.0);
                    *active = Some((turn, sid));
                    sid
                }
            }
        };
        self.bridge.push_audio_chunk(stream_id, pkt.pcm.to_vec());
        (1, true)
    }

    fn finish_turn(&self, turn_id: Option<i64>, completed: bool) {
        let mut active = self.active_turn_stream.lock();
        if let Some((t, sid)) = *active {
            if turn_id.is_none_or(|wanted| wanted == t) {
                self.bridge.push_audio_end(sid, completed);
                *active = None;
            }
        }
    }

    fn drain_turn(&self, _turn_id: i64, _cancel: &AtomicBool) -> Delivery {
        Delivery::Forwarded
    }

    fn forward_sleep_pcm(&self, sample_rate: u32, channels: u16, pcm: &[u8]) -> bool {
        if !self.bridge.has_active_sleep_peer() {
            if let Some(sid) = self.active_sleep_stream.lock().take() {
                self.bridge.push_audio_end(sid, true);
            }
            return false;
        }
        let stream_id = {
            let mut active = self.active_sleep_stream.lock();
            if let Some(sid) = *active {
                sid
            } else {
                let sid = SLEEP_STREAM_ID_BIT | self.next_stream_id.fetch_add(1, Ordering::AcqRel);
                self.bridge
                    .push_audio_start(sid, sample_rate, channels as usize, true, 1.0);
                *active = Some(sid);
                sid
            }
        };
        self.bridge.push_audio_chunk(stream_id, pcm.to_vec());
        true
    }

    fn finish_sleep(&self) {
        if let Some(sid) = self.active_sleep_stream.lock().take() {
            self.bridge.push_audio_end(sid, true);
        }
    }

    fn publish_event_json(&self, event: &str, body: serde_json::Value) {
        let _ = (event, body);
    }
}

fn record_bounded_turn(ring: &mut VecDeque<i64>, turn_id: i64) {
    if turn_id <= 0 || ring.contains(&turn_id) {
        return;
    }
    if ring.len() >= COMPOSITE_TURN_RING_CAP {
        ring.pop_front();
    }
    ring.push_back(turn_id);
}

fn take_bounded_turn(ring: &mut VecDeque<i64>, turn_id: i64) -> bool {
    if let Some(pos) = ring.iter().position(|&id| id == turn_id) {
        ring.remove(pos);
        true
    } else {
        false
    }
}

/// Composite `DownlinkAudioTransport` fanning out cleanly to direct in-process mobile transport
/// AND Addon v2 WebSocket audio subscribers without any localhost WS hop for mobile.
pub struct CompositeDownlinkTransport {
    mobile: RwLock<Option<Arc<dyn DownlinkAudioTransport>>>,
    addon: Option<Arc<dyn DownlinkAudioTransport>>,
    mobile_turns: Mutex<VecDeque<i64>>,
    addon_turns: Mutex<VecDeque<i64>>,
}

impl CompositeDownlinkTransport {
    pub fn new(
        mobile: Option<Arc<DirectMobileDownlinkTransport>>,
        addon: Option<Arc<dyn DownlinkAudioTransport>>,
    ) -> Self {
        Self::with_transports(
            mobile.map(|m| m as Arc<dyn DownlinkAudioTransport>),
            addon,
        )
    }

    pub fn with_transports(
        mobile: Option<Arc<dyn DownlinkAudioTransport>>,
        addon: Option<Arc<dyn DownlinkAudioTransport>>,
    ) -> Self {
        Self {
            mobile: RwLock::new(mobile),
            addon,
            mobile_turns: Mutex::new(VecDeque::new()),
            addon_turns: Mutex::new(VecDeque::new()),
        }
    }

    pub fn set_mobile(&self, mobile: Option<Arc<DirectMobileDownlinkTransport>>) {
        *self.mobile.write() = mobile.map(|m| m as Arc<dyn DownlinkAudioTransport>);
    }
}

impl DownlinkAudioTransport for CompositeDownlinkTransport {
    fn forward_turn_pcm(&self, pkt: &DownlinkAudioPacket<'_>) -> (usize, bool) {
        let mobile = self.mobile.read().clone();
        let (m_sent, m_mute) = mobile
            .as_ref()
            .map(|m| m.forward_turn_pcm(pkt))
            .unwrap_or((0, false));
        let (a_sent, a_mute) = self
            .addon
            .as_ref()
            .map(|a| a.forward_turn_pcm(pkt))
            .unwrap_or((0, false));
        if let Some(tid) = pkt.turn_id.filter(|&t| t > 0) {
            if m_sent > 0 {
                record_bounded_turn(&mut self.mobile_turns.lock(), tid);
            }
            if a_sent > 0 {
                record_bounded_turn(&mut self.addon_turns.lock(), tid);
            }
        }
        (m_sent + a_sent, m_mute || a_mute)
    }

    fn finish_turn(&self, turn_id: Option<i64>, completed: bool) {
        if let Some(ref m) = *self.mobile.read() {
            m.finish_turn(turn_id, completed);
        }
        if let Some(ref a) = self.addon {
            a.finish_turn(turn_id, completed);
        }
    }

    fn drain_turn(&self, turn_id: i64, cancel: &AtomicBool) -> Delivery {
        let was_mobile = take_bounded_turn(&mut self.mobile_turns.lock(), turn_id);
        let was_addon = take_bounded_turn(&mut self.addon_turns.lock(), turn_id);
        let mobile = self.mobile.read().clone();
        match (was_mobile, was_addon) {
            (true, false) => mobile
                .map(|m| m.drain_turn(turn_id, cancel))
                .unwrap_or(Delivery::Forwarded),
            (false, true) => self
                .addon
                .as_ref()
                .map(|a| a.drain_turn(turn_id, cancel))
                .unwrap_or(Delivery::Forwarded),
            (true, true) => {
                let m_res = mobile
                    .map(|m| m.drain_turn(turn_id, cancel))
                    .unwrap_or(Delivery::Forwarded);
                let a_res = self
                    .addon
                    .as_ref()
                    .map(|a| a.drain_turn(turn_id, cancel))
                    .unwrap_or(Delivery::Forwarded);
                match (m_res, a_res) {
                    (Delivery::Skipped, _) | (_, Delivery::Skipped) => Delivery::Skipped,
                    (Delivery::Played, Delivery::Played) => Delivery::Played,
                    _ => Delivery::Forwarded,
                }
            }
            (false, false) => {
                if let Some(ref a) = self.addon {
                    return a.drain_turn(turn_id, cancel);
                }
                if let Some(ref m) = mobile {
                    return m.drain_turn(turn_id, cancel);
                }
                Delivery::Forwarded
            }
        }
    }

    fn forward_sleep_pcm(&self, sample_rate: u32, channels: u16, pcm: &[u8]) -> bool {
        let mobile = self.mobile.read().clone();
        let m = mobile
            .as_ref()
            .is_some_and(|t| t.forward_sleep_pcm(sample_rate, channels, pcm));
        let a = self
            .addon
            .as_ref()
            .is_some_and(|t| t.forward_sleep_pcm(sample_rate, channels, pcm));
        m || a
    }

    fn finish_sleep(&self) {
        if let Some(ref m) = *self.mobile.read() {
            m.finish_sleep();
        }
        if let Some(ref a) = self.addon {
            a.finish_sleep();
        }
    }

    fn publish_event_json(&self, event: &str, body: serde_json::Value) {
        if let Some(ref a) = self.addon {
            a.publish_event_json(event, body.clone());
        }
        if let Some(ref m) = *self.mobile.read() {
            m.publish_event_json(event, body);
        }
    }
}

/// Clean reply-downlink port implemented directly by `wife_mobile::MobileBridgeHandle`.
pub trait MobileReplyPusher: Send + Sync {
    fn push_reply_delta(&self, turn: i64, text: String, character: String, follow_beat: bool);
    fn push_reply_final(&self, turn: i64, text: String, character: String, voiced: bool);
    fn push_reply_cancel(&self, turn: i64);
}

impl MobileReplyPusher for MobileBridgeHandle {
    fn push_reply_delta(&self, turn: i64, text: String, character: String, follow_beat: bool) {
        MobileBridgeHandle::push_reply_delta(self, turn, text, character, follow_beat);
    }

    fn push_reply_final(&self, turn: i64, text: String, character: String, voiced: bool) {
        MobileBridgeHandle::push_reply_final(self, turn, text, character, voiced);
    }

    fn push_reply_cancel(&self, turn: i64) {
        MobileBridgeHandle::push_reply_cancel(self, turn);
    }
}

/// Plug-and-play mobile expression & status downlink `OutputSink`.
pub struct MobileRelayOutputSink {
    transport: Option<Arc<dyn DownlinkAudioTransport>>,
    bridge: RwLock<Option<Arc<dyn MobileReplyPusher>>>,
    character_id: Arc<RwLock<String>>,
    health: RwLock<BusCapabilityHealth>,
}

impl MobileRelayOutputSink {
    pub fn new(transport: Option<Arc<dyn DownlinkAudioTransport>>) -> Self {
        Self::with_pusher(transport, None, String::new())
    }

    pub fn with_bridge(
        transport: Option<Arc<dyn DownlinkAudioTransport>>,
        bridge: Option<MobileBridgeHandle>,
        character_id: String,
    ) -> Self {
        Self::with_pusher(
            transport,
            bridge.map(|h| Arc::new(h) as Arc<dyn MobileReplyPusher>),
            character_id,
        )
    }

    pub fn with_pusher(
        transport: Option<Arc<dyn DownlinkAudioTransport>>,
        bridge: Option<Arc<dyn MobileReplyPusher>>,
        character_id: String,
    ) -> Self {
        let health = if transport.is_some() || bridge.is_some() {
            BusCapabilityHealth::Active
        } else {
            BusCapabilityHealth::unavailable("mobile relay transport unavailable")
        };
        Self {
            transport,
            bridge: RwLock::new(bridge),
            character_id: Arc::new(RwLock::new(character_id)),
            health: RwLock::new(health),
        }
    }

    pub fn set_character_id(&self, id: String) {
        *self.character_id.write() = id;
    }

    pub fn character_id(&self) -> String {
        self.character_id.read().clone()
    }

    pub fn set_bridge(&self, bridge: Option<MobileBridgeHandle>) {
        self.set_pusher(bridge.map(|h| Arc::new(h) as Arc<dyn MobileReplyPusher>));
    }

    pub fn set_pusher(&self, bridge: Option<Arc<dyn MobileReplyPusher>>) {
        let active = self.transport.is_some() || bridge.is_some();
        *self.bridge.write() = bridge;
        *self.health.write() = if active {
            BusCapabilityHealth::Active
        } else {
            BusCapabilityHealth::unavailable("mobile relay transport unavailable")
        };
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
        let bridge = self.bridge.read().clone();
        if self.transport.is_none() && bridge.is_none() {
            anyhow::bail!("mobile relay transport unavailable");
        }
        match event {
            OutputEvent::VoiceDelta {
                turn_id,
                text,
                kana,
                follow_beat,
            } => {
                if kana.is_none() {
                    if let Some(ref bridge) = bridge {
                        let cid = self.character_id.read().clone();
                        bridge.push_reply_delta(*turn_id, text.clone(), cid, *follow_beat);
                    }
                }
            }
            OutputEvent::SubtitleDelta {
                turn_id,
                text,
                voiced,
                is_final,
            } => {
                if let Some(ref bridge) = bridge {
                    let cid = self.character_id.read().clone();
                    if *is_final {
                        bridge.push_reply_final(*turn_id, text.clone(), cid, *voiced);
                    } else {
                        bridge.push_reply_delta(*turn_id, text.clone(), cid, false);
                    }
                }
            }
            OutputEvent::TurnStreamEnded {
                turn_id,
                full_text,
                voiced,
                subtitle_pending,
            } => {
                if *subtitle_pending {
                    return Ok(());
                }
                if let Some(ref bridge) = bridge {
                    let cid = self.character_id.read().clone();
                    bridge.push_reply_final(*turn_id, full_text.clone(), cid, *voiced);
                }
            }
            OutputEvent::TurnAborted { turn_id, .. } => {
                if let Some(ref bridge) = bridge {
                    bridge.push_reply_cancel(*turn_id);
                }
                if let Some(ref transport) = self.transport {
                    transport.finish_turn(Some(*turn_id), false);
                }
            }
            OutputEvent::Shutdown => {
                if let Some(ref transport) = self.transport {
                    transport.finish_sleep();
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn abort_turn(&self, turn_id: i64) {
        if let Some(ref bridge) = *self.bridge.read() {
            bridge.push_reply_cancel(turn_id);
        }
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
