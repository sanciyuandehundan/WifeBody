//! Typed unified output dispatch bus (`OutputBus` / `OutputSink` / `OutputEvent`).
//!
//! Replaces untyped `Bus` + `OutputRegistry` + `ReplySink` with a single deterministic,
//! typed fan-out pipeline shared across `wife-mind`, `wife-services`, and `wife-ui`.

use anyhow::Result;
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Canonical identifier for each plug-and-play output socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputId {
    Voice,
    DesktopUi,
    MobileRelay,
    Tools,
    Addons,
}

impl OutputId {
    pub const ALL: [Self; 5] = [
        Self::Voice,
        Self::DesktopUi,
        Self::MobileRelay,
        Self::Tools,
        Self::Addons,
    ];

    pub const fn health_key(self) -> &'static str {
        match self {
            Self::Voice => "output.voice",
            Self::DesktopUi => "output.desktop_ui",
            Self::MobileRelay => "output.mobile_relay",
            Self::Tools => "output.tools",
            Self::Addons => "output.addons",
        }
    }
}

/// Explicit runtime availability state for every plug-and-play sense, engine, and output socket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", content = "reason", rename_all = "snake_case")]
pub enum CapabilityHealth {
    Active,
    DisabledByUser,
    Unavailable(String),
}

impl CapabilityHealth {
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Active)
    }

    pub fn is_unavailable(&self) -> bool {
        matches!(self, Self::Unavailable(_))
    }

    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self::Unavailable(reason.into())
    }
}

/// Typed routing address for a turn's output delivery.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OutputRoute {
    pub channel: String,
    pub session: String,
}

impl OutputRoute {
    pub fn new(channel: impl Into<String>, session: impl Into<String>) -> Self {
        Self {
            channel: channel.into(),
            session: session.into(),
        }
    }

    pub fn is_desktop(&self) -> bool {
        self.channel.is_empty()
            || matches!(
                self.channel.as_str(),
                "desktop" | "text" | "voice" | "spotlight"
            )
    }
}

/// Typed turn-start control envelope passed on `OutputEvent::TurnStarted`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TurnOutputControl {
    pub emotion: String,
    pub route: OutputRoute,
    pub voiced: bool,
    pub proactive: bool,
    #[serde(default)]
    pub input_is_text: bool,
}

/// Typed resolved `body` directive emitted once a turn's body plan is finalized.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ResolvedBodyDirective {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lr: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sector: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tone: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mood: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pace: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whisper_tail: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pursue: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hand: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hand_act: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oral: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contact: Option<String>,
}

/// Discriminant tag for typed `OutputEvent` subscriptions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OutputEventKind {
    TurnStarted,
    BodyPlan,
    ThoughtDelta,
    VoiceDelta,
    FollowBeatPause,
    SubtitleDelta,
    TurnStreamEnded,
    TurnAborted,
    AiSpeaking,
    ClauseAudioStarted,
    ClauseAudioEnded,
    ReplyAudioDone,
    ToolExecuted,
    AuraShift,
    VoicePartial,
    VoicePendingConfirm,
    VoiceState,
    PerceptionStatus,
    PresentationState,
    Notify,
    ShowSpotlight,
    CapabilityHealthChanged,
    Shutdown,
}

/// Single authoritative typed event stream emitted across all output sockets and UI/audio listeners.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OutputEvent {
    TurnStarted {
        turn_id: i64,
        control: TurnOutputControl,
    },
    BodyPlan {
        turn_id: i64,
        body: ResolvedBodyDirective,
    },
    ThoughtDelta {
        turn_id: i64,
        delta: String,
    },
    VoiceDelta {
        turn_id: i64,
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        kana: Option<String>,
        follow_beat: bool,
    },
    FollowBeatPause {
        turn_id: i64,
        pause_ms: u32,
    },
    SubtitleDelta {
        turn_id: i64,
        text: String,
        voiced: bool,
        is_final: bool,
    },
    TurnStreamEnded {
        turn_id: i64,
        full_text: String,
        voiced: bool,
        subtitle_pending: bool,
    },
    TurnAborted {
        turn_id: i64,
        reason: String,
    },
    AiSpeaking {
        speaking: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        turn_id: Option<i64>,
    },
    ClauseAudioStarted {
        turn_id: i64,
        clause_text: String,
    },
    ClauseAudioEnded {
        turn_id: i64,
        clause_text: String,
    },
    ReplyAudioDone {
        turn_id: i64,
        delivered_text: String,
        status: String,
    },
    ToolExecuted {
        turn_id: i64,
        tool_name: String,
        ok: bool,
        summary: String,
    },
    AuraShift {
        emotion: String,
        intensity: f32,
    },
    VoicePartial {
        utterance_id: u64,
        text: String,
        #[serde(default)]
        is_final: bool,
        #[serde(default)]
        character_id: String,
    },
    VoicePendingConfirm {
        utterance_id: u64,
        text: String,
        #[serde(default)]
        unsure: bool,
        #[serde(default)]
        character_id: String,
    },
    VoiceState {
        listening: bool,
        speaking: bool,
        enrolling: bool,
    },
    PerceptionStatus {
        summary: Value,
    },
    PresentationState {
        payload: Value,
    },
    Notify {
        notice: String,
        payload: Value,
    },
    ShowSpotlight,
    CapabilityHealthChanged {
        capability: String,
        health: CapabilityHealth,
    },
    Shutdown,
}

impl OutputEvent {
    pub const fn kind(&self) -> OutputEventKind {
        match self {
            Self::TurnStarted { .. } => OutputEventKind::TurnStarted,
            Self::BodyPlan { .. } => OutputEventKind::BodyPlan,
            Self::ThoughtDelta { .. } => OutputEventKind::ThoughtDelta,
            Self::VoiceDelta { .. } => OutputEventKind::VoiceDelta,
            Self::FollowBeatPause { .. } => OutputEventKind::FollowBeatPause,
            Self::SubtitleDelta { .. } => OutputEventKind::SubtitleDelta,
            Self::TurnStreamEnded { .. } => OutputEventKind::TurnStreamEnded,
            Self::TurnAborted { .. } => OutputEventKind::TurnAborted,
            Self::AiSpeaking { .. } => OutputEventKind::AiSpeaking,
            Self::ClauseAudioStarted { .. } => OutputEventKind::ClauseAudioStarted,
            Self::ClauseAudioEnded { .. } => OutputEventKind::ClauseAudioEnded,
            Self::ReplyAudioDone { .. } => OutputEventKind::ReplyAudioDone,
            Self::ToolExecuted { .. } => OutputEventKind::ToolExecuted,
            Self::AuraShift { .. } => OutputEventKind::AuraShift,
            Self::VoicePartial { .. } => OutputEventKind::VoicePartial,
            Self::VoicePendingConfirm { .. } => OutputEventKind::VoicePendingConfirm,
            Self::VoiceState { .. } => OutputEventKind::VoiceState,
            Self::PerceptionStatus { .. } => OutputEventKind::PerceptionStatus,
            Self::PresentationState { .. } => OutputEventKind::PresentationState,
            Self::Notify { .. } => OutputEventKind::Notify,
            Self::ShowSpotlight => OutputEventKind::ShowSpotlight,
            Self::CapabilityHealthChanged { .. } => OutputEventKind::CapabilityHealthChanged,
            Self::Shutdown => OutputEventKind::Shutdown,
        }
    }
}

/// Filter selecting which `OutputEvent` variants a subscriber receives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputFilter {
    All,
    Only(Vec<OutputEventKind>),
}

impl OutputFilter {
    pub fn matches(&self, kind: OutputEventKind) -> bool {
        match self {
            Self::All => true,
            Self::Only(kinds) => kinds.contains(&kind),
        }
    }
}

/// Plug-and-play output socket contract consuming typed `OutputEvent`s.
pub trait OutputSink: Send + Sync {
    fn id(&self) -> OutputId;
    fn health(&self) -> CapabilityHealth;
    fn on_event(&self, event: &OutputEvent) -> Result<()>;
    fn abort_turn(&self, turn_id: i64);
}

/// Subscription handle enabling deterministic cleanup on drop or reload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OutputSubscriptionId(pub u64);

pub type OutputCallback = Arc<dyn Fn(&OutputEvent) + Send + Sync>;

struct SubscriberEntry {
    id: OutputSubscriptionId,
    filter: OutputFilter,
    cb: OutputCallback,
}

struct RegisteredSink {
    id: OutputId,
    sink: Arc<dyn OutputSink>,
}

struct OutputBusInner {
    sinks: RwLock<Vec<RegisteredSink>>,
    recorded_health: RwLock<HashMap<OutputId, CapabilityHealth>>,
    subscribers: Mutex<Vec<SubscriberEntry>>,
    next_sub_id: AtomicU64,
    tx: Mutex<Option<mpsc::UnboundedSender<OutputEvent>>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// Unified typed output bus supporting ordered sink fan-out, typed subscriptions,
/// turn abortion across all sockets, and explicit per-sink health reporting.
#[derive(Clone)]
pub struct OutputBus {
    inner: Arc<OutputBusInner>,
}

impl Default for OutputBus {
    fn default() -> Self {
        Self::new()
    }
}

impl OutputBus {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(OutputBusInner {
                sinks: RwLock::new(Vec::new()),
                recorded_health: RwLock::new(HashMap::new()),
                subscribers: Mutex::new(Vec::new()),
                next_sub_id: AtomicU64::new(1),
                tx: Mutex::new(None),
                worker: Mutex::new(None),
            }),
        }
    }

    fn probe_sink_health(id: OutputId, sink: &Arc<dyn OutputSink>) -> CapabilityHealth {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sink.health())) {
            Ok(health) => health,
            Err(_) => {
                tracing::error!(sink = ?id, "output sink panicked during health()");
                CapabilityHealth::unavailable("output sink panicked during health()")
            }
        }
    }

    fn update_health_if_registered(&self, id: OutputId, health: CapabilityHealth) {
        let sinks = self.inner.sinks.read();
        if sinks.iter().any(|entry| entry.id == id) {
            self.inner.recorded_health.write().insert(id, health);
        }
    }

    /// Registers a sink in deterministic fan-out order. Re-registering an existing `OutputId`
    /// replaces it in place while preserving fan-out order.
    pub fn register_sink(&self, sink: Arc<dyn OutputSink>) {
        let id = sink.id();
        let health = Self::probe_sink_health(id, &sink);
        {
            let mut sinks = self.inner.sinks.write();
            if let Some(slot) = sinks.iter_mut().find(|entry| entry.id == id) {
                slot.sink = sink;
            } else {
                sinks.push(RegisteredSink { id, sink });
            }
            self.inner.recorded_health.write().insert(id, health);
        }
    }

    /// Unregisters a sink and records its explicit `Unavailable(reason)` status atomically
    /// under `sinks.write()` -> `recorded_health.write()` lock ordering.
    pub fn unregister_sink(&self, id: OutputId, reason: impl Into<String>) -> bool {
        let mut sinks = self.inner.sinks.write();
        let before = sinks.len();
        sinks.retain(|entry| entry.id != id);
        let removed = sinks.len() < before;
        self.inner
            .recorded_health
            .write()
            .insert(id, CapabilityHealth::unavailable(reason));
        removed
    }

    pub fn registered_sinks(&self) -> Vec<OutputId> {
        self.inner.sinks.read().iter().map(|entry| entry.id).collect()
    }

    pub fn subscribe(&self, filter: OutputFilter, cb: OutputCallback) -> OutputSubscriptionId {
        let id = OutputSubscriptionId(self.inner.next_sub_id.fetch_add(1, Ordering::Relaxed));
        self.inner
            .subscribers
            .lock()
            .push(SubscriberEntry { id, filter, cb });
        id
    }

    pub fn subscribe_kinds(
        &self,
        kinds: &[OutputEventKind],
        cb: OutputCallback,
    ) -> OutputSubscriptionId {
        self.subscribe(OutputFilter::Only(kinds.to_vec()), cb)
    }

    pub fn subscribe_all(&self, cb: OutputCallback) -> OutputSubscriptionId {
        self.subscribe(OutputFilter::All, cb)
    }

    pub fn unsubscribe(&self, sub: OutputSubscriptionId) -> bool {
        let mut guard = self.inner.subscribers.lock();
        let before = guard.len();
        guard.retain(|entry| entry.id != sub);
        guard.len() < before
    }

    pub fn unsubscribe_all(&self, subs: &[OutputSubscriptionId]) {
        if subs.is_empty() {
            return;
        }
        let mut guard = self.inner.subscribers.lock();
        guard.retain(|entry| !subs.contains(&entry.id));
    }

    pub fn subscriber_count(&self) -> usize {
        self.inner.subscribers.lock().len()
    }

    fn notify_subscribers(&self, event: &OutputEvent) {
        let kind = event.kind();
        let callbacks: Vec<(OutputSubscriptionId, OutputCallback)> = {
            let guard = self.inner.subscribers.lock();
            guard
                .iter()
                .filter(|entry| entry.filter.matches(kind))
                .map(|entry| (entry.id, Arc::clone(&entry.cb)))
                .collect()
        };
        for (sub_id, cb) in callbacks {
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(event))).is_err() {
                tracing::error!(
                    sub_id = sub_id.0,
                    kind = ?kind,
                    "output_bus subscriber panicked while handling event"
                );
            }
        }
    }

    /// Synchronously fans out `event` to all registered sinks in registration order, then to
    /// matching typed subscribers. Sink errors or panics are logged explicitly and mark that
    /// sink `Unavailable` without blocking sibling sinks or holding locks across callbacks.
    pub fn emit(&self, event: &OutputEvent) -> Vec<(OutputId, Result<()>)> {
        let sinks: Vec<(OutputId, Arc<dyn OutputSink>)> = self
            .inner
            .sinks
            .read()
            .iter()
            .map(|entry| (entry.id, Arc::clone(&entry.sink)))
            .collect();
        let mut results = Vec::with_capacity(sinks.len());
        for (id, sink) in sinks {
            let outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                sink.on_event(event)
            })) {
                Ok(res) => res,
                Err(_) => {
                    tracing::error!(
                        sink = ?id,
                        kind = ?event.kind(),
                        "output sink panicked during on_event"
                    );
                    Err(anyhow::anyhow!("output sink {id:?} panicked during on_event"))
                }
            };
            match &outcome {
                Ok(()) => {
                    let health = Self::probe_sink_health(id, &sink);
                    self.update_health_if_registered(id, health);
                }
                Err(err) => {
                    tracing::error!(
                        sink = ?id,
                        kind = ?event.kind(),
                        error = %err,
                        "output sink failed during on_event"
                    );
                    self.update_health_if_registered(
                        id,
                        CapabilityHealth::unavailable(err.to_string()),
                    );
                }
            }
            results.push((id, outcome));
        }
        self.notify_subscribers(event);
        results
    }

    /// Enqueues an event onto the background dispatch thread when started, or dispatches inline.
    pub fn post(&self, event: OutputEvent) {
        let tx = self.inner.tx.lock().clone();
        if let Some(sender) = tx {
            let kind = event.kind();
            if let Err(err) = sender.send(event) {
                tracing::error!(
                    kind = ?kind,
                    error = %err,
                    "output_bus background channel closed; dropping event"
                );
            }
        } else {
            let _ = self.emit(&event);
        }
    }

    /// Aborts `turn_id` across every registered sink in deterministic order and notifies
    /// typed subscribers with `OutputEvent::TurnAborted`.
    pub fn abort_turn(&self, turn_id: i64, reason: impl Into<String>) {
        let sinks: Vec<(OutputId, Arc<dyn OutputSink>)> = self
            .inner
            .sinks
            .read()
            .iter()
            .map(|entry| (entry.id, Arc::clone(&entry.sink)))
            .collect();
        for (id, sink) in sinks {
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                sink.abort_turn(turn_id);
            }))
            .is_err()
            {
                tracing::error!(
                    sink = ?id,
                    turn_id,
                    "output sink panicked during abort_turn"
                );
                self.update_health_if_registered(
                    id,
                    CapabilityHealth::unavailable("output sink panicked during abort_turn"),
                );
            }
        }
        let aborted = OutputEvent::TurnAborted {
            turn_id,
            reason: reason.into(),
        };
        self.notify_subscribers(&aborted);
    }

    /// Returns per-sink health in deterministic order (active sinks in registration order,
    /// followed by any unregistered sinks in `OutputId::ALL` order).
    /// Drops `sinks` lock before invoking `sink.health()` so re-entrant health checks never deadlock.
    pub fn health_report(&self) -> Vec<(OutputId, CapabilityHealth)> {
        let sinks: Vec<(OutputId, Arc<dyn OutputSink>)> = self
            .inner
            .sinks
            .read()
            .iter()
            .map(|entry| (entry.id, Arc::clone(&entry.sink)))
            .collect();
        let mut out = Vec::with_capacity(sinks.len());
        for (id, sink) in sinks {
            let current = Self::probe_sink_health(id, &sink);
            let recorded = self.inner.recorded_health.read().get(&id).cloned();
            let health = match recorded {
                Some(CapabilityHealth::Unavailable(reason)) if current.is_active() => {
                    CapabilityHealth::Unavailable(reason)
                }
                _ => current,
            };
            out.push((id, health));
        }
        let recorded = self.inner.recorded_health.read();
        for id in OutputId::ALL {
            if out.iter().any(|(existing, _)| *existing == id) {
                continue;
            }
            if let Some(health) = recorded.get(&id) {
                out.push((id, health.clone()));
            }
        }
        out
    }

    pub fn sink_health(&self, id: OutputId) -> Option<CapabilityHealth> {
        self.health_report()
            .into_iter()
            .find(|(candidate, _)| *candidate == id)
            .map(|(_, health)| health)
    }

    pub fn start(&self) {
        let mut worker_guard = self.inner.worker.lock();
        if worker_guard.is_some() {
            return;
        }
        let (tx, mut rx) = mpsc::unbounded_channel::<OutputEvent>();
        *self.inner.tx.lock() = Some(tx);
        let bus = self.clone();
        let handle = std::thread::Builder::new()
            .name("output_bus".to_string())
            .spawn(move || {
                while let Some(event) = rx.blocking_recv() {
                    let results = bus.emit(&event);
                    for (id, outcome) in results {
                        if let Err(err) = outcome {
                            tracing::warn!(
                                sink = ?id,
                                kind = ?event.kind(),
                                error = %err,
                                "output_bus background dispatch recorded sink failure"
                            );
                        }
                    }
                }
            })
            .expect("failed to spawn output_bus worker");
        *worker_guard = Some(handle);
    }

    pub fn stop(&self) {
        *self.inner.tx.lock() = None;
        if let Some(handle) = self.inner.worker.lock().take() {
            if let Err(err) = handle.join() {
                tracing::error!(?err, "output_bus worker thread panicked during stop join");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::time::Duration;

    struct RecordingSink {
        id: OutputId,
        log: Arc<Mutex<Vec<String>>>,
        aborted: Arc<Mutex<Vec<i64>>>,
        fail_next: AtomicBool,
        health: RwLock<CapabilityHealth>,
    }

    impl RecordingSink {
        fn new(id: OutputId, log: Arc<Mutex<Vec<String>>>) -> Self {
            Self {
                id,
                log,
                aborted: Arc::new(Mutex::new(Vec::new())),
                fail_next: AtomicBool::new(false),
                health: RwLock::new(CapabilityHealth::Active),
            }
        }
    }

    impl OutputSink for RecordingSink {
        fn id(&self) -> OutputId {
            self.id
        }

        fn health(&self) -> CapabilityHealth {
            self.health.read().clone()
        }

        fn on_event(&self, event: &OutputEvent) -> Result<()> {
            if self.fail_next.swap(false, Ordering::SeqCst) {
                anyhow::bail!("simulated sink fault");
            }
            self.log
                .lock()
                .push(format!("{:?}:{:?}", self.id, event.kind()));
            Ok(())
        }

        fn abort_turn(&self, turn_id: i64) {
            self.aborted.lock().push(turn_id);
            self.log
                .lock()
                .push(format!("{:?}:abort:{turn_id}", self.id));
        }
    }

    #[test]
    fn ordered_sink_fanout_and_in_place_replacement() {
        let bus = OutputBus::new();
        let log = Arc::new(Mutex::new(Vec::new()));
        let voice = Arc::new(RecordingSink::new(OutputId::Voice, Arc::clone(&log)));
        let ui = Arc::new(RecordingSink::new(OutputId::DesktopUi, Arc::clone(&log)));
        let mobile = Arc::new(RecordingSink::new(OutputId::MobileRelay, Arc::clone(&log)));

        bus.register_sink(voice);
        bus.register_sink(ui);
        bus.register_sink(mobile);
        assert_eq!(
            bus.registered_sinks(),
            vec![OutputId::Voice, OutputId::DesktopUi, OutputId::MobileRelay]
        );

        let voice_v2 = Arc::new(RecordingSink::new(OutputId::Voice, Arc::clone(&log)));
        bus.register_sink(voice_v2);
        assert_eq!(
            bus.registered_sinks(),
            vec![OutputId::Voice, OutputId::DesktopUi, OutputId::MobileRelay]
        );

        let ev = OutputEvent::VoiceDelta {
            turn_id: 7,
            text: "hello".into(),
            kana: None,
            follow_beat: false,
        };
        let results = bus.emit(&ev);
        assert_eq!(results.len(), 3);
        assert!(results.iter().all(|(_, res)| res.is_ok()));
        assert_eq!(
            *log.lock(),
            vec![
                "Voice:VoiceDelta".to_string(),
                "DesktopUi:VoiceDelta".to_string(),
                "MobileRelay:VoiceDelta".to_string(),
            ]
        );
    }

    #[test]
    fn typed_subscriber_filtering_and_unsubscription() {
        let bus = OutputBus::new();
        let voice_hits = Arc::new(AtomicUsize::new(0));
        let all_hits = Arc::new(AtomicUsize::new(0));

        let v_clone = Arc::clone(&voice_hits);
        let s1 = bus.subscribe_kinds(
            &[OutputEventKind::VoiceDelta, OutputEventKind::AiSpeaking],
            Arc::new(move |_| {
                v_clone.fetch_add(1, Ordering::SeqCst);
            }),
        );
        let a_clone = Arc::clone(&all_hits);
        let s2 = bus.subscribe_all(Arc::new(move |_| {
            a_clone.fetch_add(1, Ordering::SeqCst);
        }));
        assert_eq!(bus.subscriber_count(), 2);

        bus.emit(&OutputEvent::ThoughtDelta {
            turn_id: 1,
            delta: "thinking".into(),
        });
        assert_eq!(voice_hits.load(Ordering::SeqCst), 0);
        assert_eq!(all_hits.load(Ordering::SeqCst), 1);

        bus.emit(&OutputEvent::AiSpeaking {
            speaking: true,
            turn_id: Some(1),
        });
        assert_eq!(voice_hits.load(Ordering::SeqCst), 1);
        assert_eq!(all_hits.load(Ordering::SeqCst), 2);

        assert!(bus.unsubscribe(s1));
        assert!(!bus.unsubscribe(s1));
        bus.emit(&OutputEvent::AiSpeaking {
            speaking: false,
            turn_id: Some(1),
        });
        assert_eq!(voice_hits.load(Ordering::SeqCst), 1);
        assert_eq!(all_hits.load(Ordering::SeqCst), 3);

        bus.unsubscribe_all(&[s2]);
        assert_eq!(bus.subscriber_count(), 0);
    }

    #[test]
    fn abort_turn_fans_out_to_all_sinks_and_notifies_subscribers() {
        let bus = OutputBus::new();
        let log = Arc::new(Mutex::new(Vec::new()));
        let voice = Arc::new(RecordingSink::new(OutputId::Voice, Arc::clone(&log)));
        let ui = Arc::new(RecordingSink::new(OutputId::DesktopUi, Arc::clone(&log)));
        let aborted_turns = Arc::new(Mutex::new(Vec::new()));
        let ab_clone = Arc::clone(&aborted_turns);

        bus.register_sink(Arc::clone(&voice) as Arc<dyn OutputSink>);
        bus.register_sink(Arc::clone(&ui) as Arc<dyn OutputSink>);
        bus.subscribe_kinds(
            &[OutputEventKind::TurnAborted],
            Arc::new(move |ev| {
                if let OutputEvent::TurnAborted { turn_id, reason } = ev {
                    ab_clone.lock().push((*turn_id, reason.clone()));
                }
            }),
        );

        bus.abort_turn(42, "user_barge_in");
        assert_eq!(*voice.aborted.lock(), vec![42]);
        assert_eq!(*ui.aborted.lock(), vec![42]);
        assert_eq!(
            *aborted_turns.lock(),
            vec![(42, "user_barge_in".to_string())]
        );
        assert_eq!(
            *log.lock(),
            vec![
                "Voice:abort:42".to_string(),
                "DesktopUi:abort:42".to_string(),
            ]
        );
    }

    #[test]
    fn health_reporting_tracks_faults_and_unregistration() {
        let bus = OutputBus::new();
        let log = Arc::new(Mutex::new(Vec::new()));
        let voice = Arc::new(RecordingSink::new(OutputId::Voice, Arc::clone(&log)));
        let ui = Arc::new(RecordingSink::new(OutputId::DesktopUi, Arc::clone(&log)));
        bus.register_sink(Arc::clone(&voice) as Arc<dyn OutputSink>);
        bus.register_sink(Arc::clone(&ui) as Arc<dyn OutputSink>);

        assert_eq!(bus.sink_health(OutputId::Voice), Some(CapabilityHealth::Active));
        assert_eq!(
            bus.sink_health(OutputId::DesktopUi),
            Some(CapabilityHealth::Active)
        );

        voice.fail_next.store(true, Ordering::SeqCst);
        let outcomes = bus.emit(&OutputEvent::ShowSpotlight);
        assert!(outcomes[0].1.is_err());
        assert!(outcomes[1].1.is_ok());
        assert!(bus
            .sink_health(OutputId::Voice)
            .is_some_and(|h| h.is_unavailable()));
        assert_eq!(
            bus.sink_health(OutputId::DesktopUi),
            Some(CapabilityHealth::Active)
        );

        // Next successful emit restores active health from sink.health()
        let outcomes2 = bus.emit(&OutputEvent::ShowSpotlight);
        assert!(outcomes2.iter().all(|(_, r)| r.is_ok()));
        assert_eq!(bus.sink_health(OutputId::Voice), Some(CapabilityHealth::Active));

        // Unregistering leaves explicit Unavailable reason
        assert!(bus.unregister_sink(OutputId::DesktopUi, "window_closed"));
        assert_eq!(
            bus.sink_health(OutputId::DesktopUi),
            Some(CapabilityHealth::Unavailable("window_closed".into()))
        );
    }

    #[test]
    fn async_post_and_json_roundtrip() {
        let bus = OutputBus::new();
        let received = Arc::new(Mutex::new(Vec::new()));
        let r_clone = Arc::clone(&received);
        bus.subscribe_kinds(
            &[OutputEventKind::TurnStarted, OutputEventKind::BodyPlan],
            Arc::new(move |ev| {
                r_clone.lock().push(ev.clone());
            }),
        );
        bus.start();

        let started = OutputEvent::TurnStarted {
            turn_id: 9,
            control: TurnOutputControl {
                emotion: "warm".into(),
                route: OutputRoute::new("desktop", "main"),
                voiced: true,
                proactive: false,
                input_is_text: false,
            },
        };
        let body = OutputEvent::BodyPlan {
            turn_id: 9,
            body: ResolvedBodyDirective {
                head: Some("beside".into()),
                tone: Some("whisper".into()),
                whisper_tail: Some(true),
                ..Default::default()
            },
        };
        bus.post(started.clone());
        bus.post(body.clone());

        for _ in 0..100 {
            if received.lock().len() == 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        bus.stop();
        assert_eq!(*received.lock(), vec![started.clone(), body.clone()]);

        let encoded = serde_json::to_string(&started).unwrap();
        let decoded: OutputEvent = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, started);
    }

    struct ReentrantHealthSink {
        id: OutputId,
        bus: OutputBus,
        reentered: AtomicBool,
    }

    impl OutputSink for ReentrantHealthSink {
        fn id(&self) -> OutputId {
            self.id
        }

        fn health(&self) -> CapabilityHealth {
            if !self.reentered.swap(true, Ordering::SeqCst) {
                let _ = self.bus.health_report();
                self.reentered.store(false, Ordering::SeqCst);
            }
            CapabilityHealth::Active
        }

        fn on_event(&self, _event: &OutputEvent) -> Result<()> {
            Ok(())
        }

        fn abort_turn(&self, _turn_id: i64) {}
    }

    struct PanickingSink {
        id: OutputId,
        panic_on_event: bool,
        panic_on_abort: bool,
    }

    impl OutputSink for PanickingSink {
        fn id(&self) -> OutputId {
            self.id
        }

        fn health(&self) -> CapabilityHealth {
            CapabilityHealth::Active
        }

        fn on_event(&self, _event: &OutputEvent) -> Result<()> {
            if self.panic_on_event {
                panic!("boom in on_event");
            }
            Ok(())
        }

        fn abort_turn(&self, _turn_id: i64) {
            if self.panic_on_abort {
                panic!("boom in abort_turn");
            }
        }
    }

    #[test]
    fn reentrant_sink_health_never_deadlocks_during_emit_or_health_report() {
        let bus = OutputBus::new();
        let sink = Arc::new(ReentrantHealthSink {
            id: OutputId::Voice,
            bus: bus.clone(),
            reentered: AtomicBool::new(false),
        });
        bus.register_sink(sink);
        let outcomes = bus.emit(&OutputEvent::ShowSpotlight);
        assert_eq!(outcomes.len(), 1);
        assert!(outcomes[0].1.is_ok());
        assert_eq!(bus.sink_health(OutputId::Voice), Some(CapabilityHealth::Active));
    }

    #[test]
    fn panicking_sinks_in_emit_and_abort_mark_unavailable_without_killing_worker() {
        let bus = OutputBus::new();
        let log = Arc::new(Mutex::new(Vec::new()));
        let bad = Arc::new(PanickingSink {
            id: OutputId::Tools,
            panic_on_event: true,
            panic_on_abort: true,
        });
        let good = Arc::new(RecordingSink::new(OutputId::DesktopUi, Arc::clone(&log)));
        bus.register_sink(bad);
        bus.register_sink(good);

        bus.start();
        bus.post(OutputEvent::ShowSpotlight);
        for _ in 0..100 {
            if !log.lock().is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(*log.lock(), vec!["DesktopUi:ShowSpotlight".to_string()]);
        assert!(bus
            .sink_health(OutputId::Tools)
            .is_some_and(|h| h.is_unavailable()));

        // Worker thread is still alive for subsequent events
        bus.post(OutputEvent::ShowSpotlight);
        for _ in 0..100 {
            if log.lock().len() >= 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(log.lock().len(), 2);
        bus.stop();

        // Register a fresh panicking-on-abort sink and verify abort_turn marks it Unavailable
        let bad_abort = Arc::new(PanickingSink {
            id: OutputId::Addons,
            panic_on_event: false,
            panic_on_abort: true,
        });
        bus.register_sink(bad_abort);
        assert_eq!(
            bus.sink_health(OutputId::Addons),
            Some(CapabilityHealth::Active)
        );
        bus.abort_turn(99, "cancel");
        assert!(bus
            .sink_health(OutputId::Addons)
            .is_some_and(|h| h.is_unavailable()));
    }
}
