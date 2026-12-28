use parking_lot::Mutex;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Topic {
    VoicePartial,
    VoicePendingConfirm,
    VoiceState,
    AiSpeaking,
    Reply,
    ReplyCancel,
    ReplyClauseEnd,
    ReplyAudioDone,
    Thought,
    Presentation,
    Perception,
    Notify,
    ShowSpotlight,
    Shutdown,
}

impl Topic {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VoicePartial => "user.voice.partial",
            Self::VoicePendingConfirm => "user.voice.pending_confirm",
            Self::VoiceState => "user.voice.state",
            Self::AiSpeaking => "ai.speaking",
            Self::Reply => "ai.reply",
            Self::ReplyCancel => "ai.reply.cancel",
            Self::ReplyClauseEnd => "ai.reply.clause_end",
            Self::ReplyAudioDone => "ai.reply.audio_done",
            Self::Thought => "ai.thought",
            Self::Presentation => "ui.presentation",
            Self::Perception => "perception",
            Self::Notify => "ui.notify",
            Self::ShowSpotlight => "ui.spotlight",
            Self::Shutdown => "system.shutdown",
        }
    }
}

pub type Callback = Arc<dyn Fn(&Value) + Send + Sync>;

/// Subscription handle allowing precise removal during shutdown or hot reload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubscriptionId {
    pub topic: Topic,
    pub id: u64,
}

struct BusInner {
    subscribers: Mutex<HashMap<Topic, Vec<(u64, Callback)>>>,
    next_sub_id: AtomicU64,
    tx: Mutex<Option<mpsc::UnboundedSender<(Topic, Value)>>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

#[derive(Clone)]
pub struct Bus {
    inner: Arc<BusInner>,
}

impl Default for Bus {
    fn default() -> Self {
        Self::new()
    }
}

impl Bus {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(BusInner {
                subscribers: Mutex::new(HashMap::new()),
                next_sub_id: AtomicU64::new(1),
                tx: Mutex::new(None),
                worker: Mutex::new(None),
            }),
        }
    }

    /// Registers a subscriber and returns its `SubscriptionId`.
    pub fn subscribe(&self, topic: Topic, cb: Callback) -> SubscriptionId {
        let id = self.inner.next_sub_id.fetch_add(1, Ordering::Relaxed);
        self.inner
            .subscribers
            .lock()
            .entry(topic)
            .or_default()
            .push((id, cb));
        SubscriptionId { topic, id }
    }

    pub fn on(&self, topic: Topic, cb: Callback) {
        let _ = self.subscribe(topic, cb);
    }

    /// Removes a single subscription; returns whether it existed.
    pub fn unsubscribe(&self, sub: SubscriptionId) -> bool {
        let mut guard = self.inner.subscribers.lock();
        if let Some(list) = guard.get_mut(&sub.topic) {
            let before = list.len();
            list.retain(|(id, _)| *id != sub.id);
            return list.len() < before;
        }
        false
    }

    /// Removes a batch of subscriptions.
    pub fn unsubscribe_all(&self, subs: &[SubscriptionId]) {
        if subs.is_empty() {
            return;
        }
        let mut guard = self.inner.subscribers.lock();
        for sub in subs {
            if let Some(list) = guard.get_mut(&sub.topic) {
                list.retain(|(id, _)| *id != sub.id);
            }
        }
    }

    pub fn subscriber_count(&self, topic: Topic) -> usize {
        self.inner
            .subscribers
            .lock()
            .get(&topic)
            .map(Vec::len)
            .unwrap_or(0)
    }

    pub fn emit(&self, topic: Topic, data: Value) {
        let callbacks: Vec<Callback> = {
            let guard = self.inner.subscribers.lock();
            guard
                .get(&topic)
                .map(|v| v.iter().map(|(_, cb)| Arc::clone(cb)).collect())
                .unwrap_or_default()
        };
        for cb in callbacks {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(&data)));
        }
    }

    pub fn post(&self, topic: Topic, data: Value) {
        let tx = self.inner.tx.lock().clone();
        if let Some(sender) = tx {
            let _ = sender.send((topic, data));
        } else {
            self.emit(topic, data);
        }
    }

    pub fn start(&self) {
        let mut worker_guard = self.inner.worker.lock();
        if worker_guard.is_some() {
            return;
        }
        let (tx, mut rx) = mpsc::unbounded_channel::<(Topic, Value)>();
        *self.inner.tx.lock() = Some(tx);
        let bus = self.clone();
        let handle = std::thread::Builder::new()
            .name("bus".to_string())
            .spawn(move || {
                while let Some((topic, data)) = rx.blocking_recv() {
                    bus.emit(topic, data);
                }
            })
            .expect("failed to spawn bus worker");
        *worker_guard = Some(handle);
    }

    pub fn stop(&self) {
        *self.inner.tx.lock() = None;
        if let Some(handle) = self.inner.worker.lock().take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn test_bus_subscribe_and_unsubscribe_prevents_duplicates() {
        let bus = Bus::new();
        let c1 = Arc::new(AtomicUsize::new(0));
        let c2 = Arc::new(AtomicUsize::new(0));
        let c1_cb = Arc::clone(&c1);
        let c2_cb = Arc::clone(&c2);

        let s1 = bus.subscribe(
            Topic::Notify,
            Arc::new(move |_| {
                c1_cb.fetch_add(1, Ordering::SeqCst);
            }),
        );
        let s2 = bus.subscribe(
            Topic::Notify,
            Arc::new(move |_| {
                c2_cb.fetch_add(1, Ordering::SeqCst);
            }),
        );
        assert_eq!(bus.subscriber_count(Topic::Notify), 2);

        bus.emit(Topic::Notify, json!({"n": 1}));
        assert_eq!(c1.load(Ordering::SeqCst), 1);
        assert_eq!(c2.load(Ordering::SeqCst), 1);

        assert!(bus.unsubscribe(s1));
        assert!(!bus.unsubscribe(s1));
        assert_eq!(bus.subscriber_count(Topic::Notify), 1);

        bus.emit(Topic::Notify, json!({"n": 2}));
        assert_eq!(c1.load(Ordering::SeqCst), 1);
        assert_eq!(c2.load(Ordering::SeqCst), 2);

        bus.unsubscribe_all(&[s2]);
        assert_eq!(bus.subscriber_count(Topic::Notify), 0);
    }
}
