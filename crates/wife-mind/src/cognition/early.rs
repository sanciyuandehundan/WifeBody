use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::Value;

pub const GIVE_UP: f64 = 120.0;

#[derive(Debug, Clone)]
pub enum EarlyPiece {
    Piece(String),
    End,
    Error(String),
}

pub struct Early {
    pub utterance_id: Option<i64>,
    pub text: String,
    pub at: Mutex<Option<f64>>,
    pub body_context: Mutex<Option<Value>>,
    pub request: Mutex<Option<(Vec<(String, String)>, Value)>>,
    pub claimed: AtomicBool,
    pub held: AtomicBool,
    pub cancel: Arc<AtomicBool>,
    pub started: Instant,
    built_lock: (Mutex<bool>, Condvar),
    ended: Mutex<String>,
    piece_count: AtomicUsize,
    tx: Sender<EarlyPiece>,
    rx: Mutex<Option<Receiver<EarlyPiece>>>,
}

impl Early {
    pub fn new(utterance_id: Option<i64>, text: &str) -> Arc<Self> {
        let (tx, rx) = mpsc::channel();
        Arc::new(Self {
            utterance_id,
            text: text.to_string(),
            at: Mutex::new(None),
            body_context: Mutex::new(None),
            request: Mutex::new(None),
            claimed: AtomicBool::new(false),
            held: AtomicBool::new(false),
            cancel: Arc::new(AtomicBool::new(false)),
            started: Instant::now(),
            built_lock: (Mutex::new(false), Condvar::new()),
            ended: Mutex::new(String::new()),
            piece_count: AtomicUsize::new(0),
            tx,
            rx: Mutex::new(Some(rx)),
        })
    }

    pub fn ended_reason(&self) -> String {
        self.ended.lock().clone()
    }

    pub fn mark_built(&self) {
        let (m, cv) = &self.built_lock;
        *m.lock() = true;
        cv.notify_all();
    }

    pub fn wait_built(&self, timeout: Duration) -> bool {
        let (m, cv) = &self.built_lock;
        let mut guard = m.lock();
        let deadline = Instant::now() + timeout;
        while !*guard {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() || cv.wait_for(&mut guard, remaining).timed_out() {
                return *guard;
            }
        }
        true
    }

    pub fn push_piece(&self, piece: EarlyPiece) {
        if matches!(piece, EarlyPiece::Piece(_)) {
            self.piece_count.fetch_add(1, Ordering::Relaxed);
        }
        let _ = self.tx.send(piece);
    }

    pub fn drop_with(&self, reason: &str) {
        let mut ended = self.ended.lock();
        if !ended.is_empty() {
            return;
        }
        *ended = reason.to_string();
        self.cancel.store(true, Ordering::SeqCst);
        wife_core::performance::record(
            "early_dropped",
            serde_json::json!({
                "utterance_id": self.utterance_id,
                "reason": reason.chars().take(64).collect::<String>(),
                "duration_ms": self.started.elapsed().as_secs_f64() * 1000.0,
            })
            .as_object()
            .cloned()
            .unwrap_or_default(),
        );
    }

    pub fn take_if_match(
        &self,
        messages: &[(String, String)],
        params: &Value,
        wait: Duration,
    ) -> Option<Receiver<EarlyPiece>> {
        if !self.wait_built(wait) {
            self.drop_with("late");
            return None;
        }
        let why = {
            let mut ended = self.ended.lock();
            if !ended.is_empty() {
                return None;
            }
            let req = self.request.lock();
            let same_msg = req.as_ref().map(|(m, _)| m == messages).unwrap_or(false);
            let same_params = req.as_ref().map(|(_, p)| p == params).unwrap_or(false);
            if !same_msg {
                "messages_changed"
            } else if !same_params {
                "params_changed"
            } else {
                *ended = "used".to_string();
                ""
            }
        };
        if !why.is_empty() {
            self.drop_with(why);
            return None;
        }
        wife_core::performance::record(
            "early_used",
            serde_json::json!({
                "utterance_id": self.utterance_id,
                "duration_ms": self.started.elapsed().as_secs_f64() * 1000.0,
                "tokens": self.piece_count.load(Ordering::Relaxed),
            })
            .as_object()
            .cloned()
            .unwrap_or_default(),
        );
        self.rx.lock().take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_built_honors_deadline_until_marked() {
        let e = Early::new(None, "hi");
        let t0 = Instant::now();
        assert!(!e.wait_built(Duration::from_millis(40)));
        assert!(t0.elapsed() >= Duration::from_millis(30));

        let e2 = Early::new(None, "hello");
        let e2_bg = Arc::clone(&e2);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            e2_bg.mark_built();
        });
        assert!(e2.wait_built(Duration::from_millis(500)));
    }
}
