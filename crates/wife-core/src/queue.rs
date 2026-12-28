use parking_lot::{Condvar, Mutex};
use std::collections::BinaryHeap;
use std::cmp::Ordering as CmpOrdering;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelToken {
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn is_set(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    pub fn set(&self) {
        self.flag.store(true, Ordering::Release);
    }

    pub fn reset(&self) {
        self.flag.store(false, Ordering::Release);
    }
}

#[derive(Clone)]
struct WaitEntry {
    priority: u8,
    seq: u64,
    cancel: CancelToken,
}

impl PartialEq for WaitEntry {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.seq == other.seq
    }
}
impl Eq for WaitEntry {}
impl PartialOrd for WaitEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}
impl Ord for WaitEntry {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        // BinaryHeap is max-heap; reverse so lowest (priority, seq) comes first.
        (other.priority, other.seq).cmp(&(self.priority, self.seq))
    }
}

struct ActiveJob {
    priority: u8,
    seq: u64,
    cancel: CancelToken,
    replaceable: bool,
    moved: Instant,
}

struct QueueState {
    waiting: BinaryHeap<WaitEntry>,
    active: Option<ActiveJob>,
    reserved: usize,
    closed: bool,
}

#[derive(Clone)]
pub struct InferenceQueue {
    state: Arc<Mutex<QueueState>>,
    cv: Arc<Condvar>,
    seq: Arc<AtomicU64>,
}

pub struct ForegroundGuard {
    queue: InferenceQueue,
}

impl Drop for ForegroundGuard {
    fn drop(&mut self) {
        let mut s = self.queue.state.lock();
        s.reserved = s.reserved.saturating_sub(1);
        self.queue.cv.notify_all();
    }
}

pub struct QueuePermit {
    queue: InferenceQueue,
    seq: u64,
    pub cancel: CancelToken,
}

impl Drop for QueuePermit {
    fn drop(&mut self) {
        let mut s = self.queue.state.lock();
        if s.active.as_ref().map(|a| a.seq) == Some(self.seq) {
            s.active = None;
        }
        self.queue.cv.notify_all();
    }
}

impl Default for InferenceQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl InferenceQueue {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(QueueState {
                waiting: BinaryHeap::new(),
                active: None,
                reserved: 0,
                closed: false,
            })),
            cv: Arc::new(Condvar::new()),
            seq: Arc::new(AtomicU64::new(1)),
        }
    }

    pub fn foreground(&self) -> ForegroundGuard {
        let mut s = self.state.lock();
        s.reserved += 1;
        if let Some(active) = &s.active {
            if active.priority > 0 {
                active.cancel.set();
            }
        }
        ForegroundGuard {
            queue: self.clone(),
        }
    }

    pub fn take(
        &self,
        priority: u8,
        cancel: Option<CancelToken>,
        replaceable: bool,
    ) -> anyhow::Result<QueuePermit> {
        let cancel = cancel.unwrap_or_default();
        let my_seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let entry = WaitEntry {
            priority,
            seq: my_seq,
            cancel: cancel.clone(),
        };

        let mut s = self.state.lock();
        s.waiting.push(entry);
        if let Some(active) = &s.active {
            if (priority <= 1 && priority < active.priority)
                || (priority == 0 && active.replaceable)
            {
                active.cancel.set();
            }
        }

        loop {
            if s.closed || cancel.is_set() {
                let remaining: Vec<_> = s
                    .waiting
                    .drain()
                    .filter(|w| w.seq != my_seq)
                    .collect();
                s.waiting = remaining.into_iter().collect();
                self.cv.notify_all();
                anyhow::bail!("cancelled while queued");
            }

            if let Some(active) = &s.active {
                if (priority <= 1 && priority < active.priority)
                    || (priority == 0 && active.replaceable)
                {
                    active.cancel.set();
                }
            }

            let top_is_mine = s.waiting.peek().map(|w| w.seq) == Some(my_seq);
            let free = s.active.is_none();
            if free && top_is_mine && (priority == 0 || s.reserved == 0) {
                s.waiting.pop();
                s.active = Some(ActiveJob {
                    priority,
                    seq: my_seq,
                    cancel: cancel.clone(),
                    replaceable,
                    moved: Instant::now(),
                });
                return Ok(QueuePermit {
                    queue: self.clone(),
                    seq: my_seq,
                    cancel,
                });
            }

            self.cv.wait_for(&mut s, std::time::Duration::from_millis(20));
        }
    }

    pub fn mark_progress(&self) {
        let mut s = self.state.lock();
        if let Some(active) = &mut s.active {
            active.moved = Instant::now();
        }
    }

    pub fn make_way(&self) {
        let s = self.state.lock();
        if let Some(active) = &s.active {
            if active.priority > 0 || active.replaceable {
                active.cancel.set();
            }
        }
    }

    pub fn is_busy(&self) -> bool {
        let s = self.state.lock();
        s.active.is_some() || !s.waiting.is_empty()
    }

    pub fn active_priority(&self) -> Option<u8> {
        self.state.lock().active.as_ref().map(|a| a.priority)
    }

    pub fn has_non_matching_waiter(&self, token: &CancelToken) -> bool {
        let s = self.state.lock();
        s.waiting.iter().any(|w| !Arc::ptr_eq(&w.cancel.flag, &token.flag))
    }

    pub fn stalled_seconds(&self) -> f64 {
        let s = self.state.lock();
        s.active
            .as_ref()
            .map(|a| a.moved.elapsed().as_secs_f64())
            .unwrap_or(0.0)
    }

    pub fn stop(&self) {
        let mut s = self.state.lock();
        s.closed = true;
        if let Some(active) = &s.active {
            active.cancel.set();
        }
        for w in s.waiting.iter() {
            w.cancel.set();
        }
        self.cv.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    #[test]
    fn test_preemption_waits_for_active_permit_drop() {
        let q = InferenceQueue::new();
        let in_flight = Arc::new(AtomicUsize::new(0));
        let fg_acquired = Arc::new(AtomicBool::new(false));
        let saw_overlap = Arc::new(AtomicBool::new(false));

        let p_bg = q.take(4, None, false).expect("bg permit");
        in_flight.fetch_add(1, Ordering::SeqCst);

        let q_fg = q.clone();
        let in_flight_fg = Arc::clone(&in_flight);
        let fg_acquired_t = Arc::clone(&fg_acquired);
        let saw_overlap_t = Arc::clone(&saw_overlap);
        let fg_thread = std::thread::spawn(move || {
            let _fg = q_fg.foreground();
            let p_fg = q_fg.take(0, None, false).expect("fg permit");
            if in_flight_fg.fetch_add(1, Ordering::SeqCst) != 0 {
                saw_overlap_t.store(true, Ordering::SeqCst);
            }
            fg_acquired_t.store(true, Ordering::SeqCst);
            in_flight_fg.fetch_sub(1, Ordering::SeqCst);
            drop(p_fg);
        });

        // Wait until foreground preemption sets the background cancel token.
        for _ in 0..100 {
            if p_bg.cancel.is_set() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(p_bg.cancel.is_set(), "bg job must be cancelled by priority 0");

        // While bg still holds its permit, fg must NOT acquire a second permit.
        std::thread::sleep(Duration::from_millis(60));
        assert!(
            !fg_acquired.load(Ordering::SeqCst),
            "preempting job must wait until active permit is dropped"
        );
        assert_eq!(in_flight.load(Ordering::SeqCst), 1);

        // Release bg permit and verify fg proceeds without overlap.
        in_flight.fetch_sub(1, Ordering::SeqCst);
        drop(p_bg);
        fg_thread.join().unwrap();
        assert!(fg_acquired.load(Ordering::SeqCst));
        assert!(!saw_overlap.load(Ordering::SeqCst));
        assert_eq!(in_flight.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn test_preempting_replaceable_fg_also_waits_for_drop() {
        let q = InferenceQueue::new();
        let p_early = q.take(0, None, true).expect("replaceable fg permit");
        let acquired = Arc::new(AtomicBool::new(false));
        let acquired_t = Arc::clone(&acquired);
        let q2 = q.clone();

        let t = std::thread::spawn(move || {
            let _p = q2.take(0, None, false).expect("real fg permit");
            acquired_t.store(true, Ordering::SeqCst);
        });

        for _ in 0..100 {
            if p_early.cancel.is_set() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(p_early.cancel.is_set());
        std::thread::sleep(Duration::from_millis(50));
        assert!(!acquired.load(Ordering::SeqCst));

        drop(p_early);
        t.join().unwrap();
        assert!(acquired.load(Ordering::SeqCst));
    }
}
