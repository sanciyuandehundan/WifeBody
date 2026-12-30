//! O(1)-amortized infinite-repeat circuit-breaker shared across foreground
//! dialogue decode (`stream_turn`) and auxiliary/subtitle branch generation.

use std::collections::{HashMap, VecDeque};

const REPEAT_WINDOW: usize = 512;
const REPEAT_FOURGRAM_LIMIT: usize = 16;
const REPEAT_MAX_PERIOD: usize = 16;
const REPEAT_CYCLE_LIMIT: usize = 32;

/// Stops runaway token loops matching `fsm_decode.py`:
/// triggers if any 4-gram occurs >= 16 times within the latest 512 tokens
/// OR any period in `1..=16` repeats >= 32 consecutive cycles.
#[derive(Debug, Clone, Default)]
pub struct RepeatLoopBreaker {
    recent: VecDeque<u32>,
    fourgram_counts: HashMap<[u32; 4], usize>,
}

impl RepeatLoopBreaker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, token: u32) -> bool {
        if self.recent.len() == REPEAT_WINDOW {
            let expired = [
                self.recent[0],
                self.recent[1],
                self.recent[2],
                self.recent[3],
            ];
            if let Some(count) = self.fourgram_counts.get_mut(&expired) {
                *count -= 1;
                if *count == 0 {
                    self.fourgram_counts.remove(&expired);
                }
            }
            self.recent.pop_front();
        }
        self.recent.push_back(token);
        let n = self.recent.len();
        if n >= 4 {
            let gram = [
                self.recent[n - 4],
                self.recent[n - 3],
                self.recent[n - 2],
                self.recent[n - 1],
            ];
            let hits = self.fourgram_counts.entry(gram).or_insert(0);
            *hits += 1;
            if *hits >= REPEAT_FOURGRAM_LIMIT {
                return true;
            }
        }
        self.has_exact_cycle()
    }

    pub fn push_slice(&mut self, tokens: &[u32]) -> bool {
        for &tok in tokens {
            if self.push(tok) {
                return true;
            }
        }
        false
    }

    pub fn has_exact_cycle(&self) -> bool {
        let n = self.recent.len();
        if n < REPEAT_CYCLE_LIMIT {
            return false;
        }
        let last = self.recent[n - 1];
        let max_period = REPEAT_MAX_PERIOD.min(n / REPEAT_CYCLE_LIMIT);
        for period in 1..=max_period {
            if self.recent[n - 1 - period] != last || self.recent[n - 1 - 2 * period] != last {
                continue;
            }
            let total = period * REPEAT_CYCLE_LIMIT;
            let start = n - total;
            let tail_start = n - period;
            let mut matched = true;
            for offset in 0..(total - period) {
                if self.recent[start + offset] != self.recent[tail_start + (offset % period)] {
                    matched = false;
                    break;
                }
            }
            if matched {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fourgram_triggers_at_16_within_512_window_and_expires_old_entries() {
        let mut breaker = RepeatLoopBreaker::new();
        for i in 0..15u32 {
            for tok in [1, 2, 3, 4, 100 + i] {
                assert!(!breaker.push(tok), "unexpected trigger at occurrence {i}");
            }
        }
        for tok in 1000..1512u32 {
            assert!(!breaker.push(tok));
        }
        for i in 0..15u32 {
            for tok in [1, 2, 3, 4, 2000 + i] {
                assert!(!breaker.push(tok), "expired window falsely triggered at {i}");
            }
        }
        assert!(!breaker.push(1));
        assert!(!breaker.push(2));
        assert!(!breaker.push(3));
        assert!(breaker.push(4));
    }

    #[test]
    fn periodic_cycle_breaker_triggers_on_period_2_and_period_5() {
        let mut p2 = RepeatLoopBreaker::new();
        let mut stopped_at = None;
        for step in 0..128u32 {
            let tok = if step % 2 == 0 { 10 } else { 20 };
            if p2.push(tok) {
                stopped_at = Some(step);
                break;
            }
        }
        assert!(stopped_at.is_some(), "period-2 loop must trip breaker");

        let mut p2_exact = RepeatLoopBreaker::new();
        for _ in 0..31 {
            p2_exact.recent.push_back(10);
            p2_exact.recent.push_back(20);
        }
        assert!(!p2_exact.has_exact_cycle());
        p2_exact.recent.push_back(10);
        assert!(!p2_exact.has_exact_cycle());
        p2_exact.recent.push_back(20);
        assert!(p2_exact.has_exact_cycle());

        let mut p5 = RepeatLoopBreaker::new();
        let pattern = [7u32, 8, 9, 11, 13];
        let mut p5_stopped = None;
        for step in 0..256usize {
            if p5.push(pattern[step % pattern.len()]) {
                p5_stopped = Some(step);
                break;
            }
        }
        assert!(p5_stopped.is_some(), "period-5 loop must trip breaker");

        let mut p5_exact = RepeatLoopBreaker::new();
        for _ in 0..31 {
            for &tok in &pattern {
                p5_exact.recent.push_back(tok);
            }
        }
        assert!(!p5_exact.has_exact_cycle());
        for &tok in &pattern[..4] {
            p5_exact.recent.push_back(tok);
            assert!(!p5_exact.has_exact_cycle());
        }
        p5_exact.recent.push_back(pattern[4]);
        assert!(p5_exact.has_exact_cycle());
    }

    #[test]
    fn zero_false_positives_on_normal_non_repeating_sequence() {
        let mut breaker = RepeatLoopBreaker::new();
        for step in 0..2000u32 {
            let tok = if step % 97 == 0 { 42 } else { 10_000 + step };
            assert!(
                !breaker.push(tok),
                "normal sequence must never false-positive at step {step}"
            );
        }
    }
}
