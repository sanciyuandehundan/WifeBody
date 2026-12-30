//! Layer 3 (`mind_loop/affective_kernel`): Single authoritative affective state kernel.
//!
//! `AffectiveKernel` is the **SOLE** writer to `BrainClient::set_live_emotion(dim, value)`,
//! `BrainClient::set_cvec_v2_axis_weights`, and `SenseSlotId::HerMood` across the entire runtime.
//!
//! Deterministically fuses:
//! 1. Slow `Emotions` baseline + `lived_attitudes` habituation / subconscious impulses,
//! 2. Fast 20Hz `CerebellumRuntime` affective deltas,
//! and then enforces hard acute clamps (`ThirdPersonPrivacy` -> `aroused = 0.0`, `StopLock` ->
//! `aroused = 0.0`) AFTER fusion so the 20Hz cerebellum can NEVER clobber acute privacy or STOP
//! safety clamps 50 ms later, while `SenseSlotId::HerMood` always carries the complete aggregated
//! multi-emotion vector (never overwritten by a single-element write).

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;
use wife_mind::brain::BrainClient;
use wife_mind::emotion_constants::FeelingId;
use wife_mind::slots::Degree;

use crate::senses::world_state::LiveWorld;

pub const NUM_AFFECTIVE_DIMS: usize = 16;

/// Map canonical emotion name to its 0..15 index in `FeelingId::ALL`.
pub fn affective_dim_index(feeling: &str) -> Option<usize> {
    let low = feeling.trim().to_ascii_lowercase();
    FeelingId::ALL.iter().position(|f| f.as_str() == low)
}

fn feeling_index(id: FeelingId) -> usize {
    FeelingId::ALL
        .iter()
        .position(|&f| f == id)
        .unwrap_or(0)
}

fn intensity_to_degree(val: f32) -> Degree {
    if val >= 0.80 {
        Degree::Extreme
    } else if val >= 0.60 {
        Degree::Very
    } else if val >= 0.35 {
        Degree::Quite
    } else {
        Degree::Slight
    }
}

#[derive(Debug, Clone)]
struct AffectiveState {
    baseline: [f32; NUM_AFFECTIVE_DIMS],
    cerebellum: [f32; NUM_AFFECTIVE_DIMS],
    cerebellum_active: bool,
    published: [f32; NUM_AFFECTIVE_DIMS],
    has_published: bool,
    third_person_privacy_until: f64,
    stop_lock_active: bool,
    last_mood_key: Vec<(FeelingId, Degree)>,
}

impl Default for AffectiveState {
    fn default() -> Self {
        Self {
            baseline: [0.0; NUM_AFFECTIVE_DIMS],
            cerebellum: [0.0; NUM_AFFECTIVE_DIMS],
            cerebellum_active: false,
            published: [0.0; NUM_AFFECTIVE_DIMS],
            has_published: false,
            third_person_privacy_until: f64::NEG_INFINITY,
            stop_lock_active: false,
            last_mood_key: Vec::new(),
        }
    }
}

/// Single authoritative affective state kernel (SOLE writer to `BrainClient::set_live_emotion`
/// and `SenseSlotId::HerMood`).
pub struct AffectiveKernel {
    world: Arc<LiveWorld>,
    brain: Arc<dyn BrainClient>,
    state: Mutex<AffectiveState>,
}

impl AffectiveKernel {
    pub fn new(world: Arc<LiveWorld>, brain: Arc<dyn BrainClient>) -> Self {
        Self {
            world,
            brain,
            state: Mutex::new(AffectiveState::default()),
        }
    }

    /// Replace the slow baseline vector from `Mind::emotions.values(None)`.
    pub fn sync_baseline_emotions(&self, values: &[(String, f64)], at: f64) {
        let mut st = self.state.lock();
        st.baseline = [0.0; NUM_AFFECTIVE_DIMS];
        for (name, val) in values {
            if let Some(dim) = affective_dim_index(name) {
                if val.is_finite() {
                    st.baseline[dim] = (*val as f32).clamp(0.0, 1.0);
                }
            }
        }
        self.recompute_and_publish(&mut st, at);
    }

    /// Apply a single subconscious affective impulse (e.g. Proust recall or `SensoryIntuition`).
    pub fn apply_subconscious_impulse(&self, feeling: &str, value: f32, at: f64) {
        let Some(dim) = affective_dim_index(feeling) else {
            return;
        };
        let mut st = self.state.lock();
        st.baseline[dim] = value.clamp(0.0, 1.0);
        self.recompute_and_publish(&mut st, at);
    }

    /// Apply a batch of subconscious affective updates atomically in one fusion pass.
    pub fn apply_subconscious_batch(&self, updates: &[(&str, f32)], at: f64) {
        let mut st = self.state.lock();
        let mut changed = false;
        for &(feeling, value) in updates {
            if let Some(dim) = affective_dim_index(feeling) {
                st.baseline[dim] = value.clamp(0.0, 1.0);
                changed = true;
            }
        }
        if changed {
            self.recompute_and_publish(&mut st, at);
        }
    }

    /// Ingest the 20Hz smoothed cerebellum affective vector and fuse with baseline + hard clamps.
    pub fn apply_cerebellum_fast(&self, fast_16: &[f32; NUM_AFFECTIVE_DIMS], at: f64) {
        let mut st = self.state.lock();
        for (dst, &src) in st.cerebellum.iter_mut().zip(fast_16.iter()) {
            *dst = if src.is_finite() {
                src.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        st.cerebellum_active = true;
        self.recompute_and_publish(&mut st, at);
    }

    /// Apply 20Hz cerebellum cvec v2 axis weights (`ja_lock`, `anti_assistant`) strictly
    /// through `AffectiveKernel` (SOLE writer to `BrainClient::set_cvec_v2_axis_weights`).
    pub fn apply_cerebellum_cvec_v2_axes(&self, weights: &HashMap<String, f32>) {
        if self.brain.has_cvec_v2_bundle() {
            let _ = self.brain.set_cvec_v2_axis_weights(weights);
        }
    }

    /// Engage hard acute third-person privacy clamp (`aroused = 0.0`, `shy >= 0.75`,
    /// `anxious >= 0.55`) for `hold_secs`. Immune to 20Hz cerebellum overwrites.
    pub fn engage_third_person_privacy(&self, hold_secs: f64, at: f64) {
        let mut st = self.state.lock();
        let until = at + hold_secs.max(1.0);
        if until > st.third_person_privacy_until {
            st.third_person_privacy_until = until;
        }
        let aroused = feeling_index(FeelingId::Aroused);
        let shy = feeling_index(FeelingId::Shy);
        let anxious = feeling_index(FeelingId::Anxious);
        st.baseline[aroused] = 0.0;
        st.baseline[shy] = st.baseline[shy].max(0.75);
        st.baseline[anxious] = st.baseline[anxious].max(0.55);
        self.recompute_and_publish(&mut st, at);
    }

    /// Engage or release hard acute STOP-lock safety clamp (`aroused = 0.0`).
    /// Immune to 20Hz cerebellum overwrites while active.
    pub fn set_stop_lock(&self, active: bool, at: f64) {
        let mut st = self.state.lock();
        st.stop_lock_active = active;
        if active {
            let aroused = feeling_index(FeelingId::Aroused);
            st.baseline[aroused] = 0.0;
        }
        self.recompute_and_publish(&mut st, at);
    }

    /// Reset all affective state to neutral zero (e.g. on session teardown).
    pub fn reset(&self, at: f64) {
        let mut st = self.state.lock();
        *st = AffectiveState::default();
        for dim in 0..NUM_AFFECTIVE_DIMS {
            self.brain.set_live_emotion(dim, 0.0);
        }
        st.has_published = true;
        self.world.record_her_mood(Vec::new(), at);
    }

    /// Return the current fused & clamped 16D live affective vector.
    pub fn snapshot(&self) -> [f32; NUM_AFFECTIVE_DIMS] {
        self.state.lock().published
    }

    /// Returns true if acute third-person privacy clamp is currently active at `now`.
    pub fn is_third_person_clamped(&self, now: f64) -> bool {
        now < self.state.lock().third_person_privacy_until
    }

    /// Returns true if acute STOP-lock clamp is currently active.
    pub fn is_stop_locked(&self) -> bool {
        self.state.lock().stop_lock_active
    }

    fn recompute_and_publish(&self, st: &mut AffectiveState, at: f64) {
        let mut fused = [0.0f32; NUM_AFFECTIVE_DIMS];
        for i in 0..NUM_AFFECTIVE_DIMS {
            let b = st.baseline[i];
            fused[i] = if st.cerebellum_active {
                let blended = 0.60 * b + 0.40 * st.cerebellum[i];
                blended.max(b * 0.85).clamp(0.0, 1.0)
            } else {
                b.clamp(0.0, 1.0)
            };
        }

        // Hard acute safety & privacy clamps applied strictly AFTER fusion so 20Hz cerebellum
        // updates can NEVER clobber them 50 ms later.
        let aroused = feeling_index(FeelingId::Aroused);
        let shy = feeling_index(FeelingId::Shy);
        let anxious = feeling_index(FeelingId::Anxious);

        if st.stop_lock_active {
            fused[aroused] = 0.0;
        }
        if at < st.third_person_privacy_until {
            fused[aroused] = 0.0;
            fused[shy] = fused[shy].max(0.75);
            fused[anxious] = fused[anxious].max(0.55);
        }

        for dim in 0..NUM_AFFECTIVE_DIMS {
            if !st.has_published || (fused[dim] - st.published[dim]).abs() > 1e-4 {
                self.brain.set_live_emotion(dim, fused[dim]);
                st.published[dim] = fused[dim];
            }
        }
        st.has_published = true;

        // Build complete aggregated multi-emotion vector (top 4 active emotions >= 0.25).
        let mut active: Vec<(FeelingId, f32)> = FeelingId::ALL
            .iter()
            .enumerate()
            .filter_map(|(idx, &fid)| {
                let val = fused[idx];
                (val >= 0.25).then_some((fid, val))
            })
            .collect();
        active.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| (a.0 as usize).cmp(&(b.0 as usize)))
        });
        active.truncate(4);
        let moods: Vec<(FeelingId, Degree)> = active
            .into_iter()
            .map(|(fid, val)| (fid, intensity_to_degree(val)))
            .collect();

        if moods != st.last_mood_key {
            st.last_mood_key = moods.clone();
            self.world.record_her_mood(moods, at);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use wife_mind::brain::{AuxRequest, TurnRequest};
    use wife_mind::slots::{SenseSlotId, SlotValue};

    struct SpyBrain {
        emotions: [AtomicU32; NUM_AFFECTIVE_DIMS],
    }

    impl SpyBrain {
        fn new() -> Self {
            Self {
                emotions: std::array::from_fn(|_| AtomicU32::new(0.0f32.to_bits())),
            }
        }

        fn read_dim(&self, fid: FeelingId) -> f32 {
            f32::from_bits(self.emotions[feeling_index(fid)].load(Ordering::Acquire))
        }
    }

    impl BrainClient for SpyBrain {
        fn set_live_emotion(&self, dim: usize, value: f32) {
            if dim < NUM_AFFECTIVE_DIMS {
                self.emotions[dim].store(value.to_bits(), Ordering::Release);
            }
        }

        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            _on_piece: &mut dyn FnMut(&str),
        ) -> Result<(), String> {
            Ok(())
        }

        fn adapter_call(&self, _req: &AuxRequest, _cancel: &AtomicBool) -> Result<String, String> {
            Ok(String::new())
        }

        fn base_call(&self, _req: &AuxRequest, _cancel: &AtomicBool) -> Result<String, String> {
            Ok(String::new())
        }
    }

    #[test]
    fn cerebellum_20hz_delta_can_never_clobber_third_person_privacy_or_stop_lock_clamps() {
        let world = Arc::new(LiveWorld::new());
        let brain = Arc::new(SpyBrain::new());
        let kernel = AffectiveKernel::new(Arc::clone(&world), Arc::clone(&brain) as Arc<dyn BrainClient>);

        // 1. Baseline has high aroused; engaging third-person privacy clamps aroused=0.0 immediately.
        kernel.apply_subconscious_impulse("aroused", 0.90, 100.0);
        assert!(brain.read_dim(FeelingId::Aroused) > 0.85);

        kernel.engage_third_person_privacy(120.0, 101.0);
        assert_eq!(brain.read_dim(FeelingId::Aroused), 0.0);
        assert!(brain.read_dim(FeelingId::Shy) >= 0.75);
        assert!(brain.read_dim(FeelingId::Anxious) >= 0.55);

        // 2. 50 ms later, 20Hz cerebellum pushes aroused=0.99 -> MUST remain hard-clamped at 0.0!
        let mut fast = [0.0f32; NUM_AFFECTIVE_DIMS];
        fast[feeling_index(FeelingId::Aroused)] = 0.99;
        kernel.apply_cerebellum_fast(&fast, 101.05);
        assert_eq!(
            brain.read_dim(FeelingId::Aroused),
            0.0,
            "20Hz cerebellum MUST NEVER clobber ThirdPersonPrivacy aroused=0.0 clamp"
        );

        // 3. Even after privacy window expires, StopLock keeps aroused hard-clamped at 0.0!
        kernel.set_stop_lock(true, 300.0);
        kernel.apply_cerebellum_fast(&fast, 300.05);
        assert_eq!(
            brain.read_dim(FeelingId::Aroused),
            0.0,
            "20Hz cerebellum MUST NEVER clobber StopLock aroused=0.0 clamp"
        );
    }

    #[test]
    fn her_mood_slot_carries_complete_aggregated_multi_emotion_vector() {
        let world = Arc::new(LiveWorld::new());
        let brain = Arc::new(SpyBrain::new());
        let kernel = AffectiveKernel::new(Arc::clone(&world), Arc::clone(&brain) as Arc<dyn BrainClient>);

        kernel.apply_subconscious_impulse("shy", 0.82, 50.0);
        kernel.apply_subconscious_impulse("anxious", 0.62, 50.1);
        kernel.apply_subconscious_impulse("happy", 0.45, 50.2);

        match world.get_sense_value(SenseSlotId::HerMood, 50.5) {
            Some(SlotValue::HerMood(moods)) => {
                assert_eq!(moods.len(), 3, "HerMood must aggregate all active emotions, not overwrite with 1");
                assert_eq!(moods[0], (FeelingId::Shy, Degree::Extreme));
                assert_eq!(moods[1], (FeelingId::Anxious, Degree::Very));
                assert_eq!(moods[2], (FeelingId::Happy, Degree::Quite));
            }
            other => panic!("expected aggregated HerMood, got {other:?}"),
        }
    }
}
