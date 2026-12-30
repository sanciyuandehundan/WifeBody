//! Layer 3 (`mind_loop/affective_kernel`): Single authoritative affective state kernel.
//!
//! `AffectiveKernel` is the **SOLE** writer to `BrainClient::set_live_emotion(dim, value)`,
//! `BrainClient::set_cvec_v2_axis_weights`, and `SenseSlotId::HerMood` across the entire runtime.
//!
//! All 16 dimensions are indexed EXCLUSIVELY by `wife_mind::steering::CANONICAL_EMOTIONS_16`
//! (identical to `wife_infer::qwen4_runner::W4CV_ORDER`:
//! `0=love, 1=longing, 2=happy, 3=shy, 4=excited, 5=relaxed, 6=aroused, 7=aggrieved,
//! 8=worried, 9=anxious, 10=scared, 11=sad, 12=frustrated, 13=sleepy, 14=puzzled, 15=angry`).
//!
//! Deterministically fuses:
//! 1. Slow `Emotions` baseline + `RelationshipState::love_substrate` (dim 0 `"love"`),
//! 2. Subconscious impulses (`lived_attitudes` habituation / Proust recall / `SensoryIntuition`),
//! 3. Fast 20Hz `CerebellumRuntime` affective deltas,
//! enforces hard acute clamps (`ThirdPersonPrivacy` -> `aroused = 0.0`, `shy >= 0.75`,
//! `anxious >= 0.55`; `StopLock` -> `aroused = 0.0` AND `love = 0.0`) strictly AFTER fusion,
//! and applies per-unit `.w4cv` scaling + `total_l1_cap` before committing to GPU
//! `EmotionStateLink` via `BrainClient::set_live_emotion(dim, scaled_weight)`.

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;
use wife_mind::brain::{BrainClient, Mind};
use wife_mind::emotion_constants::FeelingId;
use wife_mind::emotions::SomaticState;
use wife_mind::relationship::RelationshipState;
use wife_mind::slots::Degree;
use wife_mind::steering::{
    self, ControlVectorEntry, ControlVectorScale, CANONICAL_EMOTIONS_16,
};

use crate::senses::world_state::LiveWorld;

pub const NUM_AFFECTIVE_DIMS: usize = CANONICAL_EMOTIONS_16.len();
pub const DIM_LOVE: usize = 0;
pub const DIM_SHY: usize = 3;
pub const DIM_AROUSED: usize = 6;
pub const DIM_ANXIOUS: usize = 9;
/// Exponential half-life (seconds) for transient subconscious impulses when no turn clears them.
pub const SUBCONSCIOUS_HALF_LIFE_SECS: f64 = 120.0;
const SUBCONSCIOUS_PRUNE_EPS: f32 = 1e-4;

/// Map any canonical or localized emotion name to its 0..15 index in `CANONICAL_EMOTIONS_16`
/// (identical to `wife_infer::qwen4_runner::W4CV_ORDER`).
pub fn affective_dim_index(feeling: &str) -> Option<usize> {
    steering::emotion_dim_index(feeling)
}

/// Default canonical 16D steering control-vector table when a brain manifest does not override it.
pub fn default_steering_table() -> Vec<ControlVectorEntry> {
    CANONICAL_EMOTIONS_16
        .iter()
        .enumerate()
        .map(|(i, name)| ControlVectorEntry {
            emotion: (*name).to_string(),
            index: Some(i),
            per_unit: 1.5,
            max: 3.0,
        })
        .collect()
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
    subconscious: [(f32, f64); NUM_AFFECTIVE_DIMS],
    cerebellum: [f32; NUM_AFFECTIVE_DIMS],
    cerebellum_active: bool,
    published: [f32; NUM_AFFECTIVE_DIMS],
    published_scales: [f32; NUM_AFFECTIVE_DIMS],
    has_published: bool,
    third_person_privacy_until: f64,
    stop_lock_active: bool,
    last_mood_key: Vec<(FeelingId, Degree)>,
}

impl Default for AffectiveState {
    fn default() -> Self {
        Self {
            baseline: [0.0; NUM_AFFECTIVE_DIMS],
            subconscious: [(0.0, f64::NEG_INFINITY); NUM_AFFECTIVE_DIMS],
            cerebellum: [0.0; NUM_AFFECTIVE_DIMS],
            cerebellum_active: false,
            published: [0.0; NUM_AFFECTIVE_DIMS],
            published_scales: [0.0; NUM_AFFECTIVE_DIMS],
            has_published: false,
            third_person_privacy_until: f64::NEG_INFINITY,
            stop_lock_active: false,
            last_mood_key: Vec::new(),
        }
    }
}

/// Single authoritative affective state kernel (SOLE writer to `BrainClient::set_live_emotion`,
/// `BrainClient::set_cvec_v2_axis_weights`, and `SenseSlotId::HerMood`).
pub struct AffectiveKernel {
    world: Arc<LiveWorld>,
    brain: Arc<dyn BrainClient>,
    cvec_table: Vec<ControlVectorEntry>,
    total_l1_cap: Option<f64>,
    state: Mutex<AffectiveState>,
}

impl AffectiveKernel {
    pub fn new(world: Arc<LiveWorld>, brain: Arc<dyn BrainClient>) -> Self {
        Self::with_steering(
            world,
            brain,
            default_steering_table(),
            Some(steering::default_total_l1_cap()),
        )
    }

    pub fn with_steering(
        world: Arc<LiveWorld>,
        brain: Arc<dyn BrainClient>,
        cvec_table: Vec<ControlVectorEntry>,
        total_l1_cap: Option<f64>,
    ) -> Self {
        let table = if cvec_table.is_empty() {
            default_steering_table()
        } else {
            cvec_table
        };
        let cap = total_l1_cap.or_else(|| Some(steering::default_total_l1_cap()));
        Self {
            world,
            brain,
            cvec_table: table,
            total_l1_cap: cap,
            state: Mutex::new(AffectiveState::default()),
        }
    }

    /// Replace the slow baseline vector from `(emotion_name, value)` pairs (indexed via
    /// canonical 16D `W4CV_ORDER`, including dim 0 `"love"`).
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

    /// Sync slow baseline emotions + `RelationshipState::love_substrate` (dim 0 `"love"`)
    /// from the live `Mind` while preserving any active subconscious impulse and hard clamps.
    pub fn sync_from_mind(&self, mind: &Mind, stage_override: Option<u8>, at: f64) {
        let feelings = Self::collect_mind_feelings(mind, stage_override, at);
        let mut st = self.state.lock();
        Self::write_baseline_map(&mut st, &feelings);
        self.recompute_and_publish(&mut st, at);
    }

    /// Post-turn baseline sync after DB emotions/relationship state have been updated:
    /// clears transient pre-turn subconscious impulses and commits the fresh baseline + clamps.
    pub fn sync_post_turn_from_mind(&self, mind: &Mind, stage_override: Option<u8>, at: f64) {
        let feelings = Self::collect_mind_feelings(mind, stage_override, at);
        let mut st = self.state.lock();
        st.subconscious = [(0.0, f64::NEG_INFINITY); NUM_AFFECTIVE_DIMS];
        Self::write_baseline_map(&mut st, &feelings);
        self.recompute_and_publish(&mut st, at);
    }

    fn collect_mind_feelings(
        mind: &Mind,
        stage_override: Option<u8>,
        at: f64,
    ) -> HashMap<String, f64> {
        let tz_offset = mind.tz.local_minus_utc();
        let rel = RelationshipState::load(&mind.db);
        let stage = rel.effective_stage(stage_override);
        let mut feelings = mind
            .emotions
            .values_for_stage_with_tz(stage, Some(at), tz_offset);
        let mut somatic = SomaticState::load(&mind.db);
        somatic.decay_with_tz(at, tz_offset);
        let caring_warmth = feelings
            .get("longing")
            .copied()
            .unwrap_or(0.0)
            .max(feelings.get("happy").copied().unwrap_or(0.0));
        let love = rel.love_substrate(stage_override, at, somatic.afterglow, caring_warmth);
        feelings.insert("love".to_string(), love);
        feelings
    }

    fn write_baseline_map(st: &mut AffectiveState, feelings: &HashMap<String, f64>) {
        st.baseline = [0.0; NUM_AFFECTIVE_DIMS];
        for (name, &val) in feelings {
            if let Some(dim) = affective_dim_index(name) {
                if val.is_finite() {
                    st.baseline[dim] = (val as f32).clamp(0.0, 1.0);
                }
            }
        }
    }

    /// Apply a single subconscious affective impulse (e.g. Proust recall or `SensoryIntuition`).
    pub fn apply_subconscious_impulse(&self, feeling: &str, value: f32, at: f64) {
        let Some(dim) = affective_dim_index(feeling) else {
            return;
        };
        let mut st = self.state.lock();
        st.subconscious[dim] = (value.clamp(0.0, 1.0), at);
        self.recompute_and_publish(&mut st, at);
    }

    /// Apply a batch of subconscious affective updates atomically in one fusion pass.
    pub fn apply_subconscious_batch(&self, updates: &[(&str, f32)], at: f64) {
        let mut st = self.state.lock();
        let mut changed = false;
        for &(feeling, value) in updates {
            if let Some(dim) = affective_dim_index(feeling) {
                st.subconscious[dim] = (value.clamp(0.0, 1.0), at);
                changed = true;
            }
        }
        if changed {
            self.recompute_and_publish(&mut st, at);
        }
    }

    /// Ingest the 20Hz smoothed cerebellum affective vector (`W4CV_ORDER` 16D) and fuse with
    /// baseline + hard clamps before writing L1-capped scaled weights to the GPU.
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
        st.baseline[DIM_AROUSED] = 0.0;
        st.subconscious[DIM_AROUSED] = (0.0, f64::NEG_INFINITY);
        self.recompute_and_publish(&mut st, at);
    }

    /// Engage or release hard acute STOP-lock safety clamp (`aroused = 0.0` AND `love = 0.0`).
    /// Immune to 20Hz cerebellum overwrites while active.
    pub fn set_stop_lock(&self, active: bool, at: f64) {
        let mut st = self.state.lock();
        st.stop_lock_active = active;
        if active {
            st.baseline[DIM_AROUSED] = 0.0;
            st.subconscious[DIM_AROUSED] = (0.0, f64::NEG_INFINITY);
            st.baseline[DIM_LOVE] = 0.0;
            st.subconscious[DIM_LOVE] = (0.0, f64::NEG_INFINITY);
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

    /// Return the current fused & clamped 16D live affective vector (`[0.0, 1.0]`, `W4CV_ORDER`).
    pub fn snapshot(&self) -> [f32; NUM_AFFECTIVE_DIMS] {
        self.state.lock().published
    }

    /// Return the exact L1-capped scaled steering weights currently committed to GPU
    /// `EmotionStateLink` (`W4CV_ORDER` 16D).
    pub fn published_scales(&self) -> [f32; NUM_AFFECTIVE_DIMS] {
        self.state.lock().published_scales
    }

    /// Observational snapshot of currently committed steering scales indexed by `cvec_table` entry.
    pub fn published_control_vectors(&self) -> Vec<ControlVectorScale> {
        let scales = self.published_scales();
        self.cvec_table
            .iter()
            .enumerate()
            .filter_map(|(id, entry)| {
                let dim = affective_dim_index(&entry.emotion)?;
                let scale = scales[dim];
                (scale.abs() > 1e-6).then_some(ControlVectorScale { id, scale })
            })
            .collect()
    }

    /// Returns true if acute third-person privacy clamp is currently active at `now`.
    pub fn is_third_person_clamped(&self, now: f64) -> bool {
        now < self.state.lock().third_person_privacy_until
    }

    /// Returns true if acute STOP-lock clamp is currently active.
    pub fn is_stop_locked(&self) -> bool {
        self.state.lock().stop_lock_active
    }

    fn compute_scaled_steering(
        &self,
        fused: &[f32; NUM_AFFECTIVE_DIMS],
    ) -> [f32; NUM_AFFECTIVE_DIMS] {
        let mut feelings = HashMap::with_capacity(NUM_AFFECTIVE_DIMS);
        for (dim, &name) in CANONICAL_EMOTIONS_16.iter().enumerate() {
            let val = f64::from(fused[dim]);
            if val > 0.0 && val.is_finite() {
                feelings.insert(name.to_string(), val);
            }
        }
        let mut scaled = [0.0f32; NUM_AFFECTIVE_DIMS];
        for cv in steering::vectors_with_cap(&feelings, &self.cvec_table, self.total_l1_cap) {
            if let Some(dim) = self
                .cvec_table
                .get(cv.id)
                .and_then(|entry| affective_dim_index(&entry.emotion))
            {
                scaled[dim] = cv.scale;
            }
        }
        scaled
    }

    fn recompute_and_publish(&self, st: &mut AffectiveState, at: f64) {
        let mut fused = [0.0f32; NUM_AFFECTIVE_DIMS];
        for i in 0..NUM_AFFECTIVE_DIMS {
            let (raw_sub, recorded_at) = st.subconscious[i];
            let decayed_sub = if raw_sub > 0.0 && raw_sub.is_finite() {
                if at.is_finite() && recorded_at.is_finite() && at > recorded_at {
                    let dt = at - recorded_at;
                    let factor = 0.5_f64.powf(dt / SUBCONSCIOUS_HALF_LIFE_SECS) as f32;
                    let val = (raw_sub * factor).clamp(0.0, 1.0);
                    if val < SUBCONSCIOUS_PRUNE_EPS {
                        st.subconscious[i] = (0.0, f64::NEG_INFINITY);
                        0.0
                    } else {
                        val
                    }
                } else {
                    raw_sub.clamp(0.0, 1.0)
                }
            } else {
                0.0
            };
            let b = st.baseline[i].max(decayed_sub);
            fused[i] = if st.cerebellum_active {
                let blended = 0.60 * b + 0.40 * st.cerebellum[i];
                blended.max(b * 0.85).clamp(0.0, 1.0)
            } else {
                b.clamp(0.0, 1.0)
            };
        }

        // Hard acute safety & privacy clamps applied strictly AFTER fusion so 20Hz cerebellum
        // updates can NEVER clobber them 50 ms later.
        if st.stop_lock_active {
            fused[DIM_AROUSED] = 0.0;
            fused[DIM_LOVE] = 0.0;
        }
        if at < st.third_person_privacy_until {
            fused[DIM_AROUSED] = 0.0;
            fused[DIM_SHY] = fused[DIM_SHY].max(0.75);
            fused[DIM_ANXIOUS] = fused[DIM_ANXIOUS].max(0.55);
        }

        let mut scaled = self.compute_scaled_steering(&fused);
        if st.stop_lock_active {
            scaled[DIM_AROUSED] = 0.0;
            scaled[DIM_LOVE] = 0.0;
        }
        if at < st.third_person_privacy_until {
            scaled[DIM_AROUSED] = 0.0;
        }

        for dim in 0..NUM_AFFECTIVE_DIMS {
            if !st.has_published || (scaled[dim] - st.published_scales[dim]).abs() > 1e-4 {
                self.brain.set_live_emotion(dim, scaled[dim]);
                st.published_scales[dim] = scaled[dim];
            }
        }
        st.published = fused;
        st.has_published = true;

        // Build complete aggregated multi-emotion vector (top 4 active emotions >= 0.25)
        // looking up each FeelingId via canonical 16D W4CV_ORDER (never FeelingId::ALL position!).
        let mut active: Vec<(FeelingId, f32)> = FeelingId::ALL
            .iter()
            .filter_map(|&fid| {
                let dim = affective_dim_index(fid.as_str())?;
                let val = fused[dim];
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

        fn read_raw_dim(&self, dim: usize) -> f32 {
            f32::from_bits(self.emotions[dim].load(Ordering::Acquire))
        }

        fn read_emotion(&self, name: &str) -> f32 {
            let dim = affective_dim_index(name).expect("canonical emotion name");
            self.read_raw_dim(dim)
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
    fn canonical_16d_indices_match_w4cv_order_identically() {
        assert_eq!(CANONICAL_EMOTIONS_16, wife_infer::qwen4_runner::W4CV_ORDER);
        assert_eq!(affective_dim_index("love"), Some(DIM_LOVE));
        assert_eq!(DIM_LOVE, 0);
        assert_eq!(affective_dim_index("shy"), Some(DIM_SHY));
        assert_eq!(DIM_SHY, 3);
        assert_eq!(affective_dim_index("aroused"), Some(DIM_AROUSED));
        assert_eq!(DIM_AROUSED, 6);
        assert_eq!(affective_dim_index("anxious"), Some(DIM_ANXIOUS));
        assert_eq!(DIM_ANXIOUS, 9);
        assert_eq!(affective_dim_index("angry"), Some(15));
    }

    #[test]
    fn stop_lock_clamps_both_aroused_dim6_and_love_dim0_while_preserving_other_dims() {
        let world = Arc::new(LiveWorld::new());
        let brain = Arc::new(SpyBrain::new());
        let kernel =
            AffectiveKernel::new(Arc::clone(&world), Arc::clone(&brain) as Arc<dyn BrainClient>);

        kernel.sync_baseline_emotions(
            &[
                ("love".into(), 0.85),
                ("aroused".into(), 0.90),
                ("worried".into(), 0.60),
            ],
            100.0,
        );
        assert!(brain.read_raw_dim(DIM_LOVE) > 1.0);
        assert!(brain.read_raw_dim(DIM_AROUSED) > 1.0);
        assert!(brain.read_emotion("worried") > 0.5);

        kernel.set_stop_lock(true, 101.0);
        assert_eq!(brain.read_raw_dim(DIM_LOVE), 0.0, "STOP lock must zero dim 0 love");
        assert_eq!(brain.read_raw_dim(DIM_AROUSED), 0.0, "STOP lock must zero dim 6 aroused");
        assert!(
            brain.read_emotion("worried") > 0.5,
            "STOP lock must preserve non-clamped dims"
        );

        let mut fast = [0.0f32; NUM_AFFECTIVE_DIMS];
        fast[DIM_LOVE] = 0.99;
        fast[DIM_AROUSED] = 0.99;
        kernel.apply_cerebellum_fast(&fast, 101.05);
        assert_eq!(brain.read_raw_dim(DIM_LOVE), 0.0);
        assert_eq!(brain.read_raw_dim(DIM_AROUSED), 0.0);
    }

    #[test]
    fn cerebellum_20hz_delta_can_never_clobber_third_person_privacy_or_stop_lock_clamps() {
        let world = Arc::new(LiveWorld::new());
        let brain = Arc::new(SpyBrain::new());
        let kernel =
            AffectiveKernel::new(Arc::clone(&world), Arc::clone(&brain) as Arc<dyn BrainClient>);

        // 1. Baseline has high aroused; engaging third-person privacy clamps dim 6 aroused=0.0 immediately.
        kernel.apply_subconscious_impulse("aroused", 0.90, 100.0);
        assert!(brain.read_raw_dim(DIM_AROUSED) > 1.0);

        kernel.engage_third_person_privacy(120.0, 101.0);
        assert_eq!(brain.read_raw_dim(DIM_AROUSED), 0.0);
        assert!(kernel.snapshot()[DIM_SHY] >= 0.75);
        assert!(kernel.snapshot()[DIM_ANXIOUS] >= 0.55);
        assert!(brain.read_raw_dim(DIM_SHY) >= 1.1);
        assert!(brain.read_raw_dim(DIM_ANXIOUS) >= 0.8);

        // 2. 50 ms later, 20Hz cerebellum pushes aroused=0.99 -> MUST remain hard-clamped at 0.0!
        let mut fast = [0.0f32; NUM_AFFECTIVE_DIMS];
        fast[DIM_AROUSED] = 0.99;
        kernel.apply_cerebellum_fast(&fast, 101.05);
        assert_eq!(
            brain.read_raw_dim(DIM_AROUSED),
            0.0,
            "20Hz cerebellum MUST NEVER clobber ThirdPersonPrivacy aroused=0.0 clamp"
        );

        // 3. Even after privacy window expires, StopLock keeps aroused and love hard-clamped at 0.0!
        kernel.set_stop_lock(true, 300.0);
        fast[DIM_LOVE] = 0.95;
        kernel.apply_cerebellum_fast(&fast, 300.05);
        assert_eq!(
            brain.read_raw_dim(DIM_AROUSED),
            0.0,
            "20Hz cerebellum MUST NEVER clobber StopLock aroused=0.0 clamp"
        );
        assert_eq!(
            brain.read_raw_dim(DIM_LOVE),
            0.0,
            "20Hz cerebellum MUST NEVER clobber StopLock love=0.0 clamp"
        );
    }

    #[test]
    fn affective_kernel_enforces_cvec_scaling_and_l1_cap_on_gpu_link() {
        let world = Arc::new(LiveWorld::new());
        let brain = Arc::new(SpyBrain::new());
        let table = vec![
            ControlVectorEntry { emotion: "happy".into(), index: Some(2), per_unit: 5.0, max: 4.5 },
            ControlVectorEntry { emotion: "shy".into(), index: Some(3), per_unit: 5.0, max: 4.5 },
            ControlVectorEntry { emotion: "aroused".into(), index: Some(6), per_unit: 6.0, max: 5.0 },
            ControlVectorEntry { emotion: "longing".into(), index: Some(1), per_unit: 4.5, max: 4.0 },
        ];
        let kernel = AffectiveKernel::with_steering(
            Arc::clone(&world),
            Arc::clone(&brain) as Arc<dyn BrainClient>,
            table,
            Some(7.5),
        );

        kernel.sync_baseline_emotions(
            &[
                ("happy".into(), 0.9),
                ("shy".into(), 0.85),
                ("aroused".into(), 0.85),
                ("longing".into(), 0.8),
            ],
            50.0,
        );
        let l1: f32 = (0..NUM_AFFECTIVE_DIMS)
            .map(|d| brain.read_raw_dim(d).abs())
            .sum();
        assert!(l1 <= 7.5 + 1e-4, "GPU steering L1 cap violated: {l1}");
        assert!(l1 >= 7.0, "GPU steering scales should use scaled units near cap, got {l1}");
    }

    #[test]
    fn her_mood_slot_carries_complete_aggregated_multi_emotion_vector() {
        let world = Arc::new(LiveWorld::new());
        let brain = Arc::new(SpyBrain::new());
        let kernel =
            AffectiveKernel::new(Arc::clone(&world), Arc::clone(&brain) as Arc<dyn BrainClient>);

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

    #[test]
    fn subconscious_impulses_decay_smoothly_with_120s_half_life_without_turns() {
        let world = Arc::new(LiveWorld::new());
        let brain = Arc::new(SpyBrain::new());
        let kernel =
            AffectiveKernel::new(Arc::clone(&world), Arc::clone(&brain) as Arc<dyn BrainClient>);

        kernel.apply_subconscious_impulse("shy", 0.80, 100.0);
        assert!((kernel.snapshot()[DIM_SHY] - 0.80).abs() < 1e-4);

        // 120s later (1 half-life) with no turn running, recompute decays shy smoothly to 0.40.
        kernel.sync_baseline_emotions(&[], 220.0);
        assert!(
            (kernel.snapshot()[DIM_SHY] - 0.40).abs() < 1e-3,
            "expected ~0.40 after 1 half-life, got {}",
            kernel.snapshot()[DIM_SHY]
        );

        // Another 120s later (2 half-lives total from t=100s), decays cleanly to 0.20 without drift.
        kernel.sync_baseline_emotions(&[], 340.0);
        assert!(
            (kernel.snapshot()[DIM_SHY] - 0.20).abs() < 1e-3,
            "expected ~0.20 after 2 half-lives, got {}",
            kernel.snapshot()[DIM_SHY]
        );

        // After 30 minutes (15 half-lives), stale spike prunes completely to 0.0.
        kernel.sync_baseline_emotions(&[], 1900.0);
        assert_eq!(kernel.snapshot()[DIM_SHY], 0.0);
        assert_eq!(brain.read_raw_dim(DIM_SHY), 0.0);
    }
}
