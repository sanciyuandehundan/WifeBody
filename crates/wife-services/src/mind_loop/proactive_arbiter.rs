//! Layer 3 (`mind_loop/proactive_arbiter`): Single authoritative proactive wake arbiter.
//!
//! `ProactiveArbiter` is the **SOLE** caller of `ContinuousMind::run_proactive_turn(...)`.
//! All autonomous wake producers (`SubconsciousPump`, `ExternalAttention`, `ThinkingScheduler`,
//! `CerebellumRuntime`, `RequestedErrand` completions, `AutonomousLife` ticks, `GoingOnScheduler`)
//! submit typed `WakeCandidate`s here.
//!
//! Enforces ONE unified policy & safety gate:
//! 1. Deadline expiry check,
//! 2. `EffectivePolicy` gate (proactive_enabled, DND hours -- fixing the `due_thread` DND bypass!,
//!    quiet modes),
//! 3. Third-person social privacy guard (NEVER speaks aloud proactively when third person present;
//!    permits `BeatMode::Silent` unvoiced internal thoughts),
//! 4. Global anti-nagging cooldown budget with atomic in-flight reservation,
//! and writes `SenseSlotId::DueThread` / `SenseSlotId::ProactiveTrigger` cleanly before dispatch.

use std::collections::VecDeque;
use std::sync::Arc;

use parking_lot::Mutex;
use wife_mind::brain::TurnRoute;
use wife_mind::daily_slices;
use wife_mind::policy::PolicyAuthority;
use wife_mind::slots::{EarbudStateKind, PhoneStateKind, SenseSlotId, SleepPhaseKind, SlotValue};
use wife_mind::snapshot::BeatMode;

use crate::senses::world_state::{Activation, LiveWorld};

/// Source of an autonomous wake candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WakeSource {
    FirstMeet,
    RequestedErrand,
    DueThread,
    Subconscious,
    SleepCompanion,
    ExternalAttention,
    CerebellumOverdue,
    SpontaneousTease,
    ThinkingScheduler,
    AutonomousLife,
    GoingOn,
}

impl WakeSource {
    pub const fn default_priority(self) -> u8 {
        match self {
            Self::FirstMeet => 100,
            Self::RequestedErrand => 85,
            Self::DueThread => 75,
            Self::Subconscious => 65,
            Self::SleepCompanion => 62,
            Self::ExternalAttention => 60,
            Self::CerebellumOverdue => 55,
            Self::SpontaneousTease => 50,
            Self::ThinkingScheduler => 45,
            Self::AutonomousLife => 40,
            Self::GoingOn => 35,
        }
    }
}

/// Typed autonomous wake request submitted to `ProactiveArbiter`.
#[derive(Debug, Clone)]
pub struct WakeCandidate {
    pub source: WakeSource,
    pub priority: u8,
    pub salience: f32,
    pub reason: String,
    pub trigger_text: String,
    pub beat_mode: BeatMode,
    pub attach_camera: bool,
    pub attach_screen: bool,
    pub route: Option<TurnRoute>,
    pub voice: bool,
    pub pending_care: Option<daily_slices::PendingCareFollowup>,
    pub due_thread_id: Option<i64>,
    pub deadline: Option<f64>,
    pub expected_owner: Option<Arc<Activation>>,
}

impl WakeCandidate {
    pub fn new(source: WakeSource, trigger_text: impl Into<String>, salience: f32) -> Self {
        let default_reason = match source {
            WakeSource::FirstMeet => "first_meet",
            WakeSource::RequestedErrand => "requested_errand",
            WakeSource::DueThread => "due_thread",
            WakeSource::Subconscious => "subconscious",
            WakeSource::SleepCompanion => "sleep_companion",
            WakeSource::ExternalAttention => "attention",
            WakeSource::CerebellumOverdue => "cerebellum_overdue",
            WakeSource::SpontaneousTease => "spontaneous_tease",
            WakeSource::ThinkingScheduler => "thinking",
            WakeSource::AutonomousLife => "autonomous_life",
            WakeSource::GoingOn => "going_on",
        };
        Self {
            source,
            priority: source.default_priority(),
            salience: salience.clamp(0.0, 1.0),
            reason: default_reason.to_string(),
            trigger_text: trigger_text.into(),
            beat_mode: BeatMode::Proactive,
            attach_camera: false,
            attach_screen: false,
            route: None,
            voice: true,
            pending_care: None,
            due_thread_id: None,
            deadline: None,
            expected_owner: None,
        }
    }
}

/// Outcome of evaluating a `WakeCandidate` against unified policy, privacy, and cooldown gates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WakeVerdict {
    Approved,
    Rejected(&'static str),
}

#[derive(Debug, Default)]
struct ArbiterState {
    last_wake_at: Option<f64>,
    last_source: Option<WakeSource>,
    in_flight_count: usize,
    pending_wakes: VecDeque<WakeCandidate>,
    hushed_until: Option<f64>,
}

const MAX_PENDING_WAKES: usize = 8;

/// RAII lease preventing concurrent TOCTOU cooldown races while one or more proactive turns execute.
struct WakeLease<'a> {
    arbiter: &'a ProactiveArbiter,
    source: WakeSource,
    committed: bool,
}

impl WakeLease<'_> {
    fn commit(mut self, at: f64) {
        let mut st = self.arbiter.state.lock();
        st.in_flight_count = st.in_flight_count.saturating_sub(1);
        st.last_wake_at = Some(at);
        st.last_source = Some(self.source);
        self.committed = true;
    }
}

impl Drop for WakeLease<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let mut st = self.arbiter.state.lock();
            st.in_flight_count = st.in_flight_count.saturating_sub(1);
        }
    }
}

/// Single authoritative proactive turn arbiter.
pub struct ProactiveArbiter {
    policy: Arc<PolicyAuthority>,
    world: Arc<LiveWorld>,
    cooldown_secs: f64,
    state: Mutex<ArbiterState>,
}

impl ProactiveArbiter {
    pub fn new(policy: Arc<PolicyAuthority>, world: Arc<LiveWorld>, cooldown_secs: f64) -> Self {
        Self {
            policy,
            world,
            cooldown_secs: cooldown_secs.max(1.0),
            state: Mutex::new(ArbiterState::default()),
        }
    }

    /// Temporarily hushes passive proactive speech until `until` (e.g. `now + HUSH_SECONDS`).
    /// Expires automatically once `now >= until` without requiring manual re-enable.
    pub fn set_hushed_until(&self, until: f64) {
        if !until.is_finite() {
            return;
        }
        let mut st = self.state.lock();
        st.hushed_until = Some(st.hushed_until.map_or(until, |prev| prev.max(until)));
    }

    /// Clears any active temporary hush window (e.g. user explicitly asks to resume speaking).
    pub fn clear_hush(&self) {
        self.state.lock().hushed_until = None;
    }

    pub fn is_hushed_at(&self, now: f64) -> bool {
        let mut st = self.state.lock();
        match st.hushed_until {
            Some(until) if now < until => true,
            Some(_) => {
                st.hushed_until = None;
                false
            }
            None => false,
        }
    }

    fn evaluate_policy_gates(
        &self,
        candidate: &WakeCandidate,
        local_hour: u8,
        now: f64,
    ) -> Result<bool, WakeVerdict> {
        if let Some(dl) = candidate.deadline {
            if now > dl {
                return Err(WakeVerdict::Rejected("deadline_expired"));
            }
        }
        if let Some(ref owner) = candidate.expected_owner {
            if !owner.is_current() {
                return Err(WakeVerdict::Rejected("stale_activation_owner"));
            }
        }

        // 1. Third-person social privacy guard:
        //    - Permits `BeatMode::Silent` unvoiced internal beats;
        //    - Permits `WakeSource::SpontaneousTease` when private headphone audio is active
        //      (`Earbud::Connected` / `JustConnected`) so S3 secret-headphone-tease works near bystanders;
        //    - Suppresses all loud speaker-out wakes when a third person is present.
        let is_silent_unvoiced = candidate.beat_mode == BeatMode::Silent && !candidate.voice;
        let private_headphone_active = matches!(
            self.world.get_sense_value(SenseSlotId::Earbud, now),
            Some(SlotValue::Earbud(
                EarbudStateKind::Connected | EarbudStateKind::JustConnected
            ))
        );
        let allow_secret_headphone_tease =
            candidate.source == WakeSource::SpontaneousTease && private_headphone_active;
        if self.world.third_person_present(now)
            && !is_silent_unvoiced
            && !allow_secret_headphone_tease
        {
            return Err(WakeVerdict::Rejected("third_person_privacy"));
        }

        // 2. Single-source EffectivePolicy gate.
        //    Explicit scheduled `WakeSource::DueThread` alarms bypass quiet_busy, DND range,
        //    sleep companion, phone focus, and temporary hush so scheduled wake-up alarms fire
        //    on time (still respecting FirstMeet / active speaking / cooldown / privacy).
        let eff = self.policy.snapshot();
        let prefs = &eff.preferences;
        let is_first_meet = candidate.source == WakeSource::FirstMeet;
        let is_due_thread = candidate.source == WakeSource::DueThread;
        let is_sleep_companion = candidate.source == WakeSource::SleepCompanion;

        if is_sleep_companion {
            match self.world.get_sense_value(SenseSlotId::SleepCompanion, now) {
                Some(SlotValue::SleepCompanion {
                    phase: SleepPhaseKind::P1 | SleepPhaseKind::P2,
                    ..
                }) => {}
                Some(SlotValue::SleepCompanion {
                    phase: SleepPhaseKind::P3,
                    ..
                }) => {
                    if !is_silent_unvoiced {
                        return Err(WakeVerdict::Rejected("sleep_phase3_silent"));
                    }
                }
                _ => {
                    return Err(WakeVerdict::Rejected("sleep_companion_inactive"));
                }
            }
        }

        if !is_first_meet && !is_due_thread && !is_silent_unvoiced {
            if !is_sleep_companion
                && self
                    .world
                    .get_sense_value(SenseSlotId::SleepCompanion, now)
                    .is_some()
            {
                return Err(WakeVerdict::Rejected("sleep_companion_active"));
            }
            if matches!(
                self.world.get_sense_value(SenseSlotId::PhonePowerFocus, now),
                Some(SlotValue::PhonePowerFocus(PhoneStateKind::Focused))
            ) {
                return Err(WakeVerdict::Rejected("phone_focus_active"));
            }
        }

        if !is_first_meet && !is_due_thread && !is_sleep_companion && prefs.is_dnd_at(local_hour) {
            return Err(WakeVerdict::Rejected("dnd_active"));
        }
        if !is_first_meet
            && !is_due_thread
            && !is_sleep_companion
            && candidate.source != WakeSource::RequestedErrand
            && !prefs.proactive_enabled
        {
            return Err(WakeVerdict::Rejected("proactive_disabled"));
        }
        if !is_first_meet
            && !is_due_thread
            && candidate.source != WakeSource::RequestedErrand
            && !is_silent_unvoiced
            && self.is_hushed_at(now)
        {
            return Err(WakeVerdict::Rejected("hushed_until_timeout"));
        }
        if !is_first_meet
            && !is_due_thread
            && !is_sleep_companion
            && candidate.source != WakeSource::RequestedErrand
        {
            let user_state = self.world.active_user_state();
            let quiet_hit = prefs.quiet_modes.is_quiet_for(&user_state)
                || (self.world.is_watching_video() && prefs.quiet_modes.is_quiet_for("video"));
            if quiet_hit {
                return Err(WakeVerdict::Rejected("quiet_mode_active"));
            }
        }

        let bypass_cooldown = is_first_meet
            || (candidate.source == WakeSource::RequestedErrand && candidate.priority >= 80);
        Ok(bypass_cooldown)
    }

    pub fn evaluate(&self, candidate: &WakeCandidate, local_hour: u8, now: f64) -> WakeVerdict {
        let bypass_cooldown = match self.evaluate_policy_gates(candidate, local_hour, now) {
            Ok(b) => b,
            Err(verdict) => return verdict,
        };
        // 3. Global anti-nagging cooldown budget (FirstMeet and high-priority RequestedErrand
        //    completions bypass the passive proactive cooldown).
        if !bypass_cooldown {
            let st = self.state.lock();
            if st.in_flight_count > 0 {
                return WakeVerdict::Rejected("global_cooldown");
            }
            if let Some(last) = st.last_wake_at {
                if (now - last) < self.cooldown_secs {
                    return WakeVerdict::Rejected("global_cooldown");
                }
            }
        }
        WakeVerdict::Approved
    }

    /// Atomically evaluates all gates AND reserves an RAII in-flight lease under `self.state.lock()`
    /// so two concurrent wakes can NEVER both pass cooldown simultaneously (zero TOCTOU race), and
    /// a concurrent `bypass_cooldown` wake finishing NEVER clears another active wake's lease.
    fn try_reserve<'a>(
        &'a self,
        candidate: &WakeCandidate,
        local_hour: u8,
        now: f64,
    ) -> Result<WakeLease<'a>, WakeVerdict> {
        let bypass_cooldown = self.evaluate_policy_gates(candidate, local_hour, now)?;
        let mut st = self.state.lock();
        if !bypass_cooldown {
            if st.in_flight_count > 0 {
                return Err(WakeVerdict::Rejected("global_cooldown"));
            }
            if let Some(last) = st.last_wake_at {
                if (now - last) < self.cooldown_secs {
                    return Err(WakeVerdict::Rejected("global_cooldown"));
                }
            }
        }
        st.in_flight_count = st.in_flight_count.saturating_add(1);
        Ok(WakeLease {
            arbiter: self,
            source: candidate.source,
            committed: false,
        })
    }

    fn record_trigger_slot(&self, source: WakeSource, trigger: &str, now: f64) {
        if trigger.is_empty() {
            return;
        }
        match source {
            WakeSource::DueThread => {
                self.world.set_sense_value(
                    SenseSlotId::DueThread,
                    SlotValue::DueThread {
                        summary: trigger.to_string(),
                    },
                    now,
                );
            }
            _ => {
                self.world.set_sense_value(
                    SenseSlotId::ProactiveTrigger,
                    SlotValue::ProactiveTrigger {
                        reason: trigger.to_string(),
                    },
                    now,
                );
            }
        }
    }

    /// Non-blocking submission of a `WakeCandidate` (safe from real-time threads such as the
    /// 20Hz cerebellum ticker). Deduplicates back-to-back `CerebellumOverdue` candidates so only
    /// the freshest overdue signal is retained.
    pub fn enqueue_candidate(&self, candidate: WakeCandidate) {
        let mut st = self.state.lock();
        if candidate.source == WakeSource::CerebellumOverdue {
            st.pending_wakes
                .retain(|c| c.source != WakeSource::CerebellumOverdue);
        }
        while st.pending_wakes.len() >= MAX_PENDING_WAKES {
            st.pending_wakes.pop_front();
        }
        st.pending_wakes.push_back(candidate);
    }

    /// Pop the next queued wake candidate submitted via `enqueue_candidate`.
    pub fn pop_pending(&self) -> Option<WakeCandidate> {
        self.state.lock().pending_wakes.pop_front()
    }

    /// Current number of queued wake candidates awaiting dispatch.
    pub fn pending_len(&self) -> usize {
        self.state.lock().pending_wakes.len()
    }

    /// Drain all pending queued wake candidates and dispatch them through the unified
    /// policy/privacy/cooldown gate. Returns the count of approved & executed wakes.
    pub fn dispatch_pending(
        &self,
        mind_loop: &crate::mind_loop::continuous_mind::ContinuousMind,
        local_hour: u8,
        now: f64,
    ) -> usize {
        let mut approved = 0usize;
        while let Some(candidate) = self.pop_pending() {
            if self.try_dispatch(mind_loop, candidate, local_hour, now) == WakeVerdict::Approved {
                approved += 1;
            }
        }
        approved
    }

    /// Record the candidate's owning sense slot (`DueThread` or `ProactiveTrigger`) and
    /// dispatch the approved wake into `ContinuousMind::run_proactive_turn_internal`.
    pub fn try_dispatch(
        &self,
        mind_loop: &crate::mind_loop::continuous_mind::ContinuousMind,
        candidate: WakeCandidate,
        local_hour: u8,
        now: f64,
    ) -> WakeVerdict {
        let lease = match self.try_reserve(&candidate, local_hour, now) {
            Ok(lease) => lease,
            Err(verdict) => return verdict,
        };

        let trigger = candidate.trigger_text.trim().to_string();
        self.record_trigger_slot(candidate.source, &trigger, now);

        let req = crate::mind_loop::continuous_mind::ProactiveTurnRequest {
            beat_mode: candidate.beat_mode,
            trigger_note: trigger,
            reason: candidate.reason,
            attach_camera: candidate.attach_camera,
            attach_screen: candidate.attach_screen,
            route: candidate.route,
            voice: candidate.voice,
            pending_care: candidate.pending_care,
            due_thread_id: candidate.due_thread_id,
            expected_owner: candidate.expected_owner,
        };
        match mind_loop.run_proactive_turn_internal(req) {
            Ok(outcome) if outcome.reason == "suppressed_by_policy" => {
                WakeVerdict::Rejected("suppressed_by_policy")
            }
            Ok(_) => {
                lease.commit(now);
                WakeVerdict::Approved
            }
            Err(_) => WakeVerdict::Rejected("turn_execution_failed"),
        }
    }

    /// Dispatch a wake candidate and return the `TurnOutcome` when approved & executed.
    pub fn dispatch_with_outcome(
        &self,
        mind_loop: &crate::mind_loop::continuous_mind::ContinuousMind,
        candidate: WakeCandidate,
        local_hour: u8,
        now: f64,
    ) -> anyhow::Result<Option<crate::mind_loop::continuous_mind::TurnOutcome>> {
        let lease = match self.try_reserve(&candidate, local_hour, now) {
            Ok(lease) => lease,
            Err(_) => return Ok(None),
        };
        let trigger = candidate.trigger_text.trim().to_string();
        self.record_trigger_slot(candidate.source, &trigger, now);

        let req = crate::mind_loop::continuous_mind::ProactiveTurnRequest {
            beat_mode: candidate.beat_mode,
            trigger_note: trigger,
            reason: candidate.reason,
            attach_camera: candidate.attach_camera,
            attach_screen: candidate.attach_screen,
            route: candidate.route,
            voice: candidate.voice,
            pending_care: candidate.pending_care,
            due_thread_id: candidate.due_thread_id,
            expected_owner: candidate.expected_owner,
        };
        let outcome = mind_loop.run_proactive_turn_internal(req)?;
        if outcome.reason != "suppressed_by_policy" {
            lease.commit(now);
        }
        Ok(Some(outcome))
    }

    /// Manually record a wake timestamp (used by tests or coordinated state resets).
    pub fn note_wake(&self, source: WakeSource, at: f64) {
        let mut st = self.state.lock();
        st.last_wake_at = Some(at);
        st.last_source = Some(source);
    }

    pub fn last_wake_at(&self) -> Option<f64> {
        self.state.lock().last_wake_at
    }

    pub fn in_flight_count(&self) -> usize {
        self.state.lock().in_flight_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use wife_mind::policy::{
        CharacterPolicyOverrides, HardwareMasterPolicy, PreferenceRow, Settings, SettingsState,
    };

    fn pref_row(fields: serde_json::Value) -> PreferenceRow {
        PreferenceRow {
            id: 1,
            kind: "preference".into(),
            content: "1".into(),
            her_text: String::new(),
            active: true,
            settings: Some(Settings::parse(fields).unwrap()),
            proposal: None,
            source_ids: vec![],
            settings_state: SettingsState::Ready,
            settings_at: None,
            created_at: 1.0,
            source_event_id: None,
        }
    }

    #[test]
    fn due_thread_fires_during_dnd_sleep_and_idle_while_respecting_cooldown() {
        let overrides = CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
            "proactive_enabled": true,
            "dnd_range": [22, 8],
            "quiet_busy": true
        }))]);
        let policy = Arc::new(PolicyAuthority::new(
            HardwareMasterPolicy::default(),
            overrides,
        ));
        let world = Arc::new(LiveWorld::new());
        world.set_active_user_state("idle");
        world.set_sense_value(
            SenseSlotId::SleepCompanion,
            SlotValue::SleepCompanion {
                mins: 5,
                phase: wife_mind::slots::SleepPhaseKind::P1,
                sound: wife_mind::slots::SleepVoiceMode::Breath,
            },
            1000.0,
        );
        let arbiter = ProactiveArbiter::new(policy, world, 60.0);

        let due = WakeCandidate::new(WakeSource::DueThread, "wake up at 07:00", 0.85);
        assert_eq!(
            arbiter.evaluate(&due, 23, 1000.0),
            WakeVerdict::Approved,
            "scheduled DueThread alarm must bypass DND, sleep companion, and idle state"
        );
        assert_eq!(arbiter.evaluate(&due, 7, 1000.0), WakeVerdict::Approved);

        // Passive wakes still respect DND and sleep companion.
        let passive = WakeCandidate::new(WakeSource::ThinkingScheduler, "idle chat", 0.6);
        assert_eq!(
            arbiter.evaluate(&passive, 23, 1000.0),
            WakeVerdict::Rejected("sleep_companion_active")
        );

        // Cooldown is still respected for back-to-back DueThread triggers.
        arbiter.note_wake(WakeSource::DueThread, 1000.0);
        assert_eq!(
            arbiter.evaluate(&due, 7, 1020.0),
            WakeVerdict::Rejected("global_cooldown")
        );
        assert_eq!(arbiter.evaluate(&due, 7, 1065.0), WakeVerdict::Approved);
    }

    #[test]
    fn asks_quiet_hush_blocks_passive_wakes_and_auto_recovers_after_hush_seconds() {
        let policy = Arc::new(PolicyAuthority::default());
        let world = Arc::new(LiveWorld::new());
        let arbiter = ProactiveArbiter::new(policy, world, 60.0);

        let t0 = 10_000.0;
        arbiter.set_hushed_until(t0 + wife_mind::thinking::HUSH_SECONDS);
        assert!(arbiter.is_hushed_at(t0 + 60.0));

        let passive = WakeCandidate::new(WakeSource::ThinkingScheduler, "check in", 0.7);
        assert_eq!(
            arbiter.evaluate(&passive, 14, t0 + 60.0),
            WakeVerdict::Rejected("hushed_until_timeout")
        );

        // Scheduled DueThread still fires during temporary hush.
        let due = WakeCandidate::new(WakeSource::DueThread, "alarm", 0.85);
        assert_eq!(arbiter.evaluate(&due, 14, t0 + 60.0), WakeVerdict::Approved);

        // After HUSH_SECONDS (30 min), hush auto-expires cleanly without manual intervention.
        assert!(!arbiter.is_hushed_at(t0 + wife_mind::thinking::HUSH_SECONDS));
        assert_eq!(
            arbiter.evaluate(&passive, 14, t0 + wife_mind::thinking::HUSH_SECONDS),
            WakeVerdict::Approved
        );
    }

    #[test]
    fn third_person_privacy_and_global_cooldown_gate_all_proactive_sources() {
        let overrides = CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
            "proactive_enabled": true
        }))]);
        let policy = Arc::new(PolicyAuthority::new(
            HardwareMasterPolicy::default(),
            overrides,
        ));
        let world = Arc::new(LiveWorld::new());
        let arbiter = ProactiveArbiter::new(Arc::clone(&policy), Arc::clone(&world), 90.0);

        // Third-person privacy blocks even FirstMeet and RequestedErrand.
        world.mark_third_person_present(120.0, 500.0);
        let sub = WakeCandidate::new(WakeSource::Subconscious, "novel scene", 0.9);
        assert_eq!(
            arbiter.evaluate(&sub, 15, 510.0),
            WakeVerdict::Rejected("third_person_privacy")
        );

        // After privacy expires, first wake approves, immediate second wake hits cooldown.
        assert_eq!(arbiter.evaluate(&sub, 15, 700.0), WakeVerdict::Approved);
        arbiter.note_wake(WakeSource::Subconscious, 700.0);
        let think = WakeCandidate::new(WakeSource::ThinkingScheduler, "idle thought", 0.6);
        assert_eq!(
            arbiter.evaluate(&think, 15, 730.0),
            WakeVerdict::Rejected("global_cooldown")
        );
        assert_eq!(arbiter.evaluate(&think, 15, 800.0), WakeVerdict::Approved);
    }

    #[test]
    fn quiet_modes_enforce_gaming_video_and_busy_from_live_world() {
        let overrides = CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
            "proactive_enabled": true,
            "quiet_gaming": true,
            "quiet_video": true,
            "quiet_busy": true
        }))]);
        let policy = Arc::new(PolicyAuthority::new(
            HardwareMasterPolicy::default(),
            overrides,
        ));
        let world = Arc::new(LiveWorld::new());
        let arbiter = ProactiveArbiter::new(policy, Arc::clone(&world), 60.0);
        let cand = WakeCandidate::new(WakeSource::ThinkingScheduler, "idle ping", 0.7);

        world.set_active_user_state("gaming");
        assert_eq!(
            arbiter.evaluate(&cand, 15, 1000.0),
            WakeVerdict::Rejected("quiet_mode_active")
        );

        world.set_active_user_state("chat");
        world.set_watching_video(true);
        assert_eq!(
            arbiter.evaluate(&cand, 15, 1000.0),
            WakeVerdict::Rejected("quiet_mode_active")
        );
        world.set_watching_video(false);

        world.set_active_user_state("busy");
        assert_eq!(
            arbiter.evaluate(&cand, 15, 1000.0),
            WakeVerdict::Rejected("quiet_mode_active")
        );

        world.set_active_user_state("chat");
        assert_eq!(arbiter.evaluate(&cand, 15, 1000.0), WakeVerdict::Approved);
    }

    #[test]
    fn third_person_permits_silent_unvoiced_beats_while_blocking_voiced_wakes() {
        let overrides = CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
            "proactive_enabled": true
        }))]);
        let policy = Arc::new(PolicyAuthority::new(
            HardwareMasterPolicy::default(),
            overrides,
        ));
        let world = Arc::new(LiveWorld::new());
        let arbiter = ProactiveArbiter::new(policy, Arc::clone(&world), 60.0);
        world.mark_third_person_present(120.0, 500.0);

        let mut silent = WakeCandidate::new(WakeSource::ExternalAttention, "quiet note", 0.8);
        silent.beat_mode = BeatMode::Silent;
        silent.voice = false;
        assert_eq!(arbiter.evaluate(&silent, 15, 510.0), WakeVerdict::Approved);

        let mut voiced_silent = silent.clone();
        voiced_silent.voice = true;
        assert_eq!(
            arbiter.evaluate(&voiced_silent, 15, 510.0),
            WakeVerdict::Rejected("third_person_privacy")
        );

        let voiced = WakeCandidate::new(WakeSource::Subconscious, "voiced note", 0.9);
        assert_eq!(
            arbiter.evaluate(&voiced, 15, 510.0),
            WakeVerdict::Rejected("third_person_privacy")
        );
    }

    #[test]
    fn in_flight_lease_prevents_concurrent_cooldown_toctou_race() {
        let overrides = CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
            "proactive_enabled": true
        }))]);
        let policy = Arc::new(PolicyAuthority::new(
            HardwareMasterPolicy::default(),
            overrides,
        ));
        let world = Arc::new(LiveWorld::new());
        let arbiter = ProactiveArbiter::new(policy, world, 60.0);

        let cand_a = WakeCandidate::new(WakeSource::Subconscious, "first wake", 0.8);
        let cand_b = WakeCandidate::new(WakeSource::ThinkingScheduler, "concurrent wake", 0.7);

        let lease = arbiter
            .try_reserve(&cand_a, 15, 1000.0)
            .expect("first reservation succeeds");
        assert_eq!(
            arbiter.evaluate(&cand_b, 15, 1000.0),
            WakeVerdict::Rejected("global_cooldown"),
            "second wake must be rejected while first is in flight"
        );
        assert!(
            arbiter.try_reserve(&cand_b, 15, 1000.0).is_err(),
            "second concurrent reservation must fail atomically"
        );

        // Dropping without commit releases in_flight cleanly without setting last_wake_at.
        drop(lease);
        assert_eq!(arbiter.last_wake_at(), None);
        let lease2 = arbiter
            .try_reserve(&cand_b, 15, 1000.0)
            .expect("retry succeeds after uncommitted lease drops");
        lease2.commit(1000.0);
        assert_eq!(arbiter.last_wake_at(), Some(1000.0));
        assert_eq!(
            arbiter.evaluate(&cand_a, 15, 1030.0),
            WakeVerdict::Rejected("global_cooldown")
        );
    }

    #[test]
    fn sleep_companion_and_phone_focus_block_voiced_wakes_while_allowing_silent_and_first_meet() {
        let overrides = CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
            "proactive_enabled": true
        }))]);
        let policy = Arc::new(PolicyAuthority::new(
            HardwareMasterPolicy::default(),
            overrides,
        ));
        let world = Arc::new(LiveWorld::new());
        let arbiter = ProactiveArbiter::new(policy, Arc::clone(&world), 60.0);
        let now = 2000.0;

        let due = WakeCandidate::new(WakeSource::DueThread, "check reminder", 0.8);
        let sub = WakeCandidate::new(WakeSource::Subconscious, "idle thought", 0.8);
        let errand = WakeCandidate::new(WakeSource::RequestedErrand, "errand ready", 0.85);
        let first_meet = WakeCandidate::new(WakeSource::FirstMeet, "hello", 1.0);
        let mut silent = WakeCandidate::new(WakeSource::ExternalAttention, "quiet note", 0.7);
        silent.beat_mode = BeatMode::Silent;
        silent.voice = false;

        // 1. SleepCompanion blocks passive voiced wakes, while scheduled DueThread alarms,
        //    Silent unvoiced beats, and FirstMeet are permitted.
        world.record_sleep_companion(crate::senses::world_state::SleepCompanionState {
            mins: 30,
            sound: wife_mind::slots::SleepVoiceMode::Whisper,
            phase: wife_mind::slots::SleepPhaseKind::P2,
            at: now,
        });
        assert_eq!(
            arbiter.evaluate(&due, 15, now + 5.0),
            WakeVerdict::Approved
        );
        assert_eq!(
            arbiter.evaluate(&sub, 15, now + 5.0),
            WakeVerdict::Rejected("sleep_companion_active")
        );
        assert_eq!(
            arbiter.evaluate(&errand, 15, now + 5.0),
            WakeVerdict::Rejected("sleep_companion_active")
        );
        assert_eq!(arbiter.evaluate(&silent, 15, now + 5.0), WakeVerdict::Approved);
        assert_eq!(arbiter.evaluate(&first_meet, 15, now + 5.0), WakeVerdict::Approved);
        world.clear_sense_slot(SenseSlotId::SleepCompanion);

        // 2. PhonePowerFocus::Focused blocks passive voiced wakes, while scheduled DueThread alarms
        //    and Silent unvoiced beats are permitted.
        world.set_sense_value(
            SenseSlotId::PhonePowerFocus,
            SlotValue::PhonePowerFocus(PhoneStateKind::Focused),
            now + 10.0,
        );
        assert_eq!(
            arbiter.evaluate(&due, 15, now + 15.0),
            WakeVerdict::Approved
        );
        assert_eq!(
            arbiter.evaluate(&sub, 15, now + 15.0),
            WakeVerdict::Rejected("phone_focus_active")
        );
        assert_eq!(
            arbiter.evaluate(&errand, 15, now + 15.0),
            WakeVerdict::Rejected("phone_focus_active")
        );
        assert_eq!(arbiter.evaluate(&silent, 15, now + 15.0), WakeVerdict::Approved);

        // Switching phone focus back to Charging restores normal approval.
        world.set_sense_value(
            SenseSlotId::PhonePowerFocus,
            SlotValue::PhonePowerFocus(PhoneStateKind::Charging),
            now + 20.0,
        );
        assert_eq!(arbiter.evaluate(&sub, 15, now + 25.0), WakeVerdict::Approved);
    }

    #[test]
    fn concurrent_bypass_errand_completion_never_clears_active_wake_in_flight_count() {
        let overrides = CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
            "proactive_enabled": true
        }))]);
        let policy = Arc::new(PolicyAuthority::new(
            HardwareMasterPolicy::default(),
            overrides,
        ));
        let world = Arc::new(LiveWorld::new());
        let arbiter = ProactiveArbiter::new(policy, world, 60.0);

        let wake_a = WakeCandidate::new(WakeSource::Subconscious, "primary wake", 0.8);
        let wake_errand = WakeCandidate::new(WakeSource::RequestedErrand, "errand share", 0.85);
        let wake_c = WakeCandidate::new(WakeSource::ThinkingScheduler, "blocked wake", 0.7);

        let lease_a = arbiter
            .try_reserve(&wake_a, 15, 3000.0)
            .expect("wake_a reserves first lease");
        assert_eq!(arbiter.in_flight_count(), 1);

        // High-priority RequestedErrand bypasses cooldown concurrently and increments count to 2.
        let lease_errand = arbiter
            .try_reserve(&wake_errand, 15, 3000.0)
            .expect("high-priority RequestedErrand bypasses cooldown");
        assert_eq!(arbiter.in_flight_count(), 2);

        // Completing the concurrent RequestedErrand must decrement to 1 (NOT clear to 0!).
        drop(lease_errand);
        assert_eq!(arbiter.in_flight_count(), 1);
        assert_eq!(
            arbiter.evaluate(&wake_c, 15, 3200.0),
            WakeVerdict::Rejected("global_cooldown"),
            "wake_c must stay blocked while wake_a is still in flight"
        );

        // Releasing wake_a brings in_flight_count back to 0.
        drop(lease_a);
        assert_eq!(arbiter.in_flight_count(), 0);
        assert_eq!(arbiter.evaluate(&wake_c, 15, 3200.0), WakeVerdict::Approved);
    }

    #[test]
    fn autonomous_life_enforces_full_gate_suite_and_never_pollutes_proactive_trigger() {
        let now = 4000.0;
        let world = Arc::new(LiveWorld::new());
        let policy = Arc::new(PolicyAuthority::new(
            HardwareMasterPolicy::default(),
            CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
                "proactive_enabled": false,
                "dnd_range": [22, 8],
                "quiet_gaming": true,
                "quiet_video": true,
                "quiet_busy": true
            }))]),
        ));
        let arbiter = ProactiveArbiter::new(Arc::clone(&policy), Arc::clone(&world), 120.0);

        let life = WakeCandidate::new(WakeSource::AutonomousLife, "browsed bilibili", 0.70);
        let requested = WakeCandidate::new(WakeSource::RequestedErrand, "user asked lookup", 0.85);

        // 1. proactive_enabled == false blocks AutonomousLife without writing ProactiveTrigger,
        //    while user-requested RequestedErrand remains allowed.
        assert_eq!(
            arbiter.evaluate(&life, 14, now),
            WakeVerdict::Rejected("proactive_disabled")
        );
        assert!(arbiter.try_reserve(&life, 14, now).is_err());
        assert!(
            world
                .get_sense_value(SenseSlotId::ProactiveTrigger, now)
                .is_none(),
            "rejected AutonomousLife must never write ProactiveTrigger"
        );
        assert_eq!(arbiter.evaluate(&requested, 14, now), WakeVerdict::Approved);

        // 2. Enable proactive_enabled; verify quiet_modes (always/gaming/video/busy), DND,
        //    third_person_privacy, sleep_companion, phone_focus, and global_cooldown all gate AutonomousLife.
        policy.update_overrides(CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
            "proactive_enabled": true,
            "dnd_range": [22, 8],
            "quiet_always": true
        }))]));
        assert_eq!(
            arbiter.evaluate(&life, 14, now),
            WakeVerdict::Rejected("quiet_mode_active")
        );

        policy.update_overrides(CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
            "proactive_enabled": true,
            "dnd_range": [22, 8],
            "quiet_gaming": true,
            "quiet_video": true,
            "quiet_busy": true
        }))]));
        world.set_active_user_state("gaming");
        assert_eq!(
            arbiter.evaluate(&life, 14, now),
            WakeVerdict::Rejected("quiet_mode_active")
        );
        world.set_active_user_state("chat");
        world.set_watching_video(true);
        assert_eq!(
            arbiter.evaluate(&life, 14, now),
            WakeVerdict::Rejected("quiet_mode_active")
        );
        world.set_watching_video(false);
        world.set_active_user_state("busy");
        assert_eq!(
            arbiter.evaluate(&life, 14, now),
            WakeVerdict::Rejected("quiet_mode_active")
        );
        world.set_active_user_state("chat");

        assert_eq!(
            arbiter.evaluate(&life, 23, now),
            WakeVerdict::Rejected("dnd_active")
        );

        world.mark_third_person_present(60.0, now);
        assert_eq!(
            arbiter.evaluate(&life, 14, now + 10.0),
            WakeVerdict::Rejected("third_person_privacy")
        );
        let after_privacy = now + 90.0;

        world.record_sleep_companion(crate::senses::world_state::SleepCompanionState {
            mins: 15,
            sound: wife_mind::slots::SleepVoiceMode::Whisper,
            phase: wife_mind::slots::SleepPhaseKind::P1,
            at: after_privacy,
        });
        assert_eq!(
            arbiter.evaluate(&life, 14, after_privacy + 5.0),
            WakeVerdict::Rejected("sleep_companion_active")
        );
        world.clear_sense_slot(SenseSlotId::SleepCompanion);

        world.set_sense_value(
            SenseSlotId::PhonePowerFocus,
            SlotValue::PhonePowerFocus(PhoneStateKind::Focused),
            after_privacy + 6.0,
        );
        assert_eq!(
            arbiter.evaluate(&life, 14, after_privacy + 7.0),
            WakeVerdict::Rejected("phone_focus_active")
        );
        world.clear_sense_slot(SenseSlotId::PhonePowerFocus);

        // Cooldown blocks AutonomousLife even if priority is bumped.
        arbiter.note_wake(WakeSource::Subconscious, after_privacy + 10.0);
        let mut high_prio_life = life.clone();
        high_prio_life.priority = 95;
        assert_eq!(
            arbiter.evaluate(&high_prio_life, 14, after_privacy + 30.0),
            WakeVerdict::Rejected("global_cooldown")
        );
        assert_eq!(
            arbiter.evaluate(&life, 14, after_privacy + 200.0),
            WakeVerdict::Approved
        );
        assert!(
            world
                .get_sense_value(SenseSlotId::ProactiveTrigger, after_privacy + 200.0)
                .is_none(),
            "evaluate must never write ProactiveTrigger"
        );
    }

    #[test]
    fn spontaneous_tease_allows_secret_headphone_near_bystanders_and_gates_speaker_and_policies() {
        let now = 5000.0;
        let world = Arc::new(LiveWorld::new());
        let policy = Arc::new(PolicyAuthority::new(
            HardwareMasterPolicy::default(),
            CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
                "proactive_enabled": false,
                "dnd_range": [23, 7],
                "quiet_gaming": true,
                "quiet_busy": true
            }))]),
        ));
        let arbiter = ProactiveArbiter::new(Arc::clone(&policy), Arc::clone(&world), 90.0);
        let tease = WakeCandidate::new(WakeSource::SpontaneousTease, "aroused tease", 0.80);
        let loud_sub = WakeCandidate::new(WakeSource::Subconscious, "loud ping", 0.80);

        // 1. proactive_enabled=false blocks SpontaneousTease.
        assert_eq!(
            arbiter.evaluate(&tease, 20, now),
            WakeVerdict::Rejected("proactive_disabled")
        );

        // 2. Enable proactive_enabled; verify DND, quiet_modes, sleep_companion, phone_focus, cooldown.
        policy.update_overrides(CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
            "proactive_enabled": true,
            "dnd_range": [23, 7],
            "quiet_gaming": true,
            "quiet_busy": true
        }))]));
        assert_eq!(
            arbiter.evaluate(&tease, 1, now),
            WakeVerdict::Rejected("dnd_active")
        );
        world.set_active_user_state("gaming");
        assert_eq!(
            arbiter.evaluate(&tease, 20, now),
            WakeVerdict::Rejected("quiet_mode_active")
        );
        world.set_active_user_state("chat");

        world.record_sleep_companion(crate::senses::world_state::SleepCompanionState {
            mins: 10,
            sound: wife_mind::slots::SleepVoiceMode::Whisper,
            phase: wife_mind::slots::SleepPhaseKind::P1,
            at: now,
        });
        assert_eq!(
            arbiter.evaluate(&tease, 20, now + 1.0),
            WakeVerdict::Rejected("sleep_companion_active")
        );
        world.clear_sense_slot(SenseSlotId::SleepCompanion);

        world.set_sense_value(
            SenseSlotId::PhonePowerFocus,
            SlotValue::PhonePowerFocus(PhoneStateKind::Focused),
            now + 2.0,
        );
        assert_eq!(
            arbiter.evaluate(&tease, 20, now + 3.0),
            WakeVerdict::Rejected("phone_focus_active")
        );
        world.clear_sense_slot(SenseSlotId::PhonePowerFocus);

        // 3. Third-person present: speaker-out SpontaneousTease is rejected, while private
        //    headphone (Earbud::Connected) allows S3 secret-headphone-tease and still blocks loud_sub!
        world.mark_third_person_present(120.0, now + 5.0);
        assert_eq!(
            arbiter.evaluate(&tease, 20, now + 10.0),
            WakeVerdict::Rejected("third_person_privacy"),
            "speaker-out SpontaneousTease must stay discreet near bystanders"
        );
        world.set_sense_value(
            SenseSlotId::Earbud,
            SlotValue::Earbud(EarbudStateKind::Connected),
            now + 11.0,
        );
        assert_eq!(
            arbiter.evaluate(&tease, 20, now + 12.0),
            WakeVerdict::Approved,
            "S3 secret-headphone SpontaneousTease must be allowed when Earbud is Connected"
        );
        assert_eq!(
            arbiter.evaluate(&loud_sub, 20, now + 12.0),
            WakeVerdict::Rejected("third_person_privacy"),
            "non-tease speaker wakes must remain suppressed near bystanders"
        );

        // 4. Removing earbuds immediately restores bystander privacy suppression.
        world.set_sense_value(
            SenseSlotId::Earbud,
            SlotValue::Earbud(EarbudStateKind::Removed),
            now + 13.0,
        );
        assert_eq!(
            arbiter.evaluate(&tease, 20, now + 14.0),
            WakeVerdict::Rejected("third_person_privacy")
        );
    }

    #[test]
    fn sleep_companion_allows_organic_p1_p2_continuation_and_keeps_p3_silent() {
        let now = 8000.0;
        let world = Arc::new(LiveWorld::new());
        let overrides = CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
            "proactive_enabled": true,
            "dnd_range": [22, 8]
        }))]);
        let policy = Arc::new(PolicyAuthority::new(
            HardwareMasterPolicy::default(),
            overrides,
        ));
        let arbiter = ProactiveArbiter::new(policy, Arc::clone(&world), 30.0);
        let sleep_wake = WakeCandidate::new(WakeSource::SleepCompanion, "continue gentle story", 0.72);

        // Inactive sleep companion rejects SleepCompanion wakes.
        assert_eq!(
            arbiter.evaluate(&sleep_wake, 23, now),
            WakeVerdict::Rejected("sleep_companion_inactive")
        );

        // P1 and P2 allow organic sleep-companion continuation even during late-night DND.
        for (phase, mins) in [
            (wife_mind::slots::SleepPhaseKind::P1, 10),
            (wife_mind::slots::SleepPhaseKind::P2, 35),
        ] {
            world.record_sleep_companion(crate::senses::world_state::SleepCompanionState {
                mins,
                sound: wife_mind::slots::SleepVoiceMode::Whisper,
                phase,
                at: now,
            });
            assert_eq!(
                arbiter.evaluate(&sleep_wake, 23, now + 1.0),
                WakeVerdict::Approved,
                "expected {phase:?} to allow organic sleep-companion continuation"
            );
        }

        // P3 rejects voiced SleepCompanion wakes, keeping P3 silent/interruptible.
        world.record_sleep_companion(crate::senses::world_state::SleepCompanionState {
            mins: 75,
            sound: wife_mind::slots::SleepVoiceMode::Breath,
            phase: wife_mind::slots::SleepPhaseKind::P3,
            at: now + 2.0,
        });
        assert_eq!(
            arbiter.evaluate(&sleep_wake, 23, now + 3.0),
            WakeVerdict::Rejected("sleep_phase3_silent")
        );
        let mut silent_p3 = sleep_wake.clone();
        silent_p3.beat_mode = BeatMode::Silent;
        silent_p3.voice = false;
        assert_eq!(arbiter.evaluate(&silent_p3, 23, now + 3.0), WakeVerdict::Approved);
    }
}
