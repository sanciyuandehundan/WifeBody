//! Layer 3 (`mind_loop/proactive_arbiter`): Single authoritative proactive wake arbiter.
//!
//! `ProactiveArbiter` is the **SOLE** caller of `ContinuousMind::run_proactive_turn(...)`.
//! All autonomous wake producers (`SubconsciousPump`, `ExternalAttention`, `ThinkingScheduler`,
//! `CerebellumRuntime`, `AsyncErrand` completions, `GoingOnScheduler`) submit typed
//! `WakeCandidate`s here.
//!
//! Enforces ONE unified policy & safety gate:
//! 1. Deadline expiry check,
//! 2. `EffectivePolicy` gate (proactive_enabled, DND hours — fixing the `due_thread` DND bypass!,
//!    quiet modes),
//! 3. Third-person social privacy guard (NEVER speaks aloud proactively when third person present),
//! 4. Global anti-nagging cooldown budget,
//! and writes `SenseSlotId::DueThread` / `SenseSlotId::ProactiveTrigger` cleanly before dispatch.

use std::sync::Arc;

use parking_lot::Mutex;
use wife_mind::brain::TurnRoute;
use wife_mind::daily_slices;
use wife_mind::policy::PolicyAuthority;
use wife_mind::slots::{SenseSlotId, SlotValue};
use wife_mind::snapshot::BeatMode;

use crate::senses::world_state::{Activation, LiveWorld};

/// Source of an autonomous wake candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WakeSource {
    FirstMeet,
    AsyncErrand,
    DueThread,
    Subconscious,
    ExternalAttention,
    CerebellumOverdue,
    ThinkingScheduler,
    GoingOn,
}

impl WakeSource {
    pub const fn default_priority(self) -> u8 {
        match self {
            Self::FirstMeet => 100,
            Self::AsyncErrand => 85,
            Self::DueThread => 75,
            Self::Subconscious => 65,
            Self::ExternalAttention => 60,
            Self::CerebellumOverdue => 55,
            Self::ThinkingScheduler => 45,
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
            WakeSource::AsyncErrand => "async_errand",
            WakeSource::DueThread => "due_thread",
            WakeSource::Subconscious => "subconscious",
            WakeSource::ExternalAttention => "attention",
            WakeSource::CerebellumOverdue => "cerebellum_overdue",
            WakeSource::ThinkingScheduler => "thinking",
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

    pub fn evaluate(&self, candidate: &WakeCandidate, local_hour: u8, now: f64) -> WakeVerdict {
        if let Some(dl) = candidate.deadline {
            if now > dl {
                return WakeVerdict::Rejected("deadline_expired");
            }
        }
        if let Some(ref owner) = candidate.expected_owner {
            if !owner.is_current() {
                return WakeVerdict::Rejected("stale_activation_owner");
            }
        }

        // 1. Third-person social privacy guard (applies unconditionally to all proactive wakes).
        if self.world.third_person_present(now) {
            return WakeVerdict::Rejected("third_person_privacy");
        }

        // 2. Single-source EffectivePolicy gate (honors DND even for DueThread!).
        let eff = self.policy.snapshot();
        let prefs = &eff.preferences;
        let is_first_meet = candidate.source == WakeSource::FirstMeet;

        if !is_first_meet && prefs.is_dnd_at(local_hour) {
            return WakeVerdict::Rejected("dnd_active");
        }
        if !is_first_meet
            && candidate.source != WakeSource::AsyncErrand
            && !prefs.proactive_enabled
        {
            return WakeVerdict::Rejected("proactive_disabled");
        }
        if !is_first_meet
            && candidate.source != WakeSource::AsyncErrand
            && (prefs.quiet_modes.is_quiet_for("meeting") || prefs.quiet_modes.is_quiet_for("sleep"))
        {
            return WakeVerdict::Rejected("quiet_mode_active");
        }

        // 3. Global anti-nagging cooldown budget (FirstMeet and high-priority AsyncErrand
        //    completions bypass the passive proactive cooldown).
        let bypass_cooldown = is_first_meet
            || (candidate.source == WakeSource::AsyncErrand && candidate.priority >= 80);
        if !bypass_cooldown {
            let st = self.state.lock();
            if let Some(last) = st.last_wake_at {
                if (now - last) < self.cooldown_secs {
                    return WakeVerdict::Rejected("global_cooldown");
                }
            }
        }

        WakeVerdict::Approved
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
        let verdict = self.evaluate(&candidate, local_hour, now);
        if verdict != WakeVerdict::Approved {
            return verdict;
        }

        let trigger = candidate.trigger_text.trim().to_string();
        if !trigger.is_empty() {
            match candidate.source {
                WakeSource::DueThread => {
                    self.world.set_sense_value(
                        SenseSlotId::DueThread,
                        SlotValue::DueThread {
                            summary: trigger.clone(),
                        },
                        now,
                    );
                }
                _ => {
                    self.world.set_sense_value(
                        SenseSlotId::ProactiveTrigger,
                        SlotValue::ProactiveTrigger {
                            reason: trigger.clone(),
                        },
                        now,
                    );
                }
            }
        }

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
            Ok(_) => {
                let mut st = self.state.lock();
                st.last_wake_at = Some(now);
                st.last_source = Some(candidate.source);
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
        if self.evaluate(&candidate, local_hour, now) != WakeVerdict::Approved {
            return Ok(None);
        }
        let trigger = candidate.trigger_text.trim().to_string();
        if !trigger.is_empty() {
            match candidate.source {
                WakeSource::DueThread => {
                    self.world.set_sense_value(
                        SenseSlotId::DueThread,
                        SlotValue::DueThread {
                            summary: trigger.clone(),
                        },
                        now,
                    );
                }
                _ => {
                    self.world.set_sense_value(
                        SenseSlotId::ProactiveTrigger,
                        SlotValue::ProactiveTrigger {
                            reason: trigger.clone(),
                        },
                        now,
                    );
                }
            }
        }
        let source = candidate.source;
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
        let mut st = self.state.lock();
        st.last_wake_at = Some(now);
        st.last_source = Some(source);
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
    fn due_thread_is_blocked_during_dnd_hours() {
        let overrides = CharacterPolicyOverrides::from_rows(vec![pref_row(json!({
            "proactive_enabled": true,
            "dnd_range": [22, 8]
        }))]);
        let policy = Arc::new(PolicyAuthority::new(
            HardwareMasterPolicy::default(),
            overrides,
        ));
        let world = Arc::new(LiveWorld::new());
        let arbiter = ProactiveArbiter::new(policy, world, 60.0);

        let due = WakeCandidate::new(WakeSource::DueThread, "check dinner plan", 0.85);
        assert_eq!(
            arbiter.evaluate(&due, 23, 1000.0),
            WakeVerdict::Rejected("dnd_active"),
            "DueThread MUST NEVER bypass DND hours"
        );
        assert_eq!(arbiter.evaluate(&due, 14, 1000.0), WakeVerdict::Approved);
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

        // Third-person privacy blocks even FirstMeet and AsyncErrand.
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
}
