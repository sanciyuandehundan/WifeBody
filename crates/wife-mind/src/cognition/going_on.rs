use crate::cognition::thinking::ProactivePolicy;
use crate::core_types::spec::MindSpec;

pub const GAP: f64 = 0.8;
pub const LATEST: f64 = 8.0;
pub const MOST: usize = 2;
pub const GOES_ON_AFTER: [&str; 4] = ["perception", "timer", "follow_up", "go_on"];

pub struct GoOnCheckRequest<'a> {
    pub enabled: bool,
    pub played: &'a str,
    pub cancelled: bool,
    pub has_follow_beat: bool,
    pub has_addon_id: bool,
    pub turn_kind: &'a str,
    pub turn_reason: &'a str,
    pub added: usize,
    pub policy: &'a ProactivePolicy,
    pub quiet: bool,
    pub brain_busy: bool,
    pub now: f64,
}

pub fn should_skip_go_on(req: &GoOnCheckRequest<'_>) -> Option<&'static str> {
    let max_added = MindSpec::global().thinking.go_on_max_added;
    if !req.enabled
        || req.played != "full"
        || req.cancelled
        || req.has_follow_beat
        || req.has_addon_id
        || (req.turn_kind == "auto" && !GOES_ON_AFTER.contains(&req.turn_reason))
        || req.added >= max_added
    {
        return Some("ineligible");
    }
    if req.policy.blocked(Some(req.now)) {
        return Some("blocked");
    }
    if req.policy.inner.lock().user_state == "away" {
        return Some("away");
    }
    if !req.quiet {
        return Some("he_speaks");
    }
    if req.brain_busy {
        return Some("busy");
    }
    None
}
