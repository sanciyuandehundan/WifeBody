use crate::core_types::clock::run_started;
use crate::storage::db::{Database, EventRow};

#[derive(Debug, Clone, Copy)]
pub struct PresenceQuery {
    pub now: f64,
    pub touched_at: Option<f64>,
    pub playing_now: Option<bool>,
    pub away_after: f64,
    pub mobile: Option<bool>,
}

pub const HERE_SECONDS: f64 = 120.0;
pub const AWAY_SECONDS: f64 = 1800.0;
pub const PLAYING_HOLD: f64 = 3.0 * 3600.0;
pub const MOBILE: &str = "wife-mobile";

/// Absence state comes from the structured listening result of his latest event.
pub fn last_presence(db: &Database, now: f64) -> (Option<f64>, bool) {
    db.last_master_presence(now)
}

/// Inspect only structured sources from local observers. Pick the latest boundary first, then check switches so disabled sources never leak forward.
pub fn desktop_event(db: &Database, modality: &str, since: f64, now: f64, before: i64) -> Option<EventRow> {
    db.desktop_event_before(modality, since, now, before)
}

pub fn playing(db: &Database, now: f64) -> bool {
    let since = run_started(db);
    desktop_event(db, "media", since, now, i64::MAX)
        .is_some_and(|e| e.meta["playing"] == true && e.meta["attended"] == true)
}

fn touched(db: &Database, now: f64) -> f64 {
    let began = run_started(db);
    db.latest_desktop_touch_at(began, now)
}

pub fn mobile_active(db: &Database, now: f64, touched_at: f64, away_after: f64) -> bool {
    db.latest_master_channel(now)
        .is_some_and(|(at, ch)| ch.as_deref() == Some(MOBILE) && at >= touched_at && now - at < away_after)
}

#[derive(Debug, Clone)]
pub struct PresenceInfo {
    pub state: String,
    pub spoke_at: Option<f64>,
    pub quiet_for: f64,
    pub playing: bool,
    pub mobile: bool,
    pub has_activity: bool,
}

pub fn presence(db: &Database, query: &PresenceQuery) -> PresenceInfo {
    let PresenceQuery {
        now,
        touched_at,
        playing_now,
        away_after,
        mobile,
    } = *query;
    let (spoke, announced_leave) = last_presence(db, now);

    let there: Option<f64> =
        db.latest_master_event_at_channels(now, &["text", "voice", "desktop"]);
    let touched_val = touched_at.filter(|t| *t <= now).unwrap_or_else(|| touched(db, now));
    let is_mobile =
        mobile.unwrap_or_else(|| mobile_active(db, now, touched_val.max(there.unwrap_or(0.0)), away_after));
    if is_mobile {
        let phone: Option<f64> = db.latest_master_event_at_channels(now, &[MOBILE]);
        let quiet = phone.map(|p| (now - p.max(touched_val)).max(0.)).unwrap_or(0.);
        return PresenceInfo {
            state: if quiet < HERE_SECONDS { "here" } else { "quiet" }.to_string(),
            spoke_at: spoke,
            quiet_for: quiet,
            playing: false,
            mobile: true,
            has_activity: phone.is_some() || touched_val > 0.0,
        };
    }

    let leaving = spoke.map(|sp| announced_leave && touched_val <= sp + 10.0).unwrap_or(false);
    let has_activity = there.is_some() || touched_val > 0.0;
    let active = there.unwrap_or(0.).max(touched_val);
    // Whenever this turn has a live snapshot, do not let earlier system audio, background window switches, or playback stops extend presence.
    let on = playing_now.unwrap_or_else(|| playing(db, now));

    if !has_activity {
        let state = if on && !leaving { "playing" } else { "unknown" };
        return PresenceInfo {
            state: state.to_string(),
            spoke_at: spoke,
            quiet_for: 0.0,
            playing: on,
            mobile: false,
            has_activity: false,
        };
    }

    let quiet = (now - active).max(0.0);
    let state = if quiet < HERE_SECONDS && !leaving {
        "here"
    } else if on && !leaving && quiet < PLAYING_HOLD {
        "playing"
    } else if quiet < away_after {
        "quiet"
    } else {
        "away"
    };
    PresenceInfo {
        state: state.to_string(),
        spoke_at: spoke,
        quiet_for: quiet,
        playing: on,
        mobile: false,
        has_activity: true,
    }
}
