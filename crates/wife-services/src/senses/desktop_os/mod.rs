//! Layer 2a (`senses/desktop_os`): Focus Assist / power / call-in-use / SMTC / 3 micro-classifiers /
//! `gpu_pct` / `FgWindow` 1.5s dwell debounce -> writes `SlotId::{FgWindow, MediaPlaying, PcRhythm, BackAfter}`.
//!
//! Strictly Layer 2a: ZERO cross-sense imports, ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`.

use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use wife_core::output_bus::{OutputBus, OutputEvent};
use wife_mind::policy::{EffectivePolicy, HardwareMasterPolicy, PolicyAuthority, PreferencePolicy};
use wife_mind::presence::{AWAY_SECONDS, MOBILE};
use wife_mind::slots::{SenseSlotId, SlotValue};

pub use crate::drivers::win32_input::{
    call_in_use_state, clipboard_sequence_number, cursor_position, is_workstation_locked,
    power_battery_state, primary_screen_size, query_focused_control_info, spawn_raw_input_thread,
    user_notification_state, CallInUseState, CpuTimesSampler, GpuUtilizationSampler, KeyCategory,
    PowerBatteryState, RawInputSink, UserNotificationState, Win32IdleSource, XInputPoller,
};
pub use crate::drivers::win32_smtc::{
    try_smtc_media_control, MediaPlaybackType, MediaSessionDetails, MediaSessionInfo,
    MediaSessionReader, MediaTimelineInfo, MockMediaReader, PlaybackStatus, WinRtSmtcReader,
};
pub use crate::drivers::win32_window::{
    apply_window_policy, cached_process_category, cached_process_classification, capture_window,
    enumerate_visible_window_rects, enumerate_visible_windows, fast_path_process_classification,
    foreground_window, foreground_window_rect, has_game_binary_layout, idle_seconds,
    is_process_running, parse_process_classification_json, process_classifier_cache_key,
    process_classifier_proc_key, process_classifier_proc_title_key, window_access,
    ForegroundSnapshot, NativeProcessClassifier, ProcessClassification, ProcessClassifierBackend,
    ProcessClassifierCache, ProcessFlags, WindowRect, DESKTOP_TITLES, DWELL_SECONDS,
    VALID_PROCESS_CATEGORIES,
};
use crate::models::traits::{CapabilityHealth, ServicesSpec};
use crate::senses::world_state::{LiveWorld, SensoryPulse};
use crate::senses::{SenseId, SenseSocket};


/// Typed input for `MultiSurfacePresence::record_desktop_with_classification` (<= 5 params).
pub struct DesktopRecordRequest<'a> {
    pub snap: &'a ForegroundSnapshot,
    pub idle_secs: f64,
    pub media: Option<MediaSessionInfo>,
    pub policy: &'a PreferencePolicy,
    pub now: f64,
    pub classification: Option<&'a ProcessClassification>,
}

/// Typed input for `InputMicroDynamicsTracker::record_cursor_sample` (<= 5 params).
#[derive(Debug, Clone, Copy)]
pub struct CursorSampleInput {
    pub x: i32,
    pub y: i32,
    pub now: f64,
    pub screen_w: i32,
    pub screen_h: i32,
    pub media_playing: bool,
}

/// Typed input for `classify_focused_control_role` (<= 5 params, 0 adjacent bools).
#[derive(Debug, Clone, Copy)]
pub struct FocusedControlInput<'a> {
    pub process: &'a str,
    pub classification: Option<&'a ProcessClassification>,
    pub focus_class: &'a str,
    pub fullscreen: bool,
    pub is_password_style: bool,
    pub blocked: bool,
}

/// Typed input for `classify_away_kind` (0 adjacent bools).
#[derive(Debug, Clone, Copy)]
pub struct AwayCheckInput {
    pub workstation_locked: bool,
    pub effective_idle_secs: f64,
    pub media_playing: bool,
    pub gamepad_active: bool,
}

/// Typed input for `PerceptionWatcher::poll_desktop_micro_signals` (<= 5 params).
pub struct DesktopMicroPollInput<'a> {
    pub snap: &'a ForegroundSnapshot,
    pub os_idle_secs: f64,
    pub media: Option<&'a MediaSessionInfo>,
    pub timeline: Option<&'a MediaTimelineInfo>,
    pub clipboard_seq: u32,
    pub workstation_locked: bool,
    pub cpu_pct: Option<f64>,
    pub gpu_pct: Option<f64>,
    pub split_cue: Option<String>,
    pub focus_class: &'a str,
    pub is_password_focus: bool,
    pub now: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ActivityState {
    Idle,
    Work,
    Gaming {
        process: String,
        title: String,
    },
    WatchingVideo {
        app: String,
        title: String,
        fullscreen: bool,
    },
}

impl ActivityState {
    pub fn as_user_state(&self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Work => "work",
            Self::Gaming { .. } => "game",
            Self::WatchingVideo { .. } => "video",
        }
    }

    pub fn is_watching_video(&self) -> bool {
        matches!(self, Self::WatchingVideo { .. })
    }

    pub fn is_gaming(&self) -> bool {
        matches!(self, Self::Gaming { .. })
    }
}

/// Classifies foreground activity into Idle / Work / Gaming / WatchingVideo.
pub fn classify_activity(
    snap: &ForegroundSnapshot,
    idle_secs: f64,
    media: Option<&MediaSessionInfo>,
) -> ActivityState {
    classify_activity_with_classification(snap, idle_secs, media, None)
}

/// Classifies foreground activity using an optional cached Qwen4 process classification before
/// falling back to conservative heuristics.
pub fn classify_activity_with_classification(
    snap: &ForegroundSnapshot,
    idle_secs: f64,
    media: Option<&MediaSessionInfo>,
    classification: Option<&ProcessClassification>,
) -> ActivityState {
    let media_playing = media.map(|m| m.status.is_playing()).unwrap_or(false);
    let cat = classification
        .map(|c| c.category.as_str())
        .or_else(|| wife_core::privacy::is_os_shell_process(&snap.process).then_some("system"))
        .unwrap_or("other");

    if classification.is_some_and(|c| c.is_sensitive_privacy) {
        return ActivityState::Work;
    }

    // 1. Game detection: trust cached Qwen4 classification when available; otherwise fall back to binary layout.
    if let Some(cls) = classification {
        if cls.is_game && !snap.process.is_empty() {
            return ActivityState::Gaming {
                process: snap.process.clone(),
                title: snap.title.clone(),
            };
        }
    } else if cat == "other"
        && !snap.process.is_empty()
        && has_game_binary_layout(&snap.process)
    {
        return ActivityState::Gaming {
            process: snap.process.clone(),
            title: snap.title.clone(),
        };
    }

    // Attribute SMTC playback to this window only when it belongs to the foreground app.
    let media = media.filter(|m| m.belongs_to(&snap.process));
    let playing_here = media.is_some_and(|m| m.status.is_playing());
    if classification.is_some_and(|c| c.is_video_or_media)
        || (playing_here && snap.fullscreen && classification.is_none())
    {
        let title = media
            .filter(|m| !m.title.is_empty() && m.status.is_playing())
            .map(|m| m.title.clone())
            .unwrap_or_else(|| snap.title.clone());
        return ActivityState::WatchingVideo {
            app: snap.process.clone(),
            title,
            fullscreen: snap.fullscreen,
        };
    }

    // 3. Idle only when nothing is actively playing (watching without touching keyboard is NOT away).
    if idle_secs >= 300.0 && !media_playing {
        return ActivityState::Idle;
    }

    ActivityState::Work
}

/// Implements Wife's hard companion rule: never nag to sleep mid-video.
pub fn should_suppress_sleep_nudge(activity: &ActivityState) -> bool {
    activity.is_watching_video()
}

// -- PreferencePolicy hard gates for window/media metadata (single source of truth) --

type WindowAccess = Result<Option<ProcessClassification>, &'static str>;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DesktopSpace {
    pub present: bool,
    pub idle_secs: f64,
    pub last_active_at: f64,
    pub process: String,
    pub title: String,
    pub category: String,
    pub fullscreen: bool,
    pub activity: String,
    pub watching_video: bool,
    pub suppress_sleep_nudge: bool,
    pub screen_visible: bool,
    pub blocked_by_privacy: bool,
    pub media: Option<MediaSessionInfo>,
    #[serde(default)]
    pub media_details: Option<MediaSessionDetails>,
    #[serde(default)]
    pub notification_state: UserNotificationState,
    #[serde(default)]
    pub power: PowerBatteryState,
    #[serde(default)]
    pub call_in_use: CallInUseState,
    #[serde(default)]
    pub input_mode: Option<InputActivityMode>,
    #[serde(default)]
    pub hands_off_watching: bool,
    #[serde(default)]
    pub focused_control_role: Option<FocusedControlRole>,
    #[serde(default)]
    pub gpu_pct: Option<f64>,
}

pub type DesktopPerception = DesktopSpace;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MobileSpace {
    pub connected: bool,
    pub last_interaction_at: f64,
    pub location_hint: String,
    pub voice_input: bool,
    pub channel: String,
}

pub fn format_moving_away_cue(dist: f64) -> String {
    wife_i18n::global().her().fmt_percept_walk_away(dist as f32).into_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActiveSurface {
    Desktop,
    Mobile,
    Away,
}

/// Unified perception snapshot handed to `wife-mind`, keeping PC desktop space and mobile space
/// explicitly separated so she never confuses his phone surroundings with the desktop monitor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerceptionSnapshot {
    pub timestamp: f64,
    pub active_surface: ActiveSurface,
    pub user_present: bool,
    pub suppress_sleep_nudge: bool,
    pub desktop: DesktopSpace,
    pub mobile: MobileSpace,
    pub mind_summary: String,
}

impl PerceptionSnapshot {
    pub fn on_mobile(&self, last_route_mobile: bool) -> bool {
        match self.active_surface {
            ActiveSurface::Desktop => false,
            ActiveSurface::Mobile => true,
            ActiveSurface::Away => last_route_mobile,
        }
    }

    /// Proactivity, life, and reflection read activity and idle time from the same surface. Voice routing alone does not extend presence.
    pub fn activity_context(&self, mobile_route: bool) -> (String, bool, f64) {
        if self.on_mobile(mobile_route) {
            return ("mobile".into(), false, (self.timestamp - self.mobile.last_interaction_at).max(0.));
        }
        let d = &self.desktop;
        if self.active_surface == ActiveSurface::Away {
            return ("away".into(), false, d.idle_secs);
        }
        if d.blocked_by_privacy {
            return ("work".into(), false, d.idle_secs);
        }
        let video = d.watching_video || self.suppress_sleep_nudge;
        let foreground = d.media.as_ref().is_some_and(|m| m.status.is_playing() && m.belongs_to(&d.process));
        (if video { "video".to_string() } else { d.activity.clone() }, video || foreground, d.idle_secs)
    }

    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).unwrap_or_else(|_| json!({}))
    }
}

#[derive(Debug)]
pub struct MultiSurfacePresence {
    observed_at: f64,
    away_seconds: f64,
    desktop: DesktopSpace,
    mobile: MobileSpace,
}

impl Default for MultiSurfacePresence {
    fn default() -> Self {
        Self {
            observed_at: 0.0,
            away_seconds: AWAY_SECONDS,
            desktop: DesktopSpace::default(),
            mobile: MobileSpace::default(),
        }
    }
}

fn sanitize_media(
    media: Option<MediaSessionInfo>,
    policy: &PreferencePolicy,
) -> Option<MediaSessionInfo> {
    let mut m = media.filter(|m| m.status.is_playing())?;
    if policy.blocks_window(&m.app, &m.title) {
        return None;
    }
    m.title = policy.redact_window_title(&m.title);
    m.artist = policy.redact_window_title(&m.artist);
    Some(m)
}

impl MultiSurfacePresence {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_away_seconds(&mut self, away_seconds: f64) {
        if away_seconds.is_finite() && away_seconds > 0.0 {
            self.away_seconds = away_seconds;
        }
    }

    pub fn away_seconds(&self) -> f64 {
        self.away_seconds
    }

    pub fn record_desktop(
        &mut self,
        snap: &ForegroundSnapshot,
        idle_secs: f64,
        media: Option<MediaSessionInfo>,
        policy: &PreferencePolicy,
        now: f64,
    ) {
        self.record_desktop_with_classification(DesktopRecordRequest {
            snap,
            idle_secs,
            media,
            policy,
            now,
            classification: None,
        });
    }

    pub fn record_desktop_with_classification(&mut self, req: DesktopRecordRequest<'_>) {
        let access = window_access(req.policy, req.snap, None, false).and_then(|_| {
            if req.classification.is_some_and(|c| c.is_sensitive_privacy) {
                Err("sensitive_window")
            } else {
                Ok(req.classification.cloned())
            }
        });
        self.record_checked(req, access);
    }

    fn record_checked(&mut self, req: DesktopRecordRequest<'_>, access: WindowAccess) {
        let DesktopRecordRequest {
            snap,
            idle_secs,
            media,
            policy,
            now,
            ..
        } = req;
        let blocked = access.is_err();
        let classification = access.as_ref().ok().and_then(Option::as_ref);
        let safe_media = if blocked { None } else { sanitize_media(media, policy) };
        let playing_here = safe_media.as_ref().is_some_and(|m| m.belongs_to(&snap.process));
        let away_secs = policy.away_seconds();
        self.away_seconds = away_secs;
        let idle_secs = if idle_secs.is_finite() && idle_secs >= 0. { idle_secs } else { away_secs };

        // A player can keep an already-started viewing session alive, but its timer events must not steal desktop focus back.
        self.observed_at = now;
        if idle_secs < away_secs {
            self.desktop.last_active_at = self.desktop.last_active_at.max(now - idle_secs);
        }
        self.desktop.idle_secs = idle_secs;
        self.desktop.present = idle_secs < away_secs
            || (playing_here && self.desktop.last_active_at > self.mobile.last_interaction_at);
        self.desktop.screen_visible = policy.sees_screen && !blocked;
        self.desktop.blocked_by_privacy = blocked;

        if blocked {
            self.desktop.process.clear();
            self.desktop.title.clear();
            self.desktop.category = "private".into();
            self.desktop.fullscreen = false;
            self.desktop.activity = "work".into();
            self.desktop.watching_video = false;
            self.desktop.suppress_sleep_nudge = false;
            self.desktop.media = None;
            return;
        }

        let activity =
            classify_activity_with_classification(snap, idle_secs, safe_media.as_ref(), classification);
        let suppress = should_suppress_sleep_nudge(&activity);

        let redacted_title = policy.redact_window_title(&snap.title);
        let cat = classification
            .map(|c| c.category.clone())
            .or_else(|| wife_core::privacy::is_os_shell_process(&snap.process).then(|| "system".to_string()))
            .or_else(|| cached_process_category(&snap.process))
            .unwrap_or_else(|| "other".to_string());
        self.desktop.process = snap.process.clone();
        self.desktop.title = redacted_title;
        self.desktop.category = match classification {
            Some(cls) if cls.is_game => "game".to_string(),
            _ => cat,
        };
        self.desktop.fullscreen = snap.fullscreen;
        self.desktop.activity = activity.as_user_state().to_string();
        self.desktop.watching_video = activity.is_watching_video();
        self.desktop.suppress_sleep_nudge = suppress;
        self.desktop.media = safe_media;
    }

    /// Updates mobile-side presence independently of desktop window/media state.
    pub fn record_mobile(
        &mut self,
        connected: bool,
        location_hint: impl Into<String>,
        voice_input: bool,
        now: f64,
    ) {
        if now < self.mobile.last_interaction_at {
            return;
        }
        self.mobile.connected = connected;
        if connected {
            self.mobile.last_interaction_at = now;
        }
        self.mobile.location_hint = location_hint.into();
        self.mobile.voice_input = voice_input;
        self.mobile.channel = MOBILE.to_string();
    }

    pub fn snapshot(&self, now: f64) -> PerceptionSnapshot {
        let away_secs = self.away_seconds;
        let mobile_fresh = self.mobile.connected
            && self.mobile.last_interaction_at > 0.0
            && (0.0..away_secs).contains(&(now - self.mobile.last_interaction_at));
        let desktop_fresh = self.desktop.present
            && self.desktop.last_active_at > 0.0
            && (0.0..away_secs).contains(&(now - self.observed_at))
            && self.desktop.last_active_at > self.mobile.last_interaction_at;

        let active_surface = if desktop_fresh {
            ActiveSurface::Desktop
        } else if mobile_fresh {
            ActiveSurface::Mobile
        } else {
            ActiveSurface::Away
        };

        let user_present = active_surface != ActiveSurface::Away;
        let suppress_sleep_nudge =
            active_surface == ActiveSurface::Desktop && self.desktop.suppress_sleep_nudge;

        let mind_summary = match active_surface {
            ActiveSurface::Mobile => {
                let place = if self.mobile.location_hint.is_empty() {
                    wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptMobile).into_string()
                } else {
                    self.mobile.location_hint.clone()
                };
                if self.mobile.voice_input {
                    wife_i18n::global().her().fmt_percept_mobile_voice(&place).into_string()
                } else {
                    wife_i18n::global().her().fmt_percept_mobile_text(&place).into_string()
                }
            }
            ActiveSurface::Desktop => {
                if self.desktop.blocked_by_privacy {
                    wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptPcRedacted).into_string()
                } else if self.desktop.watching_video {
                    let what = self
                        .desktop
                        .media
                        .as_ref()
                        .filter(|m| m.belongs_to(&self.desktop.process) && !m.title.is_empty())
                        .map(|m| m.title.as_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or(self.desktop.title.as_str());
                    if what.is_empty() {
                        wife_i18n::global().her().fmt_percept_pc_video_proc(&self.desktop.process).into_string()
                    } else {
                        wife_i18n::global().her().fmt_percept_pc_video(&what).into_string()
                    }
                } else if self.desktop.activity == "game" {
                    if self.desktop.title.is_empty() {
                        wife_i18n::global().her().fmt_percept_pc_game_proc(&self.desktop.process).into_string()
                    } else {
                        wife_i18n::global().her().fmt_percept_pc_game(&self.desktop.title).into_string()
                    }
                } else if !self.desktop.process.is_empty() {
                    if self.desktop.title.is_empty() {
                        wife_i18n::global().her().fmt_percept_pc_app_proc(&self.desktop.process).into_string()
                    } else {
                        wife_i18n::global().her().fmt_percept_pc_app(&self.desktop.process, &self.desktop.title).into_string()
                    }
                } else {
                    wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptPcHere).into_string()
                }
            }
            ActiveSurface::Away => wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptAway).into_string(),
        };

        PerceptionSnapshot {
            timestamp: now,
            active_surface,
            user_present,
            suppress_sleep_nudge,
            desktop: if active_surface == ActiveSurface::Desktop {
                self.desktop.clone()
            } else {
                DesktopSpace {
                    idle_secs: self.desktop.idle_secs,
                    last_active_at: self.desktop.last_active_at,
                    blocked_by_privacy: self.observed_at > 0. || self.mobile.last_interaction_at > 0.,
                    ..Default::default()
                }
            },
            mobile: self.mobile.clone(),
            mind_summary,
        }
    }
}

// -- Sense 5: Zero-VRAM PC keyboard/mouse micro-rhythm tracker (no key hooks!) --

/// Tracks continuous active focus duration, brief micro-pauses, and 1-minute window switch rate
/// strictly from `GetLastInputInfo` (`idle_s`) deltas and foreground window transitions - never
/// installs any keyboard or mouse hook.
#[derive(Debug, Clone, Default)]
pub struct InputRhythmTracker {
    pub continuous_active_mins: f64,
    pub micro_pause_secs: f64,
    pub window_switch_1m: usize,
    active_start_at: Option<f64>,
    last_window: Option<(String, String)>,
    switch_times: VecDeque<f64>,
}

impl InputRhythmTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.continuous_active_mins = 0.0;
        self.micro_pause_secs = 0.0;
        self.window_switch_1m = 0;
        self.active_start_at = None;
        self.last_window = None;
        self.switch_times.clear();
    }

    /// Samples one polling tick using `idle_s`, optional foreground `(process, title)`, and timestamp `now`.
    pub fn update(&mut self, idle_s: f64, window: Option<(&str, &str)>, now: f64) {
        let idle = idle_s.max(0.0);

        // 1. Track 1-minute window switch frequency
        if let Some((proc_name, title)) = window {
            if !proc_name.is_empty() {
                let cur = (proc_name.to_string(), title.to_string());
                if let Some(prev) = &self.last_window {
                    if prev != &cur {
                        self.switch_times.push_back(now);
                        self.last_window = Some(cur);
                    }
                } else {
                    self.last_window = Some(cur);
                }
            }
        }
        while let Some(&front) = self.switch_times.front() {
            if now - front > 60.0 {
                self.switch_times.pop_front();
            } else {
                break;
            }
        }
        self.window_switch_1m = self.switch_times.len();

        // 2. Track continuous active duration vs brief micro-pause vs AFK (>= 300s)
        if idle >= 300.0 {
            self.active_start_at = None;
            self.continuous_active_mins = 0.0;
            self.micro_pause_secs = 0.0;
        } else if idle < 15.0 {
            let start = *self
                .active_start_at
                .get_or_insert_with(|| (now - idle).max(0.0));
            self.continuous_active_mins = ((now - start).max(0.0)) / 60.0;
            self.micro_pause_secs = 0.0;
        } else {
            // Brief 15s..300s pause while still at desk
            self.micro_pause_secs = idle;
            if let Some(start) = self.active_start_at {
                self.continuous_active_mins = ((now - start).max(0.0)) / 60.0;
            }
        }
    }

    /// Returns a concise natural Chinese summary when notable rhythm cues exist, or an empty string
    /// during ordinary desk activity (`<25m` focus, `<15s` pause, `<10` switches/min).
    pub fn format_summary(&self) -> String {
        if self.continuous_active_mins < 25.0
            && self.micro_pause_secs < 15.0
            && self.window_switch_1m < 10
        {
            return String::new();
        }
        let mut parts = Vec::new();
        if self.continuous_active_mins >= 25.0 {
            let mins = self.continuous_active_mins.floor() as i64;
            parts.push(wife_i18n::global().her().fmt_percept_focus_mins(mins as u32).into_string());
        }
        if self.micro_pause_secs >= 15.0 {
            let secs = self.micro_pause_secs.round() as i64;
            parts.push(wife_i18n::global().her().fmt_percept_pause_secs(secs as u32).into_string());
        }
        if self.window_switch_1m >= 10 {
            parts.push(wife_i18n::global().her().fmt_percept_switches_1m(self.window_switch_1m as u32).into_string());
        }
        parts.join("; ")
    }
}

// -- Wave 10A-2: Desktop Micro-Perception (Win32 Raw Input, SMTC Timeline, Zero-Privacy Copy Chain, Compute Load & Salience Gate) --

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SalientCue {
    pub key: String,
    pub text: String,
    pub priority: u8,
}

impl SalientCue {
    pub fn new(key: impl Into<String>, text: impl Into<String>, priority: u8) -> Self {
        Self {
            key: key.into(),
            text: text.into(),
            priority,
        }
    }
}

/// Stateless one-shot salience selector (deduplicates, ranks by priority, caps at `max_cues`).
pub fn select_salient_cues(candidates: &[SalientCue], max_cues: usize) -> Vec<String> {
    if candidates.is_empty() || max_cues == 0 {
        return Vec::new();
    }
    let mut indexed: Vec<(usize, &SalientCue)> = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.text.trim().is_empty())
        .collect();
    indexed.sort_by(|(ia, a), (ib, b)| b.priority.cmp(&a.priority).then_with(|| ia.cmp(ib)));
    let mut seen_keys: HashSet<String> = HashSet::new();
    let mut seen_texts: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for (_, cue) in indexed {
        if out.len() >= max_cues {
            break;
        }
        let text = cue.text.trim().to_string();
        let key = if cue.key.trim().is_empty() {
            text.clone()
        } else {
            cue.key.trim().to_string()
        };
        if seen_keys.insert(key) && seen_texts.insert(text.clone()) {
            out.push(text);
        }
    }
    out
}

/// Stateful Salience Delta Gate: outputs 0 cues when idle/unchanged, at most `max_cues` (default 3)
/// freshest high-priority cues per tick, with per-category cooldown deduplication.
#[derive(Debug, Clone)]
pub struct SalienceDeltaGate {
    max_cues: usize,
    cooldown_secs: f64,
    last_emitted_by_key: HashMap<String, f64>,
    last_emitted_by_text: HashMap<String, f64>,
}

impl Default for SalienceDeltaGate {
    fn default() -> Self {
        Self::new(3, 90.0)
    }
}

impl SalienceDeltaGate {
    pub fn new(max_cues: usize, cooldown_secs: f64) -> Self {
        Self {
            max_cues: max_cues.clamp(1, 3),
            cooldown_secs: cooldown_secs.max(1.0),
            last_emitted_by_key: HashMap::new(),
            last_emitted_by_text: HashMap::new(),
        }
    }

    pub fn reset(&mut self) {
        self.last_emitted_by_key.clear();
        self.last_emitted_by_text.clear();
    }

    pub fn select(&mut self, candidates: &[SalientCue], now: f64) -> Vec<String> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let mut eligible: Vec<SalientCue> = Vec::new();
        for cue in candidates {
            let text = cue.text.trim();
            if text.is_empty() {
                continue;
            }
            let key = if cue.key.trim().is_empty() {
                text
            } else {
                cue.key.trim()
            };
            let key_cooling = self
                .last_emitted_by_key
                .get(key)
                .map(|&ts| now >= ts && now - ts < self.cooldown_secs)
                .unwrap_or(false);
            let text_cooling = self
                .last_emitted_by_text
                .get(text)
                .map(|&ts| now >= ts && now - ts < self.cooldown_secs)
                .unwrap_or(false);
            if !key_cooling && !text_cooling {
                eligible.push(SalientCue {
                    key: key.to_string(),
                    text: text.to_string(),
                    priority: cue.priority,
                });
            }
        }
        let chosen = select_salient_cues(&eligible, self.max_cues);
        for text in &chosen {
            self.last_emitted_by_text.insert(text.clone(), now);
            if let Some(c) = eligible.iter().find(|e| e.text == *text) {
                self.last_emitted_by_key.insert(c.key.clone(), now);
            }
        }
        chosen
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputActivityMode {
    Idle,
    Typing,
    KeyboardMouseGaming,
    GamepadGaming,
}

/// Pure-Rust micro-dynamics classifier fed by Windows Raw Input, `GetCursorPos`, and `XInputGetState`.
/// Privacy invariant: holds ZERO plaintext characters, key strings, or IME text.
#[derive(Debug, Clone, Default)]
pub struct InputMicroDynamicsTracker {
    recent_keys: VecDeque<(KeyCategory, f64)>,
    typed_burst_count: usize,
    last_typed_at: Option<f64>,
    backspace_burst_count: usize,
    select_all_armed_at: Option<f64>,
    pending_deleted_at: Option<f64>,
    enter_times: VecDeque<f64>,
    click_points: VecDeque<(i32, i32, f64)>,
    wheel_events: VecDeque<(i32, f64)>,
    wheel_cluster_last_at: Option<f64>,
    wheel_cluster_notches: usize,
    wheel_read_rounds: usize,
    cursor_samples: VecDeque<(i32, i32, f64)>,
    cursor_still_since: Option<(i32, i32, f64)>,
    hands_off_watching: bool,
    last_gamepad_active_at: Option<f64>,
    recent_mouse_motion_count: VecDeque<f64>,
    pending_cues: Vec<SalientCue>,
}

impl InputMicroDynamicsTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn record_gamepad_active(&mut self, now: f64) {
        self.last_gamepad_active_at = Some(now);
    }

    pub fn is_gamepad_active(&self, now: f64) -> bool {
        self.last_gamepad_active_at
            .map(|ts| now >= ts && now - ts <= 15.0)
            .unwrap_or(false)
    }

    /// Refreshes desk presence when an XInput gamepad is active, eliminating gamepad AFK false positives.
    pub fn effective_idle_secs(&self, os_idle_secs: f64, now: f64) -> f64 {
        let base = os_idle_secs.max(0.0);
        if let Some(gp_ts) = self.last_gamepad_active_at {
            if now >= gp_ts {
                return base.min(now - gp_ts);
            }
        }
        base
    }

    pub fn is_hands_off_watching(&self) -> bool {
        self.hands_off_watching
    }

    pub fn record_key(&mut self, cat: KeyCategory, now: f64, sensitive_context: bool) {
        if sensitive_context {
            self.typed_burst_count = 0;
            self.backspace_burst_count = 0;
            self.pending_deleted_at = None;
            self.select_all_armed_at = None;
            return;
        }
        self.recent_keys.push_back((cat, now));
        while let Some(&(_, ts)) = self.recent_keys.front() {
            if now - ts > 10.0 {
                self.recent_keys.pop_front();
            } else {
                break;
            }
        }

        match cat {
            KeyCategory::Text | KeyCategory::Wasd => {
                if let Some(last) = self.last_typed_at {
                    if now - last > 8.0 {
                        self.typed_burst_count = 0;
                    }
                }
                self.typed_burst_count += 1;
                self.last_typed_at = Some(now);
                self.backspace_burst_count = 0;
                self.pending_deleted_at = None;
                self.select_all_armed_at = None;
            }
            KeyCategory::SelectAll => {
                if self.typed_burst_count >= 8 {
                    self.select_all_armed_at = Some(now);
                }
            }
            KeyCategory::Backspace => {
                let select_all_recent = self
                    .select_all_armed_at
                    .map(|ts| now - ts <= 3.0)
                    .unwrap_or(false);
                if self.typed_burst_count >= 8 {
                    self.backspace_burst_count += 1;
                    let wiped = select_all_recent
                        || self.backspace_burst_count >= self.typed_burst_count.min(8);
                    if wiped {
                        self.pending_deleted_at = Some(now);
                        self.typed_burst_count = 0;
                        self.backspace_burst_count = 0;
                        self.select_all_armed_at = None;
                    }
                }
            }
            KeyCategory::Enter => {
                self.typed_burst_count = 0;
                self.backspace_burst_count = 0;
                self.pending_deleted_at = None;
                self.select_all_armed_at = None;
                self.enter_times.push_back(now);
                while let Some(&ts) = self.enter_times.front() {
                    if now - ts > 2.0 {
                        self.enter_times.pop_front();
                    } else {
                        break;
                    }
                }
                if self.enter_times.len() >= 4 {
                    self.enter_times.clear();
                    self.pending_cues.push(SalientCue::new(
                        "frustrated_enter",
                        wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptEnterBurst).into_string(),
                        88,
                    ));
                }
            }
            KeyCategory::GameNav | KeyCategory::Other => {}
        }
    }

    pub fn record_mouse_click(&mut self, x: i32, y: i32, now: f64, sensitive_context: bool) {
        if sensitive_context {
            self.click_points.clear();
            return;
        }
        self.recent_mouse_motion_count.push_back(now);
        while let Some(&ts) = self.recent_mouse_motion_count.front() {
            if now - ts > 10.0 {
                self.recent_mouse_motion_count.pop_front();
            } else {
                break;
            }
        }
        self.click_points.push_back((x, y, now));
        while let Some(&(_, _, ts)) = self.click_points.front() {
            if now - ts > 1.5 {
                self.click_points.pop_front();
            } else {
                break;
            }
        }
        if self.click_points.len() >= 6 {
            let (ax, ay, _) = self.click_points[0];
            let clustered = self
                .click_points
                .iter()
                .all(|&(cx, cy, _)| (cx - ax).abs() <= 16 && (cy - ay).abs() <= 16);
            if clustered {
                self.click_points.clear();
                self.pending_cues.push(SalientCue::new(
                    "frustrated_click",
                    wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptClickBurst).into_string(),
                    86,
                ));
            }
        }
    }

    pub fn record_wheel(&mut self, delta: i32, now: f64) {
        if delta == 0 {
            return;
        }
        self.wheel_events.push_back((delta, now));
        while let Some(&(_, ts)) = self.wheel_events.front() {
            if now - ts > 2.0 {
                self.wheel_events.pop_front();
            } else {
                break;
            }
        }
        // 1. High-speed unidirectional skim
        if self.wheel_events.len() >= 6 {
            let all_pos = self.wheel_events.iter().all(|&(d, _)| d > 0);
            let all_neg = self.wheel_events.iter().all(|&(d, _)| d < 0);
            let total_abs: i64 = self.wheel_events.iter().map(|&(d, _)| (d as i64).abs()).sum();
            if (all_pos || all_neg) && total_abs >= 6 * 120 {
                self.wheel_events.clear();
                self.wheel_read_rounds = 0;
                self.pending_cues.push(SalientCue::new(
                    "wheel_fast_skim",
                    wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptFastScroll).into_string(),
                    72,
                ));
                return;
            }
        }
        // 2. Step-pause careful reading: 1-4 notches, pause 3..=10s, repeat >= 3 rounds
        match self.wheel_cluster_last_at {
            None => {
                self.wheel_cluster_last_at = Some(now);
                self.wheel_cluster_notches = 1;
                self.wheel_read_rounds = 1;
            }
            Some(prev_ts) => {
                let gap = (now - prev_ts).max(0.0);
                if gap <= 1.5 {
                    self.wheel_cluster_notches += 1;
                    self.wheel_cluster_last_at = Some(now);
                    if self.wheel_cluster_notches > 5 {
                        self.wheel_read_rounds = 0;
                    }
                } else if (3.0..=10.0).contains(&gap) {
                    self.wheel_read_rounds += 1;
                    self.wheel_cluster_notches = 1;
                    self.wheel_cluster_last_at = Some(now);
                    if self.wheel_read_rounds >= 3 {
                        self.wheel_read_rounds = 0;
                        self.pending_cues.push(SalientCue::new(
                            "wheel_careful_read",
                            wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptCarefulScroll).into_string(),
                            68,
                        ));
                    }
                } else {
                    self.wheel_cluster_last_at = Some(now);
                    self.wheel_cluster_notches = 1;
                    self.wheel_read_rounds = 1;
                }
            }
        }
    }

    pub fn record_cursor_sample(&mut self, sample: CursorSampleInput) {
        let CursorSampleInput {
            x,
            y,
            now,
            screen_w,
            screen_h,
            media_playing,
        } = sample;
        if let Some(&(px, py, _)) = self.cursor_samples.back() {
            if (x - px).abs() > 2 || (y - py).abs() > 2 {
                self.recent_mouse_motion_count.push_back(now);
                while let Some(&ts) = self.recent_mouse_motion_count.front() {
                    if now - ts > 10.0 {
                        self.recent_mouse_motion_count.pop_front();
                    } else {
                        break;
                    }
                }
            }
        }
        self.cursor_samples.push_back((x, y, now));
        while let Some(&(_, _, ts)) = self.cursor_samples.front() {
            if now - ts > 6.0 {
                self.cursor_samples.pop_front();
            } else {
                break;
            }
        }

        // Corner/edge parked detection for hands-off watching or gamepad state
        let near_edge = screen_w > 100
            && screen_h > 100
            && (x <= 48 || x >= screen_w - 48 || y <= 48 || y >= screen_h - 48);
        match self.cursor_still_since {
            Some((sx, sy, since)) if (x - sx).abs() <= 4 && (y - sy).abs() <= 4 => {
                self.hands_off_watching =
                    near_edge && (now - since >= 20.0) && (media_playing || self.is_gamepad_active(now));
            }
            _ => {
                self.cursor_still_since = Some((x, y, now));
                self.hands_off_watching = false;
            }
        }

        // 1. Erratic frustrated mouse shake within 1.5s: >= 900px travel + >= 4 direction reversals
        let recent_fast: Vec<(i32, i32, f64)> = self
            .cursor_samples
            .iter()
            .copied()
            .filter(|&(_, _, ts)| now - ts <= 1.5)
            .collect();
        if recent_fast.len() >= 6 {
            let mut total_dist = 0.0f64;
            let mut reversals = 0usize;
            let mut prev_dx = 0i32;
            for win in recent_fast.windows(2) {
                let dx = win[1].0 - win[0].0;
                let dy = win[1].1 - win[0].1;
                total_dist += ((dx * dx + dy * dy) as f64).sqrt();
                if dx.abs() >= 30 {
                    if prev_dx != 0 && prev_dx.signum() != dx.signum() {
                        reversals += 1;
                    }
                    prev_dx = dx;
                }
            }
            if total_dist >= 900.0 && reversals >= 4 {
                self.cursor_samples.clear();
                self.pending_cues.push(SalientCue::new(
                    "cursor_shake",
                    wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptMouseShake).into_string(),
                    78,
                ));
                return;
            }
        }

        // 2. Slow horizontal line-by-line reading
        if self.cursor_samples.len() >= 6 {
            let first = self.cursor_samples[0];
            let last = *self.cursor_samples.back().unwrap();
            let dt = (last.2 - first.2).max(0.0);
            let total_dx = last.0 - first.0;
            let max_dy = self
                .cursor_samples
                .iter()
                .map(|&(_, cy, _)| (cy - first.1).abs())
                .max()
                .unwrap_or(999);
            let monotonic_steps = self
                .cursor_samples
                .iter()
                .collect::<Vec<_>>()
                .windows(2)
                .filter(|w| w[1].0 >= w[0].0 && (w[1].1 - w[0].1).abs() <= 10)
                .count();
            let speed = if dt > 0.1 { (total_dx as f64) / dt } else { 0.0 };
            if dt >= 1.5
                && total_dx >= 120
                && max_dy <= 16
                && monotonic_steps + 1 >= self.cursor_samples.len()
                && (15.0..=260.0).contains(&speed)
            {
                self.cursor_samples.clear();
                self.pending_cues.push(SalientCue::new(
                    "cursor_line_read",
                    wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptMouseRead).into_string(),
                    62,
                ));
            }
        }
    }

    pub fn activity_mode(&self, now: f64) -> InputActivityMode {
        if self.is_gamepad_active(now) {
            return InputActivityMode::GamepadGaming;
        }
        let mut text_n = 0usize;
        let mut wasd_n = 0usize;
        let mut nav_n = 0usize;
        for &(cat, ts) in &self.recent_keys {
            if now - ts > 10.0 {
                continue;
            }
            match cat {
                KeyCategory::Text => text_n += 1,
                KeyCategory::Wasd => wasd_n += 1,
                KeyCategory::GameNav => nav_n += 1,
                _ => {}
            }
        }
        let total = text_n + wasd_n + nav_n;
        let mouse_active = self
            .recent_mouse_motion_count
            .iter()
            .filter(|&&ts| now - ts <= 10.0)
            .count()
            >= 3;
        if total >= 6 {
            let game_ratio = ((wasd_n + nav_n) as f64) / (total as f64);
            if game_ratio >= 0.70 && mouse_active {
                return InputActivityMode::KeyboardMouseGaming;
            }
            if text_n + wasd_n >= 6 && (text_n as f64) / (total as f64) >= 0.30 {
                return InputActivityMode::Typing;
            }
        }
        InputActivityMode::Idle
    }

    pub fn poll_cues(&mut self, now: f64, sensitive_context: bool) -> Vec<SalientCue> {
        if sensitive_context {
            self.pending_deleted_at = None;
            self.pending_cues.clear();
            return Vec::new();
        }
        if let Some(del_ts) = self.pending_deleted_at {
            if now - del_ts >= 2.5 {
                self.pending_deleted_at = None;
                self.pending_cues.push(SalientCue::new(
                    "typing_backspace_wipe",
                    wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptBackspaceClear).into_string(),
                    92,
                ));
            }
        }
        std::mem::take(&mut self.pending_cues)
    }
}

/// Zero-privacy copy-to-browser search chain tracker: polls ONLY `GetClipboardSequenceNumber()`
/// (u32 counter) and NEVER reads clipboard text or calls `GetClipboardData`.
#[derive(Debug, Clone, Default)]
pub struct ClipboardSearchChainTracker {
    last_seq: Option<u32>,
    last_coding_copy_at: Option<f64>,
}

impl ClipboardSearchChainTracker {
    pub fn new() -> Self {
        Self::default()
    }

    fn is_editor_or_terminal(process: &str, category: Option<&str>) -> bool {
        let p = process.to_ascii_lowercase();
        category == Some("work")
            || matches!(
                p.as_str(),
                "powershell.exe" | "pwsh.exe" | "cmd.exe" | "wt.exe" | "windowsterminal.exe"
            )
    }

    pub fn update(
        &mut self,
        seq: u32,
        process: &str,
        now: f64,
        blocked: bool,
    ) -> Option<SalientCue> {
        let cat = cached_process_category(process);
        self.update_with_category(seq, process, cat.as_deref(), now, blocked)
    }

    pub fn update_with_category(
        &mut self,
        seq: u32,
        process: &str,
        category: Option<&str>,
        now: f64,
        blocked: bool,
    ) -> Option<SalientCue> {
        let prev = self.last_seq.replace(seq);
        if blocked {
            self.last_coding_copy_at = None;
            return None;
        }
        if let Some(prev_seq) = prev {
            if seq != prev_seq && Self::is_editor_or_terminal(process, category) {
                self.last_coding_copy_at = Some(now);
            }
        }
        if let Some(copy_ts) = self.last_coding_copy_at {
            if now - copy_ts > 5.0 {
                self.last_coding_copy_at = None;
            } else if category == Some("browser") {
                self.last_coding_copy_at = None;
                return Some(SalientCue::new(
                    "copy_to_browser",
                    wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptCopySearch).into_string(),
                    85,
                ));
            }
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FocusedControlRole {
    Terminal,
    CodeEditor,
    BrowserAddressOrSearch,
    VideoFullscreen,
    SensitiveSkipped,
    Unknown,
}

/// Whitelisted focused-control role classifier (immediately returns `SensitiveSkipped` on password
/// style or privacy-blacklisted windows).
pub fn classify_focused_control_role(input: FocusedControlInput<'_>) -> FocusedControlRole {
    let FocusedControlInput {
        process,
        classification,
        focus_class,
        fullscreen,
        is_password_style,
        blocked,
    } = input;
    if blocked || is_password_style || classification.is_some_and(|c| c.is_sensitive_privacy) {
        return FocusedControlRole::SensitiveSkipped;
    }
    let proc_low = process.to_ascii_lowercase();
    let cls_low = focus_class.to_ascii_lowercase();
    if fullscreen && classification.is_some_and(|c| c.is_video_or_media) {
        return FocusedControlRole::VideoFullscreen;
    }
    if matches!(
        proc_low.as_str(),
        "wt.exe" | "windowsterminal.exe" | "powershell.exe" | "pwsh.exe" | "cmd.exe"
    ) || cls_low.contains("consolewindowclass")
        || cls_low.contains("cascadia")
    {
        return FocusedControlRole::Terminal;
    }
    if classification.is_some_and(|c| c.category == "work") {
        return FocusedControlRole::CodeEditor;
    }
    if classification.is_some_and(|c| c.category == "browser")
        && (cls_low.contains("omnibox") || cls_low.contains("edit"))
    {
        return FocusedControlRole::BrowserAddressOrSearch;
    }
    FocusedControlRole::Unknown
}

/// Tracks SMTC media timeline micro-events: sudden pause at MM:SS, 10-45s rewind to rewatch,
/// and >= 3 track skips within 60 seconds.
#[derive(Debug, Clone, Default)]
pub struct MediaTimelineTracker {
    last_app: String,
    last_title: String,
    last_status: Option<PlaybackStatus>,
    last_position_secs: Option<f64>,
    last_updated_at: f64,
    track_change_times: VecDeque<f64>,
}

impl MediaTimelineTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(
        &mut self,
        media: Option<&MediaSessionInfo>,
        timeline: Option<&MediaTimelineInfo>,
        now: f64,
        video: bool,
    ) -> Vec<SalientCue> {
        let mut out = Vec::new();
        let Some(m) = media else {
            *self = Self::default();
            return out;
        };
        if self.last_app != m.app {
            *self = Self { last_app: m.app.clone(), ..Self::default() };
        }
        let same_track = !self.last_title.is_empty() && self.last_title == m.title;

        // 1. Track skip frequency (>= 3 distinct switches in 60s)
        if !m.title.is_empty() && !self.last_title.is_empty() && !same_track {
            self.track_change_times.push_back(now);
            while let Some(&ts) = self.track_change_times.front() {
                if now - ts > 60.0 {
                    self.track_change_times.pop_front();
                } else {
                    break;
                }
            }
            if self.track_change_times.len() >= 3 {
                self.track_change_times.clear();
                out.push(SalientCue::new(
                    "smtc_rapid_skip",
                    wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptSkipSongs).into_string(),
                    76,
                ));
            }
        }

        // 2. Sudden pause on video/podcast
        if same_track
            && self.last_status == Some(PlaybackStatus::Playing)
            && m.status == PlaybackStatus::Paused
            && video
        {
            if let Some(pos) = timeline
                .map(|t| t.position_secs)
                .or(self.last_position_secs)
                .filter(|&p| p >= 5.0)
            {
                let total_s = pos.round() as u64;
                let mins = total_s / 60;
                let secs = total_s % 60;
                out.push(SalientCue::new(
                    "smtc_sudden_pause",
                    wife_i18n::global().her().fmt_percept_video_pause(&format!("{mins:02}:{secs:02}")).into_string(),
                    82,
                ));
            }
        }

        // 3. Rewind 10-45s on the same track/video
        if same_track {
            if let (Some(prev_pos), Some(cur_pos)) =
                (self.last_position_secs, timeline.map(|t| t.position_secs))
            {
                let rewind = prev_pos - cur_pos;
                if (10.0..=45.0).contains(&rewind) {
                    let msg = if (15.0..=25.0).contains(&rewind) {
                        wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptVideoRewind20).into_string()
                    } else {
                        wife_i18n::global().her().fmt_percept_video_rewind(rewind.round().max(0.0) as u32).into_string()
                    };
                    out.push(SalientCue::new("smtc_rewind", msg, 80));
                }
            }
        }

        self.last_title.clone_from(&m.title);
        self.last_status = Some(m.status);
        if let Some(tl) = timeline {
            self.last_position_secs = Some(tl.position_secs);
        }
        self.last_updated_at = now;
        out
    }
}

/// Detects an unoccluded side-by-side split-screen secondary window (strictly policy-redacted).
pub fn detect_split_screen_cue(
    fg: &ForegroundSnapshot,
    fg_rect: WindowRect,
    visible: &[(ForegroundSnapshot, WindowRect)],
    policy: &PreferencePolicy,
) -> Option<String> {
    let cache = crate::drivers::win32_window::active_process_classifier();
    detect_split_screen_cue_with_cache(fg, fg_rect, visible, policy, cache.as_deref())
}

pub fn detect_split_screen_cue_with_cache(
    fg: &ForegroundSnapshot,
    fg_rect: WindowRect,
    visible: &[(ForegroundSnapshot, WindowRect)],
    policy: &PreferencePolicy,
    cache: Option<&ProcessClassifierCache>,
) -> Option<String> {
    if fg.fullscreen || !fg_rect.is_valid() {
        return None;
    }
    let label = |window: &ForegroundSnapshot| {
        let cls = window_access(policy, window, cache, false).ok()?;
        let cat = cls.as_ref().map(|c| c.category.as_str()).unwrap_or("other");
        match cat {
            "work" => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptWinCoding).into_string()),
            "browser" if cls.as_ref().is_some_and(|c| c.is_video_or_media) => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptWinBrowserVideo).into_string()),
            "browser" => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptWinBrowserDoc).into_string()),
            "media" => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptWinMedia).into_string()),
            _ => None,
        }
    };
    let fg_label = label(fg)?;

    for (other, rect) in visible {
        if other.hwnd == fg.hwnd || (other.process == fg.process && other.title == fg.title) {
            continue;
        }
        if wife_core::privacy::is_os_shell_process(&other.process) {
            continue;
        }
        if rect.width() < 300 || rect.height() < 300 {
            continue;
        }
        let v_overlap = (fg_rect.bottom.min(rect.bottom) - fg_rect.top.max(rect.top)).max(0);
        let min_h = fg_rect.height().min(rect.height()).max(1);
        if (v_overlap as f64) / (min_h as f64) < 0.5 {
            continue;
        }
        let h_overlap = (fg_rect.right.min(rect.right) - fg_rect.left.max(rect.left)).max(0);
        let min_w = fg_rect.width().min(rect.width()).max(1);
        if (h_overlap as f64) / (min_w as f64) > 0.25 {
            continue;
        }
        let Some(other_label) = label(other) else { continue };
        let fg_center_x = (fg_rect.left + fg_rect.right) / 2;
        let other_center_x = (rect.left + rect.right) / 2;
        return if fg_center_x <= other_center_x {
            Some(wife_i18n::global().her().fmt_percept_split_lr(&fg_label, &other_label).into_string())
        } else {
            Some(wife_i18n::global().her().fmt_percept_split_lr(&other_label, &fg_label).into_string())
        };
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AwayKind {
    Present,
    LockedLeave,
    UnlockedTempAway,
}

/// Distinguishes formal `Win+L` lock-screen departure from unlocked temporary step-away.
pub fn classify_away_kind(input: AwayCheckInput) -> AwayKind {
    let AwayCheckInput {
        workstation_locked,
        effective_idle_secs,
        media_playing,
        gamepad_active,
    } = input;
    if workstation_locked {
        AwayKind::LockedLeave
    } else if effective_idle_secs >= 300.0 && !media_playing && !gamepad_active {
        AwayKind::UnlockedTempAway
    } else {
        AwayKind::Present
    }
}

/// Tracks sustained heavy CPU/GPU load (>= 90s) and emits a one-shot pulse when it drops to quiet.
#[derive(Debug, Clone, Default)]
pub struct ComputeLoadTracker {
    heavy_since: Option<f64>,
    last_heavy_at: Option<f64>,
    armed_for_drop: bool,
}

impl ComputeLoadTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(
        &mut self,
        cpu_pct: f64,
        gpu_pct: Option<f64>,
        now: f64,
    ) -> Option<SalientCue> {
        let gpu = gpu_pct.unwrap_or(0.0);
        let is_heavy = cpu_pct >= 75.0 || gpu >= 75.0;
        let is_quiet = cpu_pct <= 25.0 && gpu <= 25.0;

        if is_heavy {
            let since = *self.heavy_since.get_or_insert(now);
            self.last_heavy_at = Some(now);
            if now - since >= 90.0 {
                self.armed_for_drop = true;
            }
            return None;
        }

        if is_quiet {
            if self.armed_for_drop {
                self.heavy_since = None;
                self.last_heavy_at = None;
                self.armed_for_drop = false;
                return Some(SalientCue::new(
                    "compute_load_drop",
                    wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptLoadCalm).into_string(),
                    84,
                ));
            }
            if let Some(last_h) = self.last_heavy_at {
                if now - last_h > 10.0 {
                    self.heavy_since = None;
                    self.last_heavy_at = None;
                }
            }
        }
        None
    }
}


fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

struct GameVisit {
    hwnd: isize,
    pid: u32,
    process: String,
    title: String,
    started: f64,
    last: f64,
    observed: f64,
}

struct WatcherState {
    game: Option<GameVisit>,
    last_window: Option<(String, String)>,
    settling: Option<(String, String)>,
    front_since: f64,
    was_afk: bool,
    last_away_kind: AwayKind,
    last_media: Option<(String, String, String, bool, bool)>,
    last_activity: String,
    presence: MultiSurfacePresence,
    rhythm: InputRhythmTracker,
    last_rhythm_summary: String,
    micro_dynamics: InputMicroDynamicsTracker,
    clipboard_chain: ClipboardSearchChainTracker,
    media_timeline: MediaTimelineTracker,
    compute_load: ComputeLoadTracker,
    salience_gate: SalienceDeltaGate,
    last_desktop_micro_cues: Vec<String>,
    last_input_mode: InputActivityMode,
    last_hands_off_watching: bool,
    last_focused_role: FocusedControlRole,
    last_notification_state: UserNotificationState,
    last_power: PowerBatteryState,
    last_call_in_use: CallInUseState,
    sensitive_focus: bool,
}

impl Default for WatcherState {
    fn default() -> Self {
        Self {
            game: None,
            last_window: None,
            settling: None,
            front_since: 0.0,
            was_afk: false,
            last_away_kind: AwayKind::Present,
            last_media: None,
            last_activity: String::new(),
            presence: MultiSurfacePresence::new(),
            rhythm: InputRhythmTracker::new(),
            last_rhythm_summary: String::new(),
            micro_dynamics: InputMicroDynamicsTracker::new(),
            clipboard_chain: ClipboardSearchChainTracker::new(),
            media_timeline: MediaTimelineTracker::new(),
            compute_load: ComputeLoadTracker::new(),
            salience_gate: SalienceDeltaGate::default(),
            last_desktop_micro_cues: Vec::new(),
            last_input_mode: InputActivityMode::Idle,
            last_hands_off_watching: false,
            last_focused_role: FocusedControlRole::Unknown,
            last_notification_state: UserNotificationState::AcceptsNotifications,
            last_power: PowerBatteryState::default(),
            last_call_in_use: CallInUseState::default(),
            sensitive_focus: true,
        }
    }
}

impl WatcherState {
    fn set_sensitive(&mut self, sensitive: bool) {
        if sensitive && !self.sensitive_focus {
            self.micro_dynamics = InputMicroDynamicsTracker::new();
            self.clipboard_chain = ClipboardSearchChainTracker::new();
            self.media_timeline = MediaTimelineTracker::new();
            self.last_desktop_micro_cues.clear();
            self.rhythm.reset();
        }
        self.sensitive_focus = sensitive;
    }
}

type SnapshotCallback = Arc<dyn Fn(&PerceptionSnapshot, f64) + Send + Sync>;

pub struct PerceptionWatcher {
    output_bus: OutputBus,
    source_epoch: AtomicU64,
    stop: Arc<AtomicBool>,
    started: AtomicBool,
    wake: Arc<(std::sync::Mutex<()>, std::sync::Condvar)>,
    watch_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    raw_input_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    policy: Arc<PolicyAuthority>,
    last_policy_version: AtomicU64,
    media_reader: Arc<dyn MediaSessionReader>,
    classifier: RwLock<Option<Arc<ProcessClassifierCache>>>,
    on_snapshot: RwLock<Option<SnapshotCallback>>,
    state: Mutex<WatcherState>,
}

impl PerceptionWatcher {
    pub fn with_policy_authority(output_bus: OutputBus, policy: Arc<PolicyAuthority>) -> Self {
        let snap = policy.snapshot();
        let ver = snap.version;
        let mut init_state = WatcherState::default();
        init_state
            .presence
            .set_away_seconds(snap.preferences.away_seconds());
        Self {
            output_bus,
            stop: Arc::new(AtomicBool::new(false)),
            started: AtomicBool::new(false),
            wake: Arc::new((std::sync::Mutex::new(()), std::sync::Condvar::new())),
            watch_thread: Mutex::new(None),
            raw_input_thread: Mutex::new(None),
            policy,
            last_policy_version: AtomicU64::new(ver),
            media_reader: Arc::new(WinRtSmtcReader::new()),
            classifier: RwLock::new(None),
            on_snapshot: RwLock::new(None),
            state: Mutex::new(init_state),
            source_epoch: AtomicU64::new(0),
        }
    }

    pub fn new(output_bus: OutputBus, policy: Option<PreferencePolicy>) -> Self {
        let auth = match policy {
            Some(p) => {
                let mut hw = HardwareMasterPolicy::default();
                hw.sees_screen = p.sees_screen;
                hw.screen_text_enabled = p.screen_text_enabled;
                hw.system_audio_enabled = p.ambient_audio_enabled;
                hw.system_audio_focus_only = p.system_audio_focus_only;
                hw.window_title_redacted = p.window_title_redacted;
                hw.away_minutes = p.away_minutes;
                hw.nudge_level = p.nudge_level;
                hw.dnd_range = p.dnd_range;
                Arc::new(PolicyAuthority::new(hw, Default::default()))
            }
            None => Arc::new(PolicyAuthority::default()),
        };
        Self::with_policy_authority(output_bus, auth)
    }

    fn post_perception(&self, summary: Value) {
        self.output_bus
            .post(OutputEvent::PerceptionStatus { summary });
    }

    pub fn with_media_reader(mut self, reader: Arc<dyn MediaSessionReader>) -> Self {
        self.media_reader = reader;
        self
    }

    pub fn with_process_classifier(self, cache: Arc<ProcessClassifierCache>) -> Self {
        *self.classifier.write() = Some(cache);
        self
    }

    /// Attach a `NativeProcessClassifier`-backed `ProcessClassifierCache` directly to `PerceptionWatcher`.
    pub fn with_native_process_classifier(
        self,
        cache_path: std::path::PathBuf,
        brain: Arc<dyn wife_mind::brain::BrainClient>,
    ) -> Self {
        let backend: Arc<dyn ProcessClassifierBackend> =
            Arc::new(NativeProcessClassifier::new(brain));
        let cache = Arc::new(ProcessClassifierCache::open(cache_path).with_backend(backend));
        *self.classifier.write() = Some(cache);
        self
    }

    pub fn set_process_classifier(&self, cache: Arc<ProcessClassifierCache>) {
        *self.classifier.write() = Some(cache);
        crate::drivers::win32_window::register_process_classifier(self.process_classifier());
    }

    pub fn process_classifier(&self) -> Option<Arc<ProcessClassifierCache>> {
        self.classifier.read().clone()
    }

    /// Register a live snapshot observer invoked after every `poll_checked` / `poll_once`.
    pub fn set_on_snapshot(&self, cb: Option<SnapshotCallback>) {
        *self.on_snapshot.write() = cb;
    }

    pub fn on_policy_update(&self, effective: &EffectivePolicy) {
        self.state
            .lock()
            .presence
            .set_away_seconds(effective.preferences.away_seconds());
        let prev = self.last_policy_version.swap(effective.version, Ordering::AcqRel);
        if prev != effective.version {
            self.source_epoch.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Audio capture hot path reads only the epoch counter without querying storage per frame. Invalidation restarts accumulation on the next segment.
    pub fn source_epoch(&self) -> u64 {
        self.source_epoch.load(Ordering::Acquire)
    }

    pub fn policy(&self) -> PreferencePolicy {
        self.policy.snapshot().preferences.clone()
    }

    pub fn reset_for_character(&self) {
        let away_secs = self.policy().away_seconds();
        let mut fresh = WatcherState::default();
        fresh.presence.set_away_seconds(away_secs);
        *self.state.lock() = fresh;
        self.source_epoch.fetch_add(1, Ordering::AcqRel);
    }

    pub fn record_mobile_activity(
        &self,
        connected: bool,
        location_hint: impl Into<String>,
        voice_input: bool,
    ) {
        let now = unix_now();
        let mut st = self.state.lock();
        st.presence.record_mobile(connected, location_hint, voice_input, now);
        self.source_epoch.fetch_add(1, Ordering::AcqRel);
    }

    pub fn snapshot(&self) -> PerceptionSnapshot {
        self.snapshot_at(unix_now())
    }

    pub fn latest_desktop(&self) -> DesktopSpace {
        let st = self.state.lock();
        let p = &st.presence;
        p.snapshot(p.observed_at.max(p.mobile.last_interaction_at)).desktop
    }

    /// Returns real `(continuous_active_mins, micro_pause_secs, window_switch_1m)` tracked by `InputRhythmTracker`.
    pub fn rhythm_snapshot(&self) -> (f64, f64, usize) {
        let st = self.state.lock();
        (
            st.rhythm.continuous_active_mins,
            st.rhythm.micro_pause_secs,
            st.rhythm.window_switch_1m,
        )
    }

    /// Binds only the foreground game confirmed by the watcher. Identity stays internal to this turn and never enters prompts.
    pub fn game_target(&self, now: f64) -> Option<ForegroundSnapshot> {
        let st = self.state.lock();
        let g = st.game.as_ref()?;
        let current = st.presence.snapshot(now);
        if !(0.0..=5.0).contains(&(now - g.last))
            || current.active_surface != ActiveSurface::Desktop
            || current.desktop.blocked_by_privacy || current.desktop.activity != "game"
            || g.hwnd == 0 || g.pid == 0 || wife_core::privacy::is_os_shell_process(&g.process)
        {
            return None;
        }
        Some(ForegroundSnapshot {
            hwnd: g.hwnd, pid: g.pid, process: g.process.clone(), title: g.title.clone(),
            ..Default::default()
        })
    }

    pub fn desktop_blocked(&self) -> bool {
        self.latest_desktop().blocked_by_privacy
    }

    pub fn snapshot_at(&self, now: f64) -> PerceptionSnapshot {
        self.state.lock().presence.snapshot(now)
    }

    /// Returns the latest PC input rhythm summary, gated by `policy.rhythm_sense_enabled`
    /// and strictly hidden (empty string) when on mobile or away.
    pub fn rhythm_summary(&self) -> String {
        let policy = self.policy();
        if !policy.rhythm_sense_enabled {
            return String::new();
        }
        let st = self.state.lock();
        let snap = st.presence.snapshot(unix_now());
        if snap.active_surface != ActiveSurface::Desktop || snap.desktop.blocked_by_privacy {
            return String::new();
        }
        st.rhythm.format_summary()
    }

    pub fn desktop_micro_cues(&self) -> Vec<String> {
        let policy = self.policy();
        if !policy.rhythm_sense_enabled {
            return Vec::new();
        }
        let st = self.state.lock();
        let snap = st.presence.snapshot(unix_now());
        if snap.active_surface != ActiveSurface::Desktop || snap.desktop.blocked_by_privacy {
            return Vec::new();
        }
        st.last_desktop_micro_cues.clone()
    }

    pub fn ingest_raw_key(&self, cat: KeyCategory, now: f64) {
        let mut st = self.state.lock();
        let sensitive = st.sensitive_focus;
        st.micro_dynamics.record_key(cat, now, sensitive);
    }

    pub fn ingest_raw_mouse_click(&self, x: i32, y: i32, now: f64) {
        let mut st = self.state.lock();
        let sensitive = st.sensitive_focus;
        st.micro_dynamics.record_mouse_click(x, y, now, sensitive);
    }

    pub fn ingest_raw_wheel(&self, delta: i32, now: f64) {
        let mut st = self.state.lock();
        if !st.sensitive_focus {
            st.micro_dynamics.record_wheel(delta, now);
        }
    }

    pub fn ingest_gamepad_active(&self, now: f64) {
        let mut st = self.state.lock();
        if !st.sensitive_focus {
            st.micro_dynamics.record_gamepad_active(now);
        }
    }

    /// Evaluates extended desktop micro-perception signals (micro-dynamics, clipboard copy chain,
    /// SMTC timeline, split-screen, lock-screen vs temp-away, compute load drop, input mode,
    /// hands-off watching, focused control role) through the Salience Delta Gate and emits
    /// `Topic::Perception` `"kind": "desktop_micro"` when fresh.
    pub fn poll_desktop_micro_signals(&self, input: DesktopMicroPollInput<'_>) -> Vec<String> {
        self.poll_desktop_micro_signals_with_focus(input)
    }

    pub fn poll_desktop_micro_signals_with_focus(
        &self,
        input: DesktopMicroPollInput<'_>,
    ) -> Vec<String> {
        let DesktopMicroPollInput {
            snap,
            os_idle_secs,
            media,
            timeline,
            clipboard_seq,
            workstation_locked,
            cpu_pct,
            gpu_pct,
            split_cue,
            focus_class,
            is_password_focus,
            now,
        } = input;
        let policy = self.policy();
        let access = window_access(&policy, snap, self.process_classifier().as_deref(), is_password_focus);
        let mut st = self.state.lock();
        let other_surface = st.presence.observed_at > 0.
            && st.presence.snapshot(now).active_surface != ActiveSurface::Desktop;
        st.set_sensitive(access.is_err() || !policy.rhythm_sense_enabled || other_surface);
        if st.sensitive_focus {
            st.presence.desktop.focused_control_role = Some(FocusedControlRole::SensitiveSkipped);
            return Vec::new();
        }
        let classification = access.ok().flatten();
        let media = media.filter(|m| !policy.blocks_window(&m.app, &m.title));
        let mut candidates: Vec<SalientCue> = Vec::new();
        candidates.extend(st.micro_dynamics.poll_cues(now, false));

        // Wire input mode, hands-off watching, and focused-control role into live state.
        let input_mode = st.micro_dynamics.activity_mode(now);
        let hands_off = st.micro_dynamics.is_hands_off_watching();
        let focused_role = classify_focused_control_role(FocusedControlInput {
            process: &snap.process,
            classification: classification.as_ref(),
            focus_class,
            fullscreen: snap.fullscreen,
            is_password_style: is_password_focus,
            blocked: false,
        });
        st.presence.desktop.input_mode = Some(input_mode);
        st.presence.desktop.hands_off_watching = hands_off;
        st.presence.desktop.focused_control_role = Some(focused_role);
        let micro_state_changed = input_mode != st.last_input_mode
            || hands_off != st.last_hands_off_watching
            || focused_role != st.last_focused_role;
        st.last_input_mode = input_mode;
        st.last_hands_off_watching = hands_off;
        st.last_focused_role = focused_role;

        if let Some(cue) = st
            .clipboard_chain
            .update(clipboard_seq, &snap.process, now, false)
        {
            candidates.push(cue);
        }

        let video = classification.is_some_and(|c| c.is_video_or_media)
            && media.is_some_and(|m| m.belongs_to(&snap.process));
        candidates.extend(st.media_timeline.update(media, timeline, now, video));

        if let Some(split) = split_cue.filter(|s| !s.trim().is_empty()) {
            candidates.push(SalientCue::new("split_screen", split, 58));
        }

        let media_playing = media.map(|m| m.status.is_playing()).unwrap_or(false);
        let eff_idle = st.micro_dynamics.effective_idle_secs(os_idle_secs, now);
        let gamepad_active = st.micro_dynamics.is_gamepad_active(now);
        let away_kind = classify_away_kind(AwayCheckInput {
            workstation_locked,
            effective_idle_secs: eff_idle,
            media_playing,
            gamepad_active,
        });
        if away_kind != st.last_away_kind {
            st.last_away_kind = away_kind;
            match away_kind {
                AwayKind::LockedLeave => candidates.push(SalientCue::new(
                    "away_locked",
                    wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptLockLeave).into_string(),
                    90,
                )),
                AwayKind::UnlockedTempAway => candidates.push(SalientCue::new(
                    "away_unlocked",
                    wife_i18n::global().her().text(wife_i18n::PromptKey::PerceptIdleLeave).into_string(),
                    75,
                )),
                AwayKind::Present => {}
            }
        }

        if let Some(gpu) = gpu_pct {
            st.presence.desktop.gpu_pct = Some(gpu);
        }
        if let Some(cpu) = cpu_pct {
            if let Some(cue) = st.compute_load.update(cpu, gpu_pct, now) {
                candidates.push(cue);
            }
        }

        let selected = st.salience_gate.select(&candidates, now);
        if !selected.is_empty() || micro_state_changed {
            if !selected.is_empty() {
                st.last_desktop_micro_cues = selected.clone();
            }
            self.post_perception(json!({
                "kind": "desktop_micro",
                "cues": selected,
                "input_mode": input_mode,
                "hands_off_watching": hands_off,
                "focused_control_role": focused_role,
                "now": now,
            }));
        }
        selected
    }

    /// Updates host OS deep-presence state (notification/DND/presentation, power/display/battery,
    /// active call/mic/camera, and SMTC media details) on `DesktopSpace` and posts `os_presence`
    /// events when any state changes.
    pub fn update_host_os_presence(
        &self,
        notification_state: UserNotificationState,
        power: PowerBatteryState,
        call_in_use: CallInUseState,
        media_details: Option<MediaSessionDetails>,
        now: f64,
    ) {
        let mut st = self.state.lock();
        let changed = notification_state != st.last_notification_state
            || power != st.last_power
            || call_in_use != st.last_call_in_use;
        st.last_notification_state = notification_state;
        st.last_power = power;
        st.last_call_in_use = call_in_use;
        st.presence.desktop.notification_state = notification_state;
        st.presence.desktop.power = power;
        st.presence.desktop.call_in_use = call_in_use;
        if let Some(details) = media_details {
            st.presence.desktop.media_details = Some(details);
        }
        if changed {
            self.post_perception(json!({
                "kind": "os_presence",
                "notification_state": notification_state,
                "power": power,
                "call_in_use": call_in_use,
                "now": now,
            }));
        }
    }

    /// Executes a single deterministic perception poll (used both by the live loop and unit tests).
    pub fn poll_once(
        &self,
        snap: &ForegroundSnapshot,
        idle_secs: f64,
        media: Option<MediaSessionInfo>,
        now: f64,
    ) -> PerceptionSnapshot {
        let policy = self.policy();
        let access = window_access(&policy, snap, self.process_classifier().as_deref(), false);
        self.poll_checked(
            DesktopRecordRequest {
                snap,
                idle_secs,
                media,
                policy: &policy,
                now,
                classification: None,
            },
            access,
        )
    }

    fn poll_checked(&self, req: DesktopRecordRequest<'_>, access: WindowAccess) -> PerceptionSnapshot {
        let snap = req.snap;
        let idle_secs = req.idle_secs;
        let policy = req.policy;
        let now = req.now;
        let mut st = self.state.lock();
        // Entering a private window also revokes the previous window's active state.

        st.presence.record_checked(req, access);
        let out = st.presence.snapshot(now);
        let on_desktop = out.active_surface == ActiveSurface::Desktop && !out.desktop.blocked_by_privacy;
        let mut window_changed = false;
        st.set_sensitive(!on_desktop || !policy.rhythm_sense_enabled);
        let gaming = on_desktop && out.desktop.activity == "game" && !out.desktop.process.is_empty();
        if st.game.as_ref().is_some_and(|g| !gaming || g.process != out.desktop.process) {
            if let Some(g) = st.game.take().filter(|g| g.observed > 0.) {
                self.post_perception(json!({
                    "kind":"game_session","at":now,"process":g.process,
                    "title":g.title,"started":g.started,"ended":g.last,"duration_s":g.observed
                }));
            }
        }
        if gaming {
            let visit = st.game.get_or_insert_with(|| GameVisit {
                hwnd: snap.hwnd,
                pid: snap.pid,
                process: out.desktop.process.clone(),
                title: out.desktop.title.clone(),
                started: now,
                last: now,
                observed: 0.,
            });
            let gap = now - visit.last;
            if (0.0..=5.).contains(&gap) {
                visit.observed += gap;
            }
            visit.last = now;
            visit.hwnd = snap.hwnd;
            visit.pid = snap.pid;
            visit.title.clone_from(&out.desktop.title);
        }

        let visible =
            on_desktop && !out.desktop.process.is_empty() && !DESKTOP_TITLES.contains(&snap.title.as_str());
        if !visible {
            st.settling = None;
            if st.last_window.take().is_some() {
                window_changed = true;
                self.source_epoch.fetch_add(1, Ordering::AcqRel);
                self.post_perception(json!({"kind":"desktop_left","at":now}));
            }
            st.last_activity.clear();
        }
        let afk = out.active_surface == ActiveSurface::Away;
        if afk != st.was_afk {
            st.was_afk = afk;
            self.post_perception(json!({
                "kind":"afk","at":now,"afk":afk,
                "idle_s":(now-out.mobile.last_interaction_at.max(out.desktop.last_active_at)).max(0.)
            }));
        }

        // Foreground window reporting (strictly blocked when privacy-restricted or shell-glanced).
        if visible {
            let proc_name = out.desktop.process.clone();
            let title = out.desktop.title.clone();
            let cat = out.desktop.category.clone();
            let cur = (proc_name.clone(), title.clone());
            if st.settling.as_ref() != Some(&cur) {
                st.front_since = now;
            }
            let shown = if wife_core::privacy::is_dwell_shell_process(&proc_name) {
                now - st.front_since >= DWELL_SECONDS
            } else {
                !wife_core::privacy::is_os_shell_process(&proc_name) && cat != "desktop"
            };
            if !shown && st.last_window.take().is_some() {
                window_changed = true;
                self.source_epoch.fetch_add(1, Ordering::AcqRel);
                self.post_perception(json!({"kind":"desktop_left","at":now}));
            }
            if shown && (st.last_window.as_ref() != Some(&cur) || st.last_activity != out.desktop.activity) {
                window_changed = true;
                self.source_epoch.fetch_add(1, Ordering::AcqRel);
                st.last_window = Some(cur.clone());
                self.post_perception(json!({
                    "kind": "app", "at":now,
                    "modality": "window", "last_input_at":out.desktop.last_active_at,
                    "process": proc_name,
                    "title": title,
                    "category": cat,
                    "fullscreen": out.desktop.fullscreen,
                    "activity": out.desktop.activity,
                    "watching_video": out.desktop.watching_video,
                    "suppress_sleep_nudge": out.desktop.suppress_sleep_nudge,
                }));
            }
            st.settling = Some(cur);
        }

        // Activity transition reporting (game / video / work).
        if visible && out.desktop.activity != st.last_activity {
            st.last_activity = out.desktop.activity.clone();
            self.post_perception(json!({
                "kind":"activity","at":now,
                "activity": out.desktop.activity,
                "watching_video": out.desktop.watching_video,
                "suppress_sleep_nudge": out.desktop.suppress_sleep_nudge,
            }));
        }

        // SMTC media playback change reporting (already redacted via PreferencePolicy).
        if let Some(m) = out.desktop.media.as_ref().filter(|_| on_desktop) {
            let video = out.desktop.watching_video && m.belongs_to(&snap.process);
            let attended = m.belongs_to(&snap.process)
                && st.last_window.is_some()
                && (out.desktop.watching_video || out.desktop.category == "media");
            let key = (m.title.clone(), m.artist.clone(), m.app.clone(), video, attended);
            if st.last_media.as_ref() != Some(&key) || (attended && window_changed) {
                self.source_epoch.fetch_add(1, Ordering::AcqRel);
                st.last_media = Some(key);
                self.post_perception(json!({
                    "kind": if video { "video" } else { "media" },
                    "at":now,"attended":attended,
                    "modality": "media",
                    "playing": true,
                    "title": m.title,
                    "artist": m.artist,
                    "app": m.app,
                }));
            }
        } else if st.last_media.take().is_some() {
            self.source_epoch.fetch_add(1, Ordering::AcqRel);
            self.post_perception(
                json!({"kind":"media","at":now,"modality":"media","playing":false,"left":!on_desktop}),
            );
        }

        // Sense 5: PC keyboard/mouse micro-rhythm tracking (gated by policy.rhythm_sense_enabled & desktop surface)
        let rhythm_summary = if policy.rhythm_sense_enabled
            && out.active_surface == ActiveSurface::Desktop
            && !out.desktop.blocked_by_privacy
        {
            let win_key = if !out.desktop.process.is_empty() {
                Some((out.desktop.process.as_str(), out.desktop.title.as_str()))
            } else {
                None
            };
            st.rhythm.update(idle_secs, win_key, now);
            st.rhythm.format_summary()
        } else {
            st.rhythm.reset();
            String::new()
        };
        if rhythm_summary != st.last_rhythm_summary {
            st.last_rhythm_summary = rhythm_summary.clone();
            self.post_perception(json!({
                "kind": "rhythm",
                "summary": rhythm_summary,
                "continuous_active_mins": st.rhythm.continuous_active_mins,
                "micro_pause_secs": st.rhythm.micro_pause_secs,
                "window_switch_1m": st.rhythm.window_switch_1m,
                "now": now,
            }));
        }

        drop(st);
        if let Some(cb) = self.on_snapshot.read().clone() {
            cb(&out, now);
        }
        out
    }

    fn wait_interruptible(&self, dur: Duration) {
        let guard = self.wake.0.lock().unwrap_or_else(|e| e.into_inner());
        if self.stop.load(Ordering::Acquire) {
            return;
        }
        let _ = self.wake.1.wait_timeout(guard, dur);
    }

    pub fn start(self: Arc<Self>) {
        if self.started.swap(true, Ordering::SeqCst) {
            return;
        }
        self.stop.store(false, Ordering::SeqCst);
        crate::drivers::win32_window::register_process_classifier(self.process_classifier());
        *self.raw_input_thread.lock() = spawn_raw_input_thread(
            Arc::clone(&self) as Arc<dyn RawInputSink>,
            Arc::clone(&self.stop),
        );
        let me = Arc::clone(&self);
        let watch_handle = std::thread::Builder::new()
            .name("perception-watch".into())
            .spawn(move || {
                let mut cpu_sampler = CpuTimesSampler::default();
                let mut gpu_sampler = GpuUtilizationSampler::default();
                let mut xinput = XInputPoller::default();
                let mut tick: u64 = 0;
                while !me.stop.load(Ordering::Relaxed) {
                    let now = unix_now();
                    let snap = foreground_window();
                    let os_idle = idle_seconds();
                    let policy = me.policy();
                    let (focus_class, is_pwd_focus) =
                        query_focused_control_info(snap.hwnd as crate::drivers::win32_input::HWND);
                    let access = window_access(
                        &policy, &snap, me.process_classifier().as_deref(), is_pwd_focus,
                    );
                    if access.is_err() {
                        me.poll_checked(
                            DesktopRecordRequest {
                                snap: &snap,
                                idle_secs: os_idle,
                                media: None,
                                policy: &policy,
                                now,
                                classification: None,
                            },
                            access,
                        );
                        me.wait_interruptible(Duration::from_millis(750));
                        continue;
                    }
                    if policy.rhythm_sense_enabled && xinput.poll_active() {
                        me.ingest_gamepad_active(now);
                    }
                    let eff_idle = me.state.lock().micro_dynamics.effective_idle_secs(os_idle, now);
                    let media = me.media_reader.read();
                    let media_details = if tick % 2 == 0 {
                        me.media_reader.read_details()
                    } else {
                        None
                    };
                    let notif_state = user_notification_state();
                    if tick % 4 == 0 {
                        let power = power_battery_state();
                        let call_state = call_in_use_state();
                        me.update_host_os_presence(
                            notif_state,
                            power,
                            call_state,
                            media_details.clone(),
                            now,
                        );
                    } else if media_details.is_some() {
                        let mut st = me.state.lock();
                        st.presence.desktop.notification_state = notif_state;
                        st.presence.desktop.media_details = media_details.clone();
                    }
                    let observed = me.poll_checked(
                        DesktopRecordRequest {
                            snap: &snap,
                            idle_secs: eff_idle,
                            media: media.clone(),
                            policy: &policy,
                            now,
                            classification: None,
                        },
                        access,
                    );
                    if !policy.rhythm_sense_enabled || observed.active_surface != ActiveSurface::Desktop {
                        me.wait_interruptible(Duration::from_millis(750));
                        continue;
                    }
                    let timeline = me.media_reader.read_timeline();
                    let media_playing = media.as_ref().map(|m| m.status.is_playing()).unwrap_or(false);
                    if let (Some((cx, cy)), Some((sw, sh))) =
                        (cursor_position(), primary_screen_size())
                    {
                        me.state.lock().micro_dynamics.record_cursor_sample(CursorSampleInput {
                            x: cx,
                            y: cy,
                            now,
                            screen_w: sw,
                            screen_h: sh,
                            media_playing,
                        });
                    }
                    let clip_seq = clipboard_sequence_number();
                    let locked = notif_state.is_locked_or_absent();
                    let (cpu_pct, gpu_pct) = if tick % 2 == 0 {
                        (cpu_sampler.sample_cpu_pct(), gpu_sampler.sample_gpu_pct())
                    } else {
                        (None, None)
                    };
                    let split_cue = if tick % 4 == 0 {
                        if let Some((l, t, r, b)) = foreground_window_rect() {
                            let visible = enumerate_visible_window_rects();
                            detect_split_screen_cue(
                                &snap,
                                WindowRect {
                                    left: l,
                                    top: t,
                                    right: r,
                                    bottom: b,
                                },
                                &visible,
                                &policy,
                            )
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let _ = me.poll_desktop_micro_signals_with_focus(DesktopMicroPollInput {
                        snap: &snap,
                        os_idle_secs: os_idle,
                        media: media.as_ref(),
                        timeline: timeline.as_ref(),
                        clipboard_seq: clip_seq,
                        workstation_locked: locked,
                        cpu_pct,
                        gpu_pct,
                        split_cue,
                        focus_class: &focus_class,
                        is_password_focus: is_pwd_focus,
                        now,
                    });
                    tick = tick.wrapping_add(1);
                    me.wait_interruptible(Duration::from_millis(750));
                }
            })
            .ok();
        *self.watch_thread.lock() = watch_handle;
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        {
            let _guard = self.wake.0.lock().unwrap_or_else(|e| e.into_inner());
            self.wake.1.notify_all();
        }
        let me_id = std::thread::current().id();
        if let Some(h) = self.watch_thread.lock().take() {
            if h.thread().id() != me_id {
                let _ = h.join();
            }
        }
        if let Some(h) = self.raw_input_thread.lock().take() {
            if h.thread().id() != me_id {
                let _ = h.join();
            }
        }
        self.started.store(false, Ordering::SeqCst);
    }
}

impl Drop for PerceptionWatcher {
    fn drop(&mut self) {
        self.stop();
    }
}



impl RawInputSink for PerceptionWatcher {
    fn on_raw_key(&self, cat: KeyCategory, now: f64) {
        self.ingest_raw_key(cat, now);
    }

    fn on_raw_mouse_click(&self, x: i32, y: i32, now: f64) {
        self.ingest_raw_mouse_click(x, y, now);
    }

    fn on_raw_wheel(&self, delta: i32, now: f64) {
        self.ingest_raw_wheel(delta, now);
    }

    fn on_display_power_state(&self, state: u32, now: f64) {
        self.post_perception(json!({ "kind": "display_power", "state": state, "at": now }));
    }
}

/// 1.5s foreground-window dwell debouncer governed by `ServicesSpec::global().desktop_os.fg_window_dwell_secs`.
#[derive(Debug, Default)]
pub struct FgWindowDwellDebouncer {
    pending: Option<(String, String, f64)>,
    committed: Option<(String, String)>,
}

impl FgWindowDwellDebouncer {
    pub fn observe(&mut self, app: &str, title: &str, now: f64) -> Option<(String, String)> {
        let dwell = ServicesSpec::global().desktop_os.fg_window_dwell_secs;
        let key = (app.to_string(), title.to_string());
        if self.committed.as_ref() == Some(&key) {
            self.pending = None;
            return None;
        }
        match &self.pending {
            Some((pa, pt, since)) if pa == app && pt == title => {
                if now - *since >= dwell {
                    self.committed = Some(key.clone());
                    self.pending = None;
                    return Some(key);
                }
                None
            }
            _ => {
                self.pending = Some((app.to_string(), title.to_string(), now));
                if dwell <= 0.0 {
                    self.committed = Some(key.clone());
                    self.pending = None;
                    return Some(key);
                }
                None
            }
        }
    }

    pub fn reset(&mut self) {
        self.pending = None;
        self.committed = None;
    }
}

struct DesktopOsInner {
    world: Arc<LiveWorld>,
    watcher: Arc<PerceptionWatcher>,
    dwell: Mutex<FgWindowDwellDebouncer>,
    away_since: Mutex<Option<f64>>,
    had_media_playing: AtomicBool,
    running: AtomicBool,
}

impl DesktopOsInner {
    fn sync_snapshot(&self, snap: &PerceptionSnapshot, at: f64) {
        if !self.running.load(Ordering::Acquire) {
            return;
        }
        if snap.desktop.blocked_by_privacy {
            self.dwell.lock().reset();
            self.world.clear_sense_slot(SenseSlotId::FgWindow);
        } else if !snap.desktop.process.is_empty() {
            if let Some((app, title)) =
                self.dwell
                    .lock()
                    .observe(&snap.desktop.process, &snap.desktop.title, at)
            {
                self.world.set_sense_value(
                    SenseSlotId::FgWindow,
                    SlotValue::FgWindow {
                        app: app.clone(),
                        title: title.clone(),
                    },
                    at,
                );
                self.world
                    .emit_pulse(SensoryPulse::DesktopWindowDwell { app, title, at });
            }
        }
        if let Some(ref media) = snap.desktop.media {
            if media.status.is_playing() {
                self.had_media_playing.store(true, Ordering::Release);
                self.world.set_sense_value(
                    SenseSlotId::MediaPlaying,
                    SlotValue::MediaPlaying {
                        app: media.app.clone(),
                        title: media.title.clone(),
                    },
                    at,
                );
            } else {
                self.had_media_playing.store(false, Ordering::Release);
                self.world
                    .set_sense_value(SenseSlotId::MediaPlaying, SlotValue::MediaStopped, at);
            }
        } else if self.had_media_playing.swap(false, Ordering::AcqRel) {
            self.world
                .set_sense_value(SenseSlotId::MediaPlaying, SlotValue::MediaStopped, at);
        }
        let (active_mins, micro_pause_secs, switches) = self.watcher.rhythm_snapshot();
        let away_threshold = ServicesSpec::global().desktop_os.away_idle_secs;
        let eff_idle = snap.desktop.idle_secs.max(micro_pause_secs);
        let is_away = eff_idle >= away_threshold || snap.active_surface == ActiveSurface::Away;
        self.world.record_user_activity(!is_away, at);
        self.world.set_watching_video(snap.desktop.watching_video);
        let user_state = if is_away {
            "away"
        } else if snap.desktop.activity.trim().is_empty() {
            "idle"
        } else {
            snap.desktop.activity.as_str()
        };
        self.world.set_active_user_state(user_state);
        if is_away {
            self.world.spatiotemporal().note_desktop_away();
            self.world.clear_sense_slot(SenseSlotId::DesktopTrend);
        } else {
            self.world.set_sense_value(
                SenseSlotId::PcRhythm,
                SlotValue::PcRhythm {
                    mins: active_mins.max(0.0) as u32,
                    secs: micro_pause_secs.max(0.0) as u32,
                    switches: switches as u32,
                },
                at,
            );
        }
        let mut away_guard = self.away_since.lock();
        if is_away {
            if away_guard.is_none() {
                *away_guard = Some(at - eff_idle);
            }
        } else if let Some(since) = away_guard.take() {
            let away_secs = (at - since).max(1.0) as u32;
            self.world.set_sense_value(
                SenseSlotId::BackAfter,
                SlotValue::BackAfter { secs: away_secs },
                at,
            );
        }
    }
}

/// Plug-and-play desktop OS sense writing `SlotId::{FgWindow, MediaPlaying, PcRhythm, BackAfter}` into `LiveWorld`.
pub struct DesktopOsSense {
    inner: Arc<DesktopOsInner>,
    health: RwLock<CapabilityHealth>,
}

impl DesktopOsSense {
    pub fn new(world: Arc<LiveWorld>, watcher: Arc<PerceptionWatcher>) -> Self {
        let health = CapabilityHealth::Active;
        world.set_health("sense.desktop_os", health.clone());
        let inner = Arc::new(DesktopOsInner {
            world,
            watcher,
            dwell: Mutex::new(FgWindowDwellDebouncer::default()),
            away_since: Mutex::new(None),
            had_media_playing: AtomicBool::new(false),
            running: AtomicBool::new(true),
        });
        let cb_inner = Arc::clone(&inner);
        inner
            .watcher
            .set_on_snapshot(Some(Arc::new(move |snap, at| {
                cb_inner.sync_snapshot(snap, at);
            })));
        Self {
            inner,
            health: RwLock::new(health),
        }
    }

    /// Attach a `NativeProcessClassifier`-backed cache directly to the underlying `PerceptionWatcher`.
    pub fn wire_native_process_classifier(
        &self,
        cache_path: std::path::PathBuf,
        brain: Arc<dyn wife_mind::brain::BrainClient>,
    ) {
        let backend: Arc<dyn ProcessClassifierBackend> =
            Arc::new(NativeProcessClassifier::new(brain));
        let cache = Arc::new(ProcessClassifierCache::open(cache_path).with_backend(backend));
        self.inner.watcher.set_process_classifier(cache);
    }

    pub fn on_policy_update(&self, effective: &EffectivePolicy) {
        self.inner.watcher.on_policy_update(effective);
        let p = &effective.preferences;
        if !p.sees_screen {
            self.inner.dwell.lock().reset();
            self.inner.world.clear_sense_slot(SenseSlotId::FgWindow);
        } else {
            let desktop = self.inner.watcher.latest_desktop();
            if p.blocks_window(&desktop.process, &desktop.title) {
                self.inner.dwell.lock().reset();
                self.inner.world.clear_sense_slot(SenseSlotId::FgWindow);
            }
        }
    }

    pub fn watcher(&self) -> &Arc<PerceptionWatcher> {
        &self.inner.watcher
    }

    /// Synchronize one desktop snapshot into `LiveWorld` (`FgWindow` with 1.5s dwell debounce,
    /// `MediaPlaying`, `PcRhythm`, and `BackAfter` on away->return transitions).
    pub fn sync_snapshot(&self, snap: &PerceptionSnapshot, at: f64) {
        self.inner.sync_snapshot(snap, at);
    }
}

impl SenseSocket for DesktopOsSense {
    fn id(&self) -> SenseId {
        SenseId::DesktopOs
    }

    fn name(&self) -> &'static str {
        "sense.desktop_os"
    }

    fn health(&self) -> CapabilityHealth {
        self.health.read().clone()
    }

    fn start(&self) -> anyhow::Result<()> {
        self.inner.running.store(true, Ordering::Release);
        let cb_inner = Arc::clone(&self.inner);
        self.inner
            .watcher
            .set_on_snapshot(Some(Arc::new(move |snap, at| {
                cb_inner.sync_snapshot(snap, at);
            })));
        Arc::clone(&self.inner.watcher).start();
        *self.health.write() = CapabilityHealth::Active;
        self.inner
            .world
            .set_health("sense.desktop_os", CapabilityHealth::Active);
        Ok(())
    }

    fn stop(&self) {
        self.inner.running.store(false, Ordering::Release);
        self.inner.watcher.set_on_snapshot(None);
        self.inner.watcher.stop();
        self.inner.dwell.lock().reset();
        for slot in [
            SenseSlotId::FgWindow,
            SenseSlotId::MediaPlaying,
            SenseSlotId::PcRhythm,
            SenseSlotId::BackAfter,
            SenseSlotId::DesktopTrend,
        ] {
            self.inner.world.clear_sense_slot(slot);
        }
        self.inner.world.set_watching_video(false);
        self.inner.world.set_active_user_state("idle");
        self.inner
            .world
            .spatiotemporal()
            .clear_domain(crate::senses::spatiotemporal::SenseDomain::DesktopOs);
        *self.health.write() = CapabilityHealth::DisabledByUser;
        self.inner
            .world
            .set_health("sense.desktop_os", CapabilityHealth::DisabledByUser);
    }
}

#[cfg(test)]
mod desktop_os_sense_tests {
    use super::*;
    use crate::drivers::win32_smtc::PlaybackStatus;

    #[test]
    fn perception_watcher_poll_streams_into_live_world_via_desktop_os_sense() {
        let bus = OutputBus::new();
        let mut policy = PreferencePolicy::default();
        policy.sees_screen = true;
        policy.rhythm_sense_enabled = true;
        let watcher = Arc::new(PerceptionWatcher::new(bus, Some(policy)));
        let world = Arc::new(LiveWorld::new());
        let sense = DesktopOsSense::new(Arc::clone(&world), Arc::clone(&watcher));

        let fg = ForegroundSnapshot::new("code.exe", "main.rs - WifeBody", false);
        let media = Some(MediaSessionInfo {
            title: "Midnight Piano".into(),
            artist: "Studio".into(),
            app: "spotify.exe".into(),
            status: PlaybackStatus::Playing,
        });

        // First poll starts dwell timer; second poll >= 1.5s commits SenseSlotId::FgWindow!
        let _ = watcher.poll_once(&fg, 0.0, media.clone(), 100.0);
        assert!(world.get_sense_value(SenseSlotId::FgWindow, 100.0).is_none());
        let _ = watcher.poll_once(&fg, 0.0, media, 102.0);
        assert_eq!(
            world.get_sense_value(SenseSlotId::FgWindow, 102.0),
            Some(SlotValue::FgWindow {
                app: "code.exe".into(),
                title: "main.rs - WifeBody".into(),
            })
        );
        assert_eq!(
            world.get_sense_value(SenseSlotId::MediaPlaying, 102.0),
            Some(SlotValue::MediaPlaying {
                app: "spotify.exe".into(),
                title: "Midnight Piano".into(),
            })
        );
        assert!(world.get_sense_value(SenseSlotId::PcRhythm, 102.0).is_some());

        // Away -> return populates SenseSlotId::BackAfter cleanly.
        let away_secs = ServicesSpec::global().desktop_os.away_idle_secs + 30.0;
        let _ = watcher.poll_once(&fg, away_secs, None, 400.0);
        let _ = watcher.poll_once(&fg, 0.0, None, 410.0);
        assert!(
            matches!(
                world.get_sense_value(SenseSlotId::BackAfter, 410.0),
                Some(SlotValue::BackAfter { secs }) if secs >= 180
            ),
            "returning after idle must populate SenseSlotId::BackAfter"
        );
        assert_eq!(
            world.get_sense_value(SenseSlotId::MediaPlaying, 410.0),
            Some(SlotValue::MediaStopped)
        );
        world.set_watching_video(true);
        sense.stop();

        // stop() must clear MediaPlaying, BackAfter, FgWindow, PcRhythm and reset watching_video.
        assert!(world.get_sense_value(SenseSlotId::FgWindow, 415.0).is_none());
        assert!(world.get_sense_value(SenseSlotId::MediaPlaying, 415.0).is_none());
        assert!(world.get_sense_value(SenseSlotId::BackAfter, 415.0).is_none());
        assert!(world.get_sense_value(SenseSlotId::PcRhythm, 415.0).is_none());
        assert!(!world.is_watching_video());
    }

    #[test]
    fn desktop_os_going_away_resets_dwell_and_prevents_ghost_continuous_dwell() {
        use crate::senses::spatiotemporal::SpatiotemporalKind;

        let bus = OutputBus::new();
        let mut policy = PreferencePolicy::default();
        policy.sees_screen = true;
        policy.rhythm_sense_enabled = true;
        let watcher = Arc::new(PerceptionWatcher::new(bus, Some(policy)));
        let world = Arc::new(LiveWorld::new());
        let sense = DesktopOsSense::new(Arc::clone(&world), Arc::clone(&watcher));

        let fg = ForegroundSnapshot::new("code.exe", "lib.rs", false);
        let _ = watcher.poll_once(&fg, 0.0, None, 100.0);
        let _ = watcher.poll_once(&fg, 0.0, None, 102.0);
        // Active for 10m, then user steps away for 80m.
        let _ = watcher.poll_once(&fg, 0.0, None, 700.0);
        let away_idle = ServicesSpec::global().desktop_os.away_idle_secs + 60.0;
        let _ = watcher.poll_once(&fg, away_idle, None, 1200.0);
        let _ = watcher.poll_once(&fg, away_idle + 4800.0, None, 6000.0);

        let obs = world.spatiotemporal().active_observations(6000.0);
        assert!(
            obs.iter()
                .all(|o| o.kind != SpatiotemporalKind::DesktopContinuousDwell),
            "stepping away must reset DesktopOs dwell and never emit ghost DesktopContinuousDwell: {obs:?}"
        );
        assert_eq!(
            world.active_user_state(),
            "away",
            "ActiveSurface::Away must explicitly update active_user_state to away"
        );
        sense.stop();
    }

    #[test]
    fn presence_respects_live_policy_away_minutes_instead_of_hardcoded_30m() {
        let fg = ForegroundSnapshot::new("code.exe", "main.rs", false);
        let mut presence = MultiSurfacePresence::new();

        // Short away_minutes = 5 (300s): idle 360s must be classified Away.
        let mut short_policy = PreferencePolicy::default();
        short_policy.away_minutes = 5;
        presence.record_desktop(&fg, 0.0, None, &short_policy, 1000.0);
        presence.record_desktop(&fg, 360.0, None, &short_policy, 1360.0);
        let snap_short = presence.snapshot(1360.0);
        assert_eq!(snap_short.active_surface, ActiveSurface::Away);
        assert!(!snap_short.user_present);

        // Long away_minutes = 60 (3600s): idle 2400s (> old 1800s default) must stay Desktop.
        let mut long_policy = PreferencePolicy::default();
        long_policy.away_minutes = 60;
        presence.record_desktop(&fg, 2400.0, None, &long_policy, 3400.0);
        let snap_long = presence.snapshot(3400.0);
        assert_eq!(snap_long.active_surface, ActiveSurface::Desktop);
        assert!(snap_long.user_present);

        // PerceptionWatcher::new(bus, Some(policy)) must also preserve away_minutes and rhythm fields.
        let mut watcher_policy = PreferencePolicy::default();
        watcher_policy.away_minutes = 5;
        watcher_policy.system_audio_focus_only = false;
        let watcher = PerceptionWatcher::new(OutputBus::new(), Some(watcher_policy));
        assert_eq!(watcher.policy().away_minutes, 5);
        assert!(!watcher.policy().system_audio_focus_only);
        let _ = watcher.poll_once(&fg, 0.0, None, 1000.0);
        let wsnap = watcher.poll_once(&fg, 360.0, None, 1360.0);
        assert_eq!(wsnap.active_surface, ActiveSurface::Away);
    }
}
