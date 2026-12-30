//! Room and near-ear pose state machine, anatomical consistency arbiter (`resolve_body_plan`),
//! smooth 3D spatial trajectory interpolation, and NSFW / NSFW ASMR (~2cm) stereo headphone spatial acoustic orchestration.
//!
//! Aligned 100% with the active `body` enum (`wife_mind::protocol`):
//! - Strictly enforces anatomical mutual exclusion between chest hug (`chest_hug`) and lip/deep kiss (`kiss_lips`/`deep_kiss`) or ear actions (`ear_lick`/`ear_bite`/`kiss_ear`/`puff`);
//! - Routes full NSFW physical contact (`caress` hair+bone conduction or skin stroke, `hug_tight` cloth press, `skin_rub`, `touch`, footsteps, sit/stand);
//! - Routes all oral foley through `foley::stage_oral_action` real/fine-tuned asset pools, skipping silently when absent and never synthesizing white-noise oral foley.

use crate::outputs::voice::binaural_physics::{
    self as bp, apply_biquads, interp_linear, norm3, Biquad, RenderProfile, CLOSE_ORAL, SPACE, TAIL_SECONDS,
};
use crate::outputs::voice::foley::{self, FoleyAssetPool, SfxTier, TierContext};
use crate::outputs::voice::binaural_physics::SpatialTrack;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::f64::consts::PI;
use std::path::Path;
use wife_infer::zonos3_tts::ZONOS3_SAMPLE_RATE;
pub use wife_mind::capability::is_doll_height_restricted;
pub use wife_mind::protocol::{
    BodyCapabilityGate, CONTACTS, HANDS, HAND_ACTS, HEADS, LRS, ORALS, PURSUES, SECTORS, TONES,
};

pub const FLOOR_Z: f64 = -1.18;
pub const STAND_Z: f64 = 0.30;
pub const MAX_ARM_REACH: f64 = 0.68;
pub const WALK_DISTANCE: f64 = 0.6;
pub const FOLEY_PEAK: f64 = 0.3;
pub const BONE_RMS: f64 = 0.006;
pub const PUFF_RECOVERY: f64 = 0.26;

pub use bp::PosturePhysics;

pub const KISSES: &[&str] = &["kiss_cheek", "kiss_ear", "kiss_lips", "deep_kiss"];
pub const ORAL_ACTIONS: &[&str] = &[
    "puff",
    "swallow",
    "lip_smack",
    "ear_lick",
    "ear_bite",
    "pant",
    "soft_moan",
];
pub const NEAR_EAR: &[&str] = &[
    "puff",
    "swallow",
    "lip_smack",
    "kiss_ear",
    "ear_lick",
    "ear_bite",
];
pub const AROUSED_ORAL: &[&str] = &["deep_kiss", "ear_lick", "ear_bite", "pant", "soft_moan"];
pub const CHEST_HEADS: &[&str] = &[
    "front_close",
    "above",
    "leaning",
    "chest_hug",
    "embrace_back",
];
const SEATS: &[&str] = &[
    "beside",
    "leaning",
    "ear",
    "front",
    "front_diag",
    "flank",
    "back_diag",
    "back",
    "chest_hug",
    "lap_pillow",
    "embrace_back",
];
pub const INTIMATE_HEADS: &[&str] = &[
    "ear",
    "above",
    "lie_beside",
    "front_close",
    "behind_close",
    "kneel",
    "chest_hug",
    "lap_pillow",
    "embrace_back",
];

pub fn posture_physics(head: &str) -> &'static PosturePhysics {
    SPACE.postures.get(head).unwrap_or(&SPACE.postures["beside"])
}

pub fn spot_coords(sector: &str) -> [f64; 3] {
    SPACE.spots.get(sector).copied().unwrap_or(SPACE.spots["back_diag"])
}

pub fn kiss_spot_coords(kiss: &str) -> [f64; 3] {
    SPACE.kisses.get(kiss).copied().unwrap_or(SPACE.kisses["cheek"])
}

pub fn hand_position(hand: &str, side: &str) -> [f64; 3] {
    let mut p = SPACE.hands.get(hand).copied().unwrap_or_default();
    if side.eq_ignore_ascii_case("left") {
        p[0] *= -1.;
    }
    p
}

pub fn place(pose: &str, side: &str, spot: &str, kiss: &str) -> [f64; 3] {
    let left_side = side.trim().to_ascii_lowercase().starts_with('l');
    if pose == "far_seat" {
        let mut c = spot_coords(spot);
        if left_side {
            c[0] = -c[0].abs();
        }
        return c;
    }
    if pose == "far_lie" {
        if spot.trim().is_empty() {
            let sign = if left_side { -1.0 } else { 1.0 };
            let [x, y, z] = posture_physics("far_lie").mouth;
            return [x * sign, y, z];
        }
        let mut c = spot_coords(spot);
        c[2] = posture_physics("far_lie").mouth[2];
        if left_side {
            c[0] = -c[0].abs();
        }
        return c;
    }
    let base = if pose == "kiss" {
        kiss_spot_coords(kiss)
    } else if pose == "ear_2cm" {
        let [x, y, z, _] = SPACE.scenes["asmr_nsfw_2cm"];
        [x, y, z]
    } else {
        posture_physics(pose).mouth
    };
    let sign = if side.trim().to_ascii_lowercase().starts_with('l') {
        -1.0
    } else {
        1.0
    };
    [base[0] * sign, base[1], base[2]]
}

/// Returns whether the action enters the 2.0 cm extreme-near-field NSFW ASMR ear position.
pub fn is_nsfw_ear_2cm(motion: &MotionPlan) -> bool {
    let ear_target = motion.head == "ear"
        || matches!(
            motion.oral.as_str(),
            "ear_lick" | "ear_bite" | "kiss_ear" | "puff" | "pant" | "soft_moan"
        );
    let aroused_ctx = motion.voice == "aroused"
        || motion.emotion.as_deref() == Some("aroused")
        || AROUSED_ORAL.contains(&motion.oral.as_str())
        || matches!(motion.oral.as_str(), "ear_lick" | "ear_bite");
    ear_target && aroused_ctx && !matches!(motion.oral.as_str(), "kiss_lips" | "deep_kiss")
}

fn spl_for(key: &str) -> f64 {
    if SECTORS.contains(&key) {
        return SPACE.distant_level;
    }
    match key {
        "ear_2cm" => SPACE.scenes["asmr_nsfw_2cm"][3],
        "ear" | "puff" | "swallow" | "lip_smack" | "ear_lick" | "ear_bite" => SPACE.scenes["asmr_ear"][3],
        _ => SPACE.voice_levels.get(key).copied().unwrap_or(SPACE.voice_levels["beside"]),
    }
}

pub(crate) fn foley_level_db(kind: &str) -> f64 {
    SPACE.foley_levels.get(kind).copied().unwrap_or(SPACE.foley_levels["rustle"])
}

fn heartbeat_by_emotion(emotion: Option<&str>) -> (f64, f64, f64) {
    SPACE.heartbeat.get(emotion.unwrap_or("general")).copied().unwrap_or(SPACE.heartbeat["general"])
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm3([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

#[inline]
fn is_seated_pose(pose: &str, spot: &str) -> bool {
    if pose == "far_seat" {
        SEATS.contains(&spot)
    } else {
        SEATS.contains(&pose)
    }
}

#[inline]
pub fn is_lying_pose(pose: &str) -> bool {
    matches!(pose, "lie_beside" | "far_lie")
}

#[inline]
fn is_valid_spot(sector: &str) -> bool {
    SECTORS.contains(&sector)
}

/// Floor walking polyline routed around the listener's seat (avoids crossing head origin `[0, 0, 0]`).
pub(crate) fn build_walk_route(a: [f64; 3], b: [f64; 3], around_chair: bool) -> Route {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let denom = (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]).max(1e-9);
    let s = (-(a[0] * ab[0] + a[1] * ab[1] + a[2] * ab[2]) / denom).clamp(0.15, 0.85);
    let closest = [a[0] + s * ab[0], a[1] + s * ab[1], a[2] + s * ab[2]];
    let xy_dist = closest[0].hypot(closest[1]);

    if around_chair && a[1] * b[1] < 0.0 && xy_dist < 0.45 {
        let left_pts = vec![
            a,
            [-0.52, a[1].clamp(-0.55, 0.55), STAND_Z],
            [-0.52, b[1].clamp(-0.55, 0.55), STAND_Z],
            b,
        ];
        let right_pts = vec![
            a,
            [0.52, a[1].clamp(-0.55, 0.55), STAND_Z],
            [0.52, b[1].clamp(-0.55, 0.55), STAND_Z],
            b,
        ];
        let rl = Route::new(left_pts);
        let rr = Route::new(right_pts);
        if rl.total_length <= rr.total_length {
            rl
        } else {
            rr
        }
    } else if !around_chair && xy_dist < 0.45 {
        Route::new(vec![
            a,
            [closest[0].clamp(-0.30, 0.30), -0.55, STAND_Z],
            b,
        ])
    } else {
        Route::new(vec![a, b])
    }
}

// -- Body Plan & Physical Consistency Arbiter --------------------------

/// Sustained oral/ASMR actions that persist across turns until explicitly switched or set to `none`.
pub fn is_sustained_oral(oral: &str) -> bool {
    matches!(
        oral,
        "puff" | "ear_lick" | "ear_bite" | "pant" | "soft_moan" | "deep_kiss"
    )
}

/// One-shot transient oral actions (quick kiss, swallow, lip smack) that play once and do not loop.
pub fn is_oneshot_oral(oral: &str) -> bool {
    matches!(
        oral,
        "kiss_cheek" | "kiss_ear" | "kiss_lips" | "swallow" | "lip_smack"
    )
}

/// Hand actions that persist after speech pauses.
pub fn is_sustained_hand_action(hand_action: &str) -> bool {
    matches!(hand_action, "headpat" | "caress" | "hug_tight" | "cup_ear")
}

/// Body contact actions that persist after speech pauses.
pub fn is_sustained_contact(contact: &str) -> bool {
    matches!(contact, "heartbeat" | "chest_press" | "skin_rub")
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BodyState {
    pub head: String,
    pub lr: String,
    pub sector: String,
    pub hand: String,
    #[serde(default = "default_none_str")]
    pub hand_act: String,
    #[serde(default = "default_none_str")]
    pub oral: String,
    #[serde(default = "default_none_str")]
    pub contact: String,
}

fn default_none_str() -> String {
    "none".into()
}

impl Default for BodyState {
    fn default() -> Self {
        Self {
            head: "behind_close".into(),
            lr: "right".into(),
            sector: "back_diag".into(),
            hand: "none".into(),
            hand_act: "none".into(),
            oral: "none".into(),
            contact: "none".into(),
        }
    }
}

/// Three presence modes. Only the host supplies physical carrier capability; audio changes never connect a doll.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Carrier {
    DailyNoBody,
    AudioIntimate,
    SpatialIntimate,
}

#[derive(Clone, Debug)]
pub struct BodySpace {
    pub phase: Option<wife_mind::relationship::SharedPhase>,
    pub stage: u8,
    pub doll: bool,
    pub user_height: f64,
    pub doll_height: f64,
    pub posture: Option<String>,
}

impl BodySpace {
    pub fn height_restricted(&self) -> bool {
        is_doll_height_restricted(
            self.doll,
            self.user_height as f32,
            self.doll_height as f32,
            self.posture.as_deref() == Some("lying"),
        )
    }

    pub fn carrier(&self, cur: &BodyState, input: &BodyPlanInput) -> Carrier {
        if self.doll {
            return Carrier::SpatialIntimate;
        }
        let non_ear_head_explicit = matches!(
            input.head.as_deref(),
            Some("beside" | "leaning" | "behind" | "lie_beside" | "far_seat" | "far_lie")
        );
        let ear_intimate_voice = matches!(input.tone.as_deref(), Some("aroused"));
        let keeping_cur_oral = input.oral.is_none()
            && input.hand.as_deref() != Some("none")
            && !non_ear_head_explicit
            && is_sustained_oral(&cur.oral);
        if input.head.as_deref().unwrap_or(&cur.head) == "ear"
            || input.oral.as_deref().is_some_and(|a| a != "none")
            || keeping_cur_oral
            || input.hand_act.as_deref() == Some("cup_ear")
            || (input.hand_act.is_none()
                && input.hand.as_deref() != Some("none")
                && !non_ear_head_explicit
                && cur.hand_act == "cup_ear")
            || ear_intimate_voice
        {
            Carrier::AudioIntimate
        } else {
            Carrier::DailyNoBody
        }
    }

    pub fn state(&self, mut cur: BodyState) -> BodyState {
        if !HEADS.contains(&cur.head.as_str()) {
            cur.head = "beside".into();
        }
        if !LRS.contains(&cur.lr.as_str()) {
            cur.lr = "right".into();
        }
        if !is_valid_spot(&cur.sector) {
            cur.sector = if self.doll { String::new() } else { "back_diag".into() };
        }
        if self.stage <= 1 && matches!(cur.head.as_str(), "behind_close" | "embrace_back") {
            cur.head = "beside".into();
        }
        if !self.doll {
            // Proximity to shoulder/neck/ear is a sound-source bearing, not physical touch.
            if matches!(
                cur.head.as_str(),
                "above" | "chest_hug" | "lap_pillow" | "kneel" | "front_close" | "embrace_back"
            ) {
                cur.head = if self.stage >= 2 { "behind_close" } else { "beside" }.into();
            }
            cur.contact = "none".into();
            cur.hand = "none".into();
            if cur.head != "ear" || cur.hand_act != "cup_ear" {
                cur.hand_act = "none".into();
            }
            if cur.head != "ear" || !is_sustained_oral(&cur.oral) {
                cur.oral = "none".into();
            }
        } else {
            let input = BodyPlanInput {
                head: Some(cur.head.clone()),
                lr: Some(cur.lr.clone()),
                sector: Some(cur.sector.clone()),
                // An absent hand position in stored state is not a new release command.
                hand: (cur.hand != "none").then(|| cur.hand.clone()),
                hand_act: Some(cur.hand_act.clone()),
                oral: Some(cur.oral.clone()),
                contact: Some(cur.contact.clone()),
                ..Default::default()
            };
            if let Ok(resolved) = self.resolve(&cur, input) {
                cur = resolved.state();
            }
        }
        cur
    }

    pub fn location(&self, cur: &BodyState, xyz: Option<[f64; 3]>) -> String {
        if cur.head.is_empty() {
            return String::new();
        }
        let located = self.state(cur.clone());
        let her = wife_i18n::global().her();
        let posture = if self.posture.as_deref() == Some("lying") {
            her.text(wife_i18n::PromptKey::SpatialPLying)
        } else if self.posture.as_deref() == Some("standing") {
            her.text(wife_i18n::PromptKey::SpatialPStanding)
        } else if self.posture.as_deref() == Some("sitting") {
            her.text(wife_i18n::PromptKey::SpatialPSitting)
        } else {
            her.text(wife_i18n::PromptKey::SpatialPUnknown)
        };
        match self.carrier(&located, &BodyPlanInput::default()) {
            Carrier::SpatialIntimate => {
                let mut s = her.fmt_spatial_held_by_him(&relative_location_with_hand(&located.head, &located.lr, &located.sector, &located.hand_act, None), posture.as_str()).into_string();
                let mut touch_parts: Vec<String> = Vec::new();
                if located.hand != "none" && located.hand_act != "cup_ear" {
                    let hand_phrase = match located.hand.as_str() {
                        "head_top" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialHHeadTop).into_string(),
                        "shoulder" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialHShoulder).into_string(),
                        "cheek" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialHCheek).into_string(),
                        "hand_hold" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialHHandHold).into_string(),
                        "head_hug" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialHHeadHug).into_string(),
                        "chest_hold" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialHChestHold).into_string(),
                        "waist" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialHWaist).into_string(),
                        "thigh" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialHThigh).into_string(),
                        _ => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialHTouch).into_string(),
                    };
                    let act_suffix = match located.hand_act.as_str() {
                        "headpat" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialAHeadpat).into_string(),
                        "caress" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialACaress).into_string(),
                        "hug_tight" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialAHugTight).into_string(),
                        _ => String::new(),
                    };
                    touch_parts.push(format!("{hand_phrase}{act_suffix}"));
                } else if !matches!(located.hand_act.as_str(), "none" | "cup_ear") {
                    let act_only = match located.hand_act.as_str() {
                        "headpat" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialAHeadpatSolo).into_string(),
                        "caress" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialACaressSolo).into_string(),
                        "hug_tight" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialAHugTightSolo).into_string(),
                        _ => String::new(),
                    };
                    if !act_only.is_empty() {
                        touch_parts.push(act_only.to_string());
                    }
                }
                if located.contact != "none" {
                    let contact_phrase = match located.contact.as_str() {
                        "heartbeat" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialCHeartbeat).into_string(),
                        "chest_press" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialCChestPress).into_string(),
                        "skin_rub" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialCSkinRub).into_string(),
                        _ => String::new(),
                    };
                    if !contact_phrase.is_empty() {
                        touch_parts.push(contact_phrase.to_string());
                    }
                }
                if is_sustained_oral(&located.oral) {
                    let oral_phrase = match located.oral.as_str() {
                        "puff" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialMPuff).into_string(),
                        "ear_lick" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialMEarLick).into_string(),
                        "ear_bite" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialMEarBite).into_string(),
                        "pant" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialMPant).into_string(),
                        "soft_moan" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialMSoftMoan).into_string(),
                        "deep_kiss" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialMDeepKiss).into_string(),
                        _ => String::new(),
                    };
                    if !oral_phrase.is_empty() {
                        touch_parts.push(oral_phrase);
                    }
                }
                if !touch_parts.is_empty() {
                    s.push_str(", ");
                    s.push_str(&touch_parts.join(", "));
                }
                if self.posture.as_deref() != Some("lying")
                    && (self.user_height - self.doll_height).abs() >= 8.
                {
                    s.push_str(wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialNoHeartbeatReach).as_str());
                }
                s
            }
            Carrier::AudioIntimate => {
                let at = relative_location(&located.head, &located.lr, &located.sector, xyz);
                let mut effects: Vec<String> = Vec::new();
                if located.hand_act == "cup_ear" {
                    effects.push(wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialCuppedEar).into_string());
                }
                if is_sustained_oral(&located.oral) {
                    let oral_phrase = match located.oral.as_str() {
                        "puff" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialCmPuff).into_string(),
                        "ear_lick" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialCmEarLick).into_string(),
                        "ear_bite" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialCmEarBite).into_string(),
                        "pant" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialCmPant).into_string(),
                        "soft_moan" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialCmSoftMoan).into_string(),
                        "deep_kiss" => wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialCmDeepKiss).into_string(),
                        _ => String::new(),
                    };
                    if !oral_phrase.is_empty() {
                        effects.push(oral_phrase);
                    }
                }
                if effects.is_empty() {
                    wife_i18n::global().her().fmt_spatial_audio_only(&at).into_string()
                } else {
                    wife_i18n::global().her().fmt_spatial_audio_only_fx(&at, &effects.join(", ")).into_string()
                }
            }
            Carrier::DailyNoBody => relative_location(&located.head, &located.lr, &located.sector, xyz),
        }
    }

    /// Passes constrained actions and current start state to the voice service, which handles acoustic rendering only.
    pub fn motion(&self, req: &MotionRequest<'_>) -> Value {
        let MotionRequest {
            current,
            plan,
            from_xyz,
            turn,
            emotion,
            sleep,
        } = *req;
        let mut motion = if let Some(res) = plan {
            serde_json::to_value(res).expect("valid spatial value")
        } else {
            let mut m = serde_json::to_value(current).expect("current spatial state");
            m["oral"] = serde_json::json!("none");
            m["tone"] = serde_json::json!("normal");
            m["actions"] = serde_json::json!([]);
            m["adjusted"] = serde_json::json!(false);
            m
        };
        let m = motion.as_object_mut().unwrap();
        m.insert("from".into(), current.head.clone().into());
        m.insert("from_lr".into(), current.lr.clone().into());
        m.insert("from_sector".into(), current.sector.clone().into());
        m.insert("from_hand".into(), current.hand.clone().into());
        m.insert("to".into(), m["head"].clone());
        m.insert("doll_carrier".into(), self.doll.into());
        m.insert("emotion".into(), emotion.into());
        m.insert("sleep_mode".into(), sleep.into());
        use wife_mind::relationship::SharedPhase;
        if self.stage > 0
            && matches!(self.phase, Some(SharedPhase::Slower | SharedPhase::Aftercare))
        {
            m.insert("ease_pace".into(), true.into());
        }
        // `stay` disables passive following without canceling explicit same-beat side or sector changes.
        let same_place = m["head"] == current.head && m["lr"] == current.lr
            && m["sector"] == current.sector;
        let hold = plan.is_none() || (same_place && m.get("pursue").is_some_and(|v| v == "stay"));
        m.insert("hold".into(), hold.into());
        if let Some(xyz) = from_xyz {
            m.insert("from_xyz".into(), serde_json::json!(xyz));
        }
        let seed = turn.max(1) as u32;
        m.insert("utterance".into(), seed.into());
        m.insert("seed".into(), seed.into());
        let oral = m["oral"].as_str().unwrap_or("none");
        let kiss =
            if oral == "deep_kiss" { "deep" } else { oral.strip_prefix("kiss_").unwrap_or("") }.to_owned();
        let tier = SfxTier::resolve(&TierContext {
            head: m["head"].as_str().unwrap_or_default(),
            hand_action: m["hand_act"].as_str().unwrap_or_default(),
            oral,
            contact: m["contact"].as_str().unwrap_or_default(),
            voice: m["tone"].as_str().unwrap_or_default(),
            emotion,
            sleep_mode: sleep,
        });
        m.insert("sfx_tier".into(), tier.dir_tag().into());
        m.insert("kiss".into(), kiss.into());
        let carrier = if self.doll {
            Carrier::SpatialIntimate
        } else if m["head"] == "ear" {
            Carrier::AudioIntimate
        } else {
            Carrier::DailyNoBody
        };
        m.insert("carrier".into(), serde_json::json!(carrier));
        motion
    }

    pub fn resolve(&self, current: &BodyState, mut input: BodyPlanInput) -> anyhow::Result<ResolvedBodyPlan> {
        let mode = self.carrier(current, &input);
        input.doll_carrier = self.doll;
        input.user_height_cm = self.user_height;
        input.doll_height_cm = self.doll_height;
        input.user_posture = self.posture.clone();
        let lying_beside = input.head.as_deref().unwrap_or(&current.head) == "lie_beside";
        input.daily_no_body = mode == Carrier::DailyNoBody && !lying_beside;
        if mode != Carrier::AudioIntimate {
            return resolve_body_plan(&input, Some(current));
        }
        // Audio-only expresses bearing, breath, oral foley, and cupped-ear filtering; never inherits physical contact or chest heartbeat.
        let retract = input.hand.as_deref() == Some("none");
        let cup = match input.hand_act.as_deref() {
            Some("cup_ear") => !retract,
            Some(_) => false,
            None => !retract && current.hand_act == "cup_ear",
        };
        let requested_body = input.hand.as_deref().is_some_and(|h| h != "none")
            || input.contact.as_deref().is_some_and(|c| c != "none")
            || input.hand_act.as_deref().is_some_and(|a| !matches!(a, "none" | "cup_ear"));
        let requested_non_ear_head = input.head.as_deref().is_some_and(|h| h != "ear");
        let mut clear = current.clone();
        clear.hand = "none".into();
        clear.hand_act = "none".into();
        clear.contact = "none".into();
        if retract {
            clear.oral = "none".into();
            if input.oral.is_none() {
                input.oral = Some("none".into());
            }
        }
        input.hand = None;
        input.hand_act = None;
        input.contact = None;
        input.head = Some("ear".into());
        let mut body = resolve_body_plan(&input, Some(&clear))?;
        body.head = "ear".into();
        body.hand = "none".into();
        body.contact = "none".into();
        body.hand_act = if cup { "cup_ear" } else { "none" }.into();
        body.actions.retain(|a| ORALS.contains(&a.as_str()));
        if cup {
            body.actions.push("cup_ear".into());
        }
        body.adjusted |= requested_body || requested_non_ear_head;
        if requested_body {
            body.push_adjustment(BodyAdjustment::DailyNoBodyStrip);
        }
        if requested_non_ear_head {
            body.push_adjustment(BodyAdjustment::AudioIntimateEarAlign);
        }
        Ok(body)
    }
}

impl ResolvedBodyPlan {
    pub fn state(&self) -> BodyState {
        BodyState {
            head: self.head.clone(),
            lr: self.lr.clone(),
            sector: self.sector.clone(),
            hand: self.hand.clone(),
            hand_act: self.hand_act.clone(),
            oral: if is_sustained_oral(&self.oral) {
                self.oral.clone()
            } else {
                "none".into()
            },
            contact: self.contact.clone(),
        }
    }
}

impl BodyState {
    pub fn has_sustained_action(&self) -> bool {
        is_sustained_oral(&self.oral)
            || is_sustained_hand_action(&self.hand_act)
            || is_sustained_contact(&self.contact)
    }

    pub fn retract(&mut self) -> bool {
        let retract_head = INTIMATE_HEADS.contains(&self.head.as_str());
        let active = retract_head || self.hand != "none"
            || self.hand_act != "none"
            || self.oral != "none"
            || self.contact != "none";
        self.hand = "none".into();
        self.hand_act = "none".into();
        self.oral = "none".into();
        self.contact = "none".into();
        if retract_head {
            self.head = "beside".into();
        }
        active
    }
}

fn default_user_height_cm() -> f64 {
    wife_core::config::DEFAULT_USER_HEIGHT_CM
}

fn default_doll_height_cm() -> f64 {
    wife_core::config::DEFAULT_DOLL_HEIGHT_CM
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BodyPlanInput {
    pub head: Option<String>,
    pub lr: Option<String>,
    pub sector: Option<String>,
    pub hand: Option<String>,
    pub hand_act: Option<String>,
    pub oral: Option<String>,
    pub contact: Option<String>,
    pub tone: Option<String>,
    #[serde(default)]
    pub pace: Option<String>,
    #[serde(default)]
    pub whisper_tail: Option<bool>,
    pub pursue: Option<String>,
    pub emotion: Option<String>,
    pub heartbeat_intensity: Option<f64>,
    pub heartbeat_bpm: Option<f64>,
    pub heartbeat_seconds: Option<f64>,
    #[serde(default)]
    pub hold: bool,
    #[serde(default)]
    pub adjusted: bool,
    /// When true (everyday non-intimate conversation), suppresses unsolicited intimate body plans.
    #[serde(default)]
    pub daily_no_body: bool,
    /// When true, enforces physical doll carrier geometry constraints (no autonomous walking, height-diff chest/above limits when upright).
    #[serde(default)]
    pub doll_carrier: bool,
    #[serde(default = "default_user_height_cm")]
    pub user_height_cm: f64,
    #[serde(default = "default_doll_height_cm")]
    pub doll_height_cm: f64,
    /// Optional user posture: `"sitting" | "standing" | "lying"`.
    #[serde(default)]
    pub user_posture: Option<String>,
}

impl Default for BodyPlanInput {
    fn default() -> Self {
        Self {
            head: None,
            lr: None,
            sector: None,
            hand: None,
            hand_act: None,
            oral: None,
            contact: None,
            tone: None,
            pace: None,
            whisper_tail: None,
            pursue: None,
            emotion: None,
            heartbeat_intensity: None,
            heartbeat_bpm: None,
            heartbeat_seconds: None,
            hold: false,
            adjusted: false,
            daily_no_body: false,
            doll_carrier: false,
            user_height_cm: default_user_height_cm(),
            doll_height_cm: default_doll_height_cm(),
            user_posture: None,
        }
    }
}

impl BodyPlanInput {
    pub fn from_json(v: &Value) -> Self {
        serde_json::from_value(v.clone()).unwrap_or_default()
    }
}

/// Adjustment reasons applied by the physics solver (real carrier/physical rejections only; never silently mutates or invents actions).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BodyAdjustment {
    /// Aligns valid audio-only intimate vocal/oral action to `ear`.
    AudioIntimateEarAlign,
    /// Hard line: daily/S0/audio-only carrier strips disallowed physical or intimate requests.
    DailyNoBodyStrip,
    /// Hard line: doll carrier sitting/standing with height gap >= 8 cm rejects chest_hug/above/heartbeat/chest_press.
    DollHeightRestrict,
    /// Hard line: doll carrier rejects autonomous walking away (far_seat/far_lie) or chasing (pursue=chase).
    DollFarOrChaseRestrict,
}

impl BodyAdjustment {
    pub fn is_benign_coordination(self) -> bool {
        matches!(self, Self::AudioIntimateEarAlign)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AudioIntimateEarAlign => "audio_intimate_ear_align",
            Self::DailyNoBodyStrip => "daily_no_body_strip",
            Self::DollHeightRestrict => "doll_height_restrict",
            Self::DollFarOrChaseRestrict => "doll_far_or_chase_restrict",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResolvedBodyPlan {
    pub head: String,
    pub lr: String,
    pub sector: String,
    pub hand: String,
    pub hand_act: String,
    pub oral: String,
    pub contact: String,
    pub tone: String,
    pub actions: Vec<String>,
    pub adjusted: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub adjustments: Vec<BodyAdjustment>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emotion: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heartbeat_intensity: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heartbeat_bpm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heartbeat_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pursue: Option<String>,
}

impl ResolvedBodyPlan {
    pub fn push_adjustment(&mut self, adj: BodyAdjustment) {
        if !self.adjustments.contains(&adj) {
            self.adjustments.push(adj);
        }
    }
}

/// Maps a resolved close-contact posture into a natural Chinese label for `SomaticState` duration tracking.
pub fn posture_summary_label(plan: &ResolvedBodyPlan) -> Option<String> {
    match plan.head.as_str() {
        "leaning" => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialDescLeaning).into_string()),
        "ear" => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialDescEar).into_string()),
        "chest_hug" => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialDescChestHug).into_string()),
        "lap_pillow" => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialDescLapPillow).into_string()),
        "embrace_back" => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialDescEmbraceBack).into_string()),
        "front_close" => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialDescFrontClose).into_string()),
        "behind_close" => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialDescBehindClose).into_string()),
        "kneel" => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialDescKneel).into_string()),
        "lie_beside" => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialDescLieBeside).into_string()),
        _ if plan.hand != "none" || plan.contact != "none" => Some(wife_i18n::global().her().text(wife_i18n::PromptKey::SpatialDescTouching).into_string()),
        _ => None,
    }
}

/// Faithful physical execution plan solver driven by `BodyCapabilityGate`:
/// - Legality is enforced at the source by capability gating and atomic `protocol.rs` validation;
/// - Rendering faithfully executes valid plans without silently swapping slots, inventing poses, or fabricating hand actions.
pub fn resolve_body_plan(
    plan: &BodyPlanInput,
    current: Option<&BodyState>,
) -> anyhow::Result<ResolvedBodyPlan> {
    if let Some(h) = plan.head.as_deref() {
        anyhow::ensure!(HEADS.contains(&h), "invalid body head enum: {h}");
    }
    if let Some(s) = plan.lr.as_deref() {
        anyhow::ensure!(LRS.contains(&s), "invalid body lr enum: {s}");
    }
    if let Some(s) = plan.sector.as_deref() {
        anyhow::ensure!(
            s.is_empty() || is_valid_spot(s),
            "invalid body sector enum: {s}"
        );
    }
    if let Some(p) = plan.pursue.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        anyhow::ensure!(PURSUES.contains(&p), "invalid body pursue enum: {p}");
    }
    if let Some(h) = plan.hand.as_deref() {
        anyhow::ensure!(HANDS.contains(&h), "invalid body hand enum: {h}");
    }
    if let Some(a) = plan.hand_act.as_deref() {
        anyhow::ensure!(HAND_ACTS.contains(&a), "invalid body hand_act enum: {a}");
    }
    if let Some(c) = plan.contact.as_deref() {
        anyhow::ensure!(CONTACTS.contains(&c), "invalid body contact enum: {c}");
    }
    if let Some(o) = plan.oral.as_deref() {
        anyhow::ensure!(ORALS.contains(&o), "invalid body oral enum: {o}");
    }
    if let Some(t) = plan.tone.as_deref() {
        anyhow::ensure!(TONES.contains(&t), "invalid body tone enum: {t}");
    }

    let cur = current.cloned().unwrap_or_default();
    let mut adjustments: Vec<BodyAdjustment> = Vec::new();
    let mut record = |adj: BodyAdjustment| {
        if !adjustments.contains(&adj) {
            adjustments.push(adj);
        }
    };

    let posture_norm = plan
        .user_posture
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase());
    let is_lying = posture_norm.as_deref() == Some("lying");
    let user_h = if plan.user_height_cm.is_finite() && plan.user_height_cm > 0.0 {
        plan.user_height_cm
    } else {
        default_user_height_cm()
    };
    let doll_h = if plan.doll_height_cm.is_finite() && plan.doll_height_cm > 0.0 {
        plan.doll_height_cm
    } else {
        default_doll_height_cm()
    };
    let doll_height_restricted = is_doll_height_restricted(
        plan.doll_carrier,
        user_h as f32,
        doll_h as f32,
        is_lying,
    );
    let gate = BodyCapabilityGate::from_flags(wife_mind::capability::BodyGateFlags {
        doll_carrier: plan.doll_carrier,
        audio_intimate: !plan.doll_carrier && !plan.daily_no_body,
        doll_height_restricted,
    });

    let explicit_hand_none = plan.hand.as_deref() == Some("none");
    let lr = plan
        .lr
        .as_deref()
        .filter(|s| LRS.contains(s))
        .unwrap_or(if LRS.contains(&cur.lr.as_str()) {
            &cur.lr
        } else {
            "right"
        })
        .to_string();
    let sector = plan
        .sector
        .as_deref()
        .filter(|s| is_valid_spot(s))
        .unwrap_or(if is_valid_spot(&cur.sector) {
            &cur.sector
        } else if plan.doll_carrier {
            ""
        } else {
            "back_diag"
        })
        .to_string();

    let pursue = match plan.pursue.as_deref().map(str::trim) {
        Some(f) if gate.allows_key("pursue") && PURSUES.contains(&f) => Some(f.to_string()),
        Some(_) if plan.doll_carrier => {
            record(BodyAdjustment::DollFarOrChaseRestrict);
            None
        }
        _ => None,
    };

    let allowed_heads = gate.allowed_heads();
    let mut head = plan
        .head
        .as_deref()
        .unwrap_or(if allowed_heads.contains(&cur.head.as_str()) {
            &cur.head
        } else {
            "beside"
        })
        .to_string();
    if !allowed_heads.contains(&head.as_str()) {
        if plan.doll_carrier && matches!(head.as_str(), "far_seat" | "far_lie") {
            record(BodyAdjustment::DollFarOrChaseRestrict);
        } else if doll_height_restricted && matches!(head.as_str(), "chest_hug" | "above") {
            record(BodyAdjustment::DollHeightRestrict);
        } else {
            record(BodyAdjustment::DailyNoBodyStrip);
        }
        head = if allowed_heads.contains(&cur.head.as_str()) {
            cur.head.clone()
        } else {
            "beside".to_string()
        };
    }

    let explicit_moving_away = matches!(
        plan.head.as_deref(),
        Some("beside" | "far_seat" | "far_lie" | "behind")
    );

    let hand = if !gate.allows_key("hand") {
        if plan.hand.as_deref().is_some_and(|h| h != "none") {
            record(BodyAdjustment::DailyNoBodyStrip);
        }
        "none".to_string()
    } else {
        match plan.hand.as_deref() {
            Some(h) => h.to_string(),
            None if explicit_moving_away => "none".to_string(),
            None if HANDS.contains(&cur.hand.as_str()) => cur.hand.clone(),
            None => "none".to_string(),
        }
    };

    let allowed_hand_acts = gate.allowed_hand_acts();
    let hand_act = if !gate.allows_key("hand_act") || explicit_hand_none {
        if !gate.allows_key("hand_act")
            && plan.hand_act.as_deref().is_some_and(|a| a != "none")
        {
            record(BodyAdjustment::DailyNoBodyStrip);
        }
        "none".to_string()
    } else {
        match plan.hand_act.as_deref() {
            Some(a) if allowed_hand_acts.contains(&a) => a.to_string(),
            Some(_) => {
                record(BodyAdjustment::DailyNoBodyStrip);
                "none".to_string()
            }
            None if !explicit_moving_away
                && is_sustained_hand_action(&cur.hand_act)
                && allowed_hand_acts.contains(&cur.hand_act.as_str()) =>
            {
                cur.hand_act.clone()
            }
            None => "none".to_string(),
        }
    };

    let allowed_contacts = gate.allowed_contacts();
    let contact = if !gate.allows_key("contact") || (explicit_hand_none && plan.contact.is_none()) {
        if !gate.allows_key("contact")
            && plan.contact.as_deref().is_some_and(|c| c != "none")
        {
            record(BodyAdjustment::DailyNoBodyStrip);
        }
        "none".to_string()
    } else {
        match plan.contact.as_deref() {
            Some(c) if allowed_contacts.contains(&c) => c.to_string(),
            Some(c) if doll_height_restricted && matches!(c, "heartbeat" | "chest_press") => {
                record(BodyAdjustment::DollHeightRestrict);
                "none".to_string()
            }
            Some(_) => {
                record(BodyAdjustment::DailyNoBodyStrip);
                "none".to_string()
            }
            None if !explicit_moving_away
                && is_sustained_contact(&cur.contact)
                && allowed_contacts.contains(&cur.contact.as_str()) =>
            {
                cur.contact.clone()
            }
            None => "none".to_string(),
        }
    };

    let allowed_orals = gate.allowed_orals();
    let oral = if !gate.allows_key("oral") || (explicit_hand_none && plan.oral.is_none()) {
        if !gate.allows_key("oral") && plan.oral.as_deref().is_some_and(|o| o != "none") {
            record(BodyAdjustment::DailyNoBodyStrip);
        }
        "none".to_string()
    } else {
        match plan.oral.as_deref() {
            Some(o) if allowed_orals.contains(&o) => o.to_string(),
            Some(_) => {
                record(BodyAdjustment::DailyNoBodyStrip);
                "none".to_string()
            }
            None if !explicit_moving_away
                && is_sustained_oral(&cur.oral)
                && allowed_orals.contains(&cur.oral.as_str()) =>
            {
                cur.oral.clone()
            }
            None => "none".to_string(),
        }
    };

    let allowed_tones = gate.allowed_tones();
    let tone = match plan.tone.as_deref() {
        Some(t) if allowed_tones.contains(&t) => t.to_string(),
        Some(_) => {
            record(BodyAdjustment::DailyNoBodyStrip);
            "normal".to_string()
        }
        None if plan.emotion.as_deref() == Some("aroused")
            && allowed_tones.contains(&"aroused") =>
        {
            "aroused".to_string()
        }
        None => {
            let def = posture_physics(&head).voice.as_str();
            if allowed_tones.contains(&def) {
                def.to_string()
            } else {
                "normal".to_string()
            }
        }
    };

    let heartbeat = matches!(contact.as_str(), "heartbeat" | "chest_press");
    let mut out_actions = Vec::new();
    if hand_act != "none" {
        out_actions.push(hand_act.clone());
    }
    if oral != "none" {
        out_actions.push(oral.clone());
    }
    if contact != "none" {
        out_actions.push(contact.clone());
    }
    if contact == "chest_press" {
        out_actions.push("heartbeat".into());
    }

    let adjusted = plan.adjusted || !adjustments.is_empty();
    Ok(ResolvedBodyPlan {
        head,
        lr,
        sector,
        hand,
        hand_act,
        oral,
        contact,
        tone,
        actions: out_actions,
        adjusted,
        adjustments,
        emotion: plan.emotion.clone(),
        heartbeat_intensity: heartbeat.then_some(plan.heartbeat_intensity).flatten(),
        heartbeat_bpm: heartbeat.then_some(plan.heartbeat_bpm).flatten(),
        heartbeat_seconds: heartbeat.then_some(plan.heartbeat_seconds).flatten(),
        pursue,
    })
}

/// Natural Chinese relative-location summary matching `spatial_presence.py`.
#[inline]
fn round_dist_m(distance: f64) -> f32 {
    ((distance * 100.0).round() / 100.0) as f32
}

pub fn relative_location(head: &str, side: &str, spot: &str, xyz: Option<[f64; 3]>) -> String {
    let pos = xyz.unwrap_or_else(|| place(head, side, spot, "cheek"));
    let distance = norm3(pos);
    let her = wife_i18n::global().her();
    let lr = her.text(if side.to_ascii_lowercase().starts_with('l') { wife_i18n::PromptKey::SpatialDLeft } else { wife_i18n::PromptKey::SpatialDRight }).into_string();
    if let Some([x, y, z]) = xyz {
        let horiz = x.hypot(y);
        let front = her.text(if y >= 0.0 { wife_i18n::PromptKey::SpatialDFront } else { wife_i18n::PromptKey::SpatialDBack });
        let has_elev = z.abs() > 0.55 * horiz;
        let elev = has_elev.then(|| {
            her.text(if z > 0.0 {
                wife_i18n::PromptKey::SpatialDAbove
            } else {
                wife_i18n::PromptKey::SpatialDBelow
            })
        });
        let join_elev = |base: String, e: &str| {
            if base.is_ascii() && e.is_ascii() {
                format!("{base} {e}")
            } else {
                format!("{base}{e}")
            }
        };
        let dir = if x.abs() < 0.28 * y.abs() {
            match elev {
                Some(e) => join_elev(front.as_str().to_string(), e.as_str()),
                None => her.fmt_spatial_d_exact(front.as_str()).into_string(),
            }
        } else {
            let lrx = her.text(if x < 0.0 { wife_i18n::PromptKey::SpatialDLeft } else { wife_i18n::PromptKey::SpatialDRight });
            if y.abs() >= 0.28 * x.abs() {
                match elev {
                    Some(e) => join_elev(format!("{}{}", lrx.as_str(), front.as_str()), e.as_str()),
                    None => her.fmt_spatial_d_diag(front.as_str(), lrx.as_str()).into_string(),
                }
            } else {
                let base = her.fmt_spatial_d_side(lrx.as_str()).into_string();
                match elev {
                    Some(e) => join_elev(base, e.as_str()),
                    None => base,
                }
            }
        };
        return her.fmt_spatial_at_dir_dist(&dir, round_dist_m(distance)).into_string();
    }
    let left_side = side.to_ascii_lowercase().starts_with('l');
    let spot_dir = match spot {
        "front" => her.text(wife_i18n::PromptKey::SpatialSpotFront).into_string(),
        "front_diag" => {
            if left_side {
                her.text(wife_i18n::PromptKey::SpatialSpotFrontL).into_string()
            } else {
                her.text(wife_i18n::PromptKey::SpatialSpotFrontR).into_string()
            }
        }
        "side" => {
            if left_side {
                her.text(wife_i18n::PromptKey::SpatialSpotL).into_string()
            } else {
                her.text(wife_i18n::PromptKey::SpatialSpotR).into_string()
            }
        }
        "back" => her.text(wife_i18n::PromptKey::SpatialSpotBack).into_string(),
        _ => {
            if left_side {
                her.text(wife_i18n::PromptKey::SpatialSpotBackL).into_string()
            } else {
                her.text(wife_i18n::PromptKey::SpatialSpotBackR).into_string()
            }
        }
    };
    if head == "far_seat" {
        return her.fmt_spatial_sit_away(&spot_dir, round_dist_m(distance)).into_string();
    }
    if head == "far_lie" {
        return her.fmt_spatial_lie_away(&spot_dir, round_dist_m(distance)).into_string();
    }
    if head == "lie_beside" {
        return her.fmt_spatial_lie_beside(&lr, round_dist_m(distance)).into_string();
    }
    let h = if head == "headpat" { "above" } else { head };
    if h == "behind" {
        return her.fmt_spatial_stand_back(round_dist_m(distance)).into_string();
    }
    let where_str = match h {
        "ear" => her.fmt_spatial_w_ear(&lr).into_string(),
        "leaning" => her.fmt_spatial_w_leaning(&lr).into_string(),
        "above" => her.text(wife_i18n::PromptKey::SpatialWAbove).into_string(),
        "front_close" => her.text(wife_i18n::PromptKey::SpatialWFrontClose).into_string(),
        "behind_close" => her.fmt_spatial_w_behind_close(&lr).into_string(),
        "kneel" => her.fmt_spatial_w_kneel(&lr).into_string(),
        "chest_hug" => her.text(wife_i18n::PromptKey::SpatialWChestHug).into_string(),
        "lap_pillow" => her.text(wife_i18n::PromptKey::SpatialWLapPillow).into_string(),
        "embrace_back" => her.fmt_spatial_w_embrace_back(&lr).into_string(),
        _ => her.fmt_spatial_w_beside(&lr).into_string(),
    };
    her.fmt_spatial_where_dist(round_dist_m(distance), &where_str).into_string()
}

/// Relative location description that also reflects `cup_ear` ear-cupping hand action.
pub fn relative_location_with_hand(
    head: &str,
    side: &str,
    spot: &str,
    hand_action: &str,
    xyz: Option<[f64; 3]>,
) -> String {
    if hand_action == "cup_ear" && xyz.is_none() {
        let pos = place("ear", side, spot, "cheek");
        let distance = norm3(pos);
        let her = wife_i18n::global().her();
        let lr = her.text(if side.to_ascii_lowercase().starts_with('l') { wife_i18n::PromptKey::SpatialDLeft } else { wife_i18n::PromptKey::SpatialDRight }).into_string();
        return her.fmt_spatial_cupped_where(&lr, round_dist_m(distance)).into_string();
    }
    relative_location(head, side, spot, xyz)
}

// -- Smooth 3D Trajectory & Coordinate Interpolation -----------------------

#[inline]
pub fn ease_quintic(s: f64) -> f64 {
    let u = s.clamp(0.0, 1.0);
    u * u * u * (u * (6.0 * u - 15.0) + 10.0)
}

#[derive(Debug, Clone)]
pub struct Route {
    points: Vec<[f64; 3]>,
    cum: Vec<f64>,
    pub total_length: f64,
}

impl Route {
    pub fn new(points: Vec<[f64; 3]>) -> Self {
        let mut cum = Vec::with_capacity(points.len());
        cum.push(0.0);
        let mut acc = 0.0;
        for w in points.windows(2) {
            acc += dist3(w[0], w[1]);
            cum.push(acc);
        }
        Self {
            points,
            cum,
            total_length: acc,
        }
    }

    pub fn eval(&self, s: f64) -> [f64; 3] {
        if self.points.is_empty() {
            return [0.0; 3];
        }
        if self.points.len() == 1 || self.total_length <= 1e-12 {
            return self.points[0];
        }
        let target = s.clamp(0.0, 1.0) * self.total_length;
        let xs: Vec<f64> = self.points.iter().map(|p| p[0]).collect();
        let ys: Vec<f64> = self.points.iter().map(|p| p[1]).collect();
        let zs: Vec<f64> = self.points.iter().map(|p| p[2]).collect();
        [
            interp_linear(&self.cum, &xs, target),
            interp_linear(&self.cum, &ys, target),
            interp_linear(&self.cum, &zs, target),
        ]
    }
}

/// Continuous click-free 3D coordinate smoother using quintic easing for retargetable spatial moves.
#[derive(Debug, Clone)]
pub struct PositionSmoother {
    start: [f64; 3],
    target: [f64; 3],
    current: [f64; 3],
    elapsed: f64,
    duration: f64,
}

impl PositionSmoother {
    pub fn new(initial: [f64; 3]) -> Self {
        Self {
            start: initial,
            target: initial,
            current: initial,
            elapsed: 0.0,
            duration: 0.0,
        }
    }

    pub fn move_to(&mut self, target: [f64; 3], duration_secs: f64) {
        self.start = self.current;
        self.target = target;
        self.elapsed = 0.0;
        self.duration = duration_secs.max(0.0);
        if self.duration <= 1e-6 {
            self.current = target;
        }
    }

    pub fn advance(&mut self, dt_secs: f64) -> [f64; 3] {
        if self.duration <= 1e-6 {
            self.current = self.target;
            return self.current;
        }
        self.elapsed = (self.elapsed + dt_secs.max(0.0)).min(self.duration);
        let u = ease_quintic(self.elapsed / self.duration);
        self.current = [
            self.start[0] + (self.target[0] - self.start[0]) * u,
            self.start[1] + (self.target[1] - self.start[1]) * u,
            self.start[2] + (self.target[2] - self.start[2]) * u,
        ];
        self.current
    }

    pub fn position(&self) -> [f64; 3] {
        self.current
    }
}

// -- Presence State Machine ------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MotionPlan {
    pub from: String,
    #[serde(rename = "from_lr")]
    pub from_side: String,
    #[serde(rename = "from_sector")]
    pub from_spot: String,
    pub to: String,
    pub head: String,
    #[serde(rename = "lr")]
    pub side: String,
    #[serde(rename = "sector")]
    pub spot: String,
    pub hand: String,
    pub from_hand: String,
    #[serde(rename = "hand_act")]
    pub hand_action: String,
    pub oral: String,
    pub contact: String,
    #[serde(rename = "tone")]
    pub voice: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mood: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pace: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whisper_tail: Option<bool>,
    pub actions: Vec<String>,
    pub kiss: String,
    pub seed: u32,
    pub utterance: u32,
    pub hold: bool,
    pub adjusted: bool,
    pub from_xyz: Option<[f64; 3]>,
    pub emotion: Option<String>,
    pub heartbeat_intensity: Option<f64>,
    pub heartbeat_bpm: Option<f64>,
    pub heartbeat_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pursue: Option<String>,
    #[serde(default)]
    pub doll_carrier: bool,
}

pub struct Presence {
    rng: StdRng,
    pub pose: String,
    pub side: String,
    pub spot: String,
    pub hand: String,
    pub hand_action: String,
    pub oral: String,
    pub contact: String,
    pub utterance: Option<u32>,
    pub position: Option<[f64; 3]>,
    pub doll_carrier: bool,
}

impl Presence {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            pose: BodyState::default().head,
            side: "right".into(),
            spot: "back_diag".into(),
            hand: "none".into(),
            hand_action: "none".into(),
            oral: "none".into(),
            contact: "none".into(),
            utterance: None,
            position: None,
            doll_carrier: false,
        }
    }

    pub fn set_doll_carrier(&mut self, enabled: bool) {
        self.doll_carrier = enabled;
    }

    pub fn body_position(&self) -> BodyState {
        BodyState {
            head: self.pose.clone(),
            lr: self.side.clone(),
            sector: self.spot.clone(),
            hand: self.hand.clone(),
            hand_act: self.hand_action.clone(),
            oral: self.oral.clone(),
            contact: self.contact.clone(),
        }
    }

    pub fn hear(&mut self, motion: &MotionPlan, track: Option<&SpatialTrack>, seconds: f64) {
        let arrive = track
            .and_then(|t| t.arrive_seconds)
            .or_else(|| track.map(|t| t.move_seconds));
        self.hand = if let Some(arr) = arrive {
            if seconds < arr {
                motion.from_hand.clone()
            } else {
                motion.hand.clone()
            }
        } else {
            motion.hand.clone()
        };
        self.hand_action = motion.hand_action.clone();
        self.oral = if is_sustained_oral(&motion.oral) {
            motion.oral.clone()
        } else {
            "none".into()
        };
        self.contact = motion.contact.clone();

        if let Some(tr) = track {
            if seconds < tr.move_seconds && tr.positions.len() >= 2 && tr.move_seconds > 0.0 {
                let at = seconds / tr.move_seconds * ((tr.positions.len() - 1) as f64);
                let i = (at.floor() as usize).min(tr.positions.len() - 2);
                let frac = at - (i as f64);
                let a = &tr.positions[i];
                let b = &tr.positions[i + 1];
                if a.len() >= 3 && b.len() >= 3 {
                    self.pose = motion.from.clone();
                    self.side = motion.from_side.clone();
                    self.spot = motion.from_spot.clone();
                    self.position = Some([
                        a[0] + (b[0] - a[0]) * frac,
                        a[1] + (b[1] - a[1]) * frac,
                        a[2] + (b[2] - a[2]) * frac,
                    ]);
                    return;
                }
            }
        }
        let to = &motion.head;
        self.pose = if to == "kiss" {
            "leaning".into()
        } else if ORAL_ACTIONS.contains(&to.as_str()) {
            "ear".into()
        } else {
            to.clone()
        };
        self.side = motion.side.clone();
        self.spot = motion.spot.clone();
        let wants_hb = motion.actions.iter().any(|a| a == "heartbeat");
        self.position = if to == "front_close" && wants_hb {
            Some(SPACE.chest_voice)
        } else if to == "chest_hug" {
            Some(place(to, &self.side, &self.spot, "cheek"))
        } else if motion.hold {
            motion.from_xyz
        } else {
            None
        };
    }

    pub fn apply_plan(&mut self, plan: &BodyPlanInput, first: bool) -> anyhow::Result<MotionPlan> {
        let owned_plan;
        let plan = if self.doll_carrier && !plan.doll_carrier {
            let mut p = plan.clone();
            p.doll_carrier = true;
            owned_plan = p;
            &owned_plan
        } else {
            plan
        };
        let cur = self.body_position();
        let body = resolve_body_plan(plan, Some(&cur))?;
        let kiss = body
            .actions
            .iter()
            .find(|a| KISSES.contains(&a.as_str()))
            .map(|a| {
                if a == "deep_kiss" {
                    "deep".to_string()
                } else {
                    a.trim_start_matches("kiss_").to_string()
                }
            })
            .unwrap_or_default();
        let is_stay = plan.doll_carrier || body.pursue.as_deref() == Some("stay");
        let is_chase = !plan.doll_carrier && body.pursue.as_deref() == Some("chase");
        let hold = if is_stay {
            (plan.head.is_none() || body.head == cur.head)
                && (plan.lr.is_none() || body.lr == cur.lr)
                && (plan.sector.is_none() || body.sector == cur.sector)
        } else if is_chase {
            false
        } else {
            plan.hold && !body.actions.iter().any(|a| a == "heartbeat")
        };
        let from_xyz = if is_chase
            && self.position.is_none()
            && dist3(
                place(&self.pose, &self.side, &self.spot, "cheek"),
                place(&body.head, &body.lr, &body.sector, "cheek"),
            ) <= WALK_DISTANCE
        {
            Some([0.0, -1.80, STAND_Z])
        } else {
            self.position
        };
        let seed: u32 = self.rng.gen_range(0..(1u32 << 30));
        if first || self.utterance.is_none() {
            self.utterance = Some(seed);
        }
        let motion = MotionPlan {
            from: self.pose.clone(),
            from_side: self.side.clone(),
            from_spot: self.spot.clone(),
            to: body.head.clone(),
            head: body.head,
            side: body.lr,
            spot: body.sector,
            hand: body.hand,
            from_hand: self.hand.clone(),
            hand_action: body.hand_act,
            oral: body.oral,
            contact: body.contact,
            voice: body.tone,
            mood: plan.emotion.clone(),
            pace: plan.pace.clone(),
            whisper_tail: plan.whisper_tail,
            actions: body.actions,
            kiss,
            seed,
            utterance: self.utterance.unwrap_or(seed),
            hold,
            adjusted: body.adjusted,
            from_xyz,
            emotion: body.emotion,
            heartbeat_intensity: body.heartbeat_intensity,
            heartbeat_bpm: body.heartbeat_bpm,
            heartbeat_seconds: body.heartbeat_seconds,
            pursue: body.pursue,
            doll_carrier: plan.doll_carrier,
        };
        self.hear(&motion, None, 0.0);
        Ok(motion)
    }
}

// -- Scene Staging & Inter-Sentence Presence Bed ---------------------------

/// Continuous inter-sentence breath presence bed (plays only when physical breath assets exist; otherwise outputs silent zero frames, never white-noise hiss).
pub struct PresenceBed {
    rate: u32,
    rng: StdRng,
    segment: Vec<f64>,
    offset: usize,
    inhale: bool,
    assets: FoleyAssetPool,
}

impl PresenceBed {
    pub fn new(rate: u32, seed: u64, assets: FoleyAssetPool) -> Self {
        Self {
            rate,
            rng: StdRng::seed_from_u64(seed),
            segment: Vec::new(),
            offset: 0,
            inhale: true,
            assets,
        }
    }

    fn refill(&mut self) {
        let inhale = self.inhale;
        let secs = if inhale {
            self.rng.gen_range(0.9..1.7)
        } else {
            self.rng.gen_range(1.6..3.0)
        };
        let pause = if inhale {
            self.rng.gen_range(0.12..0.48)
        } else {
            self.rng.gen_range(0.35..1.1)
        };
        self.inhale = !inhale;
        let air_rate = self.rate.min(16000).max(8000);
        let gain = self.rng.gen_range(0.004..0.006);
        let raw = foley::breath(
            foley::BreathRenderSpec {
                sr: air_rate,
                seconds: secs,
                inhale,
                tier: SfxTier::SleepSoothing,
            },
            &mut self.rng,
            &self.assets,
        );
        if raw.is_empty() {
            let silent_len = ((secs + pause) * self.rate as f64).round().max(32.0) as usize;
            self.segment = vec![0.0; silent_len];
            self.offset = 0;
            return;
        }
        let mut resampled = if air_rate != self.rate {
            bp::resample_linear(&raw, air_rate, self.rate)
        } else {
            raw
        };
        for v in &mut resampled {
            *v *= gain;
        }
        resampled.resize(
            resampled.len() + (self.rate as f64 * pause).round() as usize,
            0.0,
        );
        self.segment = resampled;
        self.offset = 0;
    }

    pub fn read(
        &mut self,
        count: usize,
        pose: &str,
        side: &str,
        spot: &str,
    ) -> Vec<[f32; 2]> {
        let close = matches!(
            pose,
            "ear"
                | "leaning"
                | "kiss"
                | "chest_hug"
                | "lap_pillow"
                | "embrace_back"
                | "behind_close"
                | "front_close"
                | "lie_beside"
        ) || ORAL_ACTIONS.contains(&pose);
        let p = place(
            if ORAL_ACTIONS.contains(&pose) {
                "ear"
            } else {
                pose
            },
            side,
            spot,
            "cheek",
        );
        let pan = (p[0] / norm3(p).max(1e-6)).clamp(-1.0, 1.0);
        let base_gain = if close { 1.0 } else { 0.44 };
        let gl = (base_gain * (1.0 - 0.65 * pan)) as f32;
        let gr = (base_gain * (1.0 + 0.65 * pan)) as f32;

        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            if self.offset >= self.segment.len() {
                self.refill();
            }
            let avail = (self.segment.len() - self.offset).min(count - out.len());
            for i in 0..avail {
                let s = self.segment[self.offset + i] as f32;
                out.push([s * gl, s * gr]);
            }
            self.offset += avail;
        }
        out
    }
}

/// Orchestrates and renders a binaural voice scene from a `MotionPlan` (NSFW contact, 2cm NSFW ASMR, bone-conduction headpat, heartbeat, footsteps).
/// Typed request for `BodySpace::motion` (<= 5 params).
#[derive(Debug, Clone, Copy)]
pub struct MotionRequest<'a> {
    pub current: &'a BodyState,
    pub plan: Option<&'a ResolvedBodyPlan>,
    pub from_xyz: Option<[f64; 3]>,
    pub turn: i64,
    pub emotion: &'a str,
    pub sleep: bool,
}

/// Typed request for `render_scene` (<= 5 params).
#[derive(Debug, Clone, Copy)]
pub struct SceneRenderRequest<'a> {
    pub mono: &'a [f64],
    pub sr: u32,
    pub motion: &'a MotionPlan,
    pub voice_dir: Option<&'a Path>,
    pub normalize: bool,
    pub ear_pressure: Option<f64>,
}

pub fn render_scene(
    req: &SceneRenderRequest<'_>,
    assets: &FoleyAssetPool,
) -> (Vec<[f32; 2]>, SpatialTrack) {
    let SceneRenderRequest {
        mono,
        sr,
        motion,
        voice_dir,
        normalize,
        ear_pressure,
    } = *req;
    let mut rng = StdRng::seed_from_u64(motion.seed as u64);
    let voice = if mono.is_empty() {
        Vec::new()
    } else {
        let norm = if normalize {
            bp::normalize_voice(mono)
        } else {
            mono.to_vec()
        };
        apply_biquads(&norm, &[Biquad::highpass(sr, 50.0, 0.70710678)])
    };
    let speech_s = voice.len() as f64 / sr as f64;
    let sign = if motion.side.trim().to_ascii_lowercase().starts_with('l') {
        -1.0
    } else {
        1.0
    };
    let nsfw_2cm = is_nsfw_ear_2cm(motion);

    let is_chase = !motion.doll_carrier && motion.pursue.as_deref() == Some("chase");
    let is_stay = motion.hold && (motion.doll_carrier || motion.pursue.as_deref() == Some("stay"));
    let raw_origin = motion
        .from_xyz
        .unwrap_or_else(|| place(&motion.from, &motion.from_side, &motion.from_spot, "cheek"));
    let rest = if is_stay {
        raw_origin
    } else if motion.head == "front_close" && motion.actions.iter().any(|a| a == "heartbeat") {
        SPACE.chest_voice
    } else if motion.hold && !is_chase {
        raw_origin
    } else if nsfw_2cm && motion.head == "ear" {
        place("ear_2cm", &motion.side, &motion.spot, "cheek")
    } else {
        place(&motion.head, &motion.side, &motion.spot, "cheek")
    };
    let goal = if is_stay || (!motion.doll_carrier && motion.head == "ear") {
        rest
    } else if motion.oral == "deep_kiss" {
        place("kiss", &motion.side, &motion.spot, "deep")
    } else if matches!(motion.oral.as_str(), "ear_lick" | "ear_bite") || (nsfw_2cm && NEAR_EAR.contains(&motion.oral.as_str())) {
        place("ear_2cm", &motion.side, &motion.spot, "cheek")
    } else if !motion.kiss.is_empty() {
        place("kiss", &motion.side, &motion.spot, &motion.kiss)
    } else {
        rest
    };
    let origin = if is_chase && dist3(raw_origin, goal) <= WALK_DISTANCE {
        [sign * 0.18, -1.80, STAND_Z]
    } else {
        raw_origin
    };

    let dist = dist3(origin, goal);
    let walking = !is_stay && !motion.doll_carrier && (is_chase || dist > WALK_DISTANCE);
    let route = if walking {
        build_walk_route(origin, goal, motion.hand != "none")
    } else {
        Route::new(vec![origin, goal])
    };
    let move_s = if is_stay {
        0.0
    } else if is_chase {
        (route.total_length / 1.35 + 0.35).clamp(1.0, 2.0)
    } else if walking {
        route.total_length / 0.7 + 0.3
    } else if dist > 0.05 {
        if motion.kiss == "cheek" && dist >= 0.08 {
            1.10
        } else {
            0.55
        }
    } else {
        0.0
    };
    let pos_at = |t: f64| -> [f64; 3] {
        if move_s <= 1e-6 {
            goal
        } else {
            route.eval(ease_quintic(t / move_s))
        }
    };

    let base_spl_from = spl_for(if motion.from == "far_seat" {
        &motion.from_spot
    } else {
        &motion.from
    });
    let spl_to = if nsfw_2cm {
        spl_for("ear_2cm")
    } else {
        spl_for(if motion.head == "far_seat" {
            &motion.spot
        } else {
            &motion.head
        })
    };
    let spl_from = if is_chase {
        base_spl_from.min(spl_to - 7.0)
    } else {
        base_spl_from
    };
    let spl_at = |t: f64| -> f64 {
        if move_s <= 1e-6 {
            spl_to
        } else {
            let u = (t / move_s).clamp(0.0, 1.0);
            spl_from + (spl_to - spl_from) * u
        }
    };

    enum ClipTrajectory {
        Static([f64; 3]),
        HairArc {
            progress: Vec<f64>,
            sideways: Vec<f64>,
        },
    }

    struct StagedClip {
        at: f64,
        mono: Vec<f64>,
        traj: ClipTrajectory,
        size: f64,
        level: f64,
        kind: String,
    }

    let mut clips: Vec<StagedClip> = Vec::new();
    let mut bone_layer: Option<(f64, Vec<[f64; 2]>)> = None;
    let mut lead = if move_s > 0.0 { move_s + 0.08 } else { 0.05 };

    // 1. Far stand-up + footsteps around chair + sit down, or close lean/support.
    if walking {
        if !is_chase && !motion.hold && is_seated_pose(&motion.from, &motion.from_spot) {
            let stand_clip = foley::seat(sr, &mut rng, true, assets, false);
            clips.push(StagedClip {
                at: 0.04,
                mono: stand_clip.into_iter().map(|v| v * FOLEY_PEAK).collect(),
                traj: ClipTrajectory::Static([origin[0], origin[1], origin[2] - 0.45]),
                size: 0.25,
                level: foley_level_db("seat"),
                kind: "seat".into(),
            });
        }
        let first_step = rng.gen_range(0.22..0.28);
        let last_step = (move_s - rng.gen_range(0.16..0.22)).max(first_step + 0.25);
        let step_count = (1 + ((last_step - first_step) / 0.55).round() as usize).max(2);
        for i in 0..step_count {
            let frac = (i as f64) / ((step_count - 1) as f64);
            let ts = first_step + frac * (last_step - first_step);
            let u = ease_quintic(ts / move_s);
            let here = route.eval(u);
            let ahead = route.eval((u + 0.02).min(1.0));
            let behind = route.eval((u - 0.02).max(0.0));
            let hx = ahead[0] - behind[0];
            let hy = ahead[1] - behind[1];
            let hnorm = hx.hypot(hy).max(1e-6);
            let lat = if i % 2 == 1 { 0.09 } else { -0.09 };
            let foot_pos = [
                here[0] + (hy / hnorm) * lat,
                here[1] - (hx / hnorm) * lat,
                FLOOR_Z,
            ];
            let weight = if i + 1 == step_count {
                0.67
            } else if i == 0 || i + 2 == step_count {
                0.83
            } else {
                1.0
            };
            let raw_step = foley::footstep(sr, &mut rng, weight);
            let shade = -3.0 * foot_pos[0].hypot(foot_pos[1]).min(1.5);
            let step_eq = apply_biquads(&raw_step, &[Biquad::highshelf(sr, 1250.0, shade, 0.707)]);
            clips.push(StagedClip {
                at: ts,
                mono: step_eq.into_iter().map(|v| v * FOLEY_PEAK).collect(),
                traj: ClipTrajectory::Static(foot_pos),
                size: 0.08,
                level: foley_level_db("step"),
                kind: "step".into(),
            });
        }
        let walk_cloth = foley::rustle(sr, &mut rng, move_s.min(1.2), assets, false);
        clips.push(StagedClip {
            at: 0.0,
            mono: walk_cloth.into_iter().map(|v| v * FOLEY_PEAK).collect(),
            traj: ClipTrajectory::Static([goal[0], goal[1], goal[2] - 0.35]),
            size: 0.20,
            level: foley_level_db("rustle"),
            kind: "rustle".into(),
        });
        if !is_chase && is_seated_pose(&motion.head, &motion.spot) && motion.kiss.is_empty() {
            let sit_clip = foley::seat(sr, &mut rng, false, assets, false);
            clips.push(StagedClip {
                at: (move_s - 0.15).max(0.0),
                mono: sit_clip.into_iter().map(|v| v * FOLEY_PEAK).collect(),
                traj: ClipTrajectory::Static([goal[0], goal[1], goal[2] - 0.45]),
                size: 0.25,
                level: foley_level_db("seat"),
                kind: "seat".into(),
            });
        }
    } else if dist > 0.05 {
        if motion.kiss == "cheek" && dist >= 0.08 {
            let (pressure, slide) = foley::lean_in(sr, &mut rng, 1.10, assets);
            clips.push(StagedClip {
                at: 0.0,
                mono: pressure.into_iter().map(|v| v * FOLEY_PEAK).collect(),
                traj: ClipTrajectory::Static([origin[0], origin[1] + 0.03, origin[2] - 0.39]),
                size: 0.21,
                level: foley_level_db("brace"),
                kind: "brace".into(),
            });
            clips.push(StagedClip {
                at: 0.0,
                mono: slide.into_iter().map(|v| v * FOLEY_PEAK).collect(),
                traj: ClipTrajectory::Static([goal[0], goal[1], goal[2] - 0.24]),
                size: 0.20,
                level: foley_level_db("slide"),
                kind: "slide".into(),
            });
        } else {
            let r_dur = move_s.min(0.65).max(0.25);
            let cloth = foley::rustle(sr, &mut rng, r_dur, assets, false);
            clips.push(StagedClip {
                at: 0.0,
                mono: cloth.into_iter().map(|v| v * FOLEY_PEAK).collect(),
                traj: ClipTrajectory::Static([origin[0], origin[1], origin[2] - 0.25]),
                size: 0.20,
                level: foley_level_db("rustle"),
                kind: "rustle".into(),
            });
        }
    }

    // 1b. Blank-space lie-down / stand-up cloth and body-settle foley (`lie_beside` / `far_lie` transitions).
    let was_lying = is_lying_pose(&motion.from);
    let now_lying = is_lying_pose(&motion.head);
    if !is_stay && was_lying != now_lying {
        let lie_at = if now_lying { move_s } else { 0.0 };
        let lie_pos = if now_lying {
            [goal[0], goal[1], goal[2] - 0.15]
        } else {
            [origin[0], origin[1], origin[2] - 0.15]
        };
        let press = foley::cloth_press(sr, &mut rng, 0.65, assets);
        clips.push(StagedClip {
            at: lie_at,
            mono: press.into_iter().map(|v| v * FOLEY_PEAK).collect(),
            traj: ClipTrajectory::Static(lie_pos),
            size: 0.24,
            level: foley_level_db("hug_tight"),
            kind: "cloth_press".into(),
        });
        let rust = foley::rustle(sr, &mut rng, 0.55, assets, false);
        clips.push(StagedClip {
            at: lie_at,
            mono: rust.into_iter().map(|v| v * FOLEY_PEAK).collect(),
            traj: ClipTrajectory::Static(lie_pos),
            size: 0.22,
            level: foley_level_db("rustle"),
            kind: "rustle".into(),
        });
    }

    // 1c. Cupped-hand ear covering (`cup_ear`) or gentle cheek/head palm-air contact foley (quiet skip when missing; never white noise).
    let is_cup_ear = motion.hand_action == "cup_ear";
    let is_ear_hand_hug =
        motion.head == "ear" && matches!(motion.hand.as_str(), "cheek" | "head_hug");
    if is_cup_ear || is_ear_hand_hug {
        let air_pool = assets.pool("oral", "contact_air", sr);
        if !air_pool.is_empty() {
            let air = air_pool[rng.gen_range(0..air_pool.len())].clone();
            let gain = if is_cup_ear { 0.26 } else { 0.16 };
            clips.push(StagedClip {
                at: move_s,
                mono: air.into_iter().map(|v| v * gain).collect(),
                traj: ClipTrajectory::Static([sign * 0.105, 0.008, -0.004]),
                size: 0.06,
                level: foley_level_db("touch"),
                kind: "contact".into(),
            });
        }
    }

    // 2. Light touch onset (`touch`).
    if motion.hand != "none"
        && motion.hand_action != "headpat"
        && (motion.hand != motion.from_hand || dist > 0.05)
    {
        let touch_clip = foley::rustle(sr, &mut rng, 0.35, assets, false);
        clips.push(StagedClip {
            at: move_s,
            mono: touch_clip.into_iter().map(|v| v * FOLEY_PEAK).collect(),
            traj: ClipTrajectory::Static(hand_position(&motion.hand, &motion.side)),
            size: 0.05,
            level: foley_level_db("touch"),
            kind: "contact".into(),
        });
    }

    // 3. Oral and 2cm NSFW ASMR foley (real/fine-tuned assets only; never white noise).
    if motion.oral != "none" && !motion.oral.is_empty() {
        let tier = SfxTier::resolve(&TierContext {
            head: &motion.head,
            hand_action: &motion.hand_action,
            oral: &motion.oral,
            contact: &motion.contact,
            voice: &motion.voice,
            emotion: motion.emotion.as_deref().unwrap_or(""),
            sleep_mode: false,
        });
        if let Some(raw) = foley::stage_oral_action(
            foley::StageOralInput {
                sr,
                kind: &motion.oral,
                tier,
                voice_dir,
            },
            &mut rng,
            assets,
        ) {
            if !raw.is_empty() {
                let dur = raw.len() as f64 / sr as f64;
                clips.push(StagedClip {
                    at: move_s,
                    mono: raw.into_iter().map(|v| v * FOLEY_PEAK).collect(),
                    traj: ClipTrajectory::Static(goal),
                    size: 0.022,
                    level: foley_level_db(&motion.oral),
                    kind: motion.oral.clone(),
                });
                let rec = if matches!(
                    motion.oral.as_str(),
                    "puff" | "pant" | "ear_lick" | "ear_bite"
                ) {
                    PUFF_RECOVERY
                } else {
                    0.06
                };
                lead = lead.max(move_s + dur + rec);
            }
        } else {
            tracing::debug!(
                "no oral foley asset staged for kind={} tier={:?}",
                motion.oral,
                tier
            );
        }
    }

    // 4. Chest-hug / embrace heartbeat (dedicated RNG keeps vocal micro-sway deterministic).
    if motion.actions.iter().any(|a| a == "heartbeat") {
        let mut heart_rng = StdRng::seed_from_u64((motion.seed as u64) ^ 0x5EED_CAFE);
        let (base_int, lo, hi) = heartbeat_by_emotion(motion.emotion.as_deref());
        let intensity = motion.heartbeat_intensity.unwrap_or(base_int);
        let bpm = motion
            .heartbeat_bpm
            .unwrap_or_else(|| heart_rng.gen_range(lo..hi));
        let hb_s = motion
            .heartbeat_seconds
            .unwrap_or_else(|| (lead + speech_s - move_s + 0.8).max(2.0));
        let hb = foley::heartbeat(sr, &mut heart_rng, hb_s, Some(bpm), assets);
        let cb = posture_physics(&motion.head).chest.unwrap_or(posture_physics("chest_hug").chest.unwrap());
        clips.push(StagedClip {
            at: move_s,
            mono: hb.into_iter().map(|v| v * intensity * FOLEY_PEAK).collect(),
            traj: ClipTrajectory::Static([cb[0] * sign, cb[1], cb[2]]),
            size: 0.12,
            level: foley_level_db("heartbeat"),
            kind: "heartbeat".into(),
        });
        lead = lead.max(move_s + 0.30);
    }

    // 5. Hand actions: `headpat`, `caress` (hair+bone conduction or cheek/shoulder/waist/thigh skin stroke), `hug_tight`.
    let stage_hair_with_bone =
        |dur: f64, rng: &mut StdRng| -> (StagedClip, (f64, Vec<[f64; 2]>)) {
            let (hair, bone, progress, lat_drift) = foley::hair_stroke(sr, rng, dur, assets);
            let sideways: Vec<f64> = lat_drift.into_iter().map(|d| sign * 0.012 + d).collect();
            let dark = apply_biquads(&bone, &[Biquad::highshelf(sr, 80.0, -3.0, 0.707)]);
            let bone_stereo: Vec<[f64; 2]> = (0..bone.len())
                .map(|i| {
                    let sw = sideways[i];
                    let away_l = (0.24 + sw * 8.0).clamp(0.0, 0.48);
                    let away_r = (0.24 - sw * 8.0).clamp(0.0, 0.48);
                    [
                        BONE_RMS * (bone[i] * (1.0 - away_l) + 0.76 * dark[i] * away_l),
                        BONE_RMS * (bone[i] * (1.0 - away_r) + 0.76 * dark[i] * away_r),
                    ]
                })
                .collect();
            let clip = StagedClip {
                at: move_s,
                mono: hair.into_iter().map(|v| v * FOLEY_PEAK).collect(),
                traj: ClipTrajectory::HairArc { progress, sideways },
                size: 0.04,
                level: foley_level_db("hair"),
                kind: "contact".into(),
            };
            (clip, (move_s, bone_stereo))
        };

    if motion.hand_action == "headpat" {
        let dur = (lead + speech_s + 0.6 - move_s).max(0.6);
        let (clip, bone_st) = stage_hair_with_bone(dur, &mut rng);
        clips.push(clip);
        bone_layer = Some(bone_st);
    } else if motion.hand_action == "caress" {
        let dur = (lead + speech_s + 0.6 - move_s).max(0.8);
        if matches!(motion.hand.as_str(), "head_top" | "head_hug") {
            let (clip, bone_st) = stage_hair_with_bone(dur, &mut rng);
            clips.push(clip);
            bone_layer = Some(bone_st);
        } else {
            let eff_hand = if motion.hand == "none" {
                "cheek"
            } else {
                &motion.hand
            };
            let rub = foley::skin_rub(sr, &mut rng, dur, assets);
            clips.push(StagedClip {
                at: move_s,
                mono: rub.into_iter().map(|v| v * FOLEY_PEAK).collect(),
                traj: ClipTrajectory::Static(hand_position(eff_hand, &motion.side)),
                size: 0.04,
                level: foley_level_db("caress"),
                kind: "contact".into(),
            });
        }
    } else if motion.hand_action == "hug_tight" {
        let base_c = posture_physics(&motion.head)
            .contact
            .unwrap_or([0.0, 0.10, -0.15]);
        let press = foley::cloth_press(sr, &mut rng, 0.9, assets);
        clips.push(StagedClip {
            at: move_s,
            mono: press.into_iter().map(|v| v * FOLEY_PEAK).collect(),
            traj: ClipTrajectory::Static([base_c[0] * sign, base_c[1], base_c[2]]),
            size: 0.16,
            level: foley_level_db("hug_tight"),
            kind: "hug_tight".into(),
        });
    }

    // 6. Sustained physical contact: `skin_rub`.
    if motion.contact == "skin_rub" {
        let c_dur = (lead + speech_s + 0.7 - move_s).max(1.6);
        let base_c = posture_physics(&motion.head)
            .contact
            .unwrap_or([0.0, 0.12, -0.35]);
        let cpos = [base_c[0] * sign, base_c[1], base_c[2]];
        let rub = foley::skin_rub(sr, &mut rng, c_dur, assets);
        clips.push(StagedClip {
            at: move_s,
            mono: rub.into_iter().map(|v| v * FOLEY_PEAK).collect(),
            traj: ClipTrajectory::Static(cpos),
            size: 0.08,
            level: foley_level_db("skin_rub"),
            kind: "contact".into(),
        });
    }

    let tail = (sr as f64 * TAIL_SECONDS) as usize;
    let mut end_s = (lead + speech_s).max(move_s);
    for c in &clips {
        end_s = end_s.max(c.at + c.mono.len() as f64 / sr as f64);
    }
    if let Some((b_at, ref b_st)) = bone_layer {
        end_s = end_s.max(b_at + b_st.len() as f64 / sr as f64);
    }
    let total_frames = (end_s * sr as f64).round() as usize + tail + 1;
    let mut out = vec![[0.0f64; 2]; total_frames];

    // Natural subtle breathing sway phase.
    let mut sway_rng = StdRng::seed_from_u64(motion.utterance as u64);
    let ph: [f64; 5] = [
        sway_rng.gen_range(0.0..2.0 * PI),
        sway_rng.gen_range(0.0..2.0 * PI),
        sway_rng.gen_range(0.0..2.0 * PI),
        sway_rng.gen_range(0.0..2.0 * PI),
        sway_rng.gen_range(0.0..2.0 * PI),
    ];

    if !voice.is_empty() {
        let mut padded_v = voice;
        padded_v.resize(padded_v.len() + tail, 0.0);
        let spoken = bp::render_path(
            &padded_v,
            bp::PathRenderParams {
                sr,
                size: bp::MOUTH_APERTURE_M,
                voice: true,
                profile: RenderProfile::Voice,
                voice_air: !nsfw_2cm,
            },
            |t| {
                let p = pos_at(t + lead);
                let amp = interp_linear(
                    &[0.105, 0.2, 0.5, 1.5],
                    &[0.0018, 0.007, 0.012, 0.015],
                    norm3(p),
                );
                let w = 2.0 * PI * (t + lead);
                [
                    p[0] + amp * ((0.21 * w + ph[0]).sin() + 0.5 * (0.53 * w + ph[1]).sin()),
                    p[1] + amp * 0.7 * ((0.17 * w + ph[2]).sin() + 0.4 * (0.47 * w + ph[3]).sin()),
                    p[2] + amp * 0.5 * (0.27 * w + ph[4]).sin(),
                ]
            },
            |t| spl_at(t + lead),
        );
        let start_i = (lead * sr as f64).round() as usize;
        for (i, &s) in spoken.iter().enumerate() {
            if start_i + i < out.len() {
                out[start_i + i][0] += s[0];
                out[start_i + i][1] += s[1];
            }
        }
    }

    for c in &clips {
        if c.kind == "heartbeat" || CLOSE_ORAL.contains(&c.kind.as_str()) {
            continue;
        }
        let prof = if c.kind == "contact" {
            RenderProfile::Contact
        } else {
            RenderProfile::Foley
        };
        let mut buf = c.mono.clone();
        buf.resize(
            buf.len()
                + if prof == RenderProfile::Contact {
                    (sr as f64 * 0.015) as usize
                } else {
                    tail
                },
            0.0,
        );
        let clip_params = bp::PathRenderParams {
            sr,
            size: c.size,
            voice: false,
            profile: prof,
            voice_air: false,
        };
        let st = match &c.traj {
            ClipTrajectory::Static(pos) => {
                let p = *pos;
                bp::render_path(&buf, clip_params, |_| p, |_| c.level)
            }
            ClipTrajectory::HairArc { progress, sideways } => bp::render_path(
                &buf,
                clip_params,
                |t| {
                    let idx = ((t * sr as f64).floor() as usize)
                        .min(progress.len().saturating_sub(1));
                    let angle = (35.0 - 60.0 * progress[idx]).to_radians();
                    [
                        sideways[idx],
                        SPACE.hands["head_top"][2] * angle.sin(),
                        SPACE.hands["head_top"][2] * angle.cos(),
                    ]
                },
                |_| c.level,
            ),
        };
        let start_i = (c.at * sr as f64).round() as usize;
        for (i, &s) in st.iter().enumerate() {
            if start_i + i < out.len() {
                out[start_i + i][0] += s[0];
                out[start_i + i][1] += s[1];
            }
        }
    }

    if let Some((b_at, ref b_st)) = bone_layer {
        let start_i = (b_at * sr as f64).round() as usize;
        for (i, &s) in b_st.iter().enumerate() {
            if start_i + i < out.len() {
                out[start_i + i][0] += s[0];
                out[start_i + i][1] += s[1];
            }
        }
    }

    let effective_ear_pressure = if is_cup_ear {
        Some(ear_pressure.unwrap_or(1.0).max(1.0))
    } else if is_ear_hand_hug {
        Some(ear_pressure.unwrap_or(0.48).max(0.48))
    } else {
        ear_pressure
    };
    out = bp::apply_ear_pressure(&out, sr, pos_at, effective_ear_pressure);

    // Near-ear contact sounds and heartbeat bypass ear-pressure muffling (they carry dedicated near-field/bone-conduction response).
    for c in &clips {
        let ClipTrajectory::Static(c_pos) = c.traj else {
            continue;
        };
        let start_i = (c.at * sr as f64).round() as usize;
        let st = if c.kind == "heartbeat" {
            bp::render_heartbeat(&c.mono, sr, c_pos, c.level)
        } else if CLOSE_ORAL.contains(&c.kind.as_str()) {
            let mut buf = c.mono.clone();
            buf.resize(buf.len() + (sr as f64 * 0.015) as usize, 0.0);
            bp::render_close_oral(&buf, sr, c_pos, c.level, &c.kind)
        } else {
            continue;
        };
        for (i, &s) in st.iter().enumerate() {
            if start_i + i < out.len() {
                out[start_i + i][0] += s[0];
                out[start_i + i][1] += s[1];
            }
        }
    }

    let finished = bp::finish(&out, sr);
    let track_steps = if move_s > 0.0 {
        ((move_s * 40.0).ceil() as usize + 1).max(2)
    } else {
        0
    };
    let positions: Vec<Vec<f64>> = (0..track_steps)
        .map(|i| {
            let t = move_s * (i as f64) / ((track_steps - 1) as f64);
            let p = pos_at(t);
            vec![
                (p[0] * 10000.0).round() / 10000.0,
                (p[1] * 10000.0).round() / 10000.0,
                (p[2] * 10000.0).round() / 10000.0,
            ]
        })
        .collect();
    let track = SpatialTrack {
        frames: finished.len(),
        tail_frames: tail,
        move_seconds: move_s,
        positions,
        arrive_seconds: Some(move_s),
    };
    (finished, track)
}



mod voice_renderer_impl {
    use super::*;
    use crate::drivers::wasapi_endpoint::read_render_volume;
    use crate::models::tts_zonos3::{DryVoiceSpatializer, DryVoiceStreamRenderer, TtsOptions};
    use crate::outputs::voice::binaural_physics::{
        apply_ear_pressure, apply_listener_head_yaw, dynamic_scene, finish_window_with_reflections,
        live_listener_yaw_deg, named_scene, norm3, render_path_inner, resolve_foley_dir,
        stereo_f32_to_pcm16, BedroomEarlyReflections, BinauralScene, BinauralScratch, Biquad,
        DistanceEqProfile, HeadsetSplLock, PathRenderCtx, PathRenderParams, RenderProfile,
        RenderWindow, StreamingDeEsser, StreamingDistanceEq, DEFAULT_MAX_LISTENING_SPL_DB,
        HEADSET_NOMINAL_FULLSCALE_SPL_DB, HEAD_POSE_MAX_AGE_MS, HEAD_RADIUS_M, HOP,
        MOUTH_APERTURE_M, NFFT, SPACE, TAIL_SECONDS,
    };
    use crate::outputs::voice::foley::FoleyAssetPool;
    use serde_json::{json, Value};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

struct SpatialTrajectory {
    scene: BinauralScene,
    pose_name: String,
    route: Route,
    move_s: f64,
    spl_from: f64,
    spl_to: f64,
    ear_dist_m: f64,
}

impl SpatialTrajectory {
    fn pos_at(&self, t_global_s: f64) -> [f64; 3] {
        if self.move_s <= 1e-6 {
            self.scene.source_pos
        } else {
            self.route.eval(ease_quintic(t_global_s / self.move_s))
        }
    }

    fn spl_at(&self, t_global_s: f64) -> f64 {
        if self.move_s <= 1e-6 {
            self.spl_to
        } else {
            let u = (t_global_s / self.move_s).clamp(0.0, 1.0);
            self.spl_from + (self.spl_to - self.spl_from) * u
        }
    }
}

fn spl_for_pose(pose: &str, spot: &str, nsfw_2cm: bool) -> f64 {
    if nsfw_2cm {
        return SPACE.scenes["asmr_nsfw_2cm"][3];
    }
    if pose == "far_seat" && !spot.is_empty() {
        return SPACE.distant_level;
    }
    if pose == "ear" {
        return SPACE.scenes["asmr_ear"][3];
    }
    SPACE
        .voice_levels
        .get(pose)
        .copied()
        .unwrap_or(SPACE.voice_levels["beside"])
}

fn nearest_ear_distance(p: [f64; 3]) -> f64 {
    let dl = norm3([p[0] + HEAD_RADIUS_M, p[1], p[2]]);
    let dr = norm3([p[0] - HEAD_RADIUS_M, p[1], p[2]]);
    dl.min(dr)
}

fn resolve_spatial_trajectory(opts: &TtsOptions) -> SpatialTrajectory {
    let side = if opts.side.trim().to_ascii_lowercase().starts_with('l') {
        "left"
    } else {
        "right"
    };
    if let Some(m) = opts.motion.as_ref().and_then(Value::as_object) {
        if let Some(head) = m.get("head").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            let to_side = m.get("lr").and_then(Value::as_str).unwrap_or(side);
            let to_spot = m.get("sector").and_then(Value::as_str).unwrap_or("back_diag");
            let from_head = m.get("from").and_then(Value::as_str).unwrap_or(head);
            let from_side = m.get("from_lr").and_then(Value::as_str).unwrap_or(to_side);
            let from_spot = m.get("from_sector").and_then(Value::as_str).unwrap_or(to_spot);
            let tone = m.get("tone").and_then(Value::as_str).unwrap_or("normal");
            let emo = m.get("emotion").and_then(Value::as_str).unwrap_or(&opts.emotion);
            let hold = m.get("hold").and_then(Value::as_bool).unwrap_or(false);
            let doll = m.get("doll_carrier").and_then(Value::as_bool).unwrap_or(false);
            let pursue = m.get("pursue").and_then(Value::as_str).unwrap_or("");
            let is_stay = hold && (doll || pursue == "stay");
            let is_chase = !doll && pursue == "chase";
            let nsfw_2cm = head == "ear" && (tone == "aroused" || emo.eq_ignore_ascii_case("aroused"));

            let raw_origin = m
                .get("from_xyz")
                .and_then(Value::as_array)
                .filter(|a| a.len() == 3)
                .and_then(|a| Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?]))
                .unwrap_or_else(|| place(from_head, from_side, from_spot, "cheek"));
            let goal = if is_stay {
                raw_origin
            } else if nsfw_2cm {
                place("ear_2cm", to_side, to_spot, "cheek")
            } else {
                place(head, to_side, to_spot, "cheek")
            };
            let dist = norm3([
                goal[0] - raw_origin[0],
                goal[1] - raw_origin[1],
                goal[2] - raw_origin[2],
            ]);
            let walking = !is_stay && !doll && (is_chase || dist > WALK_DISTANCE);
            let has_hand = m.get("hand").and_then(Value::as_str).is_some_and(|h| h != "none");
            let route = if walking {
                build_walk_route(raw_origin, goal, has_hand)
            } else {
                Route::new(vec![raw_origin, goal])
            };
            let move_s = if is_stay || dist <= 0.05 {
                0.0
            } else if is_chase {
                (route.total_length / 1.35 + 0.35).clamp(1.0, 2.0)
            } else if walking {
                route.total_length / 0.7 + 0.3
            } else {
                0.55
            };
            let spl_from = spl_for_pose(from_head, from_spot, false);
            let spl_to = spl_for_pose(head, to_spot, nsfw_2cm);
            let scene_name = if !opts.scene.trim().is_empty() {
                opts.scene.trim().to_string()
            } else {
                format!("pose_{head}_{to_side}")
            };
            let ear_dist_m = nearest_ear_distance(goal);
            return SpatialTrajectory {
                scene: BinauralScene {
                    name: scene_name,
                    source_pos: goal,
                    voice_spl_db: spl_to,
                },
                pose_name: head.to_string(),
                route,
                move_s,
                spl_from,
                spl_to,
                ear_dist_m,
            };
        }
    }

    // Parse posture-preserving scene names (`pose_<head>_<side>` or `pose_far_seat_<spot>_<side>`).
    let scene_trimmed = opts.scene.trim();
    if let Some(rest) = scene_trimmed.strip_prefix("pose_") {
        if let Some((body, s_tag)) = rest.rsplit_once('_') {
            if matches!(s_tag, "left" | "right") {
                let (head, spot) = if let Some(sp) = body.strip_prefix("far_seat_") {
                    ("far_seat", sp)
                } else {
                    (body, "back_diag")
                };
                let goal = place(head, s_tag, spot, "cheek");
                let spl = spl_for_pose(head, spot, false);
                let ear_dist_m = nearest_ear_distance(goal);
                return SpatialTrajectory {
                    scene: BinauralScene {
                        name: scene_trimmed.to_string(),
                        source_pos: goal,
                        voice_spl_db: spl,
                    },
                    pose_name: head.to_string(),
                    route: Route::new(vec![goal]),
                    move_s: 0.0,
                    spl_from: spl,
                    spl_to: spl,
                    ear_dist_m,
                };
            }
        }
    }

    let scene = resolve_binaural_scene(opts);
    let ear_dist_m = nearest_ear_distance(scene.source_pos);
    let pose_name = if scene.name.starts_with("asmr_") {
        "ear".to_string()
    } else if scene.name.starts_with("close_") {
        "behind_close".to_string()
    } else {
        "beside".to_string()
    };
    let spl = scene.voice_spl_db;
    let pos = scene.source_pos;
    SpatialTrajectory {
        scene,
        pose_name,
        route: Route::new(vec![pos]),
        move_s: 0.0,
        spl_from: spl,
        spl_to: spl,
        ear_dist_m,
    }
}

fn build_synced_foley_overlay(opts: &TtsOptions, sr: u32) -> Vec<[f32; 2]> {
    let Some(m) = opts.motion.as_ref().and_then(Value::as_object) else {
        return Vec::new();
    };
    let actions: Vec<String> = m
        .get("actions")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .filter(|s| !s.is_empty() && s != "none")
                .collect()
        })
        .unwrap_or_default();
    if actions.is_empty() {
        return Vec::new();
    }
    let voice_dir_path = (!opts.voice_dir.trim().is_empty()).then(|| PathBuf::from(opts.voice_dir.trim()));
    let foley_root = voice_dir_path
        .as_deref()
        .and_then(|p| p.ancestors().find_map(|a| resolve_foley_dir(Some(a))));
    let assets = foley_root
        .map(FoleyAssetPool::from_root)
        .unwrap_or_else(FoleyAssetPool::empty);
    // Only stage foley when real recorded/physical assets exist (zero synthetic oral noise).
    if assets.root().is_none() && voice_dir_path.is_none() {
        return Vec::new();
    }
    let head = m.get("head").and_then(Value::as_str).unwrap_or("beside").to_string();
    let from = m.get("from").and_then(Value::as_str).unwrap_or(&head).to_string();
    let side = m.get("lr").and_then(Value::as_str).unwrap_or("right").to_string();
    let from_side = m.get("from_lr").and_then(Value::as_str).unwrap_or(&side).to_string();
    let spot = m.get("sector").and_then(Value::as_str).unwrap_or("back_diag").to_string();
    let from_spot = m.get("from_sector").and_then(Value::as_str).unwrap_or(&spot).to_string();
    let seed = m
        .get("seed")
        .and_then(Value::as_u64)
        .or_else(|| opts.utterance.map(|u| u.max(1) as u64))
        .unwrap_or(1) as u32;
    let plan = MotionPlan {
        from,
        from_side,
        from_spot,
        to: head.clone(),
        head,
        side,
        spot,
        hand: m.get("hand").and_then(Value::as_str).unwrap_or("none").to_string(),
        from_hand: m.get("from_hand").and_then(Value::as_str).unwrap_or("none").to_string(),
        hand_action: m.get("hand_act").and_then(Value::as_str).unwrap_or("none").to_string(),
        oral: m.get("oral").and_then(Value::as_str).unwrap_or("none").to_string(),
        contact: m.get("contact").and_then(Value::as_str).unwrap_or("none").to_string(),
        voice: m.get("tone").and_then(Value::as_str).unwrap_or("normal").to_string(),
        mood: m.get("mood").and_then(Value::as_str).map(str::to_string),
        pace: m.get("pace").and_then(Value::as_str).map(str::to_string),
        whisper_tail: m.get("whisper_tail").and_then(Value::as_bool),
        actions,
        kiss: m.get("kiss").and_then(Value::as_str).unwrap_or("").to_string(),
        seed,
        utterance: seed,
        hold: m.get("hold").and_then(Value::as_bool).unwrap_or(false),
        adjusted: false,
        from_xyz: None,
        emotion: Some(opts.emotion.clone()),
        heartbeat_intensity: None,
        heartbeat_bpm: None,
        heartbeat_seconds: None,
        pursue: m.get("pursue").and_then(Value::as_str).map(str::to_string),
        doll_carrier: m.get("doll_carrier").and_then(Value::as_bool).unwrap_or(false),
    };
    let (pcm, _) = render_scene(
        &SceneRenderRequest {
            mono: &[],
            sr,
            motion: &plan,
            voice_dir: voice_dir_path.as_deref(),
            normalize: false,
            ear_pressure: None,
        },
        &assets,
    );
    pcm
}

struct VoiceRenderer {
    scene: BinauralScene,
    trajectory: SpatialTrajectory,
    head_pose_override: Option<Arc<wife_core::config::SharedListenerHeadPose>>,
    endpoint_device: Option<String>,
    endpoint_attenuation_override: Option<f64>,
    cached_spl_lock: HeadsetSplLock,
    last_vol_poll: std::time::Instant,
    pressure: Option<f64>,
    voice_air: bool,
    filter: Biquad,
    filter_state: [f64; 2],
    breathy_air_shelf: Option<(Biquad, [f64; 2])>,
    distance_eq: StreamingDistanceEq,
    de_esser: StreamingDeEsser,
    reflections: BedroomEarlyReflections,
    foley_overlay: Vec<[f32; 2]>,
    foley_cursor: usize,
    scratch: BinauralScratch,
    mono: Vec<f64>,
    stereo: Vec<[f64; 2]>,
    offset: usize,
    whisper_start: Option<usize>,
    emitted: usize,
    noise: rand::rngs::StdRng,
}

impl VoiceRenderer {
    fn new(opts: &TtsOptions, voice_air: bool) -> Self {
        use rand::SeedableRng;
        let sr = ZONOS3_SAMPLE_RATE;
        let trajectory = resolve_spatial_trajectory(opts);
        let scene = trajectory.scene.clone();
        let dist_m = norm3(scene.source_pos);
        let eq_profile = DistanceEqProfile::from_pose_and_distance(&trajectory.pose_name, dist_m);
        let tone = opts
            .motion
            .as_ref()
            .and_then(|m| m.get("tone"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let close_or_whisper = opts.asmr_mode
            || opts.closeness.is_some_and(|c| c >= 0.72)
            || trajectory.ear_dist_m <= 0.25
            || matches!(tone, "whisper" | "breathy" | "aroused")
            || scene.name.starts_with("asmr_")
            || scene.name.starts_with("close_");
        let room_rir_enabled = opts
            .motion
            .as_ref()
            .and_then(|m| m.get("room_reflections"))
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let reflections = BedroomEarlyReflections::new(
            sr,
            0.34,
            trajectory.ear_dist_m,
            room_rir_enabled,
        );
        let foley_overlay = build_synced_foley_overlay(opts, sr);
        let breathy_air_shelf = (tone == "breathy").then(|| {
            let (freq_hz, gain_db, q) = crate::outputs::voice::vocal_presets::breathy_air_shelf_params();
            (
                Biquad::highshelf(sr, (sr as f64 * 0.45).min(freq_hz), gain_db, q),
                [0.0; 2],
            )
        });
        let endpoint_device = opts
            .motion
            .as_ref()
            .and_then(|m| m.get("output_device"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let endpoint_attenuation_override = opts
            .motion
            .as_ref()
            .and_then(|m| m.get("endpoint_attenuation_db"))
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .map(|v| v.min(0.0));
        let initial_attenuation = endpoint_attenuation_override
            .unwrap_or_else(|| read_render_volume(endpoint_device.as_deref()).attenuation_db);
        let cached_spl_lock = HeadsetSplLock::with_endpoint_attenuation(
            DEFAULT_MAX_LISTENING_SPL_DB,
            HEADSET_NOMINAL_FULLSCALE_SPL_DB,
            initial_attenuation,
        );
        Self {
            scene,
            trajectory,
            head_pose_override: opts.head_pose.clone(),
            endpoint_device,
            endpoint_attenuation_override,
            cached_spl_lock,
            last_vol_poll: std::time::Instant::now(),
            pressure: resolve_ear_pressure(opts),
            voice_air,
            filter: Biquad::highpass(sr, 50.0, 0.70710678),
            filter_state: [0.0; 2],
            breathy_air_shelf,
            distance_eq: StreamingDistanceEq::new(sr, eq_profile),
            de_esser: StreamingDeEsser::new(sr, close_or_whisper),
            reflections,
            foley_overlay,
            foley_cursor: 0,
            scratch: BinauralScratch::new(sr),
            mono: Vec::new(),
            stereo: Vec::new(),
            offset: 0,
            whisper_start: None,
            emitted: 0,
            noise: rand::rngs::StdRng::seed_from_u64(12345),
        }
    }

    #[inline]
    fn current_yaw_deg(&self) -> f64 {
        if let Some(ref custom) = self.head_pose_override {
            let now_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            custom
                .load_fresh(now_ms, HEAD_POSE_MAX_AGE_MS)
                .map(|p| f64::from(p.yaw_deg))
                .filter(|y| y.is_finite())
                .unwrap_or(0.0)
        } else {
            live_listener_yaw_deg()
        }
    }

    fn render(&mut self, dry: &[f32], last: bool, cancel: &AtomicBool) -> Vec<u8> {
        if cancel.load(Ordering::Acquire) || dry.is_empty() {
            return Vec::new();
        }
        let sr = ZONOS3_SAMPLE_RATE;
        let start = self.mono.len();
        self.mono.extend(dry.iter().map(|&x| f64::from(x)));
        if last {
            self.mono.resize(self.mono.len() + (sr as f64 * TAIL_SECONDS) as usize, 0.0);
        }
        self.filter.process_stream(&mut self.mono[start..], &mut self.filter_state);
        if let Some((ref shelf, ref mut st)) = self.breathy_air_shelf {
            shelf.process_stream(&mut self.mono[start..], st);
        }
        self.distance_eq.process_stream(&mut self.mono[start..]);
        self.de_esser.process_stream(&mut self.mono[start..]);
        // Keep the STFT grid fixed across packet boundaries. Delay the right
        // edge for OLA, pressure and envelope lookahead. Emit it once at EOF.
        let end = if last {
            self.mono.len()
        } else {
            self.mono.len().saturating_sub(2 * NFFT) / HOP * HOP
        };
        if end <= self.emitted { return Vec::new(); }
        let advance = if last { 0 } else { end.saturating_sub(2 * NFFT) };
        let offset_s = self.offset as f64 / sr as f64;
        let yaw_deg = self.current_yaw_deg();
        let traj = &self.trajectory;
        let pos_at = |t: f64| apply_listener_head_yaw(traj.pos_at(offset_s + t), yaw_deg);
        render_path_inner(
            &self.mono,
            PathRenderParams {
                sr,
                size: MOUTH_APERTURE_M,
                voice: true,
                profile: RenderProfile::Voice,
                voice_air: self.voice_air,
            },
            &pos_at,
            |t| traj.spl_at(offset_s + t),
            PathRenderCtx {
                scratch: &mut self.scratch,
                out: &mut self.stereo,
                stream: Some(RenderWindow {
                    cancel,
                    offset: self.offset,
                    whisper_start: &mut self.whisper_start,
                    advance,
                    noise: &mut self.noise,
                }),
            },
        );
        if cancel.load(Ordering::Acquire) { return Vec::new(); }
        let shaped = apply_ear_pressure(
            &self.stereo,
            sr,
            &pos_at,
            self.pressure,
        );
        if cancel.load(Ordering::Acquire) { return Vec::new(); }
        if self.endpoint_attenuation_override.is_none()
            && self.last_vol_poll.elapsed() >= std::time::Duration::from_millis(250)
        {
            self.last_vol_poll = std::time::Instant::now();
            let att = read_render_volume(self.endpoint_device.as_deref()).attenuation_db;
            self.cached_spl_lock = HeadsetSplLock::with_endpoint_attenuation(
                DEFAULT_MAX_LISTENING_SPL_DB,
                HEADSET_NOMINAL_FULLSCALE_SPL_DB,
                att,
            );
        }
        let mut finished = finish_window_with_reflections(
            &shaped,
            sr,
            &self.cached_spl_lock,
            self.emitted..end,
            Some(&mut self.reflections),
        );
        if self.foley_cursor < self.foley_overlay.len() {
            let mix_n = finished.len().min(self.foley_overlay.len() - self.foley_cursor);
            for i in 0..mix_n {
                let f = self.foley_overlay[self.foley_cursor + i];
                finished[i][0] = (finished[i][0] + 0.55 * f[0]).clamp(-0.92, 0.92);
                finished[i][1] = (finished[i][1] + 0.55 * f[1]).clamp(-0.92, 0.92);
            }
            self.foley_cursor += mix_n;
        }
        self.mono.drain(..advance);
        self.offset += advance;
        self.emitted = end - advance;
        stereo_f32_to_pcm16(&finished)
    }
}

fn resolve_binaural_scene(opts: &TtsOptions) -> BinauralScene {
    let side = if opts.side.trim().to_ascii_lowercase().starts_with('l') {
        "left"
    } else {
        "right"
    };
    if !opts.scene.trim().is_empty() {
        return named_scene(opts.scene.trim());
    }
    if opts.asmr_mode {
        return named_scene(&format!("asmr_ear_{side}"));
    }
    if let Some(c) = opts.closeness {
        return dynamic_scene(c, side);
    }
    named_scene(&format!("everyday_beside_{side}"))
}

fn resolve_ear_pressure(opts: &TtsOptions) -> Option<f64> {
    opts.motion
        .as_ref()
        .and_then(|m| m.get("ear_pressure"))
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
}



    impl DryVoiceStreamRenderer for VoiceRenderer {
        fn scene_metadata(&self) -> Option<Value> {
            Some(json!({
                "name": self.scene.name,
                "source_pos": self.scene.source_pos,
                "voice_spl_db": self.scene.voice_spl_db,
            }))
        }

        fn render_packet(&mut self, dry: &[f32], is_final: bool, cancel: &AtomicBool) -> Vec<u8> {
            self.render(dry, is_final, cancel)
        }
    }

    /// Layer-2b implementation of `DryVoiceSpatializer` wired into `TTSClient::with_voice_hooks`.
    #[derive(Debug, Default, Clone, Copy)]
    pub struct BinauralVoiceSpatializer;

    impl DryVoiceSpatializer for BinauralVoiceSpatializer {
        fn create_renderer(&self, opts: &TtsOptions, voice_air: bool) -> Box<dyn DryVoiceStreamRenderer> {
            Box::new(VoiceRenderer::new(opts, voice_air))
        }
    }
}

pub use voice_renderer_impl::BinauralVoiceSpatializer;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_body_enum_counts_aligned() {
        assert_eq!(HEADS.len(), 14);
        assert_eq!(HANDS.len(), 9);
        assert_eq!(LRS.len(), 2);
        assert_eq!(SECTORS.len(), 5);
        assert_eq!(HAND_ACTS.len(), 5);
        assert_eq!(ORALS.len(), 12);
        assert_eq!(CONTACTS.len(), 4);
        assert_eq!(TONES.len(), 4);
    }

    #[test]
    fn test_resolve_chest_hug_and_oral_faithful_to_capability_gate() {
        // Valid doll actions approved by the source gate execute faithfully without silent swapping.
        let plan = BodyPlanInput {
            doll_carrier: true,
            user_posture: Some("lying".into()),
            head: Some("chest_hug".into()),
            oral: Some("kiss_lips".into()),
            contact: Some("chest_press".into()),
            ..Default::default()
        };
        let resolved = resolve_body_plan(&plan, None).unwrap();
        assert_eq!(resolved.head, "chest_hug");
        assert_eq!(resolved.oral, "kiss_lips");
        assert_eq!(resolved.contact, "chest_press");
        assert!(!resolved.adjusted);
    }

    #[test]
    fn test_resolve_hand_none_immediately_retracts() {
        let current = BodyState {
            head: "chest_hug".into(),
            lr: "right".into(),
            sector: "back_diag".into(),
            hand: "head_hug".into(),
            hand_act: "none".into(),
            oral: "none".into(),
            contact: "chest_press".into(),
        };
        let stop_plan = BodyPlanInput {
            head: Some("chest_hug".into()),
            hand: Some("none".into()),
            hand_act: Some("headpat".into()),
            ..Default::default()
        };
        let resolved = resolve_body_plan(&stop_plan, Some(&current)).unwrap();
        assert_eq!(resolved.hand, "none");
        assert_eq!(resolved.hand_act, "none");
    }

    #[test]
    fn test_resolve_daily_no_body_and_arm_reach() {
        let intimate = BodyPlanInput {
            head: Some("front_close".into()),
            hand: Some("waist".into()),
            hand_act: Some("hug_tight".into()),
            oral: Some("deep_kiss".into()),
            contact: Some("skin_rub".into()),
            tone: Some("aroused".into()),
            daily_no_body: true,
            ..Default::default()
        };
        let daily = resolve_body_plan(&intimate, None).unwrap();
        assert_eq!(daily.head, "beside");
        assert_eq!(daily.hand, "none");
        assert_eq!(daily.hand_act, "none");
        assert_eq!(daily.oral, "none");
        assert_eq!(daily.contact, "none");
        assert_eq!(daily.tone, "aroused");
        assert!(daily.adjusted);

        // No silent ArmReachPullIn pose mutation: non-doll carrier strips physical hand and keeps head="far_seat".
        let reach_plan = BodyPlanInput {
            head: Some("far_seat".into()),
            sector: Some("back_diag".into()),
            hand: Some("head_top".into()),
            ..Default::default()
        };
        let reached = resolve_body_plan(&reach_plan, None).unwrap();
        assert_eq!(reached.head, "far_seat");
        assert_eq!(reached.hand, "none");
        assert!(reached.adjusted);
    }

    #[test]
    fn test_position_smoother_and_structured_ear_position() {
        let mut sm = PositionSmoother::new([0.4, 0.3, 0.0]);
        sm.move_to([0.1, 0.0, 0.0], 0.5);
        let mid = sm.advance(0.25);
        assert!((mid[0] - 0.25).abs() < 1e-6);
        let end = sm.advance(0.25);
        assert!((end[0] - 0.1).abs() < 1e-6);

        let mut pres = Presence::new(123);
        let motion = pres.apply_plan(
            &BodyPlanInput { head: Some("ear".into()), lr: Some("left".into()), ..Default::default() },
            true,
        ).unwrap();

        assert_eq!(motion.head, "ear");
        assert_eq!(motion.side, "left");
    }

    #[test]
    fn test_render_scene_nsfw_asmr_2cm_contact_and_zero_white_noise_oral() {
        let sr = 44100;
        let mono: Vec<f64> = (0..(sr / 5))
            .map(|i| 0.2 * (2.0 * PI * 440.0 * i as f64 / sr as f64).sin())
            .collect();
        let assets = FoleyAssetPool::empty();

        // 1. Chest hug + heartbeat + headpat bone conduction.
        let mut pres = Presence::new(7);
        let plan_hb = BodyPlanInput {
            head: Some("chest_hug".into()),
            hand_act: Some("headpat".into()),
            contact: Some("chest_press".into()),
            heartbeat_seconds: Some(0.4),
            ..Default::default()
        };
        let motion_hb = pres.apply_plan(&plan_hb, true).unwrap();
        let (stereo_hb, track_hb) =
            render_scene(&SceneRenderRequest { mono: &mono, sr, motion: &motion_hb, voice_dir: None, normalize: true, ear_pressure: None }, &assets);
        assert_eq!(stereo_hb.len(), track_hb.frames);
        assert!(stereo_hb.len() > mono.len());
        assert!(stereo_hb
            .iter()
            .all(|f| f[0].is_finite() && f[1].is_finite() && f[0].abs() <= 0.90));

        // 2. 2cm NSFW ASMR left ear lick + waist caress: no white-noise hiss when oral WAV is absent; voice and caress render cleanly at left 2cm.
        let plan_nsfw = BodyPlanInput {
            head: Some("ear".into()),
            lr: Some("left".into()),
            hand: Some("waist".into()),
            hand_act: Some("caress".into()),
            oral: Some("ear_lick".into()),
            tone: Some("aroused".into()),
            emotion: Some("aroused".into()),
            ..Default::default()
        };
        let motion_nsfw = pres.apply_plan(&plan_nsfw, true).unwrap();
        assert!(is_nsfw_ear_2cm(&motion_nsfw));
        let (stereo_nsfw, track_nsfw) =
            render_scene(&SceneRenderRequest { mono: &mono, sr, motion: &motion_nsfw, voice_dir: None, normalize: true, ear_pressure: None }, &assets);
        assert_eq!(stereo_nsfw.len(), track_nsfw.frames);
        let rms_l = (stereo_nsfw
            .iter()
            .map(|f| (f[0] as f64).powi(2))
            .sum::<f64>()
            / stereo_nsfw.len() as f64)
            .sqrt();
        let rms_r = (stereo_nsfw
            .iter()
            .map(|f| (f[1] as f64).powi(2))
            .sum::<f64>()
            / stereo_nsfw.len() as f64)
            .sqrt();
        assert!(
            rms_l > rms_r * 1.6,
            "left 2cm NSFW ASMR should localize strongly left: L={rms_l}, R={rms_r}"
        );

        // 3. Front close + skin rub + tight hug.
        let plan_bed = BodyPlanInput {
            head: Some("front_close".into()),
            hand: Some("waist".into()),
            hand_act: Some("hug_tight".into()),
            contact: Some("skin_rub".into()),
            emotion: Some("aroused".into()),
            ..Default::default()
        };
        let motion_bed = pres.apply_plan(&plan_bed, true).unwrap();
        let (stereo_bed, _) = render_scene(&SceneRenderRequest { mono: &mono, sr, motion: &motion_bed, voice_dir: None, normalize: true, ear_pressure: None }, &assets);
        assert!(stereo_bed
            .iter()
            .all(|f| f[0].is_finite() && f[1].is_finite() && f[0].abs() <= 0.90));

        // 4. With an empty asset pool, PresenceBed returns silent zero frames without looping or emitting white noise.
        let mut bed = PresenceBed::new(sr, 99, FoleyAssetPool::empty());
        let quiet = bed.read(1024, "ear", "right", "back_diag");
        assert_eq!(quiet.len(), 1024);
        assert!(quiet.iter().all(|s| s[0] == 0.0 && s[1] == 0.0));
    }

    #[test]
    fn test_posture_summary_label() {
        let hb_plan = BodyPlanInput {
            doll_carrier: true,
            user_posture: Some("lying".into()),
            head: Some("chest_hug".into()),
            contact: Some("chest_press".into()),
            emotion: Some("affectionate".into()),
            ..Default::default()
        };
        let her = wife_i18n::global().her();
        let r_hb = resolve_body_plan(&hb_plan, None).unwrap();
        assert_eq!(
            posture_summary_label(&r_hb).as_deref(),
            Some(her.text(wife_i18n::PromptKey::SpatialDescChestHug).as_str())
        );

        let kiss_plan = BodyPlanInput {
            head: Some("ear".into()),
            oral: Some("kiss_ear".into()),
            ..Default::default()
        };
        let r_kiss = resolve_body_plan(&kiss_plan, None).unwrap();
        assert_eq!(
            posture_summary_label(&r_kiss).as_deref(),
            Some(her.text(wife_i18n::PromptKey::SpatialDescEar).as_str())
        );

        let pat_plan = BodyPlanInput {
            hand: Some("head_top".into()),
            hand_act: Some("headpat".into()),
            ..Default::default()
        };
        let _ = resolve_body_plan(&pat_plan, None).unwrap();

        let rub_plan = BodyPlanInput {
            doll_carrier: true,
            user_posture: Some("lying".into()),
            head: Some("front_close".into()),
            contact: Some("skin_rub".into()),
            ..Default::default()
        };
        let r_rub = resolve_body_plan(&rub_plan, None).unwrap();
        assert_eq!(
            posture_summary_label(&r_rub).as_deref(),
            Some(her.text(wife_i18n::PromptKey::SpatialDescFrontClose).as_str())
        );

        let cur = BodyState {
            head: "chest_hug".into(),
            lr: "right".into(),
            sector: "back_diag".into(),
            hand: "head_hug".into(),
            hand_act: "none".into(),
            oral: "none".into(),
            contact: "chest_press".into(),
        };
        let stop_plan = BodyPlanInput {
            head: Some("beside".into()),
            hand: Some("none".into()),
            ..Default::default()
        };
        let r_stop = resolve_body_plan(&stop_plan, Some(&cur)).unwrap();
        assert_eq!(posture_summary_label(&r_stop), None);
    }

    #[test]
    fn test_sustained_oral_and_hand_actions_persist_until_cleared() {
        let mut space = BodySpace {
            phase: None,
            stage: 3,
            doll: false,
            user_height: 158.,
            doll_height: 145.,
            posture: None,
        };
        // 1. Sustained oral ("ear_lick") persists across subsequent turns when body omits oral
        let s1 = space.resolve(
            &BodyState::default(),
            BodyPlanInput {
                head: Some("ear".into()),
                oral: Some("ear_lick".into()),
                ..Default::default()
            },
        ).unwrap();
        let st1 = s1.state();
        assert_eq!(st1.oral, "ear_lick");
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/spatial_presence_cjk.json")).unwrap();
        let loc_audio = space.location(&st1, None);
        assert!(loc_audio.contains(
            wife_i18n::global()
                .her()
                .text(wife_i18n::PromptKey::SpatialCmEarLick)
                .as_str()
        ));
        assert!(!loc_audio.contains(fx["loc_lick"].as_str().unwrap()));

        let s2 = space.resolve(&st1, BodyPlanInput::default()).unwrap();
        assert_eq!(s2.oral, "ear_lick");
        assert_eq!(s2.state().oral, "ear_lick");

        // Explicit oral="none" clears sustained oral cleanly
        let s3 = space.resolve(
            &s2.state(),
            BodyPlanInput {
                oral: Some("none".into()),
                ..Default::default()
            },
        ).unwrap();
        assert_eq!(s3.state().oral, "none");

        // 2. One-shot oral ("kiss_ear") does NOT stick into BodyState
        let s_kiss = space.resolve(
            &BodyState::default(),
            BodyPlanInput {
                oral: Some("kiss_ear".into()),
                ..Default::default()
            },
        ).unwrap();
        assert_eq!(s_kiss.oral, "kiss_ear");
        assert_eq!(s_kiss.state().oral, "none");

        // 3. Doll carrier: sustained headpat persists across turns until hand="none"
        space.doll = true;
        space.posture = Some("lying".into());
        let p1 = space.resolve(
            &BodyState::default(),
            BodyPlanInput {
                hand: Some("head_top".into()),
                hand_act: Some("headpat".into()),
                ..Default::default()
            },
        ).unwrap();
        assert_eq!(p1.state().hand_act, "headpat");
        let p2 = space.resolve(&p1.state(), BodyPlanInput::default()).unwrap();
        assert_eq!(p2.state().hand_act, "headpat");
    }

    #[test]
    fn test_body_pursue_chase_and_stay_trajectories() {
        let mut pres = Presence::new(7);
        pres.pose = "far_seat".into();
        pres.spot = "back_diag".into();
        let stay_m = pres.apply_plan(
            &BodyPlanInput {
                pursue: Some("stay".into()),
                ..Default::default()
            },
            true,
        ).unwrap();
        assert_eq!(stay_m.pursue.as_deref(), Some("stay"));
        assert!(stay_m.hold);
        let voice: Vec<f64> = (0..12000).map(|i| ((i as f64) * 0.05).sin() * 0.12).collect();
        let assets = FoleyAssetPool::empty();
        let (_pcm_stay, tr_stay) = render_scene(&SceneRenderRequest { mono: &voice, sr: 24000, motion: &stay_m, voice_dir: None, normalize: false, ear_pressure: None }, &assets);
        assert_eq!(tr_stay.move_seconds, 0.0);

        let toward_left = pres.apply_plan(&BodyPlanInput {
            head: Some("beside".into()), lr: Some("left".into()), pursue: Some("stay".into()),
            ..Default::default()
        }, true).unwrap();
        assert!(!toward_left.hold);
        assert_eq!(toward_left.side, "left");

        let chase_m = pres.apply_plan(
            &BodyPlanInput {
                pursue: Some("chase".into()),
                ..Default::default()
            },
            true,
        ).unwrap();
        assert_eq!(chase_m.pursue.as_deref(), Some("chase"));
        assert_eq!(chase_m.head, "beside");
        let (_pcm_chase, tr_chase) = render_scene(&SceneRenderRequest { mono: &voice, sr: 24000, motion: &chase_m, voice_dir: None, normalize: false, ear_pressure: None }, &assets);
        assert!(
            (1.0..=2.0).contains(&tr_chase.move_seconds),
            "chase trajectory must be 1-2s, got {}",
            tr_chase.move_seconds
        );
        let first_d = norm3([tr_chase.positions[0][0], tr_chase.positions[0][1], tr_chase.positions[0][2]]);
        let last_p = tr_chase.positions.last().unwrap();
        let last_d = norm3([last_p[0], last_p[1], last_p[2]]);
        assert!(first_d > last_d + 0.6, "chase must approach from far ({first_d}) to near ({last_d})");
    }

    #[test]
    fn test_doll_carrier_default_height_sitting_blocks_chest_hug_and_heartbeat() {
        let plan = BodyPlanInput {
            doll_carrier: true,
            user_posture: Some("sitting".into()),
            head: Some("chest_hug".into()),
            contact: Some("chest_press".into()),
            ..Default::default()
        };
        assert_eq!(plan.user_height_cm, 158.0);
        assert_eq!(plan.doll_height_cm, 145.0);

        let res = resolve_body_plan(&plan, None).unwrap();
        assert_eq!(res.head, "behind_close");
        assert_eq!(res.contact, "none");
        assert!(!res.actions.iter().any(|a| a == "heartbeat"));
        assert!(res.adjusted);

        // `above` head position is rejected when sitting height gap >= 8cm; valid near actions execute faithfully.
        let above_res = resolve_body_plan(
            &BodyPlanInput {
                doll_carrier: true,
                user_posture: Some("sitting".into()),
                head: Some("above".into()),
                hand_act: Some("headpat".into()),
                ..Default::default()
            },
            None,
        ).unwrap();
        assert_eq!(above_res.head, "behind_close");
        assert_eq!(above_res.hand_act, "headpat");
        assert!(above_res.adjusted);

        let hug_res = resolve_body_plan(
            &BodyPlanInput {
                doll_carrier: true,
                user_posture: Some("sitting".into()),
                head: Some("front_close".into()),
                hand: Some("waist".into()),
                hand_act: Some("hug_tight".into()),
                ..Default::default()
            },
            None,
        ).unwrap();
        assert_eq!(hug_res.head, "front_close");
        assert_eq!(hug_res.hand, "waist");
        assert_eq!(hug_res.hand_act, "hug_tight");
        assert!(!hug_res.adjusted);
    }

    #[test]
    fn test_doll_carrier_lying_allows_chest_hug_heartbeat_and_headpat() {
        let res = resolve_body_plan(
            &BodyPlanInput {
                doll_carrier: true,
                user_posture: Some("lying".into()),
                head: Some("chest_hug".into()),
                contact: Some("chest_press".into()),
                hand_act: Some("headpat".into()),
                    ..Default::default()
            },
            None,
        ).unwrap();
        assert_eq!(res.head, "chest_hug");
        assert_eq!(res.contact, "chest_press");
        assert_eq!(res.hand_act, "headpat");
        assert!(res.actions.iter().any(|a| a == "chest_press"));

        let ear_res = resolve_body_plan(
            &BodyPlanInput {
                doll_carrier: true,
                user_posture: Some("lying".into()),
                head: Some("ear".into()),
                tone: Some("whisper".into()),
                ..Default::default()
            },
            None,
        ).unwrap();
        assert_eq!(ear_res.head, "ear");
        assert_eq!(ear_res.tone, "whisper");
    }

    #[test]
    fn test_doll_carrier_character_height_override_and_blocks_chase_walking() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/spatial_presence_cjk.json")).unwrap();
        let profile = serde_json::json!({"name": fx["tall_char_name"], "doll_height_cm": 154.0});
        let eff_doll_h = wife_core::config::effective_doll_height_cm(Some(&profile), 145.0);
        assert_eq!(eff_doll_h, 154.0);

        // Height gap 158 - 154 = 4cm < 8cm, so sitting chest-hug heartbeat is allowed.
        let tall_res = resolve_body_plan(
            &BodyPlanInput {
                doll_carrier: true,
                user_height_cm: 158.0,
                doll_height_cm: eff_doll_h,
                user_posture: Some("sitting".into()),
                head: Some("chest_hug".into()),
                contact: Some("chest_press".into()),
                ..Default::default()
            },
            None,
        ).unwrap();
        assert_eq!(tall_res.head, "chest_hug");
        assert_eq!(tall_res.contact, "chest_press");
        assert!(tall_res.actions.iter().any(|a| a == "chest_press"));

        // doll_carrier mode blocks autonomous chase walking and footstep displacement.
        let mut pres = Presence::new(11);
        pres.pose = "far_seat".into();
        pres.spot = "back_diag".into();
        let blocked = pres.apply_plan(
            &BodyPlanInput {
                doll_carrier: true,
                pursue: Some("chase".into()),
                ..Default::default()
            },
            true,
        ).unwrap();
        assert_eq!(blocked.pursue, None);
        assert!(blocked.adjusted);
        assert!(blocked.doll_carrier);
        let voice: Vec<f64> = (0..12000).map(|i| ((i as f64) * 0.05).sin() * 0.12).collect();
        let assets = FoleyAssetPool::empty();
        let (_pcm, tr) = render_scene(&SceneRenderRequest { mono: &voice, sr: 24000, motion: &blocked, voice_dir: None, normalize: false, ear_pressure: None }, &assets);
        assert_eq!(tr.move_seconds, 0.0);
    }

    #[test]
    fn test_doll_carrier_clamps_far_seat_leave_and_blocks_mood_pose_drift() {
        // 1. General branch: retain existing near cur.head, clamp pursue="leave" -> "stay", clear non-lying spot.
        let cur_near = BodyState {
            head: "leaning".into(),
            lr: "left".into(),
            sector: "back_diag".into(),
            hand: "shoulder".into(),
            hand_act: "none".into(),
            oral: "none".into(),
            contact: "none".into(),
        };
        let res = resolve_body_plan(
            &BodyPlanInput {
                doll_carrier: true,
                head: Some("far_seat".into()),
                sector: Some("back_diag".into()),
                pursue: Some("chase".into()),
                ..Default::default()
            },
            Some(&cur_near),
        ).unwrap();
        assert_eq!(res.head, "leaning");
        assert_eq!(res.pursue, None);
        assert_eq!(res.sector, "back_diag");
        assert_eq!(res.hand, "none");
        assert!(res.adjusted);
        // Invalid pursue enum ("leave") is rejected fail-closed.
        assert!(resolve_body_plan(
            &BodyPlanInput {
                doll_carrier: true,
                pursue: Some("leave".into()),
                ..Default::default()
            },
            Some(&cur_near),
        )
        .is_err());

        // 2. Downgrade existing cur.head="far_seat" to "beside"; keep the 5 valid blank-space SECTORS;
        //    invalid enum strings are rejected fail-closed.
        let cur_far = BodyState {
            head: "far_seat".into(),
            lr: "right".into(),
            sector: "back_diag".into(),
            hand: "none".into(),
            hand_act: "none".into(),
            oral: "none".into(),
            contact: "none".into(),
        };
        for &valid_spot in SECTORS {
            let res_valid = resolve_body_plan(
                &BodyPlanInput {
                    doll_carrier: true,
                    head: Some("far_seat".into()),
                    sector: Some(valid_spot.into()),
                    ..Default::default()
                },
                Some(&cur_far),
            ).unwrap();
            assert_eq!(res_valid.head, "beside");
            assert_eq!(res_valid.sector, valid_spot, "doll_carrier must preserve valid spot {valid_spot}");
            assert!(res_valid.adjusted);
        }
        assert!(resolve_body_plan(
            &BodyPlanInput {
                doll_carrier: true,
                head: Some("far_seat".into()),
                sector: Some("invalid_spot".into()),
                ..Default::default()
            },
            Some(&cur_far),
        ).is_err());

        // 3. daily_no_body branch likewise blocks far_seat / chase and preserves valid sector.
        let res_daily = resolve_body_plan(
            &BodyPlanInput {
                doll_carrier: true,
                daily_no_body: true,
                head: Some("far_seat".into()),
                sector: Some("back_diag".into()),
                pursue: Some("chase".into()),
                ..Default::default()
            },
            Some(&cur_far),
        ).unwrap();
        assert_eq!(res_daily.head, "beside");
        assert_eq!(res_daily.pursue, None);
        assert_eq!(res_daily.sector, "back_diag");
        assert!(res_daily.adjusted);
    }

    #[test]
    fn body_schema_and_binaural_render_use_the_same_calibration() {
        assert_eq!(SPACE.postures.len(), HEADS.len());
        assert_eq!(SPACE.spots.len(), SECTORS.len());
        for head in HEADS {
            assert!(SPACE.postures.contains_key(*head));
            assert!(spl_for(head).is_finite());
            for spot in SECTORS {
                assert!(SPACE.spots.contains_key(*spot));
                let [x, y, z] = place(head, "right", spot, "");
                assert_eq!(place(head, "left", spot, ""), [-x, y, z]);
                assert!(x.is_finite() && y.is_finite() && z.is_finite());
            }
        }
        for side in ["left", "right"] {
            let ear = place("ear_2cm", side, "", "");
            assert_eq!(ear, bp::nsfw_2cm_scene(side).source_pos);
            assert_eq!(
                bp::dynamic_scene(0., side).source_pos,
                bp::named_scene(&format!("everyday_beside_{side}")).source_pos
            );
            assert!(((ear[0].abs() - bp::HEAD_RADIUS_M) - 0.02).abs() < 1e-8);
        }
        for key in HANDS.iter().filter(|s| **s != "none") {
            assert!(SPACE.hands.contains_key(*key));
        }
    }

    #[test]
    fn test_wave11a_blank_space_relative_location_zero_furniture_and_cup_ear_lie_foley() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/spatial_presence_cjk.json")).unwrap();
        let forbidden: Vec<&str> = fx["forbidden_furniture"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        for &h in HEADS {
            for &sp in SECTORS {
                for &sd in LRS {
                    let desc = relative_location(h, sd, sp, None);
                    for &bad in &forbidden {
                        assert!(
                            !desc.contains(bad),
                            "furniture word {bad:?} leaked in relative_location({h}, {sd}, {sp}): {desc}"
                        );
                    }
                }
            }
        }
        let her = wife_i18n::global().her();
        let right = her.text(wife_i18n::PromptKey::SpatialDRight);
        let left = her.text(wife_i18n::PromptKey::SpatialDLeft);
        let back_r = her.text(wife_i18n::PromptKey::SpatialSpotBackR);
        let emb_desc = relative_location("embrace_back", "right", "back_diag", None);
        let emb_expected = her.fmt_spatial_where_dist(
            round_dist_m(norm3(place("embrace_back", "right", "back_diag", "cheek"))),
            her.fmt_spatial_w_embrace_back(right.as_str()).as_str(),
        );
        assert_eq!(emb_desc, emb_expected.as_str(), "got: {emb_desc}");
        let cup_desc = relative_location_with_hand("ear", "right", "back_diag", "cup_ear", None);
        let cup_expected = her.fmt_spatial_cupped_where(
            right.as_str(),
            round_dist_m(norm3(place("ear", "right", "back_diag", "cheek"))),
        );
        assert_eq!(cup_desc, cup_expected.as_str(), "got: {cup_desc}");
        let lie_desc = relative_location("lie_beside", "left", "side", None);
        let lie_expected = her.fmt_spatial_lie_beside(
            left.as_str(),
            round_dist_m(norm3(place("lie_beside", "left", "side", "cheek"))),
        );
        assert_eq!(lie_desc, lie_expected.as_str(), "got: {lie_desc}");
        let far_seat_desc = relative_location("far_seat", "right", "back_diag", None);
        let far_seat_expected = her.fmt_spatial_sit_away(
            back_r.as_str(),
            round_dist_m(norm3(place("far_seat", "right", "back_diag", "cheek"))),
        );
        assert_eq!(far_seat_desc, far_seat_expected.as_str(), "got: {far_seat_desc}");

        // lie_beside & far_lie physics + cloth_press/rustle foley rendering
        assert!(is_lying_pose("lie_beside"));
        assert!(is_lying_pose("far_lie"));
        assert!(!is_lying_pose("embrace_back"));
        let sr = 24_000u32;
        let voice: Vec<f64> = (0..sr as usize)
            .map(|i| 0.15 * (2.0 * PI * 320.0 * i as f64 / sr as f64).sin())
            .collect();
        let assets = FoleyAssetPool::empty();
        let mut pres = Presence::new(2026);
        assert_eq!(pres.pose, "behind_close");
        assert_eq!(pres.spot, "back_diag");
        assert_eq!(BodyState::default().head, "behind_close");
        assert_eq!(BodyState::default().sector, "back_diag");

        let m_lie = pres.apply_plan(
            &BodyPlanInput {
                head: Some("far_lie".into()),
                sector: Some("back_diag".into()),
                ..Default::default()
            },
            true,
        ).unwrap();
        assert_eq!(m_lie.head, "far_lie");
        let (pcm_lie, tr_lie) = render_scene(&SceneRenderRequest { mono: &voice, sr, motion: &m_lie, voice_dir: None, normalize: false, ear_pressure: None }, &assets);
        assert_eq!(pcm_lie.len(), tr_lie.frames);
        assert!(tr_lie.move_seconds > 0.5, "walking to far_lie must take movement time");
        assert!(pcm_lie.iter().any(|s| s[0].abs() > 1e-4 || s[1].abs() > 1e-4));

        // cup_ear resolves near ear and renders with ear pressure (and quiet skip when contact_air asset missing)
        let m_cup = pres.apply_plan(
            &BodyPlanInput {
                head: Some("ear".into()),
                lr: Some("right".into()),
                hand_act: Some("cup_ear".into()),
                tone: Some("whisper".into()),
                ..Default::default()
            },
            true,
        ).unwrap();
        assert_eq!(m_cup.head, "ear");
        assert_eq!(m_cup.hand_action, "cup_ear");
        let (pcm_cup, _tr_cup) = render_scene(&SceneRenderRequest { mono: &voice, sr, motion: &m_cup, voice_dir: None, normalize: false, ear_pressure: None }, &assets);
        assert!(pcm_cup.iter().all(|s| s[0].is_finite() && s[1].is_finite()));

        // doll_carrier blocks far_lie identically to far_seat
        let res_doll_far_lie = resolve_body_plan(
            &BodyPlanInput {
                head: Some("far_lie".into()),
                sector: Some("back_diag".into()),
                doll_carrier: true,
                ..Default::default()
            },
            Some(&BodyState {
                head: "far_lie".into(),
                lr: "right".into(),
                sector: "back_diag".into(),
                hand: "none".into(),
                hand_act: "none".into(),
                oral: "none".into(),
                contact: "none".into(),
            }),
        ).unwrap();
        assert_eq!(res_doll_far_lie.head, "beside");
        assert!(res_doll_far_lie.adjusted);
    }

    #[test]
    fn explicit_space_overrides_stale_or_invented_body_fields() {
        let mut space = BodySpace {
            phase: None,
            stage: 3,
            doll: false,
            user_height: 158.,
            doll_height: 145.,
            posture: None,
        };
        let cur = BodyState::default();
        let physical = BodyPlanInput {
            doll_carrier: true,
            head: Some("chest_hug".into()),
            hand: Some("head_hug".into()),
            contact: Some("chest_press".into()),
            user_posture: Some("lying".into()),
            ..Default::default()
        };
        let daily = space.resolve(&cur, physical.clone()).unwrap();
        assert_eq!(daily.contact, "none");
        assert_eq!(daily.hand, "none");
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/spatial_presence_cjk.json")).unwrap();
        assert!(!space.location(&cur, None).contains(fx["hug_word"].as_str().unwrap()));
        let ear = BodyPlanInput {
            tone: Some("aroused".into()),
            oral: Some("ear_lick".into()),
            hand_act: Some("cup_ear".into()),
            ..physical.clone()
        };
        let close = space.resolve(&cur, ear.clone()).unwrap();
        assert_eq!(
            (close.head.as_str(), close.oral.as_str(), close.hand_act.as_str()),
            ("ear", "ear_lick", "cup_ear")
        );
        assert_eq!(close.contact, "none");
        assert_eq!(close.tone, "aroused");
        assert!(!close.actions.contains(&"heartbeat".to_owned()));
        space.doll = true;
        assert_eq!(space.resolve(&cur, physical.clone()).unwrap().contact, "none");
        space.posture = Some("lying".into());
        assert_eq!(space.resolve(&cur, physical).unwrap().contact, "chest_press");
    }

    #[test]
    fn test_wave12b_presence_bed_close_gains_and_doll_carrier_lying_priority() {
        let tmp = std::env::temp_dir().join(format!(
            "wife_presence_bed_wave12b_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let neural = tmp.join("neural");
        std::fs::create_dir_all(&neural).unwrap();

        let sr = 16000u32;
        let samples: Vec<i16> = (0..sr as usize)
            .map(|i| {
                let t = i as f64 / sr as f64;
                ((2.0 * PI * 240.0 * t).sin() * 12000.0) as i16
            })
            .collect();
        let data_len = (samples.len() * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_len as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(neural.join("inhale_01.wav"), &wav).unwrap();

        let assets = FoleyAssetPool::from_root(&tmp);
        let sum_abs_lr = |pose: &str| -> f64 {
            let mut bed = PresenceBed::new(sr, 20261210, assets.clone());
            let frames = bed.read(4000, pose, "right", "back_diag");
            frames.iter().map(|f| (f[0] + f[1]).abs() as f64).sum()
        };

        let ref_ear = sum_abs_lr("ear");
        let far_energy = sum_abs_lr("far_seat");
        assert!(ref_ear > 1.0, "expected audible breath energy, got {ref_ear}");
        assert!(
            (ref_ear / far_energy - 1.0 / 0.44).abs() < 0.05,
            "ear vs far_seat gain ratio should be 1.0/0.44: ear={ref_ear}, far={far_energy}"
        );
        for pose in ["behind_close", "front_close", "lie_beside"] {
            let e = sum_abs_lr(pose);
            assert!(
                (e - ref_ear).abs() / ref_ear < 1e-4,
                "{pose} must use 1.0x close breath gain (got {e}, expected {ref_ear})"
            );
        }
        let _ = std::fs::remove_dir_all(&tmp);

        // doll_carrier daily_no_body also preserves all 5 blank-space SECTORS
        for &sp in SECTORS {
            let res_daily = resolve_body_plan(
                &BodyPlanInput {
                    doll_carrier: true,
                    daily_no_body: true,
                    head: Some("far_lie".into()),
                    sector: Some(sp.into()),
                    ..Default::default()
                },
                None,
            ).unwrap();
            assert_eq!(res_daily.sector, sp, "daily_no_body doll_carrier must preserve {sp}");
        }

        // Her sound-source position cannot stand in for his actual posture.

        let cur_lying = BodyState {
            head: "lie_beside".into(),
            lr: "right".into(),
            sector: "side".into(),
            hand: "none".into(),
            hand_act: "none".into(),
            oral: "none".into(),
            contact: "none".into(),
        };
        let unknown_posture = resolve_body_plan(
            &BodyPlanInput {
                doll_carrier: true,
                head: Some("chest_hug".into()),
                contact: Some("chest_press".into()),
                ..Default::default()
            },
            Some(&cur_lying),
        ).unwrap();
        assert_eq!(unknown_posture.head, "lie_beside");
        assert_eq!(unknown_posture.contact, "none");

        // Explicit user_posture="sitting" overrides stale cur.head="lie_beside" -> restricts chest_hug
        let sit_override = resolve_body_plan(
            &BodyPlanInput {
                doll_carrier: true,
                user_posture: Some("sitting".into()),
                head: Some("chest_hug".into()),
                contact: Some("chest_press".into()),
                ..Default::default()
            },
            Some(&cur_lying),
        ).unwrap();
        assert_eq!(sit_override.head, "lie_beside");
        assert_eq!(sit_override.contact, "none");
    }

    #[test]
    fn test_wave15e_deep_kiss_executes_faithfully_without_silent_rewrite() {
        let dk = resolve_body_plan(
            &BodyPlanInput {
                doll_carrier: true,
                user_posture: Some("lying".into()),
                head: Some("chest_hug".into()),
                oral: Some("deep_kiss".into()),
                ..Default::default()
            },
            None,
        ).unwrap();
        assert_eq!(dk.head, "chest_hug");
        assert_eq!(dk.oral, "deep_kiss");

        let dk_from_beside = resolve_body_plan(
            &BodyPlanInput {
                doll_carrier: true,
                user_posture: Some("lying".into()),
                head: Some("beside".into()),
                oral: Some("deep_kiss".into()),
                ..Default::default()
            },
            None,
        ).unwrap();
        assert_eq!(dk_from_beside.head, "beside");
    }

    #[test]
    fn voice_renderer_honors_endpoint_attenuation_in_spl_lock() {
        use crate::models::tts_zonos3::{DryVoiceSpatializer, TtsOptions};
        use std::sync::atomic::AtomicBool;

        let spatializer = BinauralVoiceSpatializer;
        let dry: Vec<f32> = (0..12_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / ZONOS3_SAMPLE_RATE as f32).sin() * 0.9)
            .collect();
        let cancel = AtomicBool::new(false);

        let render_peak = |attenuation_db: f64| -> f64 {
            let mut opts = TtsOptions::default();
            opts.scene = "asmr_ear_right".into();
            opts.motion = Some(serde_json::json!({
                "endpoint_attenuation_db": attenuation_db
            }));
            let mut renderer = spatializer.create_renderer(&opts, false);
            let pcm = renderer.render_packet(&dry, true, &cancel);
            assert!(!pcm.is_empty());
            pcm.chunks_exact(2)
                .map(|b| (i16::from_le_bytes([b[0], b[1]]) as f64 / 32768.0).abs())
                .fold(0.0f64, f64::max)
        };

        let peak_0db = render_peak(0.0);
        let peak_neg18db = render_peak(-18.0);
        assert!(
            peak_0db < 0.35,
            "VoiceRenderer at 0 dB OS volume must cap output under 72 dB RMS / 82 dB peak: {peak_0db}"
        );
        assert!(
            peak_neg18db > peak_0db * 2.0,
            "VoiceRenderer must scale SPL lock headroom with endpoint attenuation: 0dB={peak_0db}, -18dB={peak_neg18db}"
        );
    }
}
