//! Declarative manifest and canonical FNV-1a 64-bit schema hashing for Arch-8 `.w4cm` v1.
//!
//! Locks the shared 16 sensory channels, 8 log-spaced MS-CfC time constants `tau_k`,
//! 16 piecewise-constant hazard bin edges, and 7 full-duplex expression actions across
//! PyTorch training/export and Rust CPU inference.

use serde::{Deserialize, Serialize};

pub const NUM_CHANNELS: usize = 16;
pub const NUM_KINEMATIC_FEATURES: usize = 5;
pub const INPUT_FEATURE_DIM: usize = NUM_CHANNELS * NUM_KINEMATIC_FEATURES;
pub const NUM_BANDS: usize = 8;
pub const HAZARD_BINS: usize = 16;
pub const HAZARD_EDGE_COUNT: usize = HAZARD_BINS + 1;
pub const NUM_POLICY_ACTIONS: usize = 7;
pub const NUM_EMOTION_DIMS: usize = 16;

/// Canonical 16 sensory channels (order locked to `.w4cm` v1 manifest hash).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(usize)]
pub enum ChannelId {
    MicVad = 0,
    MicRms = 1,
    MicPitchNorm = 2,
    AmbientCough = 3,
    AmbientSigh = 4,
    AmbientNoiseFloor = 5,
    CameraLuma = 6,
    CameraMotion = 7,
    CameraThirdPerson = 8,
    ScreenActivity = 9,
    DesktopHidRate = 10,
    PcAudioEnergy = 11,
    HrNorm = 12,
    TtsSpeaking = 13,
    TtsClauseProgress = 14,
    UserPresence = 15,
}

impl ChannelId {
    pub const ALL: [Self; NUM_CHANNELS] = [
        Self::MicVad,
        Self::MicRms,
        Self::MicPitchNorm,
        Self::AmbientCough,
        Self::AmbientSigh,
        Self::AmbientNoiseFloor,
        Self::CameraLuma,
        Self::CameraMotion,
        Self::CameraThirdPerson,
        Self::ScreenActivity,
        Self::DesktopHidRate,
        Self::PcAudioEnergy,
        Self::HrNorm,
        Self::TtsSpeaking,
        Self::TtsClauseProgress,
        Self::UserPresence,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MicVad => "mic_vad",
            Self::MicRms => "mic_rms",
            Self::MicPitchNorm => "mic_pitch_norm",
            Self::AmbientCough => "ambient_cough",
            Self::AmbientSigh => "ambient_sigh",
            Self::AmbientNoiseFloor => "ambient_noise_floor",
            Self::CameraLuma => "camera_luma",
            Self::CameraMotion => "camera_motion",
            Self::CameraThirdPerson => "camera_third_person",
            Self::ScreenActivity => "screen_activity",
            Self::DesktopHidRate => "desktop_hid_rate",
            Self::PcAudioEnergy => "pc_audio_energy",
            Self::HrNorm => "hr_norm",
            Self::TtsSpeaking => "tts_speaking",
            Self::TtsClauseProgress => "tts_clause_progress",
            Self::UserPresence => "user_presence",
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Canonical 8 log-spaced MS-CfC time constants `tau_k` in seconds (0.2s to 8h).
pub const TAU_BANDS_SECS: [f32; NUM_BANDS] = [
    0.2, 1.0, 5.0, 30.0, 300.0, 1800.0, 7200.0, 28800.0,
];

/// Canonical 16 piecewise-constant hazard bin edges in seconds (0s to 4h).
pub const HAZARD_BIN_EDGES_SECS: [f32; HAZARD_EDGE_COUNT] = [
    0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0, 2400.0, 4800.0,
    9600.0, 14400.0,
];

/// Canonical 7 full-duplex expression policy actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[repr(usize)]
pub enum ExpressionAction {
    #[default]
    Continue = 0,
    Slow = 1,
    Pause = 2,
    Revise = 3,
    Stop = 4,
    Wait = 5,
    Replan = 6,
}

impl ExpressionAction {
    pub const ALL: [Self; NUM_POLICY_ACTIONS] = [
        Self::Continue,
        Self::Slow,
        Self::Pause,
        Self::Revise,
        Self::Stop,
        Self::Wait,
        Self::Replan,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Continue => "Continue",
            Self::Slow => "Slow",
            Self::Pause => "Pause",
            Self::Revise => "Revise",
            Self::Stop => "Stop",
            Self::Wait => "Wait",
            Self::Replan => "Replan",
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Continue),
            1 => Some(Self::Slow),
            2 => Some(Self::Pause),
            3 => Some(Self::Revise),
            4 => Some(Self::Stop),
            5 => Some(Self::Wait),
            6 => Some(Self::Replan),
            _ => None,
        }
    }
}

/// Standard 64-bit FNV-1a hash used for manifest identity and `.w4cm` / `.w4tl` checksums.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Declarative locked schema descriptor for Arch-8 `.w4cm` v1 artifacts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelManifest {
    pub channels: [String; NUM_CHANNELS],
    pub tau_bands_secs: [f32; NUM_BANDS],
    pub hazard_edges_secs: [f32; HAZARD_EDGE_COUNT],
    pub actions: [String; NUM_POLICY_ACTIONS],
    pub fnv64: u64,
}

impl ChannelManifest {
    pub fn locked_v1() -> Self {
        let channels = std::array::from_fn(|i| ChannelId::ALL[i].as_str().to_string());
        let actions = std::array::from_fn(|i| ExpressionAction::ALL[i].as_str().to_string());
        let fnv64 = Self::compute_fnv64(&channels, &TAU_BANDS_SECS, &HAZARD_BIN_EDGES_SECS, &actions);
        Self {
            channels,
            tau_bands_secs: TAU_BANDS_SECS,
            hazard_edges_secs: HAZARD_BIN_EDGES_SECS,
            actions,
            fnv64,
        }
    }

    pub fn canonical_descriptor(
        channels: &[String; NUM_CHANNELS],
        tau_bands: &[f32; NUM_BANDS],
        hazard_edges: &[f32; HAZARD_EDGE_COUNT],
        actions: &[String; NUM_POLICY_ACTIONS],
    ) -> String {
        let ch = channels.join(",");
        let tau = tau_bands
            .iter()
            .map(|v| format_canonical_f32(*v))
            .collect::<Vec<_>>()
            .join(",");
        let haz = hazard_edges
            .iter()
            .map(|v| format_canonical_f32(*v))
            .collect::<Vec<_>>()
            .join(",");
        let act = actions.join(",");
        format!("w4cm:v1|ch={ch}|tau={tau}|haz={haz}|act={act}")
    }

    pub fn compute_fnv64(
        channels: &[String; NUM_CHANNELS],
        tau_bands: &[f32; NUM_BANDS],
        hazard_edges: &[f32; HAZARD_EDGE_COUNT],
        actions: &[String; NUM_POLICY_ACTIONS],
    ) -> u64 {
        let desc = Self::canonical_descriptor(channels, tau_bands, hazard_edges, actions);
        fnv1a64(desc.as_bytes())
    }
}

fn format_canonical_f32(v: f32) -> String {
    if (v - v.round()).abs() < 1e-6 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locked_manifest_descriptor_is_deterministic_and_pure_ascii() {
        let m = ChannelManifest::locked_v1();
        let desc = ChannelManifest::canonical_descriptor(
            &m.channels,
            &m.tau_bands_secs,
            &m.hazard_edges_secs,
            &m.actions,
        );
        assert!(desc.is_ascii());
        assert!(desc.starts_with("w4cm:v1|ch=mic_vad,"));
        assert!(desc.contains("|tau=0.2,1,5,30,300,1800,7200,28800|"));
        assert!(desc.contains("|haz=0,0.5,1,2,4,8,15,30,60,120,300,600,1200,2400,4800,9600,14400|"));
        assert!(desc.ends_with("|act=Continue,Slow,Pause,Revise,Stop,Wait,Replan"));
        assert_eq!(m.fnv64, fnv1a64(desc.as_bytes()));
    }
}
