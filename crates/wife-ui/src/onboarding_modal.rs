//! First-Launch Initialization Modal, Portable Missing-Model Download Manager,
//! Blank-Canvas Character Creation (zero defaults/presets/stock avatars),
//! and 10-Step Multi-Condition Voiceprint Enrollment state machine.
//!
//! Pure-Rust headless state model serialized over typed JSON IPC to the WebView2 modal.

use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use wife_core::home::AppHome;
use wife_i18n::{his, UiKey};
use wife_services::models::downloader::{
    check_catalog_status, detect_hardware_recommendation, embedded_catalog, HardwareRecommendation,
    ModelCatalogEntry, RecommendedBrainTier, SlotStatus,
};
use wife_services::models::speaker_campplus::{VoiceprintCondition, VOICEPRINT_ENROLLMENT_PROMPTS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirstLaunchStep {
    Models,
    CreateCharacter,
    HerVoice,
    Voiceprint,
    Walkthrough,
}

impl FirstLaunchStep {
    pub const ALL: [Self; 5] = [
        Self::Models,
        Self::CreateCharacter,
        Self::HerVoice,
        Self::Voiceprint,
        Self::Walkthrough,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Models => "models",
            Self::CreateCharacter => "create",
            Self::HerVoice => "her_voice",
            Self::Voiceprint => "voiceprint",
            Self::Walkthrough => "walkthrough",
        }
    }

    pub fn from_str_code(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "create" | "2" => Self::CreateCharacter,
            "her_voice" | "voice" | "3" => Self::HerVoice,
            "voiceprint" | "4" => Self::Voiceprint,
            "walkthrough" | "5" => Self::Walkthrough,
            _ => Self::Models,
        }
    }

    pub fn label(self) -> String {
        let his = his();
        his.text(match self {
            Self::Models => UiKey::OnboardingStepModels,
            Self::CreateCharacter => UiKey::OnboardingStepCreate,
            Self::HerVoice => UiKey::OnboardingStepHerVoice,
            Self::Voiceprint => UiKey::OnboardingStepVoiceprint,
            Self::Walkthrough => UiKey::OnboardingStepWalkthrough,
        })
        .into_string()
    }

    pub fn next(self) -> Option<Self> {
        match self {
            Self::Models => Some(Self::CreateCharacter),
            Self::CreateCharacter => Some(Self::HerVoice),
            Self::HerVoice => Some(Self::Voiceprint),
            Self::Voiceprint => Some(Self::Walkthrough),
            Self::Walkthrough => None,
        }
    }

    pub fn prev(self) -> Option<Self> {
        match self {
            Self::Models => None,
            Self::CreateCharacter => Some(Self::Models),
            Self::HerVoice => Some(Self::CreateCharacter),
            Self::Voiceprint => Some(Self::HerVoice),
            Self::Walkthrough => Some(Self::Voiceprint),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotDownloadState {
    Ready,
    Missing,
    Downloading {
        downloaded_bytes: u64,
        total_bytes: u64,
        speed_bps: u64,
    },
    Paused {
        downloaded_bytes: u64,
        total_bytes: u64,
    },
    Error(String),
}

#[derive(Debug, Clone)]
pub struct ModelSlotUiItem {
    pub slot_id: String,
    pub entry_id: String,
    pub expected_bytes: u64,
    pub missing_files: usize,
    pub state: SlotDownloadState,
    pub cancel_flag: Arc<AtomicBool>,
}

impl ModelSlotUiItem {
    fn slot_ui_keys(slot_id: &str) -> Option<(UiKey, UiKey)> {
        Some(match slot_id {
            "brain_primary" => (UiKey::OnboardingSlotNameBrain, UiKey::OnboardingSlotDescBrain),
            "asr_vad" => (UiKey::OnboardingSlotNameVad, UiKey::OnboardingSlotDescVad),
            "asr_streaming" => (UiKey::OnboardingSlotNameAsr, UiKey::OnboardingSlotDescAsr),
            "asr_high_accuracy" => (UiKey::OnboardingSlotNameAsrAlt, UiKey::OnboardingSlotDescAsrAlt),
            "asr_turn" => (UiKey::OnboardingSlotNameTurn, UiKey::OnboardingSlotDescTurn),
            "asr_turn_semantic" => (
                UiKey::OnboardingSlotNameTurnSemantic,
                UiKey::OnboardingSlotDescTurnSemantic,
            ),
            "asr_speaker" => (UiKey::OnboardingSlotNameSpeaker, UiKey::OnboardingSlotDescSpeaker),
            "asr_audio_tagging" => (UiKey::OnboardingSlotNameAmbient, UiKey::OnboardingSlotDescAmbient),
            "asr_ser" => (UiKey::OnboardingSlotNameSer, UiKey::OnboardingSlotDescSer),
            "embedding" => (UiKey::OnboardingSlotNameMemory, UiKey::OnboardingSlotDescMemory),
            "embedding_projector" => (
                UiKey::OnboardingSlotNameMemoryVisual,
                UiKey::OnboardingSlotDescMemoryVisual,
            ),
            "tts_engine" => (UiKey::OnboardingSlotNameTts, UiKey::OnboardingSlotDescTts),
            "ocr" => (UiKey::OnboardingSlotNameOcr, UiKey::OnboardingSlotDescOcr),
            "vision_semantic" => (UiKey::OnboardingSlotNameVision, UiKey::OnboardingSlotDescVision),
            "foley_pack" => (UiKey::OnboardingSlotNameFoley, UiKey::OnboardingSlotDescFoley),
            _ => return None,
        })
    }

    pub fn friendly_name(&self) -> String {
        match Self::slot_ui_keys(&self.slot_id) {
            Some((name_key, _)) => his().text(name_key).into_string(),
            None => self.slot_id.clone(),
        }
    }

    pub fn friendly_desc(&self) -> String {
        match Self::slot_ui_keys(&self.slot_id) {
            Some((_, desc_key)) => his().text(desc_key).into_string(),
            None => self.entry_id.clone(),
        }
    }

    pub fn progress_fraction(&self) -> f32 {
        match &self.state {
            SlotDownloadState::Ready => 1.0,
            SlotDownloadState::Downloading {
                downloaded_bytes,
                total_bytes,
                ..
            }
            | SlotDownloadState::Paused {
                downloaded_bytes,
                total_bytes,
            } => {
                let denom = (*total_bytes).max(self.expected_bytes);
                if denom == 0 {
                    0.0
                } else {
                    (*downloaded_bytes as f32 / denom as f32).clamp(0.0, 1.0)
                }
            }
            SlotDownloadState::Missing | SlotDownloadState::Error(_) => 0.0,
        }
    }

    pub fn to_json(&self) -> Value {
        self.to_json_with_recommended(false)
    }

    pub fn to_json_with_recommended(&self, recommended: bool) -> Value {
        let (status, downloaded_bytes, total_bytes, speed_bps, error) = match &self.state {
            SlotDownloadState::Ready => ("ready", self.expected_bytes, self.expected_bytes, 0, None),
            SlotDownloadState::Missing => ("missing", 0, self.expected_bytes, 0, None),
            SlotDownloadState::Downloading {
                downloaded_bytes,
                total_bytes,
                speed_bps,
            } => (
                "downloading",
                *downloaded_bytes,
                (*total_bytes).max(self.expected_bytes),
                *speed_bps,
                None,
            ),
            SlotDownloadState::Paused {
                downloaded_bytes,
                total_bytes,
            } => (
                "paused",
                *downloaded_bytes,
                (*total_bytes).max(self.expected_bytes),
                0,
                None,
            ),
            SlotDownloadState::Error(msg) => ("error", 0, self.expected_bytes, 0, Some(msg.as_str())),
        };
        let pct = (self.progress_fraction() * 100.0).round() as u32;
        json!({
            "slot_id": self.slot_id,
            "entry_id": self.entry_id,
            "name": self.friendly_name(),
            "desc": self.friendly_desc(),
            "size_label": format_bytes(self.expected_bytes),
            "expected_bytes": self.expected_bytes,
            "downloaded_bytes": downloaded_bytes,
            "total_bytes": total_bytes,
            "speed_bps": speed_bps,
            "status": status,
            "pct": pct,
            "error": error,
            "recommended": recommended,
        })
    }
}

/// Terminal outcome reported when a model slot download finishes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadOutcome {
    Ready,
    Paused,
    Failed(String),
}

/// Live model catalog readiness and download progress manager.
#[derive(Debug, Clone, Default)]
pub struct ModelCatalogUiState {
    pub slots: Vec<ModelSlotUiItem>,
    pub checked_once: bool,
    pub hardware_recommendation: Option<HardwareRecommendation>,
}

impl ModelCatalogUiState {
    /// Refreshes model slot availability using `wife_services::model_downloader::check_catalog_status`.
    pub fn refresh(&mut self, home: &AppHome) {
        self.hardware_recommendation = Some(detect_hardware_recommendation());
        let Ok(statuses) = check_catalog_status(home) else {
            return;
        };
        let prev_map: std::collections::HashMap<String, (SlotDownloadState, Arc<AtomicBool>)> =
            self.slots
                .iter()
                .map(|s| (s.slot_id.clone(), (s.state.clone(), Arc::clone(&s.cancel_flag))))
                .collect();

        self.slots = statuses
            .into_iter()
            .map(|(slot, id, st)| {
                let (expected_bytes, missing_files, base_state) = match st {
                    SlotStatus::Ready(_) => (0, 0, SlotDownloadState::Ready),
                    SlotStatus::Missing {
                        expected_bytes,
                        missing_files,
                    } => (expected_bytes, missing_files, SlotDownloadState::Missing),
                };
                let (state, cancel_flag) = match prev_map.get(&slot.0) {
                    Some((prev_st @ SlotDownloadState::Downloading { .. }, flag))
                        if !matches!(base_state, SlotDownloadState::Ready) =>
                    {
                        (prev_st.clone(), Arc::clone(flag))
                    }
                    Some((prev_st @ SlotDownloadState::Paused { .. }, flag))
                        if !matches!(base_state, SlotDownloadState::Ready) =>
                    {
                        (prev_st.clone(), Arc::clone(flag))
                    }
                    Some((_, flag)) => (base_state, Arc::clone(flag)),
                    None => (base_state, Arc::new(AtomicBool::new(false))),
                };
                ModelSlotUiItem {
                    slot_id: slot.0,
                    entry_id: id,
                    expected_bytes,
                    missing_files,
                    state,
                    cancel_flag,
                }
            })
            .collect();
        self.checked_once = true;
    }

    pub fn ready_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| matches!(s.state, SlotDownloadState::Ready))
            .count()
    }

    pub fn missing_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| !matches!(s.state, SlotDownloadState::Ready))
            .count()
    }

    pub fn has_missing_models(&self) -> bool {
        self.missing_count() > 0
    }

    pub fn mark_downloading(&mut self, slot_id: &str) -> Option<Arc<AtomicBool>> {
        let item = self.slots.iter_mut().find(|s| s.slot_id == slot_id)?;
        let cancel = Arc::new(AtomicBool::new(false));
        item.cancel_flag = Arc::clone(&cancel);
        let prev_dl = match item.state {
            SlotDownloadState::Paused { downloaded_bytes, .. } => downloaded_bytes,
            _ => 0,
        };
        item.state = SlotDownloadState::Downloading {
            downloaded_bytes: prev_dl,
            total_bytes: item.expected_bytes,
            speed_bps: 0,
        };
        Some(cancel)
    }

    pub fn pause_slot(&mut self, slot_id: &str) {
        if let Some(item) = self.slots.iter_mut().find(|s| s.slot_id == slot_id) {
            item.cancel_flag.store(true, Ordering::SeqCst);
            if let SlotDownloadState::Downloading {
                downloaded_bytes,
                total_bytes,
                ..
            } = item.state
            {
                item.state = SlotDownloadState::Paused {
                    downloaded_bytes,
                    total_bytes,
                };
            }
        }
    }

    pub fn apply_progress(
        &mut self,
        slot_id: &str,
        downloaded_bytes: u64,
        total_bytes: u64,
        speed_bps: u64,
    ) {
        if let Some(item) = self.slots.iter_mut().find(|s| s.slot_id == slot_id) {
            if item.cancel_flag.load(Ordering::Relaxed) {
                item.state = SlotDownloadState::Paused {
                    downloaded_bytes,
                    total_bytes: total_bytes.max(item.expected_bytes),
                };
            } else {
                item.state = SlotDownloadState::Downloading {
                    downloaded_bytes,
                    total_bytes: total_bytes.max(item.expected_bytes),
                    speed_bps,
                };
            }
        }
    }

    pub fn apply_finished(&mut self, slot_id: &str, outcome: DownloadOutcome) {
        if let Some(item) = self.slots.iter_mut().find(|s| s.slot_id == slot_id) {
            match outcome {
                DownloadOutcome::Ready => {
                    item.state = SlotDownloadState::Ready;
                }
                DownloadOutcome::Paused => {
                    if let SlotDownloadState::Downloading {
                        downloaded_bytes,
                        total_bytes,
                        ..
                    } = item.state
                    {
                        item.state = SlotDownloadState::Paused {
                            downloaded_bytes,
                            total_bytes,
                        };
                    }
                }
                DownloadOutcome::Failed(error) => {
                    item.state = SlotDownloadState::Error(error);
                }
            }
        }
    }

    pub fn find_catalog_entry(slot_id: &str) -> Option<ModelCatalogEntry> {
        embedded_catalog()
            .ok()?
            .entries
            .into_iter()
            .find(|e| e.slot.0 == slot_id)
    }

    pub fn hardware_recommendation_json(rec: &HardwareRecommendation) -> Value {
        let vram_gb = format!("{:.1}", rec.dgpu_vram_mib as f64 / 1024.0);
        let ram_gb = format!("{:.0}", (rec.system_ram_mib as f64 / 1024.0).round());
        let summary = match rec.tier {
            RecommendedBrainTier::FullDesktop => his()
                .fmt_onboarding_hw_rec_full(&ram_gb, &vram_gb)
                .into_string(),
            RecommendedBrainTier::BalancedHybrid => his()
                .fmt_onboarding_hw_rec_balanced(&ram_gb, &vram_gb)
                .into_string(),
            RecommendedBrainTier::CompactOffload => his()
                .fmt_onboarding_hw_rec_compact(&ram_gb, &vram_gb)
                .into_string(),
            RecommendedBrainTier::Unsupported => his()
                .fmt_onboarding_hw_rec_unsupported(&ram_gb, &vram_gb)
                .into_string(),
        };
        json!({
            "dgpu_vram_mib": rec.dgpu_vram_mib,
            "system_ram_mib": rec.system_ram_mib,
            "dgpu_vram_gb": vram_gb,
            "system_ram_gb": ram_gb,
            "tier": rec.tier.as_str(),
            "recommended_slot_id": rec.recommended_slot_id,
            "recommended_vram_mode": rec.recommended_vram_mode,
            "meets_minimum": rec.meets_minimum,
            "summary": summary,
        })
    }

    pub fn to_json(&self) -> Value {
        let rec = self.hardware_recommendation.as_ref();
        json!({
            "checked_once": self.checked_once,
            "ready_count": self.ready_count(),
            "missing_count": self.missing_count(),
            "total": self.slots.len(),
            "has_missing": self.has_missing_models(),
            "hardware_recommendation": rec.map(Self::hardware_recommendation_json),
            "slots": self.slots.iter().map(|s| {
                let is_rec = rec.is_some_and(|r| r.meets_minimum && r.recommended_slot_id == s.slot_id);
                s.to_json_with_recommended(is_rec)
            }).collect::<Vec<_>>(),
        })
    }
}

/// Blank-canvas character creation draft (ZERO default presets, ZERO pre-filled copy, user-upload-only avatar).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlankCanvasCharacterDraft {
    pub name: String,
    pub address: String,
    pub primary_language: String,
    pub personality: String,
    pub scenario: String,
    pub avatar_path: String,
    pub created: bool,
}

impl BlankCanvasCharacterDraft {
    pub fn blank() -> Self {
        Self {
            name: String::new(),
            address: String::new(),
            primary_language: String::new(),
            personality: String::new(),
            scenario: String::new(),
            avatar_path: String::new(),
            created: false,
        }
    }
}

/// Status of each individual prompt in the 10-step multi-condition voiceprint enrollment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceprintSlotState {
    Pending,
    Recording,
    Recorded,
    Skipped,
}

impl VoiceprintSlotState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Recording => "recording",
            Self::Recorded => "recorded",
            Self::Skipped => "skipped",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceprintPromptSpec {
    pub index: usize,
    pub condition: VoiceprintCondition,
    pub hint_key: UiKey,
    pub prompt_key: UiKey,
}

/// 10 diverse, warm everyday prompts spanning 5 acoustic/prosodic conditions.
pub const VOICEPRINT_PROMPT_SPECS: [VoiceprintPromptSpec; VOICEPRINT_ENROLLMENT_PROMPTS] = [
    VoiceprintPromptSpec {
        index: 0,
        condition: VoiceprintCondition::NormalDaily,
        hint_key: UiKey::OnboardingVpHint1,
        prompt_key: UiKey::OnboardingVpPrompt1,
    },
    VoiceprintPromptSpec {
        index: 1,
        condition: VoiceprintCondition::NormalDaily,
        hint_key: UiKey::OnboardingVpHint2,
        prompt_key: UiKey::OnboardingVpPrompt2,
    },
    VoiceprintPromptSpec {
        index: 2,
        condition: VoiceprintCondition::LateNightWhisper,
        hint_key: UiKey::OnboardingVpHint3,
        prompt_key: UiKey::OnboardingVpPrompt3,
    },
    VoiceprintPromptSpec {
        index: 3,
        condition: VoiceprintCondition::LateNightWhisper,
        hint_key: UiKey::OnboardingVpHint4,
        prompt_key: UiKey::OnboardingVpPrompt4,
    },
    VoiceprintPromptSpec {
        index: 4,
        condition: VoiceprintCondition::ShortQuick,
        hint_key: UiKey::OnboardingVpHint5,
        prompt_key: UiKey::OnboardingVpPrompt5,
    },
    VoiceprintPromptSpec {
        index: 5,
        condition: VoiceprintCondition::ShortQuick,
        hint_key: UiKey::OnboardingVpHint6,
        prompt_key: UiKey::OnboardingVpPrompt6,
    },
    VoiceprintPromptSpec {
        index: 6,
        condition: VoiceprintCondition::LivelyLoud,
        hint_key: UiKey::OnboardingVpHint7,
        prompt_key: UiKey::OnboardingVpPrompt7,
    },
    VoiceprintPromptSpec {
        index: 7,
        condition: VoiceprintCondition::LivelyLoud,
        hint_key: UiKey::OnboardingVpHint8,
        prompt_key: UiKey::OnboardingVpPrompt8,
    },
    VoiceprintPromptSpec {
        index: 8,
        condition: VoiceprintCondition::WarmCloseTired,
        hint_key: UiKey::OnboardingVpHint9,
        prompt_key: UiKey::OnboardingVpPrompt9,
    },
    VoiceprintPromptSpec {
        index: 9,
        condition: VoiceprintCondition::WarmCloseTired,
        hint_key: UiKey::OnboardingVpHint10,
        prompt_key: UiKey::OnboardingVpPrompt10,
    },
];

/// State machine for the 10-step multi-condition voiceprint enrollment wizard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiConditionVoiceprintState {
    pub current_index: usize,
    pub slots: [VoiceprintSlotState; VOICEPRINT_ENROLLMENT_PROMPTS],
}

impl Default for MultiConditionVoiceprintState {
    fn default() -> Self {
        Self {
            current_index: 0,
            slots: [VoiceprintSlotState::Pending; VOICEPRINT_ENROLLMENT_PROMPTS],
        }
    }
}

impl MultiConditionVoiceprintState {
    pub fn total(&self) -> usize {
        VOICEPRINT_ENROLLMENT_PROMPTS
    }

    pub fn recorded_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|&&s| s == VoiceprintSlotState::Recorded)
            .count()
    }

    pub fn current_spec(&self) -> VoiceprintPromptSpec {
        VOICEPRINT_PROMPT_SPECS[self.current_index.min(VOICEPRINT_ENROLLMENT_PROMPTS - 1)]
    }

    pub fn start_recording_current(&mut self) -> VoiceprintPromptSpec {
        let idx = self.current_index.min(VOICEPRINT_ENROLLMENT_PROMPTS - 1);
        for s in &mut self.slots {
            if *s == VoiceprintSlotState::Recording {
                *s = VoiceprintSlotState::Pending;
            }
        }
        self.slots[idx] = VoiceprintSlotState::Recording;
        VOICEPRINT_PROMPT_SPECS[idx]
    }

    pub fn mark_slot_recorded(&mut self, slot_index: usize) {
        if slot_index < VOICEPRINT_ENROLLMENT_PROMPTS {
            self.slots[slot_index] = VoiceprintSlotState::Recorded;
            if slot_index == self.current_index
                && self.current_index + 1 < VOICEPRINT_ENROLLMENT_PROMPTS
            {
                self.current_index += 1;
            }
        }
    }

    pub fn skip_current(&mut self) {
        let idx = self.current_index.min(VOICEPRINT_ENROLLMENT_PROMPTS - 1);
        if self.slots[idx] != VoiceprintSlotState::Recorded {
            self.slots[idx] = VoiceprintSlotState::Skipped;
        }
        if self.current_index + 1 < VOICEPRINT_ENROLLMENT_PROMPTS {
            self.current_index += 1;
        }
    }

    pub fn prev(&mut self) {
        self.current_index = self.current_index.saturating_sub(1);
    }

    pub fn next(&mut self) {
        if self.current_index + 1 < VOICEPRINT_ENROLLMENT_PROMPTS {
            self.current_index += 1;
        }
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn to_json(&self) -> Value {
        let his = his();
        let prompts: Vec<Value> = VOICEPRINT_PROMPT_SPECS
            .iter()
            .enumerate()
            .map(|(i, spec)| {
                json!({
                    "index": i,
                    "condition": spec.condition.code(),
                    "hint": his.text(spec.hint_key).as_str(),
                    "prompt": his.text(spec.prompt_key).as_str(),
                    "state": self.slots[i].as_str(),
                })
            })
            .collect();
        json!({
            "current_index": self.current_index,
            "total": self.total(),
            "recorded_count": self.recorded_count(),
            "prompts": prompts,
        })
    }
}

/// Complete state of the First-Launch Initialization & Missing-Model Download Modal.
#[derive(Debug, Clone)]
pub struct FirstLaunchModalState {
    pub open: bool,
    pub step: FirstLaunchStep,
    pub auto_opened_for_missing_models: bool,
    pub draft: BlankCanvasCharacterDraft,
    pub vp: MultiConditionVoiceprintState,
}

impl Default for FirstLaunchModalState {
    fn default() -> Self {
        Self {
            open: false,
            step: FirstLaunchStep::Models,
            auto_opened_for_missing_models: false,
            draft: BlankCanvasCharacterDraft::blank(),
            vp: MultiConditionVoiceprintState::default(),
        }
    }
}

impl FirstLaunchModalState {
    pub fn open_at(&mut self, step: FirstLaunchStep) {
        self.open = true;
        self.step = step;
        if step == FirstLaunchStep::CreateCharacter {
            self.draft = BlankCanvasCharacterDraft::blank();
        }
    }
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes == 0 {
        return String::new();
    }
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.0} MB", b / MB)
    } else {
        format!("{:.0} KB", (b / 1024.0).max(1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_condition_voiceprint_state_supports_10_prompts_skip_and_rerecord() {
        let mut vp = MultiConditionVoiceprintState::default();
        assert_eq!(vp.total(), 10);
        assert_eq!(vp.recorded_count(), 0);
        assert_eq!(vp.current_spec().condition, VoiceprintCondition::NormalDaily);

        let s0 = vp.start_recording_current();
        assert_eq!(s0.index, 0);
        assert_eq!(vp.slots[0], VoiceprintSlotState::Recording);
        vp.mark_slot_recorded(0);
        assert_eq!(vp.slots[0], VoiceprintSlotState::Recorded);
        assert_eq!(vp.current_index, 1);

        vp.skip_current();
        assert_eq!(vp.slots[1], VoiceprintSlotState::Skipped);
        assert_eq!(vp.current_index, 2);
        assert_eq!(
            vp.current_spec().condition,
            VoiceprintCondition::LateNightWhisper
        );

        vp.current_index = 0;
        let rerec = vp.start_recording_current();
        assert_eq!(rerec.index, 0);
        vp.mark_slot_recorded(0);
        assert_eq!(vp.recorded_count(), 1);

        let mut seen = std::collections::HashSet::new();
        for spec in VOICEPRINT_PROMPT_SPECS {
            seen.insert(spec.condition);
        }
        assert_eq!(seen.len(), 5);
    }

    #[test]
    fn first_launch_steps_include_her_voice_after_create_character() {
        assert_eq!(
            FirstLaunchStep::ALL,
            [
                FirstLaunchStep::Models,
                FirstLaunchStep::CreateCharacter,
                FirstLaunchStep::HerVoice,
                FirstLaunchStep::Voiceprint,
                FirstLaunchStep::Walkthrough,
            ]
        );
        assert_eq!(FirstLaunchStep::CreateCharacter.next(), Some(FirstLaunchStep::HerVoice));
        assert_eq!(FirstLaunchStep::HerVoice.prev(), Some(FirstLaunchStep::CreateCharacter));
        assert_eq!(FirstLaunchStep::HerVoice.next(), Some(FirstLaunchStep::Voiceprint));
        assert_eq!(FirstLaunchStep::Voiceprint.prev(), Some(FirstLaunchStep::HerVoice));
        assert_eq!(FirstLaunchStep::HerVoice.as_str(), "her_voice");
        assert_eq!(FirstLaunchStep::from_str_code("her_voice"), FirstLaunchStep::HerVoice);
        assert_eq!(FirstLaunchStep::from_str_code("3"), FirstLaunchStep::HerVoice);
        assert_eq!(FirstLaunchStep::from_str_code("4"), FirstLaunchStep::Voiceprint);
        assert_eq!(FirstLaunchStep::from_str_code("5"), FirstLaunchStep::Walkthrough);
        assert!(!FirstLaunchStep::HerVoice.label().is_empty());
    }

    #[test]
    fn blank_canvas_draft_has_zero_prefilled_copy_or_stock_avatar() {
        let draft = BlankCanvasCharacterDraft::blank();
        assert!(draft.name.is_empty());
        assert!(draft.address.is_empty());
        assert!(draft.primary_language.is_empty());
        assert!(draft.personality.is_empty());
        assert!(draft.scenario.is_empty());
        assert!(draft.avatar_path.is_empty());
        assert!(!draft.created);
    }

    #[test]
    fn empty_folder_detects_missing_models_via_catalog_status() {
        let ws = wife_core::TestWorkspace::new("onboarding_empty");
        let tmp = ws.path();
        let home = AppHome::from_root(&tmp);
        home.bootstrap().unwrap();

        let mut catalog = ModelCatalogUiState::default();
        catalog.refresh(&home);
        assert!(catalog.checked_once);
        assert!(catalog.has_missing_models());
        assert_eq!(catalog.ready_count(), 0);
        assert!(catalog.missing_count() >= 10);
        let mut seen_keys = std::collections::HashSet::new();
        for entry in wife_services::models::downloader::embedded_catalog()
            .expect("embedded catalog")
            .entries
            .iter()
        {
            let pair = ModelSlotUiItem::slot_ui_keys(&entry.slot.0)
                .unwrap_or_else(|| panic!("catalog slot {} must have explicit UI metadata", entry.slot.0));
            assert!(
                seen_keys.insert(pair),
                "catalog slot {} reuses duplicate onboarding UI key pair {:?}",
                entry.slot.0,
                pair
            );
        }
        let unknown = ModelSlotUiItem {
            slot_id: "future_experimental_slot".into(),
            entry_id: "future-v1".into(),
            expected_bytes: 0,
            missing_files: 1,
            state: SlotDownloadState::Missing,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        };
        assert_eq!(unknown.friendly_name(), "future_experimental_slot");
        assert_eq!(unknown.friendly_desc(), "future-v1");

        let brain_ui = catalog
            .slots
            .iter()
            .find(|s| s.slot_id == "brain_primary")
            .expect("brain_primary slot");
        assert!(brain_ui.expected_bytes > 35_000_000_000);
        assert_eq!(brain_ui.to_json()["size_label"].as_str(), Some("37.8 GB"));
        assert_eq!(brain_ui.to_json()["status"].as_str(), Some("missing"));

        let foley_ui = catalog
            .slots
            .iter()
            .find(|s| s.slot_id == "foley_pack")
            .expect("foley_pack slot");
        assert!(foley_ui.expected_bytes > 3_000_000);
        assert!(!foley_ui.to_json()["size_label"].as_str().unwrap_or("").is_empty());
        assert_eq!(foley_ui.to_json()["status"].as_str(), Some("missing"));
    }

    #[test]
    fn repo_root_reports_bundled_foley_pack_ready() {
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let home = AppHome::from_root(repo_root);
        let mut catalog = ModelCatalogUiState::default();
        catalog.refresh(&home);
        let foley_ui = catalog
            .slots
            .iter()
            .find(|s| s.slot_id == "foley_pack")
            .expect("foley_pack slot");
        assert_eq!(foley_ui.state, SlotDownloadState::Ready);
    }
}
