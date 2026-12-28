//! Compile-time embedded static assets for zero-install single-binary `Wife.exe`.
//!
//! Large weights remain external and are resolved via `AppHome` / `model_downloader`.

pub const APP_ICON_ICO: &[u8] = include_bytes!("../../../wife_icon.ico");
pub const APP_ICON_DARK_ICO: &[u8] = include_bytes!("../../../resources/icons/wife_icon_dark.ico");
pub const APP_ICON_LIGHT_ICO: &[u8] = include_bytes!("../../../resources/icons/wife_icon_light.ico");
pub const APP_ICON_DARK_PNG: &[u8] = include_bytes!("../../../resources/icons/wife_icon_dark.png");
pub const APP_ICON_LIGHT_PNG: &[u8] = include_bytes!("../../../resources/icons/wife_icon_light.png");
pub const DEFAULT_WIFE_PROFILE_JSON: &str =
    include_str!("../../../resources/characters/default_wife/character_profile.json");
pub const DEFAULT_WIFE_AVATAR_PNG: &[u8] =
    include_bytes!("../../../resources/characters/default_wife/avatar.png");
pub const INTUITION_ANCHORS_JSON: &str = include_str!("../../../resources/intuition_anchors.json");
pub const WHISPER_JA_STEERING_JSON: &str =
    include_str!("../../../resources/steering/whisper_ja.json");
pub const BACKCHANNELS_JSON: &str = include_str!("../../../resources/backchannels.json");
pub const E4B_LORA_1203_CONTRACT_JSON: &str =
    include_str!("../../../resources/e4b_lora_1203_contract.json");
pub const MODEL_CATALOG_JSON: &str =
    include_str!("../../../resources/model_catalog.json");
pub const SYSTEM_PROCESSES_JSON: &str =
    include_str!("../../../resources/system_processes.json");
pub const PROTOCOL_CONTRACT_JSON: &str =
    include_str!("../../../resources/protocol_contract.json");
pub const TTS_PRESETS_JSON: &str =
    include_str!("../../../resources/tts_presets.json");
