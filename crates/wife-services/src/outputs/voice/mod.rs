//! Layer 2b (`outputs/voice`): Spatial binaural voice, foley, vocal presets, cue manifests,
//! in-process TTS engine lifecycle (`TtsManager`), sleep ambience DSP, companionship audio beds
//! (`SleepAmbienceRunner`, `ClingingBreathPlayer`, `SustainedActionBed`, `SilenceKeeper`),
//! and streaming barge-in voice output pipeline.
//! Strictly Layer 2b: ZERO cross-output imports, ZERO imports of `mind_loop/` or `bootstrap`.

pub mod binaural_physics;
pub mod companionship_beds;
pub mod cue_manifest;
pub mod foley;
pub mod sleep_ambience_dsp;
pub mod spatial_presence;
pub mod tts_manager;
pub mod vocal_presets;
pub mod voice_ingest;
pub mod voice_out;

pub use companionship_beds::{
    is_clinging_breath_pose, ClingingBreathContext, ClingingBreathPlayer, PendingBodySfx,
    SilenceKeeper, SleepAmbienceRunner, SustainedActionBed, CLINGING_BREATH_SR,
};
pub use foley::FoleyAssetPool;
pub use sleep_ambience_dsp::SleepAmbience;
pub use tts_manager::{TtsManager, TtsManagerConfig};
