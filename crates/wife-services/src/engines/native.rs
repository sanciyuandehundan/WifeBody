//! Host capabilities shared by native callers. CUDA types stay in brain_native.
use super::models_shelf::BrainManifest;
use super::traits::{ImageSemantic, TextCondenser};
use std::path::Path;
use std::sync::Arc;
use wife_i18n::Lang;
use wife_infer::qwen4_runner::RunnerVramTelemetry;
use wife_mind::brain::BrainClient;

pub trait NativeKernel: BrainClient + TextCondenser + ImageSemantic {
    fn set_his_language(&self, his: Lang);
    fn switch_language_pair(&self, her: Lang, his: Lang) -> Result<(), String>;
    fn count_messages_tokens(&self, messages: &[(String, String)]) -> usize;
    fn vram_telemetry(&self) -> Result<Option<RunnerVramTelemetry>, String>;
}

#[cfg(not(cpu_only))]
impl NativeKernel for super::brain_native::WifeBrainKernel {
    fn set_his_language(&self, his: Lang) {
        self.set_his_language(his);
    }

    fn switch_language_pair(&self, her: Lang, his: Lang) -> Result<(), String> {
        self.switch_language_pair(her, his)
    }

    fn count_messages_tokens(&self, messages: &[(String, String)]) -> usize {
        self.count_messages_tokens(messages)
    }

    fn vram_telemetry(&self) -> Result<Option<RunnerVramTelemetry>, String> {
        self.vram_telemetry()
    }
}

pub fn open(
    path: &Path,
    manifest: BrainManifest,
    language: Lang,
    game_mode: bool,
) -> anyhow::Result<Arc<dyn NativeKernel>> {
    #[cfg(cpu_only)]
    {
        let _ = (path, manifest, language, game_mode);
        anyhow::bail!("Native Qwen4 requires a CUDA build of wife-infer")
    }
    #[cfg(not(cpu_only))]
    Ok(Arc::new(super::brain_native::WifeBrainKernel::from_manifest(
        path, manifest, language, game_mode,
    )?))
}
