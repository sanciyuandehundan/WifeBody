//! Host capabilities shared by native callers. CUDA types stay in brain_qwen4.
use super::catalog::BrainManifest;
use super::traits::{ImageSemantic, TextCondenser};
use std::path::Path;
use std::sync::Arc;
use wife_i18n::Lang;
use wife_infer::qwen4_runner::{RunnerVramTelemetry, WhiteboxSpanContext, WhiteboxTraceConfig};
use wife_infer::w4m::RouterStatsAccumulator;
use wife_mind::brain::BrainClient;

pub trait NativeKernel: BrainClient + TextCondenser + ImageSemantic {
    fn his_language(&self) -> Lang;
    fn set_his_language(&self, his: Lang) -> Result<(), String>;
    fn reset_character_session(&self) -> Result<(), String>;
    fn count_messages_tokens(&self, messages: &[(String, String)]) -> usize;
    fn count_text_tokens(&self, _text: &str) -> Option<usize> {
        None
    }
    fn vram_telemetry(&self) -> Result<Option<RunnerVramTelemetry>, String>;
    fn set_router_stats_enabled(&self, _enabled: bool) {}
    fn reset_router_stats(&self) {}
    fn take_router_stats(&self) -> Option<RouterStatsAccumulator> {
        None
    }
    fn model_metadata(&self) -> Option<(String, usize, usize)> {
        None
    }
    fn set_whitebox_trace(&self, _cfg: Option<WhiteboxTraceConfig>) -> Result<(), String> {
        Ok(())
    }
    fn set_whitebox_span_context(&self, _ctx: WhiteboxSpanContext) {}
    fn flush_whitebox_trace(&self) -> Result<usize, String> {
        Ok(0)
    }
}

#[cfg(not(cpu_only))]
impl NativeKernel for super::brain_qwen4::WifeBrainKernel {
    fn his_language(&self) -> Lang {
        self.his_language()
    }

    fn set_his_language(&self, his: Lang) -> Result<(), String> {
        self.set_his_language(his)
    }

    fn reset_character_session(&self) -> Result<(), String> {
        self.reset_character_session()
    }

    fn count_messages_tokens(&self, messages: &[(String, String)]) -> usize {
        self.count_messages_tokens(messages)
    }

    fn count_text_tokens(&self, text: &str) -> Option<usize> {
        Some(self.count_text_tokens(text))
    }

    fn vram_telemetry(&self) -> Result<Option<RunnerVramTelemetry>, String> {
        self.vram_telemetry()
    }

    fn set_router_stats_enabled(&self, enabled: bool) {
        self.set_router_stats_enabled(enabled);
    }

    fn reset_router_stats(&self) {
        self.reset_router_stats();
    }

    fn take_router_stats(&self) -> Option<RouterStatsAccumulator> {
        self.take_router_stats()
    }

    fn model_metadata(&self) -> Option<(String, usize, usize)> {
        self.model_metadata()
    }

    fn set_whitebox_trace(&self, cfg: Option<WhiteboxTraceConfig>) -> Result<(), String> {
        self.set_whitebox_trace(cfg)
    }

    fn set_whitebox_span_context(&self, ctx: WhiteboxSpanContext) {
        self.set_whitebox_span_context(ctx);
    }

    fn flush_whitebox_trace(&self) -> Result<usize, String> {
        self.flush_whitebox_trace()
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
    Ok(Arc::new(super::brain_qwen4::WifeBrainKernel::from_manifest(
        path, manifest, language, game_mode,
    )?))
}

pub fn open_unmasked(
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
    Ok(Arc::new(
        super::brain_qwen4::WifeBrainKernel::from_manifest_unmasked(
            path, manifest, language, game_mode,
        )?,
    ))
}
