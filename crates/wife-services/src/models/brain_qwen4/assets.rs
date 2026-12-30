//! Native asset discovery, 3-family mask union loading, LoRA family hard-gating,
//! and atomic language-pair hot-switching.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::Instant;

use anyhow::{bail, Result};
use wife_i18n::Lang;
use wife_infer::qwen4_runner::Qwen4GpuRunner;
use wife_infer::w4m::{ActiveUnionPlan, TaskFamily, TaskId, TaskMaskTable, W4mFile};
use wife_mind::brain::{AuxRequest, TurnRequest};

use crate::models::catalog::BrainManifest;

use super::{Anchors, AuxPromptCache, PromptCache, WifeBrainKernel};

pub(super) fn hash_task_mask(plan: &ActiveUnionPlan, mask_key: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(&mut h, mask_key.as_bytes());
    let id = TaskId(mask_key.to_string());
    if let Some(bms) = plan.task_bitmasks.get(&id) {
        for row in bms {
            for &w in row {
                mix(&mut h, &w.to_le_bytes());
            }
        }
    }
    if let Some(temps) = plan.router_calibration.task_router_temp.get(&id) {
        mix(&mut h, b"rt");
        for &v in temps {
            mix(&mut h, &v.to_bits().to_le_bytes());
        }
    }
    if let Some(scales) = plan.router_calibration.task_routed_scale.get(&id) {
        mix(&mut h, b"rs");
        for &v in scales {
            mix(&mut h, &v.to_bits().to_le_bytes());
        }
    }
    h
}

pub(super) fn is_foreground_dialogue_task(task: &str) -> bool {
    TaskFamily::is_dialogue(task)
}

impl WifeBrainKernel {
    fn drain_foreground_turns(&self) {
        let mut st = self.calls.lock();
        for flag in &st.background {
            flag.store(true, Ordering::Release);
        }
        while st.foreground > 0 {
            self.foreground_idle.wait(&mut st);
        }
    }

    /// Resolve effective dialogue QSA L1 prefix pin token budget (`Auto` defaults to
    /// `system_end.min(limit).min(2048)` unless explicitly overridden).
    pub fn dialogue_l1_pin_tokens(&self, system_end: usize, limit: usize) -> usize {
        self.resolve_dialogue_l1_pin_tokens(system_end, limit)
    }

    /// Reset per-character KV/GDN/cache session state cleanly on character switch while
    /// preserving automatic QSA L1 prefix pinning (`QSA_PIN_AUTO_SENTINEL`, never `0`).
    pub fn reset_character_session(&self) -> Result<(), String> {
        self.drain_foreground_turns();
        let _lease = self.speech.lock();
        self.owner.fetch_add(1, Ordering::AcqRel);
        let mut living = self.brain.lock();
        if let Some(runner) = living.gpu_runner.as_mut() {
            runner.reset_state().map_err(|e| e.to_string())?;
            runner.retire_owner();
        }
        living.reset_character_state();
        let has_v2 = living
            .gpu_runner
            .as_ref()
            .is_some_and(Qwen4GpuRunner::has_cvec_v2);
        self.reset_cvec_v2_epoch_and_clear_pending(has_v2);
        self.qsa_pin_override.store(
            super::arch7_controls::QSA_PIN_AUTO_SENTINEL,
            Ordering::Release,
        );
        *self.anchors.lock() = Anchors::default();
        *self.prompt_cache.lock() = PromptCache::default();
        *self.aux_prompt_cache.lock() = AuxPromptCache::default();
        self.delivery.lock().take();
        *self.last_prefix_key.lock() = None;
        Ok(())
    }

    pub fn set_his_language(&self, his: Lang) -> Result<(), String> {
        let her = Lang::Ja;
        if *self.loaded_lang_pair.read() == (her, his) {
            return Ok(());
        }
        let t0 = Instant::now();
        // Wait for active foreground turns to drain before atomic state swap.
        self.drain_foreground_turns();

        let her_code = her.code();
        let his_code = his.code();
        let mask_dir = resolve_mask_dir(&self.manifest_dir, self.manifest.as_ref(), her_code);
        let _lease = self.speech.lock();
        let mut living = self.brain.lock();
        if *self.loaded_lang_pair.read() == (her, his) {
            return Ok(());
        }
        self.owner.fetch_add(1, Ordering::AcqRel);
        let file = self
            .w4m_path
            .as_ref()
            .map(W4mFile::open)
            .transpose()
            .map_err(|e| e.to_string())?;
        let header = file.as_ref().map(|f| &f.header);
        let new_plan = load_union_plan(mask_dir.as_deref(), her_code, his_code, header)
            .map_err(|e| e.to_string())?;
        if let Some(r) = living.gpu_runner.as_mut() {
            if let (Some(file), Some(m)) = (&file, &self.manifest) {
                let mut paths = Vec::new();
                for a in m.adapters_for_pair(her_code, his_code) {
                    paths.push(crate::models::catalog::resolve_relative_asset(
                        &self.manifest_dir,
                        &a.path,
                        "adapter.path",
                    )?);
                }
                let refs: Vec<_> = paths.iter().map(PathBuf::as_path).collect();
                r.switch_plan(file, &new_plan, &refs)
                    .map_err(|e| e.to_string())?;
            } else {
                r.switch_task_masks(&new_plan).map_err(|e| e.to_string())?;
                r.reset_state().map_err(|e| e.to_string())?;
                r.retire_owner();
            }
            if !new_plan.router_calibration.is_empty() && !r.has_router_calibration() {
                r.set_router_calibration(&new_plan.router_calibration)
                    .map_err(|e| e.to_string())?;
            }
        }
        let has_v2 = living
            .gpu_runner
            .as_ref()
            .is_some_and(Qwen4GpuRunner::has_cvec_v2);
        self.reset_cvec_v2_epoch_and_clear_pending(has_v2);
        self.qsa_pin_override.store(
            super::arch7_controls::QSA_PIN_AUTO_SENTINEL,
            Ordering::Release,
        );
        *self.anchors.lock() = Anchors::default();
        *self.prompt_cache.lock() = PromptCache::default();
        *self.aux_prompt_cache.lock() = AuxPromptCache::default();
        living.replace_plan(new_plan);
        self.delivery.lock().take();
        *self.last_prefix_key.lock() = None;
        *self.current_lang.write() = her;
        *self.his_lang.write() = his;
        *self.loaded_lang_pair.write() = (her, his);
        *self.last_lang_switch_ms.write() = Some(t0.elapsed().as_secs_f64() * 1000.0);
        Ok(())
    }

    pub(super) fn resolve_task_name<'a>(&self, task_id: &'a str, default_task: &'a str) -> String {
        if !task_id.trim().is_empty() {
            return task_id.trim().to_string();
        }
        if default_task == "speech" {
            return format!("speech_{}", self.current_lang.read().code());
        }
        default_task.to_string()
    }

    /// Strongly typed hard-gated LoRA slot activation:
    ///   - Completely forbids `binding == "all"`.
    ///   - `LoraFamily::Think`: allowed on ALL Family A tasks (`speech`/`vision`/`act`/`profile`/`reflect`/`episodic_bridge`),
    ///     HARD-BLOCKED from `Listen` and `Subtitle`.
    ///   - `LoraFamily::SpeechPersona`: ONLY dialogue tasks (`speech`/`speech_*`/`vision`/`vision_*`); NEVER attached to structured `Think`, `Listen`, or `Subtitle`.
    ///   - `Subtitle` family: HARD-ZEROES all non-`Subtitle` slots.
    ///   - `Listen` family: HARD-ZEROES all non-`ListenHis` slots.
    pub(super) fn lora_scales_for_task(&self, adapter: &str, task: &str) -> [f32; 4] {
        let mut scales = [0.0f32; 4];
        if adapter == "base" {
            return scales;
        }
        let task_fam = TaskFamily::from_task_name(task);
        if let Some(manifest) = &self.manifest {
            let her = self.current_language().code();
            let his = self.his_language().code();
            for (i, spec) in manifest.adapters_for_pair(her, his).iter().take(4).enumerate() {
                let Some(lora_fam) = spec.family_resolved() else {
                    continue; // Hard-block unknown or "all" bindings!
                };
                if !lora_fam.allows_task(task) {
                    continue;
                }
                // Extra explicit defense-in-depth per family
                match task_fam {
                    TaskFamily::Subtitle if lora_fam != wife_infer::w4m::LoraFamily::Subtitle => continue,
                    TaskFamily::Listen if lora_fam != wife_infer::w4m::LoraFamily::ListenHis => continue,
                    TaskFamily::Think
                        if !TaskFamily::is_dialogue(task)
                            && lora_fam == wife_infer::w4m::LoraFamily::SpeechPersona => continue,
                    _ => {}
                }
                scales[i] = 1.0;
            }
        }
        scales
    }

    pub(super) fn lora_scales(&self, req: &TurnRequest, task: &str) -> [f32; 4] {
        self.lora_scales_for_task(&req.adapter, task)
    }

    pub(super) fn lora_scales_aux(&self, req: &AuxRequest, task: &str) -> [f32; 4] {
        self.lora_scales_for_task(&req.adapter, task)
    }
}

/// Resolve any logical task name (`vision`, `vision_ja`, `calculator`, `speech_ja`, `subtitle`, etc.)
/// to the loaded mask key in `union_plan`.
pub(super) fn resolve_mask_key(plan: &ActiveUnionPlan, logical_task: &str, her_lang: &str, his_lang: &str) -> String {
    if plan.task_bitmasks.contains_key(&TaskId(logical_task.to_string())) {
        return logical_task.to_string();
    }
    if let Some(task) = logical_task.strip_suffix(&format!("_{her_lang}")) {
        if matches!(task, "vision" | "blind") && plan.task_bitmasks.contains_key(&TaskId(task.to_string())) {
            return task.to_string();
        }
    }
    let her_suffixed = format!("{logical_task}_{her_lang}");
    if plan.task_bitmasks.contains_key(&TaskId(her_suffixed.clone())) {
        return her_suffixed;
    }
    let fam_key = match TaskFamily::from_task_name(logical_task) {
        TaskFamily::Think => format!("think_{her_lang}_in_{his_lang}"),
        TaskFamily::Listen => format!("listen_his_{his_lang}"),
        TaskFamily::Subtitle => format!("subtitle_{her_lang}_to_{his_lang}"),
    };
    if plan.task_bitmasks.contains_key(&TaskId(fam_key.clone())) {
        return fam_key;
    }
    match TaskFamily::from_task_name(logical_task) {
        TaskFamily::Subtitle if plan.task_bitmasks.contains_key(&TaskId("subtitle".to_string())) => {
            return "subtitle".to_string();
        }
        TaskFamily::Listen if plan.task_bitmasks.contains_key(&TaskId("listen".to_string())) => {
            return "listen".to_string();
        }
        TaskFamily::Think
            if logical_task == "profile_single_pass"
                && plan.task_bitmasks.contains_key(&TaskId("profile".to_string())) =>
        {
            return "profile".to_string();
        }
        _ => {}
    }
    // An absent task must fail at lookup. Never silently activate the speech mask.
    logical_task.to_string()
}

/// Resolve the language-specific `.w4cv` control vector table for `her_lang`.
/// Prefers sibling `cvec_{her}.w4cv` beside `manifest.control_vectors_file`; otherwise falls back
/// to the manifest-declared path verbatim.
pub(super) fn resolve_cvec_path(
    manifest_dir: &Path,
    manifest: Option<&BrainManifest>,
    her_lang: &str,
) -> Option<PathBuf> {
    let rel = manifest?
        .control_vectors_file
        .as_ref()
        .map(|f| f.path.trim())
        .filter(|s| !s.is_empty())?;
    let base_path =
        crate::models::catalog::resolve_relative_asset(manifest_dir, rel, "control_vectors_file.path")
            .ok()?;
    let her = her_lang.trim().to_ascii_lowercase();
    if !her.is_empty() {
        if let Some(parent) = base_path.parent() {
            let localized = parent.join(format!("cvec_{her}.w4cv"));
            if localized.is_file() {
                return Some(localized);
            }
        }
    }
    Some(base_path)
}

/// Resolve the unified clean mask directory for `her_lang` (3-Tier ProMoE clean expert set).
pub(super) fn resolve_mask_dir(
    manifest_dir: &Path,
    manifest: Option<&BrainManifest>,
    her_lang: &str,
) -> Option<PathBuf> {
    let m = manifest?;
    let her = her_lang.trim().to_ascii_lowercase();
    let her_daily_name = format!("masks_{her}_daily");

    let base_mask_dir = (!m.mask_dir.trim().is_empty()).then(|| {
        crate::models::catalog::resolve_relative_asset(manifest_dir, &m.mask_dir, "mask_dir").ok()
    })?;
    base_mask_dir.as_deref().map(|md| {
        let unified_daily = md.join("daily");
        if unified_daily.is_dir() {
            return unified_daily;
        }
        let child = md.join(&her_daily_name);
        if child.is_dir() {
            return child;
        }
        md.to_path_buf()
    })
}

/// Load 41-layer mask union plan for `(her_lang, his_lang)` from `models/brains/<dir>/masks/*.mask.json`.
pub(super) fn load_union_plan(
    mask_dir: Option<&Path>,
    her_lang: &str,
    his_lang: &str,
    header: Option<&wife_infer::w4m::W4mHeader>,
) -> Result<ActiveUnionPlan> {
    let her = her_lang.trim().to_ascii_lowercase();
    let his = his_lang.trim().to_ascii_lowercase();
    let same_lang = her == his;
    let mut tables = Vec::new();
    let digest = header.map(|h| &h.header_blake3);
    if let Some(root) = mask_dir {
        let mut tasks = std::collections::HashSet::new();
        let think_fam_name = format!("think_{her}_in_{his}");
        let sub_fam_name = format!("subtitle_{her}_to_{his}");
        let expected_hash = digest.map(|d| d.iter().map(|v| format!("{v:02x}")).collect::<String>());

        let mut entries: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(root)? {
            let p = entry?.path();
            if p.is_file() && p.to_string_lossy().ends_with(".mask.json") {
                entries.push(p);
            }
        }
        entries.sort();

        for p in entries {
            let doc: wife_infer::w4m::TaskMaskFileJson = serde_json::from_slice(&std::fs::read(&p)?)?;
            let doc_lang = doc.language.trim().to_ascii_lowercase();
            let doc_fam = TaskFamily::from_task_name(&doc.task_id);

            let accept = match doc_fam {
                TaskFamily::Subtitle => !same_lang && (doc_lang.is_empty() || doc_lang == her),
                TaskFamily::Listen => {
                    doc_lang.is_empty()
                        || doc_lang == "shared"
                        || doc_lang == his
                        || doc_lang == her
                }
                TaskFamily::Think => doc_lang.is_empty() || doc_lang == her,
            };
            if !accept {
                continue;
            }
            if let Some(ref exp) = expected_hash {
                if !doc.base_model_blake3.eq_ignore_ascii_case(exp) {
                    bail!("mask/model mismatch for {}", doc.task_id);
                }
            }
            if !tasks.insert(doc.task_id.clone()) {
                bail!("duplicate task mask {}", doc.task_id);
            }
            let table = match header {
                Some(h) => TaskMaskTable::from_json_for_header(doc, h)?,
                None => TaskMaskTable::from_json(doc)?,
            };
            tables.push(table);
        }
        let has_think = tasks.contains(&think_fam_name) || tasks.contains(&format!("speech_{her}"));
        if !has_think {
            bail!("missing think/speech mask for her_lang={her} in_his={his}");
        }
        if same_lang && (tasks.contains("subtitle") || tasks.contains(&sub_fam_name)) {
            bail!("subtitle mask must not be loaded when her_lang == his_lang ({her})");
        }
    } else if digest.is_some() {
        bail!("missing native mask directory");
    }
    if tables.is_empty() {
        let mut names = vec![
            format!("think_{her}_in_{his}"),
            format!("listen_his_{his}"),
            format!("speech_{her}"),
            "vision".to_owned(),
            "blind".to_owned(),
            "listen".to_string(),
            "act".to_string(),
            "profile".to_string(),
            "reflect".to_string(),
            "episodic_bridge".to_string(),
            "calculator".to_string(),
        ];
        if !same_lang {
            names.push(format!("subtitle_{her}_to_{his}"));
            names.push("subtitle".to_string());
        }
        for name in names {
            tables.push(TaskMaskTable::full_identity(&her, &name));
        }
    }
    ActiveUnionPlan::build(&tables, None)
}

#[cfg(test)]
mod r7_flaw1_tests {
    use super::*;
    use crate::models::brain_qwen4::{BrainCore, Delivery, PrefixCacheKey, DAILY_SLOT_CTX};
    use wife_infer::types::{ContextLayer, EmotionStateLink, VramMode};

    fn make_kernel_for_his(his: Lang) -> WifeBrainKernel {
        let plan = load_union_plan(None, "ja", his.code(), None).unwrap();
        let core = BrainCore::new("ja", VramMode::Daily, plan, EmotionStateLink::new(7.5));
        let kernel = WifeBrainKernel::from_core(core, DAILY_SLOT_CTX, None, Vec::new());
        *kernel.his_lang.write() = his;
        *kernel.loaded_lang_pair.write() = (Lang::Ja, his);
        kernel
    }

    #[test]
    fn set_his_language_unchanged_is_noop_and_reset_preserves_qsa_auto_pin() {
        let kernel = make_kernel_for_his(Lang::Zh);
        {
            let mut core = kernel.brain.lock();
            core.append_context_segment(ContextLayer::L5Sensory, &[1, 2, 3, 4]);
        }
        *kernel.last_prefix_key.lock() = Some(PrefixCacheKey {
            logical_task: "speech_ja".into(),
            mask_key: "speech_ja".into(),
            tier: VramMode::Daily,
            mask_hash: 7,
            weight_digest: [0u8; 32],
            adapter: String::new(),
            lora_bits: [0; 4],
            cvec_bits: [0; 16],
        });
        *kernel.delivery.lock() = Some(Delivery {
            uniform: true,
            task: "speech_ja".into(),
            lora: [0.0; 4],
            cvec: [0.0; 16],
            prompt_len: 4,
        });
        let owner_before = kernel.owner.load(Ordering::Acquire);
        assert_eq!(kernel.dialogue_l1_pin_tokens(512, 1024), 512);

        // Unchanged language MUST be a strict no-op (zero KV/stream/cache wipe, QSA pin intact).
        kernel.set_his_language(Lang::Zh).unwrap();
        assert_eq!(kernel.owner.load(Ordering::Acquire), owner_before);
        assert_eq!(kernel.brain.lock().stream.exact_token_count(), 4);
        assert!(kernel.last_prefix_key.lock().is_some());
        assert!(kernel.delivery.lock().is_some());
        assert_eq!(kernel.dialogue_l1_pin_tokens(512, 1024), 512);

        // Character session reset clears stream/caches while keeping QSA_PIN_AUTO_SENTINEL (512, not 0).
        kernel.reset_character_session().unwrap();
        assert_eq!(kernel.owner.load(Ordering::Acquire), owner_before + 1);
        assert_eq!(kernel.brain.lock().stream.exact_token_count(), 0);
        assert!(kernel.last_prefix_key.lock().is_none());
        assert!(kernel.delivery.lock().is_none());
        assert_eq!(kernel.dialogue_l1_pin_tokens(512, 1024), 512);

        // Real language switch also preserves QSA_PIN_AUTO_SENTINEL (512, not 0).
        kernel.set_his_language(Lang::En).unwrap();
        assert_eq!(kernel.his_language(), Lang::En);
        assert_eq!(kernel.dialogue_l1_pin_tokens(512, 1024), 512);
    }
}
