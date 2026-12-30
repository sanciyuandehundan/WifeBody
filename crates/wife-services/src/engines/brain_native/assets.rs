//! Native asset discovery, 3-family mask union loading, LoRA family hard-gating,
//! and atomic language-pair hot-switching.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::time::Instant;

use anyhow::{bail, Result};
use wife_i18n::Lang;
use wife_infer::qwen4_runner::Qwen4GpuRunner;
use wife_infer::w4m::{ActiveUnionPlan, TaskFamily, TaskId, TaskMaskTable, W4mFile};
use wife_mind::brain::TurnRequest;

use crate::engines::models_shelf::BrainManifest;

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
    if let Some(rows) = plan.task_router_bias.get(&id) {
        for row in rows.iter() {
            for value in row {
                mix(&mut h, &value.to_le_bytes());
            }
        }
    }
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
    pub fn set_his_language(&self, his: Lang) {
        let her = *self.current_lang.read();
        if let Err(e) = self.switch_language_pair(her, his) {
            tracing::warn!(%e, ?his, "set_his_language plan rebuild failed");
            // Never silently leave stale loaded_lang_pair pretending the new his_lang is active!
        }
    }

    pub fn switch_language_pair(&self, her: Lang, his: Lang) -> Result<(), String> {
        if her != Lang::Ja {
            return Err(format!(
                "non-Japanese companion her_lang is retired; expected ja, got {}",
                her.code()
            ));
        }
        let t0 = Instant::now();
        // Wait for active foreground turns to drain before atomic state swap.
        let mut st = self.calls.lock();
        for flag in &st.background {
            flag.store(true, Ordering::Release);
        }
        while st.foreground > 0 {
            self.foreground_idle.wait(&mut st);
        }
        drop(st);

        let her_code = her.code();
        let his_code = his.code();
        let (mask_dir, game_mask_dir) =
            resolve_daily_and_game_mask_dirs(&self.manifest_dir, self.manifest.as_ref(), her_code);
        let _lease = self.speech.lock();
        self.owner.fetch_add(1, Ordering::AcqRel);
        let mut living = self.brain.lock();
        if *self.loaded_lang_pair.read() == (her, his) {
            // A character change within a language pair keeps both resident mask
            // tables intact, including whichever tier is currently on the GPU.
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
            self.qsa_pin_override.store(0, Ordering::Release);
            *self.anchors.lock() = Anchors::default();
            *self.prompt_cache.lock() = PromptCache::default();
            *self.aux_prompt_cache.lock() = AuxPromptCache::default();
            self.delivery.lock().take();
            *self.last_prefix_key.lock() = None;
            *self.last_lang_switch_ms.write() = Some(t0.elapsed().as_secs_f64() * 1000.0);
            return Ok(());
        }
        let file = self
            .w4m_path
            .as_ref()
            .map(W4mFile::open)
            .transpose()
            .map_err(|e| e.to_string())?;
        let header = file.as_ref().map(|f| &f.header);
        let new_plan = load_union_plan(
            mask_dir.as_deref(),
            her_code,
            his_code,
            header,
        )
        .map_err(|e| e.to_string())?;
        let new_game_plan = game_mask_dir
            .as_deref()
            .map(|gd| load_union_plan(Some(gd), her_code, his_code, header))
            .transpose()
            .map_err(|e| e.to_string())?;
        let cvec_path = resolve_cvec_path(&self.manifest_dir, self.manifest.as_ref(), her_code);
        if let Some(r) = living.gpu_runner.as_mut() {
            if let (Some(file), Some(m)) = (&file, &self.manifest) {
                let paths: Vec<_> = m
                    .adapters_for_pair(her_code, his_code)
                    .into_iter()
                    .map(|a| self.manifest_dir.join(a.path.trim()))
                    .collect();
                let refs: Vec<_> = paths.iter().map(PathBuf::as_path).collect();
                r.switch_language_assets(file, &new_plan, new_game_plan.as_ref(), &refs, cvec_path.as_deref())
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
        self.qsa_pin_override.store(0, Ordering::Release);
        *self.anchors.lock() = Anchors::default();
        *self.prompt_cache.lock() = PromptCache::default();
        *self.aux_prompt_cache.lock() = AuxPromptCache::default();
        living.switch_language(her_code, new_plan);
        living.install_game_plan(new_game_plan);
        self.delivery.lock().take();
        *self.last_prefix_key.lock() = None;
        *self.current_lang.write() = her;
        *self.his_lang.write() = his;
        *self.loaded_lang_pair.write() = (her, his);
        *self.last_lang_switch_ms.write() = Some(t0.elapsed().as_secs_f64() * 1000.0);
        Ok(())
    }

    pub(super) fn resolve_task_name<'a>(&self, req: &'a TurnRequest, default_task: &'a str) -> String {
        if !req.task_id.trim().is_empty() {
            return req.task_id.trim().to_string();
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
}

/// Resolve any logical task name (`vision`, `vision_ja`, `calculator`, `speech_ja`, `subtitle`, etc.)
/// to the loaded mask key in `union_plan` - supporting both 3-family masks
/// (`think_{her}_in_{his}`, `listen_his_{his}`, `subtitle_{her}_to_{his}`) and legacy 9-task dirs.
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
    let base_path = manifest_dir.join(rel);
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

/// Resolve the unified clean mask directory for `her_lang`.
///
/// Game Mode is unified onto the 3-Tier ProMoE clean expert set (VRAM Tier 0 + Pinned-RAM Tier 1),
/// retiring legacy crippled 2-tier `game_mask` directories.
///   - Supports `masks/daily/`, `masks/masks_{her}_daily/`, cross-language sibling
///     `masks_{her}_daily/`, or direct `masks/`.
///   - Never auto-discovers legacy `masks_*_game/` directories.
///   - If a legacy manifest still sets `game_mask_dir`, logs a warning and returns `None` for
///     the second tuple element so 3-Tier ProMoE is never downgraded.
pub(super) fn resolve_daily_and_game_mask_dirs(
    manifest_dir: &Path,
    manifest: Option<&BrainManifest>,
    her_lang: &str,
) -> (Option<PathBuf>, Option<PathBuf>) {
    let Some(m) = manifest else {
        return (None, None);
    };
    let her = her_lang.trim().to_ascii_lowercase();
    let her_daily_name = format!("masks_{her}_daily");

    let base_mask_dir = (!m.mask_dir.trim().is_empty()).then(|| manifest_dir.join(m.mask_dir.trim()));
    let daily_dir = base_mask_dir.as_deref().map(|md| {
        let unified_daily = md.join("daily");
        if unified_daily.is_dir() {
            return unified_daily;
        }
        let child = md.join(&her_daily_name);
        if child.is_dir() {
            return child;
        }
        let is_lang_daily_dir = md
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|name| name.starts_with("masks_") && name.ends_with("_daily"));
        if is_lang_daily_dir {
            if let Some(parent) = md.parent() {
                let sibling = parent.join(&her_daily_name);
                if sibling.is_dir() {
                    return sibling;
                }
            }
        }
        md.to_path_buf()
    });

    if let Some(explicit) = m
        .game_mask_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        tracing::warn!(
            legacy_game_mask_dir = explicit,
            "ignoring retired legacy game_mask_dir; Game Mode uses unified 3-Tier ProMoE clean masks"
        );
    }

    (daily_dir, None)
}

/// Load 41-layer mask union plan for `(her_lang, his_lang)`:
///   - Primary: 3-family masks (`think_{her}_in_{his}`, `listen_his_{his}`, and
///     `subtitle_{her}_to_{his}` ONLY when `her_lang != his_lang`).
///   - Compatible: legacy `masks_{her}/` directories (`speech_{her}`, `vision_{her}`, etc.),
///     NEVER hardcoding `lang == "zh" && task == "subtitle"`.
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
        let sub = root.join(&her);
        let dir = if sub.is_dir() { sub.as_path() } else { root };
        let think_fam_name = format!("think_{her}_in_{his}");
        let listen_fam_name = format!("listen_his_{his}");
        let sub_fam_name = format!("subtitle_{her}_to_{his}");
        let expected_hash = digest.map(|d| d.iter().map(|v| format!("{v:02x}")).collect::<String>());

        let mut entries: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let p = entry?.path();
            if p.is_file() && p.to_string_lossy().ends_with(".mask.json") {
                entries.push(p);
            }
        }
        // Also pick up shared listen masks from parent `root` if `dir` is a per-her subdir
        if dir != root {
            let shared_listen = root.join(format!("{listen_fam_name}.mask.json"));
            if shared_listen.is_file() {
                entries.push(shared_listen);
            } else {
                let generic_listen = root.join("listen.mask.json");
                if generic_listen.is_file() {
                    entries.push(generic_listen);
                }
            }
        }
        entries.sort();

        for p in entries {
            let doc: wife_infer::w4m::TaskMaskFileJson = serde_json::from_slice(&std::fs::read(&p)?)?;
            let is_family_file = doc.task_id == think_fam_name
                || doc.task_id == listen_fam_name
                || doc.task_id == sub_fam_name;
            let doc_lang = doc.language.trim().to_ascii_lowercase();
            let doc_fam = TaskFamily::from_task_name(&doc.task_id);

            let accept = if is_family_file {
                match doc_fam {
                    TaskFamily::Subtitle => !same_lang && (doc_lang.is_empty() || doc_lang == her),
                    TaskFamily::Listen => {
                        doc_lang.is_empty()
                            || doc_lang == "shared"
                            || doc_lang == his
                            || doc_lang == her
                    }
                    TaskFamily::Think => doc_lang.is_empty() || doc_lang == her,
                }
            } else {
                // Legacy task mask file filtering by family & `(her, his)`
                match doc_fam {
                    TaskFamily::Subtitle => {
                        if same_lang {
                            false // Never load subtitle when her_lang == his_lang!
                        } else {
                            doc_lang.is_empty() || doc_lang == her
                        }
                    }
                    TaskFamily::Listen => {
                        doc_lang.is_empty()
                            || doc_lang == "shared"
                            || doc_lang == his
                            || doc_lang == her
                    }
                    TaskFamily::Think => doc_lang.is_empty() || doc_lang == her,
                }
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
