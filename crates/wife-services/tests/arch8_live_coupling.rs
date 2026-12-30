//! Env-gated live Qwen4-35B `.w4m` Arch-7/8 coupling smoke test.
//!
//! Zero hardcoded local paths: provide `WIFE_TEST_W4M` (or `WIFE_W4M_PATH`) and optional
//! `WIFE_TEST_PLE` / `WIFE_TEST_MASKS_DIR` / `WIFE_TEST_CVEC` / `WIFE_TEST_W4MEM_A` /
//! `WIFE_TEST_W4MEM_B` to run the ignored GPU integration test:
//!   `cargo test --release -p wife-services --test arch8_live_coupling -- --ignored --nocapture`

use std::collections::BTreeMap;
#[cfg(not(cpu_only))]
use std::collections::HashMap;
#[cfg(not(cpu_only))]
use std::path::{Path, PathBuf};

use wife_infer::arch7_seka::{
    parse_memory_inception_bytes, serialize_memory_inception_bytes, MemoryAnchorMode,
    MemoryInceptionBank, MemoryInceptionLayer, MEM_INCEPTION_MAX_BYTES,
};
#[cfg(not(cpu_only))]
use wife_infer::arch7_seka::{
    default_axis_gcad_config, load_memory_inception_binary, load_w4cv_v2, parse_w4cv_v2_bytes,
    serialize_w4cv_v2_bytes, GdnDeltaSConfig, W4CvV2Bundle, W4CvV2Header, ANTI_ASSISTANT_AXIS,
    DEFAULT_GCAD_MAX_ANGLE_RAD, JA_LOCK_AXIS, STEERING_MODE_ANGULAR_GCAD,
    W4CV_FLAG_ANGULAR_ROTATION, W4CV_FLAG_GCAD_CROPPING, W4CV_FLAG_HAS_ANTI_ASSISTANT,
    W4CV_FLAG_HAS_AXIS_META, W4CV_FLAG_HAS_JA_LOCK, W4CV_V2_CONTAINER_VERSION,
    W4CV_V2_SCHEMA_VERSION,
};
#[cfg(not(cpu_only))]
use wife_infer::qwen4_runner::Qwen4GpuRunner;
#[cfg(not(cpu_only))]
use wife_infer::types::{EmotionStateLink, VramMode};
use wife_infer::w4m::WeightCodec;
#[cfg(not(cpu_only))]
use wife_infer::w4m::{
    ActiveUnionPlan, TaskMaskTable, W4mFile, ARCH_ID_QWEN4_35B_A3B, DEFAULT_TOTAL_L1_CAP,
    W4CV_MAGIC,
};
#[cfg(not(cpu_only))]
use wife_infer::Qwen4Tokenizer;
#[cfg(not(cpu_only))]
use wife_mind::brain::BrainClient;
#[cfg(not(cpu_only))]
use wife_mind::steering::CANONICAL_EMOTIONS_16;
#[cfg(not(cpu_only))]
use wife_services::models::brain_qwen4::{BrainCore, WifeBrainKernel, DAILY_SLOT_CTX};

#[cfg(not(cpu_only))]
const ONE_GIB_BYTES: usize = 1024 * 1024 * 1024;
const QWEN4_QSA_LAYERS: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];

#[cfg(not(cpu_only))]
fn resolve_env_path(primary: &str, fallback: Option<&str>) -> Option<PathBuf> {
    if let Some(v) = std::env::var_os(primary).filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(v));
    }
    fallback
        .and_then(|k| std::env::var_os(k).filter(|s| !s.is_empty()))
        .map(PathBuf::from)
}

/// Deterministic `< 2 MiB` contrasting `.w4mem` Memory Inception bank (`sign = +1.0` vs `-1.0`).
fn build_contrasting_memory_bank(
    base_digest: [u8; 32],
    num_kv_heads: usize,
    head_dim: usize,
    num_slots: usize,
    polarity: f32,
) -> MemoryInceptionBank {
    let mut layers = BTreeMap::new();
    let count = num_kv_heads * num_slots * head_dim;
    for &l_idx in &QWEN4_QSA_LAYERS {
        let mut k_pre = Vec::with_capacity(count);
        let mut v_slots = Vec::with_capacity(count);
        for i in 0..count {
            let phase = (i as f32 * 0.037 + l_idx as f32 * 0.29).sin();
            let k_val = phase * 0.75;
            let v_val = polarity * ((i as f32 * 0.051 + l_idx as f32 * 0.17).cos()) * 1.25;
            k_pre.push(k_val);
            v_slots.push(v_val);
        }
        layers.insert(
            l_idx,
            MemoryInceptionLayer {
                layer_idx: l_idx,
                num_kv_heads,
                num_slots,
                head_dim,
                k_pre_rope: k_pre,
                v_slots,
                attn_scale: 1.0,
            },
        );
    }
    MemoryInceptionBank {
        num_slots,
        num_kv_heads,
        head_dim,
        anchor_mode: MemoryAnchorMode::VirtualPrefix,
        dtype_code: WeightCodec::Fp16,
        base_model_blake3: base_digest,
        layers,
    }
}

/// Deterministic 18-axis angular `.w4cv v2` bundle (16 emotions + `ja_lock` + `anti_assistant_axis`).
#[cfg(not(cpu_only))]
fn build_synthetic_cvec_v2_bundle(
    base_digest: [u8; 32],
    hidden_size: usize,
    layer_start: u32,
    layer_end_inclusive: u32,
) -> W4CvV2Bundle {
    let mut axis_names: Vec<String> = CANONICAL_EMOTIONS_16
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    axis_names.push(JA_LOCK_AXIS.to_string());
    axis_names.push(ANTI_ASSISTANT_AXIS.to_string());

    let num_layers = (layer_end_inclusive - layer_start + 1) as usize;
    let num_channels = axis_names.len();
    let mut vectors = Vec::with_capacity(num_layers * num_channels * hidden_size);
    for l in 0..num_layers {
        for c in 0..num_channels {
            let mut row = vec![0.0f32; hidden_size];
            let mut sq = 0.0f32;
            for (j, dst) in row.iter_mut().enumerate() {
                let v = ((j as f32 + 1.0) * 0.013 + (c as f32 + 1.0) * 0.37 + l as f32 * 0.11)
                    .sin();
                *dst = v;
                sq += v * v;
            }
            let inv = 1.0 / sq.sqrt().max(1e-6);
            for v in &mut row {
                *v *= inv;
            }
            vectors.extend_from_slice(&row);
        }
    }
    let mut axis_configs = BTreeMap::new();
    for name in &axis_names {
        axis_configs.insert(
            name.clone(),
            default_axis_gcad_config(name, DEFAULT_GCAD_MAX_ANGLE_RAD),
        );
    }
    let header = W4CvV2Header {
        magic: W4CV_MAGIC,
        format_version: W4CV_V2_CONTAINER_VERSION,
        arch_id: ARCH_ID_QWEN4_35B_A3B,
        flags: W4CV_FLAG_ANGULAR_ROTATION
            | W4CV_FLAG_GCAD_CROPPING
            | W4CV_FLAG_HAS_JA_LOCK
            | W4CV_FLAG_HAS_ANTI_ASSISTANT
            | W4CV_FLAG_HAS_AXIS_META,
        layer_start,
        layer_end_inclusive,
        num_layers: num_layers as u32,
        num_channels: num_channels as u32,
        hidden_size: hidden_size as u32,
        dtype: WeightCodec::Fp16 as u16,
        _pad0: 0,
        default_total_l1_cap: DEFAULT_TOTAL_L1_CAP,
        base_model_blake3: base_digest,
        names_offset: 0,
        names_bytes: 0,
        data_offset: 0,
        data_bytes: 0,
        total_file_bytes: 0,
        cvec_schema_version: W4CV_V2_SCHEMA_VERSION,
        steering_mode: STEERING_MODE_ANGULAR_GCAD,
        meta_bytes: 0,
        max_angle_rad: DEFAULT_GCAD_MAX_ANGLE_RAD,
    };
    let raw = serialize_w4cv_v2_bytes(&W4CvV2Bundle {
        header,
        axis_names,
        vectors,
        axis_configs,
    })
    .expect("serialize synthetic .w4cv v2");
    parse_w4cv_v2_bytes(&raw).expect("roundtrip synthetic .w4cv v2")
}

/// Exact Jensen-Shannon Divergence in nats between two raw logit vectors (numerically stable).
fn logits_jsd_nats(logits_a: &[f32], logits_b: &[f32]) -> f64 {
    assert_eq!(logits_a.len(), logits_b.len());
    assert!(!logits_a.is_empty());
    let softmax = |xs: &[f32]| -> Vec<f64> {
        let max_v = xs
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut exps = Vec::with_capacity(xs.len());
        let mut sum = 0.0f64;
        for &v in xs {
            let e = if v.is_finite() {
                ((v as f64) - max_v).exp()
            } else {
                0.0
            };
            exps.push(e);
            sum += e;
        }
        let inv = 1.0 / sum.max(1e-30);
        for e in &mut exps {
            *e *= inv;
        }
        exps
    };
    let pa = softmax(logits_a);
    let pb = softmax(logits_b);
    let mut jsd = 0.0f64;
    for (&a, &b) in pa.iter().zip(pb.iter()) {
        let m = 0.5 * (a + b);
        if a > 1e-30 && m > 1e-30 {
            jsd += 0.5 * a * (a / m).ln();
        }
        if b > 1e-30 && m > 1e-30 {
            jsd += 0.5 * b * (b / m).ln();
        }
    }
    jsd.max(0.0)
}

#[cfg(not(cpu_only))]
fn top1_token(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx)
}

#[cfg(not(cpu_only))]
fn load_plan_from_optional_dir(dir: Option<&Path>) -> ActiveUnionPlan {
    if let Some(d) = dir.filter(|p| p.is_dir()) {
        if let Ok(rd) = std::fs::read_dir(d) {
            let mut tables = Vec::new();
            for entry in rd.flatten() {
                let p = entry.path();
                if p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".mask.json"))
                {
                    if let Ok(t) = TaskMaskTable::load(&p) {
                        tables.push(t);
                    }
                }
            }
            if !tables.is_empty() {
                if let Ok(plan) = ActiveUnionPlan::build(&tables, None) {
                    return plan;
                }
            }
        }
    }
    ActiveUnionPlan::build(&[TaskMaskTable::full_identity("ja", "speech_ja")], None)
        .expect("fallback identity union plan")
}

#[test]
fn contrasting_memory_inception_banks_and_jsd_helper_roundtrip_under_2mib() {
    let bank_a = build_contrasting_memory_bank([0u8; 32], 2, 256, 4, 1.0);
    let bank_b = build_contrasting_memory_bank([0u8; 32], 2, 256, 4, -1.0);
    let bytes_a = serialize_memory_inception_bytes(&bank_a).unwrap();
    let bytes_b = serialize_memory_inception_bytes(&bank_b).unwrap();
    assert!(bytes_a.len() < MEM_INCEPTION_MAX_BYTES);
    assert!(bytes_b.len() < MEM_INCEPTION_MAX_BYTES);
    let dec_a = parse_memory_inception_bytes(&bytes_a).unwrap();
    let dec_b = parse_memory_inception_bytes(&bytes_b).unwrap();
    assert_eq!(dec_a.layers.len(), QWEN4_QSA_LAYERS.len());
    assert_eq!(dec_b.layers.len(), QWEN4_QSA_LAYERS.len());

    let same_jsd = logits_jsd_nats(&[1.0, 2.0, -0.5, 0.2], &[1.0, 2.0, -0.5, 0.2]);
    assert!(same_jsd < 1e-12);
    let diff_jsd = logits_jsd_nats(&[4.0, 0.0, 0.0, 0.0], &[0.0, 4.0, 0.0, 0.0]);
    assert!(diff_jsd > 0.3);
}

#[cfg(not(cpu_only))]
#[test]
#[ignore = "requires live Qwen4-35B .w4m + CUDA GPU (set WIFE_TEST_W4M or WIFE_W4M_PATH)"]
fn arch8_live_qwen4_memory_inception_and_cvec_v2_coupling() {
    let _guard = wife_infer::cuda_ffi::GPU_TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Some(w4m_path) = resolve_env_path("WIFE_TEST_W4M", Some("WIFE_W4M_PATH")) else {
        eprintln!("[skip] WIFE_TEST_W4M / WIFE_W4M_PATH not set");
        return;
    };
    if !w4m_path.is_file() {
        eprintln!("[skip] .w4m file not found: {}", w4m_path.display());
        return;
    }
    let ple_path = resolve_env_path("WIFE_TEST_PLE", Some("WIFE_PLE_PATH"));
    let masks_dir = resolve_env_path("WIFE_TEST_MASKS_DIR", Some("WIFE_MASKS_DIR"));
    let cvec_path = resolve_env_path("WIFE_TEST_CVEC", Some("WIFE_CVEC_PATH"));
    let w4mem_a_path = resolve_env_path("WIFE_TEST_W4MEM_A", None);
    let w4mem_b_path = resolve_env_path("WIFE_TEST_W4MEM_B", None);

    let w4m = W4mFile::open(&w4m_path).expect("open .w4m");
    let base_digest = w4m.header.header_blake3;
    let hidden_size = w4m.header.hidden_size as usize;
    let tokenizer = Qwen4Tokenizer::load(&w4m.config_json).expect("load tokenizer");
    let plan = load_plan_from_optional_dir(masks_dir.as_deref());
    let task_name = plan
        .task_bitmasks
        .keys()
        .next()
        .map(|id| id.0.clone())
        .unwrap_or_else(|| "speech_ja".to_string());

    let load_opts = wife_infer::qwen4_runner::Qwen4LoadOptions {
        ple_companion_path: ple_path.as_deref().filter(|p| p.is_file()),
        cvec_path: None,
        lora_paths: &[],
        max_seq_len: 4096,
        initial_game: false,
        with_vision: false,
    };
    let runner = Qwen4GpuRunner::load_opened_w4m(w4m, &plan, &load_opts)
        .expect("load Qwen4GpuRunner");

    let emotions = EmotionStateLink::new(DEFAULT_TOTAL_L1_CAP);
    let mut core = BrainCore::new("ja", VramMode::Daily, plan, emotions);
    core.set_tokenizer(tokenizer.clone());
    core.attach_gpu_runner(runner);
    let kernel = WifeBrainKernel::from_core(core, DAILY_SLOT_CTX, None, Vec::new());

    // Install unified .w4cv v2 bundle and GDN DeltaS surprise tracking via BrainClient pass-through.
    let cvec_bundle = match cvec_path.as_deref().filter(|p| p.is_file()) {
        Some(p) => load_w4cv_v2(p).expect("load .w4cv v2 from env"),
        None => build_synthetic_cvec_v2_bundle(base_digest, hidden_size, 12, 28),
    };
    kernel
        .set_cvec_v2_bundle(Some(&cvec_bundle))
        .expect("install .w4cv v2 bundle");
    let mut gdn_cfg = GdnDeltaSConfig::default();
    gdn_cfg.enabled = true;
    kernel
        .set_gdn_deltas_config(Some(gdn_cfg))
        .expect("enable GDN DeltaS surprise prior");

    let bank_a = match w4mem_a_path.as_deref().filter(|p| p.is_file()) {
        Some(p) => load_memory_inception_binary(p).expect("load World A .w4mem"),
        None => build_contrasting_memory_bank(base_digest, 2, 256, 4, 1.0),
    };
    let bank_b = match w4mem_b_path.as_deref().filter(|p| p.is_file()) {
        Some(p) => load_memory_inception_binary(p).expect("load World B .w4mem"),
        None => build_contrasting_memory_bank(base_digest, 2, 256, 4, -1.0),
    };

    // Exact same zero-RAG prompt tokens for both contrasting worlds.
    let prompt_tokens = tokenizer.encode("What is the secret passphrase we agreed on yesterday?");
    assert!(!prompt_tokens.is_empty());

    // World A forward pass.
    kernel
        .set_memory_inception_bank(Some(&bank_a))
        .expect("install World A .w4mem");
    let mut axes_a = HashMap::new();
    axes_a.insert(JA_LOCK_AXIS.to_string(), 0.35);
    axes_a.insert(ANTI_ASSISTANT_AXIS.to_string(), 0.25);
    if kernel.has_cvec_v2_bundle() {
        kernel
            .set_cvec_v2_axis_weights(&axes_a)
            .expect("set World A .w4cv v2 axes");
    }
    let logits_a = {
        let lb = kernel.core();
        let mut g = lb.lock();
        let r = g.gpu_runner.as_mut().expect("gpu runner");
        r.reset_state().expect("reset state A");
        r.prefill_tokens(&prompt_tokens, &task_name, true, &[0.25; 16], &[0.0; 4])
            .expect("prefill World A")
    };
    let drift_a = BrainClient::last_gdn_surprise_drift(&kernel);
    assert!(
        drift_a.is_finite() && (0.0..=1.0).contains(&drift_a),
        "invalid GDN surprise drift A: {drift_a}"
    );

    // World B forward pass on the exact same zero-RAG prompt.
    kernel
        .set_memory_inception_bank(Some(&bank_b))
        .expect("install World B .w4mem");
    let mut axes_b = HashMap::new();
    axes_b.insert(JA_LOCK_AXIS.to_string(), -0.35);
    axes_b.insert(ANTI_ASSISTANT_AXIS.to_string(), -0.25);
    if kernel.has_cvec_v2_bundle() {
        kernel
            .set_cvec_v2_axis_weights(&axes_b)
            .expect("set World B .w4cv v2 axes");
    }
    let (logits_b, vram) = {
        let lb = kernel.core();
        let mut g = lb.lock();
        let r = g.gpu_runner.as_mut().expect("gpu runner");
        r.reset_state().expect("reset state B");
        let logits = r
            .prefill_tokens(&prompt_tokens, &task_name, true, &[-0.25; 16], &[0.0; 4])
            .expect("prefill World B");
        let vram = r.vram_telemetry().expect("vram telemetry");
        (logits, vram)
    };

    let jsd = logits_jsd_nats(&logits_a, &logits_b);
    let tok_a = top1_token(&logits_a);
    let tok_b = top1_token(&logits_b);
    println!(
        "[arch8 live coupling] jsd_nats={jsd:.6} top1_a={tok_a} top1_b={tok_b} drift_a={drift_a:.4} cuda_free_mib={:.1} cuda_total_mib={:.1}",
        vram.cuda_free_bytes as f64 / (1024.0 * 1024.0),
        vram.cuda_total_bytes as f64 / (1024.0 * 1024.0),
    );
    assert!(
        jsd > 1e-4,
        "expected non-zero logit JSD shift between World A and World B, got {jsd:.6e}"
    );
    assert!(
        vram.cuda_free_bytes >= ONE_GIB_BYTES,
        "Daily VRAM headroom violated: free={} B < 1 GiB",
        vram.cuda_free_bytes
    );
}
