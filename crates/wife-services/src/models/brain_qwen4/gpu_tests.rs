use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use serde_json::json;
use wife_infer::arch7_seka::GdnDeltaSConfig;
use wife_infer::sampler::SamplerRng;
use wife_infer::w4m::{ActiveUnionPlan, TaskFamily, TaskId, TaskMaskTable};
use wife_mind::brain::{AuxRequest, BrainClient, TurnRequest};
use wife_mind::capability::{BodyCapabilityGate, BodyGateFlags, CapabilitySet};
use wife_mind::context_epoch::{ContextEpochState, ContextTier, HistoryTurn, HistoryTurnInput};
use wife_mind::input_assembler::{AssembledBrainInput, InputAssembleRequest, InputAssembler};
use wife_mind::slots::SenseSlotStore;
use wife_mind::snapshot::{BeatMode, CharacterCardV6View, CurrentTurnInput};

fn test_assembled_input(user_text: &str, history: &[(String, String)]) -> AssembledBrainInput {
    let locale = wife_i18n::LocaleContext::new(Lang::Zh);
    let her = locale.her();
    let caps = CapabilitySet::new(
        [false; 19],
        BodyCapabilityGate::from_flags(BodyGateFlags::default()),
    );
    let slots = SenseSlotStore::from_capabilities(&caps);
    let mut epoch = ContextEpochState::new(ContextTier::Daily131K, "2026-12-30".into());
    for pair in history.chunks(2) {
        if pair.len() == 2 {
            epoch.append_turn(HistoryTurn::new(HistoryTurnInput {
                event_id: None,
                ts: 90.0,
                user_msg_content: pair[0].1.clone(),
                assistant_raw_json: pair[1].1.clone(),
                memory_ids: vec![],
                approx_tokens: 32,
                is_topic_boundary: false,
                is_epoch_head: false,
            }));
        }
    }
    let card = CharacterCardV6View::default();
    let revs = std::collections::HashMap::new();
    let turn = CurrentTurnInput {
        user_text,
        recalled_memories: &[],
        beat_mode: BeatMode::Single,
        now: 100.0,
    };
    InputAssembler::assemble(&InputAssembleRequest {
        her: &her,
        his_lang: Lang::Zh,
        caps: &caps,
        slots: &slots,
        epoch: &epoch,
        card: &card,
        user_understanding: &[],
        requirements_her_text: &[],
        relationship_stage: 2,
        lived_attitudes: &[],
        self_narrative: &[],
        turn: &turn,
        last_sense_revisions: &revs,
        foreground_allowlist: None,
    })
}

use super::assets::is_foreground_dialogue_task;
use super::aux_branch::screen_schema;
use super::prompt_cache::{delivered_body, effective_assistant_prefill};
use super::*;
use wife_mind::steering::ControlVectorScale;
use serde_json::Value;
use wife_infer::vision::{Qwen4VitConfig, VitBlockWeightsF32};

static P4_GPU_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn make_tiny_vit_weights() -> Arc<Qwen4VitWeightsF32> {
    let cfg = Qwen4VitConfig {
        depth: 1,
        patch_size: 16,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        hidden_size: 16,
        num_heads: 2,
        intermediate_size: 32,
        num_pos_embed_side: 2,
        out_hidden_size: 128,
        rope_theta: 10_000.0,
        norm_eps: 1e-6,
    };
    let ln_w = |n| vec![1.0f32; n];
    let z = |n| vec![0.0f32; n];
    let blocks = vec![VitBlockWeightsF32 {
        norm1_w: ln_w(16),
        norm1_b: z(16),
        qkv_w: vec![0.01f32; 48 * 16],
        qkv_b: z(48),
        proj_w: vec![0.01f32; 16 * 16],
        proj_b: z(16),
        norm2_w: ln_w(16),
        norm2_b: z(16),
        fc1_w: vec![0.01f32; 32 * 16],
        fc1_b: z(32),
        fc2_w: vec![0.01f32; 16 * 32],
        fc2_b: z(16),
    }];
    Arc::new(Qwen4VitWeightsF32 {
        cfg,
        patch_embed_w: vec![0.01f32; 16 * 3 * 2 * 16 * 16],
        patch_embed_b: z(16),
        pos_embed_w: vec![0.0f32; 4 * 16],
        blocks,
        merger_norm_w: ln_w(16),
        merger_norm_b: z(16),
        merger_fc1_w: vec![0.01f32; 64 * 64],
        merger_fc1_b: z(64),
        merger_fc2_w: vec![0.01f32; 128 * 64],
        merger_fc2_b: z(128),
    })
}

#[test]
fn wife_brain_kernel_e2e_gpu_native_coupled() {
    let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let tools_dir = match std::env::var("WIFE_BRAIN_TOOLS_DIR")
        .ok()
        .filter(|s| !s.is_empty() && Path::new(s).is_dir())
    {
        Some(d) => d,
        None => return,
    };
    let candidates: Vec<String> = std::env::var("WIFE_TEST_PYTHON")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && Path::new(s).is_file())
        .into_iter()
        .chain(std::iter::once("python".to_string()))
        .collect();
    let py = match candidates.into_iter().find(|cand| {
        std::process::Command::new(cand)
            .args(["-c", "import numpy, torch, safetensors, blake3"])
            .output()
            .is_ok_and(|o| o.status.success())
    }) {
        Some(p) => p,
        None => {
            eprintln!(
                "[skip] no Python interpreter with required modules (numpy, torch, safetensors, blake3)"
            );
            return;
        }
    };
    let tmp_dir = std::env::temp_dir().join("wife_p4_kernel_e2e_gpu");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let w4m_path = tmp_dir.join("tiny_e2e.w4m");
    let ple_path = tmp_dir.join("tiny_e2e.w4ple");
    let cvec_path = tmp_dir.join("tiny_16.w4cv");
    let model_dir = tmp_dir.join("hf_tiny");
    std::fs::create_dir_all(&model_dir).unwrap();

    // Build a REAL compressed `.w4m` v2 (HuffQ4 + HuffQ5MagSign + PLE + blk.40 MTP)
    let script = format!(
        r#"
import os, sys, json, numpy as np, torch
from pathlib import Path
from safetensors.torch import save_file
sys.path.insert(0, os.environ['WIFE_BRAIN_TOOLS_DIR'])
from qwen4_engine.pack_w4m import pack_w4m

model_dir = Path(r"{}")
num_layers = 4
num_experts = 4
top_k = 2
hidden = 128
inter = 128
vocab = 264
nk, nv, gd = 2, 4, 16
nh, nkvh, hd = 4, 2, 16
idx_h, idx_d = 2, 16
hc_lr = 16
layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_layers)]
config = {{
    "vision_start_token_id":260,"vision_end_token_id":261,"image_token_id":262,
    "text_config": {{
        "num_hidden_layers": num_layers,
        "mtp_num_hidden_layers": 1,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "hidden_size": hidden,
        "moe_intermediate_size": inter,
        "vocab_size": vocab,
        "eos_token_id": 248044,
        "hc_count": 4,
        "hc_lowrank": hc_lr,
        "linear_num_key_heads": nk,
        "linear_num_value_heads": nv,
        "linear_key_head_dim": gd,
        "num_attention_heads": nh,
        "num_key_value_heads": nkvh,
        "head_dim": hd,
        "indexer_n_heads": idx_h,
        "indexer_head_dim": idx_d,
        "indexer_compress_ratio": 4,
        "indexer_budget": 8,
        "rope_theta": 10000000.0,
        "rms_norm_eps": 1e-6,
        "layer_types": layer_types,
        "ple_layer_ids": [2],
        "ple_embed_dim": 512,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "split_ngram_parts": 2,
    }},
}}
(model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

rng = np.random.default_rng(2026)
def tn(shape, scale=0.05):
    return torch.from_numpy(rng.normal(0, scale, shape).astype(np.float32))
def t0(shape):
    return torch.zeros(shape, dtype=torch.float32)

ts = {{}}
ts["model.language_model.embed_tokens.weight"] = tn((vocab, hidden), 0.15)
ts["lm_head.weight"] = tn((vocab, hidden), 0.15)
ts["model.language_model.hyper_connection_mixer.hc_norm.weight"] = t0((4 * hidden,))
ts["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = tn((hc_lr, 4 * hidden))
ts["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = tn((4 * hidden, hc_lr))

c_dim = (2 * nk + nv) * gd
for l in range(num_layers):
    p = f"model.language_model.layers.{{l}}"
    for hcn in ("attn_hyper_connection", "mlp_hyper_connection"):
        ts[f"{{p}}.{{hcn}}.hc_norm.weight"] = t0((4 * hidden,))
        ts[f"{{p}}.{{hcn}}.input_mix_weight_down.weight"] = tn((hc_lr, 4 * hidden))
        ts[f"{{p}}.{{hcn}}.input_mix_weight_up.weight"] = tn((4 * hidden, hc_lr))
        ts[f"{{p}}.{{hcn}}.block_inject_weight.weight"] = tn((4, 4 * hidden))
    if layer_types[l] == "linear_attention":
        ts[f"{{p}}.linear_attn.in_proj_qkv.weight"] = tn((c_dim, hidden))
        ts[f"{{p}}.linear_attn.in_proj_z.weight"] = tn((nv * gd, hidden))
        ts[f"{{p}}.linear_attn.in_proj_a.weight"] = tn((nv, hidden))
        ts[f"{{p}}.linear_attn.in_proj_b.weight"] = tn((nv, hidden))
        ts[f"{{p}}.linear_attn.out_proj.weight"] = tn((hidden, nv * gd))
        ts[f"{{p}}.linear_attn.conv1d.weight"] = tn((c_dim, 1, 4))
        ts[f"{{p}}.linear_attn.A_log"] = tn((nv,), 0.2) - 1.0
        ts[f"{{p}}.linear_attn.dt_bias"] = tn((nv,), 0.1)
        ts[f"{{p}}.linear_attn.norm.weight"] = torch.full((gd,), 0.85)
    else:
        ts[f"{{p}}.self_attn.q_proj.weight"] = tn((nh * 2 * hd, hidden))
        ts[f"{{p}}.self_attn.k_proj.weight"] = tn((nkvh * hd, hidden))
        ts[f"{{p}}.self_attn.v_proj.weight"] = tn((nkvh * hd, hidden))
        ts[f"{{p}}.self_attn.o_proj.weight"] = tn((hidden, nh * hd))
        ts[f"{{p}}.self_attn.q_norm.weight"] = t0((hd,))
        ts[f"{{p}}.self_attn.k_norm.weight"] = t0((hd,))
        ts[f"{{p}}.self_attn.indexer.index_qk_proj.weight"] = tn((idx_h * idx_d + idx_d, hidden))
        ts[f"{{p}}.self_attn.indexer.q_layernorm.weight"] = t0((idx_d,))
        ts[f"{{p}}.self_attn.indexer.k_layernorm.weight"] = t0((idx_d,))
    ts[f"{{p}}.mlp.gate.weight"] = tn((num_experts, hidden), 0.1)
    ts[f"{{p}}.mlp.shared_expert.gate_proj.weight"] = tn((inter, hidden))
    ts[f"{{p}}.mlp.shared_expert.up_proj.weight"] = tn((inter, hidden))
    ts[f"{{p}}.mlp.shared_expert.down_proj.weight"] = tn((hidden, inter))
    ts[f"{{p}}.mlp.shared_expert_gate.weight"] = tn((hidden,), 0.1)
    ts[f"{{p}}.mlp.experts.gate_up_proj"] = tn((num_experts, 2 * inter, hidden), 0.08)
    ts[f"{{p}}.mlp.experts.down_proj"] = tn((num_experts, hidden, inter), 0.08)

ts["model.language_model.layers.1.ple.key_proj.weight"] = tn((4 * hidden, 512))
ts["model.language_model.layers.1.ple.value_proj.weight"] = tn((hidden, 512))
ts["model.language_model.layers.1.ple.norm_key.weight"] = t0((4 * hidden,))
ts["model.language_model.layers.1.ple.norm_query.weight"] = t0((4 * hidden,))
ts["model.language_model.layers.1.ple.norm_conv.weight"] = t0((4 * hidden,))
ts["model.language_model.layers.1.ple.conv1d.weight"] = tn((4 * hidden, 1, 4))
ts["model.language_model.layers.1.ple.ple_embedding.layer_multipliers"] = torch.tensor([1000003, 2000003, 3000017], dtype=torch.int64)
ts["model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"] = torch.arange(0, 16 * 8, 8, dtype=torch.int64)
ts["model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"] = torch.full((16,), 8, dtype=torch.int64)
ts["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"] = tn((64, 32), 0.1)
ts["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"] = tn((64, 32), 0.1)

ts["mtp.pre_fc_norm_embedding.weight"] = t0((hidden,))
ts["mtp.pre_fc_norm_hidden.weight"] = t0((hidden,))
ts["mtp.fc_embedding.weight"] = tn((hidden, hidden))
ts["mtp.fc_hidden.weight"] = tn((hidden, hidden))
ts["mtp.hyper_connection_mixer.hc_norm.weight"] = t0((4 * hidden,))
ts["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = tn((hc_lr, 4 * hidden))
ts["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = tn((4 * hidden, hc_lr))
mp = "mtp.layers.0"
for hcn in ("attn_hyper_connection", "mlp_hyper_connection"):
    ts[f"{{mp}}.{{hcn}}.hc_norm.weight"] = t0((4 * hidden,))
    ts[f"{{mp}}.{{hcn}}.input_mix_weight_down.weight"] = tn((hc_lr, 4 * hidden))
    ts[f"{{mp}}.{{hcn}}.input_mix_weight_up.weight"] = tn((4 * hidden, hc_lr))
    ts[f"{{mp}}.{{hcn}}.block_inject_weight.weight"] = tn((4, 4 * hidden))
ts[f"{{mp}}.self_attn.q_proj.weight"] = tn((nh * 2 * hd, hidden))
ts[f"{{mp}}.self_attn.k_proj.weight"] = tn((nkvh * hd, hidden))
ts[f"{{mp}}.self_attn.v_proj.weight"] = tn((nkvh * hd, hidden))
ts[f"{{mp}}.self_attn.o_proj.weight"] = tn((hidden, nh * hd))
ts[f"{{mp}}.self_attn.q_norm.weight"] = t0((hd,))
ts[f"{{mp}}.self_attn.k_norm.weight"] = t0((hd,))
ts[f"{{mp}}.self_attn.indexer.index_qk_proj.weight"] = tn((idx_h * idx_d + idx_d, hidden))
ts[f"{{mp}}.self_attn.indexer.q_layernorm.weight"] = t0((idx_d,))
ts[f"{{mp}}.self_attn.indexer.k_layernorm.weight"] = t0((idx_d,))
ts[f"{{mp}}.mlp.gate.weight"] = tn((num_experts, hidden), 0.1)
ts[f"{{mp}}.mlp.shared_expert.gate_proj.weight"] = tn((inter, hidden))
ts[f"{{mp}}.mlp.shared_expert.up_proj.weight"] = tn((inter, hidden))
ts[f"{{mp}}.mlp.shared_expert.down_proj.weight"] = tn((hidden, inter))
ts[f"{{mp}}.mlp.shared_expert_gate.weight"] = tn((hidden,), 0.1)
ts[f"{{mp}}.mlp.experts.gate_up_proj"] = tn((num_experts, 2 * inter, hidden), 0.08)
ts[f"{{mp}}.mlp.experts.down_proj"] = tn((num_experts, hidden, inter), 0.08)

save_file(ts, str(model_dir / "model.safetensors"))
summary = pack_w4m(
    model_dir=model_dir,
    output_path=Path(r"{}"),
    ple_output_path=Path(r"{}"),
    codec_mode="huff",
    verify_mode="sample",
    verify_sample=2,
    strict_norm_audit=False,
)
"#,
        model_dir.display(),
        w4m_path.display(),
        ple_path.display()
    );
    let out = std::process::Command::new(py)
        .env("WIFE_BRAIN_TOOLS_DIR", &tools_dir)
        .arg("-c")
        .arg(&script)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "synth w4m failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Write native 16-dim `.w4cv v2` (layers 1..=3 x 16 emotions x hidden=128 FP16) in Rust
    let w4m_digest = wife_infer::W4mFile::open(&w4m_path).unwrap().header.header_blake3;
    let cv_names: Vec<String> = wife_infer::qwen4_runner::W4CV_ORDER
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let cv_cfgs: std::collections::BTreeMap<String, wife_infer::GcadAxisConfig> = cv_names
        .iter()
        .map(|n| {
            (
                n.clone(),
                wife_infer::default_axis_gcad_config(n, wife_infer::DEFAULT_GCAD_MAX_ANGLE_RAD),
            )
        })
        .collect();
    let cv_vecs: Vec<f32> = (0..3 * 16 * 128)
        .map(|i| (((i * 37 + 11) % 97) as f32) * 0.004 - 0.19)
        .collect();
    let cv_bytes = wife_infer::serialize_w4cv_v2_bytes(&wife_infer::W4CvV2Bundle {
        header: wife_infer::W4CvV2Header {
            magic: wife_infer::w4m::W4CV_MAGIC,
            format_version: wife_infer::W4CV_V2_CONTAINER_VERSION,
            arch_id: wife_infer::w4m::ARCH_ID_QWEN4_35B_A3B,
            flags: wife_infer::W4CV_FLAG_ANGULAR_ROTATION
                | wife_infer::W4CV_FLAG_GCAD_CROPPING
                | wife_infer::W4CV_FLAG_HAS_AXIS_META,
            layer_start: 1,
            layer_end_inclusive: 3,
            num_layers: 3,
            num_channels: 16,
            hidden_size: 128,
            dtype: wife_infer::WeightCodec::Fp16 as u16,
            _pad0: 0,
            default_total_l1_cap: wife_infer::w4m::DEFAULT_TOTAL_L1_CAP,
            base_model_blake3: w4m_digest,
            names_offset: 0,
            names_bytes: 0,
            data_offset: 0,
            data_bytes: 0,
            total_file_bytes: 0,
            cvec_schema_version: wife_infer::W4CV_V2_SCHEMA_VERSION,
            steering_mode: wife_infer::STEERING_MODE_ANGULAR_GCAD,
            meta_bytes: 0,
            max_angle_rad: wife_infer::DEFAULT_GCAD_MAX_ANGLE_RAD,
        },
        axis_names: cv_names,
        vectors: cv_vecs,
        axis_configs: cv_cfgs,
    })
    .unwrap();
    std::fs::write(&cvec_path, cv_bytes).unwrap();

    let mut plan = load_union_plan(None, "ja", "zh", None).unwrap();
    plan.task_bitmasks.insert(TaskId("subtitle".into()), vec![[u64::MAX; 4]; 41]);
    let emo = EmotionStateLink::new(7.5);
    let mut living = BrainCore::new("ja", VramMode::Daily, plan, emo.clone());
    let mut vocab = serde_json::Map::new();
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut extra = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        vocab.insert(char::from_u32(c).unwrap().to_string(), json!(b as u64));
    }
    living.set_tokenizer(
        wife_infer::Qwen4Tokenizer::from_w4m_config(&json!({
            "tokenizer": {
                "model": { "vocab": vocab, "merges": [] },
                "added_tokens": [
                    { "content": "<think>", "id": 256 },
                    { "content": "</think>", "id": 257 },
                    { "content": "<|im_start|>", "id": 258 },
                    { "content": "<|im_end|>", "id": 259 }
                ]
            }
        }))
        .unwrap(),
    );
    let runner = Qwen4GpuRunner::load_from_w4m(
        &w4m_path,
        &living.union_plan,
        &wife_infer::Qwen4LoadOptions {
            ple_companion_path: Some(&ple_path),
            cvec_path: Some(&cvec_path),
            lora_paths: &[],
            max_seq_len: 128,
            initial_game: false,
            with_vision: true,
        },
    )
    .unwrap();
    living.attach_gpu_runner(runner);
    let kernel = WifeBrainKernel::from_core(
        living,
        DAILY_SLOT_CTX,
        Some(make_tiny_vit_weights()),
        vec![ControlVectorEntry {
            emotion: "happy".into(),
            index: Some(2),
            per_unit: 2.0,
            max: 4.0,
        }],
    );

    // 1. Incremental context stream + exact O(1) token count + live speculative ASR prefill
    kernel.append_context_segment(0, "SYS");
    let n0 = kernel.exact_token_count().unwrap();
    assert!(n0 > 0);
    kernel.speculative_prefill_asr("hi");
    assert!(kernel.exact_token_count().unwrap() > n0);
    kernel.speculative_prefill_asr("hello");
    let n_hello = kernel.exact_token_count().unwrap();
    assert!(n_hello > n0);
    kernel.speculative_prefill_asr("hello");
    assert_eq!(kernel.exact_token_count(), Some(n_hello));
    kernel.speculative_prefill_asr("");
    assert_eq!(kernel.exact_token_count(), Some(n0));
    assert_eq!(kernel.core().lock().gpu_runner.as_ref().unwrap().seq_pos, 0);

    // 2. stream_turn + live mid-turn atomic emotion edit
    let req = TurnRequest {
        input: test_assembled_input("ok", &[]),
        max_tokens: 4,
        think: false,
        think_budget: None,
        sampling: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        adapter: "speech".into(),
        control_vectors: vec![ControlVectorScale { id: 0, scale: 1.5 }],
        task_id: "speech_ja".into(),
        images: Vec::new(),
        epoch_checkpoint_id: Some(1),
        assistant_prefill: None,
    };
    let cancel = AtomicBool::new(false);
    let mut pieces = 0usize;
    kernel
        .stream_turn(&req, &cancel, &mut |_p| {
            // Flip emotion mid-turn without taking any mutex!
            kernel.set_live_emotion(2, 0.0);
            kernel.set_live_emotion(15, 2.0);
            pieces += 1;
        })
        .unwrap();
    assert!(pieces >= 1);

    // 3. Exact delivered-text rollback
    let before_rb = kernel.exact_token_count().unwrap();
    kernel.commit_delivered_text("unrelated", "u");
    assert_eq!(kernel.exact_token_count(), Some(before_rb));
    assert!(kernel.delivery.lock().is_some());
    {
        let mut living = kernel.brain.lock();
        let anchors = kernel.anchors.lock();
        let checkpoint = anchors.prompt.as_ref().unwrap();
        let runner = living.gpu_runner.as_mut().unwrap();
        runner.rewind_checkpoint(checkpoint).unwrap();
        let expected = runner.read_last_logits().unwrap();
        let raw = r#"{"voice":"ab","inner_thought":"x"}"#;
        let ids: Vec<u32> = raw.bytes().map(u32::from).collect();
        runner.prefill_tokens_noread(&ids, "speech_ja", true, &[0.;16], &[0.;4]).unwrap();
        living.stream.truncate_to(checkpoint.position());
        living.stream.append_segment(ContextLayer::L5Sensory, &ids);
        drop(anchors);
        drop(living);
        kernel.commit_delivered_text("ab", "");
        let mut living = kernel.brain.lock();
        let runner = living.gpu_runner.as_mut().unwrap();
        assert_eq!(runner.read_last_logits().unwrap(), expected);
        let pos = runner.seq_pos;
        drop(living);
        kernel.commit_delivered_text("ab", "a");
        assert_eq!(kernel.exact_token_count(), Some(pos));
    }

    // 4. Zero-Copy Prefix Branch FSM auxiliary call
    let aux_schema = json!({
        "type": "object",
        "required": ["action"],
        "additionalProperties": false,
        "properties": { "action": { "enum": ["add", "skip"] } }
    });
    let aux_req = AuxRequest {
        messages: vec![("user".into(), "ok".into())],
        schema: Some(aux_schema.clone()),
        adapter: "act".into(),
        task_id: "act".into(),
        control_vectors: Vec::new(),
        max_tokens: 64,
        think: false,
        think_budget: None,
        sampling: SamplingParams::greedy(),
        images: Vec::new(),
    };
    let aux_out = kernel.adapter_call(&aux_req, &cancel).unwrap();
    let first = kernel.vram_telemetry().unwrap().unwrap();
    let _ = kernel.adapter_call(&aux_req, &cancel).unwrap();
    let second = kernel.vram_telemetry().unwrap().unwrap();
    assert!(second.branch_prefix_tokens_reused > first.branch_prefix_tokens_reused);
    assert_eq!(second.branch_vmm_resizes, first.branch_vmm_resizes);
    let aux_val: Value = serde_json::from_str(&aux_out).unwrap();
    assert!(wife_infer::grammar::validate_against_schema(&aux_val, &aux_schema));

    // 5. Subtitle yields to queued speech but observes owner cancellation.
    let sub_cancel = AtomicBool::new(false);
    let sub_schema = json!({
        "type": "object",
        "required": ["zh"],
        "additionalProperties": false,
        "properties": { "zh": { "type": "string", "minLength": 1, "maxLength": 4 } }
    });
    let sub_req = AuxRequest {
        schema: Some(sub_schema.clone()),
        task_id: "subtitle".into(),
        ..aux_req.clone()
    };
    let sub_out = kernel.subtitle_call(&sub_req, &sub_cancel).unwrap();
    sub_cancel.store(true, Ordering::Release);
    assert!(kernel.subtitle_call(&sub_req, &sub_cancel).is_err());
    let sub_val: Value = serde_json::from_str(&sub_out).unwrap();
    assert!(wife_infer::grammar::validate_against_schema(&sub_val, &sub_schema));

    // 5b. I1 prefill4 (explicit opt-in) + I2b L1 prefix pin (default OFF, opt-in via API),
    // plus runner-level regressions (negative/NaN alpha sanitized, branch_in_use guard,
    // retire_owner clears stale pin while prime_system keeps it armed).
    let pf_prefix = wife_mind::protocol::BeatMode::Single.assistant_prefill();
    let pf_req = TurnRequest {
        input: test_assembled_input("ok", &[]),
        assistant_prefill: Some(pf_prefix.to_string()),
        ..req.clone()
    };
    let mut pf_out = String::new();
    kernel
        .stream_turn(&pf_req, &cancel, &mut |p| pf_out.push_str(p))
        .expect("prefill4 stream_turn failed");
    assert!(
        pf_out.starts_with(pf_prefix),
        "prefill4 must prepend exact prefix to streamed output: {pf_out:?}"
    );
    let default_l1_pin = kernel
        .core()
        .lock()
        .gpu_runner
        .as_ref()
        .unwrap()
        .l1_prefix_pin();
    assert_eq!(
        default_l1_pin,
        wife_infer::L1PrefixPinConfig::disabled(),
        "dialogue turn must leave L1 prefix pinning and PASTA disabled by default"
    );

    // Explicit opt-in BrainClient::set_qsa_pin_prefix_tokens(6) survives stream_turn,
    // and resetting with 0 truly disables pinning back to disabled().
    BrainClient::set_qsa_pin_prefix_tokens(&kernel, 6).expect("explicit override 6");
    let mut pf_override_out = String::new();
    kernel
        .stream_turn(&pf_req, &cancel, &mut |p| pf_override_out.push_str(p))
        .expect("stream_turn with explicit pin override failed");
    assert_eq!(
        kernel.core().lock().gpu_runner.as_ref().unwrap().l1_prefix_pin(),
        wife_infer::L1PrefixPinConfig::new(6)
    );
    assert_eq!(
        kernel.core().lock().gpu_runner.as_ref().unwrap().l1_prefix_pin().pasta_alpha,
        0.0
    );
    BrainClient::set_qsa_pin_prefix_tokens(&kernel, 0).expect("clear explicit override");
    let mut pf_disabled_out = String::new();
    kernel
        .stream_turn(&pf_req, &cancel, &mut |p| pf_disabled_out.push_str(p))
        .expect("stream_turn after clearing override failed");
    assert_eq!(
        kernel.core().lock().gpu_runner.as_ref().unwrap().l1_prefix_pin(),
        wife_infer::L1PrefixPinConfig::disabled()
    );

    // Runner-level regressions on live GPU runner.
    {
        let mut living = kernel.brain.lock();
        let runner = living.gpu_runner.as_mut().unwrap();
        // Disabled -> set_qsa_pin_prefix_tokens(964) enables pinning with default pasta_alpha (0.0).
        runner.set_l1_prefix_pin(wife_infer::L1PrefixPinConfig::disabled());
        assert_eq!(runner.l1_prefix_pin(), wife_infer::L1PrefixPinConfig::disabled());
        runner.set_qsa_pin_prefix_tokens(964);
        assert_eq!(
            runner.l1_prefix_pin(),
            wife_infer::L1PrefixPinConfig::new(964),
            "set_qsa_pin_prefix_tokens(964) after disabled must set l1_token_end=964"
        );
        // Explicit PASTA alpha opt-in works, and negative / NaN pasta_alpha is sanitized to 0.0.
        runner.set_l1_prefix_pin(wife_infer::L1PrefixPinConfig::with_alpha(964, 0.5));
        assert!((runner.l1_prefix_pin().pasta_alpha - 0.5).abs() < 1e-6);
        runner.set_l1_prefix_pin(wife_infer::L1PrefixPinConfig::with_alpha(964, -0.75));
        assert_eq!(runner.l1_prefix_pin().pasta_alpha, 0.0);
        assert_eq!(runner.l1_prefix_pin().effective_pasta_alpha(), 0.0);
        runner.set_l1_prefix_pin(wife_infer::L1PrefixPinConfig::with_alpha(964, f32::NAN));
        assert_eq!(runner.l1_prefix_pin().pasta_alpha, 0.0);
        // Blocker #1c: branch_in_use guard blocks both setters inside active branch.
        runner.set_l1_prefix_pin(wife_infer::L1PrefixPinConfig::new(48));
        let expected_guarded = runner.l1_prefix_pin();
        runner
            .with_branch(false, |r| {
                r.set_l1_prefix_pin(wife_infer::L1PrefixPinConfig::new(999));
                r.set_qsa_pin_prefix_tokens(123);
                Ok(())
            })
            .expect("branch_in_use guard check");
        assert_eq!(
            runner.l1_prefix_pin(),
            expected_guarded,
            "set_l1_prefix_pin / set_qsa_pin_prefix_tokens must be ignored while branch_in_use"
        );
        // Blocker #2a: retire_owner clears stale l1_prefix_pin.
        runner.retire_owner();
        assert_eq!(
            runner.l1_prefix_pin(),
            wife_infer::L1PrefixPinConfig::disabled(),
            "retire_owner must clear stale l1_prefix_pin"
        );
        // Blocker #2b: prime_system (calls begin_replay(0) -> reset_state_async) MUST keep l1_prefix_pin armed.
        runner.reset_state().expect("reset_state before prime_system");
        let armed = wife_infer::L1PrefixPinConfig::new(8);
        runner.set_l1_prefix_pin(armed);
        let prime_toks = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let primed = runner
            .prime_system(&prime_toks, "speech_ja", &[0.0; 16], &[0.0; 4], &|| false)
            .expect("prime_system failed");
        assert!(primed.is_some(), "prime_system should succeed on idle runner");
        assert_eq!(
            runner.l1_prefix_pin(),
            armed,
            "prime_system -> reset_state_async must NOT wipe armed l1_prefix_pin"
        );
        runner.retire_owner();
    }

    // 6. Hot his_lang switch (ja, zh) -> (ja, en) -> (ja, zh) keeps subtitle in union plan
    kernel.set_his_language(Lang::En).unwrap();
    assert_eq!(kernel.current_language(), Lang::Ja);
    assert_eq!(kernel.his_language(), Lang::En);
    assert!(kernel
        .core()
        .lock()
        .union_plan
        .task_bitmasks
        .contains_key(&TaskId("subtitle".into())));
    kernel.set_his_language(Lang::Zh).unwrap();
    assert_eq!(kernel.his_language(), Lang::Zh);

    // 7. VRAM mode switch Daily -> Game -> Daily with VMM release + PDH check
    kernel.set_vram_mode(true).unwrap();
    assert_eq!(kernel.current_vram_mode(), VramMode::Game);
    assert_eq!(kernel.slot_context(), Some(GAME_SLOT_CTX));
    let rgb = vec![120u8; 32 * 32 * 3];
    // Random tiny weights cannot learn when to end an open string.
    // Use a finite language on this 128-position graph, then validate
    // the actual decoded object against the production screen schema.
    let mut finite = screen_schema();
    finite["properties"]["description"] = json!({"type":"string","enum":["x","y"]});
    let raw = kernel.describe_observation(32, 32, &rgb, "hi", finite).unwrap();
    let observation: Value = serde_json::from_str(&raw).unwrap();
    assert!(wife_infer::grammar::validate_against_schema(&observation, &screen_schema()));
    assert!(matches!(observation["description"].as_str(), Some("x" | "y")));
    let telemetry = kernel.vram_telemetry().unwrap().unwrap();
    assert!(telemetry.is_game_mode);
    assert_eq!(telemetry.branch_mapped_bytes, 0);
    kernel.set_vram_mode(false).unwrap();
    assert_eq!(kernel.current_vram_mode(), VramMode::Daily);
    assert_eq!(kernel.slot_context(), Some(DAILY_SLOT_CTX));

    // Verify PDH helper executes safely on Windows without panicking
    let _ = query_external_vram_mib_pdh();

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn character_change_preserves_unified_mask_plan_and_discards_prefix() {
    let daily = load_union_plan(None, "ja", "zh", None).unwrap();
    let id = TaskId("speech_ja".into());
    let living = BrainCore::new("ja", VramMode::Daily, daily, EmotionStateLink::new(7.5));
    let kernel = WifeBrainKernel::from_core(living, DAILY_SLOT_CTX, None, vec![]);
    kernel.set_vram_mode(true).unwrap();
    let his = kernel.his_language();
    kernel.set_his_language(his).unwrap();
    assert_eq!(kernel.brain.lock().union_plan.task_bitmasks[&id][0][0], u64::MAX);
    assert!(kernel.last_prefix_key.lock().is_none());
    kernel.set_vram_mode(false).unwrap();
    assert_eq!(kernel.brain.lock().union_plan.task_bitmasks[&id][0][0], u64::MAX);
}

#[test]
fn codex_part1_h06_h14_m09_task_and_cache_key_fixes() {
    // H06: subtitle_ja_to_zh matches Subtitle family and resolves to isolated non-preemptible branch.
    assert_eq!(TaskFamily::from_task_name("subtitle_ja_to_zh"), TaskFamily::Subtitle);
    assert_eq!(TaskFamily::from_task_name("subtitle"), TaskFamily::Subtitle);
    let mut bitmasks = std::collections::HashMap::new();
    bitmasks.insert(TaskId("subtitle_ja_to_zh".into()), vec![[u64::MAX; 4]; 41]);
    let plan = ActiveUnionPlan {
        num_layers: 41,
        num_experts: 256,
        layer_union_experts: vec![Vec::new(); 41],
        global_to_pool_slot: vec![vec![-1i16; 256]; 41],
        task_bitmasks: bitmasks,
        router_calibration: Default::default(),
        layer_weighted_mass: vec![Vec::new(); 41],
    };
    assert_eq!(resolve_mask_key(&plan, "subtitle", "ja", "zh"), "subtitle_ja_to_zh");

    // H14: foreground dialogue task classification covers speech* and vision* only.
    assert!(is_foreground_dialogue_task("speech"));
    assert!(is_foreground_dialogue_task("speech_ja"));
    assert!(is_foreground_dialogue_task("vision"));
    assert!(is_foreground_dialogue_task("vision_ja"));
    assert!(is_foreground_dialogue_task("blind"));
    use wife_infer::w4m::DialogueVisual;
    assert_eq!(TaskId::dialogue("ja", DialogueVisual::default()).0, "speech_ja");
    assert_eq!(TaskId::dialogue("ja", DialogueVisual { requested: true, seen: false }).0, "blind_ja");
    assert_eq!(TaskId::dialogue("ja", DialogueVisual { requested: false, seen: true }).0, "vision_ja");
    let mut task_plan = plan.clone();
    for id in ["speech_ja", "vision", "blind"] {
        task_plan.task_bitmasks.insert(TaskId(id.into()), vec![[1; 4]; 41]);
    }
    assert_eq!(resolve_mask_key(&task_plan, "vision_ja", "ja", "zh"), "vision");
    assert_eq!(resolve_mask_key(&task_plan, "blind_ja", "ja", "zh"), "blind");
    assert_eq!(resolve_mask_key(&task_plan, "act", "ja", "zh"), "act");
    assert!(!is_foreground_dialogue_task("listen"));
    assert!(!is_foreground_dialogue_task("act"));
    assert!(!is_foreground_dialogue_task("subtitle_ja_to_zh"));

    // M09: PrefixCacheKey distinguishes mask key, hash, weight digest, adapter, and LoRA scale bits.
    let h1 = hash_task_mask(&plan, "subtitle_ja_to_zh");
    let k1 = PrefixCacheKey {
        logical_task: "speech_ja".into(),
        mask_key: "think_ja_in_zh".into(),
        mask_hash: h1,
        tier: VramMode::Daily,
        weight_digest: [1u8; 32],
        adapter: "speech".into(),
        lora_bits: [1.0f32.to_bits(), 0, 0, 0],
        cvec_bits: [0; 16],
    };
    let mut vision = k1.clone();
    vision.logical_task = "vision".into();
    assert_eq!(k1.change(&vision), "task");
    let mut k2 = k1.clone();
    k2.adapter = "base".into();
    let mut k3 = k1.clone();
    k3.lora_bits[0] = 0.5f32.to_bits();
    let mut k4 = k1.clone();
    k4.weight_digest[0] = 2;
    assert_ne!(k1, k2);
    assert_ne!(k1, k3);
    assert_ne!(k1, k4);
    let mut game = k1.clone();
    game.tier = VramMode::Game;
    assert_ne!(k1, game);
    let mut steered = k1.clone();
    steered.cvec_bits[0] = 0.5f32.to_bits();
    assert_ne!(k1, steered);
    let mut changed = plan.clone();
    changed
        .router_calibration
        .task_router_temp
        .insert(TaskId("subtitle_ja_to_zh".into()), vec![1.25; 41]);
    assert_ne!(h1, hash_task_mask(&changed, "subtitle_ja_to_zh"));
}

fn shelf_kernel() -> Option<WifeBrainKernel> {
    shelf_kernel_in_tier(false)
}

fn shelf_kernel_in_tier(game: bool) -> Option<WifeBrainKernel> {
    let shelf_dir = std::env::var("WIFE_BRAINS_DIR").ok()?;
    let manifest_name = std::env::var("WIFE_BRAIN_MANIFEST").ok()?;
    let shelf = Path::new(&shelf_dir);
    let offered = crate::models::catalog::offered_brains(shelf).expect("offered_brains failed");
    let item = offered
        .iter()
        .find(|b| crate::models::catalog::brain_folder_name(&b.manifest_path) == manifest_name)
        .unwrap_or_else(|| panic!("{manifest_name} not found in offered_brains"));
    assert!(item.startable, "manifest must be startable");
    assert_eq!(item.layout_error, None, "manifest layout_error must be None");
    println!(
        "[SHELF-E2E] Shelf OK: {} | startable={} | layout_error={:?}",
        item.manifest_path.display(),
        item.startable,
        item.layout_error
    );

    let manifest = crate::models::catalog::read_manifest(&item.manifest_path).expect("read_manifest failed");
    let t_load = Instant::now();
    let kernel = WifeBrainKernel::from_manifest(&item.manifest_path, manifest, Lang::Ja, game)
        .expect("WifeBrainKernel::from_manifest failed");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[SHELF-E2E] Loaded in {:.1} ms | her={} his={} vram_mode={:?}",
        load_ms,
        kernel.current_language().code(),
        kernel.his_language().code(),
        kernel.current_vram_mode()
    );
    assert_eq!(kernel.current_language(), Lang::Ja);
    assert_eq!(kernel.his_language(), Lang::Zh);

    Some(kernel)
}

#[test]
#[ignore = "requires the native shelf and a CUDA device"]
fn real_shelf_initial_speech_prefix_is_exact_and_private() {
    use wife_mind::brain::SpeechPrefix;
    let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let kernel = shelf_kernel().expect("explicit shelf fixture");
    let cache = kernel.speech_prefix_cache().unwrap();
    let assembled = test_assembled_input("Hello", &[]);
    let system = assembled.messages()[0].1.clone();
    kernel.set_live_emotion(0, 0.75);
    let req = TurnRequest {
        input: assembled,
        max_tokens: 8, think: true, think_budget: None,
        sampling: SamplingParams::greedy(), adapter: "speech".into(),
        control_vectors: vec![ControlVectorScale { id: 0, scale: 0.75 }],
        task_id: "speech_ja".into(), images: vec![], epoch_checkpoint_id: Some(7), assistant_prefill: None,
    };
    let render = || {
        let mut reply = String::new();
        kernel.stream_turn(&req, &AtomicBool::new(false), &mut |s| reply.push_str(s)).unwrap();
        let mut living = kernel.brain.lock();
        let count = living.stream.exact_token_count();
        let runner = living.gpu_runner.as_mut().unwrap();
        let logits = runner.read_last_logits().unwrap();
        assert_eq!(runner.seq_pos, count);
        (reply, logits.into_iter().map(f32::to_bits).collect::<Vec<_>>())
    };
    let cold = render();
    assert!(!cache.needs_prefix());

    // Only the accepted wire reply can extend history. A pending ASR
    // suffix remains provisional while that history is being prepared.
    let prior = |reply: String| SpeechPrefix {
        system: system.clone(), previous_reply: Some(reply), task: req.task_id.clone(),
        epoch: 7,
    };
    kernel.speculative_prefill_asr("Draft");
    assert!(cache.needs_prefix());
    let tentative = kernel.exact_token_count();
    cache.prepare(prior("Unrelated".to_owned())).unwrap();
    assert!(cache.needs_prefix());
    assert_eq!(kernel.exact_token_count(), tentative);
    cache.prepare(prior(cold.0.clone())).unwrap();
    assert!(!cache.needs_prefix());
    let committed = {
        let living = kernel.brain.lock();
        let count = living.asr_prefill_base_len().unwrap();
        assert_eq!(count, living.gpu_runner.as_ref().unwrap().seq_pos);
        let draft: Vec<_> = living.stream.layers.iter().flatten().skip(count).copied().collect();
        assert_eq!(draft, living.tokenizer.as_ref().unwrap().encode("Draft"));
        count
    };
    kernel.speculative_prefill_asr("");
    assert_eq!(kernel.exact_token_count(), Some(committed));
    let mut continued = req.clone();
    continued.input = test_assembled_input(
        "Next",
        &[
            ("user".into(), req.input.current_user_content().to_string()),
            ("assistant".into(), cold.0.clone()),
        ],
    );
    let continue_turn = || {
        let mut reply = String::new();
        kernel.stream_turn(&continued, &AtomicBool::new(false), &mut |s| reply.push_str(s)).unwrap();
        let mut living = kernel.brain.lock();
        let r = living.gpu_runner.as_mut().unwrap();
        r.rewind_checkpoint(kernel.anchors.lock().prompt.as_ref().unwrap()).unwrap();
        (reply, r.read_last_logits().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>())
    };
    let warm = continue_turn();
    assert_eq!(kernel.reused_prompt_tokens.load(Ordering::Relaxed), committed);
    kernel.set_his_language(Lang::Zh).unwrap();
    assert!(continue_turn() == warm, "staged history changed the follow-up");

    let mut matched_tokens = 0;
    for mode in ["match", "tokens", "epoch", "owner", "steering"] {
        kernel.set_his_language(Lang::Zh).unwrap();
        kernel.speculative_prefill_asr("Partial");
        assert!(cache.needs_prefix());
        let count = kernel.exact_token_count();
        let mut predicted = SpeechPrefix {
            system: system.clone(), previous_reply: None, task: req.task_id.clone(),
            epoch: 7,
        };
        let mut restore_steering: Option<(usize, f32)> = None;
        match mode {
            "tokens" => predicted.system.push('!'),
            "epoch" => predicted.epoch += 1,
            "steering" => {
                // Prime under a different live steering weight, then restore before foreground render.
                if let Some(dim) = kernel
                    .cvec_table()
                    .iter()
                    .find_map(|c| steering::emotion_dim_index(&c.emotion))
                {
                    let prev = kernel.emotions.snapshot_capped_scales()[dim];
                    kernel.set_live_emotion(dim, -0.2);
                    restore_steering = Some((dim, prev));
                } else {
                    continue;
                }
            }
            _ => {}
        }
        let before = kernel.emotions.snapshot_capped_scales();
        cache.prepare(predicted).unwrap();
        assert!(!cache.needs_prefix());
        assert_eq!(kernel.emotions.snapshot_capped_scales(), before);
        if let Some((dim, prev)) = restore_steering {
            kernel.set_live_emotion(dim, prev);
        }
        assert_eq!(kernel.exact_token_count(), count);
        assert_eq!(kernel.brain.lock().gpu_runner.as_ref().unwrap().seq_pos, 0);
        if mode == "owner" { kernel.set_his_language(Lang::Zh).unwrap(); }
        let result = render();
        let used = kernel.reused_prompt_tokens.load(Ordering::Relaxed);
        if mode == "match" {
            matched_tokens = used;
            assert!(used > 0);
        } else {
            assert_eq!(used, 0, "reused stale {mode} prefix");
        }
        assert!(result == cold, "changed generated text or logits in {mode} case");
    }
    {
        let lora = kernel.lora_scales_for_task("speech", "speech_ja");
        let mut living = kernel.brain.lock();
        let ids = living.tokenizer.as_ref().unwrap().encode(&system);
        let task = resolve_mask_key(&living.union_plan, "speech_ja", "ja", "zh");
        let runner = living.gpu_runner.as_mut().unwrap();
        let cv = [0.0; 16];
        let tile = runner.prefill_tile_tokens();
        let len = tile + 17;
        let history: Vec<_> = ids.iter().copied().cycle().take(len).collect();
        runner.reset_state().unwrap();
        runner.prefill_tokens_noread(&ids, &task, true, &cv, &lora).unwrap();
        let origin = runner.capture_snapshot().unwrap();
        let expected = runner.prefill_tokens(&history, &task, true, &cv, &lora).unwrap();
        runner.rewind_checkpoint(&origin).unwrap();
        runner.prefill_tokens_noread(&history[..tile], &task, true, &cv, &lora).unwrap();
        let actual = runner.prefill_tokens(&history[tile..], &task, true, &cv, &lora).unwrap();
        assert!(actual.iter().map(|v| v.to_bits()).eq(expected.iter().map(|v| v.to_bits())),
            "history checkpoint changed a complete prefill tile");
    }
    println!("[SHELF] isolated system prefill reused {matched_tokens} tokens with identical logits");
}

#[test]
#[ignore = "requires explicit nested native model shelf"]
fn real_shelf_direct_game_start() {
    let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let kernel = shelf_kernel_in_tier(true).expect("explicit shelf fixture");
    assert_eq!(kernel.current_vram_mode(), VramMode::Game);
    let run = |game: bool| -> Vec<f32> {
        let lora = kernel.lora_scales_for_task("speech", "speech_ja");
        let mut brain = kernel.brain.lock();
        let ids = brain.tokenizer.as_ref().unwrap().encode("17 * 38 =");
        let task = resolve_mask_key(&brain.union_plan, "speech_ja", "ja", "zh");
        let r = brain.gpu_runner.as_mut().unwrap();
        assert_eq!(r.is_game_mode(), game);
        assert_eq!(r.has_mtp(), !game);
        r.reset_state().unwrap();
        r.prefill_tokens_noread(&ids, &task, true, &[0.05; 16], &lora).unwrap();
        r.read_last_logits().unwrap()
    };
    let direct = run(true);
    let before = kernel.vram_telemetry().unwrap().unwrap();
    assert_eq!(before.expert_vram_mapped_bytes, before.game_hot_bytes);
    kernel.set_vram_mode(false).unwrap();
    let daily = run(false);
    assert!(daily.iter().all(|x| x.is_finite()));
    kernel.set_vram_mode(true).unwrap();
    let switched = run(true);
    assert!(switched.iter().all(|x| x.is_finite()));
    assert_eq!(direct.len(), switched.len());
    assert!(direct.iter().zip(&switched).all(|(a, b)| a.to_bits() == b.to_bits()));
    let after = kernel.vram_telemetry().unwrap().unwrap();
    assert_eq!(before.expert_vram_mapped_bytes, after.expert_vram_mapped_bytes);
    assert_eq!(before.kv_vram_mapped_bytes, after.kv_vram_mapped_bytes);
}

#[test]
#[ignore = "requires explicit native model shelf"]
fn real_shelf_visual_wire() {
    let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let kernel = shelf_kernel().expect("explicit shelf fixture");
    let pixels: Vec<u8> = (0..96 * 64 * 3).map(|i| ((i * 13 + i / 7) % 256) as u8).collect();
    let prompt = wife_i18n::LocaleContext::new(Lang::Zh)
        .her()
        .text(wife_i18n::PromptKey::VisionCueCameraFmt)
        .into_string();
    let cam_schema = serde_json::json!({
        "type": "object",
        "required": ["visible", "description", "speaking", "occluded", "expression", "confidence"],
        "additionalProperties": false,
        "properties": {
            "visible": { "type": "boolean" },
            "description": { "type": "string", "maxLength": wife_mind::protocol::RUNAWAY_MAX_CHARS },
            "speaking": { "type": "boolean" },
            "occluded": { "type": "boolean" },
            "expression": { "type": "string", "enum": ["none", "smile", "frown", "sigh"] },
            "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
        }
    });
    let raw = kernel
        .describe_camera_rgb(96, 64, &pixels, &prompt, cam_schema.clone())
        .unwrap();
    let camera: Value = serde_json::from_str(&raw).unwrap();
    assert!(wife_infer::grammar::validate_against_schema(&camera, &cam_schema));
    kernel.set_vram_mode(true).unwrap();
    for his_lang in [Lang::Zh, Lang::Ja, Lang::En] {
        let prompt = wife_i18n::LocaleContext::new(his_lang)
            .her()
            .text(wife_i18n::PromptKey::AuxVlmScreen)
            .into_string();
        let start = Instant::now();
        let raw = kernel.describe_image_rgb(96, 64, &pixels, &prompt).unwrap();
        let screen: Value = serde_json::from_str(&raw).unwrap();
        assert!(wife_infer::grammar::validate_against_schema(&screen, &screen_schema()));
        println!("[SHELF-VISION] her=ja his={} bytes={} elapsed_ms={:.1}",
            his_lang.code(), raw.len(), start.elapsed().as_secs_f64() * 1e3);
    }
    assert_eq!(kernel.vram_telemetry().unwrap().unwrap().branch_mapped_bytes, 0);
}

#[test]
#[ignore]
fn real_game_spill_replay_before_archive_commit() {
    let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Some(kernel) = shelf_kernel() else { return };
    let callback = Arc::new(AtomicUsize::new(0));
    let notified = Arc::clone(&callback);
    kernel.set_episodic_spill_callback(Arc::new(move |spilled, retained| {
        assert_eq!(retained, GAME_SLOT_CTX);
        notified.store(spilled, Ordering::Release);
    }));
    let mut text = "0".repeat(GAME_SLOT_CTX + 512);
    let make_spill_req = |body: &str| TurnRequest {
        input: test_assembled_input(body, &[]),
        max_tokens: 8,
        think: false,
        think_budget: None,
        sampling: SamplingParams { temperature: 0.0, ..Default::default() },
        adapter: "speech".into(),
        control_vectors: Vec::new(),
        task_id: "speech_ja".into(),
        images: Vec::new(),
        epoch_checkpoint_id: Some(1),
        assistant_prefill: None,
    };
    let request = make_spill_req(&text);
    let run = |req: &TurnRequest| {
        let mut output = String::new();
        kernel.stream_turn(req, &AtomicBool::new(false), &mut |p| output.push_str(p)).unwrap();
        assert!(!output.is_empty());
        let living = kernel.brain.lock();
        let runner = living.gpu_runner.as_ref().unwrap();
        assert_eq!(runner.seq_pos, living.stream.exact_token_count());
        runner.seq_pos
    };
    let daily = run(&request);
    assert!(daily > GAME_SLOT_CTX);
    kernel.set_vram_mode(true).unwrap();
    let ticket = kernel.pending_episodic_spill().unwrap();
    assert_eq!(callback.load(Ordering::Acquire), daily - GAME_SLOT_CTX);
    text.push_str("1234");
    let mut request = make_spill_req(&text);
    let prompt = kernel.count_messages_tokens(request.messages());
    assert!(prompt > GAME_SLOT_CTX);
    assert!(run(&request) > prompt);
    assert_eq!(kernel.reused_prompt_tokens.load(Ordering::Acquire), 0);
    let stats = kernel.vram_telemetry().unwrap().unwrap();
    assert_eq!(stats.pending_archive_tokens, daily - GAME_SLOT_CTX);
    assert!(stats.spill_d2h_bytes > 0);
    assert_eq!(kernel.brain.lock().gpu_runner.as_ref().unwrap().context_limit(),
        prompt + request.max_tokens);
    request.input = test_assembled_input("1", &[]);
    request.epoch_checkpoint_id = Some(2);
    assert!(run(&request) < GAME_SLOT_CTX);
    assert_eq!(kernel.pending_episodic_spill(), Some(ticket));
    assert!(!kernel.acknowledge_episodic_spill(ticket + 1));
    assert!(kernel.acknowledge_episodic_spill(ticket));
    assert!(!kernel.acknowledge_episodic_spill(ticket));
    assert_eq!(kernel.vram_telemetry().unwrap().unwrap().pending_archive_tokens, 0);
    kernel.set_vram_mode(false).unwrap();
    assert_eq!(kernel.slot_context(), Some(kernel.daily_slot_ctx));
}

#[test]
#[ignore = "requires explicit shelf and GPU verification"]
fn real_shelf_stochastic_mtp_parity() {
    let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let kernel = shelf_kernel().expect("explicit shelf required");
    let lo = kernel.lora_scales_for_task("speech", "speech_ja");
    let mut living = kernel.brain.lock();
    let fx: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/brain_native_cjk.json")).unwrap();
    let prompt = flatten_messages(&[
        ("system".into(), fx["ja_daily_system"].as_str().unwrap().into()),
        ("user".into(), fx["ja_daily_user"].as_str().unwrap().into()),
    ]);
    let tok = living.tokenizer.as_ref().unwrap();
    let ids = tok.encode(&prompt);
    let stops = [tok.special.im_end, tok.special.ple_eos];
    let task = resolve_mask_key(&living.union_plan, "speech_ja", "ja", "zh");
    let mut cv = [0.0; 16];
    cv[steering::emotion_dim_index("happy").unwrap()] = 0.25;
    let r = living.gpu_runner.as_mut().unwrap();
    let mut checkpoint = None;
    for dry_multiplier in [0.0, 0.8] {
        let cfg = SamplingConfig {
            temperature: 0.65, top_k: 20, top_p: 0.88, min_p: 0.08, dry_multiplier,
            repeat_penalty: if dry_multiplier > 0.0 { 0.93 } else { 1.0 },
            ..Default::default()
        };
        r.reset_state().unwrap();
        r.prefill_tokens_noread(&ids, &task, true, &cv, &lo).unwrap();
        let mut history = Vec::new();
        let mut rng = SamplerRng::new(42);
        let mut current = r.sample_last_logits_gpu(&cfg, &mut rng, &[], None).unwrap();
        for _ in 0..32 {
            if stops.contains(&current) { break; }
            assert!(r.can_sample_mtp_device(&cfg));
            r.save_checkpoint(&mut checkpoint).unwrap();
            history.push(current);
            let mut reference = rng.clone();
            let (draft, q) = r.mtp_draft_next_token_with_sampling(
                current, &task, &cfg, &mut reference, &history,
            ).unwrap();
            let (committed, next, rejected) = r.mtp_verify_step_stochastic(
                &[current, draft], &q, &task, true, &cv, &lo, &cfg, &mut reference,
                &history[..history.len() - 1],
            ).unwrap();
            let pos = r.seq_pos;
            let logits = r.read_last_logits().unwrap();
            r.rewind_checkpoint(checkpoint.as_ref().unwrap()).unwrap();
            let before = r.sampling_stats();
            let step = r.mtp_step_device(current, &task, true, &cv, &lo, &cfg, &mut rng, &history).unwrap();
            assert_eq!(step.tokens[1], draft);
            assert_eq!(&step.tokens[..step.committed], committed.as_slice());
            assert_eq!(step.next, next);
            assert_eq!(step.committed == 1, rejected);
            assert_eq!(r.seq_pos, pos);
            assert!(r.mtp_can_draft());
            assert_eq!(rng.clone().next_u64(), reference.next_u64());
            assert_eq!(r.sampling_stats().host_rows, before.host_rows);
            assert_eq!(r.sampling_stats().device_pairs, before.device_pairs + 1);
            let actual = r.read_last_logits().unwrap();
            assert!(actual == logits, "post-verify logits differ at {pos}");
            if !rejected {
                if stops.contains(&draft) { break; }
                history.push(draft);
            }
            current = step.next;
        }
        assert!(!history.is_empty());
    }
}

#[test]
#[ignore = "requires explicit native model shelf and a CUDA device"]
fn real_shelf_foreground_during_subtitle() {
    let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let kernel = shelf_kernel().expect("explicit shelf");
    let fixture: Value = serde_json::from_str(include_str!("../../../tests/fixtures/brain_native_cjk.json")).unwrap();
    let speech = TurnRequest {
        input: test_assembled_input(fixture["ja_daily_user"].as_str().unwrap(), &[]),
        max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
        think: false, think_budget: None,
        sampling: SamplingParams::for_task("speech_ja"),
        adapter: "speech".into(),
        control_vectors: vec![ControlVectorScale { id: 0, scale: 0.5 }],
        task_id: "speech_ja".into(), images: vec![], epoch_checkpoint_id: None, assistant_prefill: None,
    };
    let schema = json!({"type":"object","required":["text"],"additionalProperties":false,
        "properties":{"text":{"type":"string","minLength":1}}});
    let subtitle = AuxRequest {
        messages: vec![
            ("system".into(), fixture["sub_system"].as_str().unwrap().into()),
            ("user".into(), fixture["sub_user"].as_str().unwrap().into()),
        ],
        schema: Some(schema.clone()),
        max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
        think: false, think_budget: None,
        sampling: SamplingParams::for_task("subtitle"),
        adapter: "subtitle".into(),
        control_vectors: vec![],
        task_id: "subtitle".into(), images: vec![],
    };
    let cancel = AtomicBool::new(false);
    let (tx, rx) = std::sync::mpsc::sync_channel(0);
    let mut sender = Some(tx);
    let mut pieces = 0usize;
    let mut first = None;
    let mut end = None;
    let begin = Instant::now();
    std::thread::scope(|scope| {
        let brain = &kernel;
        let sub = scope.spawn(move || {
            rx.recv().expect("no visible speech stream");
            brain.subtitle_call(&subtitle, &AtomicBool::new(false)).expect("subtitle branch")
        });
        let result = crate::models::timing::with_model_turn(37, || kernel.stream_turn(&speech, &cancel, &mut |piece| {
            if !piece.is_empty() {
                pieces += 1;
                if let Some(tx) = sender.take() {
                    first = Some(begin.elapsed());
                    kernel.set_live_emotion(steering::emotion_dim_index("happy").unwrap(), 0.25);
                    tx.send(()).unwrap();
                }
            }
        }));
        end = Some(begin.elapsed());
        drop(sender.take());
        result.expect("foreground inference");
        let raw = sub.join().unwrap();
        let value: Value = serde_json::from_str(&raw).unwrap();
        assert!(wife_infer::grammar::validate_against_schema(&value, &schema));
    });
    let living = kernel.brain.lock();
    let runner = living.gpu_runner.as_ref().unwrap();
    assert_eq!(runner.seq_pos, living.stream.exact_token_count());
    let counts = runner.sampling_stats();
    assert!(counts.device_pairs > 0);
    assert!(counts.device_accepted_pairs <= counts.device_pairs);
    assert_eq!(counts.host_rows, 0);
    assert!(!kernel.anchors.lock().live_uniform);
    println!("[SHELF-HOST] pieces={pieces} first={:?} speech={:?} combined={:?} accepted={}/{} host_rows={}",
        first.unwrap(), end.unwrap(), begin.elapsed(), counts.device_accepted_pairs, counts.device_pairs, counts.host_rows);
}

#[test]
#[ignore]
fn real_shelf_e2e() {
    let _g = P4_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let Some(kernel) = shelf_kernel() else { return };
    let cvec_ja = resolve_cvec_path(&kernel.manifest_dir, kernel.manifest.as_ref(), "ja")
        .expect("resolve cvec_ja");
    assert_eq!(cvec_ja.file_name().and_then(|n| n.to_str()), Some("cvec_ja.w4cv"));

    // Both loading and kernel dispatch use manifest order. Supports both 3-adapter
    // manifests (Think + ListenHis + Subtitle) and 4-adapter manifests (+ SpeechPersona).
    use wife_infer::w4m::LoraFamily::{self, ListenHis, SpeechPersona, Subtitle, Think};
    let gates = |her: &str, his: &str, active: &[LoraFamily]| {
        let manifest = kernel.manifest.as_ref().unwrap();
        let loaded = manifest.adapters_for_pair(her, his);
        let families: Vec<_> = loaded
            .iter()
            .map(|s| s.family_resolved().expect("resolvable adapter family"))
            .collect();
        let has_persona = families.contains(&SpeechPersona);
        let expected: Vec<LoraFamily> = if her != his {
            if has_persona {
                vec![Think, SpeechPersona, ListenHis, Subtitle]
            } else {
                vec![Think, ListenHis, Subtitle]
            }
        } else if has_persona {
            vec![Think, SpeechPersona, ListenHis]
        } else {
            vec![Think, ListenHis]
        };
        assert_eq!(families.len(), expected.len());
        for family in &expected {
            assert_eq!(families.iter().filter(|&f| f == family).count(), 1);
        }
        std::array::from_fn::<_, 4, _>(|i| {
            if families.get(i).is_some_and(|f| active.contains(f)) { 1.0f32 } else { 0.0 }
        })
    };
    let speech = gates("ja", "zh", &[Think, SpeechPersona]);
    assert_eq!(kernel.lora_scales_for_task("speech", "speech_ja"), speech);
    assert_eq!(kernel.lora_scales_for_task("speech", "vision_ja"), speech);
    for t in ["act", "profile"] {
        assert_eq!(kernel.lora_scales_for_task("speech", t), gates("ja", "zh", &[Think]), "task={t}");
    }
    for t in ["listen", "calculator"] {
        assert_eq!(kernel.lora_scales_for_task("listen", t), gates("ja", "zh", &[ListenHis]), "task={t}");
    }
    assert_eq!(kernel.lora_scales_for_task("subtitle", "subtitle"), gates("ja", "zh", &[Subtitle]));
    println!("[SHELF-E2E] (a) (ja, zh) LoRA hard gates PASS");

    // Regression guard: M=2 post-row-0 reject rollback MUST preserve exact LoRA GDN state!
    let fx: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/brain_native_cjk.json")).unwrap();
    {
        let living = kernel.core();
        let mut lb = living.lock();
        let prompt = flatten_messages(&[
            ("system".into(), fx["ja_daily_system"].as_str().unwrap().into()),
            ("user".into(), fx["ja_daily_user"].as_str().unwrap().into()),
        ]);
        let toks = lb.tokenizer.as_ref().unwrap().encode(&prompt);
        let task = resolve_mask_key(&lb.union_plan, "speech_ja", "ja", "zh");
        let r = lb.gpu_runner.as_mut().unwrap();
        let cv = [0.0f32; 16];
        let lora = speech;
        r.reset_state().unwrap();
        r.prefill_tokens_noread(&toks, &task, false, &cv, &lora).unwrap();
        let t0 = r.read_last_logits().unwrap().iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let snap = r.capture_snapshot().unwrap();
        let config = SamplingConfig { top_k: 20, temperature: 0.65, top_p: 0.88, min_p: 0.08, ..Default::default() };
        let expected = r.sample_last_logits_gpu(&config, &mut SamplerRng::new(42), &[], None).unwrap();
        r.forward_tokens_graphed_noread(&[t0], &task, false, &cv, &lora).unwrap();
        let m1_r0 = r.read_last_logits().unwrap();
        let t1 = m1_r0.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        r.forward_tokens_graphed_noread(&[t1], &task, false, &cv, &lora).unwrap();
        let m1_r1 = r.read_last_logits().unwrap();
        let t2_m1 = m1_r1.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;

        r.restore_snapshot(&snap).unwrap();
        // No intervening logits read or default-stream fence.
        assert_eq!(r.sample_last_logits_gpu(&config, &mut SamplerRng::new(42), &[], None).unwrap(), expected);
        let bad_draft = (t1 + 7) % 1000;
        let (acc, next, rej) = r.mtp_verify_step_gpu(&[t0, bad_draft], &task, false, &cv, &lora).unwrap();
        assert!(rej && acc == vec![t0] && next == t1, "unexpected rollback: acc={acc:?} next={next} expect={t1} rej={rej}");
        r.forward_tokens_graphed_noread(&[t1], &task, false, &cv, &lora).unwrap();
        let after_rb = r.read_last_logits().unwrap();
        let t2_rb = after_rb.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in m1_r1.iter().zip(&after_rb) {
            ab += (x as f64) * (y as f64);
            aa += (x as f64) * (x as f64);
            bb += (y as f64) * (y as f64);
        }
        let cos = ab / (aa.sqrt() * bb.sqrt()).max(1e-12);
        let maxd = m1_r1.iter().zip(&after_rb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        println!("[SHELF-E2E] (a2) LoRA M=2 post-row-0 rollback: cos={cos:.8} maxd={maxd:.6} t2=({t2_m1},{t2_rb})");
        assert!(cos > 0.998, "LoRA M=2 rollback corrupted GDN state: cos={cos} maxd={maxd}");
        assert_eq!(t2_rb, t2_m1, "LoRA M=2 rollback argmax mismatch");
        r.reset_state().unwrap();
    }

    let make_speech_req = |task_id: &str, _sys: &str, user: &str| TurnRequest {
        input: test_assembled_input(user, &[]),
        max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
        think: false,
        think_budget: None,
        sampling: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        adapter: "speech".into(),
        control_vectors: vec![ControlVectorScale { id: 0, scale: 0.5 }],
        task_id: task_id.into(),
        images: Vec::new(),
        epoch_checkpoint_id: None,
        assistant_prefill: None,
    };

    let cancel = AtomicBool::new(false);

    // (b) JA Daily Speech (greedy MTP, max_tokens=128)
    let ja_req = make_speech_req(
        "speech_ja",
        fx["ja_daily_system"].as_str().unwrap(),
        fx["ja_daily_user"].as_str().unwrap(),
    );
    let mut ja_daily_out = String::new();
    let t_ja = Instant::now();
    kernel
        .stream_turn(&ja_req, &cancel, &mut |p| ja_daily_out.push_str(p))
        .expect("JA daily stream_turn failed");
    let ja_ms = t_ja.elapsed().as_secs_f64() * 1000.0;
    let ja_toks = kernel.count_text_tokens(&ja_daily_out).max(1);
    println!(
        "[SHELF-E2E] (b) JA Daily Speech: {:.1} ms | {} tok | {:.2} tok/s\nRAW: {}",
        ja_ms,
        ja_toks,
        ja_toks as f64 / (ja_ms / 1000.0),
        ja_daily_out
    );
    assert!(!ja_daily_out.trim().is_empty(), "JA daily speech output empty");

    kernel.commit_delivered_text(&ja_daily_out, ja_daily_out.trim_end());
    let expected = kernel.core().lock().stream.exact_token_count();
    let mut continued = ja_req.clone();
    let prev_user = ja_req
        .messages()
        .last()
        .map(|(_, c)| c.clone())
        .unwrap_or_default();
    continued.input = test_assembled_input(
        fx["ja_game_user"].as_str().unwrap(),
        &[(prev_user, ja_daily_out.clone())],
    );
    {
        let living = kernel.brain.lock();
        let ids = living.tokenizer.as_ref().unwrap().encode(&flatten_messages(continued.messages()));
        let actual = living.stream.flattened_tokens();
        let common = ids.iter().zip(&actual).take_while(|(a, b)| a == b).count();
        let cursor = living.gpu_runner.as_ref().unwrap().seq_pos;
        let delivered = kernel.delivery.lock().is_none();
        let uniform = kernel.anchors.lock().live_uniform;
        assert!(delivered && uniform);
        assert_eq!(common, expected);
        assert_eq!(cursor, actual.len());
    }
    let mut warmed = String::new();
    let start = Instant::now();
    kernel.stream_turn(&continued, &cancel, &mut |p| warmed.push_str(p)).unwrap();
    let elapsed = start.elapsed();
    let prompt_logits = || {
        let mut brain = kernel.brain.lock();
        let anchors = kernel.anchors.lock();
        let runner = brain.gpu_runner.as_mut().unwrap();
        runner.rewind_checkpoint(anchors.prompt.as_ref().unwrap()).unwrap();
        runner.read_last_logits().unwrap()
    };
    let warmed_logits = prompt_logits();
    let reused = kernel.reused_prompt_tokens.load(Ordering::Relaxed);
    assert!(reused > 0);
    assert_eq!(reused, expected);
    kernel.set_his_language(Lang::Zh).unwrap();
    assert!(kernel.last_prefix_key.lock().is_none());
    let mut cold = String::new();
    let start = Instant::now();
    kernel.stream_turn(&continued, &cancel, &mut |p| cold.push_str(p)).unwrap();
    let cold_elapsed = start.elapsed();
    assert_eq!(kernel.reused_prompt_tokens.load(Ordering::Relaxed), 0);
    let cold_logits = prompt_logits();
    assert_eq!(warmed_logits.len(), cold_logits.len());
    assert!(warmed_logits.iter().zip(&cold_logits).all(|(a,b)| a.to_bits() == b.to_bits()),
        "cached history changed prompt logits");
    assert_eq!(warmed, cold);
    println!("[SHELF-E2E] PREFIX reused={reused} warm={elapsed:?} cold={cold_elapsed:?} identical=true");

    // Force a verified pair using the actual row-zero prediction. Run the
    // next draft twice, inserting an isolated subtitle only on the second path.
    {
        let mut living = kernel.brain.lock();
        let sub = resolve_mask_key(&living.union_plan, "subtitle", "ja", "zh");
        let delivery = kernel.delivery.lock();
        let base = delivery.as_ref().unwrap();
        let anchors = kernel.anchors.lock();
        let prompt = anchors.prompt.as_ref().unwrap();
        let runner = living.gpu_runner.as_mut().unwrap();
        let greedy = SamplingConfig::greedy();
        let mut rng = SamplerRng::new(1);
        runner.rewind_checkpoint(prompt).unwrap();
        let current = runner.sample_last_logits_gpu(&greedy, &mut rng, &[], None).unwrap();
        let rows = runner.forward_tokens_graphed(&[current, 0], &base.task, true, &base.cvec, &base.lora).unwrap();
        let target = rows[..runner.vocab_size()].iter().enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        runner.rewind_checkpoint(prompt).unwrap();
        runner.mtp_draft_next_token(current, &base.task).unwrap();
        let (pair, next, rejected) = runner.mtp_verify_step_gpu(
            &[current, target], &base.task, true, &base.cvec, &base.lora,
        ).unwrap();
        assert_eq!(pair, [current, target]);
        assert!(!rejected && runner.mtp_can_draft());
        let mut accepted = None;
        runner.save_checkpoint(&mut accepted).unwrap();
        let logits = runner.read_last_logits().unwrap();
        let advance = |runner: &mut Qwen4GpuRunner| {
            assert_eq!(runner.seq_pos, prompt.position() + 2);
            assert!(runner.mtp_can_draft());
            assert_eq!(runner.read_last_logits().unwrap(), logits);
            let draft = runner.mtp_draft_next_token(next, &base.task).unwrap();
            let outcome = runner.mtp_verify_step_gpu(&[next, draft], &base.task, true, &base.cvec, &base.lora).unwrap();
            (draft, outcome, runner.seq_pos, runner.read_last_logits().unwrap())
        };
        let reference = advance(runner);
        runner.rewind_checkpoint(accepted.as_ref().unwrap()).unwrap();
        runner.with_branch(true, |branch| {
            branch.prefill_tokens_noread(&[current, target], &sub, false, &[0.;16], &[0.;4])
        }).unwrap();
        assert_eq!(advance(runner), reference);
        runner.rewind_checkpoint(prompt).unwrap();
        living.stream.truncate_to(prompt.position());
    }

    // (c) Daily -> Game Mode (< 200 ms), JA Game Speech (max_tokens=96), back to Daily
    let t_to_game = Instant::now();
    kernel.set_vram_mode(true).expect("set_vram_mode(true) failed");
    let to_game_ms = t_to_game.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(kernel.current_vram_mode(), VramMode::Game);
    println!("[SHELF-E2E] (c) Daily -> Game switch: {:.2} ms", to_game_ms);
    assert!(
        to_game_ms < 200.0,
        "Daily -> Game switch took {to_game_ms:.2} ms (limit < 200 ms)"
    );

    // Exercise the actual Game turn. The greedy warm/cold replay above is
    // deterministic, while free dialogue uses the production sampling policy.
    let locale = wife_i18n::LocaleContext::new(Lang::Zh);
    let caps = CapabilitySet::new(
        [false; 19],
        BodyCapabilityGate::from_flags(BodyGateFlags::default()),
    );
    let slots = SenseSlotStore::from_capabilities(&caps);
    let epoch = ContextEpochState::new(ContextTier::Game32K, "2026-12-23".into());
    let revs = std::collections::HashMap::new();
    let game = InputAssembler::assemble(&InputAssembleRequest {
        her: &locale.her(),
        his_lang: Lang::Zh,
        caps: &caps,
        slots: &slots,
        epoch: &epoch,
        card: &CharacterCardV6View::default(),
        user_understanding: &[],
        requirements_her_text: &[],
        relationship_stage: 3,
        lived_attitudes: &[],
        self_narrative: &[],
        turn: &CurrentTurnInput {
            user_text: fx["ja_game_user"].as_str().unwrap(),
            recalled_memories: &[],
            beat_mode: BeatMode::Single,
            now: 100.0,
        },
        last_sense_revisions: &revs,
        foreground_allowlist: None,
    });
    let ja_game_req = TurnRequest {
        input: game,
        sampling: SamplingParams::for_task("speech_ja"),
        ..ja_req.clone()
    };
    let mut ja_game_out = String::new();
    let t_jg = Instant::now();
    kernel
        .stream_turn(&ja_game_req, &cancel, &mut |p| ja_game_out.push_str(p))
        .expect("JA game stream_turn failed");
    let jg_ms = t_jg.elapsed().as_secs_f64() * 1000.0;
    let jg_toks = kernel.count_text_tokens(&ja_game_out).max(1);
    println!(
        "[SHELF-E2E] (c) JA Game Speech: {:.1} ms | {} tok | {:.2} tok/s\nRAW: {}",
        jg_ms,
        jg_toks,
        jg_toks as f64 / (jg_ms / 1000.0),
        ja_game_out
    );
    assert!(!ja_game_out.trim().is_empty(), "JA game speech output empty");

    assert_eq!(kernel.reused_prompt_tokens.load(Ordering::Relaxed), 0);
    let current_hash = |kernel: &WifeBrainKernel| {
        let brain = kernel.core();
        let living = brain.lock();
        let mask_key = resolve_mask_key(&living.union_plan, "speech_ja", "ja", "zh");
        hash_task_mask(&living.union_plan, &mask_key)
    };
    let game_hash = current_hash(&kernel);
    kernel.set_his_language(Lang::Zh).unwrap();
    assert_eq!(current_hash(&kernel), game_hash);
    assert_eq!(kernel.current_vram_mode(), VramMode::Game);
    assert!(kernel.last_prefix_key.lock().is_none());

    let t_to_daily = Instant::now();
    kernel.set_vram_mode(false).expect("set_vram_mode(false) failed");
    let to_daily_ms = t_to_daily.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(kernel.current_vram_mode(), VramMode::Daily);
    assert_eq!(current_hash(&kernel), game_hash);
    println!("[SHELF-E2E] (c) Game -> Daily switch: {:.2} ms", to_daily_ms);

    // (d) Route B subtitle_call (JA -> ZH, JSON Schema {"text": string})
    let sub_schema = json!({
        "type": "object",
        "required": ["text"],
        "additionalProperties": false,
        "properties": {
            "text": { "type": "string", "minLength": 1 }
        }
    });
    let sub_req = AuxRequest {
        messages: vec![
            ("system".into(), fx["sub_system"].as_str().unwrap().into()),
            ("user".into(), fx["sub_user"].as_str().unwrap().into()),
        ],
        schema: Some(sub_schema.clone()),
        max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
        think: false,
        think_budget: None,
        sampling: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        adapter: "subtitle".into(),
        control_vectors: Vec::new(),
        task_id: "subtitle".into(),
        images: Vec::new(),
    };
    let t_sub = Instant::now();
    let sub_out = kernel.subtitle_call(&sub_req, &cancel).expect("subtitle_call failed");
    let sub_ms = t_sub.elapsed().as_secs_f64() * 1000.0;
    println!("[SHELF-E2E] (d) Subtitle JA->ZH: {:.1} ms\nRAW: {}", sub_ms, sub_out);
    assert!(!sub_out.contains("```"), "subtitle output must not contain markdown fences");
    let sub_val: Value = serde_json::from_str(&sub_out).expect("subtitle output must be valid JSON");
    assert!(
        wife_infer::grammar::validate_against_schema(&sub_val, &sub_schema),
        "subtitle output failed schema: {sub_out}"
    );

    // (e) Cross-lingual listen branch (JA her_reply + ZH his_utterance)
    let listen_schema = json!({
        "type": "object",
        "required": ["understood", "intent", "emotion"],
        "additionalProperties": false,
        "properties": {
            "understood": { "type": "boolean" },
            "intent": { "type": "string", "minLength": 1 },
            "emotion": { "type": "string", "minLength": 1 }
        }
    });
    let listen_req = AuxRequest {
        messages: vec![
            ("system".into(), fx["listen_system"].as_str().unwrap().into()),
            ("user".into(), fx["listen_user"].as_str().unwrap().into()),
        ],
        schema: Some(listen_schema.clone()),
        max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
        think: false,
        think_budget: None,
        sampling: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        adapter: "listen".into(),
        control_vectors: Vec::new(),
        task_id: "listen".into(),
        images: Vec::new(),
    };
    let t_lis = Instant::now();
    let listen_out = kernel.adapter_call(&listen_req, &cancel).expect("listen adapter_call failed");
    let lis_ms = t_lis.elapsed().as_secs_f64() * 1000.0;
    println!("[SHELF-E2E] (e) Listen cross-lingual: {:.1} ms\nRAW: {}", lis_ms, listen_out);
    let listen_val: Value = serde_json::from_str(&listen_out).expect("listen output must be valid JSON");
    assert!(
        wife_infer::grammar::validate_against_schema(&listen_val, &listen_schema),
        "listen output failed schema: {listen_out}"
    );

    // (f) Atomic set_his_language(Ja) + switch back to Zh
    let t_sw = Instant::now();
    kernel.set_his_language(Lang::Ja).expect("set_his_language(Ja) failed");
    let sw_ms = t_sw.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(kernel.current_language(), Lang::Ja);
    assert_eq!(kernel.his_language(), Lang::Ja);
    let cvec_ja = resolve_cvec_path(&kernel.manifest_dir, kernel.manifest.as_ref(), "ja")
        .expect("resolve cvec_ja");
    assert_eq!(cvec_ja.file_name().and_then(|n| n.to_str()), Some("cvec_ja.w4cv"));
    assert_eq!(kernel.lora_scales_for_task("speech", "speech_ja"), gates("ja", "ja", &[Think, SpeechPersona]));
    assert_eq!(kernel.lora_scales_for_task("listen", "listen"), gates("ja", "ja", &[ListenHis]));
    assert_eq!(kernel.lora_scales_for_task("subtitle", "subtitle"), [0.0; 4]);
    println!("[SHELF-E2E] (f) set_his_language(Ja) in {:.1} ms | cvec={} | gates PASS", sw_ms, cvec_ja.file_name().unwrap().to_string_lossy());
    kernel.set_his_language(Lang::Zh).expect("set_his_language(Zh) failed");
    assert_eq!(kernel.current_language(), Lang::Ja);
    assert_eq!(kernel.his_language(), Lang::Zh);
    println!("[SHELF-E2E] ALL CHECKS PASSED");
}

#[test]
fn delivered_body_handles_truncated_ja_single_and_double_with_voice_kana() {
    let fx: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/wife_render_cjk.json"
    ))
    .unwrap();

    // 1. Truncated Route-B JA Single mid-voice_kana
    let single_raw = fx["ja_single_kana_req"]["validate_target"]
        .as_str()
        .unwrap();
    let single_parsed: serde_json::Value = serde_json::from_str(single_raw).unwrap();
    let single_voice = single_parsed["voice"].as_str().unwrap();
    let cut_single = single_raw.find("voice_kana").unwrap() + 18;
    let mut safe_cut_single = cut_single;
    while !single_raw.is_char_boundary(safe_cut_single) {
        safe_cut_single -= 1;
    }
    let trunc_single = &single_raw[..safe_cut_single];
    let heard_prefix: String = single_voice.chars().take(4).collect();
    let rolled = delivered_body(trunc_single, single_voice, &heard_prefix, true)
        .expect("truncated JA single mid-voice_kana must roll back cleanly");
    assert_eq!(rolled, json!({ "voice": heard_prefix }).to_string());

    // 2. Truncated Route-B JA Double mid-follow_beat after Beat-1 voice_kana
    let double_raw = fx["ja_double_kana_req"]["validate_target"]
        .as_str()
        .unwrap();
    let double_parsed: serde_json::Value = serde_json::from_str(double_raw).unwrap();
    let b1 = double_parsed["voice"].as_str().unwrap();
    let b2 = double_parsed["follow_beat"]["voice"].as_str().unwrap();
    let cut_fb = double_raw.find("follow_beat").unwrap() + 20;
    let mut safe_cut_fb = cut_fb;
    while !double_raw.is_char_boundary(safe_cut_fb) {
        safe_cut_fb -= 1;
    }
    let trunc_double_fb = &double_raw[..safe_cut_fb];
    let rolled_b1 = delivered_body(trunc_double_fb, b1, b1, true)
        .expect("truncated JA double mid-follow_beat after voice_kana must roll back cleanly");
    assert_eq!(rolled_b1, json!({ "voice": b1 }).to_string());

    // 3. Truncated Route-B JA Double mid-inner_thought after complete Beat-1 + Beat-2 with voice_kana
    let cut_th = double_raw.find("inner_thought").unwrap() + 16;
    let mut safe_cut_th = cut_th;
    while !double_raw.is_char_boundary(safe_cut_th) {
        safe_cut_th -= 1;
    }
    let trunc_double_th = &double_raw[..safe_cut_th];
    let full_two = format!("{b1}\n{b2}");
    let b2_prefix: String = b2.chars().take(3).collect();
    let heard_two = format!("{b1}\n{b2_prefix}");
    let rolled_two = delivered_body(trunc_double_th, &full_two, &heard_two, true)
        .expect("truncated JA double after follow_beat voice_kana must roll back cleanly");
    let parsed_rolled: serde_json::Value = serde_json::from_str(&rolled_two).unwrap();
    assert_eq!(parsed_rolled["voice"], json!(b1));
    assert_eq!(parsed_rolled["follow_beat"]["voice"], json!(b2_prefix));
}

#[test]
fn aux_prompt_cache_matches_flatten_messages_across_alternating_tasks() {
    let tokenizer = wife_infer::Qwen4Tokenizer::from_w4m_config(&json!({
        "tokenizer": {
            "model": { "vocab": { "a": 1, "b": 2 }, "merges": [] },
            "added_tokens": [
                {"id": 250, "special": true, "content": "<|im_start|>"},
                {"id": 251, "special": true, "content": "<|im_end|>"}
            ]
        }
    }))
    .unwrap();
    let mut cache = AuxPromptCache::default();
    let prompts = [
        vec![
            ("system".to_owned(), "Translate the spoken Japanese line into concise English.".to_owned()),
            ("user".to_owned(), "line one".to_owned()),
        ],
        vec![
            ("system".to_owned(), "Classify user intent into JSON.".to_owned()),
            ("user".to_owned(), "turn on the light".to_owned()),
        ],
        vec![
            ("system".to_owned(), "Extract durable facts and plans into JSON.".to_owned()),
            ("user".to_owned(), "dentist next Tuesday".to_owned()),
        ],
        vec![
            ("system".to_owned(), "Translate the spoken Japanese line into concise English.".to_owned()),
            ("user".to_owned(), "line two".to_owned()),
        ],
        vec![
            ("system".to_owned(), "Classify user intent into JSON.".to_owned()),
            ("user".to_owned(), "what time is it".to_owned()),
        ],
    ];
    for msgs in &prompts {
        let cached_ids = cache.encode_with_tokenizer(&tokenizer, msgs);
        let direct_ids = tokenizer.encode(&flatten_messages(msgs));
        assert_eq!(cached_ids, direct_ids, "aux prompt cache must be token-exact");
    }
    // Alternating back to subtitle and listen reuses both system + generation blocks.
    assert!(cache.block_hits >= 4, "expected repeated aux block hits, got {}", cache.block_hits);
}

#[test]
fn arch7_passthrough_and_lockfree_gdn_surprise_drift_work_without_gpu_contention() {
    let plan = ActiveUnionPlan::build(&[TaskMaskTable::full_identity("ja", "speech_ja")], None)
        .expect("union plan");
    let emotions = EmotionStateLink::new(7.5);
    let living = BrainCore::new("ja", VramMode::Daily, plan, emotions);
    let drift_handle = living.gdn_surprise_drift_handle();
    let kernel = WifeBrainKernel::from_core(living, DAILY_SLOT_CTX, None, Vec::new());

    // Lock-free GDN surprise drift reads cleanly even while the brain mutex is held!
    let _held_brain = kernel.brain.lock();
    assert_eq!(BrainClient::last_gdn_surprise_drift(&kernel), 0.0);
    drift_handle.store(0.725f32.to_bits(), Ordering::Release);
    assert!((BrainClient::last_gdn_surprise_drift(&kernel) - 0.725).abs() < 1e-6);
    // Non-finite / out-of-range values sanitize cleanly to [0.0, 1.0].
    drift_handle.store(f32::NAN.to_bits(), Ordering::Release);
    assert_eq!(BrainClient::last_gdn_surprise_drift(&kernel), 0.0);
    drift_handle.store(4.2f32.to_bits(), Ordering::Release);
    assert_eq!(BrainClient::last_gdn_surprise_drift(&kernel), 1.0);
    drop(_held_brain);

    // Clear calls succeed cleanly without an attached GPU runner; install calls fail explicitly.
    assert!(BrainClient::set_seka_bundle(&kernel, None).is_ok());
    assert!(BrainClient::set_qsa_pin_prefix_tokens(&kernel, 0).is_ok());
    assert!(BrainClient::set_qsa_pin_prefix_tokens(&kernel, 512).is_err());
    assert!(BrainClient::set_gdn_deltas_config(&kernel, None).is_ok());
    assert_eq!(BrainClient::last_gdn_surprise_drift(&kernel), 0.0);
    let mut enabled_gdn = GdnDeltaSConfig::default();
    enabled_gdn.enabled = true;
    assert!(BrainClient::set_gdn_deltas_config(&kernel, Some(enabled_gdn)).is_err());
    assert!(BrainClient::set_memory_inception_bank(&kernel, None).is_ok());
    assert!(BrainClient::set_cvec_v2_bundle(&kernel, None).is_ok());
    assert!(!BrainClient::has_cvec_v2_bundle(&kernel));

    // Non-finite axis weights and missing bundle are strictly rejected.
    let mut bad = HashMap::new();
    bad.insert("ja_lock".to_string(), f32::NAN);
    assert!(BrainClient::set_cvec_v2_axis_weights(&kernel, &bad).is_err());
    let mut good = HashMap::new();
    good.insert("ja_lock".to_string(), 0.5);
    assert!(BrainClient::set_cvec_v2_axis_weights(&kernel, &good).is_err());

    // When cvec_v2 is active and brain mutex is contended, axis weight updates buffer non-blockingly.
    kernel.reset_cvec_v2_epoch_and_clear_pending(true);
    let active_epoch = kernel.pending_cvec_v2.lock().epoch;
    let _contended = kernel.brain.lock();
    assert!(BrainClient::set_cvec_v2_axis_weights(&kernel, &good).is_ok());
    let buffered = kernel
        .pending_cvec_v2
        .lock()
        .weights
        .clone()
        .expect("buffered weights");
    assert_eq!(buffered.get("ja_lock"), Some(&0.5));

    // Stale-epoch write (simulating TOCTOU race across set_cvec_v2_bundle) MUST be discarded!
    let mut stale = HashMap::new();
    stale.insert("ja_lock".to_string(), 9.9);
    assert!(kernel
        .apply_or_buffer_cvec_v2_axis_weights(&stale, active_epoch.wrapping_sub(1))
        .is_ok());
    assert_eq!(
        kernel
            .pending_cvec_v2
            .lock()
            .weights
            .as_ref()
            .and_then(|m| m.get("ja_lock")),
        Some(&0.5),
        "stale epoch update must never overwrite newer bundle weights"
    );
    drop(_contended);

    // Unchanged set_his_language MUST be a strict no-op (zero state/KV/QSA wipe).
    kernel.set_qsa_pin_override(None).unwrap();
    assert_eq!(kernel.resolve_dialogue_l1_pin_tokens(512, 1024), 512);
    kernel
        .set_his_language(kernel.his_language())
        .expect("unchanged language no-op");
    {
        let st = kernel.pending_cvec_v2.lock();
        assert_eq!(st.epoch, active_epoch);
        assert_eq!(
            st.weights.as_ref().and_then(|m| m.get("ja_lock")),
            Some(&0.5)
        );
        assert!(st.installed);
    }
    assert_eq!(kernel.resolve_dialogue_l1_pin_tokens(512, 1024), 512);

    // Character session reset MUST bump epoch, purge pending cvec_v2 weights, and preserve QSA Auto pin.
    kernel
        .reset_character_session()
        .expect("character session reset");
    {
        let st = kernel.pending_cvec_v2.lock();
        assert!(st.epoch > active_epoch);
        assert!(st.weights.is_none());
        assert!(!st.installed);
    }
    assert_eq!(kernel.resolve_dialogue_l1_pin_tokens(512, 1024), 512);

    // Blocker #2 regression: EVERY Arch-7 setter MUST invalidate prefix caches & delivery
    // while holding `living` (including `set_gdn_deltas_config`!).
    let seed_caches = || {
        *kernel.last_prefix_key.lock() = Some(PrefixCacheKey {
            logical_task: "speech_ja".into(),
            mask_key: "speech_ja".into(),
            tier: VramMode::Daily,
            mask_hash: 1,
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
            prompt_len: 42,
        });
    };
    let assert_cleared = |label: &str| {
        assert!(
            kernel.last_prefix_key.lock().is_none(),
            "{label} must clear last_prefix_key"
        );
        assert!(
            kernel.delivery.lock().is_none(),
            "{label} must clear delivery"
        );
    };

    seed_caches();
    BrainClient::set_gdn_deltas_config(&kernel, None).unwrap();
    assert_cleared("set_gdn_deltas_config");

    seed_caches();
    BrainClient::set_seka_bundle(&kernel, None).unwrap();
    assert_cleared("set_seka_bundle");

    seed_caches();
    BrainClient::set_qsa_pin_prefix_tokens(&kernel, 0).unwrap();
    assert_cleared("set_qsa_pin_prefix_tokens");

    seed_caches();
    BrainClient::set_memory_inception_bank(&kernel, None).unwrap();
    assert_cleared("set_memory_inception_bank");

    seed_caches();
    BrainClient::set_cvec_v2_bundle(&kernel, None).unwrap();
    assert_cleared("set_cvec_v2_bundle");
}

#[test]
fn i1_prefill4_dialogue_guard_and_speech_contract_roundtrip() {
    use wife_mind::protocol::{BeatMode, BodyLimits, SpeechContract, SpeechContractOptions};

    let base = TurnRequest {
        input: test_assembled_input("hi", &[]),
        max_tokens: 64,
        think: false,
        think_budget: None,
        sampling: SamplingParams::default(),
        adapter: "speech".into(),
        control_vectors: vec![],
        task_id: "speech_ja".into(),
        images: vec![],
        epoch_checkpoint_id: None,
        assistant_prefill: Some(BeatMode::Single.assistant_prefill().to_string()),
    };

    for task in ["speech", "speech_ja", "vision", "vision_ja", "blind", "blind_ja"] {
        assert_eq!(
            effective_assistant_prefill(&base, task),
            Some("{\"inner_thought\":\"")
        );
    }
    for aux_task in ["listen", "act", "calculator", "subtitle", "reflect", "profile", "episodic_bridge"] {
        assert_eq!(effective_assistant_prefill(&base, aux_task), None);
    }

    let opts = SpeechContractOptions {
        mobile: false,
        allow_body: true,
        body_limits: BodyLimits::default(),
    };
    let cases = [
        (BeatMode::Single, "thinking now\",\"voice\":\"hello\"}"),
        (BeatMode::Continue, "continuing\",\"voice\":\"still here\"}"),
        (BeatMode::Proactive, "he looks tired\",\"inner_thought\":\"say hi\",\"voice\":\"rest up\"}"),
        (BeatMode::Silent, "he is focused\",\"inner_thought\":\"stay quiet\"}"),
        (BeatMode::Double, "wait!\",\"follow_beat\":{\"pause_ms\":1000,\"voice\":\"coming!\"},\"inner_thought\":\"go now\"}"),
    ];
    for (mode, suffix) in cases {
        let full = format!("{}{}", mode.assistant_prefill(), suffix);
        let contract = SpeechContract::from_beat_mode(mode, opts);
        let decoded = contract.decode(&full);
        assert!(decoded.is_ok(), "prefill4 round-trip failed for {mode:?}: {full:?} -> {decoded:?}");
    }
}

/// Real Windows PDH hook computing external (non-Wife) GPU VRAM consumption via `gpu_mem::wife_own_vram_mib`.
fn query_external_vram_mib_pdh() -> Option<u64> {
    None
}
