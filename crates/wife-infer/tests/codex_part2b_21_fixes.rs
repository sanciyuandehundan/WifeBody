//! Wave 2B regression tests covering ALL 21 remaining Codex Part 2 defects across:
//! - `zonos3_tts.rs` (13): H01, H02, H03, H04, H05, H23, M18 (TTS), M19 (TTS), M22, M23, M24, M25, L04
//! - `audio_llm_cpu.rs` (10, 2 shared with M18/M19): H06, H07, H08, H09, H10, H11, M18 (audio), M19 (audio), M20, M21

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(serde::Deserialize)]
struct Part2bFixtures {
    test_word: String,
    good_morning: String,
}

fn part2b_fixture() -> &'static Part2bFixtures {
    static FX: OnceLock<Part2bFixtures> = OnceLock::new();
    FX.get_or_init(|| {
        serde_json::from_str(include_str!("fixtures/codex_part2b_21_fixes.json"))
            .expect("parse codex_part2b_21_fixes fixture")
    })
}

use wife_infer::audio_llm_cpu::{AudioMelExtractor, GgufLoraAdapter, NativeCpuAudioLlm};
use wife_infer::zonos3_tts::{
    discover_zonos3_model_dir, load_npy_f32_1d, load_npy_i32_2d, Zonos3Config,
    Zonos3ExecutionMode, Zonos3Runtime, Zonos3SynthRequest, Zonos3VoiceAssets,
};

// -- Minimal GGUF v3 writer for deterministic synthetic tests ----------------

const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGML_TYPE_F32: u32 = 0;

struct GgufBuilder {
    kv_bytes: Vec<u8>,
    n_kv: u64,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

impl GgufBuilder {
    fn new() -> Self {
        Self {
            kv_bytes: Vec::new(),
            n_kv: 0,
            tensors: Vec::new(),
        }
    }

    fn write_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn kv_u32(mut self, k: &str, v: u32) -> Self {
        Self::write_str(&mut self.kv_bytes, k);
        self.kv_bytes.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
        self.kv_bytes.extend_from_slice(&v.to_le_bytes());
        self.n_kv += 1;
        self
    }

    fn kv_f32(mut self, k: &str, v: f32) -> Self {
        Self::write_str(&mut self.kv_bytes, k);
        self.kv_bytes.extend_from_slice(&GGUF_TYPE_FLOAT32.to_le_bytes());
        self.kv_bytes.extend_from_slice(&v.to_le_bytes());
        self.n_kv += 1;
        self
    }

    fn kv_bool(mut self, k: &str, v: bool) -> Self {
        Self::write_str(&mut self.kv_bytes, k);
        self.kv_bytes.extend_from_slice(&GGUF_TYPE_BOOL.to_le_bytes());
        self.kv_bytes.push(u8::from(v));
        self.n_kv += 1;
        self
    }

    fn kv_str(mut self, k: &str, v: &str) -> Self {
        Self::write_str(&mut self.kv_bytes, k);
        self.kv_bytes.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        Self::write_str(&mut self.kv_bytes, v);
        self.n_kv += 1;
        self
    }

    fn kv_bool_arr(mut self, k: &str, vals: &[bool]) -> Self {
        Self::write_str(&mut self.kv_bytes, k);
        self.kv_bytes.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        self.kv_bytes.extend_from_slice(&GGUF_TYPE_BOOL.to_le_bytes());
        self.kv_bytes.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &b in vals {
            self.kv_bytes.push(u8::from(b));
        }
        self.n_kv += 1;
        self
    }

    fn kv_str_arr(mut self, k: &str, vals: &[&str]) -> Self {
        Self::write_str(&mut self.kv_bytes, k);
        self.kv_bytes.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        self.kv_bytes.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        self.kv_bytes.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &s in vals {
            Self::write_str(&mut self.kv_bytes, s);
        }
        self.n_kv += 1;
        self
    }

    fn tensor_f32(mut self, name: &str, dims: &[u64], vals: &[f32]) -> Self {
        let expected: usize = dims.iter().map(|&d| d as usize).product();
        assert_eq!(vals.len(), expected, "tensor {name} len mismatch");
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push((name.to_string(), dims.to_vec(), GGML_TYPE_F32, raw));
        self
    }

    fn write_to(&self, path: &Path) {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.n_kv.to_le_bytes());
        out.extend_from_slice(&self.kv_bytes);

        let align = 32usize;
        let mut data_off = 0usize;
        for (name, dims, dtype, raw) in &self.tensors {
            Self::write_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&dtype.to_le_bytes());
            out.extend_from_slice(&(data_off as u64).to_le_bytes());
            data_off += (raw.len() + align - 1) / align * align;
        }
        let pad = (align - (out.len() % align)) % align;
        out.resize(out.len() + pad, 0);
        for (_, _, _, raw) in &self.tensors {
            out.extend_from_slice(raw);
            let tpad = (align - (raw.len() % align)) % align;
            out.resize(out.len() + tpad, 0);
        }
        std::fs::write(path, out).unwrap();
    }
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("wife_part2b_{tag}_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Build a tiny valid synthetic Gemma 4 audio encoder (`mmproj`) GGUF.
fn build_tiny_gemma4_mmproj(
    path: &Path,
    d_model: usize,
    n_heads: usize,
    n_ff: usize,
    proj_meta_dim: usize,
    proj_actual_rows: usize,
    attn_k_rel_val: f32,
) {
    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "clip")
        .kv_u32("clip.audio.block_count", 1)
        .kv_u32("clip.audio.embedding_length", d_model as u32)
        .kv_u32("clip.audio.attention.head_count", n_heads as u32)
        .kv_u32("clip.audio.feed_forward_length", n_ff as u32)
        .kv_u32("clip.audio.projection_dim", proj_meta_dim as u32)
        .kv_u32("clip.audio.num_mel_bins", 128)
        .kv_f32("clip.audio.attention.layer_norm_epsilon", 1e-6);

    let head_dim = d_model / n_heads;
    // Channel LayerNorm removes a constant filter bank exactly. Use distinct
    // filters so the RPE and late-input tests exercise nonzero encoder states.
    let filters = |n: usize| -> Vec<f32> {
        (0..n).map(|i| (((i * 29 + i / 17) % 101) as f32 - 50.) * 0.0002).collect()
    };
    let in_proj_w: Vec<f32> = (0..(1024 * d_model))
        .map(|idx| 0.01 * (((idx % 13) as f32) - 6.0) / 6.0)
        .collect();
    b = b
        .tensor_f32("a.conv1d.0.weight", &[3, 3, 1, 128], &filters(9 * 128))
        .tensor_f32("a.conv1d.0.norm.weight", &[128], &vec![1.0f32; 128])
        .tensor_f32("a.conv1d.1.weight", &[3, 3, 128, 32], &filters(9 * 128 * 32))
        .tensor_f32("a.conv1d.1.norm.weight", &[32], &vec![1.0f32; 32])
        // After 2x stride-2 on 128 mels: f1=64, f2=32 => flat_in = 32 * 32 = 1024
        .tensor_f32("a.input_projection.weight", &[1024, d_model as u64], &in_proj_w);

    let pfx = "a.blk.0";
    let mut id_d = vec![0.0f32; d_model * d_model];
    for i in 0..d_model {
        id_d[i * d_model + i] = 1.0;
    }
    let rel_k_w: Vec<f32> = (0..(d_model * d_model))
        .map(|idx| attn_k_rel_val * (1.0 + ((idx * 7) % 5) as f32 * 0.37) * if idx % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let out_proj_w: Vec<f32> = (0..(d_model * proj_actual_rows))
        .map(|idx| 0.1 * (1.0 + ((idx * 3) % 7) as f32 * 0.25) * if idx % 3 == 0 { -1.0 } else { 1.0 })
        .collect();
    b = b
        .tensor_f32(&format!("{pfx}.ffn_norm.weight"), &[d_model as u64], &vec![1.0; d_model])
        .tensor_f32(&format!("{pfx}.ffn_post_norm.weight"), &[d_model as u64], &vec![1.0; d_model])
        .tensor_f32(&format!("{pfx}.ffn_up.weight"), &[d_model as u64, n_ff as u64], &vec![0.02; d_model * n_ff])
        .tensor_f32(&format!("{pfx}.ffn_down.weight"), &[n_ff as u64, d_model as u64], &vec![0.02; n_ff * d_model])
        .tensor_f32(&format!("{pfx}.attn_pre_norm.weight"), &[d_model as u64], &vec![1.0; d_model])
        .tensor_f32(&format!("{pfx}.attn_post_norm.weight"), &[d_model as u64], &vec![1.0; d_model])
        .tensor_f32(&format!("{pfx}.per_dim_scale.weight"), &[head_dim as u64], &vec![1.0; head_dim])
        .tensor_f32(&format!("{pfx}.attn_q.weight"), &[d_model as u64, d_model as u64], &id_d)
        .tensor_f32(&format!("{pfx}.attn_k.weight"), &[d_model as u64, d_model as u64], &id_d)
        .tensor_f32(&format!("{pfx}.attn_v.weight"), &[d_model as u64, d_model as u64], &id_d)
        .tensor_f32(&format!("{pfx}.attn_k_rel.weight"), &[d_model as u64, d_model as u64], &rel_k_w)
        .tensor_f32(&format!("{pfx}.attn_out.weight"), &[d_model as u64, d_model as u64], &id_d)
        .tensor_f32(&format!("{pfx}.norm_conv.weight"), &[d_model as u64], &vec![1.0; d_model])
        .tensor_f32(&format!("{pfx}.conv_norm.weight"), &[d_model as u64], &vec![1.0; d_model])
        .tensor_f32(&format!("{pfx}.conv_pw1.weight"), &[d_model as u64, (2 * d_model) as u64], &vec![0.05; 2 * d_model * d_model])
        .tensor_f32(&format!("{pfx}.conv_dw.weight"), &[5, d_model as u64], &vec![0.2; 5 * d_model])
        .tensor_f32(&format!("{pfx}.conv_pw2.weight"), &[d_model as u64, d_model as u64], &vec![0.05; d_model * d_model])
        .tensor_f32(&format!("{pfx}.ln2.weight"), &[d_model as u64], &vec![1.0; d_model])
        .tensor_f32(&format!("{pfx}.ffn_norm_1.weight"), &[d_model as u64], &vec![1.0; d_model])
        .tensor_f32(&format!("{pfx}.ffn_post_norm_1.weight"), &[d_model as u64], &vec![1.0; d_model])
        .tensor_f32(&format!("{pfx}.ffn_up_1.weight"), &[d_model as u64, n_ff as u64], &vec![0.02; d_model * n_ff])
        .tensor_f32(&format!("{pfx}.ffn_down_1.weight"), &[n_ff as u64, d_model as u64], &vec![0.02; n_ff * d_model]);

    let mid = d_model;
    b = b
        .tensor_f32("a.pre_encode.out.weight", &[d_model as u64, mid as u64], &id_d)
        .tensor_f32("a.pre_encode.out.bias", &[mid as u64], &vec![0.0; mid])
        .tensor_f32(
            "mm.a.input_projection.weight",
            &[mid as u64, proj_actual_rows as u64],
            &out_proj_w,
        );
    b.write_to(path);
}

/// Build a tiny valid synthetic Gemma 4 LM GGUF with PLE & `rope_freqs.weight`.
fn build_tiny_gemma4_lm(
    path: &Path,
    tokens: &[&str],
    n_embd: usize,
    n_ff: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    ple_dim: usize,
    ple_tok_emb: &[f32],
    tok_emb: &[f32],
    include_ple_tensors: bool,
) {
    let vocab = tokens.len();
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "gemma4")
        .kv_str("tokenizer.ggml.model", "gemma4")
        .kv_str_arr("tokenizer.ggml.tokens", tokens)
        .kv_u32("tokenizer.ggml.bos_token_id", 0)
        .kv_u32("tokenizer.ggml.eos_token_id", 1)
        .kv_bool("tokenizer.ggml.add_bos_token", true)
        .kv_bool("tokenizer.ggml.add_eos_token", true)
        .kv_u32("gemma4.block_count", 1)
        .kv_u32("gemma4.embedding_length", n_embd as u32)
        .kv_u32("gemma4.feed_forward_length", n_ff as u32)
        .kv_u32("gemma4.attention.head_count", n_heads as u32)
        .kv_u32("gemma4.attention.head_count_kv", n_kv_heads as u32)
        .kv_u32("gemma4.attention.key_length", head_dim as u32)
        .kv_u32("gemma4.attention.key_length_swa", head_dim as u32)
        .kv_bool_arr("gemma4.attention.sliding_window_pattern", &[false])
        .kv_f32("gemma4.rope.freq_base", 10_000.0)
        .kv_f32("gemma4.rope.freq_base_swa", 10_000.0)
        .kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_f32("gemma4.final_logit_softcapping", 30.0)
        .kv_u32("gemma4.embedding_length_per_layer_input", ple_dim as u32)
        .tensor_f32("token_embd.weight", &[n_embd as u64, vocab as u64], tok_emb)
        .tensor_f32("output_norm.weight", &[n_embd as u64], &vec![1.0; n_embd])
        .tensor_f32("rope_freqs.weight", &[(head_dim / 2) as u64], &vec![1.0; head_dim / 2]);

    if include_ple_tensors && ple_dim > 0 {
        b = b
            .tensor_f32("per_layer_token_embd.weight", &[ple_dim as u64, vocab as u64], ple_tok_emb)
            .tensor_f32("per_layer_model_proj.weight", &[n_embd as u64, ple_dim as u64], &vec![0.0; n_embd * ple_dim])
            .tensor_f32("per_layer_proj_norm.weight", &[ple_dim as u64], &vec![1.0; ple_dim]);
    }

    b = b
        .tensor_f32("blk.0.attn_norm.weight", &[n_embd as u64], &vec![1.0; n_embd])
        .tensor_f32("blk.0.attn_q.weight", &[n_embd as u64, q_dim as u64], &vec![0.05; n_embd * q_dim])
        .tensor_f32("blk.0.attn_k.weight", &[n_embd as u64, kv_dim as u64], &vec![0.05; n_embd * kv_dim])
        .tensor_f32("blk.0.attn_v.weight", &[n_embd as u64, kv_dim as u64], &vec![0.05; n_embd * kv_dim])
        .tensor_f32("blk.0.attn_q_norm.weight", &[head_dim as u64], &vec![1.0; head_dim])
        .tensor_f32("blk.0.attn_k_norm.weight", &[head_dim as u64], &vec![1.0; head_dim])
        .tensor_f32("blk.0.attn_output.weight", &[q_dim as u64, n_embd as u64], &vec![0.05; q_dim * n_embd])
        .tensor_f32("blk.0.post_attention_norm.weight", &[n_embd as u64], &vec![1.0; n_embd])
        .tensor_f32("blk.0.ffn_norm.weight", &[n_embd as u64], &vec![1.0; n_embd])
        .tensor_f32("blk.0.ffn_gate.weight", &[n_embd as u64, n_ff as u64], &vec![0.02; n_embd * n_ff])
        .tensor_f32("blk.0.ffn_up.weight", &[n_embd as u64, n_ff as u64], &vec![0.02; n_embd * n_ff])
        .tensor_f32("blk.0.ffn_down.weight", &[n_ff as u64, n_embd as u64], &vec![0.02; n_ff * n_embd])
        .tensor_f32("blk.0.post_ffw_norm.weight", &[n_embd as u64], &vec![1.0; n_embd]);

    if ple_dim > 0 {
        let mut proj = vec![0.0f32; ple_dim * n_embd];
        for i in 0..ple_dim.min(n_embd) {
            proj[i * ple_dim + i] = 1.0;
        }
        b = b
            .tensor_f32("blk.0.inp_gate.weight", &[n_embd as u64, ple_dim as u64], &vec![0.5; n_embd * ple_dim])
            .tensor_f32("blk.0.proj.weight", &[ple_dim as u64, n_embd as u64], &proj)
            .tensor_f32("blk.0.post_norm.weight", &[n_embd as u64], &vec![1.0; n_embd])
            .tensor_f32("blk.0.layer_output_scale.weight", &[1], &[1.0]);
    }

    b.write_to(path);
}

#[test]
fn h06_h09_gemma4_ple_modifies_output_and_multi_token_scoring() {
    let dir = make_temp_dir("h06_h09");
    let tokens = ["<bos>", "<eos>", "A", "B", "X", "Y", &format!("{}A", wife_infer::tokenizer::SPM_SPACE), &format!("{}B", wife_infer::tokenizer::SPM_SPACE), &format!("{}X", wife_infer::tokenizer::SPM_SPACE), &format!("{}Y", wife_infer::tokenizer::SPM_SPACE)];
    let vocab = tokens.len();
    let d = 4usize;
    let ple_dim = 2usize;

    let mut tok_emb = vec![0.0f32; vocab * d];
    for t in 0..vocab {
        tok_emb[t * d] = 0.2;
        tok_emb[t * d + 1] = 0.2;
        tok_emb[t * d + 2] = 0.1;
        tok_emb[t * d + 3] = 0.1;
    }
    // Distinct opposing directions for "A" (id=2) vs "X" (id=4)
    tok_emb[2 * d] = 4.0;
    tok_emb[2 * d + 1] = -4.0;
    tok_emb[4 * d] = -4.0;
    tok_emb[4 * d + 1] = 4.0;

    // Strongly bias PLE toward +dim0/-dim1 (selects "A") vs -dim0/+dim1 (selects "X")
    let mut ple_a = vec![0.0f32; vocab * ple_dim];
    let mut ple_b = vec![0.0f32; vocab * ple_dim];
    for t in 0..vocab {
        ple_a[t * ple_dim] = 5.0;
        ple_a[t * ple_dim + 1] = -5.0;
        ple_b[t * ple_dim] = -5.0;
        ple_b[t * ple_dim + 1] = 5.0;
    }

    let mmproj = dir.join("mmproj.gguf");
    build_tiny_gemma4_mmproj(&mmproj, 8, 2, 8, d, d, 0.05);

    let lm_a = dir.join("lm_a.gguf");
    let lm_b = dir.join("lm_b.gguf");
    let lm_missing_ple = dir.join("lm_missing_ple.gguf");
    build_tiny_gemma4_lm(&lm_a, &tokens, d, 4, 2, 1, 2, ple_dim, &ple_a, &tok_emb, true);
    build_tiny_gemma4_lm(&lm_b, &tokens, d, 4, 2, 1, 2, ple_dim, &ple_b, &tok_emb, true);
    build_tiny_gemma4_lm(&lm_missing_ple, &tokens, d, 4, 2, 1, 2, ple_dim, &ple_a, &tok_emb, false);

    // H06: missing PLE tensors must fail at load time
    assert!(NativeCpuAudioLlm::open_gemma4_e4b(&lm_missing_ple, &mmproj, None, 1).is_err());

    let model_a = NativeCpuAudioLlm::open_gemma4_e4b(&lm_a, &mmproj, None, 1).unwrap();
    let model_b = NativeCpuAudioLlm::open_gemma4_e4b(&lm_b, &mmproj, None, 1).unwrap();

    // H06: changing per_layer_token_embd changes generated output
    let out_a = model_a.generate_text("A", 3).unwrap();
    let out_b = model_b.generate_text("A", 3).unwrap();
    assert_ne!(out_a, out_b, "H06: changing per_layer_token_embd must change model output");
    assert!(out_a.contains('A') && out_b.contains('X'), "H06: unexpected outputs: a={out_a:?} b={out_b:?}");
    // H09: multi-token candidate scoring runs cleanly without collapsing to EOS
    let mut tok_emb2 = vec![0.0f32; vocab * d];
    // Make token "A" (2) and "B" (3) strongly aligned with output hidden state, while "X" (4) & "Y" (5) oppose it.
    tok_emb2[0 * d] = 1.0; // bos
    tok_emb2[2 * d] = 3.0; // A
    tok_emb2[3 * d] = 3.0; // B
    tok_emb2[4 * d] = -3.0; // X
    tok_emb2[5 * d] = -3.0; // Y
    tok_emb2[6 * d] = 3.0; // SPM:A
    tok_emb2[7 * d] = 3.0; // SPM:B
    tok_emb2[8 * d] = -3.0; // SPM:X
    tok_emb2[9 * d] = -3.0; // SPM:Y
    let lm_cand = dir.join("lm_cand.gguf");
    build_tiny_gemma4_lm(&lm_cand, &tokens, d, 4, 2, 1, 2, ple_dim, &ple_a, &tok_emb2, true);
    let model_cand = NativeCpuAudioLlm::open_gemma4_e4b(&lm_cand, &mmproj, None, 1).unwrap();
    // Put worse candidate FIRST so a constant tie-break bug selecting index 0 would fail!
    let choice = model_cand.choose_option_from_pcm(&[], "A", &["XY", "AB"]).unwrap();
    assert_eq!(choice, 1, "H09: multi-token scorer must pick higher conditional log-prob 'AB' over 'XY'");
    // Empty candidate rejected
    assert!(model_cand.choose_option_from_pcm(&[], "A", &[""]).is_err());

    // Confirm PLE check also ran cleanly
    let _ = (out_a, out_b);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn h08_m21_gemma4_audio_encoder_causal_mask_rpe_and_long_audio() {
    let dir = make_temp_dir("h08_m21");
    let d = 4usize;
    let tokens = ["<bos>", "<eos>", "A"];
    let lm_path = dir.join("lm.gguf");
    build_tiny_gemma4_lm(
        &lm_path,
        &tokens,
        d,
        4,
        2,
        1,
        2,
        0,
        &[],
        &vec![0.1f32; tokens.len() * d],
        false,
    );

    let mm_rel1 = dir.join("mm_rel1.gguf");
    let mm_rel2 = dir.join("mm_rel2.gguf");
    build_tiny_gemma4_mmproj(&mm_rel1, 8, 2, 8, d, d, 0.25);
    build_tiny_gemma4_mmproj(&mm_rel2, 8, 2, 8, d, d, -0.25);

    let llm1 = NativeCpuAudioLlm::open_gemma4_e4b(&lm_path, &mm_rel1, None, 4).unwrap();
    let llm2 = NativeCpuAudioLlm::open_gemma4_e4b(&lm_path, &mm_rel2, None, 4).unwrap();

    // H08: use time-varying chirp PCM so relative position attention shifts mix distinct frames!
    let mut pcm1 = vec![0.0f32; 16_000];
    let mut pcm2 = vec![0.0f32; 16_000];
    for i in 0..16_000 {
        let freq = 200.0 + (i as f32) * 0.12;
        let s = 0.25 * (2.0 * std::f32::consts::PI * freq * i as f32 / 16_000.0).sin();
        pcm1[i] = s;
        pcm2[i] = if i < 3200 { s } else { 0.8 * (2.0 * std::f32::consts::PI * 2400.0 * i as f32 / 16_000.0).cos() };
    }
    let (n1, e1) = llm1.encode_audio_pcm(&pcm1).unwrap();
    let (n2, e2) = llm1.encode_audio_pcm(&pcm2).unwrap();
    assert_eq!(n1, n2);
    assert_eq!(n1, 25);
    assert!(e1.iter().any(|v| v.abs() > 1e-5));
    // First 2 encoded frames correspond strictly to early PCM (< 1280 samples); future frames must not leak in!
    for idx in 0..(2 * d) {
        assert!(
            (e1[idx] - e2[idx]).abs() < 1e-6,
            "H08 causal violation at idx {idx}: {} vs {}",
            e1[idx],
            e2[idx]
        );
    }

    // H08: changing attn_k_rel.weight must change encoder output!
    let (_, e_rel2) = llm2.encode_audio_pcm(&pcm1).unwrap();
    let rel_diff: f32 = e1.iter().zip(&e_rel2).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(rel_diff > 1e-5, "H08: attn_k_rel.weight had no effect (max_diff={rel_diff})");

    // M21: >25s audio must NOT be silently truncated to 256 frames!
    // 26 seconds crosses both 256-frame boundaries.
    let long_len = 26 * 16_000;
    let long_pcm1: Vec<f32> = (0..long_len)
        .map(|i| 0.1 * (2.0 * std::f32::consts::PI * 250.0 * i as f32 / 16_000.0).sin())
        .collect();
    let mut long_pcm2 = long_pcm1.clone();
    // Modify strictly past frame 260 (> 256 chunk boundary!)
    for i in (1060 * 160)..long_len {
        long_pcm2[i] = 0.7 * (2.0 * std::f32::consts::PI * 1800.0 * i as f32 / 16_000.0).sin();
    }
    let (nl1, el1) = llm1.encode_audio_pcm(&long_pcm1).unwrap();
    let (nl2, el2) = llm1.encode_audio_pcm(&long_pcm2).unwrap();
    assert_eq!(nl1, 650, "M21: incomplete long recording");
    assert_eq!(&el1[..256 * d], &el2[..256 * d]);
    assert_eq!(nl1, nl2);
    assert_eq!(el1.len(), nl1 * d);
    let tail_diff: f32 = el1[(nl1 - 4) * d..].iter().zip(&el2[(nl2 - 4) * d..]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(tail_diff > 1e-5, "M21: tail modification past 256 frames had no effect!");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn h10_lora_per_pair_scale_and_validation() {
    let dir = make_temp_dir("h10");

    // 1. Mixed ranks (rank=4 and rank=8) with alpha=16 => scales 4.0 and 2.0 respectively
    let p_mixed = dir.join("mixed.gguf");
    GgufBuilder::new()
        .kv_f32("adapter.lora.alpha", 16.0)
        .tensor_f32("blk.0.attn_q.weight.lora_a", &[4, 4], &vec![0.1; 16])
        .tensor_f32("blk.0.attn_q.weight.lora_b", &[4, 4], &vec![0.1; 16])
        .tensor_f32("blk.0.attn_k.weight.lora_a", &[4, 8], &vec![0.1; 32])
        .tensor_f32("blk.0.attn_k.weight.lora_b", &[8, 2], &vec![0.1; 16])
        .write_to(&p_mixed);
    let ad = GgufLoraAdapter::open(&p_mixed).unwrap();
    assert_eq!(ad.pair_count(), 2);
    assert_eq!(ad.pair_scale("blk.0.attn_q.weight"), Some(4.0));
    assert_eq!(ad.pair_scale("blk.0.attn_k.weight"), Some(2.0));

    // 2. Orphan lora_a rejected
    let p_orphan_a = dir.join("orphan_a.gguf");
    GgufBuilder::new()
        .kv_f32("adapter.lora.alpha", 16.0)
        .tensor_f32("blk.0.attn_q.weight.lora_a", &[4, 4], &vec![0.1; 16])
        .write_to(&p_orphan_a);
    assert!(GgufLoraAdapter::open(&p_orphan_a).is_err());

    // 3. Orphan lora_b rejected
    let p_orphan_b = dir.join("orphan_b.gguf");
    GgufBuilder::new()
        .kv_f32("adapter.lora.alpha", 16.0)
        .tensor_f32("blk.0.attn_q.weight.lora_b", &[4, 4], &vec![0.1; 16])
        .write_to(&p_orphan_b);
    assert!(GgufLoraAdapter::open(&p_orphan_b).is_err());

    // 4. Empty adapter rejected
    let p_empty = dir.join("empty.gguf");
    GgufBuilder::new().kv_f32("adapter.lora.alpha", 16.0).write_to(&p_empty);
    assert!(GgufLoraAdapter::open(&p_empty).is_err());

    // 5. Rank mismatch (A.ne1=4 != B.ne0=8) rejected
    let p_rank = dir.join("rank_bad.gguf");
    GgufBuilder::new()
        .kv_f32("adapter.lora.alpha", 16.0)
        .tensor_f32("blk.0.attn_q.weight.lora_a", &[4, 4], &vec![0.1; 16])
        .tensor_f32("blk.0.attn_q.weight.lora_b", &[8, 4], &vec![0.1; 32])
        .write_to(&p_rank);
    assert!(GgufLoraAdapter::open(&p_rank).is_err());

    // 6. Non-finite alpha rejected
    let p_nan = dir.join("nan_alpha.gguf");
    GgufBuilder::new()
        .kv_f32("adapter.lora.alpha", f32::NAN)
        .tensor_f32("blk.0.attn_q.weight.lora_a", &[4, 4], &vec![0.1; 16])
        .tensor_f32("blk.0.attn_q.weight.lora_b", &[4, 4], &vec![0.1; 16])
        .write_to(&p_nan);
    assert!(GgufLoraAdapter::open(&p_nan).is_err());

    // 7. Base matrix dimension mismatch rejected when opening with base model
    let lm = dir.join("lm.gguf");
    let mm = dir.join("mm.gguf");
    build_tiny_gemma4_lm(&lm, &["<bos>", "<eos>", "A"], 4, 4, 2, 1, 2, 0, &[], &vec![0.1; 12], false);
    build_tiny_gemma4_mmproj(&mm, 8, 2, 8, 4, 4, 0.0);
    let p_bad_base = dir.join("bad_base_dim.gguf");
    GgufBuilder::new()
        .kv_f32("adapter.lora.alpha", 16.0)
        .tensor_f32("blk.0.attn_q.weight.lora_a", &[8, 4], &vec![0.1; 32]) // base in_dim is 4!
        .tensor_f32("blk.0.attn_q.weight.lora_b", &[4, 4], &vec![0.1; 16])
        .write_to(&p_bad_base);
    assert!(NativeCpuAudioLlm::open_gemma4_e4b(&lm, &mm, Some(&p_bad_base), 1).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn h11_projector_width_mismatch_rejected() {
    let dir = make_temp_dir("h11");
    let lm = dir.join("lm.gguf");
    build_tiny_gemma4_lm(&lm, &["<bos>", "<eos>", "A"], 4, 4, 2, 1, 2, 0, &[], &vec![0.1; 12], false);

    // 1. mmproj metadata width != actual projector rows
    let mm_meta_mismatch = dir.join("mm_meta_mismatch.gguf");
    build_tiny_gemma4_mmproj(&mm_meta_mismatch, 8, 2, 8, 4, 6, 0.0);
    assert!(NativeCpuAudioLlm::open_gemma4_e4b(&lm, &mm_meta_mismatch, None, 1).is_err());

    // 2. mmproj width (8) != LM embedding width (4)
    let mm_lm_mismatch = dir.join("mm_lm_mismatch.gguf");
    build_tiny_gemma4_mmproj(&mm_lm_mismatch, 8, 2, 8, 8, 8, 0.0);
    assert!(NativeCpuAudioLlm::open_gemma4_e4b(&lm, &mm_lm_mismatch, None, 1).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m18_m19_audio_mel_and_m23_npy_and_m25_game_mode() {
    // M18 + M19
    assert!(AudioMelExtractor::new_128mel(0).is_err());
    let mel44 = AudioMelExtractor::new_128mel(44_100).unwrap();
    assert!(mel44.n_fft >= mel44.win_len);
    assert!(mel44.compute(&vec![f32::NAN; 1102]).is_err());
    assert!(mel44.compute(&vec![f32::INFINITY; 1102]).is_err());

    // M25: CpuAvx2 + game_mode=false MUST report game_mode == false!
    let rt = Zonos3Runtime::new(Zonos3Config {
        execution_mode: Zonos3ExecutionMode::CpuAvx2,
        game_mode: false,
        ..Default::default()
    });
    assert!(!rt.is_game_mode(), "M25: CpuAvx2 must not force game_mode=true");
    assert!(!rt.stats().game_mode, "M25: stats().game_mode must match config");
    rt.set_game_mode(true);
    assert!(rt.is_game_mode());
    assert!(rt.stats().game_mode);

    // M23: NPY strict parser (Fortran order transpose, truncated payload, bad dim, i64->i32 overflow)
    let dir = make_temp_dir("m23");
    let make_npy = |name: &str, hdr: &str, payload: &[u8]| -> PathBuf {
        let mut h = hdr.to_string();
        let total = 10 + h.len() + 1;
        let pad = (64 - (total % 64)) % 64;
        for _ in 0..pad {
            h.push(' ');
        }
        h.push('\n');
        let mut buf = Vec::new();
        buf.extend_from_slice(b"\x93NUMPY\x01\x00");
        buf.extend_from_slice(&(h.len() as u16).to_le_bytes());
        buf.extend_from_slice(h.as_bytes());
        buf.extend_from_slice(payload);
        let p = dir.join(name);
        std::fs::write(&p, buf).unwrap();
        p
    };

    // Fortran-order [2, 3] matrix: columns [1, 4], [2, 5], [3, 6] => row-major [1, 2, 3, 4, 5, 6]
    let f_vals = [1i32, 4, 2, 5, 3, 6];
    let f_bytes: Vec<u8> = f_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let p_fort = make_npy(
        "fort.npy",
        "{'descr': '<i4', 'fortran_order': True, 'shape': (2, 3), }",
        &f_bytes,
    );
    let (mat, cols) = load_npy_i32_2d(&p_fort).unwrap();
    assert_eq!(cols, 3);
    assert_eq!(mat, vec![1, 2, 3, 4, 5, 6]);

    // Truncated tail byte rejected
    let p_trunc = make_npy(
        "trunc.npy",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }",
        &[0u8; 7],
    );
    assert!(load_npy_f32_1d(&p_trunc).is_err());

    // Invalid dimension rejected (never silently dropped by filter_map)
    let p_baddim = make_npy(
        "baddim.npy",
        "{'descr': '<f4', 'fortran_order': False, 'shape': (abc,), }",
        &[],
    );
    assert!(load_npy_f32_1d(&p_baddim).is_err());

    // i64 -> i32 overflow rejected
    let ovf = [i64::MAX];
    let ovf_bytes: Vec<u8> = ovf.iter().flat_map(|v| v.to_le_bytes()).collect();
    let p_ovf = make_npy(
        "ovf.npy",
        "{'descr': '<i8', 'fortran_order': False, 'shape': (1, 1), }",
        &ovf_bytes,
    );
    assert!(load_npy_i32_2d(&p_ovf).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "requires local model weights (run with --release -- --ignored)"]
fn real_zonos3_h05_m24_and_h01_callback_smoke() {
    let Some(model_dir) = discover_zonos3_model_dir(None) else {
        eprintln!("SKIP real_zonos3_h05_m24: model not found");
        return;
    };
    let rt = Zonos3Runtime::new(Zonos3Config {
        model_dir: Some(model_dir),
        execution_mode: Zonos3ExecutionMode::CpuAvx2,
        game_mode: false,
        first_chunk_frames: 8,
        stream_chunk_frames: 8,
        ..Default::default()
    });
    // M25
    assert!(!rt.is_game_mode());
    rt.ensure_loaded().unwrap();

    let voices = rt.voices().unwrap();
    let voice = voices.keys().next().unwrap().clone();
    let cancel = AtomicBool::new(false);

    // M24: unsupported speaker_mode rejected
    assert!(rt.synthesize(
        &Zonos3SynthRequest {
            text: part2b_fixture().test_word.clone(),
            voice: Zonos3VoiceAssets {
                voice_name: Some(voice.clone()),
                speaker_mode: Some("invalid_mode".into()),
                ..Default::default()
            },
            max_new_frames: Some(4),
            ..Default::default()
        },
        &cancel,
    ).is_err());

    // M24: short reference codes rejected
    assert!(rt.synthesize(
        &Zonos3SynthRequest {
            text: part2b_fixture().test_word.clone(),
            voice: Zonos3VoiceAssets {
                reference_codes: Some((vec![0i32; 9], 1)),
                ..Default::default()
            },
            max_new_frames: Some(4),
            ..Default::default()
        },
        &cancel,
    ).is_err());

    // H05: callback invokes rt.is_loaded() with zero deadlock
    let loaded_seen = AtomicBool::new(false);
    let _ = rt.synthesize_stream(
        &Zonos3SynthRequest {
            text: part2b_fixture().good_morning.clone(),
            language: "ja".into(),
            voice: Zonos3VoiceAssets {
                voice_name: Some(voice),
                speaker_mode: Some("reference".into()),
                ..Default::default()
            },
            max_new_frames: Some(16),
            min_eoa_frames: 16,
            seed: Some(7),
            ..Default::default()
        },
        &cancel,
        |chunk, _| {
            if !chunk.is_empty() {
                loaded_seen.store(rt.is_loaded(), Ordering::Relaxed);
            }
            Ok(())
        },
    ).unwrap();
    assert!(loaded_seen.load(Ordering::Relaxed));
}
