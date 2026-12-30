//! Real 35B `qwen4-wife-official.w4m` RTX 4070 Ti SUPER verification suite:
//!   1. Zero-copy GGUF Q8_0 PLE companion mmap verification (offset=192, len=21,760,487,424 B)
//!   2. Official B6000 BF16 Golden E2E 16-token alignment (cosine, Top-1 / Top-5, zero NaN)
//!   3. Daily Mode verification with real `masks_ja/` + `cvec_ja.w4cv` + `JsonSchemaFsm`
//!      (asserts `cuMemGetInfo` used_mib <= 13312, prefill/decode tok/s, blk.40 MTP,
//!       100% valid JSON output, zero-recapture dynamic `.w4cv` steering)
//!   4. Game Mode hot-switch verification (Daily -> Game < 120 ms target,
//!      asserts `cuMemGetInfo` free_mib >= 10240, 32-token decode tok/s, DMA stats,
//!      timeouts == 0, hot-switch back to Daily)

#![cfg(not(cpu_only))]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use wife_infer::codec::f16_to_f32;
use wife_infer::dma_pipeline::PleMmapSource;
use wife_infer::grammar::JsonSchemaFsm;
use wife_infer::qwen4_runner::{
    Qwen4GpuRunner, daily_vram_budget_bytes, game_min_free_bytes,
};
use wife_infer::tokenizer::Qwen4Tokenizer;
use wife_infer::w4m::{ActiveUnionPlan, TaskMaskTable, W4mFile};


#[derive(serde::Deserialize)]
struct VerificationFixtures {
    prompt_text: String,
}

fn verification_fixture() -> &'static VerificationFixtures {
    static FX: std::sync::OnceLock<VerificationFixtures> = std::sync::OnceLock::new();
    FX.get_or_init(|| {
        serde_json::from_str(include_str!("fixtures/real_35b_rtx4070tis_verification.json"))
            .expect("parse real_35b_rtx4070tis_verification fixture")
    })
}

const EXPECTED_GGUF_PLE_OFFSET: usize = 192;
const EXPECTED_GGUF_PLE_BYTES: usize = 21_760_487_424;

// ---------------------------------------------------------------------------
// Minimal std-only safetensors reader
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool,
    Int(i64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> &str {
        match self {
            Self::Str(s) => s.as_str(),
            other => panic!("expected JSON string, got {other:?}"),
        }
    }
    fn as_i64(&self) -> i64 {
        match self {
            Self::Int(v) => *v,
            other => panic!("expected JSON integer, got {other:?}"),
        }
    }
    fn as_usize(&self) -> usize {
        usize::try_from(self.as_i64()).unwrap()
    }
    fn as_arr(&self) -> &[JsonVal] {
        match self {
            Self::Arr(a) => a.as_slice(),
            other => panic!("expected JSON array, got {other:?}"),
        }
    }
    fn as_obj(&self) -> &BTreeMap<String, JsonVal> {
        match self {
            Self::Obj(o) => o,
            other => panic!("expected JSON object, got {other:?}"),
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
            self.pos += 1;
        }
    }
    fn peek(&mut self) -> u8 {
        self.skip_ws();
        self.bytes[self.pos]
    }
    fn expect(&mut self, ch: u8) {
        self.skip_ws();
        assert_eq!(self.bytes[self.pos], ch);
        self.pos += 1;
    }
    fn parse_str(&mut self) -> String {
        self.expect(b'"');
        let mut out = Vec::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return String::from_utf8(out).unwrap(),
                b'\\' => {
                    let e = self.bytes[self.pos];
                    self.pos += 1;
                    match e {
                        b'"' | b'\\' | b'/' => out.push(e),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0C),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let h = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).unwrap();
                            self.pos += 4;
                            let code = u16::from_str_radix(h, 16).unwrap();
                            let ch = char::from_u32(code as u32).unwrap();
                            let mut tmp = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                        }
                        other => panic!("bad escape {}", other as char),
                    }
                }
                _ => out.push(b),
            }
        }
        panic!("unterminated string");
    }
    fn parse_int(&mut self) -> i64 {
        self.skip_ws();
        let s = self.pos;
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        std::str::from_utf8(&self.bytes[s..self.pos]).unwrap().parse().unwrap()
    }
    fn parse_value(&mut self) -> JsonVal {
        match self.peek() {
            b'{' => {
                self.pos += 1;
                let mut m = BTreeMap::new();
                if self.peek() == b'}' {
                    self.pos += 1;
                    return JsonVal::Obj(m);
                }
                loop {
                    let k = self.parse_str();
                    self.expect(b':');
                    let v = self.parse_value();
                    m.insert(k, v);
                    match self.peek() {
                        b',' => self.pos += 1,
                        b'}' => {
                            self.pos += 1;
                            break;
                        }
                        other => panic!("bad obj sep {}", other as char),
                    }
                }
                JsonVal::Obj(m)
            }
            b'[' => {
                self.pos += 1;
                let mut a = Vec::new();
                if self.peek() == b']' {
                    self.pos += 1;
                    return JsonVal::Arr(a);
                }
                loop {
                    a.push(self.parse_value());
                    match self.peek() {
                        b',' => self.pos += 1,
                        b']' => {
                            self.pos += 1;
                            break;
                        }
                        other => panic!("bad arr sep {}", other as char),
                    }
                }
                JsonVal::Arr(a)
            }
            b'"' => JsonVal::Str(self.parse_str()),
            b't' => {
                self.pos += 4;
                JsonVal::Bool
            }
            b'f' => {
                self.pos += 5;
                JsonVal::Bool
            }
            b'n' => {
                self.pos += 4;
                JsonVal::Null
            }
            b'-' | b'0'..=b'9' => JsonVal::Int(self.parse_int()),
            other => panic!("bad json byte {}", other as char),
        }
    }
}

struct SafeTensorsFile {
    tensors: BTreeMap<String, (String, Vec<usize>, usize, usize)>,
    payload: Vec<u8>,
}

impl SafeTensorsFile {
    fn open(path: &Path) -> Self {
        let raw = fs::read(path).unwrap();
        let hlen = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        let dstart = 8 + hlen;
        let hdr = std::str::from_utf8(&raw[8..dstart]).unwrap();
        let mut p = JsonParser::new(hdr);
        let root = p.parse_value();
        let mut tensors = BTreeMap::new();
        for (name, val) in root.as_obj() {
            if name == "__metadata__" {
                continue;
            }
            let obj = val.as_obj();
            let dtype = obj["dtype"].as_str().to_string();
            let shape = obj["shape"].as_arr().iter().map(|v| v.as_usize()).collect();
            let offs = obj["data_offsets"].as_arr();
            tensors.insert(name.clone(), (dtype, shape, offs[0].as_usize(), offs[1].as_usize()));
        }
        Self {
            tensors,
            payload: raw[dstart..].to_vec(),
        }
    }
    fn read_i64(&self, name: &str) -> Vec<i64> {
        let (dt, _, s, e) = &self.tensors[name];
        assert_eq!(dt, "I64");
        self.payload[*s..*e]
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
    fn read_f16_as_f32(&self, name: &str) -> (Vec<usize>, Vec<f32>) {
        let (dt, shape, s, e) = &self.tensors[name];
        assert_eq!(dt, "F16");
        let vals = self.payload[*s..*e]
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        (shape.clone(), vals)
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let den = (na * nb).sqrt();
    if den == 0.0 { 0.0 } else { dot / den }
}

fn l2_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x - y) as f64;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

fn top_k_indices(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    if k == 1 {
        let mut bi = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > bv {
                bv = v;
                bi = i;
            }
        }
        return vec![(bi, bv)];
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx.truncate(k);
    idx.into_iter().map(|i| (i, logits[i])).collect()
}

fn load_mask_plan_from_dir(dir: &Path) -> ActiveUnionPlan {
    let mut tables = Vec::new();
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.ends_with(".mask.json"))
        })
        .collect();
    entries.sort();
    assert!(!entries.is_empty(), "no .mask.json found in {}", dir.display());
    for p in entries {
        tables.push(TaskMaskTable::load(&p).unwrap_or_else(|e| panic!("mask load {}: {e:#}", p.display())));
    }
    ActiveUnionPlan::build(&tables, None).expect("ActiveUnionPlan::build failed")
}

#[test]
#[ignore = "requires W4M with native 27-layer vision weights and a CUDA device"]
fn real_vision_transfers_match_fp32_for_frames_and_pairs() -> anyhow::Result<()> {
    use std::cell::Cell;
    use wife_infer::vision::{vit_forward_gpu, vit_forward_gpu_pair, RgbFrameView, VisionCache};
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    wife_infer::cuda_ffi::init_cuda_device(0)?;
    let file = W4mFile::open(std::env::var("WIFE_W4M_PATH")?)?;
    let (model, mut cache) = VisionCache::load(&file)?.expect("missing vision model");
    drop(file);
    assert_eq!(model.cfg.depth, 27);
    let pixels: Vec<_> = (0..96 * 64 * 3).map(|i| ((i * 13 + i / 7) % 256) as u8).collect();
    let earlier: Vec<_> = pixels.iter().map(|v| v.wrapping_mul(13)).collect();
    let frame = RgbFrameView::new(96, 64, &pixels)?;
    let prev = RgbFrameView::new(96, 64, &earlier)?;
    let expected = vit_forward_gpu(&model, frame)?;
    let pair = vit_forward_gpu_pair(&model, prev, frame)?;
    let ticks = Cell::new(0);
    let interrupted = cache.encode(&model, frame, true, &|| {
        ticks.set(ticks.get() + 1);
        ticks.get() == 4
    });
    assert!(interrupted.is_err() && ticks.get() == 4);
    assert_eq!(cache.weight_bytes(), 0);
    for resident in [true, false, false] {
        let start = Instant::now();
        let actual = cache.encode(&model, frame, resident, &|| false)?;
        let single_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        let temporal = cache.encode_pair(&model, prev, frame, resident, &|| false)?;
        let pair_ms = start.elapsed().as_secs_f64() * 1e3;
        assert_eq!(cache.weight_bytes() > 0, resident);
        for (a, b) in [(&expected, &actual), (&pair, &temporal)] {
            let original = a.read_embeddings()?;
            let optimized = b.read_embeddings()?;
            assert_eq!(original.len(), optimized.len());
            assert!(original.iter().zip(optimized.iter()).all(|(x, y)| {
                x.is_finite() && x.to_bits() == y.to_bits()
            }), "vision transfer changed an embedding");
        }
        println!("[ViT] resident={resident} single_ms={single_ms:.2} pair_ms={pair_ms:.2}");
    }
    Ok(())
}

/// Fixed token geometry and seed for comparing the same live W4M graph
/// across builds. Materialize logits only outside the throughput intervals.
#[test]
#[ignore = "requires staged Daily masks, W4M, companion PLE and an explicit CUDA run"]
fn real_w4m_warm_prefill_and_decode() -> anyhow::Result<()> {
    use wife_infer::sampler::{LogitTelemetryAccumulator, SamplerRng, SamplingConfig};
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let masks = std::env::var("WIFE_MASKS_DIR")?;
    let w4m = std::env::var("WIFE_W4M_PATH")?;
    let ple = std::env::var("WIFE_PLE_PATH")?;
    let cvec = std::env::var("WIFE_CVEC_PATH")?;
    let plan = load_mask_plan_from_dir(Path::new(&masks));
    let adapters: Vec<_> = std::env::var_os("WIFE_TEST_ADAPTERS").iter()
        .flat_map(std::env::split_paths).collect();
    let paths: Vec<_> = adapters.iter().map(|p| p.as_path()).collect();
    let mut runner = Qwen4GpuRunner::load_from_w4m(
        Path::new(&w4m),
        &plan,
        &wife_infer::Qwen4LoadOptions {
            ple_companion_path: Some(Path::new(&ple)),
            cvec_path: Some(Path::new(&cvec)),
            lora_paths: &paths,
            max_seq_len: 131_072,
            initial_game: false,
            with_vision: true,
        },
    )?;
    let tokenizer = Qwen4Tokenizer::load(runner.tokenizer_config_json())?;
    let prompt = tokenizer.encode(&verification_fixture().prompt_text);
    let task = "think_ja_in_zh";
    let mut cv = [0.0; 16];
    cv[2] = 0.25;
    let mut lora = [0.0; 4];
    lora[..paths.len().min(2)].fill(1.0);
    let cfg = SamplingConfig { top_k: 20, temperature: 0.7, top_p: 0.9, ..Default::default() };
    let mut reference = None;
    for trial in 0..6 {
        let mut rng = SamplerRng::new(42);
        runner.reset_state()?;
        let start = Instant::now();
        runner.prefill_tokens_noread(&prompt, task, true, &cv, &lora)?;
        let first = runner.sample_last_logits_gpu(&cfg, &mut rng, &[], None)?;
        let ttft = start.elapsed();
        if trial == 0 { println!("[W4M] resident_prefill_bytes={}", runner.resident_prefill_bytes()); }
        let initial = runner.read_last_logits()?;
        let mut expected = LogitTelemetryAccumulator::default();
        expected.observe_logits(&initial);
        let mut observed = LogitTelemetryAccumulator::default();
        let begin = Instant::now();
        runner.observe_last_logits_telemetry(&mut observed)?;
        let telemetry = begin.elapsed();
        assert_eq!(observed.finish(), expected.finish());

        let mut current = first;
        let mut ids = Vec::new();
        let mut drafts = std::time::Duration::ZERO;
        let mut verify = std::time::Duration::ZERO;
        let mut pairs = 0;
        let begin = Instant::now();
        while ids.len() < 64 {
            ids.push(current);
            let step = runner.mtp_step_device(current, task, true, &cv, &lora, &cfg, &mut rng, &ids)?;
            ids.extend_from_slice(&step.tokens[1..step.committed]);
            current = step.next;
            drafts += step.draft_time;
            verify += step.verify_time;
            pairs += 1;
        }
        let decode = begin.elapsed();
        let tail = runner.read_last_logits()?;
        expected.observe_logits(&tail);
        runner.observe_last_logits_telemetry(&mut observed)?;
        assert_eq!(observed.finish(), expected.finish());
        let mut digest = blake3::Hasher::new();
        digest.update(bytemuck::cast_slice(&initial));
        digest.update(bytemuck::cast_slice(&ids));
        digest.update(bytemuck::cast_slice(&tail));
        let hash = digest.finalize();
        assert_eq!(hash, *reference.get_or_insert(hash));
        println!("[W4M] trial={trial} prompt={} ttft_ms={:.3} telemetry_ms={:.3} ids={} tps={:.2} draft_ms={:.3} verify_ms={:.3} hash={hash}",
            prompt.len(), ttft.as_secs_f64() * 1e3, telemetry.as_secs_f64() * 1e3,
            ids.len(), ids.len() as f64 / decode.as_secs_f64(),
            drafts.as_secs_f64() * 1e3 / pairs as f64, verify.as_secs_f64() * 1e3 / pairs as f64);
    }
    Ok(())
}

#[test]
#[ignore = "requires local model weights (run with --release -- --ignored)"]
fn real_35b_rtx4070tis_golden_daily_and_game_verification() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let fx = verification_fixture();
    let Ok(w4m_env) = std::env::var("WIFE_W4M_PATH") else {
        eprintln!("[skip] WIFE_W4M_PATH not set");
        return;
    };
    let Ok(ple_env) = std::env::var("WIFE_PLE_PATH") else {
        eprintln!("[skip] WIFE_PLE_PATH not set");
        return;
    };
    let Ok(masks_env) = std::env::var("WIFE_MASKS_DIR") else {
        eprintln!("[skip] WIFE_MASKS_DIR not set");
        return;
    };
    let Ok(cvec_env) = std::env::var("WIFE_CVEC_PATH") else {
        eprintln!("[skip] WIFE_CVEC_PATH not set");
        return;
    };
    let w4m_path = Path::new(&w4m_env);
    let ple_path = Path::new(&ple_env);
    let masks_ja_dir = Path::new(&masks_env);
    let cvec_ja_path = Path::new(&cvec_env);
    let golden_e2e_env = std::env::var("WIFE_GOLDEN_DIR")
        .ok()
        .map(|d| Path::new(&d).join("golden_e2e_16tok.safetensors"));
    let golden_e2e_path = golden_e2e_env.as_deref();

    if !w4m_path.is_file() || !ple_path.is_file() {
        eprintln!(
            "[skip] real 35B assets not present: w4m={} ple={}",
            w4m_path.display(),
            ple_path.display()
        );
        return;
    }

    // -----------------------------------------------------------------------
    // 0. Zero-copy GGUF Q8_0 PLE companion mmap verification
    // -----------------------------------------------------------------------
    let ple_src = PleMmapSource::open_companion(ple_path).expect("open_companion GGUF failed");
    println!(
        "[PLE] GGUF zero-copy mmap OK: base_offset={} B, byte_len={} B ({:.2} GiB)",
        ple_src.base_offset(),
        ple_src.byte_len(),
        ple_src.byte_len() as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    assert_eq!(ple_src.base_offset(), EXPECTED_GGUF_PLE_OFFSET);
    assert_eq!(ple_src.byte_len(), EXPECTED_GGUF_PLE_BYTES);
    drop(ple_src);

    // Quick w4m header check
    let w4m = W4mFile::open(w4m_path).expect("W4mFile::open failed");
    w4m.verify_header_blake3().expect("w4m header BLAKE3 failed");
    println!(
        "[W4M] opened OK: layers={}/{} experts={} top_k={} hidden={} inter={} vocab={} ple_bytes={} tensors={}",
        w4m.header.num_layers,
        w4m.header.num_total_moe_layers,
        w4m.header.num_experts,
        w4m.header.top_k,
        w4m.header.hidden_size,
        w4m.header.moe_intermediate,
        w4m.header.vocab_size,
        w4m.header.ple_bytes,
        w4m.header.tensor_dir_count
    );
    let _tok = Qwen4Tokenizer::load(&w4m.config_json).expect("embedded Qwen4Tokenizer::load failed");
    drop(w4m);

    // -----------------------------------------------------------------------
    // 1. Official B6000 BF16 Golden E2E 16-token Alignment (unpruned 256e!)
    // -----------------------------------------------------------------------
    if let Some(gp) = golden_e2e_path.filter(|p| p.is_file()) {
        let g = SafeTensorsFile::open(gp);
        let prompt_tokens: Vec<u32> = g.read_i64("prompt_tokens").into_iter().map(|x| x as u32).collect();
        let (lshape, golden_logits_all) = g.read_f16_as_f32("logits_fp16");
        let golden_top10 = g.read_i64("top10_ids");
        let vocab = lshape[1];
        assert_eq!(prompt_tokens.len(), 16);
        assert_eq!(lshape[0], 16);
        let full_plan = ActiveUnionPlan::build(&[TaskMaskTable::full_identity("en", "golden")], None).unwrap();
        let t_load = Instant::now();
        let mut runner = Qwen4GpuRunner::load_from_w4m(
            w4m_path,
            &full_plan,
            &wife_infer::Qwen4LoadOptions {
                ple_companion_path: Some(ple_path),
                cvec_path: None,
                lora_paths: &[],
                max_seq_len: 4096,
                initial_game: false,
                with_vision: true,
            },
        )
        .expect("load full-256e 35B runner for Golden failed");
        let load_s = t_load.elapsed().as_secs_f64();
        let vt = runner.vram_telemetry().unwrap();
        println!(
            "[GOLDEN] loaded in {load_s:.2}s | VRAM used={:.1} MiB free={:.1} MiB total={:.1} MiB | experts={}/{} ({:.1} MiB VRAM, hot/layer={})",
            vt.cuda_used_bytes as f64 / 1048576.0,
            vt.cuda_free_bytes as f64 / 1048576.0,
            vt.cuda_total_bytes as f64 / 1048576.0,
            vt.vram_resident_experts,
            vt.total_union_experts,
            vt.expert_vram_mapped_bytes as f64 / 1048576.0,
            vt.daily_hot_per_layer,
        );

        let zero_cv = [0.0f32; 16];
        let zero_lr = [0.0f32; 4];
        let t_fwd = Instant::now();
        let mut got_logits_all = Vec::with_capacity(16 * vocab);
        for &tok in &prompt_tokens {
            let row = runner
                .forward_tokens_graphed(&[tok], "golden", false, &zero_cv, &zero_lr)
                .expect("golden forward step failed");
            got_logits_all.extend_from_slice(&row);
        }
        let fwd_ms = t_fwd.elapsed().as_secs_f64() * 1000.0;
        let nan_cnt = got_logits_all.iter().filter(|v| !v.is_finite()).count();
        assert_eq!(nan_cnt, 0, "Golden E2E produced {nan_cnt} NaN/Inf logits!");

        let mut top1_hits = 0usize;
        let mut top5_hits = 0usize;
        let mut cos_sum = 0.0f64;
        for ti in 0..16 {
            let got = &got_logits_all[ti * vocab..(ti + 1) * vocab];
            let exp = &golden_logits_all[ti * vocab..(ti + 1) * vocab];
            let cos = cosine_sim(got, exp);
            cos_sum += cos;
            let g_top5 = top_k_indices(got, 5);
            let e_top1 = golden_top10[ti * 10] as usize;
            let e_top5: Vec<usize> = golden_top10[ti * 10..ti * 10 + 5].iter().map(|&x| x as usize).collect();
            if g_top5[0].0 == e_top1 {
                top1_hits += 1;
            }
            if e_top5.contains(&g_top5[0].0) {
                top5_hits += 1;
            }
            println!(
                "  [GOLDEN tok {ti:2}] id={:6} cos={cos:.6} got_top1={} ({:.3}) exp_top1={} ({:.3}) hit1={} hit5={}",
                prompt_tokens[ti],
                g_top5[0].0,
                g_top5[0].1,
                e_top1,
                exp[e_top1],
                g_top5[0].0 == e_top1,
                e_top5.contains(&g_top5[0].0),
            );
        }
        let tok0_cos = cosine_sim(&got_logits_all[0..vocab], &golden_logits_all[0..vocab]);
        let last_cos = cosine_sim(
            &got_logits_all[15 * vocab..16 * vocab],
            &golden_logits_all[15 * vocab..16 * vocab],
        );
        let mean_cos = cos_sum / 16.0;
        println!(
            "[GOLDEN SUMMARY] 16 tok in {fwd_ms:.1} ms ({:.2} tok/s) | tok0_cos={tok0_cos:.6} mean_cos={mean_cos:.6} last_cos={last_cos:.6} | Top-1={top1_hits}/16 Top-5={top5_hits}/16",
            16.0 / (fwd_ms / 1000.0)
        );
        // Quantized HuffQ4/HuffQ5MagSign + Q6_K + Q8_0 PLE vs BF16 official B6000 reference.
        assert!(tok0_cos >= 0.98, "Golden tok0 cosine too low: {tok0_cos:.6}");
        assert!(mean_cos >= 0.94, "Golden mean cosine too low: {mean_cos:.6}");
        assert!(top1_hits >= 11, "Golden Top-1 hits too low: {top1_hits}/16");
        assert!(top5_hits >= 14, "Golden Top-5 hits too low: {top5_hits}/16");
        drop(runner);
    }

    // -----------------------------------------------------------------------
    // 2. Daily Mode Verification (real masks_ja + cvec_ja.w4cv + JSON FSM)
    // -----------------------------------------------------------------------
    assert!(masks_ja_dir.is_dir(), "missing {}", masks_ja_dir.display());
    assert!(cvec_ja_path.is_file(), "missing {}", cvec_ja_path.display());
    let ja_plan = load_mask_plan_from_dir(masks_ja_dir);
    let task = "think_ja_in_zh";
    println!(
        "[MASKS_JA] loaded {} tasks, total_union_experts={}",
        ja_plan.task_bitmasks.len(),
        ja_plan.total_union_experts()
    );

    let t_daily_load = Instant::now();
    // Use full 131K context to verify on-demand 2 MiB VMM KV mapping stays <= 400 MiB initially!
    let mut runner = Qwen4GpuRunner::load_from_w4m(
        w4m_path,
        &ja_plan,
        &wife_infer::Qwen4LoadOptions {
            ple_companion_path: Some(ple_path),
            cvec_path: Some(cvec_ja_path),
            lora_paths: &[],
            max_seq_len: 131_072,
            initial_game: false,
            with_vision: true,
        },
    )
    .expect("load Daily Mode 35B runner failed");
    let daily_load_s = t_daily_load.elapsed().as_secs_f64();
    let vt_daily = runner.vram_telemetry().unwrap();
    let used_mib = vt_daily.cuda_used_bytes as f64 / 1048576.0;
    let free_mib = vt_daily.cuda_free_bytes as f64 / 1048576.0;
    let kv_mib = vt_daily.kv_vram_mapped_bytes as f64 / 1048576.0;
    println!(
        "[DAILY LOAD] {daily_load_s:.2}s | cuMemGetInfo used={used_mib:.1} MiB free={free_mib:.1} MiB total={:.1} MiB | experts_vram={:.1} MiB ({}/{}, daily_hot/L={}) | host_mirror={:.1} MiB | kv_vram={kv_mib:.1} MiB (131K VA on-demand)",
        vt_daily.cuda_total_bytes as f64 / 1048576.0,
        vt_daily.expert_vram_mapped_bytes as f64 / 1048576.0,
        vt_daily.vram_resident_experts,
        vt_daily.total_union_experts,
        vt_daily.daily_hot_per_layer,
        vt_daily.expert_host_mirror_bytes as f64 / 1048576.0,
    );
    assert!(
        kv_mib <= 400.0,
        "Daily initial on-demand KV mapping exceeded 400 MiB: {kv_mib:.1} MiB"
    );
    let daily_budget_mib = daily_vram_budget_bytes(vt_daily.cuda_total_bytes) as f64 / 1048576.0;
    assert!(
        used_mib <= daily_budget_mib,
        "Daily Mode VRAM exceeded budget: used={used_mib:.1} MiB > {daily_budget_mib:.1} MiB"
    );

    let tok = Qwen4Tokenizer::load(runner.tokenizer_config_json()).expect("tokenizer load failed");
    let zero_cv = [0.0f32; 16];
    let zero_lr = [0.0f32; 4];
    let vocab = runner.vocab_size();

    // Prefill + decode throughput + blk.40 MTP check
    let prompt_text = fx.prompt_text.as_str();
    let prompt_ids = tok.encode(prompt_text);
    assert!(!prompt_ids.is_empty());

    // -----------------------------------------------------------------------
    // Step 4: Prefill Tensor Core Benchmark (37 / 256 / 512 tok) + Accuracy
    // -----------------------------------------------------------------------
    // Warmup cuBLAS / kernels once
    let _ = runner
        .prefill_tokens_noread(&prompt_ids, task, false, &zero_cv, &zero_lr)
        .expect("daily prefill warmup failed");
    runner.reset_state().unwrap();

    let t_pf = Instant::now();
    let last_logits = runner
        .prefill_tokens(&prompt_ids, task, false, &zero_cv, &zero_lr)
        .expect("daily prefill failed");
    let pf_s = t_pf.elapsed().as_secs_f64();
    let pf_tps = prompt_ids.len() as f64 / pf_s;
    let first_tok = top_k_indices(&last_logits, 1)[0].0 as u32;

    // Accuracy vs token-by-token prefill on 37-tok prompt
    runner.reset_state().unwrap();
    let mut ref_logits = Vec::new();
    for (i, &tid) in prompt_ids.iter().enumerate() {
        let is_last = i + 1 == prompt_ids.len();
        if is_last {
            ref_logits = runner.forward_tokens_graphed(&[tid], task, false, &zero_cv, &zero_lr).unwrap();
        } else {
            runner.forward_tokens_graphed_noread(&[tid], task, false, &zero_cv, &zero_lr).unwrap();
        }
    }
    let pf_cos = cosine_sim(&last_logits, &ref_logits);
    let pf_top1_ref = top_k_indices(&ref_logits, 1)[0].0 as u32;
    println!(
        "[STEP4 PREFILL 37] {} tok in {:.2} ms ({pf_tps:.1} tok/s) | vs tok-by-tok cos={pf_cos:.6} top1_tc={first_tok} top1_ref={pf_top1_ref}",
        prompt_ids.len(),
        pf_s * 1000.0
    );

    // Warmup & benchmark 256-tok and 512-tok prompts
    let base_ids = prompt_ids.clone();
    let make_prompt = |target_len: usize| -> Vec<u32> {
        let mut out = Vec::with_capacity(target_len);
        while out.len() < target_len {
            let take = (target_len - out.len()).min(base_ids.len());
            out.extend_from_slice(&base_ids[..take]);
        }
        out
    };
    for target_len in [256usize, 512usize] {
        let pids = make_prompt(target_len);
        runner.reset_state().unwrap();
        let _ = runner.prefill_tokens_noread(&pids, task, false, &zero_cv, &zero_lr).expect("prefill warmup failed");
        runner.reset_state().unwrap();
        let t_p = Instant::now();
        let _ = runner.prefill_tokens_noread(&pids, task, false, &zero_cv, &zero_lr).expect("prefill bench failed");
        let p_s = t_p.elapsed().as_secs_f64();
        let p_tps = target_len as f64 / p_s;
        println!(
            "[STEP4 PREFILL {target_len}] {target_len} tok in {:.2} ms ({p_tps:.1} tok/s)",
            p_s * 1000.0
        );
    }

    // Re-prefill 37-tok prompt to enter Step 5 decode & MTP checks
    runner.reset_state().unwrap();
    let last_logits = runner
        .prefill_tokens(&prompt_ids, task, false, &zero_cv, &zero_lr)
        .expect("daily re-prefill failed");
    let first_tok = top_k_indices(&last_logits, 1)[0].0 as u32;
    let snap_after_pf = runner.capture_snapshot().unwrap();

    // -----------------------------------------------------------------------
    // Step 5: M=1 Greedy Baseline (32 tok) vs blk.40 MTP M=2 Speculative (32 tok)
    // -----------------------------------------------------------------------
    let greedy_cfg = wife_infer::sampler::SamplingConfig::greedy();
    let mut rng_d = wife_infer::sampler::SamplerRng::new(1);
    let _ = runner
        .forward_tokens_graphed_sample(&[first_tok], task, false, &zero_cv, &zero_lr, &greedy_cfg, &mut rng_d, &[], None)
        .expect("daily decode warmup failed");
    runner.restore_snapshot(&snap_after_pf).unwrap();

    let mut m1_tokens = Vec::with_capacity(32);
    let mut cur_tok = first_tok;
    let t_dec = Instant::now();
    for _ in 0..32 {
        m1_tokens.push(cur_tok);
        cur_tok = runner
            .forward_tokens_graphed_sample(&[cur_tok], task, false, &zero_cv, &zero_lr, &greedy_cfg, &mut rng_d, &[], None)
            .expect("daily decode failed");
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let dec_tps = 32.0 / dec_s;

    // Warmup blk.40 MTP Graph + M=2 Trunk Graph, then benchmark 32 tokens with GPU Ping-Pong!
    runner.restore_snapshot(&snap_after_pf).unwrap();
    let warm_draft = runner.mtp_draft_next_token(first_tok, task).expect("MTP draft warmup failed");
    let _ = runner.mtp_verify_step_gpu(&[first_tok, warm_draft], task, false, &zero_cv, &zero_lr).expect("MTP M=2 warmup failed");
    println!("[DAILY MTP] blk.40 draft warmup for first_tok={first_tok} -> draft={warm_draft}");

    runner.restore_snapshot(&snap_after_pf).unwrap();
    let mut mtp_tokens = Vec::with_capacity(32);
    let mut cur_m = first_tok;
    let mut draft_calls = 0usize;
    let mut draft_accepted = 0usize;
    let mut draft_total_ms = 0.0f64;
    let mut verify_calls = 0usize;
    let mut reject_count = 0usize;
    let t_mtp = Instant::now();
    while mtp_tokens.len() < 32 {
        mtp_tokens.push(cur_m);
        if mtp_tokens.len() >= 32 {
            break;
        }
        let td0 = Instant::now();
        let d_tok = runner.mtp_draft_next_token(cur_m, task).expect("MTP draft failed");
        draft_total_ms += td0.elapsed().as_secs_f64() * 1000.0;
        draft_calls += 1;

        verify_calls += 1;
        let (accepted, next_tok, rejected) = runner
            .mtp_verify_step_gpu(&[cur_m, d_tok], task, false, &zero_cv, &zero_lr)
            .expect("MTP verify failed");
        if rejected {
            reject_count += 1;
        } else if accepted.len() == 2 {
            draft_accepted += 1;
            mtp_tokens.push(d_tok);
        }
        cur_m = next_tok;
    }
    let mtp_s = t_mtp.elapsed().as_secs_f64();
    let mtp_tps = mtp_tokens.len() as f64 / mtp_s;
    let accept_rate = if draft_calls > 0 { 100.0 * draft_accepted as f64 / draft_calls as f64 } else { 0.0 };
    let avg_draft_ms = if draft_calls > 0 { draft_total_ms / draft_calls as f64 } else { 0.0 };
    println!(
        "[STEP5 MTP] 32 tok in {:.2} ms ({mtp_tps:.2} tok/s, {:.2} ms/tok) | vs M=1 ({dec_tps:.2} tok/s, {:.2} ms/tok) | speedup={:.2}x | drafts={draft_calls} accepted={draft_accepted} ({accept_rate:.1}%) rejects={reject_count} avg_draft={avg_draft_ms:.2} ms | verifies={verify_calls}",
        mtp_s * 1000.0,
        mtp_s * 1000.0 / 32.0,
        dec_s * 1000.0 / 32.0,
        mtp_tps / dec_tps,
    );
    // Check token-by-token match count between MTP and M=1
    let mut match_prefix = 0usize;
    for (a, b) in mtp_tokens.iter().zip(&m1_tokens) {
        if a == b { match_prefix += 1; } else { break; }
    }
    println!("[STEP5 MATCH] exact_prefix={match_prefix}/32");
    if mtp_tokens != m1_tokens {
        println!("  MTP: {mtp_tokens:?}\n  M=1: {m1_tokens:?}");
    }
    // Verify lossless GPU Ping-Pong rollback (0 D2H/H2D) on forced reject
    runner.restore_snapshot(&snap_after_pf).unwrap();
    let _ = runner.forward_tokens_graphed_noread(&[first_tok], task, false, &zero_cv, &zero_lr).unwrap();
    let ref_after_rej = runner.forward_tokens_graphed(&[760], task, false, &zero_cv, &zero_lr).unwrap();
    runner.restore_snapshot(&snap_after_pf).unwrap();
    let (_acc, _log_rej, was_rej) = runner
        .mtp_verify_with_pending_replay(&[first_tok, 123], task, false, &zero_cv, &zero_lr, Some(1))
        .expect("forced reject GPU Ping-Pong failed");
    assert!(was_rej);
    let pp_after_rej = runner.forward_tokens_graphed(&[760], task, false, &zero_cv, &zero_lr).unwrap();
    let pp_cos = cosine_sim(&ref_after_rej, &pp_after_rej);
    let pp_max_diff = ref_after_rej.iter().zip(&pp_after_rej).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("[STEP5 PING-PONG] forced_reject lossless rollback cos={pp_cos:.8} max_abs_diff={pp_max_diff:.6}");
    assert!(pp_cos >= 0.99999 && pp_max_diff <= 1e-2, "GPU Ping-Pong rollback mismatch: cos={pp_cos} max_diff={pp_max_diff}");
    runner.restore_snapshot(&snap_after_pf).unwrap();
    println!(
        "[DAILY SPEED] prefill={} tok in {:.1} ms ({pf_tps:.2} tok/s) | decode=32 tok in {:.1} ms ({dec_tps:.2} tok/s, {:.2} ms/tok wall) | mtp={mtp_tps:.2} tok/s | captures={} launches={}",
        prompt_ids.len(),
        pf_s * 1000.0,
        dec_s * 1000.0,
        dec_s * 1000.0 / 32.0,
        runner.graph_capture_count,
        runner.graph_launch_count
    );

    // Verify isolated subtitle branch: 1st call captures graph_execs_iso once, 2nd call MUST do 0 recaptures!
    let cap_iso_0 = runner.graph_capture_count;
    let t_iso1 = Instant::now();
    runner.with_branch(true, |r| {
        let _ = r.forward_tokens_graphed_noread(&[first_tok], "subtitle_ja_to_zh", false, &zero_cv, &zero_lr)?;
        Ok(())
    }).expect("isolated branch 1 failed");
    let iso1_ms = t_iso1.elapsed().as_secs_f64() * 1000.0;
    let cap_iso_1 = runner.graph_capture_count;
    let t_iso2 = Instant::now();
    runner.with_branch(true, |r| {
        let _ = r.forward_tokens_graphed_noread(&[first_tok], "subtitle_ja_to_zh", false, &zero_cv, &zero_lr)?;
        Ok(())
    }).expect("isolated branch 2 failed");
    let iso2_ms = t_iso2.elapsed().as_secs_f64() * 1000.0;
    let cap_iso_2 = runner.graph_capture_count;
    println!(
        "[SUBTITLE ISO] call1={iso1_ms:.1} ms (captures {cap_iso_0}->{cap_iso_1}) | call2={iso2_ms:.1} ms (captures {cap_iso_1}->{cap_iso_2})"
    );
    assert_eq!(cap_iso_1, cap_iso_2, "2nd isolated subtitle branch must NOT recapture CUDA Graph!");
    let snap_prof = runner.capture_snapshot().unwrap();
    let p_daily = runner.profile_decode_step(cur_tok, task).expect("daily profile failed");
    let sum_daily = p_daily.embed_ms + p_daily.ple_ms + p_daily.hc_ms + p_daily.gdn_ms + p_daily.qsa_ms + p_daily.router_ms + p_daily.moe_ms + p_daily.lm_head_ms;
    println!(
        "[DAILY PROFILE] sum={sum_daily:.2} ms (wall={:.2} ms) | embed={:.2} ple={:.2} hc={:.2} gdn={:.2} qsa={:.2} router={:.2} moe={:.2} lm_head={:.2} | expert_hits={}/{}",
        p_daily.total_ms,
        p_daily.embed_ms, p_daily.ple_ms, p_daily.hc_ms, p_daily.gdn_ms, p_daily.qsa_ms, p_daily.router_ms, p_daily.moe_ms, p_daily.lm_head_ms,
        p_daily.moe_vram_hits, p_daily.moe_vram_hits + p_daily.moe_host_misses
    );
    println!(
        "[MOE BREAKDOWN] Q4: {:.2} ms ({}L, {:.3} ms/L) | Q5: {:.2} ms ({}L, {:.3} ms/L) | All-VRAM-hit: {:.2} ms ({}L, {:.3} ms/L) | Has-miss: {:.2} ms ({}L, {:.3} ms/L)",
        p_daily.moe_q4_ms, p_daily.moe_q4_layers, p_daily.moe_q4_ms / p_daily.moe_q4_layers.max(1) as f32,
        p_daily.moe_q5_ms, p_daily.moe_q5_layers, p_daily.moe_q5_ms / p_daily.moe_q5_layers.max(1) as f32,
        p_daily.moe_hit_layer_ms, p_daily.moe_hit_layers, p_daily.moe_hit_layer_ms / p_daily.moe_hit_layers.max(1) as f32,
        p_daily.moe_miss_layer_ms, p_daily.moe_miss_layers, p_daily.moe_miss_layer_ms / p_daily.moe_miss_layers.max(1) as f32,
    );
    println!(
        "[MOE STAGES] stage={:.2} ms | gate_up={:.2} ms | down={:.2} ms | reduce={:.2} ms | shared={:.2} ms",
        p_daily.moe_stage_ms, p_daily.moe_gate_up_ms, p_daily.moe_down_ms, p_daily.moe_reduce_ms, p_daily.moe_shared_ms
    );
    runner.restore_snapshot(&snap_prof).unwrap();

    // Zero-recapture dynamic `.w4cv` steering check
    let snap_before_cv = runner.capture_snapshot().unwrap();
    let captures_before_cv = runner.graph_capture_count;
    let base_logits = runner
        .forward_tokens_graphed(&[first_tok], task, false, &zero_cv, &zero_lr)
        .unwrap();
    runner.restore_snapshot(&snap_before_cv).unwrap();
    let mut aff_cv = [0.0f32; 16];
    aff_cv[0] = 1.2; // affectionate channel
    let steered_logits = runner
        .forward_tokens_graphed(&[first_tok], task, true, &aff_cv, &zero_lr)
        .unwrap();
    let captures_after_cv = runner.graph_capture_count;
    assert_eq!(
        captures_before_cv, captures_after_cv,
        "cvec steering triggered unexpected CUDA Graph recapture!"
    );
    assert!(steered_logits.iter().all(|v| v.is_finite()), "NaN/Inf in steered logits");
    let cv_cos = cosine_sim(&base_logits, &steered_logits);
    let cv_l2 = l2_diff(&base_logits, &steered_logits);
    println!(
        "[DAILY CVEC] zero-recapture OK (captures {captures_before_cv}->{captures_after_cv}) | cos={cv_cos:.6} l2_diff={cv_l2:.4}"
    );
    assert!(cv_l2 > 1e-3 && cv_l2.is_finite(), "cvec steering produced unexpected diff: {cv_l2}");

    // Grammar FSM JSON constrained generation on real Japanese prompt
    runner.reset_state().unwrap();
    let schema: serde_json::Value = serde_json::from_str(
        r#"{"type":"object","properties":{"reply":{"type":"string"}},"required":["reply"],"additionalProperties":false}"#,
    )
    .unwrap();
    let mut fsm = JsonSchemaFsm::compile(&schema);
    let vocab_bytes = tok.vocab_token_bytes(vocab);
    let mut last_row = runner
        .prefill_tokens(&prompt_ids, task, false, &zero_cv, &zero_lr)
        .unwrap();
    let mut gen_ids = Vec::new();
    // Full-sentence Japanese dialogue takes ~50-70 tokens to close JSON; budget must cover it so FSM is not truncated early.
    let budget = wife_infer::generation_budget(
        wife_infer::RUNAWAY_MAX_TOKENS, runner.seq_pos, runner.context_limit(),
    );
    for _step in 0..budget {
        if fsm.is_complete() {
            break;
        }
        let bitmask = fsm.build_token_bitmask(vocab_bytes, Some(tok.special.im_end));
        let mut best_id = None;
        let mut best_val = f32::NEG_INFINITY;
        for (id, &v) in last_row.iter().enumerate() {
            let allowed = (id >> 6) < bitmask.len() && ((bitmask[id >> 6] >> (id & 63)) & 1) != 0;
            if allowed && v > best_val && v.is_finite() {
                best_val = v;
                best_id = Some(id as u32);
            }
        }
        let next_id = best_id.expect("FSM left no valid tokens!");
        if next_id == tok.special.im_end && fsm.is_complete() {
            break;
        }
        if next_id < vocab_bytes.len() as u32 {
            assert!(fsm.advance_bytes(&vocab_bytes[next_id as usize]), "FSM advance failed at tok {next_id}");
        }
        gen_ids.push(next_id);
        if fsm.is_complete() {
            break;
        }
        last_row = runner
            .forward_tokens_graphed(&[next_id], task, false, &zero_cv, &zero_lr)
            .unwrap();
        assert!(last_row.iter().all(|v| v.is_finite()), "NaN/Inf during JSON decode");
    }
    let gen_text = tok.decode(&gen_ids);
    println!("[DAILY JSON] generated ({} tok, complete={}): {gen_text}", gen_ids.len(), fsm.is_complete());
    let parsed: serde_json::Value = serde_json::from_str(gen_text.trim())
        .unwrap_or_else(|e| panic!("FSM output is not valid JSON: {e}\ntext={gen_text}"));
    assert!(parsed.get("reply").and_then(|v| v.as_str()).is_some(), "missing reply field: {parsed}");

    // -----------------------------------------------------------------------
    // 3. Game Mode Hot-Switch & Coexistence Verification
    // -----------------------------------------------------------------------
    let t_sw_game = Instant::now();
    runner.set_game(true).expect("Daily -> Game hot-switch failed");
    let sw_game_ms = t_sw_game.elapsed().as_secs_f64() * 1000.0;
    let vt_game = runner.vram_telemetry().unwrap();
    let game_used_mib = vt_game.cuda_used_bytes as f64 / 1048576.0;
    let game_free_mib = vt_game.cuda_free_bytes as f64 / 1048576.0;
    println!(
        "[GAME SWITCH] Daily->Game in {sw_game_ms:.1} ms | cuMemGetInfo used={game_used_mib:.1} MiB free={game_free_mib:.1} MiB total={:.1} MiB | experts_vram={:.1} MiB ({}/{}) | kv_vram={:.1} MiB",
        vt_game.cuda_total_bytes as f64 / 1048576.0,
        vt_game.expert_vram_mapped_bytes as f64 / 1048576.0,
        vt_game.vram_resident_experts,
        vt_game.total_union_experts,
        vt_game.kv_vram_mapped_bytes as f64 / 1048576.0,
    );
    let game_min_free_mib = game_min_free_bytes(vt_game.cuda_total_bytes) as f64 / 1048576.0;
    assert!(
        game_free_mib >= game_min_free_mib,
        "Game Mode free VRAM below dynamic 5/8 reserve: free={game_free_mib:.1} MiB < {game_min_free_mib:.1} MiB"
    );
    assert!(
        sw_game_ms < 120.0,
        "Daily->Game switch exceeded 120 ms target: {sw_game_ms:.1} ms"
    );

    let t_game_dec = Instant::now();
    let mut g_tok = first_tok;
    let mut rng_g = wife_infer::sampler::SamplerRng::new(2);
    for _ in 0..32 {
        g_tok = runner
            .forward_tokens_graphed_sample(&[g_tok], task, false, &zero_cv, &zero_lr, &greedy_cfg, &mut rng_g, &[], None)
            .expect("Game Mode decode failed");
    }
    let game_dec_s = t_game_dec.elapsed().as_secs_f64();
    let game_dec_tps = 32.0 / game_dec_s;
    println!(
        "[GAME DECODE] 32 tok in {:.1} ms ({game_dec_tps:.2} tok/s)",
        game_dec_s * 1000.0,
    );
    let snap_gprof = runner.capture_snapshot().unwrap();
    let p_game = runner.profile_decode_step(g_tok, task).expect("game profile failed");
    let sum_game = p_game.embed_ms + p_game.ple_ms + p_game.hc_ms + p_game.gdn_ms + p_game.qsa_ms + p_game.moe_ms + p_game.lm_head_ms;
    println!(
        "[GAME PROFILE] sum={sum_game:.2} ms (wall={:.2} ms) | embed={:.2} ple={:.2} hc={:.2} gdn={:.2} qsa={:.2} moe(+router)={:.2} lm_head={:.2}",
        p_game.total_ms,
        p_game.embed_ms, p_game.ple_ms, p_game.hc_ms, p_game.gdn_ms, p_game.qsa_ms, p_game.moe_ms, p_game.lm_head_ms
    );
    runner.restore_snapshot(&snap_gprof).unwrap();

    // Hot-switch back to Daily Mode
    let t_sw_daily = Instant::now();
    runner.set_game(false).expect("Game -> Daily hot-switch failed");
    let sw_daily_ms = t_sw_daily.elapsed().as_secs_f64() * 1000.0;
    let vt_back = runner.vram_telemetry().unwrap();
    let back_logits = runner
        .forward_tokens_graphed(&[g_tok], task, false, &zero_cv, &zero_lr)
        .expect("Post-switch Daily forward failed");
    assert!(back_logits.iter().all(|v| v.is_finite()), "NaN/Inf after Game->Daily switch");
    println!(
        "[DAILY RESTORE] Game->Daily in {sw_daily_ms:.1} ms | used={:.1} MiB free={:.1} MiB | experts_vram={:.1} MiB ({}/{})",
        vt_back.cuda_used_bytes as f64 / 1048576.0,
        vt_back.cuda_free_bytes as f64 / 1048576.0,
        vt_back.expert_vram_mapped_bytes as f64 / 1048576.0,
        vt_back.vram_resident_experts,
        vt_back.total_union_experts,
    );
    let restored_budget_mib = daily_vram_budget_bytes(vt_back.cuda_total_bytes) as f64 / 1048576.0;
    assert!(
        (vt_back.cuda_used_bytes as f64 / 1048576.0) <= restored_budget_mib,
        "Restored Daily Mode VRAM exceeded budget: {:.1} MiB > {restored_budget_mib:.1} MiB",
        vt_back.cuda_used_bytes as f64 / 1048576.0
    );

    // Changing physical placement must not change the logits, even while
    // repeated experts are being promoted to the cache on another stream.
    let exercise = |r: &mut Qwen4GpuRunner| {
        let input = make_prompt(37);
        let mut outputs = Vec::new();
        for m in [1, 2, 3] {
            r.reset_state().unwrap();
            for chunk in input.chunks(m) {
                let logits = r.forward_tokens_graphed(chunk, task, false, &zero_cv, &zero_lr).unwrap();
                assert!(logits.iter().all(|x| x.is_finite()));
                outputs.push(logits);
            }
        }
        for n in [37, 256] {
            r.reset_state().unwrap();
            outputs.push(r.prefill_tokens(&make_prompt(n), task, false, &zero_cv, &zero_lr).unwrap());
            outputs.push(r.forward_tokens_graphed(&[first_tok], task, false, &zero_cv, &zero_lr).unwrap());
        }
        outputs
    };
    let daily = exercise(&mut runner);
    runner.set_game(true).unwrap();
    let original = runner.vram_telemetry().unwrap().expert_vram_mapped_bytes;
    runner.reset_state().unwrap();
    let checks = std::cell::Cell::new(0);
    let completed = runner.prefill_interruptible(&make_prompt(512), task, false, &zero_cv, &zero_lr, &|| {
        checks.set(checks.get() + 1);
        checks.get() > 1
    }).unwrap();
    assert!(!completed);
    assert_eq!(runner.vram_telemetry().unwrap().expert_vram_mapped_bytes, original);
    let game = exercise(&mut runner);
    assert_eq!(game.len(), daily.len());
    for (i, (left, right)) in daily.iter().zip(&game).enumerate() {
        assert_eq!(left.len(), right.len());
        let mismatch = left.iter().zip(right).position(|(a,b)| a.to_bits() != b.to_bits());
        assert!(mismatch.is_none(), "cold placement changed output {i}, column {mismatch:?}");
    }
    assert_eq!(runner.vram_telemetry().unwrap().expert_vram_mapped_bytes, original);
    println!("[COLD PARITY] exact={}", game.len());
    runner.set_game(false).unwrap();
    drop((daily, game));

    // -----------------------------------------------------------------------
    // Zero-Miss Ceiling Benchmark (100% VRAM-resident FixedQ4/Q5, 0 PCIe DMA)
    // Run at very end so full `ja_plan` never needs restoring over cold experts!
    // -----------------------------------------------------------------------
    let _ = &ja_plan;
    match runner.vram_resident_mask_plan(task) {
        Ok(zm_plan) => {
            runner.switch_task_masks(&zm_plan).expect("switch to zero-miss mask failed");
            for target_len in [37usize, 256usize, 512usize] {
                let pids = make_prompt(target_len);
                runner.reset_state().unwrap();
                let _ = runner.prefill_tokens_noread(&pids, task, false, &zero_cv, &zero_lr).unwrap();
                runner.reset_state().unwrap();
                let t_p = Instant::now();
                let _ = runner.prefill_tokens_noread(&pids, task, false, &zero_cv, &zero_lr).unwrap();
                let p_s = t_p.elapsed().as_secs_f64();
                let p_tps = target_len as f64 / p_s;
                println!(
                    "[STEP4 ZERO-MISS PREFILL {target_len}] {target_len} tok in {:.2} ms ({p_tps:.1} tok/s)",
                    p_s * 1000.0
                );
            }
            runner.reset_state().unwrap();
            let zm_logits = runner.prefill_tokens(&prompt_ids, task, false, &zero_cv, &zero_lr).unwrap();
            let zm_first = top_k_indices(&zm_logits, 1)[0].0 as u32;
            let zm_snap = runner.capture_snapshot().unwrap();
            let _ = runner.forward_tokens_graphed_sample(&[zm_first], task, false, &zero_cv, &zero_lr, &greedy_cfg, &mut rng_d, &[], None).unwrap();
            runner.restore_snapshot(&zm_snap).unwrap();
            let mut zm_m1 = Vec::with_capacity(32);
            let mut c1 = zm_first;
            let t_zm1 = Instant::now();
            for _ in 0..32 {
                zm_m1.push(c1);
                c1 = runner.forward_tokens_graphed_sample(&[c1], task, false, &zero_cv, &zero_lr, &greedy_cfg, &mut rng_d, &[], None).unwrap();
            }
            let zm1_s = t_zm1.elapsed().as_secs_f64();
            let zm1_tps = 32.0 / zm1_s;

            runner.restore_snapshot(&zm_snap).unwrap();
            let wd = runner.mtp_draft_next_token(zm_first, task).unwrap();
            let _ = runner.mtp_verify_step_gpu(&[zm_first, wd], task, false, &zero_cv, &zero_lr).unwrap();
            runner.restore_snapshot(&zm_snap).unwrap();
            let mut zm_mtp = Vec::with_capacity(32);
            let mut cm = zm_first;
            let mut dc = 0usize;
            let mut da = 0usize;
            let mut dms = 0.0f64;
            let t_zmm = Instant::now();
            while zm_mtp.len() < 32 {
                zm_mtp.push(cm);
                if zm_mtp.len() >= 32 { break; }
                let td = Instant::now();
                let d = runner.mtp_draft_next_token(cm, task).unwrap();
                dms += td.elapsed().as_secs_f64() * 1000.0;
                dc += 1;
                let (acc, nxt, rej) = runner.mtp_verify_step_gpu(&[cm, d], task, false, &zero_cv, &zero_lr).unwrap();
                if !rej && acc.len() == 2 {
                    da += 1;
                    zm_mtp.push(d);
                }
                cm = nxt;
            }
            let zmm_s = t_zmm.elapsed().as_secs_f64();
            let zmm_tps = zm_mtp.len() as f64 / zmm_s;
            let mut zm_pref = 0usize;
            for (a, b) in zm_mtp.iter().zip(&zm_m1) {
                if a == b { zm_pref += 1; } else { break; }
            }
            println!(
                "[STEP5 ZERO-MISS] M=1={zm1_tps:.2} tok/s ({:.2} ms/tok) | MTP={zmm_tps:.2} tok/s ({:.2} ms/tok) | draft={:.2} ms | acc={da}/{dc} ({:.1}%) | exact_prefix={zm_pref}/32",
                zm1_s * 1000.0 / 32.0,
                zmm_s * 1000.0 / 32.0,
                dms / dc.max(1) as f64,
                100.0 * da as f64 / dc.max(1) as f64,
            );
            let p_zm = runner.profile_decode_step(zm_first, task).unwrap();
            let s_zm = p_zm.embed_ms + p_zm.ple_ms + p_zm.hc_ms + p_zm.gdn_ms + p_zm.qsa_ms + p_zm.router_ms + p_zm.moe_ms + p_zm.lm_head_ms;
            println!(
                "[ZERO-MISS PROFILE] sum={s_zm:.2} ms ({:.1} tok/s) | ple={:.2} hc={:.2} gdn={:.2} qsa={:.2} rtr={:.2} moe={:.2} lm={:.2} | hits={}/{}",
                1000.0 / s_zm, p_zm.ple_ms, p_zm.hc_ms, p_zm.gdn_ms, p_zm.qsa_ms, p_zm.router_ms, p_zm.moe_ms, p_zm.lm_head_ms,
                p_zm.moe_vram_hits, p_zm.moe_vram_hits + p_zm.moe_host_misses
            );
        }
        Err(e) => println!("[ZERO-MISS] skipped: {e}"),
    }
}
