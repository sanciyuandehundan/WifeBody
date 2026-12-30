//! Wave 2A regression tests covering all 36 Codex Part 2 defects across:
//! `cpu_simd.rs` (C01, C02, M01-M05), `embed_cpu.rs` (M02, M06-M07, L02),
//! `onnx_simd.rs` (H12-H18, M08-M17, L03), `vmm.rs` (H19, M26-M27, L01),
//! `vram_guard.rs` (H20), and `w4m.rs` (H21-H22, M28).

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use wife_infer::codec::f32_to_f16 as codec_f32_to_f16;
use wife_infer::cpu_simd::{
    cosine_similarity_f32_simd, dequant_q6_k_row_simd, dequant_q8_0_row_simd, dot_q6_k_f32_simd,
    f32_to_f16, gemm_f32_f32_par, gemm_nbits_q4_par, gemm_u8_i8_par, gemm_u8_u8_par,
    l2_normalize_f32_inplace, layer_norm_f32_simd, relu_f32_simd, rms_norm_f32_simd,
    softmax_f32_simd, ECoreThreadPool,
};
use wife_infer::embed_cpu::GgufModel;
use wife_infer::onnx_simd::{
    NativeOnnxSession, OnnxInput, ONNX_FLOAT, ONNX_INT64, ONNX_INT8,
};
use wife_infer::w4m::{
    ActiveUnionPlan, LayerMaskJson, TaskMaskFileJson, TaskMaskTable, W4mFile,
    DEFAULT_NUM_EXPERTS, NUM_TOTAL_MOE_LAYERS, NUM_TRUNK_LAYERS,
};

// -- Minimal Protobuf builder for deterministic ONNX regression models ------

fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn pb_tag(out: &mut Vec<u8>, field: u32, wire: u32) {
    pb_varint(out, ((field as u64) << 3) | (wire as u64));
}

fn pb_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
    pb_tag(out, field, 2);
    pb_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

fn pb_str(out: &mut Vec<u8>, field: u32, s: &str) {
    pb_bytes(out, field, s.as_bytes());
}

fn pb_int(out: &mut Vec<u8>, field: u32, v: i64) {
    pb_tag(out, field, 0);
    pb_varint(out, v as u64);
}

fn pb_f32(out: &mut Vec<u8>, field: u32, v: f32) {
    pb_tag(out, field, 5);
    out.extend_from_slice(&v.to_le_bytes());
}

fn pb_value_info(name: &str) -> Vec<u8> {
    let mut b = Vec::new();
    pb_str(&mut b, 1, name);
    b
}

fn pb_tensor_raw(name: &str, dims: &[i64], dtype: i32, raw: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    for &d in dims {
        pb_int(&mut b, 1, d);
    }
    pb_int(&mut b, 2, dtype as i64);
    pb_str(&mut b, 8, name);
    pb_bytes(&mut b, 9, raw);
    b
}

fn pb_tensor_f32(name: &str, dims: &[i64], vals: &[f32]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    pb_tensor_raw(name, dims, ONNX_FLOAT, &raw)
}

fn pb_tensor_i64(name: &str, dims: &[i64], vals: &[i64]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    pb_tensor_raw(name, dims, ONNX_INT64, &raw)
}

fn pb_tensor_i8(name: &str, dims: &[i64], vals: &[i8]) -> Vec<u8> {
    let raw: Vec<u8> = vals.iter().map(|&v| v as u8).collect();
    pb_tensor_raw(name, dims, ONNX_INT8, &raw)
}

fn pb_attr_int(name: &str, v: i64) -> Vec<u8> {
    let mut b = Vec::new();
    pb_str(&mut b, 1, name);
    pb_int(&mut b, 3, v);
    b
}

fn pb_attr_f32(name: &str, v: f32) -> Vec<u8> {
    let mut b = Vec::new();
    pb_str(&mut b, 1, name);
    pb_f32(&mut b, 2, v);
    b
}

fn pb_attr_str(name: &str, s: &str) -> Vec<u8> {
    let mut b = Vec::new();
    pb_str(&mut b, 1, name);
    pb_str(&mut b, 4, s);
    b
}

fn pb_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
    let mut b = Vec::new();
    pb_str(&mut b, 1, name);
    for &v in vals {
        pb_int(&mut b, 8, v);
    }
    b
}

fn pb_node(op: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut b = Vec::new();
    for &i in inputs {
        pb_str(&mut b, 1, i);
    }
    for &o in outputs {
        pb_str(&mut b, 2, o);
    }
    pb_str(&mut b, 4, op);
    for a in attrs {
        pb_bytes(&mut b, 5, a);
    }
    b
}

fn build_onnx_model(
    opset: i64,
    inputs: &[&str],
    outputs: &[&str],
    inits: &[Vec<u8>],
    nodes: &[Vec<u8>],
) -> Vec<u8> {
    let mut graph = Vec::new();
    for n in nodes {
        pb_bytes(&mut graph, 1, n);
    }
    for init in inits {
        pb_bytes(&mut graph, 5, init);
    }
    for &inp in inputs {
        pb_bytes(&mut graph, 11, &pb_value_info(inp));
    }
    for &out in outputs {
        pb_bytes(&mut graph, 12, &pb_value_info(out));
    }
    let mut opset_proto = Vec::new();
    pb_str(&mut opset_proto, 1, "");
    pb_int(&mut opset_proto, 2, opset);

    let mut model = Vec::new();
    pb_int(&mut model, 1, 8); // ir_version
    pb_bytes(&mut model, 7, &graph);
    pb_bytes(&mut model, 8, &opset_proto);
    model
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!(
        "wife_p2a_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn load_onnx_bytes(tag: &str, bytes: &[u8]) -> anyhow::Result<NativeOnnxSession> {
    let d = temp_dir(tag);
    let p = d.join("m.onnx");
    std::fs::write(&p, bytes).unwrap();
    let res = NativeOnnxSession::load(&p, 1);
    let _ = std::fs::remove_dir_all(&d);
    res
}

// -- C01: GEMM bounds validation before first write -------------------------

#[test]
fn c01_gemm_short_outputs_rejected_before_write() {
    let a_f32 = vec![1.0f32; 4];
    let b_f32 = vec![2.0f32; 4];
    let mut c_short = vec![-99.0f32; 3];
    let r = catch_unwind(AssertUnwindSafe(|| {
        gemm_f32_f32_par(&a_f32, &b_f32, &mut c_short, 2, 2, 2, false, false, 1.0, None);
    }));
    assert!(r.is_err());
    assert_eq!(c_short, vec![-99.0; 3]);

    let a_u8 = vec![1u8; 4];
    let b_i8 = vec![2i8; 4];
    let mut o_short = vec![-77i32; 3];
    let r = catch_unwind(AssertUnwindSafe(|| {
        gemm_u8_i8_par(&a_u8, &b_i8, 0, None, 0, &mut o_short, 2, 2, 2, None);
    }));
    assert!(r.is_err());
    assert_eq!(o_short, vec![-77; 3]);

    let b_u8 = vec![2u8; 4];
    let r = catch_unwind(AssertUnwindSafe(|| {
        gemm_u8_u8_par(&a_u8, &b_u8, 0, None, 0, &mut o_short, 2, 2, 2, None);
    }));
    assert!(r.is_err());
    assert_eq!(o_short, vec![-77; 3]);

    let b_q4 = vec![0x88u8; 2];
    let scales = vec![1.0f32; 2];
    let r = catch_unwind(AssertUnwindSafe(|| {
        gemm_nbits_q4_par(&a_f32, &b_q4, &scales, None, None, &mut c_short, 2, 2, 2, 2, None);
    }));
    assert!(r.is_err());
    assert_eq!(c_short, vec![-99.0; 3]);

    // Zero block_size must be rejected cleanly.
    let mut c_ok = vec![0.0f32; 4];
    let r = catch_unwind(AssertUnwindSafe(|| {
        gemm_nbits_q4_par(&a_f32, &b_q4, &scales, None, None, &mut c_ok, 2, 2, 2, 0, None);
    }));
    assert!(r.is_err());
}

// -- C02: ECoreThreadPool panic safety & lifetime ---------------------------

#[test]
fn c02_thread_pool_worker_and_caller_panic_unwind_cleanly() {
    let pool = ECoreThreadPool::new(Some(2));
    if pool.worker_count() < 2 {
        return;
    }

    // 1. Worker panics (first chunk finishes in caller, later chunk panics in worker).
    struct DropOrderGuard {
        worker_done: Arc<AtomicBool>,
        drop_saw_worker_done: Arc<AtomicBool>,
    }
    impl Drop for DropOrderGuard {
        fn drop(&mut self) {
            self.drop_saw_worker_done
                .store(self.worker_done.load(Ordering::Acquire), Ordering::Release);
        }
    }

    let worker_done = Arc::new(AtomicBool::new(false));
    let drop_saw_worker_done = Arc::new(AtomicBool::new(false));
    let barrier = Arc::new(Barrier::new(2));
    let first_panicked = AtomicBool::new(false);

    let res = catch_unwind(AssertUnwindSafe(|| {
        let guard = DropOrderGuard {
            worker_done: Arc::clone(&worker_done),
            drop_saw_worker_done: Arc::clone(&drop_saw_worker_done),
        };
        let b = Arc::clone(&barrier);
        let wd = Arc::clone(&worker_done);
        pool.parallel_for(2, 1, |start, _| {
            let _keep = &guard;
            if start == 0 {
                // Caller or first participant waits for sibling to enter, then returns or panics.
                let _ = b.wait();
                std::thread::sleep(Duration::from_millis(30));
                wd.store(true, Ordering::Release);
            } else {
                let _ = b.wait();
                first_panicked.store(true, Ordering::Release);
                panic!("boom-from-parallel-chunk");
            }
        });
    }));
    assert!(res.is_err(), "parallel_for must propagate panic");
    assert!(
        drop_saw_worker_done.load(Ordering::Acquire),
        "closure guard dropped before sibling finished!"
    );
    assert!(first_panicked.load(Ordering::Acquire));

    // Pool must remain healthy and usable afterwards.
    let acc = AtomicUsize::new(0);
    pool.parallel_for(8, 1, |s, e| {
        acc.fetch_add(e - s, Ordering::Relaxed);
    });
    assert_eq!(acc.load(Ordering::Relaxed), 8);
}

// -- M01-M05: cpu_simd numeric & quant tail fixes ---------------------------

#[test]
fn m01_m02_m03_m04_m05_cpu_simd_regressions() {
    // M01: 9-element NaN + -0.0 ReLU must preserve NaN and -0.0 bit patterns across AVX2 + tail.
    let mut x = vec![f32::NAN; 9];
    x[2] = -0.0f32;
    x[3] = -1.5f32;
    x[4] = 2.0f32;
    relu_f32_simd(&mut x);
    for (i, &v) in x.iter().enumerate() {
        match i {
            2 => assert_eq!(v.to_bits(), (-0.0f32).to_bits(), "M01 -0.0 bit pattern"),
            3 => assert_eq!(v.to_bits(), 0.0f32.to_bits(), "M01 negative -> +0.0"),
            4 => assert_eq!(v, 2.0f32),
            _ => assert!(v.is_nan(), "M01 index {i} lost NaN: {v}"),
        }
    }

    // M02: quantized row tail rejection in both debug and release builds.
    let mut dst33 = vec![-42.0f32; 33];
    let q8_bytes = vec![0u8; 34];
    assert!(catch_unwind(AssertUnwindSafe(|| {
        dequant_q8_0_row_simd(&q8_bytes, &mut dst33);
    }))
    .is_err());
    assert_eq!(dst33[32], -42.0);

    let mut dst257 = vec![-42.0f32; 257];
    let q6_bytes = vec![0u8; 210];
    assert!(catch_unwind(AssertUnwindSafe(|| {
        dequant_q6_k_row_simd(&q6_bytes, &mut dst257);
    }))
    .is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| {
        let _ = dot_q6_k_f32_simd(&q6_bytes, &dst257);
    }))
    .is_err());

    // M03: FP16 rounding matches codec::f32_to_f16 (including carry & subnormal ties-even).
    assert_eq!(f32_to_f16(1.9999), 0x4000);
    for v in [1.9999f32, 1.0 + 2.0f32.powi(-11), 2.0f32.powi(-24), -2.0f32.powi(-25), 65504.0, 65520.0] {
        assert_eq!(f32_to_f16(v), codec_f32_to_f16(v), "M03 mismatch for {v}");
    }

    // M04: large finite values do not overflow squares; tiny vectors cosine == 1.0.
    let big = [1e20f32, -1e20f32];
    let mut rms_out = [0.0f32; 2];
    rms_norm_f32_simd(&big, None, 0.0, &mut rms_out);
    assert!((rms_out[0] - 1.0).abs() < 1e-5 && (rms_out[1] + 1.0).abs() < 1e-5, "{rms_out:?}");

    let mut ln_out = [0.0f32; 2];
    layer_norm_f32_simd(&big, None, None, 0.0, &mut ln_out);
    assert!((ln_out[0] - 1.0).abs() < 1e-5 && (ln_out[1] + 1.0).abs() < 1e-5, "{ln_out:?}");

    let mut l2_big = big;
    let norm = l2_normalize_f32_inplace(&mut l2_big);
    assert!(norm.is_finite() && norm > 1e20);
    let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
    assert!((l2_big[0] - inv_s2).abs() < 1e-5 && (l2_big[1] + inv_s2).abs() < 1e-5, "{l2_big:?}");

    let tiny = [1e-5f32, 1e-5f32];
    let cos = cosine_similarity_f32_simd(&tiny, &tiny);
    assert!((cos - 1.0).abs() < 1e-5, "M04 tiny cosine={cos}");

    // M05: fully masked softmax [-inf, -inf] -> [0.0, 0.0], no NaN.
    let mut sm = [f32::NEG_INFINITY, f32::NEG_INFINITY];
    softmax_f32_simd(&mut sm);
    assert_eq!(sm, [0.0, 0.0]);

    let mut sm_inf = [f32::INFINITY, 1.0, f32::INFINITY];
    softmax_f32_simd(&mut sm_inf);
    assert_eq!(sm_inf, [0.5, 0.0, 0.5]);

    let mut sm_nan = [1.0, f32::NAN];
    softmax_f32_simd(&mut sm_nan);
    assert!(sm_nan[0].is_nan() && sm_nan[1].is_nan());
}

// -- M02/M07: embed_cpu GGUF loader validation ------------------------------

fn write_gguf_header(n_tensors: u64, n_kv: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&n_tensors.to_le_bytes());
    b.extend_from_slice(&n_kv.to_le_bytes());
    b
}

fn gguf_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

#[test]
fn m02_m07_gguf_loader_rejects_bad_quant_ne0_overflow_and_duplicate_names() {
    let dir = temp_dir("gguf");

    // 1. M07: huge declared n_kv on tiny file must return Err without huge alloc.
    let p_kv = dir.join("huge_kv.gguf");
    std::fs::write(&p_kv, write_gguf_header(0, 1_000_000_000)).unwrap();
    assert!(GgufModel::open(&p_kv).is_err());

    // 2. M07: huge array count inside KV metadata must return Err.
    let p_arr = dir.join("huge_arr.gguf");
    let mut b = write_gguf_header(0, 1);
    gguf_str(&mut b, "tokenizer.ggml.tokens");
    b.extend_from_slice(&9u32.to_le_bytes()); // array
    b.extend_from_slice(&8u32.to_le_bytes()); // string
    b.extend_from_slice(&500_000_000u64.to_le_bytes());
    std::fs::write(&p_arr, &b).unwrap();
    assert!(GgufModel::open(&p_arr).is_err());

    // 3. M02: Q8_0 tensor with shape [16, 2] (ne0=16 not divisible by 32) must be rejected.
    let p_q8 = dir.join("bad_q8.gguf");
    let mut b = write_gguf_header(1, 0);
    gguf_str(&mut b, "t0");
    b.extend_from_slice(&2u32.to_le_bytes());
    b.extend_from_slice(&16u64.to_le_bytes());
    b.extend_from_slice(&2u64.to_le_bytes());
    b.extend_from_slice(&8u32.to_le_bytes()); // Q8_0
    b.extend_from_slice(&0u64.to_le_bytes()); // offset
    b.resize(b.len() + 64, 0);
    std::fs::write(&p_q8, &b).unwrap();
    assert!(GgufModel::open(&p_q8).is_err());

    // 4. M07: duplicate tensor name must return Err.
    let p_dup = dir.join("dup.gguf");
    let mut b = write_gguf_header(2, 0);
    for _ in 0..2 {
        gguf_str(&mut b, "dup_w");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&0u64.to_le_bytes());
    }
    b.resize(b.len() + 64, 0);
    std::fs::write(&p_dup, &b).unwrap();
    assert!(GgufModel::open(&p_dup).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

// -- H12-H18, M08-M17, L03: ONNX runtime regressions ------------------------

#[test]
fn h12_to_h18_m08_to_m17_l03_onnx_regressions() {
    // H12: Gemm [2,2] zeros + [2,1] bias [1,2] -> [1,1,2,2].
    {
        let m = build_onnx_model(
            13,
            &["A", "B", "C"],
            &["Y"],
            &[],
            &[pb_node("Gemm", &["A", "B", "C"], &["Y"], &[])],
        );
        let sess = load_onnx_bytes("h12", &m).unwrap();
        let out = sess
            .run_f32_outputs(
                &[
                    OnnxInput::F32 { name: "A", data: &[0.0; 4], shape: &[2, 2] },
                    OnnxInput::F32 { name: "B", data: &[0.0; 4], shape: &[2, 2] },
                    OnnxInput::F32 { name: "C", data: &[1.0, 2.0], shape: &[2, 1] },
                ],
                &["Y"],
            )
            .unwrap();
        assert_eq!(out[0], vec![1.0, 1.0, 2.0, 2.0]);
    }

    // H13: MatMulInteger signed i8 (-1)*(-1)=1 + batched B.
    {
        let m = build_onnx_model(
            13,
            &[],
            &["Y"],
            &[
                pb_tensor_i8("A", &[2, 1, 2], &[-1, 2, 3, -4]),
                pb_tensor_i8("B", &[2, 2, 1], &[-1, 0, 1, -1]),
            ],
            &[pb_node("MatMulInteger", &["A", "B"], &["Y"], &[])],
        );
        let sess = load_onnx_bytes("h13", &m).unwrap();
        let out = sess.run_f32_outputs_with_shapes(&[], &["Y"]).unwrap();
        assert_eq!(out[0].1, vec![2, 1, 1]);
        assert_eq!(out[0].0, vec![1.0, 7.0]);
    }

    // H14: LayerNormalization scalar Scale + optional Mean & InvStdDev outputs.
    {
        let m = build_onnx_model(
            17,
            &["X"],
            &["Y", "M", "S"],
            &[pb_tensor_f32("Scale", &[1], &[2.0])],
            &[pb_node(
                "LayerNormalization",
                &["X", "Scale"],
                &["Y", "M", "S"],
                &[pb_attr_int("axis", 1), pb_attr_f32("epsilon", 0.0)],
            )],
        );
        let sess = load_onnx_bytes("h14", &m).unwrap();
        let out = sess
            .run_f32_outputs_with_shapes(
                &[OnnxInput::F32 {
                    name: "X",
                    data: &[1.0, 2.0, 3.0, 10.0, 10.0, 10.0],
                    shape: &[2, 3],
                }],
                &["Y", "M", "S"],
            )
            .unwrap();
        assert_eq!(out[1].1, vec![2, 1]);
        assert!((out[1].0[0] - 2.0).abs() < 1e-5);
        assert!((out[1].0[1] - 10.0).abs() < 1e-5);
        let expected_inv = 1.0f32 / (2.0f32 / 3.0f32).sqrt();
        assert!((out[2].0[0] - expected_inv).abs() < 1e-5);
        assert!((out[0].0[0] + 2.0 * expected_inv).abs() < 1e-4);
    }

    // H15: Reshape [2,-1] on 5 elements returns Err; short initializer rejected.
    {
        let m = build_onnx_model(
            13,
            &["X"],
            &["Y"],
            &[pb_tensor_i64("S", &[2], &[2, -1])],
            &[pb_node("Reshape", &["X", "S"], &["Y"], &[])],
        );
        let sess = load_onnx_bytes("h15_r", &m).unwrap();
        assert!(sess
            .run_f32_outputs(
                &[OnnxInput::F32 {
                    name: "X",
                    data: &[1.0, 2.0, 3.0, 4.0, 5.0],
                    shape: &[5],
                }],
                &["Y"],
            )
            .is_err());

        let m_short = build_onnx_model(
            13,
            &[],
            &["W"],
            &[pb_tensor_raw("W", &[4], ONNX_FLOAT, &[0u8; 8])],
            &[],
        );
        assert!(load_onnx_bytes("h15_s", &m_short).is_err());
    }

    // H16: Softmax opset 11 vs opset 13 omitted axis on [1,2,2] zeros.
    {
        let m11 = build_onnx_model(
            11,
            &["X"],
            &["Y"],
            &[],
            &[pb_node("Softmax", &["X"], &["Y"], &[])],
        );
        let s11 = load_onnx_bytes("h16_11", &m11).unwrap();
        let o11 = s11
            .run_f32_outputs(
                &[OnnxInput::F32 { name: "X", data: &[0.0; 4], shape: &[1, 2, 2] }],
                &["Y"],
            )
            .unwrap();
        assert_eq!(o11[0], vec![0.25, 0.25, 0.25, 0.25]);

        let m13 = build_onnx_model(
            13,
            &["X"],
            &["Y"],
            &[],
            &[pb_node("Softmax", &["X"], &["Y"], &[])],
        );
        let s13 = load_onnx_bytes("h16_13", &m13).unwrap();
        let o13 = s13
            .run_f32_outputs(
                &[OnnxInput::F32 { name: "X", data: &[0.0; 4], shape: &[1, 2, 2] }],
                &["Y"],
            )
            .unwrap();
        assert_eq!(o13[0], vec![0.5, 0.5, 0.5, 0.5]);
    }

    // H17: HardSigmoid default alpha=0.2, beta=0.5 & explicit alpha=1.0.
    {
        let m_def = build_onnx_model(
            13,
            &["X"],
            &["Y"],
            &[],
            &[pb_node("HardSigmoid", &["X"], &["Y"], &[])],
        );
        let s_def = load_onnx_bytes("h17_d", &m_def).unwrap();
        let o_def = s_def
            .run_f32_outputs(
                &[OnnxInput::F32 { name: "X", data: &[0.0], shape: &[1] }],
                &["Y"],
            )
            .unwrap();
        assert!((o_def[0][0] - 0.5).abs() < 1e-6);

        let m_exp = build_onnx_model(
            13,
            &["X"],
            &["Y"],
            &[],
            &[pb_node(
                "HardSigmoid",
                &["X"],
                &["Y"],
                &[pb_attr_f32("alpha", 1.0), pb_attr_f32("beta", 0.0)],
            )],
        );
        let s_exp = load_onnx_bytes("h17_e", &m_exp).unwrap();
        let o_exp = s_exp
            .run_f32_outputs(
                &[OnnxInput::F32 { name: "X", data: &[0.5], shape: &[1] }],
                &["Y"],
            )
            .unwrap();
        assert!((o_exp[0][0] - 0.5).abs() < 1e-6);
    }

    // H18: Resize opset 13 default half_pixel linear [0,1] -> 4 = [0, 0.25, 0.75, 1].
    {
        let m = build_onnx_model(
            13,
            &["X"],
            &["Y"],
            &[
                pb_tensor_f32("roi", &[0], &[]),
                pb_tensor_f32("scales", &[0], &[]),
                pb_tensor_i64("sizes", &[4], &[1, 1, 1, 4]),
            ],
            &[pb_node(
                "Resize",
                &["X", "roi", "scales", "sizes"],
                &["Y"],
                &[pb_attr_str("mode", "linear")],
            )],
        );
        let sess = load_onnx_bytes("h18", &m).unwrap();
        let out = sess
            .run_f32_outputs(
                &[OnnxInput::F32 {
                    name: "X",
                    data: &[0.0, 1.0],
                    shape: &[1, 1, 1, 2],
                }],
                &["Y"],
            )
            .unwrap();
        assert_eq!(out[0], vec![0.0, 0.25, 0.75, 1.0]);
    }

    // M08: truncated external tensor returns Err cleanly.
    {
        let dir = temp_dir("m08");
        std::fs::write(dir.join("ext.bin"), [0u8; 12]).unwrap();
        let mut ext_t = Vec::new();
        pb_int(&mut ext_t, 1, 2);
        pb_int(&mut ext_t, 2, ONNX_FLOAT as i64);
        pb_str(&mut ext_t, 8, "W");
        pb_int(&mut ext_t, 14, 1); // EXTERNAL
        for (k, v) in [("location", "ext.bin"), ("offset", "8"), ("length", "8")] {
            let mut kv = Vec::new();
            pb_str(&mut kv, 1, k);
            pb_str(&mut kv, 2, v);
            pb_bytes(&mut ext_t, 13, &kv);
        }
        let m = build_onnx_model(13, &[], &["W"], &[ext_t], &[]);
        let p = dir.join("m.onnx");
        std::fs::write(&p, m).unwrap();
        assert!(NativeOnnxSession::load(&p, 1).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // M09 & M10: Conv invalid negative output size and grouped channel mismatch.
    {
        let m = build_onnx_model(
            13,
            &["X"],
            &["Y"],
            &[pb_tensor_f32("W", &[1, 1, 3], &[1.0; 3])],
            &[pb_node("Conv", &["X", "W"], &["Y"], &[])],
        );
        let sess = load_onnx_bytes("m09", &m).unwrap();
        assert!(sess
            .run_f32_outputs(
                &[OnnxInput::F32 { name: "X", data: &[1.0, 2.0], shape: &[1, 1, 2] }],
                &["Y"],
            )
            .is_err());

        let mg = build_onnx_model(
            13,
            &["X"],
            &["Y"],
            &[pb_tensor_f32("W", &[3, 2, 1], &[1.0; 6])],
            &[pb_node("Conv", &["X", "W"], &["Y"], &[pb_attr_int("group", 2)])],
        );
        let sg = load_onnx_bytes("m10", &mg).unwrap();
        assert!(sg
            .run_f32_outputs(
                &[OnnxInput::F32 { name: "X", data: &[1.0; 4], shape: &[1, 4, 1] }],
                &["Y"],
            )
            .is_err());
    }

    // M11: ConvTranspose SAME_UPPER 2x2 k=3 s=2 -> 4x4.
    {
        let m = build_onnx_model(
            13,
            &["X"],
            &["Y"],
            &[pb_tensor_f32("W", &[1, 1, 3, 3], &[1.0; 9])],
            &[pb_node(
                "ConvTranspose",
                &["X", "W"],
                &["Y"],
                &[
                    pb_attr_ints("strides", &[2, 2]),
                    pb_attr_str("auto_pad", "SAME_UPPER"),
                ],
            )],
        );
        let sess = load_onnx_bytes("m11", &m).unwrap();
        let out = sess
            .run_f32_outputs_with_shapes(
                &[OnnxInput::F32 { name: "X", data: &[1.0; 4], shape: &[1, 1, 2, 2] }],
                &["Y"],
            )
            .unwrap();
        assert_eq!(out[0].1, vec![1, 1, 4, 4]);
    }

    // M12: MaxPool dilation=2 picks indices {0, 2, 4}.
    {
        let m = build_onnx_model(
            13,
            &["X"],
            &["Y"],
            &[],
            &[pb_node(
                "MaxPool",
                &["X"],
                &["Y"],
                &[
                    pb_attr_ints("kernel_shape", &[1, 3]),
                    pb_attr_ints("dilations", &[1, 2]),
                ],
            )],
        );
        let sess = load_onnx_bytes("m12", &m).unwrap();
        let out = sess
            .run_f32_outputs_with_shapes(
                &[OnnxInput::F32 {
                    name: "X",
                    data: &[1.0, 99.0, 2.0, 88.0, 3.0],
                    shape: &[1, 1, 1, 5],
                }],
                &["Y"],
            )
            .unwrap();
        assert_eq!(out[0].1, vec![1, 1, 1, 1]);
        assert_eq!(out[0].0, vec![3.0]);
    }

    // M13: MatMul contraction mismatch [1,2] x [3,1] -> Err.
    {
        let m = build_onnx_model(
            13,
            &["A", "B"],
            &["Y"],
            &[],
            &[pb_node("MatMul", &["A", "B"], &["Y"], &[])],
        );
        let sess = load_onnx_bytes("m13", &m).unwrap();
        assert!(sess
            .run_f32_outputs(
                &[
                    OnnxInput::F32 { name: "A", data: &[1.0, 2.0], shape: &[1, 2] },
                    OnnxInput::F32 { name: "B", data: &[1.0, 2.0, 3.0], shape: &[3, 1] },
                ],
                &["Y"],
            )
            .is_err());
    }

    // M14: DynamicQuantizeLinear ties-to-even [0, 0.5, 255] -> [0, 0, 255].
    {
        let m = build_onnx_model(
            13,
            &["X"],
            &["Y", "S", "Z"],
            &[],
            &[pb_node("DynamicQuantizeLinear", &["X"], &["Y", "S", "Z"], &[])],
        );
        let sess = load_onnx_bytes("m14", &m).unwrap();
        let out = sess
            .run_f32_outputs(
                &[OnnxInput::F32 {
                    name: "X",
                    data: &[0.0, 0.5, 255.0],
                    shape: &[3],
                }],
                &["Y", "S", "Z"],
            )
            .unwrap();
        assert_eq!(out[0], vec![0.0, 0.0, 255.0]);
    }

    // M15: Split opset 18 len 7 into 3 -> [3, 3, 1], and I64 precision preserved.
    {
        let m = build_onnx_model(
            18,
            &["X"],
            &["D", "B", "C"],
            &[pb_tensor_i64("Base", &[3], &[16_777_216, 0, 0])],
            &[
                pb_node(
                    "Split",
                    &["X"],
                    &["A", "B", "C"],
                    &[pb_attr_int("num_outputs", 3)],
                ),
                pb_node("Sub", &["A", "Base"], &["D"], &[]),
            ],
        );
        let sess = load_onnx_bytes("m15", &m).unwrap();
        let out = sess
            .run_f32_outputs_with_shapes(
                &[OnnxInput::I64 {
                    name: "X",
                    data: &[16_777_217, 2, 3, 4, 5, 6, 7],
                    shape: &[7],
                }],
                &["D", "B", "C"],
            )
            .unwrap();
        assert_eq!(out[0].1, vec![3]);
        assert_eq!(out[0].0[0], 1.0, "M15 I64 precision lost during Split!");
        assert_eq!(out[1].1, vec![3]);
        assert_eq!(out[2].1, vec![1]);
    }

    // M16: Constant value_ints=[2, 3] feeds Reshape; empty Constant returns Err.
    {
        let m = build_onnx_model(
            13,
            &["X"],
            &["Y"],
            &[],
            &[
                pb_node("Constant", &[], &["S"], &[pb_attr_ints("value_ints", &[2, 3])]),
                pb_node("Reshape", &["X", "S"], &["Y"], &[]),
            ],
        );
        let sess = load_onnx_bytes("m16", &m).unwrap();
        let out = sess
            .run_f32_outputs_with_shapes(
                &[OnnxInput::F32 { name: "X", data: &[1.0; 6], shape: &[6] }],
                &["Y"],
            )
            .unwrap();
        assert_eq!(out[0].1, vec![2, 3]);

        let m_empty = build_onnx_model(13, &[], &["Y"], &[], &[pb_node("Constant", &[], &["Y"], &[])]);
        assert!(load_onnx_bytes("m16_e", &m_empty).is_err());
    }

    // M17: Expand zero dim preserved; Gather out-of-bounds rejected.
    {
        let m = build_onnx_model(
            13,
            &["X"],
            &["Y"],
            &[pb_tensor_i64("S", &[2], &[0, 3])],
            &[pb_node("Expand", &["X", "S"], &["Y"], &[])],
        );
        let sess = load_onnx_bytes("m17_e", &m).unwrap();
        let out = sess
            .run_f32_outputs_with_shapes(
                &[OnnxInput::F32 { name: "X", data: &[1.0, 2.0, 3.0], shape: &[1, 3] }],
                &["Y"],
            )
            .unwrap();
        assert_eq!(out[0].1, vec![0, 3]);
        assert!(out[0].0.is_empty());

        let mg = build_onnx_model(
            13,
            &["X"],
            &["Y"],
            &[pb_tensor_i64("I", &[1], &[3])],
            &[pb_node("Gather", &["X", "I"], &["Y"], &[])],
        );
        let sg = load_onnx_bytes("m17_g", &mg).unwrap();
        assert!(sg
            .run_f32_outputs(
                &[OnnxInput::F32 { name: "X", data: &[10.0, 20.0, 30.0], shape: &[3] }],
                &["Y"],
            )
            .is_err());
    }

    // L03: Flatten 1D [3] with default axis=1 -> [3, 1].
    {
        let m = build_onnx_model(
            13,
            &["X"],
            &["Y"],
            &[],
            &[pb_node("Flatten", &["X"], &["Y"], &[])],
        );
        let sess = load_onnx_bytes("l03", &m).unwrap();
        let out = sess
            .run_f32_outputs_with_shapes(
                &[OnnxInput::F32 { name: "X", data: &[1.0, 2.0, 3.0], shape: &[3] }],
                &["Y"],
            )
            .unwrap();
        assert_eq!(out[0].1, vec![3, 1]);
    }
}

// -- H21-H22, M28: w4m.rs regressions ---------------------------------------

fn make_mask(lang: &str, task: &str, bias: Option<Vec<Vec<f32>>>) -> anyhow::Result<TaskMaskTable> {
    let layers = (0..NUM_TOTAL_MOE_LAYERS)
        .map(|l| LayerMaskJson {
            layer: l,
            keep_experts: vec![0, 1],
            expert_mass: vec![0.5, 0.5],
        })
        .collect();
    TaskMaskTable::from_json(TaskMaskFileJson {
        schema_version: 2,
        base_model_blake3: String::new(),
        language: lang.to_string(),
        task_id: task.to_string(),
        layers,
        router_bias: bias,
        ..Default::default()
    })
}

#[test]
fn h21_h22_m28_w4m_regressions() {
    // H21: router_bias 70000.0 overflows FP16 -> rejected with layer/expert context.
    let mut bad_bias = vec![vec![0.0f32; DEFAULT_NUM_EXPERTS]; NUM_TRUNK_LAYERS];
    bad_bias[5][7] = 70_000.0;
    let err = make_mask("ja", "think_ja_in_zh", Some(bad_bias)).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("layer 5") && msg.contains("expert 7"), "unexpected err: {msg}");

    // 40-row valid router_bias leaves layer 40 zeroed.
    let ok_bias = vec![vec![0.5f32; DEFAULT_NUM_EXPERTS]; NUM_TRUNK_LAYERS];
    let ok_t = make_mask("ja", "think_ja_in_zh", Some(ok_bias)).unwrap();
    assert_eq!(ok_t.router_bias.as_ref().unwrap()[40][0], 0);

    // H22: duplicate TaskId (with bias then without) rejected; mixed languages rejected.
    let t_no_bias = make_mask("ja", "think_ja_in_zh", None).unwrap();
    assert!(ActiveUnionPlan::build(&[ok_t.clone(), t_no_bias], None).is_err());

    // Listen masks with his_lang ("zh") or "shared" are explicitly allowed alongside her_lang ("ja"),
    // while mixed languages across non-Listen (Think) tasks remain strictly rejected.
    let t_listen_zh = make_mask("zh", "listen_his_zh", None).unwrap();
    assert!(ActiveUnionPlan::build(&[ok_t.clone(), t_listen_zh], None).is_ok());

    let t_think_zh = make_mask("zh", "speech_zh", None).unwrap();
    assert!(ActiveUnionPlan::build(&[ok_t, t_think_zh], None).is_err());

    // M28: truncated file coalesced read returns Err cleanly (no panic/underflow).
    let find_python_for_m28 = || -> Option<String> {
        let candidates: Vec<String> = std::env::var("WIFE_TEST_PYTHON")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && std::path::Path::new(s).is_file())
            .into_iter()
            .chain(std::iter::once("python".to_string()))
            .collect();
        for py in candidates {
            let ok = std::process::Command::new(&py)
                .args(["-c", "import numpy, blake3"])
                .output()
                .is_ok_and(|o| o.status.success());
            if ok {
                return Some(py);
            }
        }
        eprintln!("[skip] no Python interpreter with required modules (numpy, blake3)");
        None
    };
    if let (Some(tools_dir), Some(py)) = (
        std::env::var("WIFE_BRAIN_TOOLS_DIR")
            .ok()
            .filter(|s| !s.is_empty() && std::path::Path::new(s).is_dir()),
        find_python_for_m28(),
    ) {
        let dir = temp_dir("m28");
        let w4m_path = dir.join("trunc.w4m");
        let script = format!(
            r#"
import os, sys, json, struct, zlib
sys.path.insert(0, os.environ['WIFE_BRAIN_TOOLS_DIR'])
from qwen4_engine import w4m_format as wf
out = r"{}"
cfg = json.dumps({{"model_type": "t"}}).encode("utf-8")
cfg_sec = cfg + b"\x00" * (4096 - len(cfg))
td_raw = wf.TensorDesc("w", 24576, 210, (1, 256), wf.WeightCodec.Q6_K, 0, 0).pack()
td_sec = td_raw + b"\x00" * (4096 - len(td_raw))
slab0 = b"\x11" * 128 + b"\x00" * 16
entries = [wf.ExpertSlabEntry(0, 0, wf.WeightCodec.HUFF_Q4, 0, 28672, len(slab0), zlib.crc32(slab0))]
ex_raw = b"".join(e.pack() for e in entries)
ex_sec = ex_raw + b"\x00" * (4096 - len(ex_raw))
lms_sec = struct.pack("<I", 256) + b"\x00" * (4096 - 4)
cb_sec = bytes([0x10] * 128) + b"\x00" * (4096 - 128)
hdr = wf.W4mHeader(
    num_layers=1, num_total_moe_layers=1, num_experts=1, top_k=1,
    config_offset=4096, config_bytes=len(cfg),
    tensor_dir_offset=8192, tensor_dir_count=1,
    expert_index_offset=12288, layer_max_slab_offset=16384,
    codebook_offset=20480, codebook_bytes=128, total_file_bytes=32768,
)
with open(out, "wb") as f:
    f.write(hdr.pack() + b"\x00" * (4096 - wf.W4M_HEADER_SIZE) + cfg_sec + td_sec + ex_sec + lms_sec + cb_sec)
    f.write(b"\xAA" * 210 + b"\x00" * (4096 - 210))
    f.write(slab0 + b"\x00" * (4096 - len(slab0)))
"#,
            w4m_path.display()
        );
        let out = std::process::Command::new(py)
            .env("WIFE_BRAIN_TOOLS_DIR", &tools_dir)
            .arg("-c")
            .arg(&script)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let mut wf = W4mFile::open(&w4m_path).unwrap();
        // Simulate shortened file / out-of-bounds slab extent (Windows forbids set_len on live mmap).
        wf.expert_index[0].file_offset = 40_960;
        assert!(wf.read_expert_slabs_coalesced(&[(0, 0)], 4096).is_err());
        wf.expert_index[0].file_offset = 28_672;
        wf.expert_index[0].byte_len = 8_192;
        assert!(wf.read_expert_slabs_coalesced(&[(0, 0)], 4096).is_err());
        drop(wf);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

// -- H19, M26-M27, L01, H20: VMM & VramGuard failure-injection tests --------

#[cfg(not(cpu_only))]
mod vmm_tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    use anyhow::{bail, Result};
    use wife_infer::cuda_ffi::{CUdeviceptr, CUmemGenericAllocationHandle};
    use wife_infer::vmm::{take_residual_vmm_cleanup, VmmOps, VmmPool, VMM_CHUNK_BYTES};
    use wife_infer::vram_guard::{VramGuard, VramLayoutMode};

    static TEST_GPU_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[derive(Default)]
    struct MockState {
        next_handle: AtomicUsize,
        fail_map: AtomicBool,
        fail_set_access: AtomicBool,
        fail_unmap: AtomicBool,
        fail_release: AtomicBool,
        fail_addr_free: AtomicBool,
        set_access_calls: AtomicUsize,
        release_calls: AtomicUsize,
        unmap_calls: AtomicUsize,
        addr_free_calls: AtomicUsize,
    }

    struct MockVmmOps(Arc<MockState>);
    impl VmmOps for MockVmmOps {
        fn init_device(&self, _device: i32) -> Result<()> {
            Ok(())
        }
        fn create(&self, _size: usize, _device: i32) -> Result<CUmemGenericAllocationHandle> {
            Ok((self.0.next_handle.fetch_add(1, Ordering::Relaxed) + 1) as u64)
        }
        fn map(&self, _addr: CUdeviceptr, _size: usize, _h: CUmemGenericAllocationHandle) -> Result<()> {
            if self.0.fail_map.load(Ordering::Acquire) {
                bail!("injected cuMemMap failure");
            }
            Ok(())
        }
        fn set_access(&self, _addr: CUdeviceptr, _size: usize, _device: i32) -> Result<()> {
            self.0.set_access_calls.fetch_add(1, Ordering::Relaxed);
            if self.0.fail_set_access.load(Ordering::Acquire) {
                bail!("injected cuMemSetAccess failure");
            }
            Ok(())
        }
        fn unmap(&self, _addr: CUdeviceptr, _size: usize) -> Result<()> {
            self.0.unmap_calls.fetch_add(1, Ordering::Relaxed);
            if self.0.fail_unmap.load(Ordering::Acquire) {
                bail!("injected cuMemUnmap failure");
            }
            Ok(())
        }
        fn release(&self, _h: CUmemGenericAllocationHandle) -> Result<()> {
            self.0.release_calls.fetch_add(1, Ordering::Relaxed);
            if self.0.fail_release.load(Ordering::Acquire) {
                bail!("injected cuMemRelease failure");
            }
            Ok(())
        }
        fn address_free(&self, _addr: CUdeviceptr, _size: usize) -> Result<()> {
            self.0.addr_free_calls.fetch_add(1, Ordering::Relaxed);
            if self.0.fail_addr_free.load(Ordering::Acquire) {
                bail!("injected cuMemAddressFree failure");
            }
            Ok(())
        }
    }

    #[test]
    fn h19_m26_m27_vmm_simulated_driver_failures() {
        let _ = take_residual_vmm_cleanup();

        // M26: Map failure releases creation handle immediately (0 pending handles).
        let st = Arc::new(MockState::default());
        st.fail_map.store(true, Ordering::Release);
        let mut pool = VmmPool::from_raw_with_ops(0, VMM_CHUNK_BYTES, 0x1000_0000, 4 * VMM_CHUNK_BYTES, Box::new(MockVmmOps(Arc::clone(&st)))).unwrap();
        assert!(pool.resize_mapped(VMM_CHUNK_BYTES).is_err());
        assert_eq!(st.release_calls.load(Ordering::Acquire), 1);
        assert_eq!(pool.pending_handle_count(), 0);
        assert_eq!(pool.mapped_bytes(), 0);
        pool.close().unwrap();

        // H19: SetAccess + rollback Unmap both fail -> mapped_bytes stays 0, both errors preserved,
        // retry calls SetAccess a second time (never skips authorization).
        let st = Arc::new(MockState::default());
        st.fail_set_access.store(true, Ordering::Release);
        st.fail_unmap.store(true, Ordering::Release);
        let mut pool = VmmPool::from_raw_with_ops(0, VMM_CHUNK_BYTES, 0x2000_0000, 4 * VMM_CHUNK_BYTES, Box::new(MockVmmOps(Arc::clone(&st)))).unwrap();
        let err = pool.resize_mapped(VMM_CHUNK_BYTES).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("SetAccess") && msg.contains("Unmap"), "H19 missing combined errors: {msg}");
        assert_eq!(pool.mapped_bytes(), 0);
        assert_eq!(st.set_access_calls.load(Ordering::Acquire), 1);

        // Retry with same target while SetAccess still failing must call SetAccess again and fail.
        assert!(pool.resize_mapped(VMM_CHUNK_BYTES).is_err());
        assert_eq!(st.set_access_calls.load(Ordering::Acquire), 2);
        assert_eq!(pool.mapped_bytes(), 0);

        // Once SetAccess recovers, retry authorizes and reports Ok(2 MiB).
        st.fail_set_access.store(false, Ordering::Release);
        assert_eq!(pool.resize_mapped(VMM_CHUNK_BYTES).unwrap(), VMM_CHUNK_BYTES);
        assert_eq!(st.set_access_calls.load(Ordering::Acquire), 3);

        // M27: close() is retryable; unmap failure blocks AddressFree; Drop queues residual.
        st.fail_addr_free.store(true, Ordering::Release);
        assert!(pool.close().is_err());
        assert_eq!(st.addr_free_calls.load(Ordering::Acquire), 0); // blocked by fail_unmap
        st.fail_unmap.store(false, Ordering::Release);
        assert!(pool.close().is_err()); // unmap succeeds, address_free fails
        assert_eq!(st.addr_free_calls.load(Ordering::Acquire), 1);
        drop(pool);
        let queued = take_residual_vmm_cleanup();
        assert!(!queued.is_empty(), "M27 failed Drop must enqueue residual resource");
        assert_eq!(queued[0].va_base, 0x2000_0000);
    }

    #[test]
    fn l01_vmm_non_power_of_two_chunk_reserves_cleanly() {
        let _g = TEST_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let mut pool = VmmPool::reserve_with_chunk(0, 12 * 1024 * 1024, 5 * 1024 * 1024).unwrap();
        assert_eq!(pool.granularity(), 6 * 1024 * 1024);
        assert_eq!(pool.resize_mapped(6 * 1024 * 1024).unwrap(), 6 * 1024 * 1024);
        pool.close().unwrap();
    }

    struct FailOnceUnmapOps {
        inner: wife_infer::vmm::CudaVmmOps,
        fail_next_unmap: Arc<AtomicBool>,
    }
    impl VmmOps for FailOnceUnmapOps {
        fn init_device(&self, d: i32) -> Result<()> { self.inner.init_device(d) }
        fn create(&self, s: usize, d: i32) -> Result<CUmemGenericAllocationHandle> { self.inner.create(s, d) }
        fn map(&self, a: CUdeviceptr, s: usize, h: CUmemGenericAllocationHandle) -> Result<()> { self.inner.map(a, s, h) }
        fn set_access(&self, a: CUdeviceptr, s: usize, d: i32) -> Result<()> { self.inner.set_access(a, s, d) }
        fn unmap(&self, a: CUdeviceptr, s: usize) -> Result<()> {
            if self.fail_next_unmap.swap(false, Ordering::AcqRel) {
                bail!("injected mid-switch KV unmap failure");
            }
            self.inner.unmap(a, s)
        }
        fn release(&self, h: CUmemGenericAllocationHandle) -> Result<()> { self.inner.release(h) }
        fn address_free(&self, a: CUdeviceptr, s: usize) -> Result<()> { self.inner.address_free(a, s) }
    }

    #[test]
    fn h20_vram_guard_mid_switch_rollback_and_no_vit_wipe() {
        let _g = TEST_GPU_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let mut guard = VramGuard::new(
            0,
            8 * VMM_CHUNK_BYTES,
            8 * VMM_CHUNK_BYTES,
            4 * VMM_CHUNK_BYTES,
        )
        .unwrap();
        let fail_flag = Arc::new(AtomicBool::new(false));
        let va = guard.kv_pool.va_base();
        let resv = guard.kv_pool.reserved_bytes();
        // Temporarily replace kv_pool with a wrapper sharing the same VA (take ownership without freeing).
        let old_kv = std::mem::replace(
            &mut guard.kv_pool,
            VmmPool::from_raw_with_ops(
                0,
                VMM_CHUNK_BYTES,
                va,
                resv,
                Box::new(FailOnceUnmapOps {
                    inner: wife_infer::vmm::CudaVmmOps,
                    fail_next_unmap: Arc::clone(&fail_flag),
                }),
            )
            .unwrap(),
        );
        // Prevent old_kv from calling cuMemAddressFree on the shared VA by closing? Better: drop via ManuallyDrop
        // because our new kv_pool owns the exact same VA and will free it on Drop.
        std::mem::forget(old_kv);

        guard.expert_pool.resize_mapped(6 * VMM_CHUNK_BYTES).unwrap();
        guard.kv_pool.resize_mapped(6 * VMM_CHUNK_BYTES).unwrap();
        guard.vit_pool.resize_mapped(2 * VMM_CHUNK_BYTES).unwrap();

        let vit_pat: Vec<u32> = (0..512).map(|i| 0xABCD_0000 ^ i).collect();
        let cold_pat: Vec<u32> = (0..512).map(|i| 0xBEEF_0000 ^ i).collect();
        unsafe {
            assert_eq!(
                wife_infer::cuda_ffi::cudaMemcpy(
                    guard.vit_pool.va_base() as *mut _,
                    vit_pat.as_ptr().cast(),
                    vit_pat.len() * 4,
                    wife_infer::cuda_ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                ),
                0
            );
            assert_eq!(
                wife_infer::cuda_ffi::cudaMemcpy(
                    (guard.expert_pool.va_base() + (4 * VMM_CHUNK_BYTES) as u64) as *mut _,
                    cold_pat.as_ptr().cast(),
                    cold_pat.len() * 4,
                    wife_infer::cuda_ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
                ),
                0
            );
        }

        // Inject failure on kv_pool shrink (after vit_pool and expert_pool already shrunk).
        fail_flag.store(true, Ordering::Release);
        let mapped_before = guard.total_mapped_bytes();
        assert!(guard
            .transition_daily_to_game(4 * VMM_CHUNK_BYTES, 2 * VMM_CHUNK_BYTES, 0, 32_768, 64)
            .is_err());
        assert_eq!(guard.layout_mode(), VramLayoutMode::Daily);
        assert_eq!(guard.total_mapped_bytes(), mapped_before);
        assert_eq!(guard.vit_pool.mapped_bytes(), 2 * VMM_CHUNK_BYTES);

        // Verify ViT and cold experts rolled back bit-exact.
        let mut vit_back = vec![0u32; 512];
        let mut cold_back = vec![0u32; 512];
        unsafe {
            assert_eq!(
                wife_infer::cuda_ffi::cudaMemcpy(
                    vit_back.as_mut_ptr().cast(),
                    guard.vit_pool.va_base() as *const _,
                    vit_back.len() * 4,
                    wife_infer::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                ),
                0
            );
            assert_eq!(
                wife_infer::cuda_ffi::cudaMemcpy(
                    cold_back.as_mut_ptr().cast(),
                    (guard.expert_pool.va_base() + (4 * VMM_CHUNK_BYTES) as u64) as *const _,
                    cold_back.len() * 4,
                    wife_infer::cuda_ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
                ),
                0
            );
        }
        assert_eq!(vit_back, vit_pat);
        assert_eq!(cold_back, cold_pat);

        // Valid Game enter with 0 overflow and 0 cold experts (expert target = full 6 chunks).
        guard
            .transition_daily_to_game(6 * VMM_CHUNK_BYTES, 6 * VMM_CHUNK_BYTES, 0, 32_768, 64)
            .unwrap();
        assert_eq!(guard.layout_mode(), VramLayoutMode::Game);
        assert_eq!(guard.vit_backup_len(), 2 * VMM_CHUNK_BYTES);

        // Repeated Game enter must fail AND must NOT wipe vit_backup!
        assert!(guard
            .transition_daily_to_game(6 * VMM_CHUNK_BYTES, 6 * VMM_CHUNK_BYTES, 0, 32_768, 64)
            .is_err());
        assert_eq!(guard.layout_mode(), VramLayoutMode::Game);
        assert_eq!(guard.vit_backup_len(), 2 * VMM_CHUNK_BYTES);
    }
}
