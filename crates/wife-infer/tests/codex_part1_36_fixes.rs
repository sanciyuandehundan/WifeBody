#![cfg(not(cpu_only))]

use serde_json::json;
use wife_infer::codec::{f16_to_f32, f32_to_f16};
use wife_infer::cuda_ffi::*;
use wife_infer::grammar::{JsonSchemaFsm, VocabByteIndex};
use wife_infer::sampler::{sample_token, SamplerRng, SamplingConfig};

fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb).sqrt()
    }
}

fn empty_tc_ws(cublas: &CublasHandle, d_w_f16: &DeviceBuffer<u16>, d_x_f16: &DeviceBuffer<u16>) -> Qwen4TcWorkspace {
    Qwen4TcWorkspace {
        cublas_handle: cublas.raw(),
        w_f16_scratch: d_w_f16.as_ptr() as *mut u16,
        w_f16_elems: d_w_f16.len(),
        x_f16_scratch: d_x_f16.as_ptr() as *mut u16,
        x_f16_elems: d_x_f16.len(),
        hc_up_tmp: std::ptr::null_mut(),
        gdn_o_raw: std::ptr::null_mut(),
        qsa_ik_raw: std::ptr::null_mut(),
        qsa_scores: std::ptr::null_mut(),
        qsa_ids: std::ptr::null_mut(),
        moe_grp_counts: std::ptr::null_mut(),
        moe_grp_offsets: std::ptr::null_mut(),
        moe_active_eids: std::ptr::null_mut(),
        moe_active_offs: std::ptr::null_mut(),
        moe_active_cnts: std::ptr::null_mut(),
        moe_n_active: std::ptr::null_mut(),
        moe_sorted_pair: std::ptr::null_mut(),
        moe_sorted_wt: std::ptr::null_mut(),
        moe_h_f16: std::ptr::null_mut(),
        moe_eff_ptrs: std::ptr::null_mut(),
        moe_cold_scratch: std::ptr::null_mut(),
        moe_cold_stride: 0,
        max_cold_slots: 0,
        moe_cold_ids: std::ptr::null_mut(),
        slab_bytes: std::ptr::null(),
        staging: std::ptr::null_mut(),
        staging_stride: 0,
        moe_cold_counter: std::ptr::null_mut(),
        max_m: 64,
        num_experts: 256,
        top_k: 8,
        active_bound: 256,
        moe_pair_y: std::ptr::null_mut(),
        matrices: std::ptr::null(),
        matrix_count: 0,
    }
}

/// Build a uniform FixedQ4 (codec=40) expert slab where every weight equals `val`.
fn build_uniform_fixed_q4_slab(hidden: usize, inter: usize, val: f32) -> Vec<u8> {
    let total = unsafe { qwen4_fixed_slab_bytes(40, hidden as i32, inter as i32) };
    let mut buf = vec![0u8; total];
    let align16 = |x: usize| (x + 15) & !15;
    let gu_rows = 2 * inter;
    let gu_ng = hidden / 128;
    let gu_nb = hidden / 32;
    let gu_sc_off = 64usize;
    let gu_lo_off = align16(gu_sc_off + gu_rows * gu_ng * 2);
    let dn_sc_off = align16(gu_lo_off + gu_rows * gu_nb * 16);
    let dn_lo_off = align16(dn_sc_off + hidden * (inter / 128) * 2);

    // Header matches Qwen4FixedExpertHeader layout in qwen4_moe_kernels.cuh
    buf[0..4].copy_from_slice(&(gu_sc_off as u32).to_le_bytes());
    buf[4..8].copy_from_slice(&(gu_lo_off as u32).to_le_bytes());
    buf[8..12].copy_from_slice(&0u32.to_le_bytes());
    buf[12..16].copy_from_slice(&(dn_sc_off as u32).to_le_bytes());
    buf[16..20].copy_from_slice(&(dn_lo_off as u32).to_le_bytes());
    buf[20..24].copy_from_slice(&0u32.to_le_bytes());
    buf[24..28].copy_from_slice(&(total as u32).to_le_bytes());
    buf[40..42].copy_from_slice(&(hidden as u16).to_le_bytes());
    buf[42..44].copy_from_slice(&40u16.to_le_bytes());
    buf[44..46].copy_from_slice(&(inter as u16).to_le_bytes());

    // q = +1 (nibble 9 -> 9 - 8 = +1), scale = val -> weight = val * 1 = val
    let scale_f16 = f32_to_f16(val).to_le_bytes();
    for i in 0..(gu_rows * gu_ng) {
        buf[gu_sc_off + i * 2..gu_sc_off + i * 2 + 2].copy_from_slice(&scale_f16);
    }
    buf[gu_lo_off..gu_lo_off + gu_rows * gu_nb * 16].fill(0x99);
    for i in 0..(hidden * (inter / 128)) {
        buf[dn_sc_off + i * 2..dn_sc_off + i * 2 + 2].copy_from_slice(&scale_f16);
    }
    buf[dn_lo_off..dn_lo_off + hidden * (inter / 32) * 16].fill(0x99);
    buf
}

#[test]
fn test_h01_h02_tc_router_bias_and_weight_parity() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0).unwrap();
    let stream = CudaStream::new_non_blocking().unwrap();
    let cublas = CublasHandle::new().unwrap();

    let num_experts = 256usize;
    let num_layers = 41usize;
    let hidden = 256usize;
    let top_k = 8usize;
    let d_w_f16 = DeviceBuffer::<u16>::alloc(1024).unwrap();
    let d_x_f16 = DeviceBuffer::<u16>::alloc(hidden * 4).unwrap();
    let tc = empty_tc_ws(&cublas, &d_w_f16, &d_x_f16);

    // Zero input + zero gate weight => zero raw logits for all experts!
    let d_x = DeviceBuffer::from_slice(&vec![0.0f32; hidden]).unwrap();
    let d_gate = DeviceBuffer::from_slice(&vec![0u16; num_experts * hidden]).unwrap();
    // 2 tasks, all experts open
    let d_masks = DeviceBuffer::from_slice(&vec![u64::MAX; 2 * num_layers * 4]).unwrap();
    // Task 0 layer 0 gives expert 5 bias +2.0; Task 1 layer 0 gives expert 10 bias +2.0.
    let mut bias = vec![0u16; 2 * num_layers * num_experts];
    let b2 = f32_to_f16(2.0);
    bias[0 * num_experts + 5] = b2;
    bias[num_layers * num_experts + 10] = b2;
    let d_bias = DeviceBuffer::from_slice(&bias).unwrap();
    let d_logits = DeviceBuffer::<f32>::alloc(num_experts).unwrap();
    let d_done = DeviceBuffer::from_slice(&[0i32]).unwrap();

    for (task_idx, expected_top) in [(0i32, 5i32), (1i32, 10i32)] {
        let mut sp = Qwen4StepParams::default();
        sp.task_mask_idx = task_idx;
        sp.m_tokens = 1;
        let d_sp = DeviceBuffer::from_slice(&[sp]).unwrap();

        let d_tc_ids = DeviceBuffer::<i32>::alloc(top_k).unwrap();
        let d_tc_w = DeviceBuffer::<f32>::alloc(top_k).unwrap();
        let d_dec_ids = DeviceBuffer::<i32>::alloc(top_k).unwrap();
        let d_dec_w = DeviceBuffer::<f32>::alloc(top_k).unwrap();

        check_rt(
            unsafe {
                qwen4_tc_router_top8(
                    tc,
                    d_x.as_ptr(),
                    d_gate.as_ptr(),
                    d_masks.as_ptr(),
                    d_bias.as_ptr(),
                    d_sp.as_ptr().cast(),
                    d_logits.as_ptr() as *mut f32,
                    0,
                    num_layers as i32,
                    d_tc_ids.as_ptr() as *mut i32,
                    d_tc_w.as_ptr() as *mut f32,
                    1,
                    hidden as i32,
                    num_experts as i32,
                    top_k as i32,
                    stream.raw(),
                )
            },
            "tc_router_top8",
        )
        .unwrap();

        check_rt(
            unsafe {
                qwen4_router_step_top8_ws(
                    d_x.as_ptr(),
                    d_gate.as_ptr(),
                    d_masks.as_ptr(),
                    d_bias.as_ptr(),
                    d_sp.as_ptr(),
                    d_logits.as_ptr() as *mut f32,
                    d_done.as_ptr() as *mut i32,
                    0,
                    num_layers as i32,
                    d_dec_ids.as_ptr() as *mut i32,
                    d_dec_w.as_ptr() as *mut f32,
                    1,
                    hidden as i32,
                    num_experts as i32,
                    top_k as i32,
                    stream.raw(),
                )
            },
            "dec_router_top8",
        )
        .unwrap();
        stream.sync().unwrap();

        let tc_ids = d_tc_ids.to_vec().unwrap();
        let tc_w = d_tc_w.to_vec().unwrap();
        let dec_ids = d_dec_ids.to_vec().unwrap();
        let dec_w = d_dec_w.to_vec().unwrap();
        assert_eq!(tc_ids[0], expected_top, "H01 task {task_idx} TC picked wrong top expert");
        assert_eq!(dec_ids[0], expected_top, "H01 task {task_idx} Decode picked wrong top expert");
        assert_eq!(tc_ids, dec_ids, "H01 task {task_idx} expert IDs mismatch");
        let diff = (tc_w[0] - dec_w[0]).abs();
        assert!(
            diff <= 1e-5 && tc_w[0] > 0.5,
            "H02 task {task_idx} weight mismatch: tc={} dec={}",
            tc_w[0],
            dec_w[0]
        );
    }
}

#[test]
fn test_c02_gdn_d128_race_free_and_h03_non_q6_out() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0).unwrap();
    let stream = CudaStream::new_non_blocking().unwrap();
    let cublas = CublasHandle::new().unwrap();

    let (t, nk, nv, d, hidden) = (2usize, 1usize, 2usize, 128usize, 256usize);
    let c_dim = (2 * nk + nv) * d;
    let v_dim = nv * d;

    let mut qkv = vec![0.0f32; t * c_dim];
    for (i, v) in qkv.iter_mut().enumerate() {
        *v = ((i as f32 * 0.173).sin()) * 0.35;
    }
    let z = vec![0.2f32; t * v_dim];
    let a = vec![-0.1f32; t * nv];
    let b = vec![0.3f32; t * nv];
    let conv1d_w = vec![0.25f32; c_dim * 4];
    let a_log = vec![0.0f32; nv];
    let dt_bias = vec![0.0f32; nv];
    let norm_w = vec![1.0f32; d];
    let eps = 1e-6f32;

    let d_qkv = DeviceBuffer::from_slice(&qkv).unwrap();
    let d_z = DeviceBuffer::from_slice(&z).unwrap();
    let d_a = DeviceBuffer::from_slice(&a).unwrap();
    let d_b = DeviceBuffer::from_slice(&b).unwrap();
    let d_cw = DeviceBuffer::from_slice(&conv1d_w).unwrap();
    let d_alog = DeviceBuffer::from_slice(&a_log).unwrap();
    let d_dtb = DeviceBuffer::from_slice(&dt_bias).unwrap();
    let d_nw = DeviceBuffer::from_slice(&norm_w).unwrap();
    let d_conv_out = DeviceBuffer::<f32>::alloc(t * c_dim).unwrap();
    let d_oraw = DeviceBuffer::<f32>::alloc(t * v_dim).unwrap();
    let d_gated_ref = DeviceBuffer::<f32>::alloc(t * v_dim).unwrap();

    // Run generic reference (no split-dv / no shared part_smem reuse)
    let d_state_ref = DeviceBuffer::from_slice(&vec![0.0f32; nv * d * d]).unwrap();
    let d_cstate_ref = DeviceBuffer::from_slice(&vec![0.0f32; c_dim * 3]).unwrap();
    check_rt(
        unsafe {
            qwen4_deltanet_step_f32state_ws(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                d_cw.as_ptr(),
                d_alog.as_ptr(),
                d_dtb.as_ptr(),
                d_nw.as_ptr(),
                d_state_ref.as_ptr() as *mut f32,
                d_cstate_ref.as_ptr() as *mut f32,
                std::ptr::null_mut(),
                d_qkv.as_ptr() as *mut f32,
                d_conv_out.as_ptr() as *mut f32,
                d_z.as_ptr() as *mut f32,
                d_a.as_ptr() as *mut f32,
                d_b.as_ptr() as *mut f32,
                d_gated_ref.as_ptr() as *mut f32,
                t as i32,
                hidden as i32,
                nk as i32,
                nv as i32,
                d as i32,
                eps,
                stream.raw(),
            )
        },
        "gdn_ref",
    )
    .unwrap();
    stream.sync().unwrap();
    let ref_gated = d_gated_ref.to_vec().unwrap();
    let ref_state = d_state_ref.to_vec().unwrap();

    // H03 + C02: qwen4_gdn_core_d128_q8 with FP32 gated_out (null q8 out) must match reference!
    let sentinel = vec![-12345.0f32; t * v_dim];
    let d_gated_q8 = DeviceBuffer::from_slice(&sentinel).unwrap();
    let d_state_q8 = DeviceBuffer::from_slice(&vec![0.0f32; nv * d * d]).unwrap();
    let d_cstate_q8 = DeviceBuffer::from_slice(&vec![0.0f32; c_dim * 3]).unwrap();
    for run in 0..5 {
        d_state_q8.zero_async(&stream).unwrap();
        d_cstate_q8.zero_async(&stream).unwrap();
        d_gated_q8.copy_from_slice(&sentinel).unwrap();
        check_rt(
            unsafe {
                qwen4_gdn_core_d128_q8(
                    d_qkv.as_ptr(),
                    d_z.as_ptr(),
                    d_a.as_ptr(),
                    d_b.as_ptr(),
                    d_cw.as_ptr(),
                    d_alog.as_ptr(),
                    d_dtb.as_ptr(),
                    d_nw.as_ptr(),
                    d_state_q8.as_ptr() as *mut f32,
                    d_cstate_q8.as_ptr() as *mut f32,
                    d_conv_out.as_ptr() as *mut f32,
                    d_oraw.as_ptr() as *mut f32,
                    d_gated_q8.as_ptr() as *mut f32,
                    std::ptr::null_mut(),
                    t as i32,
                    nk as i32,
                    nv as i32,
                    d as i32,
                    eps,
                    stream.raw(),
                )
            },
            "gdn_core_d128_q8",
        )
        .unwrap();
        stream.sync().unwrap();
        let got = d_gated_q8.to_vec().unwrap();
        let got_st = d_state_q8.to_vec().unwrap();
        assert!(got.iter().all(|&v| v != -12345.0 && v.is_finite()), "H03 run {run} left sentinel");
        assert!(cos_sim(&ref_gated, &got) > 0.99999, "C02 run {run} gated mismatch");
        assert!(cos_sim(&ref_state, &got_st) > 0.99999, "C02 run {run} state mismatch");
    }

    // Also test M01: qwen4_tc_gdn_prefill fallback with d=64, M=8 must NOT double-advance conv1d!
    let (t2, nk2, nv2, d2) = (8usize, 1usize, 2usize, 64usize);
    let c2 = (2 * nk2 + nv2) * d2;
    let v2 = nv2 * d2;
    let d_w_f16 = DeviceBuffer::<u16>::alloc(1024).unwrap();
    let d_x_f16 = DeviceBuffer::<u16>::alloc(t2 * hidden).unwrap();
    let mut tc = empty_tc_ws(&cublas, &d_w_f16, &d_x_f16);
    tc.gdn_o_raw = d_oraw.as_ptr() as *mut f32;

    let d_x = DeviceBuffer::from_slice(&vec![0.1f32; t2 * hidden]).unwrap();
    let d_wqkv = DeviceBuffer::from_slice(&vec![0.02f32; c2 * hidden]).unwrap();
    let d_wz = DeviceBuffer::from_slice(&vec![0.02f32; v2 * hidden]).unwrap();
    let d_wa = DeviceBuffer::from_slice(&vec![0.01f32; nv2 * hidden]).unwrap();
    let d_wb = DeviceBuffer::from_slice(&vec![0.01f32; nv2 * hidden]).unwrap();
    let d_wo = DeviceBuffer::from_slice(&vec![0.02f32; hidden * v2]).unwrap();
    let d_cw2 = DeviceBuffer::from_slice(&vec![0.25f32; c2 * 4]).unwrap();
    let d_alog2 = DeviceBuffer::from_slice(&vec![0.0f32; nv2]).unwrap();
    let d_dtb2 = DeviceBuffer::from_slice(&vec![0.0f32; nv2]).unwrap();
    let d_nw2 = DeviceBuffer::from_slice(&vec![1.0f32; d2]).unwrap();
    let d_qkv2 = DeviceBuffer::<f32>::alloc(t2 * c2).unwrap();
    let d_conv2 = DeviceBuffer::<f32>::alloc(t2 * c2).unwrap();
    let d_z2 = DeviceBuffer::<f32>::alloc(t2 * v2).unwrap();
    let d_a2 = DeviceBuffer::<f32>::alloc(t2 * nv2).unwrap();
    let d_b2 = DeviceBuffer::<f32>::alloc(t2 * nv2).unwrap();
    let d_g2 = DeviceBuffer::<f32>::alloc(t2 * v2).unwrap();
    let d_y_tc = DeviceBuffer::<f32>::alloc(t2 * hidden).unwrap();
    let d_y_ref = DeviceBuffer::<f32>::alloc(t2 * hidden).unwrap();
    let d_st_tc = DeviceBuffer::from_slice(&vec![0.0f32; nv2 * d2 * d2]).unwrap();
    let d_cs_tc = DeviceBuffer::from_slice(&vec![0.0f32; c2 * 3]).unwrap();
    let d_st_ref = DeviceBuffer::from_slice(&vec![0.0f32; nv2 * d2 * d2]).unwrap();
    let d_cs_ref = DeviceBuffer::from_slice(&vec![0.0f32; c2 * 3]).unwrap();

    check_rt(
        unsafe {
            qwen4_tc_gdn_prefill(
                tc,
                d_x.as_ptr(),
                d_wqkv.as_ptr().cast(), 0,
                d_wz.as_ptr().cast(), 0,
                d_wa.as_ptr().cast(), 0,
                d_wb.as_ptr().cast(), 0,
                d_wo.as_ptr().cast(), 0,
                d_cw2.as_ptr(), d_alog2.as_ptr(), d_dtb2.as_ptr(), d_nw2.as_ptr(),
                d_st_tc.as_ptr() as *mut f32,
                d_cs_tc.as_ptr() as *mut f32,
                d_qkv2.as_ptr() as *mut f32,
                d_conv2.as_ptr() as *mut f32,
                d_z2.as_ptr() as *mut f32,
                d_a2.as_ptr() as *mut f32,
                d_b2.as_ptr() as *mut f32,
                d_g2.as_ptr() as *mut f32,
                d_y_tc.as_ptr() as *mut f32,
                t2 as i32, hidden as i32, nk2 as i32, nv2 as i32, d2 as i32, eps,
                stream.raw(),
            )
        },
        "tc_gdn_fallback_d64",
    )
    .unwrap();
    check_rt(
        unsafe {
            qwen4_deltanet_step_f32state_ws(
                d_x.as_ptr(),
                d_wqkv.as_ptr(), d_wz.as_ptr(), d_wa.as_ptr(), d_wb.as_ptr(), d_wo.as_ptr(),
                d_cw2.as_ptr(), d_alog2.as_ptr(), d_dtb2.as_ptr(), d_nw2.as_ptr(),
                d_st_ref.as_ptr() as *mut f32,
                d_cs_ref.as_ptr() as *mut f32,
                d_y_ref.as_ptr() as *mut f32,
                d_qkv2.as_ptr() as *mut f32,
                d_conv2.as_ptr() as *mut f32,
                d_z2.as_ptr() as *mut f32,
                d_a2.as_ptr() as *mut f32,
                d_b2.as_ptr() as *mut f32,
                d_g2.as_ptr() as *mut f32,
                t2 as i32, hidden as i32, nk2 as i32, nv2 as i32, d2 as i32, eps,
                stream.raw(),
            )
        },
        "gdn_ref_d64",
    )
    .unwrap();
    stream.sync().unwrap();
    let cs_tc = d_cs_tc.to_vec().unwrap();
    let cs_ref = d_cs_ref.to_vec().unwrap();
    let y_tc = d_y_tc.to_vec().unwrap();
    let y_ref = d_y_ref.to_vec().unwrap();
    assert!(cos_sim(&cs_tc, &cs_ref) > 0.99999, "M01 conv_state mismatch (double advance!)");
    assert!(cos_sim(&y_tc, &y_ref) > 0.99999, "M01 output mismatch (double advance!)");
}

#[test]
fn test_m02_m03_m04_tc_bounds_and_swiglu_bf16_no_overflow() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0).unwrap();
    let stream = CudaStream::new_non_blocking().unwrap();
    let cublas = CublasHandle::new().unwrap();

    // M04: M=17, H=I=256, K=1, uniform weight 1/256, input 256 -> FP32 ref = 65536 (was FP16 Inf!)
    let (m, hidden, inter, top_k) = (17usize, 256usize, 256usize, 1usize);
    let slab = build_uniform_fixed_q4_slab(hidden, inter, 1.0 / 256.0);
    let d_slab = DeviceBuffer::from_slice(&slab).unwrap();
    let d_ptrs = DeviceBuffer::from_slice(&[d_slab.as_ptr() as u64]).unwrap();
    let d_x = DeviceBuffer::from_slice(&vec![256.0f32; m * hidden]).unwrap();
    let d_ids = DeviceBuffer::from_slice(&vec![0i32; m * top_k]).unwrap();
    let d_wts = DeviceBuffer::from_slice(&vec![1.0f32; m * top_k]).unwrap();
    let d_y = DeviceBuffer::<f32>::alloc(m * hidden).unwrap();

    let d_w_f16 = DeviceBuffer::<u16>::alloc(QWEN4_TC_W_F16_ELEMS).unwrap();
    let d_x_f16 = DeviceBuffer::<u16>::alloc(m * hidden).unwrap();
    let d_gc = DeviceBuffer::<i32>::alloc(1).unwrap();
    let d_go = DeviceBuffer::<i32>::alloc(2).unwrap();
    let d_ae = DeviceBuffer::<i32>::alloc(1).unwrap();
    let d_ao = DeviceBuffer::<i32>::alloc(1).unwrap();
    let d_ac = DeviceBuffer::<i32>::alloc(1).unwrap();
    let d_na = DeviceBuffer::<i32>::alloc(1).unwrap();
    let d_st = DeviceBuffer::<i32>::alloc(m * top_k).unwrap();
    let d_sw = DeviceBuffer::<f32>::alloc(m * top_k).unwrap();
    let d_hf = DeviceBuffer::<u16>::alloc(m * top_k * inter).unwrap();
    let d_teff = DeviceBuffer::<u64>::alloc(1).unwrap();
    let d_cm = DeviceBuffer::<i32>::alloc(1).unwrap();
    let d_cc = DeviceBuffer::<i32>::alloc(1).unwrap();
    let d_py = DeviceBuffer::<f32>::alloc(m * top_k * hidden).unwrap();
    let tc = Qwen4TcWorkspace {
        cublas_handle: cublas.raw(),
        w_f16_scratch: d_w_f16.as_ptr() as *mut u16,
        w_f16_elems: QWEN4_TC_W_F16_ELEMS,
        x_f16_scratch: d_x_f16.as_ptr() as *mut u16,
        x_f16_elems: m * hidden,
        hc_up_tmp: std::ptr::null_mut(),
        gdn_o_raw: std::ptr::null_mut(),
        qsa_ik_raw: std::ptr::null_mut(),
        qsa_scores: std::ptr::null_mut(),
        qsa_ids: std::ptr::null_mut(),
        moe_grp_counts: d_gc.as_ptr() as *mut i32,
        moe_grp_offsets: d_go.as_ptr() as *mut i32,
        moe_active_eids: d_ae.as_ptr() as *mut i32,
        moe_active_offs: d_ao.as_ptr() as *mut i32,
        moe_active_cnts: d_ac.as_ptr() as *mut i32,
        moe_n_active: d_na.as_ptr() as *mut i32,
        moe_sorted_pair: d_st.as_ptr() as *mut i32,
        moe_sorted_wt: d_sw.as_ptr() as *mut f32,
        moe_h_f16: d_hf.as_ptr() as *mut u16,
        moe_eff_ptrs: d_teff.as_ptr() as *mut *const u8,
        moe_cold_scratch: std::ptr::null_mut(),
        moe_cold_stride: 0,
        max_cold_slots: 0,
        moe_cold_ids: d_cm.as_ptr() as *mut i32,
        slab_bytes: std::ptr::null(),
        staging: std::ptr::null_mut(),
        staging_stride: 0,
        moe_cold_counter: d_cc.as_ptr() as *mut i32,
        max_m: m as i32,
        num_experts: 1,
        top_k: top_k as i32,
        active_bound: 1,
        moe_pair_y: d_py.as_ptr() as *mut f32,
        matrices: std::ptr::null(),
        matrix_count: 0,
    };

    let project = |ids: &DeviceBuffer<i32>, weights: &DeviceBuffer<f32>| {
        check_rt(
            unsafe {
                qwen4_tc_grouped_moe_fixed(
                    tc,
                    d_x.as_ptr(),
                    ids.as_ptr(),
                    weights.as_ptr(),
                    d_ptrs.as_ptr() as *const *const u8,
                    std::ptr::null(),
                    std::ptr::null(), 0,
                    std::ptr::null(), 0,
                    std::ptr::null(), 0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    d_y.as_ptr() as *mut f32,
                    m as i32,
                    hidden as i32,
                    inter as i32,
                    top_k as i32,
                    stream.raw(),
                )
            },
            "m04_grouped_moe_large_input",
        )
        .unwrap();
        stream.sync().unwrap();
    };
    project(&d_ids, &d_wts);
    let y = d_y.to_vec().unwrap();
    let expected = 65536.0f32;
    let scale_err = (f16_to_f32(f32_to_f16(1.0 / 256.0)) - 1.0 / 256.0).abs();
    assert!(scale_err < 1e-6);
    for (idx, &val) in y.iter().enumerate() {
        assert!(val.is_finite(), "M04 produced non-finite value {val} at {idx}");
        assert!(
            (val - expected).abs() < 128.0,
            "M04 value mismatch at {idx}: got {val}, expected ~{expected}"
        );
    }

    // Reuse the populated scratch above. Absent and zero-weight rows must
    // not consume any previous pair result, including the last partial tile.
    let ids: Vec<_> = (0..m).map(|i| if i % 3 == 0 { -1 } else { 0 }).collect();
    let weights: Vec<_> = (0..m).map(|i| if i % 3 == 1 { 0.0 } else { 1.0 }).collect();
    project(&DeviceBuffer::from_slice(&ids).unwrap(), &DeviceBuffer::from_slice(&weights).unwrap());
    let mixed = d_y.to_vec().unwrap();
    for (i, row) in mixed.chunks_exact(hidden).enumerate() {
        if i % 3 == 2 {
            assert_eq!(row, &y[i * hidden..(i+1)*hidden]);
        } else {
            assert!(row.iter().all(|&v| v == 0.0));
        }
    }

    // M02: misaligned inter=272 must be rejected cleanly by CUDA entrypoint!
    let rc_m02 = unsafe {
        qwen4_tc_grouped_moe_fixed(
            tc,
            d_x.as_ptr(),
            d_ids.as_ptr(),
            d_wts.as_ptr(),
            d_ptrs.as_ptr() as *const *const u8,
            std::ptr::null(),
            std::ptr::null(), 0,
            std::ptr::null(), 0,
            std::ptr::null(), 0,
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            d_y.as_ptr() as *mut f32,
            17,
            256,
            272,
            1,
            stream.raw(),
        )
    };
    assert_ne!(rc_m02, 0, "M02 expected error for inter=272");

    // M03: idx_dim=320 (> 256) must be rejected cleanly by QSA prefill entrypoint!
    let rc_m03 = unsafe {
        qwen4_tc_qsa_prefill_fa2(
            tc,
            d_x.as_ptr(),
            0,
            0,
            std::ptr::null(), 0,
            std::ptr::null(), 0,
            std::ptr::null(), 0,
            std::ptr::null(), 0,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            d_y.as_ptr() as *mut f32,
            std::ptr::null_mut(),
            1,
            16,
            256,
            2,
            1,
            128,
            2,
            320,
            4,
            16,
            64,
            10000.0,
            0,
            0,
            1e-6,
            stream.raw(),
        )
    };
    assert_ne!(rc_m03, 0, "M03 expected error for idx_dim=320");
}

#[test]
fn test_h15_m05_m06_gpu_sampler_penalties_isolation_and_deterministic_tiebreak() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0).unwrap();
    let s1 = CudaStream::new_non_blocking().unwrap();
    let s2 = CudaStream::new_non_blocking().unwrap();

    // H15: presence_penalty=0.5 & repeat_penalty=1.5 on history=[0]
    let logits_p = vec![1.1f32, 1.0];
    let d_lp = DeviceBuffer::from_slice(&logits_p).unwrap();
    let d_hmask = DeviceBuffer::from_slice(&[1u64]).unwrap(); // token 0 seen
    let mut d_out = DeviceBuffer::<i32>::alloc(1).unwrap();
    let mut d_scratch = DeviceBuffer::<u32>::alloc(2048).unwrap();

    // Greedy with presence_penalty=0.5 -> 1.1 - 0.5 = 0.6 < 1.0 => picks 1!
    check_rt(
        unsafe {
            qwen4_sample_token_f32(
                d_lp.as_ptr(),
                2,
                std::ptr::null(),
                d_hmask.as_ptr(),
                0.5,
                1.0,
                std::ptr::null(),
                std::ptr::null(),
                0,
                0.0,
                1,
                1.0,
                0.0,
                d_out.as_mut_ptr(),
                d_scratch.as_mut_ptr(),
                s1.raw(),
            )
        },
        "h15_presence_greedy",
    )
    .unwrap();
    s1.sync().unwrap();
    assert_eq!(d_out.to_vec().unwrap()[0], 1, "H15 presence greedy must pick 1");

    // Radix top_k=2 with repeat_penalty=1.5 -> 1.1 / 1.5 = 0.733 < 1.0 => rand_u=0 picks 1!
    check_rt(
        unsafe {
            qwen4_sample_token_f32(
                d_lp.as_ptr(),
                2,
                std::ptr::null(),
                d_hmask.as_ptr(),
                0.0,
                1.5,
                std::ptr::null(),
                std::ptr::null(),
                0,
                1.0,
                2,
                1.0,
                0.0,
                d_out.as_mut_ptr(),
                d_scratch.as_mut_ptr(),
                s1.raw(),
            )
        },
        "h15_repeat_radix",
    )
    .unwrap();
    s1.sync().unwrap();
    assert_eq!(d_out.to_vec().unwrap()[0], 1, "H15 repeat radix must pick 1");

    // CPU sampler matches GPU for allowed negative presence_penalty
    let mut rng = SamplerRng::new(1);
    let neg_p = SamplingConfig {
        temperature: 0.0,
        top_k: 1,
        presence_penalty: -0.5,
        ..Default::default()
    };
    assert_eq!(sample_token(&[0.8, 1.0], &neg_p, &mut rng, &[0], None).unwrap(), 0);

    // M06: 65536 all-zero logits, K=8, temp=1, top_p=1, rand_u=0 -> ALWAYS picks token 0!
    let zeros = vec![0.0f32; 65536];
    let d_zeros = DeviceBuffer::from_slice(&zeros).unwrap();
    for iter in 0..10 {
        check_rt(
            unsafe {
                qwen4_sample_token_f32(
                    d_zeros.as_ptr(),
                    65536,
                    std::ptr::null(),
                    std::ptr::null(),
                    0.0,
                    1.0,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    1.0,
                    8,
                    1.0,
                    0.0,
                    d_out.as_mut_ptr(),
                    d_scratch.as_mut_ptr(),
                    s1.raw(),
                )
            },
            "m06_zero_tiebreak",
        )
        .unwrap();
        s1.sync().unwrap();
        assert_eq!(
            d_out.to_vec().unwrap()[0],
            0,
            "M06 deterministic tie-break failed on iter {iter}"
        );
    }

    // M05: Two concurrent streams with separate per-runner argmax scratch buffers
    let mut l1 = vec![0.0f32; 4096];
    let mut l2 = vec![0.0f32; 4096];
    l1[7] = 10.0;
    l2[19] = 10.0;
    let d_l1 = DeviceBuffer::from_slice(&l1).unwrap();
    let d_l2 = DeviceBuffer::from_slice(&l2).unwrap();
    let mut d_o1 = DeviceBuffer::<i32>::alloc(1).unwrap();
    let mut d_o2 = DeviceBuffer::<i32>::alloc(1).unwrap();
    let mut d_sc1 = DeviceBuffer::<u32>::alloc(512).unwrap();
    let mut d_sc2 = DeviceBuffer::<u32>::alloc(512).unwrap();
    for _ in 0..20 {
        check_rt(
            unsafe {
                qwen4_argmax_rows_f32(
                    d_l1.as_ptr(),
                    d_o1.as_mut_ptr(),
                    1,
                    4096,
                    d_sc1.as_mut_ptr() as *mut f32,
                    d_sc1.as_mut_ptr().add(256) as *mut i32,
                    s1.raw(),
                )
            },
            "m05_s1",
        )
        .unwrap();
        check_rt(
            unsafe {
                qwen4_argmax_rows_f32(
                    d_l2.as_ptr(),
                    d_o2.as_mut_ptr(),
                    1,
                    4096,
                    d_sc2.as_mut_ptr() as *mut f32,
                    d_sc2.as_mut_ptr().add(256) as *mut i32,
                    s2.raw(),
                )
            },
            "m05_s2",
        )
        .unwrap();
        s1.sync().unwrap();
        s2.sync().unwrap();
        assert_eq!(d_o1.to_vec().unwrap()[0], 7, "M05 stream 1 corrupted");
        assert_eq!(d_o2.to_vec().unwrap()[0], 19, "M05 stream 2 corrupted");
    }
}

#[test]
fn test_m10_m11_m12_m13_fsm_fixes() {
    // M10: enum=[1, 12], vocab=["1", "2"]
    let schema10 = json!({ "enum": [1, 12] });
    let mut fsm10 = JsonSchemaFsm::compile(&schema10);
    let vocab10 = vec![b"1".to_vec(), b"2".to_vec()];
    let idx10 = VocabByteIndex::build(&vocab10);
    assert!(fsm10.advance_bytes(b"1"));
    assert!(fsm10.is_complete(), "M10 '1' must be accepting");
    assert!(fsm10.can_continue(), "M10 '1' must allow continuation '2'");
    assert!(!fsm10.is_terminal(), "M10 '1' must NOT be terminal");
    let mask_no_eos = fsm10.build_token_bitmask_indexed(&vocab10, &idx10, None);
    assert_ne!(mask_no_eos[0] & (1u64 << 1), 0, "M10 bitmask must allow token '2'");
    let vocab10_eos = vec![b"1".to_vec(), b"2".to_vec(), b"<eos>".to_vec()];
    let idx10_eos = VocabByteIndex::build(&vocab10_eos);
    let mask_eos = fsm10.build_token_bitmask_indexed(&vocab10_eos, &idx10_eos, Some(2));
    assert_ne!(mask_eos[0] & (1u64 << 1), 0, "M10 must keep '2' with EOS");
    assert_ne!(mask_eos[0] & (1u64 << 2), 0, "M10 must allow EOS at accepting state");
    assert!(fsm10.collect_forced_tokens_indexed(&vocab10, &idx10, 4).is_empty());
    assert!(fsm10.advance_bytes(b"2"));
    assert!(fsm10.is_terminal(), "M10 '12' must be terminal");

    // M11: enum k00..k64 (65 entries) must NOT silently truncate k64
    let items: Vec<String> = (0..=64).map(|i| format!("k{i:02}")).collect();
    let schema11 = json!({ "enum": items });
    let mut fsm11 = JsonSchemaFsm::compile(&schema11);
    assert!(fsm11.advance_bytes(b"\""));
    assert!(fsm11.can_accept_bytes(b"k64\""), "M11 k64 was silently dropped!");
    assert!(fsm11.advance_bytes(b"k64\""));
    assert!(fsm11.is_terminal());

    // M12: array of number [0, 1] rejects [9, rejects 1.1, accepts 1.0, requires >=1 digit after '.'
    let schema12 = json!({
        "type": "array",
        "items": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
    });
    let mut fsm12 = JsonSchemaFsm::compile(&schema12);
    assert!(fsm12.advance_bytes(b"["));
    assert!(!fsm12.can_accept_bytes(b"9"), "M12 must reject '[9' for range [0,1]");
    assert!(fsm12.can_accept_bytes(b"1."));
    assert!(!fsm12.can_accept_bytes(b"1.1"), "M12 must reject '1.1' for range [0,1]");
    assert!(!fsm12.can_accept_bytes(b"1.]"), "M12 must require >=1 digit after '.'");
    assert!(fsm12.advance_bytes(b"1.0]"));
    assert!(fsm12.is_terminal());

    // M13: minProperties / maxProperties enforced live in FSM
    let schema13_min = json!({
        "type": "object",
        "properties": { "x": { "type": "boolean" } },
        "minProperties": 1
    });
    let mut fsm13 = JsonSchemaFsm::compile(&schema13_min);
    assert!(fsm13.advance_bytes(b"{"));
    assert!(!fsm13.can_accept_bytes(b"}"), "M13 must block early '}}' below minProperties=1");
    assert!(fsm13.advance_bytes(b"\"x\":true}"));
    assert!(fsm13.is_terminal());

    let schema13_max = json!({
        "type": "object",
        "properties": {
            "a": { "type": "boolean" },
            "b": { "type": "boolean" }
        },
        "maxProperties": 1
    });
    let mut fsm13m = JsonSchemaFsm::compile(&schema13_max);
    assert!(fsm13m.advance_bytes(b"{\"a\":true"));
    assert!(fsm13m.can_accept_bytes(b"}"));
    assert!(!fsm13m.can_accept_bytes(b",\"b\":false}"), "M13 must block extra key at maxProperties=1");
}

#[test]
fn test_l02_truncated_w4m_returns_error_not_panic() {
    use wife_infer::dma_pipeline::load_expert_slabs_parallel_4t;
    use wife_infer::w4m::{W4mFile, W4M_FORMAT_VERSION, W4M_MAGIC};

    let tmp_dir = std::env::temp_dir().join(format!("wife_l02_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let full_path = tmp_dir.join("full.w4m");
    let trunc_path = tmp_dir.join("trunc.w4m");

    // Layout: header(512)+pad(3584) | cfg(4096) | td(0) | expert_index(4096) | lms(4096) | cb(4096) | slab0(4096)
    let cfg_off = 4096u64;
    let cfg_bytes = b"{}";
    let td_off = 8192u64;
    let ex_off = 8192u64;
    let lms_off = 12288u64;
    let cb_off = 16384u64;
    let slab_off = 20480u64;
    let slab_len = 4096u32;
    let total_bytes = slab_off + slab_len as u64;

    let mut file_buf = vec![0u8; total_bytes as usize];
    file_buf[0..4].copy_from_slice(&W4M_MAGIC);
    file_buf[4..8].copy_from_slice(&W4M_FORMAT_VERSION.to_le_bytes());
    file_buf[8..12].copy_from_slice(&1u32.to_le_bytes()); // arch_id
    file_buf[16..20].copy_from_slice(&1u32.to_le_bytes()); // num_layers
    file_buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // num_total_moe_layers
    file_buf[24..28].copy_from_slice(&1u32.to_le_bytes()); // num_experts
    file_buf[28..32].copy_from_slice(&1u32.to_le_bytes()); // top_k
    file_buf[32..36].copy_from_slice(&256u32.to_le_bytes()); // hidden_size
    file_buf[36..40].copy_from_slice(&256u32.to_le_bytes()); // moe_intermediate
    file_buf[40..44].copy_from_slice(&16u32.to_le_bytes()); // vocab_size
    file_buf[336..344].copy_from_slice(&cfg_off.to_le_bytes());
    file_buf[344..352].copy_from_slice(&(cfg_bytes.len() as u64).to_le_bytes());
    file_buf[352..360].copy_from_slice(&td_off.to_le_bytes());
    file_buf[360..368].copy_from_slice(&0u64.to_le_bytes()); // tensor_dir_count
    file_buf[368..376].copy_from_slice(&ex_off.to_le_bytes());
    file_buf[376..384].copy_from_slice(&lms_off.to_le_bytes());
    file_buf[384..392].copy_from_slice(&cb_off.to_le_bytes());
    file_buf[392..400].copy_from_slice(&128u64.to_le_bytes()); // codebook_bytes = 1 * HUFF_LUT_SIZE
    file_buf[416..424].copy_from_slice(&total_bytes.to_le_bytes());
    file_buf[cfg_off as usize..cfg_off as usize + cfg_bytes.len()].copy_from_slice(cfg_bytes);
    // ExpertSlabEntry: layer=0, expert_id=0, codec=30, codebook_id=0, file_offset=slab_off, byte_len=slab_len
    let e = ex_off as usize;
    file_buf[e..e + 2].copy_from_slice(&0u16.to_le_bytes());
    file_buf[e + 2..e + 4].copy_from_slice(&0u16.to_le_bytes());
    file_buf[e + 4..e + 6].copy_from_slice(&30u16.to_le_bytes());
    file_buf[e + 6..e + 8].copy_from_slice(&0u16.to_le_bytes());
    file_buf[e + 8..e + 16].copy_from_slice(&slab_off.to_le_bytes());
    file_buf[e + 16..e + 20].copy_from_slice(&slab_len.to_le_bytes());
    file_buf[lms_off as usize..lms_off as usize + 4].copy_from_slice(&slab_len.to_le_bytes());

    std::fs::write(&full_path, &file_buf).unwrap();
    // Truncated copy stops mid-slab!
    std::fs::write(&trunc_path, &file_buf[..slab_off as usize + 64]).unwrap();

    let w4m = W4mFile::open(&full_path).unwrap();
    let res = load_expert_slabs_parallel_4t(&trunc_path, &w4m, &[(0, 0)], 0);
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let err = res.expect_err("L02 truncated w4m must return Err instead of panicking");
    let msg = err.to_string();
    assert!(msg.contains("0") && msg.contains("truncated"), "unexpected L02 error: {msg}");
}
