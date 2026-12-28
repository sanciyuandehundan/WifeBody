#![cfg(not(cpu_only))]

use wife_infer::codec::{dequantize_q6_k, f32_to_f16};
use wife_infer::cuda_ffi::*;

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

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
    u * 2.0 - 1.0
}

fn make_random_q6k(rows: usize, cols: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    assert_eq!(cols % 256, 0);
    let mut s = seed;
    let nb = (rows * cols) / 256;
    let mut raw = vec![0u8; nb * 210];
    for b in 0..nb {
        let blk = &mut raw[b * 210..(b + 1) * 210];
        for i in 0..192 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            blk[i] = (s >> 56) as u8;
        }
        for i in 192..208 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            blk[i] = ((s >> 58) as i8 - 32) as u8;
        }
        let d = f32_to_f16(0.02 + 0.01 * lcg(&mut s));
        blk[208..210].copy_from_slice(&d.to_le_bytes());
    }
    let f = dequantize_q6_k(&raw, rows * cols).unwrap();
    (raw, f)
}

#[path = "step4_step5_accuracy/prefill.rs"]
mod prefill;

#[test]
fn test_step4_q6k_tensor_core_gemm_accuracy() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0).unwrap();
    let stream = CudaStream::new_non_blocking().unwrap();
    let cublas = CublasHandle::new().unwrap();
    let mut s = 20261223u64;

    let d_w_f16 = DeviceBuffer::<u16>::alloc(QWEN4_TC_W_F16_ELEMS).unwrap();
    let d_x_f16 = DeviceBuffer::<u16>::alloc(512 * 8192).unwrap();
    let tc = Qwen4TcWorkspace {
        cublas_handle: cublas.raw(),
        w_f16_scratch: d_w_f16.as_ptr() as *mut u16,
        w_f16_elems: QWEN4_TC_W_F16_ELEMS,
        x_f16_scratch: d_x_f16.as_ptr() as *mut u16,
        x_f16_elems: 512 * 8192,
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
        max_m: 512,
        num_experts: 256,
        top_k: 8,
        active_bound: 256,
        moe_pair_y: std::ptr::null_mut(),
        matrices: std::ptr::null(),
        matrix_count: 0,
    };

    for (m, rows, cols) in [(37, 2048, 2048), (64, 4096, 2048), (256, 512, 2048)] {
        let (wq6, wf32) = make_random_q6k(rows, cols, s);
        let x: Vec<f32> = (0..m * cols).map(|_| lcg(&mut s) * 0.5).collect();
        println!("  [dbg] m={m} rows={rows} wf32[0]={:.4} wf32_max={:.4} x0={:.4} x_max={:.4}",
            wf32[0], wf32.iter().map(|v| v.abs()).fold(0.0f32, f32::max),
            x[0], x.iter().map(|v| v.abs()).fold(0.0f32, f32::max));
        let dw = DeviceBuffer::from_slice(&wq6).unwrap();
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let dy_ref = DeviceBuffer::<f32>::alloc(m * rows).unwrap();
        let dy_tc = DeviceBuffer::<f32>::alloc(m * rows).unwrap();

        check_rt(
            unsafe { qwen4_q6k_gemv_gemm(dw.as_ptr(), dx.as_ptr(), dy_ref.as_ptr() as *mut f32, m as i32, rows as i32, cols as i32, stream.raw()) },
            "q6k_ref",
        )
        .unwrap();
        check_rt(
            unsafe { qwen4_tc_q6k_gemm(tc, dw.as_ptr(), dx.as_ptr(), dy_tc.as_ptr() as *mut f32, m as i32, cols as i32, rows as i32, 1.0, 0.0, rows as i32, stream.raw()) },
            "q6k_tc",
        )
        .unwrap();
        stream.sync().unwrap();

        let a = dy_ref.to_vec().unwrap();
        let b = dy_tc.to_vec().unwrap();
        let packed = DeviceBuffer::<u16>::alloc(rows * cols).unwrap();
        let matrix = Qwen4TcMatrix {
            q6: dw.as_ptr() as usize,
            half_data: packed.as_ptr() as usize,
            elements: rows * cols,
        };
        let resident = Qwen4TcWorkspace { matrices: &matrix, matrix_count: 1, ..tc };
        check_rt(unsafe { qwen4_tc_unpack_matrices(&matrix, 1, stream.raw()) }, "Q6_K resident unpack").unwrap();
        dy_tc.zero_async(&stream).unwrap();
        check_rt(unsafe {
            qwen4_tc_q6k_gemm(resident, dw.as_ptr(), dx.as_ptr(), dy_tc.as_ptr().cast_mut(),
                m as i32, cols as i32, rows as i32, 1.0, 0.0, rows as i32, stream.raw())
        }, "Q6_K resident GEMM").unwrap();
        stream.sync().unwrap();
        let cached = dy_tc.to_vec().unwrap();
        assert!(cached.iter().map(|x| x.to_bits()).eq(b.iter().map(|x| x.to_bits())));
        let mut cpu_r0 = 0.0f64;
        for col in 0..cols {
            cpu_r0 += wf32[col] as f64 * x[col] as f64;
        }
        let max_a = a.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let max_b = b.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let c = cos_sim(&a, &b);
        let na = a.iter().filter(|v| !v.is_finite()).count();
        let nb = b.iter().filter(|v| !v.is_finite()).count();
        let norm_a: f64 = a.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let norm_b: f64 = b.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        println!("[Step4 Q6K TC] m={m} ({rows}x{cols}) cos={c:.8} norm=({norm_a:.2},{norm_b:.2}) max=({max_a:.2},{max_b:.2}) nan=({na},{nb}) a0={:.4} b0={:.4} cpu0={cpu_r0:.4}", a[0], b[0]);
        assert!(c >= 0.9999, "Q6K TC m={m} ({rows}x{cols}) cos too low: {c}");
    }
}

#[test]
fn test_step4_grouped_moe_wmma_fixed_q4_q5_accuracy() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0).unwrap();
    let stream = CudaStream::new_non_blocking().unwrap();
    let cublas = CublasHandle::new().unwrap();
    let mut s = 77777u64;

    let hidden = 256usize;
    let inter = 128usize;
    let num_experts = 16usize;
    let top_k = 4usize;
    let m = 37usize;

    let fixed_q4_bytes = unsafe { qwen4_fixed_slab_bytes(40, hidden as i32, inter as i32) };
    let fixed_q5_bytes = unsafe { qwen4_fixed_slab_bytes(41, hidden as i32, inter as i32) };
    let fixed_stride = fixed_q4_bytes.max(fixed_q5_bytes);

    let pack_slab = |is_q5: bool, seed: &mut u64| -> Vec<u8> {
        let codec = if is_q5 { 21u16 } else { 20u16 };
        let gu_rows = 2 * inter;
        let dn_rows = hidden;
        let gu_sc: Vec<u16> = (0..gu_rows * (hidden / 128))
            .map(|_| f32_to_f16(0.04 + 0.02 * lcg(seed)))
            .collect();
        let dn_sc: Vec<u16> = (0..dn_rows * (inter / 128))
            .map(|_| f32_to_f16(0.04 + 0.02 * lcg(seed)))
            .collect();
        let gen_q = |n: usize, seed: &mut u64| -> Vec<i8> {
            (0..n)
                .map(|_| {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    if is_q5 {
                        ((*seed >> 59) as i8) - 16
                    } else {
                        ((*seed >> 60) as i8) - 8
                    }
                })
                .collect()
        };
        let gu_q = gen_q(gu_rows * hidden, seed);
        let dn_q = gen_q(dn_rows * inter, seed);
        let pack_mat = |q: &[i8]| -> Vec<u8> {
            let mut out = Vec::new();
            if !is_q5 {
                for i in (0..q.len()).step_by(2) {
                    out.push(((q[i] + 8) as u8 & 0xF) | (((q[i + 1] + 8) as u8 & 0xF) << 4));
                }
            } else {
                for i in (0..q.len()).step_by(8) {
                    let mut w = 0u64;
                    for k in 0..8 {
                        w |= (((q[i + k] + 16) as u64) & 0x1F) << (5 * k);
                    }
                    out.extend_from_slice(&w.to_le_bytes()[..5]);
                }
            }
            out
        };
        let gu_b = pack_mat(&gu_q);
        let dn_b = pack_mat(&dn_q);
        let mut slab = vec![0u8; 64];
        let align16 = |x: usize| (x + 15) & !15;
        let gu_sc_off = 64usize;
        let gu_h_off = align16(gu_sc_off + gu_sc.len() * 2);
        let dn_sc_off = align16(gu_h_off + gu_b.len());
        let dn_h_off = align16(dn_sc_off + dn_sc.len() * 2);
        let total = align16(dn_h_off + dn_b.len());
        slab.resize(total, 0u8);
        let hdr = wife_infer::w4m::ExpertSlabHeader {
            gate_up_scales_off: gu_sc_off as u32,
            gate_up_tile_offs_off: 0,
            gate_up_huff_off: gu_h_off as u32,
            gate_up_sign_off: 0,
            down_scales_off: dn_sc_off as u32,
            down_tile_offs_off: 0,
            down_huff_off: dn_h_off as u32,
            down_sign_off: 0,
            gate_up_words: (gu_b.len() / 4) as u32,
            down_words: (dn_b.len() / 4) as u32,
            codebook_id: 0,
            codec,
            _reserved: [0; 5],
        };
        slab[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
        for (i, &v) in gu_sc.iter().enumerate() {
            slab[gu_sc_off + 2 * i..gu_sc_off + 2 * i + 2].copy_from_slice(&v.to_le_bytes());
        }
        slab[gu_h_off..gu_h_off + gu_b.len()].copy_from_slice(&gu_b);
        for (i, &v) in dn_sc.iter().enumerate() {
            slab[dn_sc_off + 2 * i..dn_sc_off + 2 * i + 2].copy_from_slice(&v.to_le_bytes());
        }
        slab[dn_h_off..dn_h_off + dn_b.len()].copy_from_slice(&dn_b);
        slab
    };

    for is_q5 in [false, true] {
        let raw_slabs: Vec<Vec<u8>> = (0..num_experts).map(|_| pack_slab(is_q5, &mut s)).collect();
        let d_raw: Vec<DeviceBuffer<u8>> = raw_slabs.iter().map(|r| DeviceBuffer::from_slice(r).unwrap()).collect();
        let d_fixed: Vec<DeviceBuffer<u8>> = (0..num_experts).map(|_| DeviceBuffer::<u8>::alloc(fixed_stride).unwrap()).collect();
        let src_ptrs: Vec<u64> = d_raw.iter().map(|b| b.as_ptr() as u64).collect();
        let dst_ptrs: Vec<u64> = d_fixed.iter().map(|b| b.as_ptr() as u64).collect();
        let d_src_ptrs = DeviceBuffer::from_slice(&src_ptrs).unwrap();
        let d_dst_ptrs = DeviceBuffer::from_slice(&dst_ptrs).unwrap();
        let d_lut = DeviceBuffer::from_slice(&vec![0u8; 256]).unwrap();

        check_rt(
            unsafe {
                qwen4_unpack_huff_to_fixed_batch(
                    d_src_ptrs.as_ptr() as *const *const u8,
                    d_dst_ptrs.as_ptr() as *const *mut u8,
                    d_lut.as_ptr(),
                    num_experts as i32,
                    hidden as i32,
                    inter as i32,
                    stream.raw(),
                )
            },
            "unpack_batch",
        )
        .unwrap();

        let x: Vec<f32> = (0..m * hidden).map(|_| lcg(&mut s) * 0.5).collect();
        let mut top_ids = vec![0i32; m * top_k];
        let mut top_wts = vec![0.0f32; m * top_k];
        for t in 0..m {
            for k in 0..top_k {
                top_ids[t * top_k + k] = ((t * 3 + k * 5) % num_experts) as i32;
                top_wts[t * top_k + k] = 1.0 / top_k as f32;
            }
        }
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let d_ids = DeviceBuffer::from_slice(&top_ids).unwrap();
        let d_wts = DeviceBuffer::from_slice(&top_wts).unwrap();
        let d_y_ref = DeviceBuffer::from_slice(&vec![0.0f32; m * hidden]).unwrap();
        let d_y_tc = DeviceBuffer::from_slice(&vec![0.0f32; m * hidden]).unwrap();
        // Reference via Step 3 FixedQ4/BitplaneQ5 kernel
        let d_h_act = DeviceBuffer::<f32>::alloc(m * top_k * 2 * inter).unwrap();
        let d_y_tmp = DeviceBuffer::<f32>::alloc(m * top_k * hidden).unwrap();
        let d_sh_g = DeviceBuffer::<f32>::alloc(m * inter).unwrap();
        let d_sh_u = DeviceBuffer::<f32>::alloc(m * inter).unwrap();
        let d_sh_s = DeviceBuffer::<f32>::alloc(m).unwrap();
        let d_rl = DeviceBuffer::<f32>::alloc(m * num_experts).unwrap();
        let d_stg = DeviceBuffer::<u8>::alloc(top_k * 256).unwrap();
        let d_sz = DeviceBuffer::from_slice(&vec![0u32; num_experts]).unwrap();
        let d_eff = DeviceBuffer::<u64>::alloc(top_k).unwrap();
        let d_xq8 = DeviceBuffer::<u8>::alloc(m * (hidden / 32) * 40).unwrap();
        let d_hq8 = DeviceBuffer::<u8>::alloc(m * top_k * (inter / 32) * 40).unwrap();
        let d_unp = DeviceBuffer::<u8>::alloc(top_k * fixed_stride).unwrap();

        let mws = Qwen4MoeWorkspace {
            h_act: d_h_act.as_ptr() as *mut f32,
            y_tmp: d_y_tmp.as_ptr() as *mut f32,
            sh_gate: d_sh_g.as_ptr() as *mut f32,
            sh_up: d_sh_u.as_ptr() as *mut f32,
            sh_scale: d_sh_s.as_ptr() as *mut f32,
            router_logits: d_rl.as_ptr() as *mut f32,
            staging_base: d_stg.as_ptr() as *mut u8,
            staging_stride: 256,
            host_base: 0,
            host_end: 0,
            all_slab_sizes: d_sz.as_ptr(),
            effective_ptrs: d_eff.as_ptr() as *mut *const u8,
            num_experts: num_experts as i32,
            x_q8: d_xq8.as_ptr() as *mut _,
            h_q8: d_hq8.as_ptr() as *mut _,
            unpack_scratch: d_unp.as_ptr() as *mut u8,
            unpack_stride: fixed_stride,
        };

        check_rt(
            unsafe {
                qwen4_fixed_moe_fused_ws(
                    dx.as_ptr(),
                    d_ids.as_ptr(),
                    d_wts.as_ptr(),
                    d_dst_ptrs.as_ptr() as *const *const u8,
                    d_lut.as_ptr(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    d_y_ref.as_ptr() as *mut f32,
                    mws,
                    0,
                    m as i32,
                    hidden as i32,
                    inter as i32,
                    top_k as i32,
                    stream.raw(),
                )
            },
            "moe_ref",
        )
        .unwrap();

        let d_w_f16 = DeviceBuffer::<u16>::alloc(QWEN4_TC_W_F16_ELEMS).unwrap();
        let d_x_f16 = DeviceBuffer::<u16>::alloc(m * hidden).unwrap();
        let d_gc = DeviceBuffer::<i32>::alloc(num_experts).unwrap();
        let d_go = DeviceBuffer::<i32>::alloc(num_experts + 1).unwrap();
        let d_ae = DeviceBuffer::<i32>::alloc(num_experts).unwrap();
        let d_ao = DeviceBuffer::<i32>::alloc(num_experts).unwrap();
        let d_ac = DeviceBuffer::<i32>::alloc(num_experts).unwrap();
        let d_na = DeviceBuffer::<i32>::alloc(1).unwrap();
        let d_st = DeviceBuffer::<i32>::alloc(m * top_k).unwrap();
        let d_sw = DeviceBuffer::<f32>::alloc(m * top_k).unwrap();
        let d_hf = DeviceBuffer::<u16>::alloc(m * top_k * inter).unwrap();
        let d_teff = DeviceBuffer::<u64>::alloc(num_experts).unwrap();
        let d_cm = DeviceBuffer::<i32>::alloc(num_experts).unwrap();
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
            num_experts: num_experts as i32,
            top_k: top_k as i32,
            active_bound: num_experts as i32,
            moe_pair_y: d_py.as_ptr() as *mut f32,
            matrices: std::ptr::null(),
            matrix_count: 0,
        };

        check_rt(
            unsafe {
                qwen4_tc_grouped_moe_fixed(
                    tc,
                    dx.as_ptr(),
                    d_ids.as_ptr(),
                    d_wts.as_ptr(),
                    d_dst_ptrs.as_ptr() as *const *const u8,
                    d_lut.as_ptr(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    d_sh_g.as_ptr() as *mut f32,
                    d_sh_u.as_ptr() as *mut f32,
                    d_sh_s.as_ptr() as *mut f32,
                    d_y_tc.as_ptr() as *mut f32,
                    m as i32,
                    hidden as i32,
                    inter as i32,
                    top_k as i32,
                    stream.raw(),
                )
            },
            "moe_grouped_tc",
        )
        .unwrap();
        stream.sync().unwrap();

        let a = d_y_ref.to_vec().unwrap();
        let b = d_y_tc.to_vec().unwrap();
        let c = cos_sim(&a, &b);
        let na = a.iter().filter(|v| !v.is_finite()).count();
        let nb = b.iter().filter(|v| !v.is_finite()).count();
        let norm_a: f64 = a.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let norm_b: f64 = b.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let label = if is_q5 { "BitplaneQ5" } else { "FixedQ4" };
        println!("[Step4 GroupedMoE WMMA {label}] m={m} cos={c:.8} norm_ref={norm_a:.4} norm_tc={norm_b:.4} nan=({na},{nb}) a0..3={:?} b0..3={:?}", &a[..4], &b[..4]);
        assert!(c >= 0.999, "GroupedMoE {label} cos too low: {c}");

        // Prefill MoE reduction must be bitwise deterministic across 16 repeated runs (guards against fp32 atomicAdd reorder).
        let first_bits: Vec<u32> = b.iter().map(|v| v.to_bits()).collect();
        for rep in 0..16 {
            check_rt(
                unsafe {
                    qwen4_tc_grouped_moe_fixed(
                        tc,
                        dx.as_ptr(),
                        d_ids.as_ptr(),
                        d_wts.as_ptr(),
                        d_dst_ptrs.as_ptr() as *const *const u8,
                        d_lut.as_ptr(),
                        std::ptr::null(),
                        0,
                        std::ptr::null(),
                        0,
                        std::ptr::null(),
                        0,
                        std::ptr::null(),
                        d_sh_g.as_ptr() as *mut f32,
                        d_sh_u.as_ptr() as *mut f32,
                        d_sh_s.as_ptr() as *mut f32,
                        d_y_tc.as_ptr() as *mut f32,
                        m as i32,
                        hidden as i32,
                        inter as i32,
                        top_k as i32,
                        stream.raw(),
                    )
                },
                "moe_grouped_tc_repeat",
            )
            .unwrap();
            stream.sync().unwrap();
            let again: Vec<u32> = d_y_tc.to_vec().unwrap().iter().map(|v| v.to_bits()).collect();
            assert!(again == first_bits, "GroupedMoE {label} not bit-identical on repeat {rep}");
        }
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn test_m2_q6k_weight_reuse_accuracy() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0).unwrap();
    let stream = CudaStream::new_non_blocking().unwrap();
    let mut s = 1234567u64;

    for (rows, cols) in [(2048usize, 2048usize), (256usize, 4096usize), (1024usize, 512usize)] {
        let (wq6, _) = make_random_q6k(rows, cols, s);
        let x: Vec<f32> = (0..2 * cols).map(|_| lcg(&mut s) * 0.5).collect();
        let dw = DeviceBuffer::from_slice(&wq6).unwrap();
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let d_xq8 = DeviceBuffer::<u8>::alloc(2 * (cols / 32) * 40).unwrap();
        let dy_m1 = DeviceBuffer::<f32>::alloc(2 * rows).unwrap();
        let dy_m2 = DeviceBuffer::<f32>::alloc(2 * rows).unwrap();

        // Reference via sequential m=1
        check_rt(
            unsafe { qwen4_quantize_q8_1(dx.as_ptr(), d_xq8.as_ptr() as *mut _, (cols / 32) as i32, 2, stream.raw()) },
            "quant_q8",
        )
        .unwrap();
        for r in 0..2 {
            let xq_r = unsafe { d_xq8.as_ptr().add(r * (cols / 32) * 40) };
            let y_r = unsafe { dy_m1.as_ptr().add(r * rows) as *mut f32 };
            check_rt(
                unsafe { qwen4_q6k_gemv_from_q8(dw.as_ptr(), xq_r.cast(), y_r, 1, rows as i32, cols as i32, 1.0, 0, 0, stream.raw()) },
                "q6k_m1_q8",
            )
            .unwrap();
        }
        check_rt(
            unsafe { qwen4_q6k_gemv_from_q8(dw.as_ptr(), d_xq8.as_ptr().cast(), dy_m2.as_ptr() as *mut f32, 2, rows as i32, cols as i32, 1.0, 0, 0, stream.raw()) },
            "q6k_m2_q8",
        )
        .unwrap();
        stream.sync().unwrap();

        let a = dy_m1.to_vec().unwrap();
        let b = dy_m2.to_vec().unwrap();
        let c = cos_sim(&a, &b);
        let md = max_abs_diff(&a, &b);
        println!("[M=2 Q6K from_q8] ({rows}x{cols}) cos={c:.8} max_abs_diff={md:.6}");
        assert!(c >= 0.999999 && md <= 1e-3, "M=2 Q6K from_q8 drift: cos={c} md={md}");

        // Also check qwen4_q6k_gemv_gemm (lm_head path)
        check_rt(
            unsafe { qwen4_q6k_gemv_gemm(dw.as_ptr(), dx.as_ptr(), dy_m1.as_ptr() as *mut f32, 1, rows as i32, cols as i32, stream.raw()) },
            "q6k_gemv_0",
        )
        .unwrap();
        check_rt(
            unsafe { qwen4_q6k_gemv_gemm(dw.as_ptr(), dx.as_ptr().add(cols), dy_m1.as_ptr().add(rows) as *mut f32, 1, rows as i32, cols as i32, stream.raw()) },
            "q6k_gemv_1",
        )
        .unwrap();
        check_rt(
            unsafe { qwen4_q6k_gemv_gemm(dw.as_ptr(), dx.as_ptr(), dy_m2.as_ptr() as *mut f32, 2, rows as i32, cols as i32, stream.raw()) },
            "q6k_gemv_m2",
        )
        .unwrap();
        stream.sync().unwrap();
        let a2 = dy_m1.to_vec().unwrap();
        let b2 = dy_m2.to_vec().unwrap();
        let c2 = cos_sim(&a2, &b2);
        let md2 = max_abs_diff(&a2, &b2);
        println!("[M=2 Q6K gemv_gemm] ({rows}x{cols}) cos={c2:.8} max_abs_diff={md2:.6}");
        assert!(c2 >= 0.999999 && md2 <= 1e-3, "M=2 Q6K gemv_gemm drift: cos={c2} md={md2}");
    }
}

#[test]
fn test_m2_union_moe_fixed_q4_q5_accuracy() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0).unwrap();
    let stream = CudaStream::new_non_blocking().unwrap();
    let mut s = 99988877u64;
    let hidden = 512usize;
    let inter = 256usize;
    let num_experts = 16usize;
    let top_k = 4usize;

    let fixed_q4_bytes = unsafe { qwen4_fixed_slab_bytes(40, hidden as i32, inter as i32) };
    let fixed_q5_bytes = unsafe { qwen4_fixed_slab_bytes(41, hidden as i32, inter as i32) };
    let fixed_stride = fixed_q4_bytes.max(fixed_q5_bytes);

    let pack_slab = |is_q5: bool, seed: &mut u64| -> Vec<u8> {
        let codec = if is_q5 { 21u16 } else { 20u16 };
        let gu_rows = 2 * inter;
        let dn_rows = hidden;
        let gu_sc: Vec<u16> = (0..gu_rows * (hidden / 128)).map(|_| f32_to_f16(0.03 + 0.01 * lcg(seed))).collect();
        let dn_sc: Vec<u16> = (0..dn_rows * (inter / 128)).map(|_| f32_to_f16(0.03 + 0.01 * lcg(seed))).collect();
        let gen_q = |n: usize, seed: &mut u64| -> Vec<i8> {
            (0..n).map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                if is_q5 { ((*seed >> 59) as i8) - 16 } else { ((*seed >> 60) as i8) - 8 }
            }).collect()
        };
        let pack_mat = |q: &[i8]| -> Vec<u8> {
            let mut out = Vec::new();
            if !is_q5 {
                for i in (0..q.len()).step_by(2) {
                    out.push(((q[i] + 8) as u8 & 0xF) | (((q[i + 1] + 8) as u8 & 0xF) << 4));
                }
            } else {
                for i in (0..q.len()).step_by(8) {
                    let mut w = 0u64;
                    for k in 0..8 { w |= (((q[i + k] + 16) as u64) & 0x1F) << (5 * k); }
                    out.extend_from_slice(&w.to_le_bytes()[..5]);
                }
            }
            out
        };
        let gu_b = pack_mat(&gen_q(gu_rows * hidden, seed));
        let dn_b = pack_mat(&gen_q(dn_rows * inter, seed));
        let align16 = |x: usize| (x + 15) & !15;
        let gu_sc_off = 64usize;
        let gu_h_off = align16(gu_sc_off + gu_sc.len() * 2);
        let dn_sc_off = align16(gu_h_off + gu_b.len());
        let dn_h_off = align16(dn_sc_off + dn_sc.len() * 2);
        let total = align16(dn_h_off + dn_b.len());
        let mut slab = vec![0u8; total];
        let hdr = wife_infer::w4m::ExpertSlabHeader {
            gate_up_scales_off: gu_sc_off as u32,
            gate_up_tile_offs_off: 0,
            gate_up_huff_off: gu_h_off as u32,
            gate_up_sign_off: 0,
            down_scales_off: dn_sc_off as u32,
            down_tile_offs_off: 0,
            down_huff_off: dn_h_off as u32,
            down_sign_off: 0,
            gate_up_words: (gu_b.len() / 4) as u32,
            down_words: (dn_b.len() / 4) as u32,
            codebook_id: 0,
            codec,
            _reserved: [0; 5],
        };
        slab[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
        for (i, &v) in gu_sc.iter().enumerate() { slab[gu_sc_off + 2 * i..gu_sc_off + 2 * i + 2].copy_from_slice(&v.to_le_bytes()); }
        slab[gu_h_off..gu_h_off + gu_b.len()].copy_from_slice(&gu_b);
        for (i, &v) in dn_sc.iter().enumerate() { slab[dn_sc_off + 2 * i..dn_sc_off + 2 * i + 2].copy_from_slice(&v.to_le_bytes()); }
        slab[dn_h_off..dn_h_off + dn_b.len()].copy_from_slice(&dn_b);
        slab
    };

    for is_q5 in [false, true] {
        let raw_slabs: Vec<Vec<u8>> = (0..num_experts).map(|_| pack_slab(is_q5, &mut s)).collect();
        let d_raw: Vec<DeviceBuffer<u8>> = raw_slabs.iter().map(|r| DeviceBuffer::from_slice(r).unwrap()).collect();
        let d_fixed: Vec<DeviceBuffer<u8>> = (0..num_experts).map(|_| DeviceBuffer::<u8>::alloc(fixed_stride).unwrap()).collect();
        let src_ptrs: Vec<u64> = d_raw.iter().map(|b| b.as_ptr() as u64).collect();
        let dst_ptrs: Vec<u64> = d_fixed.iter().map(|b| b.as_ptr() as u64).collect();
        let d_src_ptrs = DeviceBuffer::from_slice(&src_ptrs).unwrap();
        let d_dst_ptrs = DeviceBuffer::from_slice(&dst_ptrs).unwrap();
        let d_lut = DeviceBuffer::from_slice(&vec![0u8; 256]).unwrap();
        check_rt(
            unsafe {
                qwen4_unpack_huff_to_fixed_batch(
                    d_src_ptrs.as_ptr() as *const *const u8,
                    d_dst_ptrs.as_ptr() as *const *mut u8,
                    d_lut.as_ptr(), num_experts as i32, hidden as i32, inter as i32, stream.raw(),
                )
            },
            "unpack",
        )
        .unwrap();

        let (sh_g_raw, _) = make_random_q6k(inter, hidden, s);
        let (sh_u_raw, _) = make_random_q6k(inter, hidden, s.wrapping_add(1));
        let (sh_d_raw, _) = make_random_q6k(hidden, inter, s.wrapping_add(2));
        let d_sh_gw = DeviceBuffer::from_slice(&sh_g_raw).unwrap();
        let d_sh_uw = DeviceBuffer::from_slice(&sh_u_raw).unwrap();
        let d_sh_dw = DeviceBuffer::from_slice(&sh_d_raw).unwrap();
        let sh_inp: Vec<f32> = (0..hidden).map(|_| lcg(&mut s) * 0.2).collect();
        let d_sh_inp = DeviceBuffer::from_slice(&sh_inp).unwrap();

        // 50% overlap between row 0 [0,1,2,3] and row 1 [2,3,4,5]!
        // Shared experts occupy different top-k slots on the two rows.
        let top_ids = vec![0i32, 1, 2, 3, 3, 4, 2, 5];
        let top_wts = vec![0.4f32, 0.3, 0.2, 0.1, 0.15, 0.25, 0.35, 0.25];
        let x: Vec<f32> = (0..2 * hidden).map(|_| lcg(&mut s) * 0.5).collect();
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let d_ids = DeviceBuffer::from_slice(&top_ids).unwrap();
        let d_wts = DeviceBuffer::from_slice(&top_wts).unwrap();
        let d_y_ref = DeviceBuffer::from_slice(&vec![0.0f32; 2 * hidden]).unwrap();
        let d_y_m2 = DeviceBuffer::from_slice(&vec![0.0f32; 2 * hidden]).unwrap();

        let d_h_act = DeviceBuffer::<f32>::alloc(2 * top_k * 2 * inter).unwrap();
        let d_y_tmp = DeviceBuffer::<f32>::alloc(2 * top_k * hidden).unwrap();
        let d_sh_g = DeviceBuffer::<f32>::alloc(2 * inter).unwrap();
        let d_sh_u = DeviceBuffer::<f32>::alloc(2 * inter).unwrap();
        let d_sh_s = DeviceBuffer::<f32>::alloc(2).unwrap();
        let d_rl = DeviceBuffer::<f32>::alloc(2 * num_experts).unwrap();
        let d_stg = DeviceBuffer::<u8>::alloc(top_k * 256).unwrap();
        let d_sz = DeviceBuffer::from_slice(&vec![0u32; num_experts]).unwrap();
        let d_eff = DeviceBuffer::<u64>::alloc(top_k).unwrap();
        let d_xq8 = DeviceBuffer::<u8>::alloc(2 * (hidden / 32) * 40).unwrap();
        let d_hq8 = DeviceBuffer::<u8>::alloc(2 * top_k * (inter / 32) * 40).unwrap();
        let d_unp = DeviceBuffer::<u8>::alloc(top_k * fixed_stride).unwrap();

        let mws = Qwen4MoeWorkspace {
            h_act: d_h_act.as_ptr() as *mut f32,
            y_tmp: d_y_tmp.as_ptr() as *mut f32,
            sh_gate: d_sh_g.as_ptr() as *mut f32,
            sh_up: d_sh_u.as_ptr() as *mut f32,
            sh_scale: d_sh_s.as_ptr() as *mut f32,
            router_logits: d_rl.as_ptr() as *mut f32,
            staging_base: d_stg.as_ptr() as *mut u8,
            staging_stride: 256,
            host_base: 0,
            host_end: 0,
            all_slab_sizes: d_sz.as_ptr(),
            effective_ptrs: d_eff.as_ptr() as *mut *const u8,
            num_experts: num_experts as i32,
            x_q8: d_xq8.as_ptr() as *mut _,
            h_q8: d_hq8.as_ptr() as *mut _,
            unpack_scratch: d_unp.as_ptr() as *mut u8,
            unpack_stride: fixed_stride,
        };

        for r in 0..2 {
            check_rt(
                unsafe {
                    qwen4_fixed_moe_fused_ws(
                        dx.as_ptr().add(r * hidden),
                        d_ids.as_ptr().add(r * top_k),
                        d_wts.as_ptr().add(r * top_k),
                        d_dst_ptrs.as_ptr() as *const *const u8,
                        d_lut.as_ptr(),
                        d_sh_gw.as_ptr().cast(), 1,
                        d_sh_uw.as_ptr().cast(), 1,
                        d_sh_dw.as_ptr().cast(), 1,
                        d_sh_inp.as_ptr(),
                        d_y_ref.as_ptr().add(r * hidden) as *mut f32,
                        mws, 0, 1, hidden as i32, inter as i32, top_k as i32, stream.raw(),
                    )
                },
                "moe_m1_ref",
            )
            .unwrap();
        }
        check_rt(
            unsafe {
                qwen4_fixed_moe_fused_m2_union_ws(
                    dx.as_ptr(), d_ids.as_ptr(), d_wts.as_ptr(),
                    d_dst_ptrs.as_ptr() as *const *const u8,
                    d_sh_gw.as_ptr().cast(), 1,
                    d_sh_uw.as_ptr().cast(), 1,
                    d_sh_dw.as_ptr().cast(), 1,
                    d_sh_inp.as_ptr(),
                    d_y_m2.as_ptr() as *mut f32,
                    mws, hidden as i32, inter as i32, top_k as i32, stream.raw(),
                )
            },
            "moe_m2_union",
        )
        .unwrap();
        stream.sync().unwrap();

        let a = d_y_ref.to_vec().unwrap();
        let b = d_y_m2.to_vec().unwrap();
        let c = cos_sim(&a, &b);
        let md = max_abs_diff(&a, &b);
        let label = if is_q5 { "BitplaneQ5" } else { "FixedQ4" };
        println!("[M=2 UnionMoE {label}] cos={c:.8} max_abs_diff={md:.6}");
        assert!(c >= 0.999999 && md == 0.0, "M=2 UnionMoE {label} drift: cos={c} md={md}");
    }
}

#[test]
fn test_m2_gdn_post_row0_snapshot_exact() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0).unwrap();
    let stream = CudaStream::new_non_blocking().unwrap();
    let mut s = 42424242u64;
    let nk = 16usize;
    let nv = 32usize;
    let d = 128usize;
    let c_dim = (2 * nk + nv) * d;
    let v_dim = nv * d;

    let qkv: Vec<f32> = (0..2 * c_dim).map(|_| lcg(&mut s) * 0.5).collect();
    let z: Vec<f32> = (0..2 * v_dim).map(|_| lcg(&mut s) * 0.5).collect();
    let a: Vec<f32> = (0..2 * nv).map(|_| lcg(&mut s) * 0.2).collect();
    let b: Vec<f32> = (0..2 * nv).map(|_| lcg(&mut s) * 0.2).collect();
    let conv_w: Vec<f32> = (0..c_dim * 4).map(|_| lcg(&mut s) * 0.2).collect();
    let a_log: Vec<f32> = (0..nv).map(|_| lcg(&mut s) * 0.3).collect();
    let dt_bias: Vec<f32> = (0..nv).map(|_| lcg(&mut s) * 0.3).collect();
    let norm_w: Vec<f32> = (0..d).map(|_| 1.0 + lcg(&mut s) * 0.1).collect();
    let init_s: Vec<f32> = (0..nv * d * d).map(|_| lcg(&mut s) * 0.1).collect();
    let init_c: Vec<f32> = (0..c_dim * 3).map(|_| lcg(&mut s) * 0.2).collect();

    let d_qkv = DeviceBuffer::from_slice(&qkv).unwrap();
    let d_z = DeviceBuffer::from_slice(&z).unwrap();
    let d_a = DeviceBuffer::from_slice(&a).unwrap();
    let d_b = DeviceBuffer::from_slice(&b).unwrap();
    let d_cw = DeviceBuffer::from_slice(&conv_w).unwrap();
    let d_alog = DeviceBuffer::from_slice(&a_log).unwrap();
    let d_dtb = DeviceBuffer::from_slice(&dt_bias).unwrap();
    let d_nw = DeviceBuffer::from_slice(&norm_w).unwrap();

    // Reference: run t=1 row 0, capture state/conv, then run t=1 row 1
    let d_s_ref = DeviceBuffer::from_slice(&init_s).unwrap();
    let d_c_ref = DeviceBuffer::from_slice(&init_c).unwrap();
    let d_co_ref = DeviceBuffer::<f32>::alloc(2 * c_dim).unwrap();
    let d_or_ref = DeviceBuffer::<f32>::alloc(2 * v_dim).unwrap();
    let d_go_ref = DeviceBuffer::<f32>::alloc(2 * v_dim).unwrap();

    check_rt(
        unsafe {
            qwen4_gdn_core_d128_q8(
                d_qkv.as_ptr(), d_z.as_ptr(), d_a.as_ptr(), d_b.as_ptr(),
                d_cw.as_ptr(), d_alog.as_ptr(), d_dtb.as_ptr(), d_nw.as_ptr(),
                d_s_ref.as_ptr() as *mut f32, d_c_ref.as_ptr() as *mut f32,
                d_co_ref.as_ptr() as *mut f32, d_or_ref.as_ptr() as *mut f32,
                d_go_ref.as_ptr() as *mut f32, std::ptr::null_mut(),
                1, nk as i32, nv as i32, d as i32, 1e-6, stream.raw(),
            )
        },
        "gdn_ref_r0",
    )
    .unwrap();
    stream.sync().unwrap();
    let s_r0_ref = d_s_ref.to_vec().unwrap();
    let c_r0_ref = d_c_ref.to_vec().unwrap();

    check_rt(
        unsafe {
            qwen4_gdn_core_d128_q8(
                d_qkv.as_ptr().add(c_dim), d_z.as_ptr().add(v_dim), d_a.as_ptr().add(nv), d_b.as_ptr().add(nv),
                d_cw.as_ptr(), d_alog.as_ptr(), d_dtb.as_ptr(), d_nw.as_ptr(),
                d_s_ref.as_ptr() as *mut f32, d_c_ref.as_ptr() as *mut f32,
                d_co_ref.as_ptr().add(c_dim) as *mut f32, d_or_ref.as_ptr().add(v_dim) as *mut f32,
                d_go_ref.as_ptr().add(v_dim) as *mut f32, std::ptr::null_mut(),
                1, nk as i32, nv as i32, d as i32, 1e-6, stream.raw(),
            )
        },
        "gdn_ref_r1",
    )
    .unwrap();

    // Test: qwen4_gdn_core_d128_q8_m2_snap
    let d_s_m2 = DeviceBuffer::from_slice(&init_s).unwrap();
    let d_c_m2 = DeviceBuffer::from_slice(&init_c).unwrap();
    let d_sn_s = DeviceBuffer::<f32>::alloc(nv * d * d).unwrap();
    let d_sn_c = DeviceBuffer::<f32>::alloc(c_dim * 3).unwrap();
    let d_co_m2 = DeviceBuffer::<f32>::alloc(2 * c_dim).unwrap();
    let d_or_m2 = DeviceBuffer::<f32>::alloc(2 * v_dim).unwrap();
    let d_go_m2 = DeviceBuffer::<f32>::alloc(2 * v_dim).unwrap();

    check_rt(
        unsafe {
            qwen4_gdn_core_d128_q8_m2_snap(
                d_qkv.as_ptr(), d_z.as_ptr(), d_a.as_ptr(), d_b.as_ptr(),
                d_cw.as_ptr(), d_alog.as_ptr(), d_dtb.as_ptr(), d_nw.as_ptr(),
                d_s_m2.as_ptr() as *mut f32, d_c_m2.as_ptr() as *mut f32,
                d_sn_s.as_ptr() as *mut f32, d_sn_c.as_ptr() as *mut f32,
                d_co_m2.as_ptr() as *mut f32, d_or_m2.as_ptr() as *mut f32,
                d_go_m2.as_ptr() as *mut f32, std::ptr::null_mut(),
                nk as i32, nv as i32, d as i32, 1e-6, stream.raw(),
            )
        },
        "gdn_m2_snap",
    )
    .unwrap();
    stream.sync().unwrap();

    let sn_s = d_sn_s.to_vec().unwrap();
    let sn_c = d_sn_c.to_vec().unwrap();
    let go_ref = d_go_ref.to_vec().unwrap();
    let go_m2 = d_go_m2.to_vec().unwrap();
    let s1_ref = d_s_ref.to_vec().unwrap();
    let s1_m2 = d_s_m2.to_vec().unwrap();

    let ds0 = max_abs_diff(&s_r0_ref, &sn_s);
    let dc0 = max_abs_diff(&c_r0_ref, &sn_c);
    let ds1 = max_abs_diff(&s1_ref, &s1_m2);
    let dg = max_abs_diff(&go_ref, &go_m2);
    let cs0 = cos_sim(&s_r0_ref, &sn_s);
    let cg = cos_sim(&go_ref, &go_m2);
    println!("[M=2 GDN post-row-0 snap] snap_S cos={cs0:.8} max_diff={ds0:.8} | snap_C max_diff={dc0:.8} | final_S max_diff={ds1:.8} | gated cos={cg:.8} max_diff={dg:.8}");
    assert_eq!(ds0, 0.0, "post-row-0 GDN state must be bit-exact!");
    assert_eq!(dc0, 0.0, "post-row-0 GDN conv state must be bit-exact!");
    assert_eq!(ds1, 0.0, "post-row-1 GDN state must be bit-exact!");
    assert_eq!(dg, 0.0, "M=2 GDN gated output must be bit-exact!");
}
