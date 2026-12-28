#![cfg(not(cpu_only))]

use wife_infer::codec::{dequantize_q6_k, f16_to_f32, f32_to_f16};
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
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb).sqrt() }
}

fn lcg(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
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

#[test]
fn test_q6k_dp4a_accuracy() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0).unwrap();
    let stream = CudaStream::new_non_blocking().unwrap();
    let mut s = 12345u64;

    for (rows, cols) in [(256, 2048), (256, 8192), (2048, 256), (2048, 512), (128, 2048)] {
        let (wq6, wf32) = make_random_q6k(rows, cols, s);
        let x: Vec<f32> = (0..cols).map(|_| lcg(&mut s)).collect();
        let mut expected = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += wf32[r * cols + c] as f64 * x[c] as f64;
            }
            expected[r] = acc as f32;
        }
        let dw = DeviceBuffer::from_slice(&wq6).unwrap();
        let dx = DeviceBuffer::from_slice(&x).unwrap();
        let dy = DeviceBuffer::<f32>::alloc(rows).unwrap();
        let dxq = DeviceBuffer::<u8>::alloc((cols / 32) * 40).unwrap();

        check_rt(unsafe { qwen4_q6k_gemv_gemm(dw.as_ptr(), dx.as_ptr(), dy.as_ptr() as *mut f32, 1, rows as i32, cols as i32, stream.raw()) }, "q6k").unwrap();
        stream.sync().unwrap();
        let got = dy.to_vec().unwrap();
        let c = cos_sim(&got, &expected);
        println!("[Q6K selfquant] ({rows}x{cols}) cos={c:.8}");
        assert!(c >= 0.9999, "Q6K selfquant ({rows}x{cols}) cos too low: {c}");

        check_rt(unsafe { qwen4_quantize_q8_1(dx.as_ptr(), dxq.as_ptr() as *mut _, (cols / 32) as i32, 1, stream.raw()) }, "q8").unwrap();
        check_rt(unsafe { qwen4_q6k_gemv_from_q8(dw.as_ptr(), dxq.as_ptr() as *const _, dy.as_ptr() as *mut f32, 1, rows as i32, cols as i32, 1.0, 0, 0, stream.raw()) }, "q6k_q8").unwrap();
        stream.sync().unwrap();
        let got2 = dy.to_vec().unwrap();
        let c2 = cos_sim(&got2, &expected);
        println!("[Q6K from_q8]   ({rows}x{cols}) cos={c2:.8}");
        assert!(c2 >= 0.9999, "Q6K from_q8 ({rows}x{cols}) cos too low: {c2}");
    }
}

#[test]
fn test_fixed_q4_q5_unpack_and_moe_dp4a_accuracy() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0).unwrap();
    let stream = CudaStream::new_non_blocking().unwrap();
    let hidden = 256usize;
    let inter = 128usize;
    let mut s = 9999u64;

    for is_q5 in [false, true] {
        let codec = if is_q5 { 21u16 } else { 20u16 };
        let gu_rows = 2 * inter;
        let dn_rows = hidden;
        let gu_sc_n = gu_rows * (hidden / 128);
        let dn_sc_n = dn_rows * (inter / 128);
        let gu_sc: Vec<u16> = (0..gu_sc_n).map(|_| f32_to_f16(0.05 + 0.02 * lcg(&mut s))).collect();
        let dn_sc: Vec<u16> = (0..dn_sc_n).map(|_| f32_to_f16(0.05 + 0.02 * lcg(&mut s))).collect();
        let gu_q: Vec<i8> = (0..gu_rows * hidden).map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            if is_q5 { ((s >> 59) as i8) - 16 } else { ((s >> 60) as i8) - 8 }
        }).collect();
        let dn_q: Vec<i8> = (0..dn_rows * inter).map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            if is_q5 { ((s >> 59) as i8) - 16 } else { ((s >> 60) as i8) - 8 }
        }).collect();

        // Pack MarlinW4 / MarlinW5 slab
        let pack_mat = |q: &[i8], rows: usize, cols: usize| -> Vec<u8> {
            let mut out = Vec::new();
            if !is_q5 {
                for i in (0..rows * cols).step_by(2) {
                    let b = ((q[i] + 8) as u8 & 0xF) | (((q[i + 1] + 8) as u8 & 0xF) << 4);
                    out.push(b);
                }
            } else {
                for i in (0..rows * cols).step_by(8) {
                    let mut w = 0u64;
                    for k in 0..8 {
                        w |= (((q[i + k] + 16) as u64) & 0x1F) << (5 * k);
                    }
                    out.extend_from_slice(&w.to_le_bytes()[..5]);
                }
            }
            out
        };
        let gu_p = pack_mat(&gu_q, gu_rows, hidden);
        let dn_p = pack_mat(&dn_q, dn_rows, inter);
        let align16 = |v: usize| (v + 15) & !15;
        let gu_sc_off = 64usize;
        let gu_data_off = align16(gu_sc_off + gu_sc_n * 2);
        let dn_sc_off = align16(gu_data_off + gu_p.len());
        let dn_data_off = align16(dn_sc_off + dn_sc_n * 2);
        let total = align16(dn_data_off + dn_p.len()) + 16;
        let mut slab = vec![0u8; total];
        let hdr = wife_infer::w4m::ExpertSlabHeader {
            gate_up_scales_off: gu_sc_off as u32,
            gate_up_tile_offs_off: 0,
            gate_up_huff_off: gu_data_off as u32,
            gate_up_sign_off: 0,
            down_scales_off: dn_sc_off as u32,
            down_tile_offs_off: 0,
            down_huff_off: dn_data_off as u32,
            down_sign_off: 0,
            gate_up_words: (gu_p.len() / 4) as u32,
            down_words: (dn_p.len() / 4) as u32,
            codebook_id: 0,
            codec,
            _reserved: [0; 5],
        };
        slab[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
        for (i, &v) in gu_sc.iter().enumerate() { slab[gu_sc_off + 2 * i..gu_sc_off + 2 * i + 2].copy_from_slice(&v.to_le_bytes()); }
        slab[gu_data_off..gu_data_off + gu_p.len()].copy_from_slice(&gu_p);
        for (i, &v) in dn_sc.iter().enumerate() { slab[dn_sc_off + 2 * i..dn_sc_off + 2 * i + 2].copy_from_slice(&v.to_le_bytes()); }
        slab[dn_data_off..dn_data_off + dn_p.len()].copy_from_slice(&dn_p);

        // CPU reference
        let x: Vec<f32> = (0..hidden).map(|_| lcg(&mut s)).collect();
        let mut h = vec![0.0f32; inter];
        for i in 0..inter {
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for c in 0..hidden {
                let sg = f16_to_f32(gu_sc[i * (hidden / 128) + c / 128]);
                let su = f16_to_f32(gu_sc[(inter + i) * (hidden / 128) + c / 128]);
                g += gu_q[i * hidden + c] as f32 * sg * x[c];
                u += gu_q[(inter + i) * hidden + c] as f32 * su * x[c];
            }
            h[i] = (g / (1.0 + (-g).exp())) * u;
        }
        let mut expected = vec![0.0f32; hidden];
        for r in 0..hidden {
            let mut acc = 0.0f32;
            for c in 0..inter {
                let sd = f16_to_f32(dn_sc[r * (inter / 128) + c / 128]);
                acc += dn_q[r * inter + c] as f32 * sd * h[c];
            }
            expected[r] = acc;
        }

        let fixed_sz = unsafe { qwen4_fixed_slab_bytes(if is_q5 { 41 } else { 40 }, hidden as i32, inter as i32) };
        let d_src = DeviceBuffer::from_slice(&slab).unwrap();
        let d_dst = DeviceBuffer::<u8>::alloc(fixed_sz).unwrap();
        check_rt(unsafe { qwen4_unpack_huff_to_fixed_single(d_src.as_ptr(), d_dst.as_ptr() as *mut u8, std::ptr::null(), hidden as i32, inter as i32, stream.raw()) }, "unpack").unwrap();

        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let d_ids = DeviceBuffer::from_slice(&[0i32]).unwrap();
        let d_w = DeviceBuffer::from_slice(&[1.0f32]).unwrap();
        let d_ptrs = DeviceBuffer::from_slice(&[d_dst.as_ptr() as u64]).unwrap();
        let d_y = DeviceBuffer::<f32>::alloc(hidden).unwrap();
        let d_xq = DeviceBuffer::<u8>::alloc((hidden / 32) * 40).unwrap();
        let d_hq = DeviceBuffer::<u8>::alloc((inter / 32) * 40).unwrap();
        let d_eff = DeviceBuffer::<u64>::alloc(1).unwrap();
        let d_sizes = DeviceBuffer::from_slice(&[total as u32]).unwrap();
        let d_stage = DeviceBuffer::<u8>::alloc(total + 256).unwrap();
        let d_unp = DeviceBuffer::<u8>::alloc(fixed_sz).unwrap();
        let ws = Qwen4MoeWorkspace {
            h_act: std::ptr::null_mut(),
            y_tmp: std::ptr::null_mut(),
            sh_gate: std::ptr::null_mut(),
            sh_up: std::ptr::null_mut(),
            sh_scale: std::ptr::null_mut(),
            router_logits: std::ptr::null_mut(),
            staging_base: d_stage.as_ptr() as *mut u8,
            staging_stride: total + 256,
            host_base: u64::MAX,
            host_end: u64::MAX,
            all_slab_sizes: d_sizes.as_ptr(),
            effective_ptrs: d_eff.as_ptr() as *mut *const u8,
            num_experts: 1,
            x_q8: d_xq.as_ptr() as *mut _,
            h_q8: d_hq.as_ptr() as *mut _,
            unpack_scratch: d_unp.as_ptr() as *mut u8,
            unpack_stride: fixed_sz,
        };
        check_rt(unsafe {
            qwen4_fixed_moe_fused_ws(
                d_x.as_ptr(), d_ids.as_ptr(), d_w.as_ptr(),
                d_ptrs.as_ptr() as *const *const u8, std::ptr::null(),
                std::ptr::null(), 0, std::ptr::null(), 0, std::ptr::null(), 0, std::ptr::null(),
                d_y.as_ptr() as *mut f32, ws, 0, 1, hidden as i32, inter as i32, 1, stream.raw()
            )
        }, "fixed_moe").unwrap();
        stream.sync().unwrap();
        let got = d_y.to_vec().unwrap();
        let c = cos_sim(&got, &expected);
        println!("[MOE {}] cos={c:.8} got={:?} exp={:?} nan={}", if is_q5 { "BitplaneQ5" } else { "FixedQ4" }, &got[..4], &expected[..4], got.iter().filter(|v| !v.is_finite()).count());
        assert!(c >= 0.999, "MoE {} cos too low: {c}", if is_q5 { "Q5" } else { "Q4" });
    }
}

#[test]
fn test_hc_combine_norm_q8_and_router_warp_top8() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0).unwrap();
    let stream = CudaStream::new_non_blocking().unwrap();
    let mut s = 777u64;

    // 1. HC-4 combine + pre_mix comparison against qwen4_hc_pre_mix_q6k_ws
    let (hc, d, lr) = (4usize, 2048usize, 256usize);
    let hc_dim = hc * d;
    let res_hc: Vec<f32> = (0..hc_dim).map(|_| lcg(&mut s)).collect();
    let hc_norm: Vec<f32> = (0..hc_dim).map(|_| 0.8 + 0.4 * lcg(&mut s)).collect();
    let (wd, _) = make_random_q6k(lr, hc_dim, s);
    let (wu, _) = make_random_q6k(hc_dim, lr, s + 1);
    let wi_f32: Vec<f32> = (0..hc * hc_dim).map(|_| 0.1 * lcg(&mut s)).collect();
    let wi_f16: Vec<u16> = wi_f32.iter().map(|&v| f32_to_f16(v)).collect();

    let d_res = DeviceBuffer::from_slice(&res_hc).unwrap();
    let d_norm = DeviceBuffer::from_slice(&hc_norm).unwrap();
    let d_wd = DeviceBuffer::from_slice(&wd).unwrap();
    let d_wu = DeviceBuffer::from_slice(&wu).unwrap();
    let d_wi32 = DeviceBuffer::from_slice(&wi_f32).unwrap();
    let d_wi16 = DeviceBuffer::from_slice(&wi_f16).unwrap();
    let d_mix_ref = DeviceBuffer::<f32>::alloc(d).unwrap();
    let d_inj_ref = DeviceBuffer::<f32>::alloc(hc).unwrap();
    let d_mix_new = DeviceBuffer::<f32>::alloc(d).unwrap();
    let d_inj_new = DeviceBuffer::<f32>::alloc(hc).unwrap();
    let d_xn = DeviceBuffer::<f32>::alloc(hc_dim).unwrap();
    let d_xnq = DeviceBuffer::<u8>::alloc((hc_dim / 32) * 40).unwrap();
    let d_lo = DeviceBuffer::<f32>::alloc(lr).unwrap();

    check_rt(unsafe {
        qwen4_hc_pre_mix_q6k_ws(
            d_res.as_ptr(), d_norm.as_ptr(), d_wd.as_ptr().cast(), 1, d_wu.as_ptr().cast(), 1,
            d_wi32.as_ptr(), d_mix_ref.as_ptr() as *mut f32, d_inj_ref.as_ptr() as *mut f32,
            d_xn.as_ptr() as *mut f32, d_lo.as_ptr() as *mut f32, 1, hc as i32, d as i32, lr as i32, 1e-6, stream.raw()
        )
    }, "hc_ref").unwrap();
    check_rt(unsafe {
        qwen4_hc_combine_and_pre_mix_q6k_q8_ws(
            d_res.as_ptr() as *mut f32, std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            d_norm.as_ptr(), d_wd.as_ptr().cast(), 1, d_wu.as_ptr().cast(), 1, d_wi16.as_ptr(),
            d_mix_new.as_ptr() as *mut f32, d_inj_new.as_ptr() as *mut f32,
            d_xn.as_ptr() as *mut f32, d_xnq.as_ptr() as *mut _, d_lo.as_ptr() as *mut f32, std::ptr::null_mut(),
            1, hc as i32, d as i32, lr as i32, 1e-6, stream.raw()
        )
    }, "hc_new").unwrap();
    stream.sync().unwrap();
    let cm = cos_sim(&d_mix_new.to_vec().unwrap(), &d_mix_ref.to_vec().unwrap());
    let ci = cos_sim(&d_inj_new.to_vec().unwrap(), &d_inj_ref.to_vec().unwrap());
    println!("[HC-4] mixed_cos={cm:.8} inject_cos={ci:.8}");
    assert!(cm >= 0.998 && ci >= 0.9999);

    // 2. Router warp-parallel Top-8 exact ID & weight match
    let (ne, top_k) = (256usize, 8usize);
    let x: Vec<f32> = (0..d).map(|_| lcg(&mut s)).collect();
    let gw_f32: Vec<f32> = (0..ne * d).map(|_| 0.1 * lcg(&mut s)).collect();
    let gw_f16: Vec<u16> = gw_f32.iter().map(|&v| f32_to_f16(v)).collect();
    let bias_f16: Vec<u16> = (0..ne).map(|_| f32_to_f16(0.2 * lcg(&mut s))).collect();
    let mask = [0xFFFF_FFFF_FFFF_FFFFu64, 0xAAAA_5555_FFFF_0000u64, 0x0F0F_F0F0_1234_5678u64, 0xFFFF_0000_0000_FFFFu64];

    let mut probs = vec![f32::NEG_INFINITY; ne];
    for e in 0..ne {
        if (mask[e / 64] >> (e % 64)) & 1 != 0 {
            let mut acc = 0.0f32;
            for k in 0..d { acc += f16_to_f32(gw_f16[e * d + k]) * x[k]; }
            probs[e] = acc + f16_to_f32(bias_f16[e]);
        }
    }
    let max_l = probs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = probs.iter().map(|&v| if v.is_finite() { (v - max_l).exp() } else { -1.0 }).collect();
    let sum_e: f32 = exps.iter().filter(|&&v| v >= 0.0).sum();
    let mut norm_p: Vec<f32> = exps.iter().map(|&v| if v >= 0.0 { v / sum_e } else { -1.0 }).collect();
    let mut ref_ids = Vec::new();
    let mut ref_w = Vec::new();
    for _ in 0..top_k {
        let mut bi = 0usize;
        let mut bv = -1.0f32;
        for (i, &v) in norm_p.iter().enumerate() { if v > bv { bv = v; bi = i; } }
        ref_ids.push(bi as i32);
        ref_w.push(bv);
        norm_p[bi] = -1.0;
    }
    let ws_sum: f32 = ref_w.iter().sum();
    for v in &mut ref_w { *v /= ws_sum; }

    let dx = DeviceBuffer::from_slice(&x).unwrap();
    let dgw = DeviceBuffer::from_slice(&gw_f16).unwrap();
    let dmask = DeviceBuffer::from_slice(&mask).unwrap();
    let dbias = DeviceBuffer::from_slice(&bias_f16).unwrap();
    let dsp = DeviceBuffer::from_slice(&[Qwen4StepParams { m_tokens: 1, task_mask_idx: 0, ..Default::default() }]).unwrap();
    let dlogits = DeviceBuffer::<f32>::alloc(ne).unwrap();
    let ddone = DeviceBuffer::from_slice(&[0i32]).unwrap();
    let dids = DeviceBuffer::<i32>::alloc(top_k).unwrap();
    let dw = DeviceBuffer::<f32>::alloc(top_k).unwrap();
    check_rt(unsafe {
        qwen4_router_step_top8_ws(
            dx.as_ptr(), dgw.as_ptr(), dmask.as_ptr(), dbias.as_ptr(), dsp.as_ptr(),
            dlogits.as_ptr() as *mut f32, ddone.as_ptr() as *mut i32, 0, 1, dids.as_ptr() as *mut i32, dw.as_ptr() as *mut f32,
            1, d as i32, ne as i32, top_k as i32, stream.raw()
        )
    }, "router").unwrap();
    stream.sync().unwrap();
    let got_ids = dids.to_vec().unwrap();
    let got_w = dw.to_vec().unwrap();
    let max_dw = got_w.iter().zip(&ref_w).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("[ROUTER] ids_match={} max_dw={max_dw:.8} got={got_ids:?} ref={ref_ids:?}", got_ids == ref_ids);
    assert_eq!(got_ids, ref_ids);
    assert!(max_dw < 1e-5);
}

#[test]
fn test_gdn_core_d128_q8_accuracy() {
    let _g = wife_infer::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0).unwrap();
    let stream = CudaStream::new_non_blocking().unwrap();
    let mut s = 31415u64;
    let (nk, nv, d) = (16usize, 32usize, 128usize);
    let c_dim = (2 * nk + nv) * d;
    let v_dim = nv * d;
    let qkv: Vec<f32> = (0..c_dim).map(|_| 0.3 * lcg(&mut s)).collect();
    let z: Vec<f32> = (0..v_dim).map(|_| 0.5 * lcg(&mut s)).collect();
    let a: Vec<f32> = (0..nv).map(|_| 0.3 * lcg(&mut s)).collect();
    let b: Vec<f32> = (0..nv).map(|_| 0.3 * lcg(&mut s)).collect();
    let conv_w: Vec<f32> = (0..c_dim * 4).map(|_| 0.2 * lcg(&mut s)).collect();
    let a_log: Vec<f32> = (0..nv).map(|_| -1.0 + 0.5 * lcg(&mut s)).collect();
    let dt_bias: Vec<f32> = (0..nv).map(|_| 0.2 * lcg(&mut s)).collect();
    let norm_w: Vec<f32> = (0..d).map(|_| 0.8 + 0.4 * lcg(&mut s)).collect();
    let init_s: Vec<f32> = (0..nv * d * d).map(|_| 0.05 * lcg(&mut s)).collect();
    let init_c: Vec<f32> = (0..c_dim * 3).map(|_| 0.1 * lcg(&mut s)).collect();

    let d_qkv = DeviceBuffer::from_slice(&qkv).unwrap();
    let d_z = DeviceBuffer::from_slice(&z).unwrap();
    let d_a = DeviceBuffer::from_slice(&a).unwrap();
    let d_b = DeviceBuffer::from_slice(&b).unwrap();
    let d_cw = DeviceBuffer::from_slice(&conv_w).unwrap();
    let d_al = DeviceBuffer::from_slice(&a_log).unwrap();
    let d_db = DeviceBuffer::from_slice(&dt_bias).unwrap();
    let d_nw = DeviceBuffer::from_slice(&norm_w).unwrap();

    let d_s_ref = DeviceBuffer::from_slice(&init_s).unwrap();
    let d_c_ref = DeviceBuffer::from_slice(&init_c).unwrap();
    let d_conv_ref = DeviceBuffer::<f32>::alloc(c_dim).unwrap();
    let d_g_ref = DeviceBuffer::<f32>::alloc(v_dim).unwrap();
    check_rt(unsafe {
        qwen4_deltanet_step_f32state_ws(
            std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
            d_cw.as_ptr(), d_al.as_ptr(), d_db.as_ptr(), d_nw.as_ptr(),
            d_s_ref.as_ptr() as *mut f32, d_c_ref.as_ptr() as *mut f32, std::ptr::null_mut(),
            d_qkv.as_ptr() as *mut f32, d_conv_ref.as_ptr() as *mut f32, d_z.as_ptr() as *mut f32,
            d_a.as_ptr() as *mut f32, d_b.as_ptr() as *mut f32, d_g_ref.as_ptr() as *mut f32,
            1, 2048, nk as i32, nv as i32, d as i32, 1e-6, stream.raw()
        )
    }, "gdn_ref").unwrap();

    let d_s_new = DeviceBuffer::from_slice(&init_s).unwrap();
    let d_c_new = DeviceBuffer::from_slice(&init_c).unwrap();
    let d_conv_new = DeviceBuffer::<f32>::alloc(c_dim).unwrap();
    let d_oraw = DeviceBuffer::<f32>::alloc(v_dim).unwrap();
    let d_g_new = DeviceBuffer::<f32>::alloc(v_dim).unwrap();
    let d_gq8 = DeviceBuffer::<u8>::alloc((v_dim / 32) * 40).unwrap();
    check_rt(unsafe {
        qwen4_gdn_core_d128_q8(
            d_qkv.as_ptr(), d_z.as_ptr(), d_a.as_ptr(), d_b.as_ptr(),
            d_cw.as_ptr(), d_al.as_ptr(), d_db.as_ptr(), d_nw.as_ptr(),
            d_s_new.as_ptr() as *mut f32, d_c_new.as_ptr() as *mut f32,
            d_conv_new.as_ptr() as *mut f32, d_oraw.as_ptr() as *mut f32,
            d_g_new.as_ptr() as *mut f32, d_gq8.as_ptr() as *mut _,
            1, nk as i32, nv as i32, d as i32, 1e-6, stream.raw()
        )
    }, "gdn_new").unwrap();
    stream.sync().unwrap();

    let cg = cos_sim(&d_g_new.to_vec().unwrap(), &d_g_ref.to_vec().unwrap());
    let cs = cos_sim(&d_s_new.to_vec().unwrap(), &d_s_ref.to_vec().unwrap());
    let cc = cos_sim(&d_c_new.to_vec().unwrap(), &d_c_ref.to_vec().unwrap());
    println!("[GDN d=128] gated_cos={cg:.8} state_cos={cs:.8} conv_cos={cc:.8}");
    assert!(cg >= 0.99999 && cs >= 0.99999 && cc >= 0.99999);
}
