//! Exact checks for the prefill kernels using short incremental runs of
//! the same projections. Check the state carried into later calls too.

use super::{f32_to_f16, lcg, make_random_q6k};
use std::ptr::{null, null_mut};
use wife_infer::cuda_ffi::*;

fn input(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut seed = seed;
    (0..len).map(|_| lcg(&mut seed) * scale).collect()
}

fn bits(data: &DeviceBuffer<f32>) -> anyhow::Result<Vec<u32>> {
    let values = data.to_vec()?;
    assert!(values.iter().all(|v| v.is_finite()));
    Ok(values.into_iter().map(f32::to_bits).collect())
}

#[test]
fn delta_prefill_matches_incremental_state_and_every_gated_row() -> anyhow::Result<()> {
    let _lock = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0)?;
    let stream = CudaStream::new_non_blocking()?;
    let (m, nk, nv, d) = (37usize, 2usize, 4usize, 128usize);
    let channels = (2 * nk + nv) * d;
    let values = nv * d;
    let device = |len, seed| DeviceBuffer::from_slice(&input(len, seed, 0.7));
    let qkv = device(m * channels, 3)?;
    let z = device(m * values, 5)?;
    let a = device(m * nv, 7)?;
    let b = device(m * nv, 11)?;
    let log = device(nv, 13)?;
    let bias = device(nv, 17)?;
    let norm = device(d, 19)?;
    let weights = device(channels * 4, 23)?;
    let run = |batch| -> anyhow::Result<_> {
        let state = device(nv * d * d, 29)?;
        let tail = device(channels * 3, 31)?;
        let conv = DeviceBuffer::<f32>::alloc(m * channels)?;
        let gated = DeviceBuffer::<f32>::alloc(m * values)?;
        for start in (0..m).step_by(batch) {
            let len = batch.min(m - start);
            check_rt(unsafe {
                qwen4_deltanet_step_f32state_ws(
                    null(), null(), null(), null(), null(), null(),
                    weights.as_ptr(), log.as_ptr(), bias.as_ptr(), norm.as_ptr(),
                    state.as_ptr().cast_mut(), tail.as_ptr().cast_mut(), null_mut(),
                    qkv.as_ptr().add(start * channels).cast_mut(), conv.as_ptr().add(start * channels).cast_mut(),
                    z.as_ptr().add(start * values).cast_mut(),
                    a.as_ptr().add(start * nv).cast_mut(), b.as_ptr().add(start * nv).cast_mut(),
                    gated.as_ptr().add(start * values).cast_mut(), len as i32, d as i32,
                    nk as i32, nv as i32, d as i32, 1.0e-6, stream.raw(),
                )
            }, "delta prefill")?;
        }
        stream.sync()?;
        Ok([bits(&conv)?, bits(&tail)?, bits(&state)?, bits(&gated)?])
    };
    let expected = run(1)?;
    for batch in [4, 7, 8, 13, 37] {
        let actual = run(batch)?;
        for (i, pair) in actual.iter().zip(&expected).enumerate() {
            assert!(pair.0 == pair.1, "delta state {i} changed with batch {batch}");
        }
    }
    Ok(())
}

#[test]
fn dense_attention_preserves_causal_rows_and_partial_pool_groups() -> anyhow::Result<()> {
    let _lock = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0)?;
    let stream = CudaStream::new_non_blocking()?;
    let (m, hidden, nh, nk, ni, di, ratio) = (41usize, 128usize, 4usize, 2usize, 3usize, 64usize, 4usize);
    for d in [128usize, 256] {
        let (qd, kd, id) = (nh * d, nk * d, (ni + 1) * di);
        let x = DeviceBuffer::from_slice(&input(m * hidden, 2, 0.35))?;
        let proj = |width, seed| DeviceBuffer::from_slice(&input(width, seed, 0.1));
        let q = proj(2 * qd * hidden, 3)?;
        let k = proj(kd * hidden, 5)?;
        let v = proj(kd * hidden, 7)?;
        let o = proj(qd * hidden, 11)?;
        let ix: Vec<_> = input(hidden * id, 13, 0.1).into_iter().map(f32_to_f16).collect();
        let ix = DeviceBuffer::from_slice(&ix)?;
        let norm = DeviceBuffer::from_slice(&input(d, 17, 1.3))?;
        let matrix = |data: &DeviceBuffer<f32>| Qwen4Projection {
            weights: data.as_ptr().cast(), slots: [Qwen4ProjectionSlot::default(); 4],
            q6: 0, count: 0, scratch: null_mut(), scratch_bytes: 0, panels: null(),
        };
        let run = |batch| -> anyhow::Result<_> {
            let kv = DeviceBuffer::<u16>::alloc(m * 2 * kd)?;
            let ptrs: Vec<_> = (0..m).map(|i| kv.as_ptr().wrapping_add(i * 2 * kd) as u64).collect();
            let rows = DeviceBuffer::from_slice(&ptrs)?;
            let pool = DeviceBuffer::<u16>::alloc(m / ratio * di)?;
            let tail = DeviceBuffer::<f32>::alloc(ratio * di + 3)?;
            let y = DeviceBuffer::<f32>::alloc(m * hidden)?;
            let scratch = DeviceBuffer::<f32>::alloc(m * (3 * qd + 2 * kd + id + di))?;
            tail.zero_async(&stream)?;
            for start in (0..m).step_by(batch) {
                check_rt(unsafe {
                    qwen4_qsa_prefill_kv_f16_fast(
                        x.as_ptr().add(start * hidden), null(), start as i32, start as i32 + 5,
                        matrix(&q), matrix(&k), matrix(&v), matrix(&o),
                        norm.as_ptr(), norm.as_ptr(), ix.as_ptr(), norm.as_ptr(), norm.as_ptr(),
                        rows.as_ptr(), 0, tail.as_ptr().cast_mut(), pool.as_ptr().cast_mut(),
                        y.as_ptr().add(start * hidden).cast_mut(), scratch.as_ptr().cast_mut(),
                        batch.min(m - start) as i32, m as i32, hidden as i32,
                        nh as i32, nk as i32, d as i32, ni as i32, di as i32,
                        ratio as i32, 64, 64, 1_000_000.0, 11, 11, 1.0e-6, stream.raw(),
                    )
                }, "dense attention prefill")?;
            }
            stream.sync()?;
            Ok((bits(&y)?, kv.to_vec()?, pool.to_vec()?, bits(&tail)?))
        };
        let expected = run(1)?;
        for batch in [2, 5, 7, 12, 41] {
            let actual = run(batch)?;
            assert!(actual == expected, "attention changed for d={d} batch={batch}");
        }
    }
    Ok(())
}

#[test]
fn grouped_decode_replays_live_slots_and_matches_separate_projections() -> anyhow::Result<()> {
    let _lock = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0)?;
    let stream = CudaStream::new_non_blocking()?;
    let cols = 768usize;
    let widths = [257i32, 131, 32, 516];
    let x = DeviceBuffer::from_slice(&input(3 * cols, 91, 0.8))?;
    let step = DeviceBuffer::from_slice(&[Qwen4StepParams::default()])?;
    let scratch = DeviceBuffer::<f32>::alloc(3 * (cols / 32 * 10 + 4 * 4 * 64))?;
    let mut weights = Vec::new();
    let mut adapters = Vec::new();
    let mut descriptors = Vec::new();
    let mut expected = Vec::new();
    let mut actual = Vec::new();
    let mut seed = 593;
    for (j, width) in widths.iter().enumerate() {
        let rows = *width as usize;
        let (raw, _) = make_random_q6k(rows, cols, 91 + j as u64);
        let w = DeviceBuffer::from_slice(&raw)?;
        let mut slots = [Qwen4ProjectionSlot::default(); 4];
        let count = [2, 4, 0, 1][j];
        for (s, slot) in slots.iter_mut().take(count).enumerate() {
            let rank = [16, 37, 64, 9][s];
            let mut halves = |n| (0..n).map(|_| f32_to_f16(lcg(&mut seed))).collect::<Vec<_>>();
            let a = DeviceBuffer::from_slice(&halves(rank * cols))?;
            let b = DeviceBuffer::from_slice(&halves(rank * rows))?;
            *slot = Qwen4ProjectionSlot {
                a: a.as_ptr(), b_t: b.as_ptr(), rank: rank as i32, scale: 0.25 * (s as f32 + 1.0),
            };
            adapters.push((a, b));
        }
        descriptors.push(Qwen4Projection {
            weights: w.as_ptr().cast(), slots, count: count as i32, q6: 1,
            scratch: scratch.as_ptr().cast_mut(), scratch_bytes: scratch.len() * size_of::<f32>(),
            panels: null(),
        });
        weights.push(w);
        expected.push(DeviceBuffer::<f32>::alloc(3 * rows)?);
        actual.push(DeviceBuffer::<f32>::alloc(3 * rows)?);
    }
    let outputs: Vec<_> = actual.iter().map(|b| b.as_ptr().cast_mut()).collect();
    for m in 1..=3 {
        let capture = stream.capture(|| check_rt(unsafe {
            qwen4_project_group(
                descriptors.as_ptr(), outputs.as_ptr(), widths.as_ptr(), widths.len() as i32,
                step.as_ptr(), x.as_ptr(), m, cols as i32, stream.raw(),
            )
        }, "capture grouped projections"))?;
        let graph = capture.instantiate()?;
        for scales in [[1.0, 0.7, 0.0, -0.5], [0.0; 4], [-0.4, 0.0, 1.0, 0.6]] {
            step.copy_from_slice(&[Qwen4StepParams {
                lora_active_count: 4, lora_scale: scales, ..Default::default()
            }])?;
            for j in 0..widths.len() {
                expected[j].zero_async(&stream)?;
                actual[j].zero_async(&stream)?;
                check_rt(unsafe {
                    qwen4_project(descriptors[j], x.as_ptr(), expected[j].as_ptr().cast_mut(),
                        step.as_ptr(), m, cols as i32, widths[j], stream.raw())
                }, "independent projection")?;
            }
            graph.launch(&stream)?;
            stream.sync()?;
            for (j, (a, b)) in actual.iter().zip(&expected).enumerate() {
                assert!(bits(a)? == bits(b)?, "group matrix {j} changed with m={m} and scales={scales:?}");
            }
        }
    }
    Ok(())
}

#[test]
fn batched_q6_projection_matches_direct_q6_and_ordered_adapters() -> anyhow::Result<()> {
    use wife_infer::codec::f16_to_f32;
    let _lock = GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    init_cuda_device(0)?;
    let stream = CudaStream::new_non_blocking()?;
    let mut seed = 271u64;
    let params = Qwen4StepParams {
        lora_active_count: 4,
        lora_scale: [1.0, 0.7, 0.0, -0.5],
        ..Default::default()
    };
    let step = DeviceBuffer::from_slice(&[params])?;
    // Odd block count, partial channel tile and partial token tiles.
    let (cols, rows) = (768, 257);
    let (weights, _) = make_random_q6k(rows, cols, seed);
    let weights = DeviceBuffer::from_slice(&weights)?;
    let blocks = rows * cols / 256;
    let panel_bytes = unsafe { qwen4_projection_panel_bytes() };
    let packed = DeviceBuffer::<u8>::alloc(blocks * panel_bytes)?;
    check_rt(unsafe {
        qwen4_pack_projection(weights.as_ptr(), packed.as_ptr().cast_mut(), blocks, stream.raw())
    }, "pack Q6")?;
    let mut slots = [Qwen4ProjectionSlot::default(); 4];
    let mut adapters = Vec::new();
    for (s, rank) in [16, 37, 64, 9].into_iter().enumerate() {
        let mut halves = |n| (0..n).map(|_| f32_to_f16(lcg(&mut seed))).collect::<Vec<_>>();
        let a = halves(rank * cols);
        let b = halves(rank * rows);
        let b_t: Vec<_> = (0..rank * rows).map(|i| b[i % rows * rank + i / rows]).collect();
        let da = DeviceBuffer::from_slice(&a)?;
        let db = DeviceBuffer::from_slice(&b_t)?;
        slots[s] = Qwen4ProjectionSlot {
            a: da.as_ptr(), b_t: db.as_ptr(), rank: rank as i32, scale: 0.25 * (s as f32 + 1.0),
        };
        adapters.push((a, b, da, db));
    }
    for m in [1usize, 2, 3, 4, 7, 8, 37] {
        let x: Vec<_> = (0..m * cols).map(|_| lcg(&mut seed)).collect();
        let dx = DeviceBuffer::from_slice(&x)?;
        let reference = DeviceBuffer::<f32>::alloc(m * rows)?;
        let result = DeviceBuffer::<f32>::alloc(m * rows)?;
        let scratch = DeviceBuffer::<f32>::alloc(m * 4 * 64)?;
        let projection = Qwen4Projection {
            weights: weights.as_ptr().cast(), slots, count: 4, q6: 1, panels: null(),
            scratch: scratch.as_ptr().cast_mut(), scratch_bytes: m * 4 * 64 * 4,
        };
        check_rt(unsafe {
            qwen4_q6k_gemv_gemm(weights.as_ptr(), dx.as_ptr(), reference.as_ptr().cast_mut(),
                m as i32, rows as i32, cols as i32, stream.raw())
        }, "reference Q6")?;
        stream.sync()?;
        let mut expected = reference.to_vec()?;
        for (xt, yt) in x.chunks_exact(cols).zip(expected.chunks_exact_mut(rows)) {
            for (s, (a, b, _, _)) in adapters.iter().enumerate() {
                let scale = slots[s].scale * params.lora_scale[s];
                if scale == 0.0 { continue; }
                let mut mid = Vec::new();
                for row in a.chunks_exact(cols) {
                    let mut lanes = [0.0; 32];
                    for (i, &w) in row.iter().enumerate() {
                        lanes[i % 32] = xt[i].mul_add(f16_to_f32(w), lanes[i % 32]);
                    }
                    for offset in [16, 8, 4, 2, 1] {
                        for i in 0..offset { lanes[i] += lanes[i + offset]; }
                    }
                    mid.push(lanes[0]);
                }
                for (val, row) in yt.iter_mut().zip(b.chunks_exact(mid.len())) {
                    let dot = mid.iter().zip(row).fold(0.0, |acc, (&x, &w)| x.mul_add(f16_to_f32(w), acc));
                    *val = dot.mul_add(scale, *val);
                }
            }
        }
        for panels in [null(), packed.as_ptr()] {
            result.zero_async(&stream)?;
            check_rt(unsafe {
                qwen4_project(Qwen4Projection { panels, ..projection }, dx.as_ptr(),
                    result.as_ptr().cast_mut(), step.as_ptr(), m as i32, cols as i32,
                    rows as i32, stream.raw())
            }, "batched projection")?;
            stream.sync()?;
            let actual = result.to_vec()?;
            for (index, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "m={m} element={index}: {a} vs {b}");
            }
        }
    }
    Ok(())
}
