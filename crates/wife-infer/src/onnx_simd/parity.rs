//! Bitwise comparisons with dense buffers and the original reduction order.

use super::*;

fn values(len: usize) -> Vec<f32> {
    (0..len).map(|i| ((i * 271 + i / 17) % 911) as f32 / 209.0 - 2.0).collect()
}

fn assert_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "element {i}: {a} vs {b}");
    }
}

#[test]
fn stacked_feedback_borrows_individual_layers_and_preserves_full_order() -> Result<()> {
    let mut arena = TensorArena::default();
    let shape = [1, 1, 4, 11, 16];
    let width = shape_numel(&shape);
    let raw = values(width * 3);
    let layers: Vec<_> = raw.chunks_exact(width)
        .map(|v| Tensor::f32(shape.to_vec(), v.to_vec())).collect();
    let stack = op_concat(&layers.iter().collect::<Vec<_>>(), 0, &mut arena)?;
    assert_eq!(stack.shape, [3, 1, 4, 11, 16]);
    for (i, layer) in layers.iter().enumerate() {
        let value = op_gather(&stack, &Tensor::i64(vec![], vec![i as i64 - 3]), 0)?;
        assert_eq!(value.data.as_f32()?.as_ptr(), layer.data.as_f32()?.as_ptr());
        assert_bits(value.data.as_f32()?, &raw[i * width..(i + 1) * width]);
    }
    let span = op_slice(&stack, &[0], &[2], Some(&[0]), None)?;
    assert_bits(span.data.as_f32()?, &raw[..2 * width]);
    let cache = OnnxFeedback { input: "past", output: "present", value: Some(stack.clone()) };
    assert_bits(cache.as_f32()?, &raw);
    assert_bits(&stack.data.into_floats(), &raw);
    assert!(OnnxFeedback::empty("past", "present", &shape).is_err());
    Ok(())
}

#[test]
fn kv_views_and_grouped_attention_match_materialized_heads() -> Result<()> {
    let pool = ECoreThreadPool::new(Some(4));
    let mut scratch = TensorArena::default();
    for (heads, copies, time, width) in [(2, 3, 7, 9), (8, 2, 117, 128), (3, 4, 16, 31)] {
        let elements = heads * time * width;
        let past = Tensor::f32(vec![3, 1, heads, time, width], values(3 * elements));
        let layer = op_gather(&past, &Tensor::i64(vec![], vec![-2]), 0)?;
        let expected = &past.data.as_f32()?[elements..2 * elements];
        assert_eq!(layer.data.as_f32()?.as_ptr(), expected.as_ptr());
        assert_bits(&layer.data.clone().into_floats(), expected);
        let split = op_split(&layer, 1, &[1, heads - 1], &mut scratch)?;
        let joined = op_concat(&[&split[0], &split[1]], 1, &mut scratch)?;
        assert_bits(joined.data.as_f32()?, expected);

        let mut v = layer;
        v.shape.insert(2, 1);
        let mut expanded = op_expand(&v, &[1, heads, copies, time, width])?;
        expanded.shape = vec![1, heads * copies, time, width];
        let mut raw = Vec::new();
        for head in expected.chunks_exact(time * width) {
            for _ in 0..copies { raw.extend_from_slice(head); }
        }
        let dense = Tensor::f32(expanded.shape.clone(), raw);
        for transposed in [false, true] {
            let get = |x: &Tensor| -> Result<Tensor> {
                if transposed {
                    op_transpose(x, &[0, 1, 3, 2], &pool, &mut TensorArena::default())
                } else {
                    Ok(x.clone())
                }
            };
            let b = get(&expanded)?;
            let reference = get(&dense)?;
            for m in [1, 13] {
                let k = b.shape[2];
                let a = Tensor::f32(vec![1, heads * copies, m, k], values(heads * copies * m * k));
                let actual = op_matmul(&a, &b, &pool, &mut scratch)?;
                let expected = op_matmul(&a, &reference, &pool, &mut scratch)?;
                assert_eq!(actual.shape, expected.shape);
                assert_bits(actual.data.as_f32()?, expected.data.as_f32()?);
            }
            let TensorData::F32(view) = &b.data else { unreachable!() };
            assert!(view.repeat.as_ref().unwrap().dense.get().is_none());
            assert_bits(b.data.as_f32()?, reference.data.as_f32()?);
        }
    }
    Ok(())
}

#[test]
fn broadcast_masks_slices_and_reductions_preserve_element_order() -> Result<()> {
    let pool = ECoreThreadPool::new(Some(4));
    let mut scratch = TensorArena::default();
    let shape = [2, 3, 7, 19];
    let x = Tensor::f32(shape.to_vec(), values(shape_numel(&shape)));
    let src = x.data.as_f32()?;
    for dims in [vec![19], vec![1, 3, 1, 1], vec![2, 3, 7, 1], vec![1, 1, 7, 19]] {
        let small = Tensor::f32(dims.clone(), values(shape_numel(&dims)));
        let expanded = op_expand(&small, &shape)?;
        let dense = expanded.data.as_f32()?;
        for (a, b) in [(&x, &small), (&small, &x)] {
            for op in [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div] {
                let actual = binary_op(a, b, op, &pool, &mut scratch)?;
                let expected: Vec<_> = src.iter().zip(dense).map(|(&v, &w)| {
                    if a.shape == shape { op.eval(v, w) } else { op.eval(w, v) }
                }).collect();
                assert_bits(actual.data.as_f32()?, &expected);
            }
        }
    }
    for dims in [vec![1, 1, 1, 19], vec![2, 3, 7, 1]] {
        let mask: Vec<_> = (0..shape_numel(&dims)).map(|i| i % 3 == 0).collect();
        let cond = Tensor::bool_(dims, mask);
        let scalar = Tensor::f32(vec![], vec![-0.0]);
        let selected = op_where(&cond, &scalar, &x, &mut scratch)?;
        let dense = op_expand(&cond, &shape)?.data.to_bool_vec();
        let expected: Vec<_> = src.iter().zip(dense).map(|(&v, mask)| if mask { -0.0 } else { v }).collect();
        assert_bits(selected.data.as_f32()?, &expected);
    }
    let padded = op_pad(&x, &[0, 0, 1, 0, 0, 0, 2, 0], -1.0, "constant")?;
    let original = op_slice(&padded, &[1], &[8], Some(&[2]), None)?;
    assert_bits(original.data.as_f32()?, src);
    let reversed = op_slice(&x, &[6], &[i64::MIN], Some(&[2]), Some(&[-2]))?;
    let expected: Vec<_> = src.chunks_exact(7 * 19).flat_map(|p| {
        p.chunks_exact(19).rev().step_by(2).flatten().copied()
    }).collect();
    assert_bits(reversed.data.as_f32()?, &expected);
    for axis in 0..4 {
        let attrs = NodeAttrs { axes: vec![axis as i64], ..Default::default() };
        let mean = op_reduce(&x, None, &attrs, ReduceKind::Mean)?;
        let inner = shape_numel(&shape[axis + 1..]);
        let mut expected = vec![0.0; src.len() / shape[axis]];
        for (i, &v) in src.iter().enumerate() {
            expected[(i / inner / shape[axis]) * inner + i % inner] += v;
        }
        for v in &mut expected { *v *= 1.0 / shape[axis] as f32; }
        assert_bits(mean.data.as_f32()?, &expected);
    }
    Ok(())
}

#[test]
fn transpose_and_split_cover_ragged_heads_and_shared_singletons() -> Result<()> {
    let pool = ECoreThreadPool::new(Some(4));
    let mut arena = TensorArena::default();
    for (batch, time, heads, dim) in [(1, 1, 4, 128), (3, 17, 5, 8), (2, 129, 4, 128), (2, 91, 3, 59)] {
        let shape = vec![batch, time, heads, dim];
        let x = Tensor::f32(shape.clone(), values(shape_numel(&shape)));
        let raw = x.data.as_f32()?;
        let swapped = op_transpose(&x, &[0, 2, 3, 1], &pool, &mut arena)?;
        if time == 1 { assert_eq!(raw.as_ptr(), swapped.data.as_f32()?.as_ptr()); }
        let mut expected = Vec::new();
        for b in 0..batch {
            for c in 0..heads * dim {
                for t in 0..time {
                    expected.push(raw[(b * time + t) * heads * dim + c]);
                }
            }
        }
        assert_bits(swapped.data.as_f32()?, &expected);
        let parts = op_split(&x, 2, &[1, 0, heads - 1], &mut arena)?;
        let joined = op_concat(&[&parts[0], &parts[1], &parts[2]], 2, &mut arena)?;
        assert_bits(joined.data.as_f32()?, raw);
        let heads_last = op_transpose(&x, &[0, 1, 3, 2], &pool, &mut arena)?;
        let back = op_transpose(&heads_last, &[0, 1, 3, 2], &pool, &mut arena)?;
        assert_bits(back.data.as_f32()?, raw);
    }
    Ok(())
}

#[test]
fn batch_norm_and_relu_preserve_intermediate_rounding() -> Result<()> {
    let pool = ECoreThreadPool::new(Some(4));
    let mut arena = TensorArena::default();
    let (channels, spatial) = (71, 332);
    let x = Tensor::f32(vec![2, channels, spatial], values(2 * channels * spatial));
    let p = |offset: f32| Tensor::f32(vec![channels], values(channels).iter().map(|&v| v + offset).collect());
    let (scale, bias, mean, var) = (p(0.5), p(-0.1), p(0.2), p(3.2));
    let args = [&x, &scale, &bias, &mean, &var];
    let eps = 1.0e-5;
    let mut expected = x.data.to_f32_vec();
    for (i, row) in expected.chunks_exact_mut(spatial).enumerate() {
        let c = i % channels;
        let factor = scale.data.as_f32()?[c] * (1.0 / (var.data.as_f32()?[c] + eps).sqrt());
        let shift = bias.data.as_f32()?[c] - mean.data.as_f32()?[c] * factor;
        row.iter_mut().for_each(|v| *v = *v * factor + shift);
    }
    let linear = op_batch_norm(args, eps, false, &pool, &mut arena)?;
    assert_bits(linear.data.as_f32()?, &expected);
    relu_f32_simd(&mut expected);
    let fused = op_batch_norm(args, eps, true, &pool, &mut arena)?;
    assert_bits(fused.data.as_f32()?, &expected);
    Ok(())
}

#[test]
fn dynamic_quantization_keeps_division_and_halfway_rounding() -> Result<()> {
    let mut arena = TensorArena::default();
    let mut samples = values(8197);
    samples.extend([-16.0, 239.0, 0.5, 1.5, -2.5, 12.5, -0.0]);
    for factor in [1.0, 0.0157, 2.712, 0.0] {
        let src: Vec<_> = samples.iter().map(|&v| v * factor).collect();
        let lo = src.iter().copied().fold(0.0, f32::min);
        let hi = src.iter().copied().fold(0.0, f32::max);
        let s = if hi > lo { (hi - lo) / 255.0 } else { 1.0 };
        let z = (-lo / s).round_ties_even().clamp(0.0, 255.0);
        let expected = src.iter().map(|&v| {
            ((v / s).round_ties_even() + z).clamp(0.0, 255.0) as u8
        }).collect::<Vec<_>>();
        let x = Tensor::f32(vec![src.len()], src);
        let (q, scale, zp) = op_dynamic_quantize_linear(&x, &mut arena)?;
        assert_bits(scale.data.as_f32()?, &[s]);
        assert_eq!(zp.data.to_u8_vec(), [z as u8]);
        assert_eq!(q.data.to_u8_vec(), expected);
        arena.recycle_tensor(q);
    }
    Ok(())
}

#[test]
fn convolution_matches_ordered_taps_and_bias() -> Result<()> {
    use crate::cpu_simd::axpy_f32_simd;
    let pool = ECoreThreadPool::new(Some(4));
    let mut scratch = TensorArena::default();
    // Batch, channels, filter shape, stride, dilation and asymmetric padding.
    for (batch, ci, co, g, h, w, kh, kw, sy, sx, dy, dx, pt, pl, pb, pr) in [
        (2, 6, 10, 2, 1, 39, 1, 5, 1, 2, 1, 2, 0, 7, 0, 3),
        (1, 32, 32, 32, 1, 127, 1, 11, 1, 1, 1, 1, 0, 5, 0, 5),
        (2, 9, 18, 1, 1, 43, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0),
        (2, 3, 7, 1, 11, 23, 3, 5, 2, 1, 2, 3, 1, 4, 0, 6),
        (2, 8, 8, 8, 6, 17, 3, 3, 1, 2, 1, 2, 5, 1, 0, 8),
        (1, 8, 16, 2, 15, 13, 3, 2, 1, 2, 2, 1, 0, 1, 4, 1),
        (2, 5, 7, 1, 3, 2, 2, 1, 1, 1, 1, 1, 7, 5, 1, 2),
    ] {
        let shape = |n, c, y, x| if h == 1 { vec![n, c, x] } else { vec![n, c, y, x] };
        let attrs = NodeAttrs {
            group: g,
            strides: if h == 1 { vec![sx] } else { vec![sy, sx] },
            dilations: if h == 1 { vec![dx] } else { vec![dy, dx] },
            pads: if h == 1 { vec![pl, pr] } else { vec![pt, pl, pb, pr] }.into_iter().map(|p| p as i64).collect(),
            ..Default::default()
        };
        let oh = (h + pt + pb - (kh - 1) * dy - 1) / sy + 1;
        let ow = (w + pl + pr - (kw - 1) * dx - 1) / sx + 1;
        let x = Tensor::f32(shape(batch, ci, h, w), values(batch * ci * h * w));
        let weights = Tensor::f32(shape(co, ci / g, kh, kw), values(co * (ci / g) * kh * kw));
        let bias = Tensor::f32(vec![co], values(co));
        let input = x.data.as_f32()?;
        let kernel = weights.data.as_f32()?;
        for b in [None, Some(&bias)] {
            let actual = conv::apply(&x, &weights, b, &attrs, (&pool, &mut scratch))?;
            assert_eq!(actual.shape, shape(batch, co, oh, ow));
            let mut expected = Vec::new();
            let depthwise = g == ci && g == co;
            let mut tap = vec![0.0; oh * ow];
            for n in 0..batch {
                for c in 0..co {
                    let value = b.map_or(0.0, |_| bias.data.as_f32().unwrap()[c]);
                    let mut row = vec![if depthwise { value } else { 0.0 }; oh * ow];
                    for k in 0..ci / g * kh * kw {
                        let channel = (c / (co / g)) * (ci / g) + k / (kh * kw);
                        let coeff = kernel[c * (ci / g) * kh * kw + k];
                        for (i, v) in tap.iter_mut().enumerate() {
                            let y = (i / ow * sy + k / kw % kh * dy).wrapping_sub(pt);
                            let z = (i % ow * sx + k % kw * dx).wrapping_sub(pl);
                            if y < h && z < w {
                                *v = input[((n * ci + channel) * h + y) * w + z];
                                if depthwise { row[i] += *v * coeff; }
                            } else {
                                *v = 0.0;
                            }
                        }
                        if !depthwise { axpy_f32_simd(coeff, &tap, &mut row); }
                    }
                    if !depthwise { row.iter_mut().for_each(|s| *s += value); }
                    expected.extend(row);
                }
            }
            assert_bits(actual.data.as_f32()?, &expected);
            scratch.recycle_tensor(actual);
        }
    }
    Ok(())
}

#[test]
fn fused_normalization_and_integer_bias_match_each_exported_operation() -> Result<()> {
    let pool = ECoreThreadPool::new(Some(4));
    let mut scratch = TensorArena::default();
    let reduction = NodeAttrs { axes: vec![-1], keepdims: 1, ..Default::default() };
    let epsilon = Tensor::f32(vec![], vec![1.0e-5]);
    let power = Tensor::f32(vec![], vec![2.0]);
    let scale = Tensor::f32(vec![], vec![0.00034433]);
    for (rows, width) in [(1, 1), (1, 7), (3, 1), (15, 257), (23, 512), (64, 513)] {
        let x = Tensor::f32(vec![1, rows, width], values(rows * width));
        let mean = op_reduce(&x, None, &reduction, ReduceKind::Mean)?;
        let centered = binary_op(&x, &mean, BinOp::Sub, &pool, &mut scratch)?;
        let squares = binary_op(&centered, &power, BinOp::Pow, &pool, &mut scratch)?;
        let variance = op_reduce(&squares, None, &reduction, ReduceKind::Mean)?;
        let sum = binary_op(&variance, &epsilon, BinOp::Add, &pool, &mut scratch)?;
        let denom = Tensor::f32(sum.shape.clone(), sum.data.as_f32()?.iter().map(|s| s.sqrt()).collect());
        let reference = binary_op(&centered, &denom, BinOp::Div, &pool, &mut scratch)?;
        let output = fusion::normalize(&x, &power, &epsilon, &pool, &mut scratch)?;
        assert_bits(output.data.as_f32()?, reference.data.as_f32()?);

        let ints = (0..rows * width).map(|i| (i as i32).wrapping_mul(1_073_741)).collect();
        let product = Tensor::i32(x.shape.clone(), ints);
        let cast = Tensor::f32(x.shape.clone(), product.data.floats().into_owned());
        let rescaled = binary_op(&cast, &scale, BinOp::Mul, &pool, &mut scratch)?;
        let bias = Tensor::f32(vec![width], values(width));
        let reference = binary_op(&bias, &rescaled, BinOp::Add, &pool, &mut scratch)?;
        let output = fusion::dequantize(&product, &scale, &bias, &pool, &mut scratch)?;
        assert_bits(output.data.as_f32()?, reference.data.as_f32()?);
    }
    Ok(())
}
