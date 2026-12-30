//! NCHW convolution. The time axis of a 1D signal is the width of one row.
//! Pointwise kernels use the input directly. Other kernels lower contiguous
//! runs of samples, keeping channels and taps in the exported weight order.

use super::{calc_conv_out_dim, checked_shape_numel, compute_auto_pads, NodeAttrs, Tensor, TensorArena};
use crate::cpu_simd::{gemm_f32_f32_par, ECoreThreadPool, GemmF32Spec};
use anyhow::{ensure, Context, Result};

#[derive(Clone, Copy)]
struct Axis {
    input: usize,
    output: usize,
    taps: usize,
    stride: usize,
    dilation: usize,
    pad: usize,
}

impl Axis {
    const UNIT: Self = Self { input: 1, output: 1, taps: 1, stride: 1, dilation: 1, pad: 0 };

    fn new(input: usize, taps: usize, axis: usize, rank: usize, attrs: &NodeAttrs) -> Result<Self> {
        let param = |values: &[usize]| values.get(axis).or(values.first()).copied().unwrap_or(1);
        let stride = param(&attrs.strides);
        let dilation = param(&attrs.dilations);
        let (pad, end) = if attrs.pads.is_empty() {
            compute_auto_pads(input, taps, stride, dilation, &attrs.auto_pad)
        } else {
            ensure!(attrs.pads.len() == 2 * rank, "Conv pads length does not match spatial rank");
            (usize::try_from(attrs.pads[axis])?, usize::try_from(attrs.pads[rank + axis])?)
        };
        let output = calc_conv_out_dim(input, taps, stride, dilation, pad, end)?;
        Ok(Self { input, output, taps, stride, dilation, pad })
    }

    fn pointwise(self) -> bool {
        self.taps == 1 && self.stride == 1 && self.pad == 0 && self.input == self.output
    }

    // First source coordinate, first destination coordinate and valid length.
    fn span(self, tap: usize) -> (usize, usize, usize) {
        let delta = tap * self.dilation;
        let dst = self.pad.saturating_sub(delta).div_ceil(self.stride).min(self.output);
        let src = (dst * self.stride + delta).saturating_sub(self.pad).min(self.input);
        let count = (self.input - src).div_ceil(self.stride).min(self.output - dst);
        (src, dst, count)
    }
}

struct Geometry {
    height: Axis,
    width: Axis,
    inputs: usize,
    outputs: usize,
}

impl Geometry {
    fn lower(&self, src: &[f32], col: &mut [f32], pool: &ECoreThreadPool) {
        let (y, x) = (self.height, self.width);
        let spatial = y.output * x.output;
        let taps = y.taps * x.taps;
        let grain = 8192usize.div_ceil(spatial) * spatial;
        pool.for_chunks_mut(col, grain, |start, block| {
            for (i, plane) in block.chunks_exact_mut(spatial).enumerate() {
                let k = start / spatial + i;
                let base = (k / taps) * y.input * x.input;
                let (sy, dy, h) = y.span(k % taps / x.taps);
                let (sx, dx, w) = x.span(k % x.taps);
                plane[..dy * x.output].fill(0.0);
                plane[(dy + h) * x.output..].fill(0.0);
                for r in 0..h {
                    let pos = base + (sy + r * y.stride) * x.input;
                    let row = &src[pos..pos + x.input];
                    let dst = &mut plane[(dy + r) * x.output..(dy + r + 1) * x.output];
                    dst[..dx].fill(0.0);
                    dst[dx + w..].fill(0.0);
                    let valid = &mut dst[dx..dx + w];
                    if x.stride == 1 {
                        valid.copy_from_slice(&row[sx..sx + w]);
                    } else {
                        for (v, sample) in valid.iter_mut().zip(row[sx..].iter().step_by(x.stride)) {
                            *v = *sample;
                        }
                    }
                }
            }
        });
    }

    fn depthwise(&self, tensors: &Operands<'_>, out: &mut [f32], pool: &ECoreThreadPool) {
        let (y, x) = (self.height, self.width);
        let spatial = y.output * x.output;
        let taps = y.taps * x.taps;
        let in_size = y.input * x.input;
        let grain = 16_384usize.div_ceil(spatial * taps) * spatial;
        pool.for_chunks_mut(out, grain, |start, block| {
            for (index, plane) in block.chunks_exact_mut(spatial).enumerate() {
                let channel = start / spatial + index;
                let c = channel % self.inputs;
                let input = &tensors.src[channel * in_size..(channel + 1) * in_size];
                plane.fill(tensors.bias.map_or(0.0, |b| b[c]));
                // The reference accumulates each tap with a separate multiply
                // and add, including bias first. Vectorize along time only.
                for ky in 0..y.taps {
                    let (sy, dy, h) = y.span(ky);
                    for kx in 0..x.taps {
                        let weight = tensors.weights[c * taps + ky * x.taps + kx];
                        let (sx, dx, w) = x.span(kx);
                        for r in 0..h {
                            let pos = (sy + r * y.stride) * x.input;
                            let begin = (dy + r) * x.output + dx;
                            let dst = &mut plane[begin..begin + w];
                            let src = &input[pos + sx..pos + x.input];
                            if x.stride == 1 {
                                for (v, &s) in dst.iter_mut().zip(&src[..w]) {
                                    *v += s * weight;
                                }
                            } else {
                                for (v, &s) in dst.iter_mut().zip(src.iter().step_by(x.stride)) {
                                    *v += s * weight;
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    fn convolve(
        &self, tensors: &Operands<'_>, out: &mut [f32], groups: usize,
        pool: &ECoreThreadPool, arena: &mut TensorArena,
    ) -> Result<()> {
        let (y, x) = (self.height, self.width);
        let spatial = y.output * x.output;
        let m = self.outputs / groups;
        let k = checked_shape_numel(&[self.inputs / groups, y.taps, x.taps])?;
        let group_len = self.inputs / groups * y.input * x.input;
        let pointwise = y.pointwise() && x.pointwise();
        let mut col = if pointwise {
            Vec::new()
        } else {
            arena.take_f32(k.checked_mul(spatial).context("Conv panel size overflow")?)
        };
        for (index, dst) in out.chunks_exact_mut(m * spatial).enumerate() {
            let input = &tensors.src[index * group_len..(index + 1) * group_len];
            let group = index % groups;
            let w = &tensors.weights[group * m * k..(group + 1) * m * k];
            let b = if pointwise {
                input
            } else {
                self.lower(input, &mut col, pool);
                &col
            };
            gemm_f32_f32_par(w, b, dst, GemmF32Spec::nn(m, k, spatial), Some(pool));
            // Adding the default positive zero also canonicalizes negative
            // zero results of a subnormal product, as in the exported path.
            let grain = 32_768usize.div_ceil(spatial) * spatial;
            pool.for_chunks_mut(dst, grain, |start, part| {
                for (r, plane) in part.chunks_exact_mut(spatial).enumerate() {
                    let c = group * m + start / spatial + r;
                    let v = tensors.bias.map_or(0.0, |bias| bias[c]);
                    for sample in plane { *sample += v; }
                }
            });
        }
        arena.put_f32(col);
        Ok(())
    }
}

struct Operands<'a> {
    src: &'a [f32],
    weights: &'a [f32],
    bias: Option<&'a [f32]>,
}

pub(super) fn apply(
    x: &Tensor, weight: &Tensor, bias: Option<&Tensor>, attrs: &NodeAttrs,
    scratch: (&ECoreThreadPool, &mut TensorArena),
) -> Result<Tensor> {
    let (pool, arena) = scratch;
    let rank = x.shape.len();
    ensure!(rank == weight.shape.len() && (3..=4).contains(&rank),
        "Conv requires matching 3D or 4D inputs, got {:?} and {:?}", x.shape, weight.shape);
    let inputs = x.shape[1];
    let outputs = weight.shape[0];
    let groups = attrs.group;
    ensure!(groups != 0 && outputs % groups == 0 && weight.shape[1].checked_mul(groups) == Some(inputs),
        "Conv channel mismatch: inputs={inputs}, outputs={outputs}, group={groups}");
    ensure!(bias.is_none_or(|b| b.data.len() == outputs), "Conv bias length mismatch");
    let width = Axis::new(x.shape[rank - 1], weight.shape[rank - 1], rank - 3, rank - 2, attrs)?;
    let height = if rank == 4 {
        Axis::new(x.shape[2], weight.shape[2], 0, 2, attrs)?
    } else {
        Axis::UNIT
    };
    let plan = Geometry { height, width, inputs, outputs };
    let mut shape = vec![x.shape[0], outputs];
    if rank == 4 { shape.push(height.output); }
    shape.push(width.output);
    let mut out = arena.take_f32(checked_shape_numel(&shape)?);
    if !out.is_empty() {
        let src = x.data.floats();
        let weights = weight.data.floats();
        let bias = bias.map(|t| t.data.floats());
        let tensors = Operands { src: &src, weights: &weights, bias: bias.as_deref() };
        if inputs == groups && outputs == groups {
            plan.depthwise(&tensors, &mut out, pool);
        } else {
            plan.convolve(&tensors, &mut out, groups, pool, arena)?;
        }
    }
    Ok(Tensor::f32(shape, out))
}
