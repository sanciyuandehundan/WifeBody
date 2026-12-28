//! Fuse exported arithmetic without changing the rounding contract of
//! the individual ONNX operations. Original intermediates remain valid
//! outputs; the output planner elides them when unobserved.

use super::{CompiledNode, ECoreThreadPool, Tensor, TensorArena, TensorData, ONNX_FLOAT};
use anyhow::{ensure, Result};

struct Graph<'a> {
    nodes: &'a [CompiledNode],
    constants: &'a [Option<Tensor>],
    producers: &'a [Option<usize>],
}

fn input(node: &CompiledNode, index: usize) -> Option<usize> {
    node.inputs.get(index).copied().flatten()
}

impl Graph<'_> {
    fn producer(&self, id: usize, op: &str) -> Option<&CompiledNode> {
        let node = &self.nodes[self.producers[id]?];
        (node.op_type == op).then_some(node)
    }

    fn scalar(&self, id: usize) -> bool {
        self.constants[id].as_ref().is_some_and(|t| {
            t.shape.is_empty() && matches!(t.data, TensorData::F32(_))
        })
    }

    fn last_mean(&self, id: usize) -> Option<usize> {
        let mean = self.producer(id, "ReduceMean")?;
        if mean.attrs.keepdims != 1 { return None; }
        let last = if let Some(axis) = input(mean, 1) {
            self.constants[axis].as_ref()?.data.to_i64_vec() == [-1]
        } else {
            mean.attrs.axes == [-1]
        };
        last.then(|| input(mean, 0)).flatten()
    }

    // Add(bias, Mul(Cast(MatMulInteger(...)), activation_scale * weight_scale)).
    // Both scales must be scalar. No change to quantization or Mul/Add order.
    fn dequantize(&self, add: &CompiledNode) -> Option<[usize; 3]> {
        let bias = input(add, 0)?;
        let bias_tensor = self.constants[bias].as_ref()?;
        if bias_tensor.shape.len() != 1 || !matches!(bias_tensor.data, TensorData::F32(_)) {
            return None;
        }
        let mul = self.producer(input(add, 1)?, "Mul")?;
        let cast = self.producer(input(mul, 0)?, "Cast")?;
        if cast.attrs.to_dtype != ONNX_FLOAT { return None; }
        let product = input(cast, 0)?;
        let mm = self.producer(product, "MatMulInteger")?;
        let weight = self.constants[input(mm, 1)?].as_ref()?;
        if weight.shape.len() != 2 || weight.shape[1] != bias_tensor.shape[0] { return None; }
        let scale = input(mul, 1)?;
        let scales = self.producer(scale, "Mul")?;
        let dynamic = self.producer(input(scales, 0)?, "DynamicQuantizeLinear")?;
        if dynamic.outputs.get(1) != Some(&input(scales, 0)) || !self.scalar(input(scales, 1)?) {
            return None;
        }
        Some([product, scale, bias])
    }

    // Match the decomposed LayerNorm, not ONNX LayerNormalization. It
    // computes ordered f32 means and calls powf on the centered values.
    fn normalization(&self, div: &CompiledNode) -> Option<[usize; 3]> {
        let centered = input(div, 0)?;
        let sub = self.producer(centered, "Sub")?;
        let x = input(sub, 0)?;
        if self.last_mean(input(sub, 1)?)? != x { return None; }
        let sqrt = self.producer(input(div, 1)?, "Sqrt")?;
        let add = self.producer(input(sqrt, 0)?, "Add")?;
        let pow = self.producer(self.last_mean(input(add, 0)?)?, "Pow")?;
        let exponent = input(pow, 1)?;
        let epsilon = input(add, 1)?;
        if input(pow, 0)? != centered || !self.scalar(exponent) || !self.scalar(epsilon) {
            return None;
        }
        Some([x, exponent, epsilon])
    }
}

pub(super) fn compile(nodes: &mut [CompiledNode], constants: &[Option<Tensor>]) {
    let mut producers = vec![None; constants.len()];
    for (index, node) in nodes.iter().enumerate() {
        for &id in node.outputs.iter().flatten() { producers[id] = Some(index); }
    }
    for index in 0..nodes.len() {
        // Preserve the normalization node for separately observed outputs.
        // The planner skips it when ReLU is its only live consumer.
        if nodes[index].op_type == "Relu" {
            if let Some(id) = input(&nodes[index], 0) {
                if let Some(producer) = producers[id] {
                    let norm = &nodes[producer];
                    if norm.op_type == "BatchNormalization" && norm.outputs.first() == Some(&Some(id)) {
                        let epsilon = norm.attrs.epsilon;
                        nodes[index].inputs = norm.inputs.clone();
                        nodes[index].attrs.epsilon = epsilon;
                        nodes[index].op_type = "BatchNormRelu".into();
                    }
                }
            }
            continue;
        }
        let replacement = {
            let graph = Graph { nodes, constants, producers: &producers };
            let node = &nodes[index];
            match node.op_type.as_str() {
                "Add" => graph.dequantize(node).map(|ids| ("DequantizeBias", ids)),
                "Div" => graph.normalization(node).map(|ids| ("NormalizeRows", ids)),
                _ => None,
            }
        };
        if let Some((op, ids)) = replacement {
            nodes[index].op_type = op.into();
            nodes[index].inputs = ids.into_iter().map(Some).collect();
        }
    }
}

pub(super) fn dequantize(
    product: &Tensor, scale: &Tensor, bias: &Tensor, pool: &ECoreThreadPool, arena: &mut TensorArena,
) -> Result<Tensor> {
    let TensorData::I32(src) = &product.data else { anyhow::bail!("expected integer product") };
    let bias = bias.data.as_f32()?;
    let scale = scale.data.as_f32()?;
    let width = bias.len();
    ensure!(scale.len() == 1 && product.shape.last() == Some(&width), "invalid projection shape");
    let mut out = arena.take_f32(src.len());
    if width != 0 {
        let grain = 8192usize.div_ceil(width) * width;
        pool.for_chunks_mut(&mut out, grain, |start, dst| {
            for (x, y) in src[start..].chunks_exact(width).zip(dst.chunks_exact_mut(width)) {
                for j in 0..width {
                    y[j] = bias[j] + (x[j] as f32) * scale[0];
                }
            }
        });
    }
    Ok(Tensor::f32(product.shape.clone(), out))
}

pub(super) fn normalize(
    x: &Tensor, power: &Tensor, epsilon: &Tensor, pool: &ECoreThreadPool, arena: &mut TensorArena,
) -> Result<Tensor> {
    let src = x.data.floats();
    let width = x.shape.last().copied().unwrap_or(1);
    let exponent = power.data.as_f32()?[0];
    let eps = epsilon.data.as_f32()?[0];
    let mut out = arena.take_f32(src.len());
    if !src.is_empty() {
        let inv = 1.0 / width as f32;
        let grain = 1024usize.div_ceil(width) * width;
        pool.for_chunks_mut(&mut out, grain, |start, dst| {
            for (row, y) in src[start..].chunks_exact(width).zip(dst.chunks_exact_mut(width)) {
                let mean = row.iter().fold(0.0f32, |s, &v| s + v) * inv;
                let mut sum = 0.0;
                for (out, &v) in y.iter_mut().zip(row) {
                    *out = v - mean;
                    sum += out.powf(exponent);
                }
                let divisor = (sum * inv + eps).sqrt();
                // Binary Div uses reciprocal multiplication only for a
                // scalar divisor broadcast over more than one element.
                if src.len() == width && width > 1 {
                    let factor = 1.0 / divisor;
                    y.iter_mut().for_each(|v| *v *= factor);
                } else {
                    y.iter_mut().for_each(|v| *v /= divisor);
                }
            }
        });
    }
    Ok(Tensor::f32(x.shape.clone(), out))
}
