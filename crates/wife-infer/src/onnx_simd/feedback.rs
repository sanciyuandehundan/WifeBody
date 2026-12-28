//! Recurrent ONNX outputs. State belongs to one invocation sequence, never
//! the shared model. Keep the logical ONNX layer stack while retaining
//! separate layer buffers across decoder steps.

use super::{checked_shape_numel, FloatView, Tensor, TensorArena, TensorData};
use anyhow::{ensure, Context, Result};
use std::sync::{Arc, OnceLock};

/// Connect one floating-point output to an input on the next invocation.
/// Start from an empty cache. A failed step invalidates the sequence.
pub struct OnnxFeedback<'a> {
    pub(super) input: &'a str,
    pub(super) output: &'a str,
    pub(super) value: Option<Tensor>,
}

impl<'a> OnnxFeedback<'a> {
    pub fn empty(input: &'a str, output: &'a str, shape: &[usize]) -> Result<Self> {
        ensure!(checked_shape_numel(shape)? == 0, "initial feedback must be empty");
        Ok(Self { input, output, value: Some(Tensor::f32(shape.to_vec(), Vec::new())) })
    }

    pub fn shape(&self) -> Result<&[usize]> {
        Ok(&self.value.as_ref().context("invalidated ONNX feedback")?.shape)
    }

    /// Materialize in ONNX order only for consumers that need a flat array.
    pub fn as_f32(&self) -> Result<&[f32]> {
        self.value.as_ref().context("invalidated ONNX feedback")?.data.as_f32()
    }
}

#[derive(Clone, Debug)]
pub(super) enum Storage {
    Flat(Arc<Vec<f32>>),
    Layers(Arc<Stack>),
}

#[derive(Debug)]
pub(super) struct Stack {
    width: usize,
    layers: Vec<FloatView>,
    dense: OnceLock<Vec<f32>>,
}

impl Stack {
    fn collect(&self) -> Vec<f32> {
        let mut data = Vec::with_capacity(self.width * self.layers.len());
        for layer in &self.layers { data.extend_from_slice(layer); }
        data
    }
}

impl Storage {
    fn dense(&self) -> &[f32] {
        match self {
            Self::Flat(data) => data,
            Self::Layers(stack) => stack.dense.get_or_init(|| stack.collect()),
        }
    }
}

impl FloatView {
    pub(super) fn stack(inputs: &[&Tensor], width: usize) -> Option<Self> {
        if inputs.len() < 2 || width == 0 { return None; }
        let mut layers = Vec::with_capacity(inputs.len());
        for t in inputs {
            let TensorData::F32(layer) = &t.data else { return None };
            if t.shape != inputs[0].shape || layer.len() != width
                || !matches!(layer.storage, Storage::Flat(_)) || layer.repeat.is_some()
            {
                return None;
            }
            layers.push(layer.clone());
        }
        let range = 0..width.checked_mul(layers.len())?;
        let stack = Stack { width, layers, dense: OnceLock::new() };
        Some(Self { storage: Storage::Layers(Arc::new(stack)), range, repeat: None })
    }

    pub(super) fn slice(&self, start: usize, len: usize) -> Self {
        assert!(start <= self.len() && len <= self.len() - start);
        if self.repeat.is_some() {
            return Self::new(Arc::new(self[start..start + len].to_vec()));
        }
        let offset = self.range.start + start;
        if let Storage::Layers(stack) = &self.storage {
            if len == stack.width && offset % len == 0 {
                return stack.layers[offset / len].clone();
            }
        }
        Self { storage: self.storage.clone(), range: offset..offset + len, repeat: None }
    }

    pub(super) fn physical(&self) -> &[f32] {
        &self.storage.dense()[self.range.clone()]
    }

    pub(super) fn into_vec(self) -> Vec<f32> {
        if self.repeat.is_none() && self.range.start == 0 {
            match self.storage {
                Storage::Flat(data) if self.range.end == data.len() => return Arc::unwrap_or_clone(data),
                Storage::Layers(ref stack) if self.range.end == stack.width * stack.layers.len() => {
                    return stack.dense.get().cloned().unwrap_or_else(|| stack.collect());
                }
                _ => {}
            }
        }
        self.to_vec()
    }

    pub(super) fn recycle(self, arena: &mut TensorArena) {
        match self.storage {
            Storage::Flat(data) => {
                if let Ok(v) = Arc::try_unwrap(data) { arena.put_f32(v); }
            }
            Storage::Layers(stack) => {
                if let Ok(stack) = Arc::try_unwrap(stack) {
                    for layer in stack.layers { layer.recycle(arena); }
                    if let Some(v) = stack.dense.into_inner() { arena.put_f32(v); }
                }
            }
        }
    }
}
