//! Strict `.w4cm` v2 binary weight container reader and writer.
//!
//! Binary layout (all little-endian):
//! - 64B header:
//!   - `magic: [u8; 4]` = `b"W4CM"`
//!   - `version: u32` = `2`
//!   - `flags: u32` = `0`
//!   - `num_channels: u32` = `16`
//!   - `hidden_dim: u32`
//!   - `num_bands: u32` = `8`
//!   - `fw_heads: u32`
//!   - `fw_key_dim: u32`
//!   - `fw_val_dim: u32`
//!   - `hazard_bins: u32` = `16`
//!   - `policy_actions: u32` = `7`
//!   - `num_tensors: u32`
//!   - `manifest_fnv64: u64`
//!   - `reserved: u64` = `0`
//! - `num_tensors` x 64B directory entries:
//!   - `name: [u8; 40]` zero-padded ASCII
//!   - `ndim: u32` (1..=4)
//!   - `shape: [u32; 4]`
//!   - `byte_offset: u32` (64B-aligned offset from payload start)
//! - 64B-aligned FP32 payload (row-major C-contiguous)
//! - Trailing 8B `u64` LE FNV-1a 64-bit checksum over all preceding bytes.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};

use crate::manifest::{
    fnv1a64, ChannelManifest, HAZARD_BINS, NUM_BANDS, NUM_CHANNELS, NUM_POLICY_ACTIONS,
};

pub const W4CM_MAGIC: [u8; 4] = *b"W4CM";
pub const W4CM_VERSION: u32 = 2;
pub const W4CM_HEADER_BYTES: usize = 64;
pub const W4CM_DIR_ENTRY_BYTES: usize = 64;
pub const W4CM_NAME_BYTES: usize = 40;
pub const W4CM_ALIGN_BYTES: usize = 64;
pub const W4CM_FOOTER_BYTES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct W4cmHeader {
    pub version: u32,
    pub flags: u32,
    pub num_channels: u32,
    pub hidden_dim: u32,
    pub num_bands: u32,
    pub fw_heads: u32,
    pub fw_key_dim: u32,
    pub fw_val_dim: u32,
    pub hazard_bins: u32,
    pub policy_actions: u32,
    pub num_tensors: u32,
    pub manifest_fnv64: u64,
    pub reserved: u64,
}

impl W4cmHeader {
    pub fn validate(&self, expected_manifest_fnv64: Option<u64>) -> Result<()> {
        ensure!(
            self.version == W4CM_VERSION,
            "unsupported w4cm version {} (expected {})",
            self.version,
            W4CM_VERSION
        );
        ensure!(
            self.flags == 0,
            "unsupported non-zero w4cm flags: {:#010x}",
            self.flags
        );
        ensure!(
            self.num_channels as usize == NUM_CHANNELS,
            "w4cm num_channels {} != {}",
            self.num_channels,
            NUM_CHANNELS
        );
        ensure!(
            self.num_bands as usize == NUM_BANDS,
            "w4cm num_bands {} != {}",
            self.num_bands,
            NUM_BANDS
        );
        ensure!(
            self.hidden_dim > 0 && (self.hidden_dim as usize) % NUM_BANDS == 0,
            "w4cm hidden_dim {} must be positive and divisible by {}",
            self.hidden_dim,
            NUM_BANDS
        );
        ensure!(
            self.fw_heads > 0 && self.fw_key_dim > 0 && self.fw_val_dim > 0,
            "w4cm fast-weight dims must be non-zero"
        );
        ensure!(
            self.hazard_bins as usize == HAZARD_BINS,
            "w4cm hazard_bins {} != {}",
            self.hazard_bins,
            HAZARD_BINS
        );
        ensure!(
            self.policy_actions as usize == NUM_POLICY_ACTIONS,
            "w4cm policy_actions {} != {}",
            self.policy_actions,
            NUM_POLICY_ACTIONS
        );
        ensure!(self.num_tensors > 0, "w4cm num_tensors must be positive");
        if let Some(exp) = expected_manifest_fnv64 {
            ensure!(
                self.manifest_fnv64 == exp,
                "w4cm manifest_fnv64 mismatch: file={:#018x}, expected={:#018x}",
                self.manifest_fnv64,
                exp
            );
        }
        Ok(())
    }

    pub fn to_le_bytes(&self) -> [u8; W4CM_HEADER_BYTES] {
        let mut out = [0u8; W4CM_HEADER_BYTES];
        out[0..4].copy_from_slice(&W4CM_MAGIC);
        out[4..8].copy_from_slice(&self.version.to_le_bytes());
        out[8..12].copy_from_slice(&self.flags.to_le_bytes());
        out[12..16].copy_from_slice(&self.num_channels.to_le_bytes());
        out[16..20].copy_from_slice(&self.hidden_dim.to_le_bytes());
        out[20..24].copy_from_slice(&self.num_bands.to_le_bytes());
        out[24..28].copy_from_slice(&self.fw_heads.to_le_bytes());
        out[28..32].copy_from_slice(&self.fw_key_dim.to_le_bytes());
        out[32..36].copy_from_slice(&self.fw_val_dim.to_le_bytes());
        out[36..40].copy_from_slice(&self.hazard_bins.to_le_bytes());
        out[40..44].copy_from_slice(&self.policy_actions.to_le_bytes());
        out[44..48].copy_from_slice(&self.num_tensors.to_le_bytes());
        out[48..56].copy_from_slice(&self.manifest_fnv64.to_le_bytes());
        out[56..64].copy_from_slice(&self.reserved.to_le_bytes());
        out
    }

    pub fn from_le_bytes(buf: &[u8]) -> Result<Self> {
        ensure!(
            buf.len() >= W4CM_HEADER_BYTES,
            "w4cm buffer too short for header ({} < {})",
            buf.len(),
            W4CM_HEADER_BYTES
        );
        ensure!(
            buf[0..4] == W4CM_MAGIC,
            "invalid w4cm magic bytes: {:?}",
            &buf[0..4]
        );
        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        let u64_at = |off: usize| -> u64 {
            u64::from_le_bytes([
                buf[off],
                buf[off + 1],
                buf[off + 2],
                buf[off + 3],
                buf[off + 4],
                buf[off + 5],
                buf[off + 6],
                buf[off + 7],
            ])
        };
        Ok(Self {
            version: u32_at(4),
            flags: u32_at(8),
            num_channels: u32_at(12),
            hidden_dim: u32_at(16),
            num_bands: u32_at(20),
            fw_heads: u32_at(24),
            fw_key_dim: u32_at(28),
            fw_val_dim: u32_at(32),
            hazard_bins: u32_at(36),
            policy_actions: u32_at(40),
            num_tensors: u32_at(44),
            manifest_fnv64: u64_at(48),
            reserved: u64_at(56),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct W4cmTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl W4cmTensor {
    pub fn new(name: impl Into<String>, shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let name = name.into();
        ensure!(
            !name.is_empty() && name.len() <= W4CM_NAME_BYTES && name.is_ascii(),
            "invalid w4cm tensor name '{name}'"
        );
        ensure!(
            !shape.is_empty() && shape.len() <= 4,
            "tensor '{name}' ndim {} must be in 1..=4",
            shape.len()
        );
        let expected_len = shape.iter().try_fold(1usize, |acc, &d| {
            if d == 0 {
                None
            } else {
                acc.checked_mul(d)
            }
        });
        let Some(n) = expected_len else {
            bail!("tensor '{name}' has invalid shape {:?}", shape);
        };
        ensure!(
            data.len() == n,
            "tensor '{name}' length {} != shape product {}",
            data.len(),
            n
        );
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "tensor '{name}' contains non-finite FP32 value"
        );
        Ok(Self { name, shape, data })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct W4cmArchive {
    pub header: W4cmHeader,
    pub tensors: BTreeMap<String, W4cmTensor>,
}

impl W4cmArchive {
    pub fn get_tensor(&self, name: &str, expected_shape: &[usize]) -> Result<&[f32]> {
        let t = self
            .tensors
            .get(name)
            .with_context(|| format!("missing required w4cm tensor '{name}'"))?;
        ensure!(
            t.shape.as_slice() == expected_shape,
            "w4cm tensor '{name}' shape mismatch: got {:?}, expected {:?}",
            t.shape,
            expected_shape
        );
        Ok(&t.data)
    }

    pub fn get_optional_tensor(&self, name: &str, expected_shape: &[usize]) -> Result<Option<&[f32]>> {
        let Some(t) = self.tensors.get(name) else {
            return Ok(None);
        };
        ensure!(
            t.shape.as_slice() == expected_shape,
            "w4cm tensor '{name}' shape mismatch: got {:?}, expected {:?}",
            t.shape,
            expected_shape
        );
        Ok(Some(&t.data))
    }

    pub fn serialize_bytes(&self) -> Result<Vec<u8>> {
        let mut hdr = self.header;
        hdr.num_tensors = self.tensors.len() as u32;
        hdr.validate(None)?;

        let mut dir_entries = Vec::with_capacity(self.tensors.len() * W4CM_DIR_ENTRY_BYTES);
        let mut payload = Vec::new();

        for tensor in self.tensors.values() {
            ensure!(
                !tensor.name.is_empty()
                    && tensor.name.len() <= W4CM_NAME_BYTES
                    && tensor.name.is_ascii(),
                "invalid tensor name '{}'",
                tensor.name
            );
            ensure!(
                !tensor.shape.is_empty() && tensor.shape.len() <= 4,
                "invalid tensor ndim for '{}'",
                tensor.name
            );
            let expected_elems = tensor.shape.iter().try_fold(1usize, |acc, &d| {
                if d == 0 {
                    None
                } else {
                    acc.checked_mul(d)
                }
            });
            let Some(n_elems) = expected_elems else {
                bail!("invalid shape {:?} for tensor '{}'", tensor.shape, tensor.name);
            };
            ensure!(
                tensor.data.len() == n_elems,
                "tensor '{}' data len {} != shape product {}",
                tensor.name,
                tensor.data.len(),
                n_elems
            );
            ensure!(
                tensor.data.iter().all(|v| v.is_finite()),
                "non-finite FP32 value in tensor '{}'",
                tensor.name
            );
            let pad = (W4CM_ALIGN_BYTES - (payload.len() % W4CM_ALIGN_BYTES)) % W4CM_ALIGN_BYTES;
            payload.resize(payload.len() + pad, 0u8);
            let byte_offset = u32::try_from(payload.len())
                .context("w4cm payload exceeds u32 byte_offset range")?;

            let mut entry = [0u8; W4CM_DIR_ENTRY_BYTES];
            entry[..tensor.name.len()].copy_from_slice(tensor.name.as_bytes());
            entry[40..44].copy_from_slice(&(tensor.shape.len() as u32).to_le_bytes());
            for (idx, &dim) in tensor.shape.iter().enumerate() {
                let d_u32 = u32::try_from(dim).context("tensor dim exceeds u32")?;
                let off = 44 + idx * 4;
                entry[off..off + 4].copy_from_slice(&d_u32.to_le_bytes());
            }
            entry[60..64].copy_from_slice(&byte_offset.to_le_bytes());
            dir_entries.extend_from_slice(&entry);

            for &v in &tensor.data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
        }
        let tail_pad = (W4CM_ALIGN_BYTES - (payload.len() % W4CM_ALIGN_BYTES)) % W4CM_ALIGN_BYTES;
        payload.resize(payload.len() + tail_pad, 0u8);

        let mut out = Vec::with_capacity(
            W4CM_HEADER_BYTES + dir_entries.len() + payload.len() + W4CM_FOOTER_BYTES,
        );
        out.extend_from_slice(&hdr.to_le_bytes());
        out.extend_from_slice(&dir_entries);
        out.extend_from_slice(&payload);
        let checksum = fnv1a64(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    pub fn parse_bytes(raw: &[u8], expected_manifest_fnv64: Option<u64>) -> Result<Self> {
        ensure!(
            raw.len() >= W4CM_HEADER_BYTES + W4CM_FOOTER_BYTES,
            "w4cm file truncated ({} bytes)",
            raw.len()
        );
        let body_len = raw.len() - W4CM_FOOTER_BYTES;
        let stored_checksum = u64::from_le_bytes([
            raw[body_len],
            raw[body_len + 1],
            raw[body_len + 2],
            raw[body_len + 3],
            raw[body_len + 4],
            raw[body_len + 5],
            raw[body_len + 6],
            raw[body_len + 7],
        ]);
        let computed_checksum = fnv1a64(&raw[..body_len]);
        ensure!(
            stored_checksum == computed_checksum,
            "w4cm FNV-1a checksum mismatch: stored={stored_checksum:#018x}, computed={computed_checksum:#018x}"
        );

        let header = W4cmHeader::from_le_bytes(raw)?;
        header.validate(expected_manifest_fnv64)?;

        let dir_bytes = (header.num_tensors as usize)
            .checked_mul(W4CM_DIR_ENTRY_BYTES)
            .context("w4cm directory size overflow")?;
        let payload_start = W4CM_HEADER_BYTES
            .checked_add(dir_bytes)
            .context("w4cm payload start overflow")?;
        ensure!(
            payload_start <= body_len,
            "w4cm directory extends past payload end ({payload_start} > {body_len})"
        );
        let payload = &raw[payload_start..body_len];

        let mut tensors = BTreeMap::new();
        let mut ranges: Vec<(usize, usize, String)> =
            Vec::with_capacity(header.num_tensors as usize);
        for idx in 0..(header.num_tensors as usize) {
            let off = W4CM_HEADER_BYTES + idx * W4CM_DIR_ENTRY_BYTES;
            let entry = &raw[off..off + W4CM_DIR_ENTRY_BYTES];
            let name_end = entry[..W4CM_NAME_BYTES]
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(W4CM_NAME_BYTES);
            let name = std::str::from_utf8(&entry[..name_end])
                .context("w4cm tensor name is not valid UTF-8")?
                .to_string();
            ensure!(
                !name.is_empty() && name.is_ascii(),
                "w4cm tensor name '{name}' must be non-empty ASCII"
            );
            let ndim = u32::from_le_bytes([entry[40], entry[41], entry[42], entry[43]]) as usize;
            ensure!((1..=4).contains(&ndim), "tensor '{name}' invalid ndim {ndim}");
            let mut shape = Vec::with_capacity(ndim);
            let mut num_elems = 1usize;
            for d in 0..ndim {
                let d_off = 44 + d * 4;
                let dim = u32::from_le_bytes([
                    entry[d_off],
                    entry[d_off + 1],
                    entry[d_off + 2],
                    entry[d_off + 3],
                ]) as usize;
                ensure!(dim > 0, "tensor '{name}' has zero dimension");
                num_elems = num_elems
                    .checked_mul(dim)
                    .context("tensor element count overflow")?;
                shape.push(dim);
            }
            let byte_offset =
                u32::from_le_bytes([entry[60], entry[61], entry[62], entry[63]]) as usize;
            ensure!(
                byte_offset % W4CM_ALIGN_BYTES == 0,
                "tensor '{name}' offset {byte_offset} not {W4CM_ALIGN_BYTES}B-aligned"
            );
            let byte_len = num_elems
                .checked_mul(4)
                .context("tensor byte length overflow")?;
            let end = byte_offset
                .checked_add(byte_len)
                .context("tensor slice end overflow")?;
            ensure!(
                end <= payload.len(),
                "tensor '{name}' exceeds payload bounds ({end} > {})",
                payload.len()
            );

            let mut data = Vec::with_capacity(num_elems);
            for chunk in payload[byte_offset..end].chunks_exact(4) {
                let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                ensure!(
                    val.is_finite(),
                    "tensor '{name}' contains non-finite FP32 value"
                );
                data.push(val);
            }
            ensure!(
                !tensors.contains_key(&name),
                "duplicate tensor name '{name}' in w4cm archive"
            );
            ranges.push((byte_offset, end, name.clone()));
            tensors.insert(name.clone(), W4cmTensor { name, shape, data });
        }
        ranges.sort_by_key(|(start, _, _)| *start);
        for win in ranges.windows(2) {
            ensure!(
                win[0].1 <= win[1].0,
                "overlapping w4cm tensor payload ranges: '{}' [{}..{}) vs '{}' [{}..{})",
                win[0].2,
                win[0].0,
                win[0].1,
                win[1].2,
                win[1].0,
                win[1].1
            );
        }

        Ok(Self { header, tensors })
    }

    pub fn load_file(path: impl AsRef<Path>, verify_locked_manifest: bool) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())
            .with_context(|| format!("failed to read w4cm file {}", path.as_ref().display()))?;
        let expected = verify_locked_manifest.then(|| ChannelManifest::locked_v1().fnv64);
        Self::parse_bytes(&bytes, expected)
    }

    pub fn save_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.serialize_bytes()?;
        std::fs::write(path.as_ref(), bytes)
            .with_context(|| format!("failed to write w4cm file {}", path.as_ref().display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w4cm_roundtrip_and_strict_checksum_verification() {
        let manifest = ChannelManifest::locked_v1();
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "cfc.h_eq".into(),
            W4cmTensor::new("cfc.h_eq", vec![32], vec![0.25; 32]).unwrap(),
        );
        tensors.insert(
            "policy.b".into(),
            W4cmTensor::new("policy.b", vec![7], vec![0.0, -0.1, 0.2, 0.3, -0.4, 0.5, 0.1])
                .unwrap(),
        );
        let archive = W4cmArchive {
            header: W4cmHeader {
                version: W4CM_VERSION,
                flags: 0,
                num_channels: NUM_CHANNELS as u32,
                hidden_dim: 32,
                num_bands: NUM_BANDS as u32,
                fw_heads: 4,
                fw_key_dim: 16,
                fw_val_dim: 16,
                hazard_bins: HAZARD_BINS as u32,
                policy_actions: NUM_POLICY_ACTIONS as u32,
                num_tensors: 2,
                manifest_fnv64: manifest.fnv64,
                reserved: 0,
            },
            tensors,
        };
        let bytes = archive.serialize_bytes().unwrap();
        let decoded = W4cmArchive::parse_bytes(&bytes, Some(manifest.fnv64)).unwrap();
        assert_eq!(decoded, archive);

        // Corrupt 1 payload byte -> must fail checksum strictly (no silent fallback).
        let mut corrupted = bytes.clone();
        corrupted[W4CM_HEADER_BYTES + 2 * W4CM_DIR_ENTRY_BYTES] ^= 0x01;
        assert!(W4cmArchive::parse_bytes(&corrupted, Some(manifest.fnv64)).is_err());

        // Wrong manifest hash -> must fail strictly.
        assert!(W4cmArchive::parse_bytes(&bytes, Some(manifest.fnv64 ^ 1)).is_err());

        // Legacy v1 header (even with valid recomputed checksum) -> must be strictly rejected.
        let mut v1_bytes = bytes.clone();
        v1_bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        let body_len = v1_bytes.len() - W4CM_FOOTER_BYTES;
        let v1_checksum = fnv1a64(&v1_bytes[..body_len]);
        v1_bytes[body_len..].copy_from_slice(&v1_checksum.to_le_bytes());
        let err = W4cmArchive::parse_bytes(&v1_bytes, Some(manifest.fnv64))
            .expect_err("w4cm version 1 must be strictly rejected");
        assert!(
            err.to_string().contains("unsupported w4cm version 1"),
            "unexpected error: {err}"
        );
    }
}
