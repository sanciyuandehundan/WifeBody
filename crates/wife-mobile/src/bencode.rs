//! Strict bounded Bencode codec for BitTorrent DHT (max depth 32, lexicographical byte keys).

use anyhow::{bail, Result};
use std::collections::BTreeMap;

pub const MAX_DEPTH: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BValue {
    Int(i64),
    Bytes(Vec<u8>),
    List(Vec<BValue>),
    Dict(BTreeMap<Vec<u8>, BValue>),
}

impl BValue {
    pub fn bytes(data: impl Into<Vec<u8>>) -> Self {
        Self::Bytes(data.into())
    }

    pub fn str_bytes(s: &str) -> Self {
        Self::Bytes(s.as_bytes().to_vec())
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_dict(&self) -> Option<&BTreeMap<Vec<u8>, BValue>> {
        match self {
            Self::Dict(d) => Some(d),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[BValue]> {
        match self {
            Self::List(l) => Some(l),
            _ => None,
        }
    }
}

pub fn encode(value: &BValue) -> Vec<u8> {
    let mut out = Vec::new();
    encode_into(value, &mut out);
    out
}

fn encode_into(value: &BValue, out: &mut Vec<u8>) {
    match value {
        BValue::Int(v) => {
            out.push(b'i');
            out.extend_from_slice(v.to_string().as_bytes());
            out.push(b'e');
        }
        BValue::Bytes(bytes) => {
            out.extend_from_slice(bytes.len().to_string().as_bytes());
            out.push(b':');
            out.extend_from_slice(bytes);
        }
        BValue::List(items) => {
            out.push(b'l');
            for item in items {
                encode_into(item, out);
            }
            out.push(b'e');
        }
        BValue::Dict(map) => {
            out.push(b'd');
            for (k, v) in map {
                out.extend_from_slice(k.len().to_string().as_bytes());
                out.push(b':');
                out.extend_from_slice(k);
                encode_into(v, out);
            }
            out.push(b'e');
        }
    }
}

pub fn decode(data: &[u8]) -> Result<BValue> {
    let (value, end) = decode_at(data, 0, 0)?;
    if end != data.len() {
        bail!("trailing data after bencoded value");
    }
    Ok(value)
}

fn decode_at(data: &[u8], i: usize, depth: usize) -> Result<(BValue, usize)> {
    if depth >= MAX_DEPTH || i >= data.len() {
        bail!("bad bencode at {i}");
    }
    match data[i] {
        b'i' => {
            let end = data[i + 1..]
                .iter()
                .position(|&b| b == b'e')
                .map(|p| i + 1 + p)
                .ok_or_else(|| anyhow::anyhow!("unclosed bencode int"))?;
            let raw = std::str::from_utf8(&data[i + 1..end])?;
            let parsed: i64 = raw.parse()?;
            Ok((BValue::Int(parsed), end + 1))
        }
        b'l' => {
            let mut items = Vec::new();
            let mut pos = i + 1;
            while pos < data.len() && data[pos] != b'e' {
                let (item, next) = decode_at(data, pos, depth + 1)?;
                items.push(item);
                pos = next;
            }
            if pos >= data.len() || data[pos] != b'e' {
                bail!("unclosed bencode list");
            }
            Ok((BValue::List(items), pos + 1))
        }
        b'd' => {
            let mut map = BTreeMap::new();
            let mut pos = i + 1;
            while pos < data.len() && data[pos] != b'e' {
                let (key, after_key) = decode_at(data, pos, depth + 1)?;
                let BValue::Bytes(kbytes) = key else {
                    bail!("bencode dict key must be bytes");
                };
                let (val, next) = decode_at(data, after_key, depth + 1)?;
                map.insert(kbytes, val);
                pos = next;
            }
            if pos >= data.len() || data[pos] != b'e' {
                bail!("unclosed bencode dict");
            }
            Ok((BValue::Dict(map), pos + 1))
        }
        b'0'..=b'9' => {
            let colon = data[i..]
                .iter()
                .position(|&b| b == b':')
                .map(|p| i + p)
                .ok_or_else(|| anyhow::anyhow!("missing bencode string colon"))?;
            let len_str = std::str::from_utf8(&data[i..colon])?;
            let len: usize = len_str.parse()?;
            let start = colon + 1;
            let end = start
                .checked_add(len)
                .ok_or_else(|| anyhow::anyhow!("bencode string length overflow"))?;
            if end > data.len() {
                bail!("bencode string runs past end");
            }
            Ok((BValue::Bytes(data[start..end].to_vec()), end))
        }
        _ => bail!("bad bencode at {i}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::hex_encode;

    #[test]
    fn golden_vector_bencode() {
        let mut a = BTreeMap::new();
        a.insert(b"id".to_vec(), BValue::bytes(b"abc".to_vec()));
        let mut root = BTreeMap::new();
        root.insert(b"t".to_vec(), BValue::bytes(b"aa".to_vec()));
        root.insert(b"y".to_vec(), BValue::str_bytes("q"));
        root.insert(b"q".to_vec(), BValue::str_bytes("ping"));
        root.insert(b"a".to_vec(), BValue::Dict(a));

        let encoded = encode(&BValue::Dict(root.clone()));
        assert_eq!(encoded, b"d1:ad2:id3:abce1:q4:ping1:t2:aa1:y1:qe");
        assert_eq!(
            hex_encode(&encoded),
            "64313a6164323a6964333a61626365313a71343a70696e67313a74323a6161313a79313a7165"
        );
        let decoded = decode(&encoded).unwrap();
        assert_eq!(decoded, BValue::Dict(root));
    }

    #[test]
    fn rejects_excessive_depth_and_trailing_data() {
        let mut deep = vec![b'l'; MAX_DEPTH + 1];
        deep.extend(vec![b'e'; MAX_DEPTH + 1]);
        assert!(decode(&deep).is_err());
        assert!(decode(b"i1ee").is_err());
    }
}
