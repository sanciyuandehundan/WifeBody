//! Native Rust Qwen4 BPE tokenizer + incremental streaming UTF-8 decoder.
//!
//! Parses `tokenizer_files.tokenizer.json` / `tokenizer_config.json` directly from
//! `.w4m`'s embedded `ModelConfigJson`, and preserves exact Qwen4 special tokens:
//!   - `<|im_start|>`, `<|im_end|>`
//!   - `<|vision_start|>` (248053), `<|vision_end|>` (248054), `<|image_pad|>` (248056)
//!   - `ple_eos` (248044)

use std::collections::{HashMap, HashSet};

use serde_json::Value;

pub const TOKEN_PLE_EOS: u32 = 248_044;
pub const TOKEN_VISION_START: u32 = 248_053;
pub const TOKEN_VISION_END: u32 = 248_054;
pub const TOKEN_IMAGE_PAD: u32 = 248_056;
pub const TOKEN_THINK_START: u32 = 248_068;
pub const TOKEN_THINK_END: u32 = 248_069;
pub const DEFAULT_IM_START: u32 = 248_045;
pub const DEFAULT_IM_END: u32 = 248_046;

#[derive(Clone, Debug)]
pub struct SpecialTokens {
    pub im_start: u32,
    pub im_end: u32,
    pub vision_start: u32,
    pub vision_end: u32,
    pub image_pad: u32,
    pub ple_eos: u32,
    pub think_start: u32,
    pub think_end: u32,
}

impl Default for SpecialTokens {
    fn default() -> Self {
        Self {
            im_start: DEFAULT_IM_START,
            im_end: DEFAULT_IM_END,
            vision_start: TOKEN_VISION_START,
            vision_end: TOKEN_VISION_END,
            image_pad: TOKEN_IMAGE_PAD,
            ple_eos: TOKEN_PLE_EOS,
            think_start: TOKEN_THINK_START,
            think_end: TOKEN_THINK_END,
        }
    }
}

/// Build the GPT-2/Qwen byte-to-unicode mapping used by HF `ByteLevel` BPE.
fn build_byte_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

#[derive(Clone, Debug, Default)]
struct SpecialNode {
    next: Vec<(u8, usize)>,
    terminal: Option<u32>,
}

// Tokens are exact model bytes. Match the earliest position and then the
// longest token at that position. Registration order breaks duplicate ties.
#[derive(Clone, Debug)]
struct SpecialIndex {
    first: [usize; 256],
    nodes: Vec<SpecialNode>,
}

impl SpecialIndex {
    fn build(entries: &[(String, u32)]) -> Self {
        let mut tree = Self { first: [0; 256], nodes: vec![SpecialNode::default()] };
        for (text, id) in entries {
            let mut node = 0;
            for byte in text.bytes() {
                node = match tree.nodes[node].next.iter().find(|(b, _)| *b == byte) {
                    Some((_, to)) => *to,
                    None => {
                        let to = tree.nodes.len();
                        tree.nodes.push(SpecialNode::default());
                        tree.nodes[node].next.push((byte, to));
                        if node == 0 { tree.first[byte as usize] = to; }
                        to
                    }
                };
            }
            if node != 0 { tree.nodes[node].terminal.get_or_insert(*id); }
        }
        tree
    }

    fn find(&self, text: &str) -> Option<(usize, usize, u32)> {
        let bytes = text.as_bytes();
        for (start, &byte) in bytes.iter().enumerate() {
            let mut node = self.first[byte as usize];
            if node == 0 { continue; }
            let mut end = start + 1;
            let mut best = None;
            loop {
                let state = &self.nodes[node];
                if let Some(id) = state.terminal { best = Some((start, end, id)); }
                let Some(&c) = bytes.get(end) else { break; };
                let Some(&(_, child)) = state.next.iter().find(|(b, _)| *b == c) else { break; };
                node = child;
                end += 1;
            }
            if best.is_some() { return best; }
        }
        None
    }
}

#[derive(Default)]
struct RankScratch {
    ends: Vec<usize>,
    prev: Vec<usize>,
    pairs: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize, usize, usize)>>,
}

#[derive(Clone, Debug)]
pub struct Qwen4Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    merges: HashMap<String, HashMap<String, usize>>,
    special_index: SpecialIndex,
    special_by_str: Vec<(String, u32)>,
    added_token_ids: HashSet<u32>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
    pub special: SpecialTokens,
    cached_vocab:std::sync::OnceLock<Vec<Vec<u8>>>,
    cached_vocab_index: std::sync::OnceLock<crate::grammar::VocabByteIndex>,
    ranks: HashMap<Vec<u8>,u32>,
    rank_bytes: Vec<Vec<u8>>,
    split: bool,
}

/// Pure-Rust Unicode BPE pretokenizer matching Qwen4 / GPT-2 tiktoken rules
/// with deterministic byte boundaries.
pub fn split_qwen_pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let next_char = |pos: usize| -> Option<(char, usize)> {
        text[pos..].chars().next().map(|c| (c, pos + c.len_utf8()))
    };
    let is_letter = |c: char| c.is_alphabetic();
    let is_number = |c: char| c.is_numeric();
    let is_crlf = |c: char| c == '\r' || c == '\n';

    while i < bytes.len() {
        let rem = &text[i..];
        // Contractions.
        if rem.starts_with('\'') {
            let mut matched = 0usize;
            for pat in ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"] {
                if rem.len() >= pat.len() && rem.as_bytes()[..pat.len()].eq_ignore_ascii_case(pat.as_bytes()) {
                    matched = pat.len();
                    break;
                }
            }
            if matched > 0 {
                out.push(&text[i..i + matched]);
                i += matched;
                continue;
            }
        }
        let Some((c0, n0)) = next_char(i) else { break };
        // Letter runs with an optional leading separator.
        if is_letter(c0) {
            let mut j = n0;
            while let Some((c, nj)) = next_char(j) {
                if is_letter(c) { j = nj; } else { break; }
            }
            out.push(&text[i..j]);
            i = j;
            continue;
        }
        if !is_crlf(c0) && !is_number(c0) {
            if let Some((c1, n1)) = next_char(n0) {
                if is_letter(c1) {
                    let mut j = n1;
                    while let Some((c, nj)) = next_char(j) {
                        if is_letter(c) { j = nj; } else { break; }
                    }
                    out.push(&text[i..j]);
                    i = j;
                    continue;
                }
            }
        }
        // Single numeric character.
        if is_number(c0) {
            out.push(&text[i..n0]);
            i = n0;
            continue;
        }
        // Symbol runs and following line breaks.
        let p_start = if c0 == ' ' { n0 } else { i };
        if let Some((cp, np)) = next_char(p_start) {
            if !cp.is_whitespace() && !is_letter(cp) && !is_number(cp) {
                let mut j = np;
                while let Some((c, nj)) = next_char(j) {
                    if !c.is_whitespace() && !is_letter(c) && !is_number(c) {
                        j = nj;
                    } else {
                        break;
                    }
                }
                while let Some((c, nj)) = next_char(j) {
                    if is_crlf(c) { j = nj; } else { break; }
                }
                out.push(&text[i..j]);
                i = j;
                continue;
            }
        }
        // Whitespace and newline runs.
        if c0.is_whitespace() {
            let mut j = n0;
            let mut last_crlf_end: Option<usize> = if is_crlf(c0) { Some(n0) } else { None };
            while let Some((c, nj)) = next_char(j) {
                if c.is_whitespace() {
                    if is_crlf(c) {
                        last_crlf_end = Some(nj);
                    }
                    j = nj;
                } else {
                    break;
                }
            }
            if let Some(cr_end) = last_crlf_end {
                out.push(&text[i..cr_end]);
                i = cr_end;
                continue;
            }
            if j < bytes.len() {
                if let Some((bi, _)) = text[i..j].char_indices().next_back() {
                    if bi > 0 {
                        out.push(&text[i..i + bi]);
                        i += bi;
                        continue;
                    }
                }
            }
            out.push(&text[i..j]);
            i = j;
            continue;
        }
        out.push(&text[i..n0]);
        i = n0;
    }
    out
}

fn has_qwen_split_pretokenizer(tj: &Value) -> bool {
    let Some(pt) = tj.get("pre_tokenizer") else {
        return false;
    };
    let check_one = |node: &Value| -> bool {
        match node.get("type").and_then(|v| v.as_str()) {
            Some("Split") => true,
            Some("ByteLevel") => node.get("use_regex").and_then(|v| v.as_bool()).unwrap_or(true),
            _ => false,
        }
    };
    if pt.get("type").and_then(|v| v.as_str()) == Some("Sequence") {
        pt.get("pretokenizers")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| arr.iter().any(check_one))
    } else {
        check_one(pt)
    }
}

impl Qwen4Tokenizer {
    /// Parse a standalone HuggingFace `tokenizer.json` file (Qwen2/Qwen2.5/Qwen3 ByteLevel BPE)
    /// without injecting unrelated default special token IDs.
    pub fn from_tokenizer_json_file(path: impl AsRef<std::path::Path>) -> anyhow::Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref())
            .map_err(|e| anyhow::anyhow!("read tokenizer.json {}: {e}", path.as_ref().display()))?;
        let tj: Value = serde_json::from_str(&raw)
            .map_err(|e| anyhow::anyhow!("parse tokenizer.json {}: {e}", path.as_ref().display()))?;
        Self::from_tokenizer_json_value(&tj)
    }

    /// Parse a standalone HuggingFace `tokenizer.json` JSON object (Qwen2/Qwen2.5/Qwen3 ByteLevel BPE).
    pub fn from_tokenizer_json_value(tj: &Value) -> anyhow::Result<Self> {
        let (byte_to_unicode, unicode_to_byte) = build_byte_to_unicode();
        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut id_to_token: HashMap<u32, String> = HashMap::new();
        let mut merges: HashMap<String, HashMap<String, usize>> = HashMap::new();
        let mut special_by_str: Vec<(String, u32)> = Vec::new();
        let mut added_token_ids: HashSet<u32> = HashSet::new();
        let mut special = SpecialTokens::default();

        let vobj = tj
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(|v| v.as_object())
            .ok_or_else(|| anyhow::anyhow!("tokenizer.json missing model.vocab"))?;
        for (tok, id_v) in vobj {
            if let Some(id) = id_v.as_u64() {
                let id_u = id as u32;
                vocab.insert(tok.clone(), id_u);
                id_to_token.insert(id_u, tok.clone());
            }
        }
        if let Some(marr) = tj
            .get("model")
            .and_then(|m| m.get("merges"))
            .and_then(|v| v.as_array())
        {
            for (rank, entry) in marr.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.entry(a.to_owned()).or_default().insert(b.to_owned(), rank);
                    }
                } else if let Some(pair) = entry.as_array() {
                    if pair.len() == 2 {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.entry(a.to_owned()).or_default().insert(b.to_owned(), rank);
                        }
                    }
                }
            }
        }
        if let Some(added) = tj.get("added_tokens").and_then(|v| v.as_array()) {
            for item in added {
                if let (Some(id), Some(content)) = (
                    item.get("id").and_then(|v| v.as_u64()),
                    item.get("content").and_then(|v| v.as_str()),
                ) {
                    if content.is_empty() {
                        continue;
                    }
                    let id_u = id as u32;
                    vocab.insert(content.to_string(), id_u);
                    id_to_token.insert(id_u, content.to_string());
                    added_token_ids.insert(id_u);
                    special_by_str.retain(|(s, n)| s != content && *n != id_u);
                    special_by_str.push((content.to_string(), id_u));
                    match content {
                        "<|im_start|>" => special.im_start = id_u,
                        "<|im_end|>" => special.im_end = id_u,
                        "<|endoftext|>" => special.ple_eos = id_u,
                        _ => {}
                    }
                }
            }
        }
        special_by_str.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let split = has_qwen_split_pretokenizer(tj);
        Ok(Self {
            vocab,
            id_to_token,
            merges,
            special_index: SpecialIndex::build(&special_by_str),
            special_by_str,
            added_token_ids,
            byte_to_unicode,
            unicode_to_byte,
            special,
            cached_vocab: Default::default(),
            cached_vocab_index: Default::default(),
            ranks: HashMap::new(),
            rank_bytes: Vec::new(),
            split,
        })
    }

    /// Parse tokenizer directly from `.w4m`'s `config_json` (`tokenizer_files["tokenizer.json"]` or `tokenizer`).
    /// Fails closed if no valid vocabulary is present.
    pub fn from_w4m_config(config_json: &Value) -> anyhow::Result<Self> {
        let mut tok = Self::parse_w4m_config_inner(config_json, true)?;
        anyhow::ensure!(!tok.vocab.is_empty(), "missing embedded Qwen4 tokenizer vocabulary");
        tok.special_by_str
            .sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        tok.special_index = SpecialIndex::build(&tok.special_by_str);
        Ok(tok)
    }

    fn parse_w4m_config_inner(config_json: &Value, require_vocab: bool) -> anyhow::Result<Self> {
        let (byte_to_unicode, unicode_to_byte) = build_byte_to_unicode();
        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut id_to_token: HashMap<u32, String> = HashMap::new();
        let mut merges: HashMap<String, HashMap<String, usize>> = HashMap::new();
        let mut special_by_str: Vec<(String, u32)> = Vec::new();
        let mut added_token_ids: HashSet<u32> = HashSet::new();
        let mut special = SpecialTokens::default();

        if let Some(eos) = config_json
            .get("text_config")
            .and_then(|t| t.get("eos_token_id"))
            .and_then(|v| v.as_u64())
        {
            special.ple_eos = eos as u32;
        }

        let tok_json_opt: Option<Value> = config_json
            .get("tokenizer_files")
            .and_then(|tf| tf.get("tokenizer.json"))
            .and_then(|v| v.as_str())
            .map(serde_json::from_str::<Value>)
            .transpose()?
            .or_else(|| config_json.get("tokenizer").cloned());

        let split = tok_json_opt.as_ref().is_some_and(has_qwen_split_pretokenizer);
        if let Some(tj) = tok_json_opt {
            if let Some(vobj) = tj
                .get("model")
                .and_then(|m| m.get("vocab"))
                .and_then(|v| v.as_object())
            {
                for (tok, id_v) in vobj {
                    if let Some(id) = id_v.as_u64() {
                        let id_u = id as u32;
                        vocab.insert(tok.clone(), id_u);
                        id_to_token.insert(id_u, tok.clone());
                    }
                }
            }
            if let Some(marr) = tj
                .get("model")
                .and_then(|m| m.get("merges"))
                .and_then(|v| v.as_array())
            {
                for (rank, entry) in marr.iter().enumerate() {
                    if let Some(s) = entry.as_str() {
                        if let Some((a, b)) = s.split_once(' ') {
                            merges.entry(a.to_owned()).or_default().insert(b.to_owned(), rank);
                        }
                    } else if let Some(pair) = entry.as_array() {
                        if pair.len() == 2 {
                            if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                                merges.entry(a.to_owned()).or_default().insert(b.to_owned(), rank);
                            }
                        }
                    }
                }
            }
            if let Some(added) = tj.get("added_tokens").and_then(|v| v.as_array()) {
                for item in added {
                    if let (Some(id), Some(content)) = (
                        item.get("id").and_then(|v| v.as_u64()),
                        item.get("content").and_then(|v| v.as_str()),
                    ) {
                        if content.is_empty() { continue; }
                        let id_u = id as u32;
                        vocab.insert(content.to_string(), id_u);
                        id_to_token.insert(id_u, content.to_string());
                        added_token_ids.insert(id_u);
                        special_by_str.retain(|(s, n)| s != content && *n != id_u);
                        special_by_str.push((content.to_string(), id_u));
                        match content {
                            "<|im_start|>" => special.im_start = id_u,
                            "<|im_end|>" => special.im_end = id_u,
                            "<|vision_start|>" => special.vision_start = id_u,
                            "<|vision_end|>" => special.vision_end = id_u,
                            "<|image_pad|>" => special.image_pad = id_u,
                            "<|endoftext|>" => special.ple_eos = id_u,
                            "<think>" => special.think_start = id_u,
                            "</think>" => special.think_end = id_u,
                            _ => {}
                        }
                    }
                }
            }
        }

        // Always ensure canonical special tokens are registered
        for (s, id) in [
            ("<|im_start|>", special.im_start),
            ("<|im_end|>", special.im_end),
            ("<|vision_start|>", special.vision_start),
            ("<|vision_end|>", special.vision_end),
            ("<|image_pad|>", special.image_pad),
            ("<|endoftext|>", special.ple_eos),
            ("<think>", special.think_start),
            ("</think>", special.think_end),
        ] {
            if !special_by_str.iter().any(|(k, _)| k == s) {
                special_by_str.push((s.to_string(), id));
            }
            added_token_ids.insert(id);
            id_to_token.entry(id).or_insert_with(|| s.to_string());
            vocab.entry(s.to_string()).or_insert(id);
        }
        // Longest special token first for greedy match
        special_by_str.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        if require_vocab {
            anyhow::ensure!(!vocab.is_empty(), "missing embedded Qwen4 tokenizer vocabulary");
        }
        Ok(Self {
            vocab,
            id_to_token,
            merges,
            special_index: SpecialIndex::build(&special_by_str),
            special_by_str,
            added_token_ids,
            byte_to_unicode,
            unicode_to_byte,
            special,
            cached_vocab: Default::default(),
            cached_vocab_index: Default::default(),
            ranks: HashMap::new(),
            rank_bytes: Vec::new(),
            split,
        })
    }

    pub fn load(config: &Value) -> anyhow::Result<Self> {
        use base64::Engine;
        use anyhow::{ensure, Context};
        let files = &config["tokenizer_files"];
        let Some(model) = files["tiktoken.model"].as_str() else {
            return Self::from_w4m_config(config);
        };
        let mut tok = Self::parse_w4m_config_inner(config, false)?;
        let cfg: Value = serde_json::from_str(
            files["tokenizer_config.json"]
                .as_str()
                .context("missing tokenizer config")?,
        )?;
        tok.split = true;
        for line in model.lines() {
            let (raw, id) = line.trim().split_once(' ').context("bad tiktoken row")?;
            let id = id.parse::<u32>()?;
            let bytes = base64::engine::general_purpose::STANDARD.decode(raw)?;
            ensure!(
                id as usize == tok.rank_bytes.len()
                    && !bytes.is_empty()
                    && tok.ranks.insert(bytes.clone(), id).is_none(),
                "invalid merge rank {id}"
            );
            tok.rank_bytes.push(bytes);
        }
        ensure!(
            (0..=255u8).all(|b| tok.ranks.contains_key(&[b][..])),
            "missing byte ranks"
        );
        for (id, entry) in cfg["added_tokens_decoder"]
            .as_object()
            .context("missing added tokens")?
        {
            let id = id.parse::<u32>()?;
            let text = entry["content"].as_str().context("invalid added token")?;
            ensure!(
                !text.is_empty() && id as usize >= tok.rank_bytes.len(),
                "bad added token"
            );
            tok.special_by_str.retain(|(s, n)| s != text && *n != id);
            tok.special_by_str.push((text.to_owned(), id));
            tok.added_token_ids.insert(id);
            tok.id_to_token.insert(id, text.to_owned());
            match text {
                "<|im_start|>" => tok.special.im_start = id,
                "<|im_end|>" => tok.special.im_end = id,
                "<|vision_start|>" => tok.special.vision_start = id,
                "<|vision_end|>" => tok.special.vision_end = id,
                "<|image_pad|>" => tok.special.image_pad = id,
                "<|endoftext|>" => tok.special.ple_eos = id,
                "<think>" => tok.special.think_start = id,
                "</think>" => tok.special.think_end = id,
                _ => {}
            }
        }
        tok.special_by_str
            .sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        tok.special_index = SpecialIndex::build(&tok.special_by_str);
        Ok(tok)
    }

    fn encode_ranked(&self, bytes: &[u8], out: &mut Vec<u32>, scratch: &mut RankScratch) {
        if let Some(&id)=self.ranks.get(bytes) {out.push(id);return;}
        let RankScratch { ends, prev, pairs: heap } = scratch;
        ends.clear();
        prev.clear();
        heap.clear();
        ends.extend(1..=bytes.len());
        prev.extend((0..bytes.len()).map(|i| i.wrapping_sub(1)));
        let insert=|i:usize,ends:&[usize],heap:&mut std::collections::BinaryHeap<_>|{
            if i<bytes.len() && ends[i]<bytes.len() {
                let j=ends[i];
                if let Some(&rank)=self.ranks.get(&bytes[i..ends[j]]) {
                    heap.push(std::cmp::Reverse((rank,i,j,ends[j])));
                }
            }
        };
        for i in 0..bytes.len(){insert(i,ends,heap);}
        while let Some(std::cmp::Reverse((_,i,j,end)))=heap.pop() {
            if ends[i]!=j || ends[j]!=end {continue;}
            ends[i]=end; ends[j]=usize::MAX;
            if end<bytes.len(){prev[end]=i;}
            insert(prev[i],ends,heap);
            insert(i,ends,heap);
        }
        let mut i=0;
        while i<bytes.len() {
            out.push(self.ranks[&bytes[i..ends[i]]]); i=ends[i];
        }
    }

    /// Encode text into Qwen4 token IDs (handling special tokens verbatim).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut scratch = RankScratch::default();
        let mut rest = text;
        while let Some((start, end, id)) = self.special_index.find(rest) {
            if start != 0 { self.encode_plain_chunk(&rest[..start], &mut out, &mut scratch); }
            out.push(id);
            rest = &rest[end..];
        }
        if !rest.is_empty() { self.encode_plain_chunk(rest, &mut out, &mut scratch); }
        out
    }

    fn encode_plain_chunk(&self, chunk: &str, out: &mut Vec<u32>, scratch: &mut RankScratch) {
        if !self.ranks.is_empty() {
            if self.split {
                for seg in split_qwen_pretokenize(chunk) {
                    self.encode_ranked(seg.as_bytes(), out, scratch);
                }
            } else {
                self.encode_ranked(chunk.as_bytes(), out, scratch);
            }
            return;
        }
        if self.split {
            for seg in split_qwen_pretokenize(chunk) {
                self.encode_bpe_segment(seg, out);
            }
        } else {
            self.encode_bpe_segment(chunk, out);
        }
    }

    fn encode_bpe_segment(&self, segment: &str, out: &mut Vec<u32>) {
        // Stable left-to-right tie breaking with lazy removal of stale neighbours.
        let mut pieces: Vec<_> = segment
            .bytes()
            .map(|b| self.byte_to_unicode[b as usize].to_string())
            .collect();
        let n = pieces.len();
        if n == 0 {
            return;
        }
        let mut next: Vec<_> = (1..=n).collect();
        let mut prev: Vec<_> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = std::collections::BinaryHeap::new();
        let rank = |a: usize, b: usize, p: &[String]| self.merges.get(&p[a])?.get(&p[b]).copied();
        for i in 1..n {
            if let Some(r) = rank(i - 1, i, &pieces) {
                heap.push(std::cmp::Reverse((r, i - 1, i)));
            }
        }
        while let Some(std::cmp::Reverse((r, i, j))) = heap.pop() {
            if next[i] != j || rank(i, j, &pieces) != Some(r) {
                continue;
            }
            let right = std::mem::take(&mut pieces[j]);
            pieces[i].push_str(&right);
            next[i] = next[j];
            next[j] = n;
            if next[i] < n {
                prev[next[i]] = i;
            }
            for a in [prev[i], i] {
                if a < n && next[a] < n {
                    if let Some(r) = rank(a, next[a], &pieces) {
                        heap.push(std::cmp::Reverse((r, a, next[a])));
                    }
                }
            }
        }
        for p in pieces.into_iter().filter(|p| !p.is_empty()) {
            if let Some(&id) = self.vocab.get(&p) {
                out.push(id);
            } else {
                for ch in p.chars() {
                    if let Some(&b) = self.unicode_to_byte.get(&ch) {
                        out.push(b as u32);
                    }
                }
            }
        }
    }

    /// Decode a single token ID into raw UTF-8 bytes (exact lossless byte representation).
    pub fn token_to_bytes(&self, token_id: u32) -> Vec<u8> {
        if let Some(bytes)=self.rank_bytes.get(token_id as usize){return bytes.clone();}
        if let Some(tok_str) = self.id_to_token.get(&token_id) {
            if self.added_token_ids.contains(&token_id)
                || (tok_str.starts_with("<|") && tok_str.ends_with("|>"))
            {
                return tok_str.as_bytes().to_vec();
            }
            let mut bytes = Vec::with_capacity(tok_str.len());
            let mut all_mapped = true;
            for ch in tok_str.chars() {
                if let Some(&b) = self.unicode_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    all_mapped = false;
                    break;
                }
            }
            if all_mapped {
                return bytes;
            }
            return tok_str.as_bytes().to_vec();
        }
        Vec::new()
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut raw = Vec::new();
        for &t in tokens {
            raw.extend_from_slice(&self.token_to_bytes(t));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    /// Reconstruct the exact bytes published by a streaming turn. A final
    /// incomplete code point was buffered and never handed to the consumer.
    pub fn published_prefix(&self, ids: &[u32]) -> String {
        let mut decoder = self.new_stream_decoder();
        let mut text = String::new();
        for &id in ids { text.push_str(&decoder.push_token(self, id)); }
        text
    }

    pub fn new_stream_decoder(&self) -> StreamDecoder {
        StreamDecoder::default()
    }

    /// Return the exact vocabulary strings (or single-byte strings in byte-fallback mode)
    /// for token-level FSM bitmask compilation.
    pub fn vocab_token_bytes(&self, vocab_size: usize) -> &[Vec<u8>] {
        let bytes=self.cached_vocab.get_or_init(||{
            let mut v:Vec<_>=(0..vocab_size).map(|id|self.token_to_bytes(id as u32)).collect();
            for (_,id) in &self.special_by_str {
                if let Some(piece)=v.get_mut(*id as usize){piece.clear();}
            }
            v
        });
        &bytes[..bytes.len().min(vocab_size)]
    }

    /// Return the cached first-byte inverted index for fast FSM bitmasking (built once at load).
    pub fn vocab_byte_index(&self, vocab_size: usize) -> &crate::grammar::VocabByteIndex {
        self.cached_vocab_index.get_or_init(|| {
            let vb = self.vocab_token_bytes(vocab_size);
            crate::grammar::VocabByteIndex::build(vb)
        })
    }

    /// Build deterministic token-ID sequence breakers for DRY repetition penalty:
    /// JSON structural punctuation (`"`, `,`, `:`, `{`, `}`, `\n`) and Japanese sentence pauses
    /// matched strictly by exact raw UTF-8 byte slices (zero regex, zero NLP, zero CJK literals).
    pub fn build_dry_seq_breaker_ids(&self, vocab_size: usize) -> Vec<u32> {
        const BREAKERS: &[&[u8]] = &[
            b"\"",
            b",",
            b":",
            b"{",
            b"}",
            b"\n",
            &[0xE3, 0x80, 0x82], // Ideographic full stop
            &[0xE3, 0x80, 0x81], // Ideographic comma
            &[0xEF, 0xBC, 0x81], // Fullwidth exclamation mark
            &[0xEF, 0xBC, 0x9F], // Fullwidth question mark
        ];
        let vb = self.vocab_token_bytes(vocab_size);
        let mut out = Vec::new();
        for (id, piece) in vb.iter().enumerate() {
            if !piece.is_empty() && BREAKERS.iter().any(|b| *b == piece.as_slice()) {
                out.push(id as u32);
            }
        }
        out
    }

    /// Build packed 1-bit-per-token foreign-script bitmap for Adaptive-LATB suppression.
    /// Flags tokens containing non-Japanese scripts (Cyrillic, Arabic, Devanagari, Thai, Hangul)
    /// or pure multi-letter ASCII Latin words strictly via numeric Unicode scalar bounds
    /// (zero regex, zero wordlists, zero CJK literals).
    pub fn build_foreign_script_bitmap(&self, vocab_size: usize) -> Vec<u64> {
        let vb = self.vocab_token_bytes(vocab_size);
        let mut bits = vec![0u64; vocab_size.div_ceil(64)];
        for (id, piece) in vb.iter().enumerate() {
            if piece.is_empty() {
                continue;
            }
            let Ok(text) = std::str::from_utf8(piece) else {
                continue;
            };
            let mut has_foreign_script = false;
            let mut ascii_letters = 0usize;
            let mut non_ascii_or_digit = false;
            for ch in text.chars() {
                let cp = ch as u32;
                let foreign_block = (0x0400..=0x052F).contains(&cp) // Cyrillic
                    || (0x0600..=0x06FF).contains(&cp)              // Arabic
                    || (0x0900..=0x097F).contains(&cp)              // Devanagari
                    || (0x0E00..=0x0E7F).contains(&cp)              // Thai
                    || (0xAC00..=0xD7AF).contains(&cp)              // Hangul syllables
                    || (0x1100..=0x11FF).contains(&cp);             // Hangul Jamo
                if foreign_block {
                    has_foreign_script = true;
                    break;
                }
                if ch.is_ascii_alphabetic() {
                    ascii_letters += 1;
                } else if !ch.is_ascii_whitespace() {
                    non_ascii_or_digit = true;
                }
            }
            let pure_latin_word = ascii_letters >= 2 && !non_ascii_or_digit;
            if has_foreign_script || pure_latin_word {
                bits[id >> 6] |= 1u64 << (id & 63);
            }
        }
        bits
    }
}

/// Incremental streaming UTF-8 decoder: buffers incomplete multibyte CJK / Japanese / emoji
/// sequences across token boundaries so callers NEVER see spurious U+FFFD replacement chars!
#[derive(Clone, Debug, Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push_token(&mut self, tok: &Qwen4Tokenizer, token_id: u32) -> String {
        self.pending.extend_from_slice(&tok.token_to_bytes(token_id));
        self.drain_valid_utf8()
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        self.drain_valid_utf8()
    }

    fn drain_valid_utf8(&mut self) -> String {
        let mut out=String::new();
        let mut rest=&self.pending[..];
        loop {
            match std::str::from_utf8(rest) {
                Ok(s)=> {out.push_str(s);rest=&[];break;}
                Err(err)=> {
                    let (valid,tail)=rest.split_at(err.valid_up_to());
                    out.push_str(std::str::from_utf8(valid).unwrap());
                    rest=tail;
                    let Some(n)=err.error_len() else {break};
                    rest=&rest[n..];
                }
            }
        }
        self.pending.drain(..self.pending.len()-rest.len());
        out
    }

    pub fn flush(&mut self) -> String {
        // A cancelled turn can end mid-codepoint. Never emit half a character.
        self.pending.clear();
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[derive(serde::Deserialize)]
    struct TokenizerFixtures {
        streaming_mixed_text: String,
        ranked_mixed_text: String,
    }

    fn tokenizer_fixture() -> &'static TokenizerFixtures {
        static FX: std::sync::OnceLock<TokenizerFixtures> = std::sync::OnceLock::new();
        FX.get_or_init(|| {
            serde_json::from_str(include_str!("../tests/fixtures/tokenizer.json"))
                .expect("parse tokenizer fixture")
        })
    }

    #[test]
    fn special_index_matches_leftmost_longest_at_utf8_seams() {
        let sample = &tokenizer_fixture().ranked_mixed_text;
        let pieces = vec![("<<".into(),1), ("<<x>".into(),2), ("x>".into(),3),
            (sample.clone(), 9), ("<<x>".into(),4), ("<".into(),5)];
        let index = SpecialIndex::build(&pieces);
        for value in [format!("1{sample}<<x>"), format!("{sample}<<x>1{sample}"), "2<<<x>".to_owned()] {
            for (start, _) in value.char_indices() {
                let text = &value[start..];
                let expected = pieces.iter().filter_map(|(p, id)| {
                    text.find(p).map(|i| (i, i + p.len(), *id))
                }).min_by_key(|&(a,b,_)| (a, std::cmp::Reverse(b)));
                assert_eq!(index.find(text), expected);
            }
        }
    }

    fn test_byte_vocab_tokenizer() -> Qwen4Tokenizer {
        let (b2u, _) = build_byte_to_unicode();
        let mut vocab = serde_json::Map::new();
        for b in 0..=255u8 {
            vocab.insert(b2u[b as usize].to_string(), json!(b as u64));
        }
        let tj = json!({
            "model": { "vocab": vocab, "merges": [] },
            "added_tokens": [
                { "id": DEFAULT_IM_START, "content": "<|im_start|>", "special": true },
                { "id": DEFAULT_IM_END, "content": "<|im_end|>", "special": true },
                { "id": TOKEN_VISION_START, "content": "<|vision_start|>", "special": true },
                { "id": TOKEN_VISION_END, "content": "<|vision_end|>", "special": true },
                { "id": TOKEN_IMAGE_PAD, "content": "<|image_pad|>", "special": true },
                { "id": TOKEN_PLE_EOS, "content": "<|endoftext|>", "special": true },
                { "id": TOKEN_THINK_START, "content": "<think>", "special": true },
                { "id": TOKEN_THINK_END, "content": "</think>", "special": true }
            ]
        });
        Qwen4Tokenizer::from_tokenizer_json_value(&tj).unwrap()
    }

    #[test]
    fn streaming_utf8_decoder_never_splits_cjk_or_japanese() {
        let tok = test_byte_vocab_tokenizer();
        let mut partial = tok.new_stream_decoder();
        assert_eq!(partial.push_bytes(&[0xff,b'a',0xe4]),"a");
        assert_eq!(partial.flush(),"");
        let text = tokenizer_fixture().streaming_mixed_text.as_str();
        let ids = tok.encode(text);
        assert_eq!(*ids.last().unwrap(), tok.special.im_end);

        let mut dec = tok.new_stream_decoder();
        let mut rebuilt = String::new();
        for id in ids {
            let piece = dec.push_token(&tok, id);
            assert!(!piece.contains(char::REPLACEMENT_CHARACTER), "got broken UTF-8 piece: {piece:?}");
            rebuilt.push_str(&piece);
        }
        rebuilt.push_str(&dec.flush());
        assert_eq!(rebuilt, text);
    }

    #[test]
    fn published_prefix_does_not_invent_a_partial_scalar() {
        let tokenizer = test_byte_vocab_tokenizer();
        let bytes = [65, 0xf0, 0x9f, 0x98, 0x80];
        for end in 1..bytes.len() {
            assert_eq!(tokenizer.published_prefix(&bytes[..end]), "A");
        }
        assert_eq!(tokenizer.published_prefix(&bytes), tokenizer.decode(&bytes));
        assert_eq!(tokenizer.published_prefix(&[65, 0xff, 66]), "AB");
    }

    #[test]
    fn ranked_bytes_pretokenize_and_cjk_roundtrip() {
        use base64::Engine;
        let mut rows=String::new();
        for (id,raw) in (0..=255u8).map(|b|vec![b]).chain([b"ab".to_vec(),b"12".to_vec()]).enumerate() {
            rows.push_str(&format!("{} {id}\n",base64::engine::general_purpose::STANDARD.encode(raw)));
        }
        let cfg=json!({"added_tokens_decoder":{}});
        let t=Qwen4Tokenizer::load(&json!({"tokenizer_files":{"tiktoken.model":rows,"tokenizer_config.json":cfg.to_string()}})).unwrap();
        assert_eq!(t.encode("ab12"),[256,49,50]);
        let text=tokenizer_fixture().ranked_mixed_text.as_str();
        assert_eq!(t.decode(&t.encode(text)),text);
    }

    #[test]
    fn parses_embedded_tokenizer_json_with_bpe_merges() {
        let tj = json!({
            "model": {
                "vocab": { "a": 1, "b": 2, "ab": 3, "c": 4 },
                "merges": ["a b"]
            },
            "added_tokens": [
                { "id": 248045, "content": "<|im_start|>", "special": true },
                { "id": 248046, "content": "<|im_end|>", "special": true },
                { "id": 248053, "content": "<|vision_start|>", "special": true },
                { "id": 248054, "content": "<|vision_end|>", "special": true },
                { "id": 248056, "content": "<|image_pad|>", "special": true },
                { "id": 248044, "content": "<|endoftext|>", "special": true }
            ]
        });
        let cfg = json!({
            "tokenizer_files": {
                "tokenizer.json": serde_json::to_string(&tj).unwrap()
            }
        });
        let tok = Qwen4Tokenizer::from_w4m_config(&cfg).unwrap();
        assert_eq!(tok.encode("<|im_start|>abc<|im_end|>"), vec![248045, 3, 4, 248046]);
        assert_eq!(tok.decode(&[3, 4]), "ab c".replace(' ', ""));
        assert_eq!(tok.special.image_pad, TOKEN_IMAGE_PAD);
        assert_eq!(tok.special.ple_eos, TOKEN_PLE_EOS);
    }

    #[test]
    fn encodes_qwen4_think_and_im_end_as_atomic_special_tokens() {
        let tok = test_byte_vocab_tokenizer();
        let prompt = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>assistant\n<think></think>";
        let ids = tok.encode(prompt);
        assert!(ids.contains(&TOKEN_THINK_START));
        assert!(ids.contains(&TOKEN_THINK_END));
        assert!(ids.contains(&DEFAULT_IM_END));
        assert_eq!(ids[ids.len() - 2], TOKEN_THINK_START);
        assert_eq!(ids[ids.len() - 1], TOKEN_THINK_END);
        assert_eq!(tok.encode("<|endoftext|>"), vec![TOKEN_PLE_EOS]);
    }

    #[test]
    fn standalone_tokenizer_json_registers_non_special_added_tokens_and_qwen_split() {
        let g_space = build_byte_to_unicode().0[b' ' as usize].to_string();
        let g2 = format!("{g_space}{g_space}");
        let g3 = format!("{g_space}{g_space}{g_space}");
        let g_hello = format!("{g_space}hello");
        let g_world = format!("{g_space}world");
        let tj = json!({
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    { "type": "Split", "behavior": "Isolated", "invert": false },
                    { "type": "ByteLevel", "add_prefix_space": false, "use_regex": false }
                ]
            },
            "model": {
                "vocab": {
                    "h": 1, "e": 2, "l": 3, "o": 4, "w": 5, "r": 6, "d": 7,
                    "he": 10, "ll": 11, "hell": 12, "hello": 13,
                    "wo": 14, "rl": 15, "worl": 16, "world": 17,
                    &g_space: 20,
                    &g2: 21,
                    &g3: 22,
                    &g_hello: 23,
                    &g_world: 24,
                    "a": 30, "s": 31, "<": 32, ">": 33
                },
                "merges": [
                    "h e", "l l", "he ll", "hell o",
                    "w o", "r l", "wo rl", "worl d",
                    format!("{g_space} {g_space}"),
                    format!("{g2} {g_space}"),
                    format!("{g_space} hello"),
                    format!("{g_space} world")
                ]
            },
            "added_tokens": [
                { "id": 151644, "content": "<|im_start|>", "special": true },
                { "id": 151704, "content": "<asr_text>", "special": false }
            ]
        });
        let tok = Qwen4Tokenizer::from_tokenizer_json_value(&tj).expect("parse standalone tokenizer.json");
        assert_eq!(tok.encode("<asr_text>"), vec![151704]);
        assert_eq!(tok.decode(&[151704]), "<asr_text>");
        assert_eq!(
            tok.encode("<|im_start|>   hello   world<asr_text>"),
            vec![151644, 21, 23, 21, 24, 151704]
        );
    }

    #[test]
    #[ignore = "requires staged qwen3-asr and livekit-turn tokenizer.json files"]
    fn test_real_staged_tokenizers_exact_asr_text_and_livekit_split() {
        let models_root = std::env::var_os("WIFE_BODY_MODELS_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
            });
        let q3_tok = Qwen4Tokenizer::from_tokenizer_json_file(
            models_root.join(r"asr\qwen3-asr-0.6b-onnx\tokenizer.json"),
        )
        .expect("load qwen3-asr tokenizer.json");
        assert_eq!(q3_tok.encode("<asr_text>"), vec![151704]);
        assert_eq!(q3_tok.decode(&[151704]), "<asr_text>");

        let lk_tok = Qwen4Tokenizer::from_tokenizer_json_file(
            models_root.join(r"asr\livekit-turn\tokenizer.json"),
        )
        .expect("load livekit-turn tokenizer.json");
        let ids = lk_tok.encode("<|im_start|>user\n   hello   world");
        assert_eq!(
            &ids[ids.len() - 4..],
            &[256, 23811, 256, 1879],
            "unexpected livekit pre-tokenized tail IDs: {ids:?}"
        );
    }

    #[test]
    fn dry_seq_breakers_and_foreign_script_bitmap_are_deterministic() {
        let tok = test_byte_vocab_tokenizer();
        let breakers = tok.build_dry_seq_breaker_ids(256);
        assert!(breakers.contains(&(b'"' as u32)));
        assert!(breakers.contains(&(b',' as u32)));
        assert!(breakers.contains(&(b':' as u32)));
        assert!(breakers.contains(&(b'{' as u32)));
        assert!(breakers.contains(&(b'}' as u32)));
        assert!(breakers.contains(&(b'\n' as u32)));

        let tj = json!({
            "model": {
                "vocab": {
                    "\"": 0,
                    "hello": 1,
                    "16GB": 2,
                    "a": 3
                },
                "merges": []
            },
            "added_tokens": []
        });
        let cfg = json!({ "tokenizer_files": { "tokenizer.json": serde_json::to_string(&tj).unwrap() } });
        let custom = Qwen4Tokenizer::from_w4m_config(&cfg).unwrap();
        let bits = custom.build_foreign_script_bitmap(8);
        assert_eq!((bits[0] >> 0) & 1, 0, "quote must not be flagged foreign");
        assert_eq!((bits[0] >> 1) & 1, 1, "pure multi-letter Latin word must be flagged foreign");
        assert_eq!((bits[0] >> 2) & 1, 0, "alphanumeric unit token 16GB must not be flagged");
        assert_eq!((bits[0] >> 3) & 1, 0, "single ASCII char must not be flagged");
    }
}

/// SentencePiece word boundary marker.
pub const SPM_SPACE: char = char::from_u32(0x2581).unwrap();
