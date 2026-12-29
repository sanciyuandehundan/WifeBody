//! JSON Schema validator + native Rust token-level deterministic FSM (`JsonSchemaFsm`)
//! with `< 50 ns` `FsmCheckpoint` snapshots for MTP rollback and **Forced-Token Fast-Forward**
//! (`collect_forced_tokens` -> batch `M = K + 1` forward pass for 2.0-2.5x structured speedup).

use serde_json::Value;

// ===========================================================================
// 1. Existing full JSON Schema validator (kept intact for workspace callers)
// ===========================================================================

const UNSUPPORTED_SCHEMA_KEYWORDS: &[&str] = &[
    "not",
    "if",
    "then",
    "else",
    "allOf",
    "patternProperties",
];

fn check_schema_supported(schema: &Value) -> anyhow::Result<()> {
    let Some(obj) = schema.as_object() else {
        anyhow::bail!("expected JSON object schema node");
    };
    if obj.contains_key("pattern") {
        anyhow::bail!("use a typed x-wire-format");
    }
    if obj.contains_key("nullable") {
        anyhow::bail!("unsupported JSON Schema keyword 'nullable' in JsonSchemaFsm");
    }
    if obj.contains_key("oneOf") {
        anyhow::bail!("unsupported JSON Schema keyword 'oneOf' in JsonSchemaFsm");
    }
    if obj.get("type").is_some_and(Value::is_array) {
        anyhow::bail!("unsupported JSON Schema array 'type' in JsonSchemaFsm");
    }
    for &kw in UNSUPPORTED_SCHEMA_KEYWORDS {
        if obj.contains_key(kw) {
            anyhow::bail!("unsupported JSON Schema keyword '{kw}' in JsonSchemaFsm");
        }
    }
    Ok(())
}

fn validate_partial_value(v: &Value, schema: &Value, strict_required: bool) -> bool {
    if check_schema_supported(schema).is_err() {
        return false;
    }
    if let Some(c) = schema.get("const") {
        if v != c {
            return false;
        }
    }
    if let Some(en) = schema.get("enum").and_then(|x| x.as_array()) {
        if !en.contains(v) {
            return false;
        }
    }
    if let Some(any_of) = schema.get("anyOf").and_then(|x| x.as_array()) {
        if !any_of
            .iter()
            .any(|sub| validate_partial_value(v, sub, strict_required))
        {
            return false;
        }
    }
    match schema.get("type").and_then(|x| x.as_str()) {
        Some("object") => {
            let Some(obj) = v.as_object() else { return false };
            let props = schema.get("properties").and_then(|x| x.as_object());
            match schema.get("additionalProperties") {
                Some(Value::Bool(false)) => {
                    for k in obj.keys() {
                        if !props.is_some_and(|p| p.contains_key(k)) {
                            return false;
                        }
                    }
                }
                Some(add_schema @ Value::Object(_)) => {
                    for (k, val) in obj {
                        if !props.is_some_and(|p| p.contains_key(k))
                            && !validate_partial_value(val, add_schema, strict_required)
                        {
                            return false;
                        }
                    }
                }
                _ => {}
            }
            if let Some(max_p) = schema.get("maxProperties").and_then(|x| x.as_u64()) {
                if (obj.len() as u64) > max_p {
                    return false;
                }
            }
            if strict_required {
                if let Some(min_p) = schema.get("minProperties").and_then(|x| x.as_u64()) {
                    if (obj.len() as u64) < min_p {
                        return false;
                    }
                }
                if let Some(req) = schema.get("required").and_then(|x| x.as_array()) {
                    for r in req {
                        if let Some(ks) = r.as_str() {
                            if !obj.contains_key(ks) {
                                return false;
                            }
                        }
                    }
                }
            }
            if let Some(props) = props {
                for (k, val) in obj {
                    if let Some(sub) = props.get(k) {
                        if !validate_partial_value(val, sub, strict_required) {
                            return false;
                        }
                    }
                }
            }
            true
        }
        Some("array") => {
            let Some(arr) = v.as_array() else { return false };
            if strict_required {
                if let Some(min_i) = schema.get("minItems").and_then(|x| x.as_u64()) {
                    if (arr.len() as u64) < min_i {
                        return false;
                    }
                }
            }
            if let Some(max_i) = schema.get("maxItems").and_then(|x| x.as_u64()) {
                if (arr.len() as u64) > max_i {
                    return false;
                }
            }
            if let Some(item_schema) = schema.get("items") {
                for it in arr {
                    if !validate_partial_value(it, item_schema, strict_required) {
                        return false;
                    }
                }
            }
            true
        }
        Some("string") => {
            let Some(s) = v.as_str() else { return false };
            match schema.get("x-no-ascii-alpha") {
                Some(Value::Bool(true)) if s.bytes().any(|b| b.is_ascii_alphabetic()) => {
                    return false;
                }
                Some(Value::Bool(_)) | None => {}
                Some(_) => return false,
            }
            let chars = s.chars().count() as u64;
            if let Some(max_l) = schema.get("maxLength").and_then(|x| x.as_u64()) {
                if chars > max_l {
                    return false;
                }
            }
            if strict_required {
                if let Some(min_l) = schema.get("minLength").and_then(|x| x.as_u64()) {
                    if chars < min_l {
                        return false;
                    }
                }
                if let Some(kind) = schema.get("x-wire-format") {
                    let Some(format) = kind.as_str().and_then(WireFormat::parse) else {
                        return false;
                    };
                    if !format.is_accepting(s.as_bytes()) {
                        return false;
                    }
                }
            }
            true
        }
        Some("null") => v.is_null(),
        Some("boolean") => v.is_boolean(),
        Some("integer") => {
            let Some(n) = v.as_i64() else { return false };
            if let Some(min) = schema
                .get("minimum")
                .and_then(|x| x.as_i64().or_else(|| x.as_f64().map(|f| f.ceil() as i64)))
            {
                if n < min {
                    return false;
                }
            }
            if let Some(max) = schema
                .get("maximum")
                .and_then(|x| x.as_i64().or_else(|| x.as_f64().map(|f| f.floor() as i64)))
            {
                if n > max {
                    return false;
                }
            }
            true
        }
        Some("number") => {
            let Some(n) = v.as_f64() else { return false };
            if let Some(min) = schema.get("minimum").and_then(|x| x.as_f64()) {
                if n < min {
                    return false;
                }
            }
            if let Some(max) = schema.get("maximum").and_then(|x| x.as_f64()) {
                if n > max {
                    return false;
                }
            }
            true
        }
        _ => true,
    }
}

pub fn validate_against_schema(v: &Value, schema: &Value) -> bool {
    validate_partial_value(v, schema, true)
}

// ===========================================================================
// 2. Deterministic Token-Level JSON Schema FSM + Forced-Token Fast-Forward
// ===========================================================================

/// Finite wire types shared by schema validation and incremental decoding.
#[derive(Clone, Copy, Debug)]
enum WireFormat {
    EventId,
    ProfileId,
    PlanId,
    VideoId,
    Minute,
    Expression,
    LowerAscii,
}

impl WireFormat {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "event-id" => Self::EventId,
            "profile-id" => Self::ProfileId,
            "plan-id" => Self::PlanId,
            "video-id" => Self::VideoId,
            "local-minute" => Self::Minute,
            "arithmetic" => Self::Expression,
            "lower-ascii" => Self::LowerAscii,
            _ => return None,
        })
    }

    fn is_valid_prefix(self, bytes: &[u8]) -> bool {
        let id_prefix = |prefix: u8| {
            bytes.is_empty() || (bytes[0] == prefix && bytes[1..].iter().all(u8::is_ascii_digit))
        };
        match self {
            Self::EventId => id_prefix(b'E'),
            Self::ProfileId => id_prefix(b'P'),
            Self::PlanId => id_prefix(b'T'),
            Self::VideoId => bytes.len() <= 12 && bytes.iter().enumerate().all(|(i, b)| {
                if i < 2 { *b == b"BV"[i] } else { b.is_ascii_alphanumeric() }
            }),
            Self::Expression => bytes.iter().all(|b| b.is_ascii_digit() || b" +*/():%.wnoimhsdCNY-".contains(b)),
            Self::LowerAscii => bytes.iter().all(u8::is_ascii_lowercase),
            Self::Minute => Self::minute_prefix(bytes),
        }
    }

    fn minute_prefix(bytes: &[u8]) -> bool {
        if bytes.len() > 16 || !bytes.iter().enumerate().all(|(i, &b)| match i {
            4 | 7 => b == b'-',
            10 => b == b'T',
            13 => b == b':',
            _ => b.is_ascii_digit(),
        }) {
            return false;
        }
        let year = bytes.iter().take(4).fold(0u32, |n, d| n * 10 + u32::from(d - b'0'));
        if bytes.len() >= 4 && year == 0 {
            return false;
        }
        let mut days = 31;
        if bytes.len() >= 7 {
            let month = (bytes[5] - b'0') * 10 + bytes[6] - b'0';
            days = match month {
                2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
                2 => 28,
                4 | 6 | 9 | 11 => 30,
                _ => 31,
            };
        }
        for (start, min, max) in [(5, 1, 12), (8, 1, days), (11, 0, 23), (14, 0, 59)] {
            if let Some(&a) = bytes.get(start) {
                let tens = (a - b'0') * 10;
                if tens > max { return false; }
                if let Some(&b) = bytes.get(start + 1) {
                    if !(min..=max).contains(&(tens + (b - b'0'))) { return false; }
                }
            }
        }
        true
    }

    fn is_accepting(self, bytes: &[u8]) -> bool {
        let length_ok = match self {
            Self::EventId | Self::ProfileId | Self::PlanId => bytes.len() >= 2,
            Self::VideoId => bytes.len() == 12,
            Self::Minute => bytes.len() == 16,
            _ => !bytes.is_empty(),
        };
        length_ok && self.is_valid_prefix(bytes)
    }
}
#[derive(Clone, Debug)]
struct ObjectField {
    key: String,
    schema_id: usize,
    required: bool,
}

#[derive(Clone, Debug)]
struct TrieNode {
    children: Vec<(u8, usize)>,
    accept: bool,
}

#[derive(Clone, Debug)]
enum CompiledNode {
    Literal(Vec<u8>),
    LiteralTrie {
        nodes: Vec<TrieNode>,
    },
    AnyOf(Vec<usize>),
    Boolean,
    Integer {
        min: Option<i64>,
        max: Option<i64>,
    },
    Number {
        min: Option<f64>,
        max: Option<f64>,
    },
    String {
        min_len: usize,
        max_len: usize,
        pattern: Option<WireFormat>,
        no_ascii_alpha: bool,
    },
    Array {
        item_schema_id: usize,
        min_items: usize,
        max_items: usize,
    },
    Object {
        fields: Vec<ObjectField>, // ordered per `required` / `x-key-order`
        min_props: usize,
        max_props: Option<usize>,
        /// Fields may appear once each in any order (`"x-unordered": true`). `Frame::Object::next_idx`
        /// is reused as a "seen fields" bitmask, so field count must not exceed 63.
        unordered: bool,
        /// `req_suffix[i]` = number of required fields in `fields[i..]`.
        req_suffix: Vec<usize>,
    },
}

#[derive(Clone, Debug)]
enum Frame {
    /// Expect exact remaining literal bytes.
    Literal { bytes: Vec<u8>, pos: usize },
    /// Optional single ASCII space (`' '`) after `:` or `,`, accepting formatted JSON
    /// (`": "`, `", "`) alongside compact JSON (`":"`, `","`) without unbounded whitespace loops.
    OptSpace,
    /// Merged prefix trie for `enum` literals (prevents exponential branch blowup).
    Trie { node_id: usize, trie_pos: usize },
    /// Inside JSON string body (after opening `"`).
    StringBody {
        node_id: usize,
        // Only wire formats retain their prefix. Free text retains at most
        // one unfinished UTF-8 scalar and a count of decoded characters.
        buf: Vec<u8>,
        chars: usize,
        escape: bool,
    },
    /// Inside JSON integer literal.
    IntegerBody {
        min: Option<i64>,
        max: Option<i64>,
        buf: Vec<u8>,
    },
    /// Inside JSON number literal.
    NumberBody {
        min: Option<f64>,
        max: Option<f64>,
        buf: Vec<u8>,
        has_dot: bool,
    },
    /// JSON boolean choice (`true` / `false`).
    BoolStart,
    /// Object emitting fields sequentially (required first, optional toggleable).
    Object {
        node_id: usize,
        next_idx: usize,
        emitted_count: usize,
        phase: ObjPhase,
    },
    /// Array emitting elements up to `max_items`.
    Array {
        item_schema_id: usize,
        min_items: usize,
        max_items: usize,
        count: usize,
        phase: ArrPhase,
    },
    /// Waiting to emit the value of `node_id`.
    Value { node_id: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjPhase {
    OpenBrace,
    BeforeField,
    OptionalChoice,
    AfterValue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArrPhase {
    OpenBracket,
    AfterOpen,
    AfterItem,
}

/// Lightweight `< 50 ns` checkpoint snapshot for lossless MTP Draft rollback.
#[derive(Clone, Debug)]
pub struct FsmCheckpoint {
    branches: Vec<Vec<Frame>>,
    cached_state: CachedFsmState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CachedFsmState {
    Root,
    PostInitialForced([u8; 32]),
    Custom,
}

const SCHEMA_CACHE_MAX_ENTRIES: usize = 256;
const VOCAB_SCHEMA_CACHE_MAX_ENTRIES: usize = 256;
const MAX_CACHED_FORCED_PREFIX: usize = 64;

#[derive(Debug)]
struct CompiledSchemaEntry {
    canonical: std::sync::Arc<[u8]>,
    nodes: std::sync::Arc<[CompiledNode]>,
    init_branches: std::sync::Arc<[Vec<Frame>]>,
    init_leads: [bool; 256],
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct VocabSchemaKey {
    canonical: std::sync::Arc<[u8]>,
    vocab_digest: [u8; 32],
}

#[derive(Debug)]
struct CompiledVocabSchemaEntry {
    forced_prefix: Vec<u32>,
    post_forced_branches: Vec<Vec<Frame>>,
    post_forced_leads: [bool; 256],
    root_mask_no_eos: std::sync::OnceLock<std::sync::Arc<[u64]>>,
    post_forced_mask_no_eos: std::sync::OnceLock<std::sync::Arc<[u64]>>,
}

struct BoundedMap<K, V> {
    map: std::collections::HashMap<K, V>,
    order: std::collections::VecDeque<K>,
}

impl<K, V> BoundedMap<K, V> {
    fn new() -> Self {
        Self {
            map: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
        }
    }
}

impl<K: Eq + std::hash::Hash + Clone, V: Clone> BoundedMap<K, V> {
    fn get(&self, key: &K) -> Option<V> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: K, value: V, max_entries: usize) -> V {
        if let Some(existing) = self.map.get(&key) {
            return existing.clone();
        }
        while self.map.len() >= max_entries {
            if let Some(oldest) = self.order.pop_front() {
                self.map.remove(&oldest);
            } else {
                break;
            }
        }
        self.order.push_back(key.clone());
        self.map.insert(key, value.clone());
        value
    }

    fn len(&self) -> usize {
        self.map.len()
    }
}

fn schema_cache() -> &'static parking_lot::RwLock<BoundedMap<std::sync::Arc<[u8]>, std::sync::Arc<CompiledSchemaEntry>>> {
    static CACHE: std::sync::OnceLock<
        parking_lot::RwLock<BoundedMap<std::sync::Arc<[u8]>, std::sync::Arc<CompiledSchemaEntry>>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(|| parking_lot::RwLock::new(BoundedMap::new()))
}

fn vocab_schema_cache() -> &'static parking_lot::RwLock<BoundedMap<VocabSchemaKey, std::sync::Arc<CompiledVocabSchemaEntry>>> {
    static CACHE: std::sync::OnceLock<
        parking_lot::RwLock<BoundedMap<VocabSchemaKey, std::sync::Arc<CompiledVocabSchemaEntry>>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(|| parking_lot::RwLock::new(BoundedMap::new()))
}

/// Returns `(compiled_schema_entries, compiled_vocab_schema_entries)` currently held in the
/// global thread-safe compiled schema caches.
pub fn compiled_schema_cache_stats() -> (usize, usize) {
    (schema_cache().read().len(), vocab_schema_cache().read().len())
}

/// Precomputed first-byte inverted index over the vocabulary so FSM bitmask generation
/// and Forced-Token Fast-Forward only inspect tokens whose first byte is currently legal
/// (typically 50x-200x faster than scanning all 248,320 tokens every step!).
#[derive(Clone, Debug)]
pub struct VocabByteIndex {
    pub vocab_size: usize,
    vocab_digest: [u8; 32],
    buckets: Vec<Vec<u32>>, // length 256; each bucket sorted ascending by token ID
    /// Precomputed mask of tokens guaranteed legal inside an unconstrained UTF-8 JSON string body
    /// (all bytes >= 0x20, no `"` or `\`, valid UTF-8) when `room >= max_plain_chars`.
    plain_string_mask: Vec<u64>,
    multiple_plain: bool,
    /// Tokens with first byte >= 0x20 that are NOT in `plain_string_mask` (contain `"`, `\`,
    /// control bytes, or incomplete/invalid UTF-8) and must be checked individually.
    special_string_tokens: Vec<u32>,
    /// Maximum Unicode scalar count across all tokens in `plain_string_mask`.
    max_plain_chars: usize,
}

/// Cap for precomputed `plain_string_mask` tokens so rare long delimiter/whitespace tokens
/// (64-128 chars in Qwen 248K vocab) don't disable the O(1) fast-path for short string fields.
const PLAIN_FAST_MAX_CHARS: usize = 16;

impl VocabByteIndex {
    pub fn build(vocab_bytes: &[Vec<u8>]) -> Self {
        let vlen = vocab_bytes.len();
        let mut hasher = blake3::Hasher::new();
        hasher.update(&(vlen as u64).to_le_bytes());
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); 256];
        let mut plain_string_mask = vec![0u64; (vlen + 63) / 64];
        let mut special_string_tokens = Vec::new();
        let mut max_plain_chars = 0usize;
        for (id, tb) in vocab_bytes.iter().enumerate() {
            hasher.update(&(tb.len() as u32).to_le_bytes());
            hasher.update(tb);
            if let Some(&b0) = tb.first() {
                buckets[b0 as usize].push(id as u32);
                if b0 >= 0x20 {
                    let is_plain = tb.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\');
                    if is_plain {
                        if let Ok(s) = std::str::from_utf8(tb) {
                            let chars = s.chars().count();
                            if chars <= PLAIN_FAST_MAX_CHARS {
                                if chars > max_plain_chars {
                                    max_plain_chars = chars;
                                }
                                plain_string_mask[id >> 6] |= 1u64 << (id & 63);
                                continue;
                            }
                        }
                    }
                    special_string_tokens.push(id as u32);
                }
            }
        }
        Self {
            vocab_size: vlen,
            vocab_digest: *hasher.finalize().as_bytes(),
            buckets,
            multiple_plain: plain_string_mask.iter().map(|v| v.count_ones()).sum::<u32>() > 1,
            plain_string_mask,
            special_string_tokens,
            max_plain_chars,
        }
    }

    /// Deterministic BLAKE3 digest uniquely identifying the exact vocabulary token bytes.
    #[inline]
    pub fn vocab_digest(&self) -> [u8; 32] {
        self.vocab_digest
    }

    #[inline]
    pub fn bucket(&self, first_byte: u8) -> &[u32] {
        &self.buckets[first_byte as usize]
    }

    /// O(1) check whether `token_id` is an unconstrained plain JSON string token
    /// (complete valid UTF-8, no `"`, `\`, or control chars `< 0x20`).
    #[inline]
    pub fn is_plain_string_token(&self, token_id: u32) -> bool {
        let id = token_id as usize;
        if id >= self.vocab_size {
            return false;
        }
        ((self.plain_string_mask[id >> 6] >> (id & 63)) & 1) != 0
    }

    /// Borrow the precomputed bitmask of all unconstrained plain JSON string tokens.
    #[inline]
    pub fn plain_string_mask(&self) -> &[u64] {
        &self.plain_string_mask
    }
}

/// Deterministic JSON Schema FSM compiler & token-level stepper with Forced-Token Fast-Forward.
#[derive(Clone, Debug)]
pub struct JsonSchemaFsm {
    nodes: std::sync::Arc<[CompiledNode]>,
    branches: Vec<Vec<Frame>>,
    legal_leads: std::sync::OnceLock<[bool; 256]>,
    schema_entry: Option<std::sync::Arc<CompiledSchemaEntry>>,
    cached_state: CachedFsmState,
}

impl JsonSchemaFsm {
    /// Compile directly from scratch without reading or writing the global compiled schema cache.
    pub fn try_compile_uncached(schema: &Value) -> anyhow::Result<Self> {
        let mut nodes = Vec::new();
        let root_id = Self::compile_node(schema, &mut nodes)?;
        let init_branches = Self::expand_value(root_id, Vec::new(), &nodes);
        Ok(Self {
            nodes: nodes.into(),
            branches: init_branches,
            legal_leads: Default::default(),
            schema_entry: None,
            cached_state: CachedFsmState::Custom,
        })
    }

    /// Compile using the immutable thread-safe compiled schema cache keyed by exact canonical
    /// schema JSON content.
    pub fn try_compile(schema: &Value) -> anyhow::Result<Self> {
        let canonical_vec = serde_json::to_vec(schema)
            .map_err(|e| anyhow::anyhow!("failed to serialize JSON schema canonically: {e}"))?;
        let canonical: std::sync::Arc<[u8]> = canonical_vec.into();
        let cached_hit = schema_cache().read().get(&canonical);
        let entry = if let Some(hit) = cached_hit {
            hit
        } else {
            let compiled = Self::try_compile_uncached(schema)?;
            let init_leads = *compiled.lead_bytes();
            let entry = std::sync::Arc::new(CompiledSchemaEntry {
                canonical: std::sync::Arc::clone(&canonical),
                nodes: compiled.nodes,
                init_branches: compiled.branches.into(),
                init_leads,
            });
            schema_cache()
                .write()
                .insert(canonical, entry, SCHEMA_CACHE_MAX_ENTRIES)
        };
        Ok(Self {
            nodes: std::sync::Arc::clone(&entry.nodes),
            branches: entry.init_branches.to_vec(),
            legal_leads: std::sync::OnceLock::from(entry.init_leads),
            schema_entry: Some(entry),
            cached_state: CachedFsmState::Root,
        })
    }

    /// Compile and pre-warm the immutable `(canonical_schema, vocab_digest)` cache entry so
    /// initial forced tokens and root/post-forced token bitmasks are reused across calls.
    pub fn try_compile_cached(
        schema: &Value,
        vocab_bytes: &[Vec<u8>],
        index: &VocabByteIndex,
    ) -> anyhow::Result<Self> {
        let fsm = Self::try_compile(schema)?;
        if vocab_bytes.len() == index.vocab_size {
            if let Some(entry) = fsm.schema_entry.as_ref() {
                let _ = fsm.get_or_build_vocab_entry(entry, vocab_bytes, index);
            }
        }
        Ok(fsm)
    }

    pub fn compile(schema: &Value) -> Self {
        Self::try_compile(schema).expect("invalid JSON Schema in JsonSchemaFsm::compile")
    }

    fn compile_node(schema: &Value, nodes: &mut Vec<CompiledNode>) -> anyhow::Result<usize> {
        check_schema_supported(schema)?;
        if let Some(c) = schema.get("const") {
            let lit = serde_json::to_string(c).unwrap_or_else(|_| "null".into());
            let id = nodes.len();
            nodes.push(CompiledNode::Literal(lit.into_bytes()));
            return Ok(id);
        }
        if let Some(en) = schema.get("enum").and_then(|x| x.as_array()) {
            let mut trie_nodes = vec![TrieNode {
                children: Vec::new(),
                accept: false,
            }];
            for item in en {
                let lit = serde_json::to_string(item).unwrap_or_else(|_| "null".into());
                let mut cur = 0usize;
                for &b in lit.as_bytes() {
                    if let Some(&(_, next)) = trie_nodes[cur].children.iter().find(|&&(cb, _)| cb == b) {
                        cur = next;
                    } else {
                        let next = trie_nodes.len();
                        trie_nodes.push(TrieNode {
                            children: Vec::new(),
                            accept: false,
                        });
                        trie_nodes[cur].children.push((b, next));
                        cur = next;
                    }
                }
                trie_nodes[cur].accept = true;
            }
            let id = nodes.len();
            nodes.push(CompiledNode::LiteralTrie { nodes: trie_nodes });
            return Ok(id);
        }
        if let Some(any_of) = schema.get("anyOf").and_then(|x| x.as_array()) {
            let opts: Vec<usize> = any_of
                .iter()
                .map(|sub| Self::compile_node(sub, nodes))
                .collect::<anyhow::Result<Vec<_>>>()?;
            let id = nodes.len();
            nodes.push(CompiledNode::AnyOf(opts));
            return Ok(id);
        }
        match schema.get("type").and_then(|x| x.as_str()) {
            Some("object") => {
                let mut req_keys: Vec<&str> = Vec::new();
                let mut req_set: std::collections::HashSet<&str> = std::collections::HashSet::new();
                if let Some(req_arr) = schema.get("required").and_then(|x| x.as_array()) {
                    for r in req_arr {
                        if let Some(ks) = r.as_str() {
                            if req_set.insert(ks) {
                                req_keys.push(ks);
                            }
                        }
                    }
                }
                let props = schema.get("properties").and_then(|x| x.as_object());

                let mut key_order_in_props: Vec<&str> = Vec::new();
                if let Some(raw_ko) = schema.get("x-key-order") {
                    let Some(ko_arr) = raw_ko.as_array() else {
                        anyhow::bail!("Schema 'x-key-order' must be an array of strings");
                    };
                    let mut ko_seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
                    for item in ko_arr {
                        let Some(k) = item.as_str() else {
                            anyhow::bail!("Schema 'x-key-order' must contain only strings");
                        };
                        if ko_seen.insert(k) && props.is_some_and(|p| p.contains_key(k)) {
                            key_order_in_props.push(k);
                        }
                    }
                }

                let mut ordered_keys: Vec<&str> = Vec::new();
                let mut seen_keys: std::collections::HashSet<&str> = std::collections::HashSet::new();
                if let Some(props) = props {
                    if key_order_in_props.iter().any(|k| req_set.contains(k)) {
                        // x-key-order specifies explicit ordering across properties (including interleaved required/optional).
                        for &k in &key_order_in_props {
                            if seen_keys.insert(k) {
                                ordered_keys.push(k);
                            }
                        }
                        for &k in &req_keys {
                            if props.contains_key(k) && seen_keys.insert(k) {
                                ordered_keys.push(k);
                            }
                        }
                        for k in props.keys() {
                            if seen_keys.insert(k.as_str()) {
                                ordered_keys.push(k.as_str());
                            }
                        }
                    } else {
                        // Single source of truth: honor exact `required` array order first,
                        // then optional keys in `x-key-order` (if provided), then remaining `properties` order.
                        for &k in &req_keys {
                            if props.contains_key(k) && seen_keys.insert(k) {
                                ordered_keys.push(k);
                            }
                        }
                        for &k in &key_order_in_props {
                            if seen_keys.insert(k) {
                                ordered_keys.push(k);
                            }
                        }
                        for k in props.keys() {
                            if seen_keys.insert(k.as_str()) {
                                ordered_keys.push(k.as_str());
                            }
                        }
                    }
                }

                let mut fields = Vec::with_capacity(ordered_keys.len());
                if let Some(props) = props {
                    for k in ordered_keys {
                        let sub = &props[k];
                        let sub_id = Self::compile_node(sub, nodes)?;
                        fields.push(ObjectField {
                            key: k.to_string(),
                            schema_id: sub_id,
                            required: req_set.contains(k),
                        });
                    }
                }
                let mut req_suffix = vec![0usize; fields.len() + 1];
                for idx in (0..fields.len()).rev() {
                    req_suffix[idx] = req_suffix[idx + 1] + usize::from(fields[idx].required);
                }
                let min_props = schema.get("minProperties").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let max_props = schema.get("maxProperties").and_then(|v| v.as_u64()).map(|v| v as usize);
                let unordered = match schema.get("x-unordered") {
                    None => false,
                    Some(Value::Bool(b)) => *b,
                    Some(_) => anyhow::bail!("Schema 'x-unordered' must be a boolean"),
                };
                if unordered && fields.len() > 63 {
                    anyhow::bail!("x-unordered object supports at most 63 fields");
                }
                if min_props > fields.len() {
                    anyhow::bail!(
                        "Open-object schema requires minProperties={min_props} > declared properties={}; cannot compile closed-key FSM without explicit property names",
                        fields.len()
                    );
                }
                let id = nodes.len();
                nodes.push(CompiledNode::Object {
                    fields,
                    min_props,
                    max_props,
                    unordered,
                    req_suffix,
                });
                Ok(id)
            }
            Some("array") => {
                let item_id = match schema.get("items") {
                    Some(it) => Self::compile_node(it, nodes)?,
                    None => {
                        let sid = nodes.len();
                        nodes.push(CompiledNode::String {
                            min_len: 0,
                            max_len: crate::RUNAWAY_MAX_CHARS,
                            pattern: None,
                            no_ascii_alpha: false,
                        });
                        sid
                    }
                };
                let min_items = schema.get("minItems").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let max_items = schema
                    .get("maxItems")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(16) as usize;
                let id = nodes.len();
                nodes.push(CompiledNode::Array {
                    item_schema_id: item_id,
                    min_items,
                    max_items: max_items.max(min_items),
                });
                Ok(id)
            }
            Some("string") => {
                let min_len = schema.get("minLength").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let max_len = schema
                    .get("maxLength")
                    .and_then(|v| v.as_u64())
                    .map_or(crate::RUNAWAY_MAX_CHARS, |limit| limit as usize);
                let pattern = schema.get("x-wire-format").map(|raw| {
                    raw.as_str().and_then(WireFormat::parse)
                        .ok_or_else(|| anyhow::anyhow!("unknown x-wire-format: {raw}"))
                }).transpose()?;
                let no_ascii_alpha = match schema.get("x-no-ascii-alpha") {
                    None => false,
                    Some(Value::Bool(b)) => *b,
                    Some(_) => anyhow::bail!("Schema 'x-no-ascii-alpha' must be a boolean"),
                };
                let id = nodes.len();
                nodes.push(CompiledNode::String {
                    min_len,
                    max_len: max_len.max(min_len),
                    pattern,
                    no_ascii_alpha,
                });
                Ok(id)
            }
            Some("boolean") => {
                let id = nodes.len();
                nodes.push(CompiledNode::Boolean);
                Ok(id)
            }
            Some("integer") => {
                let min = schema
                    .get("minimum")
                    .and_then(|x| x.as_i64().or_else(|| x.as_f64().map(|f| f.ceil() as i64)));
                let max = schema
                    .get("maximum")
                    .and_then(|x| x.as_i64().or_else(|| x.as_f64().map(|f| f.floor() as i64)));
                let id = nodes.len();
                nodes.push(CompiledNode::Integer { min, max });
                Ok(id)
            }
            Some("number") => {
                let min = schema.get("minimum").and_then(|x| x.as_f64());
                let max = schema.get("maximum").and_then(|x| x.as_f64());
                let id = nodes.len();
                nodes.push(CompiledNode::Number { min, max });
                Ok(id)
            }
            Some("null") => {
                let id = nodes.len();
                nodes.push(CompiledNode::Literal(b"null".to_vec()));
                Ok(id)
            }
            None => {
                // Untyped empty schema `{}` accepts arbitrary JSON values; never silently lock to `null`.
                let b_id = nodes.len();
                nodes.push(CompiledNode::Boolean);
                let n_id = nodes.len();
                nodes.push(CompiledNode::Number { min: None, max: None });
                let s_id = nodes.len();
                nodes.push(CompiledNode::String {
                    min_len: 0,
                    max_len: crate::RUNAWAY_MAX_CHARS,
                    pattern: None,
                    no_ascii_alpha: false,
                });
                let arr_id = nodes.len();
                nodes.push(CompiledNode::Array {
                    item_schema_id: s_id,
                    min_items: 0,
                    max_items: 64,
                });
                let null_id = nodes.len();
                nodes.push(CompiledNode::Literal(b"null".to_vec()));
                let id = nodes.len();
                nodes.push(CompiledNode::AnyOf(vec![b_id, n_id, s_id, arr_id, null_id]));
                Ok(id)
            }
            Some(other) => anyhow::bail!("unsupported JSON Schema type in JsonSchemaFsm: {other:?}"),
        }
    }

    fn expand_value(node_id: usize, mut stack: Vec<Frame>, nodes: &[CompiledNode]) -> Vec<Vec<Frame>> {
        match &nodes[node_id] {
            CompiledNode::AnyOf(opts) => {
                let mut out = Vec::new();
                for &o in opts {
                    out.extend(Self::expand_value(o, stack.clone(), nodes));
                }
                out
            }
            CompiledNode::Literal(bytes) => {
                stack.push(Frame::Literal {
                    bytes: bytes.clone(),
                    pos: 0,
                });
                vec![stack]
            }
            CompiledNode::LiteralTrie { .. } => {
                stack.push(Frame::Trie {
                    node_id,
                    trie_pos: 0,
                });
                vec![stack]
            }
            CompiledNode::Boolean => {
                stack.push(Frame::BoolStart);
                vec![stack]
            }
            CompiledNode::Integer { min, max } => {
                stack.push(Frame::IntegerBody {
                    min: *min,
                    max: *max,
                    buf: Vec::new(),
                });
                vec![stack]
            }
            CompiledNode::Number { min, max } => {
                stack.push(Frame::NumberBody {
                    min: *min,
                    max: *max,
                    buf: Vec::new(),
                    has_dot: false,
                });
                vec![stack]
            }
            CompiledNode::String { .. } => {
                stack.push(Frame::StringBody {
                    node_id,
                    buf: Vec::new(),
                    chars: 0,
                    escape: false,
                });
                stack.push(Frame::Literal {
                    bytes: vec![b'"'],
                    pos: 0,
                });
                vec![stack]
            }
            CompiledNode::Array {
                item_schema_id,
                min_items,
                max_items,
            } => {
                stack.push(Frame::Array {
                    item_schema_id: *item_schema_id,
                    min_items: *min_items,
                    max_items: *max_items,
                    count: 0,
                    phase: ArrPhase::OpenBracket,
                });
                vec![stack]
            }
            CompiledNode::Object { .. } => {
                stack.push(Frame::Object {
                    node_id,
                    next_idx: 0,
                    emitted_count: 0,
                    phase: ObjPhase::OpenBrace,
                });
                vec![stack]
            }
        }
    }

    fn normalize_stack(stack: Vec<Frame>, nodes: &[CompiledNode]) -> Vec<Vec<Frame>> {
        let mut out = Vec::new();
        let mut queue = vec![stack];
        while let Some(mut st) = queue.pop() {
            match st.last().cloned() {
                None => out.push(st),
                Some(Frame::Value { node_id }) => {
                    st.pop();
                    for expanded in Self::expand_value(node_id, st, nodes) {
                        queue.push(expanded);
                    }
                }
                Some(Frame::Literal { bytes, pos }) if pos >= bytes.len() => {
                    st.pop();
                    queue.push(st);
                }
                Some(Frame::Object {
                    node_id,
                    next_idx,
                    emitted_count,
                    phase: ObjPhase::BeforeField,
                }) => {
                    let CompiledNode::Object {
                        fields,
                        min_props,
                        max_props,
                        unordered,
                        req_suffix,
                    } = &nodes[node_id]
                    else {
                        continue;
                    };
                    if *unordered {
                        let full = (1usize << fields.len()) - 1;
                        st.pop();
                        if next_idx == full {
                            // All fields have appeared; only closing brace remains.
                            if emitted_count >= *min_props {
                                st.push(Frame::Literal {
                                    bytes: vec![b'}'],
                                    pos: 0,
                                });
                                queue.push(st);
                            }
                        } else {
                            // Next byte determines whether we close or begin another field.
                            st.push(Frame::Object {
                                node_id,
                                next_idx,
                                emitted_count,
                                phase: ObjPhase::OptionalChoice,
                            });
                            out.push(st);
                        }
                        continue;
                    }
                    if next_idx >= fields.len() {
                        if emitted_count >= *min_props {
                            st.pop();
                            st.push(Frame::Literal {
                                bytes: vec![b'}'],
                                pos: 0,
                            });
                            queue.push(st);
                        }
                    } else if fields[next_idx].required {
                        let rem_after = fields.len() - (next_idx + 1);
                        let rem_req_after = req_suffix[next_idx + 1];
                        if max_props.is_none_or(|mx| emitted_count + 1 + rem_req_after <= mx)
                            && emitted_count + 1 + rem_after >= *min_props
                        {
                            let f = &fields[next_idx];
                            st.pop();
                            st.push(Frame::Object {
                                node_id,
                                next_idx: next_idx + 1,
                                emitted_count: emitted_count + 1,
                                phase: ObjPhase::AfterValue,
                            });
                            st.push(Frame::Value {
                                node_id: f.schema_id,
                            });
                            let key_json = serde_json::to_string(&f.key).unwrap();
                            st.push(Frame::OptSpace);
                            st.push(Frame::Literal {
                                bytes: format!("{key_json}:").into_bytes(),
                                pos: 0,
                            });
                            if emitted_count > 0 {
                                st.push(Frame::OptSpace);
                                st.push(Frame::Literal {
                                    bytes: vec![b','],
                                    pos: 0,
                                });
                            }
                            queue.push(st);
                        }
                    } else {
                        st.pop();
                        st.push(Frame::Object {
                            node_id,
                            next_idx,
                            emitted_count,
                            phase: ObjPhase::OptionalChoice,
                        });
                        out.push(st);
                    }
                }
                Some(Frame::Object {
                    node_id,
                    next_idx,
                    emitted_count,
                    phase: ObjPhase::AfterValue,
                }) => {
                    st.pop();
                    st.push(Frame::Object {
                        node_id,
                        next_idx,
                        emitted_count,
                        phase: ObjPhase::BeforeField,
                    });
                    queue.push(st);
                }
                Some(Frame::Array {
                    item_schema_id,
                    min_items,
                    max_items,
                    count,
                    phase: ArrPhase::AfterItem,
                }) => {
                    st.pop();
                    st.push(Frame::Array {
                        item_schema_id,
                        min_items,
                        max_items,
                        count,
                        phase: ArrPhase::AfterOpen,
                    });
                    queue.push(st);
                }
                _ => out.push(st),
            }
        }
        out
    }

    fn step_branch_byte(
        mut stack: Vec<Frame>,
        b: u8,
        nodes: &[CompiledNode],
    ) -> Vec<Vec<Frame>> {
        let Some(top) = stack.pop() else {
            return Vec::new();
        };
        let mut results = Vec::new();
        match top {
            Frame::OptSpace => {
                if b == b' ' {
                    results.extend(Self::normalize_stack(stack, nodes));
                } else {
                    for next_st in Self::normalize_stack(stack, nodes) {
                        results.extend(Self::step_branch_byte(next_st, b, nodes));
                    }
                }
            }
            Frame::Literal { bytes, pos } => {
                if pos < bytes.len() && bytes[pos] == b {
                    stack.push(Frame::Literal {
                        bytes,
                        pos: pos + 1,
                    });
                    results.extend(Self::normalize_stack(stack, nodes));
                }
            }
            Frame::Trie { node_id, trie_pos } => {
                if let CompiledNode::LiteralTrie { nodes: tnodes } = &nodes[node_id] {
                    let tn = &tnodes[trie_pos];
                    if let Some(&(_, next_pos)) = tn.children.iter().find(|&&(cb, _)| cb == b) {
                        let mut st2 = stack.clone();
                        st2.push(Frame::Trie {
                            node_id,
                            trie_pos: next_pos,
                        });
                        results.extend(Self::normalize_stack(st2, nodes));
                    } else if tn.accept {
                        for next_st in Self::normalize_stack(stack, nodes) {
                            results.extend(Self::step_branch_byte(next_st, b, nodes));
                        }
                    }
                }
            }
            Frame::BoolStart => {
                if b == b't' {
                    stack.push(Frame::Literal {
                        bytes: b"rue".to_vec(),
                        pos: 0,
                    });
                    results.extend(Self::normalize_stack(stack, nodes));
                } else if b == b'f' {
                    stack.push(Frame::Literal {
                        bytes: b"alse".to_vec(),
                        pos: 0,
                    });
                    results.extend(Self::normalize_stack(stack, nodes));
                }
            }
            Frame::StringBody { node_id, mut buf, mut chars, escape } => {
                let CompiledNode::String { min_len, max_len, pattern, no_ascii_alpha } = &nodes[node_id] else {
                    return Vec::new();
                };
                let complete = pattern.is_some() || buf.is_empty();
                if !escape && b == b'"' {
                    if complete && chars >= *min_len && chars <= *max_len
                        && pattern.as_ref().is_none_or(|p| p.is_accepting(&buf))
                    {
                        results.extend(Self::normalize_stack(stack, nodes));
                    }
                } else if chars < *max_len {
                    let mut pending_escape = false;
                    if escape {
                        if !matches!(b, b'"' | b'\\' | b'/' | b'n' | b'r' | b't') { return results; }
                        chars += 1;
                    } else if b == b'\\' && pattern.is_none() && complete {
                        pending_escape = true;
                    } else if b >= 0x20 && b != b'\\' {
                        if *no_ascii_alpha && b.is_ascii_alphabetic() {
                            return results;
                        }
                        buf.push(b);
                        if let Some(format) = pattern {
                            if !b.is_ascii() || !format.is_valid_prefix(&buf) { return results; }
                            match format {
                                WireFormat::Expression | WireFormat::LowerAscii => buf.truncate(1),
                                WireFormat::EventId | WireFormat::ProfileId | WireFormat::PlanId => buf.truncate(2),
                                WireFormat::VideoId | WireFormat::Minute => {}
                            }
                            chars += 1;
                        } else {
                            match std::str::from_utf8(&buf) {
                                Ok(_) => { chars += 1; buf.clear(); }
                                Err(err) if err.error_len().is_none() => {}
                                Err(_) => return results,
                            }
                        }
                    } else {
                        return results;
                    }
                    stack.push(Frame::StringBody { node_id, buf, chars, escape: pending_escape });
                    results.push(stack);
                }
            }
            Frame::IntegerBody { min, max, mut buf } => {
                if b == b'-' && buf.is_empty() && min.is_none_or(|m| m < 0) {
                    buf.push(b'-');
                    stack.push(Frame::IntegerBody { min, max, buf });
                    results.push(stack);
                } else if b.is_ascii_digit() && buf.len() < 20 {
                    // Disallow leading zeros like "01"
                    if buf == b"0" || buf == b"-0" {
                        return Vec::new();
                    }
                    let mut next = buf.clone();
                    next.push(b);
                    let ok_prefix=std::str::from_utf8(&next).ok().and_then(|s|s.parse::<i64>().ok()).is_some_and(|v|{
                        let (mut lo,mut hi)=(v as i128,v as i128);
                        let min=min.unwrap_or(i64::MIN) as i128;
                        let max=max.unwrap_or(i64::MAX) as i128;
                        for _ in next.len()..=20 {
                            if lo<=max && hi>=min{return true;}
                            if v==0 {break;}
                            if v<0 {lo=lo*10-9;hi*=10;} else {lo*=10;hi=hi*10+9;}
                        }
                        false
                    });
                    if ok_prefix {
                        stack.push(Frame::IntegerBody {
                            min,
                            max,
                            buf: next,
                        });
                        results.push(stack);
                    }
                } else if !buf.is_empty() && buf != b"-" {
                    if let Ok(s) = std::str::from_utf8(&buf) {
                        if let Ok(v) = s.parse::<i64>() {
                            if min.is_none_or(|mn| v >= mn) && max.is_none_or(|mx| v <= mx) {
                                // Commit integer and pass byte `b` to parent frame!
                                for next_st in Self::normalize_stack(stack, nodes) {
                                    results.extend(Self::step_branch_byte(next_st, b, nodes));
                                }
                            }
                        }
                    }
                }
            }
            Frame::NumberBody {
                min,
                max,
                mut buf,
                has_dot,
            } => {
                const MAX_NUM_LEN: usize = 12;
                let reachable = |cand: &[u8], mn_opt: Option<f64>, mx_opt: Option<f64>| -> bool {
                    if cand.len() > MAX_NUM_LEN {
                        return false;
                    }
                    let rem = MAX_NUM_LEN - cand.len();
                    let lo_lim = mn_opt.unwrap_or(f64::NEG_INFINITY);
                    let hi_lim = mx_opt.unwrap_or(f64::INFINITY);
                    if lo_lim > hi_lim {
                        return false;
                    }
                    if cand == b"-" {
                        if rem == 0 {
                            return false;
                        }
                        let lo = -(10f64.powi(rem as i32) - 1.0);
                        let hi = 0.0f64;
                        return lo <= hi_lim && hi >= lo_lim;
                    }
                    let neg = cand.starts_with(b"-");
                    if cand.ends_with(b".") {
                        if rem < 1 {
                            return false;
                        }
                        let Ok(s) = std::str::from_utf8(&cand[..cand.len() - 1]) else {
                            return false;
                        };
                        let Ok(int_v) = s.parse::<f64>() else {
                            return false;
                        };
                        let frac_span = 1.0 - 10f64.powi(-(rem as i32));
                        let (lo, hi) = if neg {
                            (int_v - frac_span, int_v)
                        } else {
                            (int_v, int_v + frac_span)
                        };
                        return lo <= hi_lim && hi >= lo_lim;
                    }
                    let Ok(s) = std::str::from_utf8(cand) else {
                        return false;
                    };
                    let Ok(v) = s.parse::<f64>() else {
                        return false;
                    };
                    if let Some(dot_pos) = cand.iter().position(|&ch| ch == b'.') {
                        let frac_len = cand.len() - dot_pos - 1;
                        let eps = if rem > 0 {
                            10f64.powi(-(frac_len as i32)) * (1.0 - 10f64.powi(-(rem as i32)))
                        } else {
                            0.0
                        };
                        let (lo, hi) = if neg { (v - eps, v) } else { (v, v + eps) };
                        return lo <= hi_lim && hi >= lo_lim;
                    }
                    // Exact current value (0 more digits).
                    if lo_lim <= v && v <= hi_lim {
                        return true;
                    }
                    // Fractional extensions from integer prefix (requires "." + >=1 digit -> rem >= 2).
                    if rem >= 2 {
                        let frac_digits = (rem - 1) as i32;
                        let span = 1.0 - 10f64.powi(-frac_digits);
                        let (f_lo, f_hi) = if neg { (v - span, v) } else { (v, v + span) };
                        if f_lo <= hi_lim && f_hi >= lo_lim {
                            return true;
                        }
                    }
                    // Discrete integer-digit extensions (forbidden after leading "0" or "-0").
                    if cand != b"0" && cand != b"-0" && rem >= 1 {
                        if let Ok(iv) = s.parse::<i128>() {
                            for k in 1..=rem {
                                let scale = 10i128.pow(k as u32);
                                let (mut i_lo, mut i_hi) = if iv < 0 {
                                    ((iv * scale - (scale - 1)) as f64, (iv * scale) as f64)
                                } else {
                                    ((iv * scale) as f64, (iv * scale + (scale - 1)) as f64)
                                };
                                if k + 2 <= rem {
                                    let f_span = 1.0 - 10f64.powi(-((rem - k - 1) as i32));
                                    if iv < 0 {
                                        i_lo -= f_span;
                                    } else {
                                        i_hi += f_span;
                                    }
                                }
                                if i_lo <= hi_lim && i_hi >= lo_lim {
                                    return true;
                                }
                            }
                        }
                    }
                    false
                };
                if b == b'-' && buf.is_empty() && min.is_none_or(|m| m < 0.0) {
                    buf.push(b'-');
                    if reachable(&buf, min, max) {
                        stack.push(Frame::NumberBody {
                            min,
                            max,
                            buf,
                            has_dot,
                        });
                        results.push(stack);
                    }
                } else if b == b'.' && !has_dot && !buf.is_empty() && buf != b"-" && buf.len() + 1 < MAX_NUM_LEN {
                    buf.push(b'.');
                    if reachable(&buf, min, max) {
                        stack.push(Frame::NumberBody {
                            min,
                            max,
                            buf,
                            has_dot: true,
                        });
                        results.push(stack);
                    }
                } else if b.is_ascii_digit() && buf.len() < MAX_NUM_LEN {
                    if buf == b"0" || buf == b"-0" {
                        return results;
                    }
                    buf.push(b);
                    if reachable(&buf, min, max) {
                        stack.push(Frame::NumberBody {
                            min,
                            max,
                            buf,
                            has_dot,
                        });
                        results.push(stack);
                    }
                } else if !buf.is_empty() && buf != b"-" && !buf.ends_with(b".") {
                    if let Ok(s) = std::str::from_utf8(&buf) {
                        if let Ok(v) = s.parse::<f64>() {
                            if min.is_none_or(|mn| v >= mn) && max.is_none_or(|mx| v <= mx) {
                                for next_st in Self::normalize_stack(stack, nodes) {
                                    results.extend(Self::step_branch_byte(next_st, b, nodes));
                                }
                            }
                        }
                    }
                }
            }
            Frame::Object {
                node_id,
                next_idx,
                emitted_count,
                phase: ObjPhase::OpenBrace,
            } => {
                if b == b'{' {
                    stack.push(Frame::Object {
                        node_id,
                        next_idx,
                        emitted_count,
                        phase: ObjPhase::BeforeField,
                    });
                    results.extend(Self::normalize_stack(stack, nodes));
                }
            }
            Frame::Object {
                node_id,
                next_idx,
                emitted_count,
                phase: ObjPhase::OptionalChoice,
            } => {
                let CompiledNode::Object {
                    fields,
                    min_props,
                    max_props,
                    unordered,
                    req_suffix,
                } = &nodes[node_id]
                else {
                    return Vec::new();
                };
                if *unordered {
                    let used = next_idx;
                    let required_all = fields
                        .iter()
                        .enumerate()
                        .filter(|(_, f)| f.required)
                        .fold(0usize, |m, (i, _)| m | (1 << i));
                    if b == b'}' && used & required_all == required_all && emitted_count >= *min_props {
                        results.extend(Self::normalize_stack(stack.clone(), nodes));
                    }
                    if max_props.is_none_or(|mx| emitted_count < mx) {
                        let missing_req = (required_all & !used).count_ones() as usize;
                        for (idx, f) in fields.iter().enumerate() {
                            if used >> idx & 1 == 1 {
                                continue;
                            }
                            // Reserve enough remaining slots for all still-missing required fields
                            // so picking an optional field cannot deadlock `maxProperties`.
                            if !f.required && max_props.is_some_and(|mx| emitted_count + 1 + missing_req > mx) {
                                continue;
                            }
                            let mut stack = stack.clone();
                            let mut colon_bytes = serde_json::to_string(&f.key).unwrap().into_bytes();
                            colon_bytes.push(b':');
                            let first_byte = if emitted_count > 0 { b',' } else { colon_bytes[0] };
                            if first_byte == b {
                                stack.push(Frame::Object {
                                    node_id,
                                    next_idx: used | (1 << idx),
                                    emitted_count: emitted_count + 1,
                                    phase: ObjPhase::AfterValue,
                                });
                                stack.push(Frame::Value {
                                    node_id: f.schema_id,
                                });
                                stack.push(Frame::OptSpace);
                                if emitted_count > 0 {
                                    stack.push(Frame::Literal {
                                        bytes: colon_bytes,
                                        pos: 0,
                                    });
                                    stack.push(Frame::OptSpace);
                                } else {
                                    stack.push(Frame::Literal {
                                        bytes: colon_bytes,
                                        pos: 1,
                                    });
                                }
                                results.extend(Self::normalize_stack(stack, nodes));
                            }
                        }
                    }
                    return results;
                }
                // Branch A: close object now ONLY if no required fields remain and minProperties is satisfied.
                if b == b'}' && req_suffix[next_idx] == 0 && emitted_count >= *min_props {
                    results.extend(Self::normalize_stack(stack.clone(), nodes));
                }
                // Branch B: emit next field ONLY if maxProperties allows all remaining required fields and minProperties stays reachable.
                if max_props.is_none_or(|mx| emitted_count < mx) {
                    let total_fields = fields.len();
                    for (idx, f) in fields.iter().enumerate().skip(next_idx) {
                        let remaining_after = total_fields - (idx + 1);
                        let rem_req_after = req_suffix[idx + 1];
                        if emitted_count + 1 + remaining_after >= *min_props
                            && max_props.is_none_or(|mx| emitted_count + 1 + rem_req_after <= mx)
                        {
                            let mut stack = stack.clone();
                            let mut colon_bytes = serde_json::to_string(&f.key).unwrap().into_bytes();
                            colon_bytes.push(b':');
                            let first_byte = if emitted_count > 0 { b',' } else { colon_bytes[0] };
                            if first_byte == b {
                                stack.push(Frame::Object {
                                    node_id,
                                    next_idx: idx + 1,
                                    emitted_count: emitted_count + 1,
                                    phase: ObjPhase::AfterValue,
                                });
                                stack.push(Frame::Value {
                                    node_id: f.schema_id,
                                });
                                stack.push(Frame::OptSpace);
                                if emitted_count > 0 {
                                    stack.push(Frame::Literal {
                                        bytes: colon_bytes,
                                        pos: 0,
                                    });
                                    stack.push(Frame::OptSpace);
                                } else {
                                    stack.push(Frame::Literal {
                                        bytes: colon_bytes,
                                        pos: 1,
                                    });
                                }
                                results.extend(Self::normalize_stack(stack, nodes));
                            }
                        }
                        // Ordered mode cannot skip past a required field.
                        if f.required {
                            break;
                        }
                    }
                }
            }
            Frame::Array {
                item_schema_id,
                min_items,
                max_items,
                count,
                phase: ArrPhase::OpenBracket,
            } => {
                if b == b'[' {
                    stack.push(Frame::Array {
                        item_schema_id,
                        min_items,
                        max_items,
                        count,
                        phase: ArrPhase::AfterOpen,
                    });
                    results.push(stack);
                }
            }
            Frame::Array {
                item_schema_id,
                min_items,
                max_items,
                count,
                phase: ArrPhase::AfterOpen,
            } => {
                if b == b']' && count >= min_items {
                    results.extend(Self::normalize_stack(stack.clone(), nodes));
                }
                if count < max_items {
                    if count == 0 {
                        let mut st = stack;
                        st.push(Frame::Array {
                            item_schema_id,
                            min_items,
                            max_items,
                            count: 1,
                            phase: ArrPhase::AfterItem,
                        });
                        for exp in Self::expand_value(item_schema_id, st, nodes) {
                            results.extend(Self::step_branch_byte(exp, b, nodes));
                        }
                    } else if b == b',' {
                        let mut st = stack;
                        st.push(Frame::Array {
                            item_schema_id,
                            min_items,
                            max_items,
                            count: count + 1,
                            phase: ArrPhase::AfterItem,
                        });
                        st.push(Frame::Value {
                            node_id: item_schema_id,
                        });
                        st.push(Frame::OptSpace);
                        results.extend(Self::normalize_stack(st, nodes));
                    }
                }
            }
            _ => {}
        }
        results
    }

    pub fn checkpoint(&self) -> FsmCheckpoint {
        FsmCheckpoint {
            branches: self.branches.clone(),
            cached_state: self.cached_state,
        }
    }

    pub fn restore(&mut self, ckpt: &FsmCheckpoint) {
        self.branches = ckpt.branches.clone();
        self.legal_leads.take();
        self.cached_state = ckpt.cached_state;
    }

    pub fn is_complete(&self) -> bool {
        self.branches.iter().any(|st| match st.as_slice() {
            [] => true,
            [Frame::Trie { node_id, trie_pos }] => {
                matches!(&self.nodes[*node_id], CompiledNode::LiteralTrie { nodes: tnodes } if tnodes[*trie_pos].accept)
            }
            [Frame::IntegerBody { min, max, buf }] => std::str::from_utf8(buf)
                .ok()
                .and_then(|s| s.parse::<i64>().ok())
                .is_some_and(|n| min.is_none_or(|a| n >= a) && max.is_none_or(|a| n <= a)),
            [Frame::NumberBody { min, max, buf, .. }] => !buf.ends_with(b".")
                && serde_json::from_slice::<f64>(buf)
                    .ok()
                    .is_some_and(|n| min.is_none_or(|a| n >= a) && max.is_none_or(|a| n <= a)),
            _ => false,
        })
    }

    fn lead_bytes(&self) -> &[bool; 256] {
        self.legal_leads.get_or_init(|| {
            // Literal and boolean branches have only a few possible leading
            // bytes. Check those through the full stack transition so exhausted
            // alternatives, constraints and UTF-8 handling remain identical.
            let mut candidates = [false; 256];
            for stack in &self.branches {
                match stack.last() {
                    None => {}
                    Some(Frame::Literal { bytes, pos }) if *pos < bytes.len() => {
                        candidates[bytes[*pos] as usize] = true;
                    }
                    Some(Frame::BoolStart) => {
                        candidates[b't' as usize] = true;
                        candidates[b'f' as usize] = true;
                    }
                    _ => return std::array::from_fn(|b| self.can_accept_bytes(&[b as u8])),
                }
            }
            std::array::from_fn(|b| candidates[b] && self.can_accept_bytes(&[b as u8]))
        })
    }

    pub fn can_continue(&self) -> bool {
        self.lead_bytes().iter().any(|&b| b)
    }

    /// True ONLY when the FSM is in an accepting state AND no byte can legally continue it.
    pub fn is_terminal(&self) -> bool {
        self.is_complete() && !self.can_continue()
    }

    pub fn is_dead(&self) -> bool {
        self.branches.is_empty()
    }

    fn frame_eq(a: &Frame, b: &Frame) -> bool {
        match (a, b) {
            (Frame::Literal { bytes: b1, pos: p1 }, Frame::Literal { bytes: b2, pos: p2 }) => {
                p1 == p2 && b1 == b2
            }
            (Frame::OptSpace, Frame::OptSpace) => true,
            (Frame::Trie { node_id: n1, trie_pos: t1 }, Frame::Trie { node_id: n2, trie_pos: t2 }) => {
                n1 == n2 && t1 == t2
            }
            (
                Frame::StringBody { node_id: n1, buf: b1, chars: c1, escape: e1 },
                Frame::StringBody { node_id: n2, buf: b2, chars: c2, escape: e2 },
            ) => n1 == n2 && e1 == e2 && c1 == c2 && b1 == b2,
            (
                Frame::IntegerBody { min: mn1, max: mx1, buf: b1 },
                Frame::IntegerBody { min: mn2, max: mx2, buf: b2 },
            ) => mn1 == mn2 && mx1 == mx2 && b1 == b2,
            (
                Frame::NumberBody { min: mn1, max: mx1, buf: b1, has_dot: d1 },
                Frame::NumberBody { min: mn2, max: mx2, buf: b2, has_dot: d2 },
            ) => {
                mn1.map(f64::to_bits) == mn2.map(f64::to_bits)
                    && mx1.map(f64::to_bits) == mx2.map(f64::to_bits)
                    && d1 == d2
                    && b1 == b2
            }
            (Frame::BoolStart, Frame::BoolStart) => true,
            (
                Frame::Object { node_id: n1, next_idx: i1, emitted_count: c1, phase: p1 },
                Frame::Object { node_id: n2, next_idx: i2, emitted_count: c2, phase: p2 },
            ) => n1 == n2 && i1 == i2 && c1 == c2 && p1 == p2,
            (
                Frame::Array { item_schema_id: s1, min_items: mn1, max_items: mx1, count: c1, phase: p1 },
                Frame::Array { item_schema_id: s2, min_items: mn2, max_items: mx2, count: c2, phase: p2 },
            ) => s1 == s2 && mn1 == mn2 && mx1 == mx2 && c1 == c2 && p1 == p2,
            (Frame::Value { node_id: n1 }, Frame::Value { node_id: n2 }) => n1 == n2,
            _ => false,
        }
    }

    fn stack_eq(a: &[Frame], b: &[Frame]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| Self::frame_eq(x, y))
    }

    fn advance_branches_bytes(&self, bytes: &[u8]) -> Vec<Vec<Frame>> {
        self.try_advance_branches_bytes(bytes).unwrap_or_default()
    }

    fn try_advance_branches_bytes(&self, bytes: &[u8]) -> Result<Vec<Vec<Frame>>, &'static str> {
        const MAX_FSM_BRANCHES: usize = 4096;
        let mut cur = self.branches.clone();
        for &b in bytes {
            let mut next: Vec<Vec<Frame>> = Vec::new();
            for st in cur {
                for cand in Self::step_branch_byte(st, b, &self.nodes) {
                    if !next.iter().any(|existing| Self::stack_eq(existing, &cand)) {
                        next.push(cand);
                        if next.len() > MAX_FSM_BRANCHES {
                            return Err("FSM branch limit exceeded (refusing to silently drop reachable branches)");
                        }
                    }
                }
            }
            cur = next;
            if cur.is_empty() {
                break;
            }
        }
        Ok(cur)
    }

    // Test a complete ordinary string fragment without allocating a branch stack
    // for every vocabulary entry. Escapes and tokens crossing a boundary go through
    // the full machine.
    fn string_room(&self) -> Option<usize> {
        let [branch]=self.branches.as_slice() else {return None};
        let Frame::StringBody {node_id,buf,chars,escape:false}=branch.last()? else {return None};
        let CompiledNode::String{max_len,pattern:None,no_ascii_alpha:false,..}=&self.nodes[*node_id] else {return None};
        if !buf.is_empty() { return None; }
        Some(max_len.saturating_sub(*chars))
    }

    fn allowed(&self, bytes:&[u8], first:&[bool;256],room:Option<usize>)->bool{
        if bytes.is_empty() || !first[bytes[0] as usize] {return false;}
        if bytes.len()==1{return true;}
        if let Some(room)=room {
            if bytes.iter().all(|&b|b>=32 && b!=34 && b!=92) {
                match std::str::from_utf8(bytes) {
                    Ok(text)=>return text.chars().count()<=room,
                    Err(err) if err.error_len().is_some()=>return false,
                    _=>{}
                }
            }
        }
        self.can_accept_bytes(bytes)
    }

    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        !self.advance_branches_bytes(bytes).is_empty()
    }

    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {return false;}
        let next = self.advance_branches_bytes(bytes);
        if next.is_empty() {
            false
        } else {
            self.branches = next;
            self.legal_leads.take();
            self.cached_state = CachedFsmState::Custom;
            true
        }
    }

    /// Build packed 1-bit-per-token mask (`ceil(vocab_size / 64)` `u64` words) for fused sampling.
    /// Accepting states allow EOS **and** retain all legal continuation tokens (M10).
    pub fn build_token_bitmask(&self, vocab_bytes: &[Vec<u8>], eos_token_id: Option<u32>) -> Vec<u64> {
        let words = (vocab_bytes.len() + 63) / 64;
        let mut mask = vec![0u64; words];
        if self.is_complete() {
            if let Some(eos) = eos_token_id {
                let idx = eos as usize;
                if idx < vocab_bytes.len() {
                    mask[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
        }
        let first = self.lead_bytes();
        let room = self.string_room();
        for (id, tb) in vocab_bytes.iter().enumerate() {
            if self.allowed(tb, first, room) {
                mask[id >> 6] |= 1u64 << (id & 63);
            }
        }
        mask
    }

    /// Returns `true` when the FSM is strictly inside an unconstrained JSON string body
    /// with at least `min_steps` plain vocabulary tokens of remaining length room, guaranteeing
    /// that any drafted token passing `index.is_plain_string_token(tok)` can be speculatively
    /// verified by `blk.40` MTP without violating the JSON Schema grammar.
    pub fn supports_plain_string_mtp(&self, index: &VocabByteIndex, min_steps: usize) -> bool {
        let Some(room) = self.string_room() else {
            return false;
        };
        let need = index.max_plain_chars.saturating_mul(min_steps.max(1));
        room >= need
    }

    fn get_or_build_vocab_entry(
        &self,
        schema_entry: &CompiledSchemaEntry,
        vocab_bytes: &[Vec<u8>],
        index: &VocabByteIndex,
    ) -> std::sync::Arc<CompiledVocabSchemaEntry> {
        let key = VocabSchemaKey {
            canonical: std::sync::Arc::clone(&schema_entry.canonical),
            vocab_digest: index.vocab_digest,
        };
        let cached_hit = vocab_schema_cache().read().get(&key);
        if let Some(hit) = cached_hit {
            return hit;
        }
        // Always probe from the immutable root `init_branches` owned by `schema_entry`
        // so FIFO eviction of `schema_cache` can never poison `vocab_schema_cache`.
        let mut probe = Self {
            nodes: std::sync::Arc::clone(&schema_entry.nodes),
            branches: schema_entry.init_branches.to_vec(),
            legal_leads: std::sync::OnceLock::from(schema_entry.init_leads),
            schema_entry: None,
            cached_state: CachedFsmState::Custom,
        };
        let forced_prefix =
            probe.collect_forced_tokens_indexed_uncached(vocab_bytes, index, MAX_CACHED_FORCED_PREFIX);
        let post_forced_leads = *probe.lead_bytes();
        let entry = std::sync::Arc::new(CompiledVocabSchemaEntry {
            forced_prefix,
            post_forced_branches: probe.branches,
            post_forced_leads,
            root_mask_no_eos: std::sync::OnceLock::new(),
            post_forced_mask_no_eos: std::sync::OnceLock::new(),
        });
        vocab_schema_cache()
            .write()
            .insert(key, entry, VOCAB_SCHEMA_CACHE_MAX_ENTRIES)
    }

    /// Indexed fast-path: skips every vocabulary token whose first byte cannot advance the FSM,
    /// reusing precomputed `(canonical_schema, vocab_digest)` root/post-forced bitmasks when
    /// applicable.
    pub fn build_token_bitmask_indexed(
        &self,
        vocab_bytes: &[Vec<u8>],
        index: &VocabByteIndex,
        eos_token_id: Option<u32>,
    ) -> Vec<u64> {
        let vlen = vocab_bytes.len();
        if vlen == index.vocab_size {
            if let Some(schema_entry) = self.schema_entry.as_ref() {
                let is_root = self.cached_state == CachedFsmState::Root;
                let is_matching_post_forced =
                    self.cached_state == CachedFsmState::PostInitialForced(index.vocab_digest);
                if is_root || is_matching_post_forced {
                    let entry = self.get_or_build_vocab_entry(schema_entry, vocab_bytes, index);
                    let slot = if is_root {
                        &entry.root_mask_no_eos
                    } else {
                        &entry.post_forced_mask_no_eos
                    };
                    let base = slot.get_or_init(|| {
                        self.build_token_bitmask_indexed_uncached(vocab_bytes, index, None)
                            .into()
                    });
                    let mut mask = base.to_vec();
                    if self.is_complete() {
                        if let Some(eos) = eos_token_id {
                            let idx = eos as usize;
                            if idx < vlen {
                                mask[idx >> 6] |= 1u64 << (idx & 63);
                            }
                        }
                    }
                    return mask;
                }
            }
        }
        self.build_token_bitmask_indexed_uncached(vocab_bytes, index, eos_token_id)
    }

    fn build_token_bitmask_indexed_uncached(
        &self,
        vocab_bytes: &[Vec<u8>],
        index: &VocabByteIndex,
        eos_token_id: Option<u32>,
    ) -> Vec<u64> {
        let vlen = vocab_bytes.len();
        let room = self.string_room();
        // Fast-path: inside an unconstrained StringBody with valid UTF-8 prefix and enough room
        // for any plain vocabulary token, copy the precomputed mask and only check special tokens
        // (quotes, escapes, control bytes, partial UTF-8). Mathematically identical bit-for-bit.
        if vlen == index.vocab_size {
            if let Some(r) = room {
                if r >= index.max_plain_chars {
                    let mut mask = index.plain_string_mask.clone();
                    let first = self.lead_bytes();
                    for &id_u32 in &index.special_string_tokens {
                        let id = id_u32 as usize;
                        if self.allowed(&vocab_bytes[id], first, Some(r)) {
                            mask[id >> 6] |= 1u64 << (id & 63);
                        }
                    }
                    return mask;
                }
            }
        }
        let words = (vlen + 63) / 64;
        let mut mask = vec![0u64; words];
        if self.is_complete() {
            if let Some(eos) = eos_token_id {
                let idx = eos as usize;
                if idx < vlen {
                    mask[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
        }
        let first = self.lead_bytes();
        for b in 0..256usize {
            if !first[b] {
                continue;
            }
            for &id_u32 in index.bucket(b as u8) {
                let id = id_u32 as usize;
                if id >= vlen {
                    break;
                }
                if self.allowed(&vocab_bytes[id], first, room) {
                    mask[id >> 6] |= 1u64 << (id & 63);
                }
            }
        }
        mask
    }

    /// **Forced-Token Fast-Forward**: repeatedly collects tokens when the FSM has a
    /// **unique valid next token**, advancing the FSM state immediately so the engine
    /// can pack all `K` forced tokens + 1 live token into a single `M = K + 1` batch forward!
    pub fn collect_forced_tokens(
        &mut self,
        vocab_bytes: &[Vec<u8>],
        max_k: usize,
    ) -> Vec<u32> {
        let mut forced = Vec::new();
        while forced.len() < max_k && !self.is_complete() {
            let first=std::array::from_fn(|b|self.can_accept_bytes(&[b as u8]));
            let room=self.string_room();
            let mut valid = vocab_bytes.iter().enumerate().filter(|(_, bytes)| self.allowed(bytes,&first,room));
            let Some((id,tok_bytes)) = valid.next() else {break};
            if valid.next().is_some() {break;}
            let tok_id=id as u32;
            if self.advance_bytes(tok_bytes) {
                forced.push(tok_id);
            } else {
                break;
            }
        }
        forced
    }

    /// Indexed fast-path for `collect_forced_tokens`: early-exits as soon as 2 valid tokens exist,
    /// scanning ONLY buckets whose first byte is currently accepted by the FSM, and reusing
    /// precomputed `(canonical_schema, vocab_digest)` forced-prefix sequences from root state.
    pub fn collect_forced_tokens_indexed(
        &mut self,
        vocab_bytes: &[Vec<u8>],
        index: &VocabByteIndex,
        max_k: usize,
    ) -> Vec<u32> {
        if max_k == 0 || self.is_complete() {
            return Vec::new();
        }
        if vocab_bytes.len() == index.vocab_size && self.cached_state == CachedFsmState::Root {
            if let Some(schema_entry) = self.schema_entry.as_ref().cloned() {
                let entry = self.get_or_build_vocab_entry(&schema_entry, vocab_bytes, index);
                if max_k >= entry.forced_prefix.len() {
                    self.branches = entry.post_forced_branches.clone();
                    self.legal_leads = std::sync::OnceLock::from(entry.post_forced_leads);
                    self.cached_state = CachedFsmState::PostInitialForced(index.vocab_digest);
                    let mut forced = entry.forced_prefix.clone();
                    if entry.forced_prefix.len() == MAX_CACHED_FORCED_PREFIX
                        && max_k > MAX_CACHED_FORCED_PREFIX
                        && !self.is_complete()
                    {
                        let extra = self.collect_forced_tokens_indexed_uncached(
                            vocab_bytes,
                            index,
                            max_k - forced.len(),
                        );
                        forced.extend(extra);
                    }
                    return forced;
                }
                let mut forced = Vec::with_capacity(max_k);
                for &tok_id in entry.forced_prefix.iter().take(max_k) {
                    if self.advance_bytes(&vocab_bytes[tok_id as usize]) {
                        forced.push(tok_id);
                    } else {
                        break;
                    }
                }
                return forced;
            }
        }
        self.collect_forced_tokens_indexed_uncached(vocab_bytes, index, max_k)
    }

    fn collect_forced_tokens_indexed_uncached(
        &mut self,
        vocab_bytes: &[Vec<u8>],
        index: &VocabByteIndex,
        max_k: usize,
    ) -> Vec<u32> {
        let vlen = vocab_bytes.len();
        let mut forced = Vec::new();
        while forced.len() < max_k && !self.is_complete() {
            let room = self.string_room();
            if index.vocab_size == vlen && index.multiple_plain
                && room.is_some_and(|r| r >= index.max_plain_chars)
            {
                break;
            }
            let first = self.lead_bytes();
            let mut found: Option<u32> = None;
            let mut multiple = false;
            'outer: for b in 0..256usize {
                if !first[b] {
                    continue;
                }
                for &id_u32 in index.bucket(b as u8) {
                    let id = id_u32 as usize;
                    if id >= vlen {
                        break;
                    }
                    if self.allowed(&vocab_bytes[id], first, room) {
                        if found.is_some() {
                            multiple = true;
                            break 'outer;
                        }
                        found = Some(id_u32);
                    }
                }
            }
            if multiple {
                break;
            }
            let Some(tok_id) = found else { break };
            if self.advance_bytes(&vocab_bytes[tok_id as usize]) {
                forced.push(tok_id);
            } else {
                break;
            }
        }
        forced
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JsonContainer {
    Object,
    Array,
}

/// Checkpoint snapshot of `JsonFieldRegionTracker` for O(1) MTP rollback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonFieldRegionCheckpoint {
    containers: Vec<JsonContainer>,
    in_string: bool,
    escape: bool,
    reading_key: bool,
    expect_value: bool,
    key_buf: Vec<u8>,
    active_key: Vec<u8>,
}

/// Pure byte-level deterministic JSON field cursor (zero regex, zero NLP).
/// Tracks container nesting (`Object` vs `Array`), top-level `"inner_thought"` string bodies,
/// natural-language LATB eligibility, and BPE cross-quote boundary safety for `blk.40` MTP.
#[derive(Clone, Debug, Default)]
pub struct JsonFieldRegionTracker {
    containers: Vec<JsonContainer>,
    in_string: bool,
    escape: bool,
    reading_key: bool,
    expect_value: bool,
    key_buf: Vec<u8>,
    active_key: Vec<u8>,
}

impl JsonFieldRegionTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn checkpoint(&self) -> JsonFieldRegionCheckpoint {
        JsonFieldRegionCheckpoint {
            containers: self.containers.clone(),
            in_string: self.in_string,
            escape: self.escape,
            reading_key: self.reading_key,
            expect_value: self.expect_value,
            key_buf: self.key_buf.clone(),
            active_key: self.active_key.clone(),
        }
    }

    pub fn restore(&mut self, ckpt: &JsonFieldRegionCheckpoint) {
        self.containers.clone_from(&ckpt.containers);
        self.in_string = ckpt.in_string;
        self.escape = ckpt.escape;
        self.reading_key = ckpt.reading_key;
        self.expect_value = ckpt.expect_value;
        self.key_buf.clone_from(&ckpt.key_buf);
        self.active_key.clone_from(&ckpt.active_key);
    }

    pub fn advance_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.advance_byte(b);
        }
    }

    pub fn advance_byte(&mut self, b: u8) {
        if self.in_string {
            if self.escape {
                if self.reading_key && self.key_buf.len() < 64 {
                    self.key_buf.push(b);
                }
                self.escape = false;
                return;
            }
            if b == b'\\' {
                self.escape = true;
                return;
            }
            if b == b'"' {
                self.in_string = false;
                if self.reading_key {
                    self.active_key.clear();
                    self.active_key.extend_from_slice(&self.key_buf);
                    self.reading_key = false;
                } else {
                    self.expect_value = matches!(self.containers.last(), Some(JsonContainer::Array));
                }
                return;
            }
            if self.reading_key && self.key_buf.len() < 64 {
                self.key_buf.push(b);
            }
            return;
        }

        match b {
            b'{' => {
                self.containers.push(JsonContainer::Object);
                self.expect_value = false;
                self.active_key.clear();
            }
            b'[' => {
                self.containers.push(JsonContainer::Array);
                self.expect_value = true;
            }
            b'}' | b']' => {
                self.containers.pop();
                self.expect_value = matches!(self.containers.last(), Some(JsonContainer::Array));
                if !self.expect_value {
                    self.active_key.clear();
                }
            }
            b':' => {
                self.expect_value = true;
            }
            b',' => {
                if matches!(self.containers.last(), Some(JsonContainer::Array)) {
                    // Array elements are always values, never object keys.
                    self.expect_value = true;
                } else {
                    self.expect_value = false;
                    self.active_key.clear();
                }
            }
            b'"' => {
                self.in_string = true;
                self.escape = false;
                self.reading_key =
                    !self.expect_value && matches!(self.containers.last(), Some(JsonContainer::Object));
                if self.reading_key {
                    self.key_buf.clear();
                }
            }
            _ => {}
        }
    }

    /// Current active JSON field name (empty outside an object property).
    pub fn active_key_str(&self) -> Option<&str> {
        std::str::from_utf8(&self.active_key).ok()
    }

    /// Classify the current decode cursor for regional `blk.40` MTP verification.
    /// Only a top-level object's `"inner_thought"` string body returns `InnerThoughtValue`.
    pub fn region(&self) -> crate::sampler::DecodeFieldRegion {
        if self.in_string && !self.reading_key && self.expect_value {
            if self.containers.as_slice() == [JsonContainer::Object]
                && self.active_key.as_slice() == b"inner_thought"
            {
                return crate::sampler::DecodeFieldRegion::InnerThoughtValue;
            }
            return crate::sampler::DecodeFieldRegion::UserVisibleValue;
        }
        crate::sampler::DecodeFieldRegion::Structural
    }

    /// True ONLY inside natural-language text string values where Adaptive-LATB foreign-script
    /// suppression is semantically valid; strictly `false` on JSON keys, structure, and enum
    /// fields such as `"body"` / `"mood"` / `"action"`.
    pub fn allows_latb_suppression(&self) -> bool {
        if !self.in_string || self.reading_key || !self.expect_value {
            return false;
        }
        matches!(
            self.active_key.as_slice(),
            b"inner_thought" | b"voice" | b"voice_kana" | b"text" | b"interpretation" | b"reply" | b"thought"
        )
    }

    /// Returns `true` ONLY if the cursor is currently inside top-level `"inner_thought"` AND
    /// consuming every byte of `token_bytes` keeps the cursor strictly inside `"inner_thought"`
    /// without ever closing the string (guards against cross-quote BPE tokens such as `","voice":"`).
    pub fn token_stays_strictly_inside_inner_thought(&self, token_bytes: &[u8]) -> bool {
        if self.region() != crate::sampler::DecodeFieldRegion::InnerThoughtValue {
            return false;
        }
        let mut probe = self.clone();
        for &b in token_bytes {
            probe.advance_byte(b);
            if probe.region() != crate::sampler::DecodeFieldRegion::InnerThoughtValue {
                return false;
            }
        }
        true
    }

    /// Compute the safe effective `DecodeFieldRegion` for verifying a multi-byte BPE `draft_bytes`:
    /// any draft token that exits or closes `"inner_thought"` is downgraded to `Structural` so
    /// 100% strict lossless Leviathan verification protects the JSON boundary.
    pub fn effective_mtp_region(&self, draft_bytes: &[u8]) -> crate::sampler::DecodeFieldRegion {
        let cur = self.region();
        if cur == crate::sampler::DecodeFieldRegion::InnerThoughtValue
            && !self.token_stays_strictly_inside_inner_thought(draft_bytes)
        {
            return crate::sampler::DecodeFieldRegion::Structural;
        }
        cur
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::{sample_token, SamplerRng, SamplingConfig};
    use serde_json::json;

    #[test]
    fn forced_requires_unique_token_and_valid_unicode() {
        let mut fsm=JsonSchemaFsm::compile(&json!({"type":"string","maxLength":1}));
        assert!(fsm.collect_forced_tokens(&[vec![34],vec![34,65]],3).is_empty());
        assert!(fsm.advance_bytes(&[34,0xe4]));
        assert!(!fsm.advance_bytes(&[34]));
        assert_eq!(fsm.build_token_bitmask(&[vec![0xb8,0xad],vec![0xff]],None),vec![1]);
        assert!(fsm.advance_bytes(&[0xb8,0xad]));
        assert!(!fsm.advance_bytes(b"x"));
        assert!(fsm.advance_bytes(&[34]) && fsm.is_complete());
        let mut number=JsonSchemaFsm::compile(&json!({"type":"integer","minimum":120,"maximum":129}));
        assert!(!number.advance_bytes(b"2"));
        assert!(number.advance_bytes(b"12") && !number.is_complete());
        assert!(number.advance_bytes(b"9") && number.is_complete());
        let mut obj=JsonSchemaFsm::compile(&json!({"type":"object","properties":{"a":{"const":0},"b":{"const":1}}}));
        assert!(obj.advance_bytes(br#"{"b":1}"#) && obj.is_complete());
    }

    #[test]
    fn default_strings_use_runaway_guard_with_structural_array_limits() {
        let mut s = JsonSchemaFsm::compile(&json!({"type":"string"}));
        let fx = grammar_fixture();
        assert!(s.advance_bytes(format!("\"{}", fx.sample_char.repeat(crate::RUNAWAY_MAX_CHARS)).as_bytes()));
        assert!(!s.advance_bytes(fx.sample_char.as_bytes()));
        let mut s = JsonSchemaFsm::compile(&json!({"type":"string"}));
        assert!(s.advance_bytes(format!("\"{}\"", fx.sample_char.repeat(300)).as_bytes()) && s.is_complete());
        let mut a = JsonSchemaFsm::compile(&json!({"type":"array","items":{"type":"integer"}}));
        let sixteen = format!("[{}", vec!["1"; 16].join(","));
        assert!(a.advance_bytes(sixteen.as_bytes()));
        assert!(!a.advance_bytes(b",1"));
        let mut a = JsonSchemaFsm::compile(&json!({"type":"array"}));
        assert!(a.advance_bytes(format!("[\"{}\"", fx.sample_char.repeat(crate::RUNAWAY_MAX_CHARS)).as_bytes()));
        assert!(!a.advance_bytes(fx.sample_char.as_bytes()));
    }

    #[derive(serde::Deserialize)]
    struct GrammarFixtures {
        sample_char: String,
        valid_reply: String,
        too_long_reply: String,
        short_reply: String,
        greeting: String,
    }

    fn grammar_fixture() -> &'static GrammarFixtures {
        static FX: std::sync::OnceLock<GrammarFixtures> = std::sync::OnceLock::new();
        FX.get_or_init(|| {
            serde_json::from_str(include_str!("../tests/fixtures/grammar.json"))
                .expect("parse grammar fixture")
        })
    }

    fn fsm_accepts(schema: &Value, text: &str) -> bool {
        let mut fsm = JsonSchemaFsm::compile(schema);
        fsm.advance_bytes(text.as_bytes()) && fsm.is_complete()
    }

    #[test]
    fn unordered_objects_take_any_field_order_but_each_field_once() {
        let schema = json!({
            "type": "object",
            "x-unordered": true,
            "properties": {
                "a": {"type": "string", "maxLength": 8},
                "b": {"enum": ["x", "y"]},
                "c": {"type": "integer"}
            },
            "required": ["a"],
            "additionalProperties": false
        });
        for ok in [
            r#"{"a":"1"}"#,
            r#"{"a":"1","b":"x"}"#,
            r#"{"b":"y","a":"1"}"#,
            r#"{"c":3,"b":"x","a":"z"}"#,
            r#"{"a":"1", "b":"x", "c":-2}"#,
        ] {
            assert!(fsm_accepts(&schema, ok), "{ok}");
        }
        for bad in [
            "{}",
            r#"{"b":"x"}"#,
            r#"{"a":"1","a":"2"}"#,
            r#"{"a":"1","b":"z"}"#,
            r#"{"a":"1","d":1}"#,
            r#"{"a":"1""#,
            r#"{"a":"1","b":"x","c":1,"b":"y"}"#,
        ] {
            assert!(!fsm_accepts(&schema, bad), "{bad}");
        }
        // Nested enum field only allows valid values, and the closing `}` must be emitted.
        let mut fsm = JsonSchemaFsm::compile(&schema);
        assert!(fsm.advance_bytes(br#"{"b":"#));
        assert!(!fsm.can_accept_bytes(b"\"z"));
        assert!(fsm.advance_bytes(br#""y","a":"q""#));
        assert!(!fsm.is_complete());
        assert!(fsm.can_accept_bytes(b"}") && fsm.can_accept_bytes(b","));
        assert!(fsm.advance_bytes(b"}") && fsm.is_complete());
    }

    #[test]
    fn validates_required_enum_and_length() {
        let schema = json!({
            "type": "object",
            "properties": {
                "reply": { "type": "string", "minLength": 1, "maxLength": 4 },
                "mood": { "enum": ["a", "b"] }
            },
            "required": ["reply"],
            "additionalProperties": false
        });
        let fx = grammar_fixture();
        assert!(validate_against_schema(&json!({"reply": fx.valid_reply, "mood": "a"}), &schema));
        assert!(!validate_against_schema(&json!({"reply": ""}), &schema));
        assert!(!validate_against_schema(&json!({"reply": fx.too_long_reply}), &schema));
        assert!(!validate_against_schema(&json!({"mood": "a"}), &schema));
        assert!(!validate_against_schema(&json!({"reply": fx.short_reply, "extra": 1}), &schema));
        assert!(!validate_against_schema(&json!({"reply": fx.short_reply, "mood": "z"}), &schema));
    }

    #[test]
    fn validates_pattern_integer_range_and_any_of() {
        let schema = json!({
            "type": "object",
            "properties": {
                "code": { "type": "string", "x-wire-format": "lower-ascii" },
                "pause_ms": { "type": "integer", "minimum": 0, "maximum": 3000 },
                "pick": { "anyOf": [{ "type": "string" }, { "type": "integer" }] }
            },
            "required": ["code"]
        });
        assert!(validate_against_schema(&json!({"code": "abc", "pause_ms": 300, "pick": 3}), &schema));
        assert!(!validate_against_schema(&json!({"code": "ABC"}), &schema));
        assert!(!validate_against_schema(&json!({"code": "abc", "pause_ms": 9000}), &schema));
        assert!(!validate_against_schema(&json!({"code": "abc", "pick": true}), &schema));
    }

    #[test]
    fn fsm_forced_fast_forward_and_100_percent_valid_act_profile_reflect() {
        let byte_vocab: Vec<Vec<u8>> = (0..128u8).map(|b| vec![b]).collect();
        let act_schema = json!({
            "anyOf": [
                {
                    "type": "object",
                    "required": ["action", "query"],
                    "additionalProperties": false,
                    "properties": {
                        "action": { "const": "web_search" },
                        "query": { "type": "string", "minLength": 1, "maxLength": 6, "x-wire-format": "lower-ascii" }
                    }
                },
                {
                    "type": "object",
                    "required": ["action"],
                    "additionalProperties": false,
                    "properties": {
                        "action": { "const": "none" }
                    }
                }
            ]
        });
        let profile_schema = json!({
            "type": "object",
            "required": ["action", "id"],
            "additionalProperties": false,
            "properties": {
                "action": { "enum": ["add", "update", "merge"] },
                "id": { "type": "string", "x-wire-format": "profile-id", "minLength": 2, "maxLength": 5 }
            }
        });
        let reflect_schema = json!({
            "type": "object",
            "required": ["category", "when"],
            "additionalProperties": false,
            "properties": {
                "category": { "enum": ["fact", "plan", "todo"] },
                "when": { "type": "string", "x-wire-format": "local-minute" }
            }
        });

        let mut total_forced = 0usize;
        let mut total_tokens = 0usize;
        let mut rng = SamplerRng::new(20261223);
        let cfg = SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            ..Default::default()
        };

        for (name, schema) in [
            ("act", &act_schema),
            ("profile", &profile_schema),
            ("reflect", &reflect_schema),
        ] {
            for trial in 0..34 {
                if name == "reflect" && trial == 32 {
                    break; // total = 34 + 34 + 32 = 100 trials!
                }
                let mut fsm = JsonSchemaFsm::compile(schema);
                let mut out_bytes = Vec::new();
                for _step in 0..128 {
                    let forced = fsm.collect_forced_tokens(&byte_vocab, 32);
                    if !forced.is_empty() {
                        total_forced += forced.len();
                        total_tokens += forced.len();
                        for f in forced {
                            out_bytes.push(f as u8);
                        }
                        if fsm.is_complete() {
                            break;
                        }
                    }
                    let mask = fsm.build_token_bitmask(&byte_vocab, None);
                    // Random logits for unbiased stress sampling
                    let logits: Vec<f32> = (0..128).map(|_| rng.next_f32() * 4.0 - 2.0).collect();
                    let ckpt = fsm.checkpoint();
                    let tok = sample_token(&logits, &cfg, &mut rng, &[], Some(&mask)).unwrap();
                    // Verify checkpoint restore is exact
                    assert!(fsm.advance_bytes(&byte_vocab[tok as usize]));
                    if trial == 0 && out_bytes.len() == 0 {
                        let mut fsm_tmp = fsm.clone();
                        fsm_tmp.restore(&ckpt);
                        assert!(fsm_tmp.can_accept_bytes(&byte_vocab[tok as usize]));
                    }
                    out_bytes.push(tok as u8);
                    total_tokens += 1;
                    if fsm.is_complete() {
                        break;
                    }
                }
                assert!(fsm.is_complete(), "{name} trial {trial} did not finish");
                let text = String::from_utf8(out_bytes).unwrap();
                let val: Value = serde_json::from_str(&text)
                    .unwrap_or_else(|e| panic!("{name} invalid JSON {text:?}: {e}"));
                assert!(
                    validate_against_schema(&val, schema),
                    "{name} schema violation: {text}"
                );
            }
        }
        assert!(total_forced > 0, "Forced-Token Fast-Forward must activate on JSON skeletons");
        assert_eq!(total_forced > 0, true);
        // Verify indexed fast-path matches brute-force bitmask & forced-token output identically.
        let idx = VocabByteIndex::build(&byte_vocab);
        let mut f_ref = JsonSchemaFsm::compile(&profile_schema);
        let mut f_idx = JsonSchemaFsm::compile(&profile_schema);
        let forced_ref = f_ref.collect_forced_tokens(&byte_vocab, 32);
        let forced_idx = f_idx.collect_forced_tokens_indexed(&byte_vocab, &idx, 32);
        assert_eq!(forced_ref, forced_idx);
        assert_eq!(
            f_ref.build_token_bitmask(&byte_vocab, None),
            f_idx.build_token_bitmask_indexed(&byte_vocab, &idx, None)
        );
        println!(
            "[P3 FSM] 100/100 valid JSON across act/profile/reflect | forced={total_forced}/{total_tokens} ({:.1}%)",
            (total_forced as f64 / total_tokens as f64) * 100.0
        );
    }

    #[test]
    fn accepts_optional_space_after_colon_and_comma_for_merged_tokens() {
        let schema = json!({
            "anyOf": [
                {
                    "type": "object",
                    "required": ["action", "args"],
                    "additionalProperties": false,
                    "properties": {
                        "action": { "const": "calculate" },
                        "args": {
                            "type": "object",
                            "required": ["expression"],
                            "additionalProperties": false,
                            "properties": {
                                "expression": { "type": "string", "minLength": 1, "maxLength": 32 }
                            }
                        },
                        "continue": { "type": "boolean" }
                    }
                },
                {
                    "type": "object",
                    "required": ["action"],
                    "additionalProperties": false,
                    "properties": {
                        "action": { "const": null }
                    }
                }
            ]
        });

        // Token-by-token formatted JSON matching Qwen4's preferred `328:" \""` & `", \""` tokens
        let mut fsm_valid = JsonSchemaFsm::compile(&schema);
        for chunk in [
            b"{\"" as &[u8],
            b"action",
            b"\":",
            b" \"",
            b"calculate",
            b"\",",
            b" \"",
            b"args",
            b"\":",
            b" {\"",
            b"expression",
            b"\":",
            b" \"",
            b"128*3",
            b"\"},",
            b" \"",
            b"continue",
            b"\":",
            b" true}",
        ] {
            assert!(
                fsm_valid.advance_bytes(chunk),
                "FSM must accept formatted chunk {:?}",
                String::from_utf8_lossy(chunk)
            );
        }
        assert!(fsm_valid.is_complete());

        // Compact JSON still works identically
        let mut fsm_compact = JsonSchemaFsm::compile(&schema);
        assert!(fsm_compact.advance_bytes(br#"{"action":"calculate","args":{"expression":"128*3"}}"#));
        assert!(fsm_compact.is_complete());

        // Double space is rejected (keeps random-logit tests bounded & prevents whitespace loops)
        let mut fsm_dbl = JsonSchemaFsm::compile(&schema);
        assert!(!fsm_dbl.advance_bytes(br#"{"action":  "calculate"}"#));

        // Array optional space after comma
        let arr_schema = json!({"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2});
        let mut fsm_arr = JsonSchemaFsm::compile(&arr_schema);
        assert!(fsm_arr.advance_bytes(b"[1, 2]") && fsm_arr.is_complete());
        let mut fsm_arr_compact = JsonSchemaFsm::compile(&arr_schema);
        assert!(fsm_arr_compact.advance_bytes(b"[1,2]") && fsm_arr_compact.is_complete());

        // Optional space before null token `" null"`
        let mut fsm_null = JsonSchemaFsm::compile(&schema);
        assert!(fsm_null.advance_bytes(br#"{"action": null}"#) && fsm_null.is_complete());
    }

    #[test]
    fn plain_string_bitmask_fast_path_is_bit_exact() {
        let schema = json!({
            "type": "object",
            "x-unordered": true,
            "properties": {
                "inner_thought": {"type": "string", "maxLength": 512},
                "reply": {"type": "string", "minLength": 2, "maxLength": 10},
            },
            "required": ["inner_thought", "reply"],
            "additionalProperties": false
        });
        let vocab: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"hello".to_vec(),
            grammar_fixture().greeting.as_bytes().to_vec(),
            vec![0xf0, 0x9f, 0x98, 0x80],
            b"\"".to_vec(),
            b"\",".to_vec(),
            b"\"}".to_vec(),
            b"\\".to_vec(),
            b"\\n".to_vec(),
            b"\n".to_vec(),
            b"a\nb".to_vec(),
            b"a\"b".to_vec(),
            b"a\\b".to_vec(),
            vec![0xE4, 0xB8],       // incomplete UTF-8 lead
            vec![0xAD],             // continuation byte
            vec![0xFF, 0xFE],       // invalid UTF-8
            b"1234567890".to_vec(), // 10 chars
            b"a".to_vec(),
        ];
        let idx = VocabByteIndex::build(&vocab);

        // Inside `inner_thought` (plenty of room, min_len=0)
        let mut fsm = JsonSchemaFsm::compile(&schema);
        assert!(fsm.advance_bytes(br#"{"inner_thought":"hi"#));
        assert_eq!(
            fsm.build_token_bitmask_indexed(&vocab, &idx, None),
            fsm.build_token_bitmask(&vocab, None),
        );

        // Mid-UTF-8 buffer must fall back cleanly and remain bit-exact
        assert!(fsm.advance_bytes(&[0xE4, 0xB8]));
        assert_eq!(
            fsm.build_token_bitmask_indexed(&vocab, &idx, None),
            fsm.build_token_bitmask(&vocab, None),
        );
        assert!(fsm.advance_bytes(&[0xAD]));
        assert_eq!(
            fsm.build_token_bitmask_indexed(&vocab, &idx, None),
            fsm.build_token_bitmask(&vocab, None),
        );

        // Inside `reply` with min_len=2 and max_len=10 (room < max_plain_chars fallback)
        assert!(fsm.advance_bytes(br#"","reply":"a"#));
        assert_eq!(
            fsm.build_token_bitmask_indexed(&vocab, &idx, None),
            fsm.build_token_bitmask(&vocab, None),
        );
        assert!(fsm.advance_bytes(b"b"));
        assert_eq!(
            fsm.build_token_bitmask_indexed(&vocab, &idx, None),
            fsm.build_token_bitmask(&vocab, None),
        );
    }

    #[test]
    fn audit_p0_2_p1_1_p2_2_p2_3_grammar_fixes() {
        // P0-2: empty schema `{}` must accept bool/int/string/array/null, never lock to `null`
        let empty_val_schema = json!({"type":"object","required":["v"],"properties":{"v":{}},"additionalProperties":false});
        for ok in [
            r#"{"v":true}"#,
            r#"{"v":42}"#,
            r#"{"v":"hi"}"#,
            r#"{"v":["a","b"]}"#,
            r#"{"v":null}"#,
        ] {
            let mut f = JsonSchemaFsm::compile(&empty_val_schema);
            assert!(f.advance_bytes(ok.as_bytes()) && f.is_complete(), "empty schema rejected {ok}");
        }

        // P1-1: x-unordered + maxProperties must not allow optional fields to starve required fields
        let unord_schema = json!({
            "type": "object",
            "x-unordered": true,
            "required": ["a", "b"],
            "maxProperties": 2,
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
                "c": {"type": "integer"}
            },
            "additionalProperties": false
        });
        let mut f_opt = JsonSchemaFsm::compile(&unord_schema);
        assert!(!f_opt.advance_bytes(br#"{"c""#), "optional field must be blocked when required fields fill maxProperties");
        let mut f_req = JsonSchemaFsm::compile(&unord_schema);
        assert!(f_req.advance_bytes(br#"{"b":1,"a":2}"#) && f_req.is_complete());

        for bad in [json!({"x-wire-format":"unknown"}), json!({"x-wire-format":1}), json!({"pattern":"obsolete"})] {
            let mut schema = bad;
            schema["type"] = json!("string");
            assert!(JsonSchemaFsm::try_compile(&schema).is_err());
            assert!(!validate_against_schema(&json!("x"), &schema));
        }

        // P2-3: long token (> PLAIN_FAST_MAX_CHARS) must not inflate max_plain_chars and remains bit-exact
        let long_tok = " ".repeat(64).into_bytes();
        let vocab = vec![b"hi".to_vec(), b"\"".to_vec(), b"}".to_vec(), long_tok];
        let idx = VocabByteIndex::build(&vocab);
        assert!(idx.max_plain_chars <= PLAIN_FAST_MAX_CHARS);
        let short_schema = json!({"type":"object","required":["s"],"properties":{"s":{"type":"string","maxLength":20}},"additionalProperties":false});
        let mut fs = JsonSchemaFsm::compile(&short_schema);
        assert!(fs.advance_bytes(br#"{"s":"a"#));
        assert_eq!(fs.build_token_bitmask_indexed(&vocab, &idx, None), fs.build_token_bitmask(&vocab, None));

        // P2-1 / P3: reject unsupported nullable (any value), oneOf, and array type explicitly
        assert!(JsonSchemaFsm::try_compile(&json!({"type": "string", "nullable": true})).is_err());
        assert!(JsonSchemaFsm::try_compile(&json!({"type": "string", "nullable": false})).is_err());
        assert!(JsonSchemaFsm::try_compile(&json!({"oneOf": [{"type": "string"}, {"type": "integer"}]})).is_err());
        assert!(JsonSchemaFsm::try_compile(&json!({"type": ["string", "null"]})).is_err());
    }

    #[test]
    fn event_ids_require_an_uppercase_e_and_ascii_digits() {
        let schema = json!({"type": "string", "x-wire-format": "event-id"});
        for (id, valid) in [
            ("E1", true), ("E832", true), ("E09", true),
            ("", false), ("E", false), ("e1", false), ("M5", false), ("P1", false),
            ("T4", false), ("E832]}", false), ("E1x", false), ("E+1", false),
        ] {
            assert_eq!(validate_against_schema(&json!(id), &schema), valid, "{id:?}");
            assert_eq!(fsm_accepts(&schema, &json!(id).to_string()), valid, "{id:?}");
        }
    }

    #[test]
    fn event_id_masks_require_a_closing_quote_before_array_delimiters() {
        let schema = json!({"type": "array", "items": {"type": "string", "x-wire-format": "event-id"}});
        let tokens = ["E", "E832", "M5", "P1", "832", "832]}", "]}", "x", "\"", "\"]", "1\"]"];
        let vocab = tokens.map(|s| s.as_bytes().to_vec());
        let index = VocabByteIndex::build(&vocab);
        let mut fsm = JsonSchemaFsm::compile(&schema);
        for (step, allowed) in [
            ("[\"", &["E", "E832"][..]),
            ("E", &["832", "1\"]"]),
            ("832", &["832", "\"", "\"]", "1\"]"]),
        ] {
            assert!(fsm.advance_bytes(step.as_bytes()));
            let mask = fsm.build_token_bitmask(&vocab, None);
            assert_eq!(fsm.build_token_bitmask_indexed(&vocab, &index, None), mask);
            for (i, token) in tokens.iter().enumerate() {
                let expected = allowed.contains(token);
                assert_eq!(fsm.can_accept_bytes(&vocab[i]), expected, "{step:?} + {token:?}");
                assert_eq!(mask[0] & (1 << i) != 0, expected, "{step:?} + {token:?}");
            }
        }
        assert!(fsm.advance_bytes(b"\"]"));
        assert!(fsm.is_complete());
    }

    #[test]
    fn typed_wire_formats_match_prefix_and_complete_validation() {
        for (kind, ok, bad) in [
            ("profile-id", "P23", "P3x"),
            ("plan-id", "T4", "P4"),
            ("video-id", "BV0123456Abz", "BV123456789_"),
            ("arithmetic", "(12+3)*4", "2A3"),
            ("local-minute", "2028-02-29T23:59", "2027-02-29T23:59"),
            ("local-minute", "2026-03-01T00:00", "2026-03-01T24:00"),
        ] {
            let schema = json!({"type": "string", "x-wire-format": kind});
            for (value, accepted) in [(ok, true), (bad, false)] {
                let mut fsm = JsonSchemaFsm::try_compile(&schema).unwrap();
                let bytes = serde_json::to_vec(&value).unwrap();
                assert_eq!(fsm.advance_bytes(&bytes) && fsm.is_complete(), accepted);
                assert_eq!(validate_against_schema(&json!(value), &schema), accepted);
            }
        }
    }

    #[test]
    fn required_order_x_key_order_utf8_min_length_and_validation_parity() {
        // 1. Exact `required` order (non-alphabetical!) for reflect, listen, and profile.
        let reflect_schema = json!({
            "type": "object",
            "required": ["items", "impression"],
            "additionalProperties": false,
            "properties": {
                "impression": {"type": "string", "minLength": 4},
                "items": {"type": "array", "items": {"type": "string"}}
            }
        });
        assert!(fsm_accepts(&reflect_schema, r#"{"items":[],"impression":"warm"}"#));
        assert!(!fsm_accepts(&reflect_schema, r#"{"impression":"warm","items":[]}"#));

        let listen_schema = json!({
            "type": "object",
            "required": ["intent", "note_kind", "action_need"],
            "additionalProperties": false,
            "properties": {
                "action_need": {"enum": ["none", "search"]},
                "intent": {"enum": ["other", "bedtime"]},
                "note_kind": {"enum": ["none", "plan"]}
            }
        });
        assert!(fsm_accepts(
            &listen_schema,
            r#"{"intent":"other","note_kind":"none","action_need":"none"}"#
        ));
        assert!(!fsm_accepts(
            &listen_schema,
            r#"{"action_need":"none","intent":"other","note_kind":"none"}"#
        ));

        let profile_merge_schema = json!({
            "type": "object",
            "required": ["action", "id", "merge_id", "facet", "content", "evidence_ids"],
            "additionalProperties": false,
            "properties": {
                "evidence_ids": {"type": "array", "minItems": 1, "items": {"type": "string", "x-wire-format": "event-id"}},
                "content": {"type": "string", "minLength": 1},
                "facet": {"enum": ["likes", "habits"]},
                "merge_id": {"type": "string", "x-wire-format": "profile-id"},
                "id": {"type": "string", "x-wire-format": "profile-id"},
                "action": {"const": "merge"}
            }
        });
        assert!(fsm_accepts(
            &profile_merge_schema,
            r#"{"action":"merge","id":"P1","merge_id":"P2","facet":"likes","content":"tea","evidence_ids":["E1"]}"#
        ));
        assert!(!fsm_accepts(
            &profile_merge_schema,
            r#"{"action":"merge","content":"tea","evidence_ids":["E1"],"facet":"likes","id":"P1","merge_id":"P2"}"#
        ));

        // 2. Interleaved `x-key-order` with optional field before required field (req_suffix lookahead).
        let interleaved = json!({
            "type": "object",
            "x-key-order": ["opt_a", "req_b", "opt_c", "req_d"],
            "required": ["req_b", "req_d"],
            "additionalProperties": false,
            "properties": {
                "opt_a": {"type": "integer"},
                "req_b": {"type": "integer"},
                "opt_c": {"type": "integer"},
                "req_d": {"type": "integer"}
            }
        });
        assert!(fsm_accepts(&interleaved, r#"{"req_b":1,"req_d":2}"#));
        assert!(fsm_accepts(&interleaved, r#"{"opt_a":0,"req_b":1,"req_d":2}"#));
        assert!(fsm_accepts(&interleaved, r#"{"opt_a":0,"req_b":1,"opt_c":3,"req_d":2}"#));
        assert!(!fsm_accepts(&interleaved, r#"{"opt_a":0}"#));
        assert!(!fsm_accepts(&interleaved, r#"{"opt_a":0,"opt_c":3}"#));
        assert!(!fsm_accepts(&interleaved, r#"{"req_b":1}"#));
        assert!(!fsm_accepts(&interleaved, r#"{"req_d":2,"req_b":1}"#));

        // 3. UTF-8 `minLength: 4` counts Unicode scalar values, not UTF-8 bytes.
        let fx = grammar_fixture();
        let utf8_min4 = json!({"type": "string", "minLength": 4});
        let three_chars = fx.sample_char.repeat(3);
        let four_chars = fx.sample_char.repeat(4);
        assert!(three_chars.len() > 4, "fixture char must be multi-byte UTF-8");
        assert!(!fsm_accepts(&utf8_min4, &serde_json::to_string(&three_chars).unwrap()));
        assert!(fsm_accepts(&utf8_min4, &serde_json::to_string(&four_chars).unwrap()));
        assert!(!validate_against_schema(&json!(three_chars), &utf8_min4));
        assert!(validate_against_schema(&json!(four_chars), &utf8_min4));

        // 4. `additionalProperties: false` without `properties`, plus object subschema validation.
        let closed_empty = json!({"type": "object", "additionalProperties": false});
        assert!(validate_against_schema(&json!({}), &closed_empty));
        assert!(!validate_against_schema(&json!({"extra": 1}), &closed_empty));

        let typed_map = json!({
            "type": "object",
            "properties": {"fixed": {"type": "string"}},
            "additionalProperties": {"type": "integer", "minimum": 1}
        });
        assert!(validate_against_schema(&json!({"fixed": "ok", "x": 3}), &typed_map));
        assert!(!validate_against_schema(&json!({"fixed": "ok", "x": 0}), &typed_map));
        assert!(!validate_against_schema(&json!({"fixed": "ok", "x": "bad"}), &typed_map));

        // 5. Reject unsatisfiable open objects (`minProperties > declared properties`) and unsupported keywords.
        assert!(JsonSchemaFsm::try_compile(&json!({
            "type": "object",
            "minProperties": 2,
            "properties": {"only_one": {"type": "integer"}}
        }))
        .is_err());
        for kw in ["not", "if", "then", "else", "allOf", "patternProperties"] {
            let mut obj = serde_json::Map::new();
            obj.insert("type".into(), json!("object"));
            obj.insert(kw.into(), json!({}));
            let bad = Value::Object(obj);
            assert!(JsonSchemaFsm::try_compile(&bad).is_err(), "compile must reject {kw}");
            assert!(!validate_against_schema(&json!({}), &bad), "validate must reject {kw}");
        }

        // 6. Discrete decimal `number` prefix reachability rejects dead-end prefixes immediately.
        let exact_15 = json!({"type": "number", "minimum": 15, "maximum": 15});
        let mut fsm15 = JsonSchemaFsm::compile(&exact_15);
        assert!(!fsm15.can_accept_bytes(b"2"), "prefix '2' cannot reach 15");
        assert!(!fsm15.can_accept_bytes(b"0"), "prefix '0' cannot reach 15");
        assert!(fsm15.advance_bytes(b"1"));
        assert!(!fsm15.is_complete());
        assert!(fsm15.advance_bytes(b"5") && fsm15.is_complete());
    }

    #[test]
    fn plain_string_mask_and_mtp_eligibility_are_exact() {
        let vocab: Vec<Vec<u8>> = vec![
            b"hello".to_vec(),      // 0: plain
            b" world".to_vec(),     // 1: plain
            b"\"".to_vec(),         // 2: quote -> disallowed
            b"a\\b".to_vec(),       // 3: backslash -> disallowed
            b"\n".to_vec(),         // 4: control -> disallowed
            vec![0xff, 0xfe],       // 5: invalid utf-8 -> disallowed
            b"!".to_vec(),          // 6: plain
        ];
        let index = VocabByteIndex::build(&vocab);
        assert!(index.is_plain_string_token(0));
        assert!(index.is_plain_string_token(1));
        assert!(!index.is_plain_string_token(2));
        assert!(!index.is_plain_string_token(3));
        assert!(!index.is_plain_string_token(4));
        assert!(!index.is_plain_string_token(5));
        assert!(index.is_plain_string_token(6));
        assert_eq!(index.plain_string_mask()[0] & 0b111_1111, 0b100_0011);

        let schema = json!({
            "type": "object",
            "required": ["reply"],
            "additionalProperties": false,
            "properties": {
                "reply": { "type": "string", "maxLength": 20 }
            }
        });
        let mut fsm = JsonSchemaFsm::try_compile(&schema).unwrap();
        assert!(!fsm.supports_plain_string_mtp(&index, 1));
        assert!(fsm.advance_bytes(b"{\"reply\":\""));
        assert!(fsm.supports_plain_string_mtp(&index, 1));
        assert!(fsm.supports_plain_string_mtp(&index, 2));
        // Approaching maxLength disables plain-string multi-token drafting cleanly.
        assert!(fsm.advance_bytes(b"1234567890123456"));
        assert!(!fsm.supports_plain_string_mtp(&index, 2));
    }

    #[test]
    fn x_no_ascii_alpha_enforced_in_fsm_bitmask_and_validator() {
        let schema = json!({
            "type": "object",
            "required": ["voice_kana"],
            "additionalProperties": false,
            "properties": {
                "voice_kana": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 64,
                    "x-no-ascii-alpha": true
                }
            }
        });
        let fx = grammar_fixture();
        // Valid: digits, punctuation, and non-ASCII text from fixture.
        for ok_val in ["123", "16-32!", fx.valid_reply.as_str(), fx.greeting.as_str()] {
            let raw = serde_json::to_string(&json!({ "voice_kana": ok_val })).unwrap();
            assert!(fsm_accepts(&schema, &raw), "FSM should accept {raw}");
            assert!(
                validate_against_schema(&json!({ "voice_kana": ok_val }), &schema),
                "validator should accept {ok_val}"
            );
        }
        // Invalid: any ASCII letters (direct or escaped) must be rejected by BOTH FSM and validator.
        for bad_raw in [
            r#"{"voice_kana":"16GB"}"#,
            r#"{"voice_kana":"OK"}"#,
            r#"{"voice_kana":"abc"}"#,
            r#"{"voice_kana":"123a"}"#,
            r#"{"voice_kana":"\u0041"}"#,
            r#"{"voice_kana":"\u0061"}"#,
        ] {
            assert!(!fsm_accepts(&schema, bad_raw), "FSM must reject {bad_raw}");
            let parsed: Value = serde_json::from_str(bad_raw).unwrap();
            assert!(
                !validate_against_schema(&parsed, &schema),
                "validator must reject {bad_raw}"
            );
        }

        // Token-masking & indexed fast-path must mask out ASCII-letter tokens while allowing digits/non-ASCII.
        let vocab: Vec<Vec<u8>> = vec![
            b"16".to_vec(),                // 0: allowed
            b"16GB".to_vec(),              // 1: disallowed (contains G, B)
            b"OK".to_vec(),                // 2: disallowed
            b"a".to_vec(),                 // 3: disallowed
            fx.valid_reply.as_bytes().to_vec(), // 4: allowed
            b"\"".to_vec(),                // 5: disallowed at len 0 (minLength=1)
        ];
        let index = VocabByteIndex::build(&vocab);
        let mut fsm = JsonSchemaFsm::compile(&schema);
        assert!(fsm.advance_bytes(br#"{"voice_kana":""#));
        assert!(
            !fsm.supports_plain_string_mtp(&index, 1),
            "x-no-ascii-alpha strings must not enable unconstrained plain-string MTP"
        );
        let mask = fsm.build_token_bitmask(&vocab, None);
        let mask_idx = fsm.build_token_bitmask_indexed(&vocab, &index, None);
        assert_eq!(mask, mask_idx, "indexed and direct bitmasks must be bit-identical");
        assert_ne!(mask[0] & (1 << 0), 0, "digits token must be allowed");
        assert_eq!(mask[0] & (1 << 1), 0, "16GB token must be masked out");
        assert_eq!(mask[0] & (1 << 2), 0, "OK token must be masked out");
        assert_eq!(mask[0] & (1 << 3), 0, "ASCII alpha token must be masked out");
        assert_ne!(mask[0] & (1 << 4), 0, "non-ASCII fixture token must be allowed");
    }

    #[test]
    fn compiled_schema_cache_is_bit_exact_across_branches_vocabs_and_max_k() {
        let schemas = vec![
            (
                "act",
                json!({
                    "anyOf": [
                        {
                            "type": "object",
                            "required": ["action", "query"],
                            "additionalProperties": false,
                            "properties": {
                                "action": { "const": "web_search" },
                                "query": { "type": "string", "minLength": 1, "maxLength": 16 }
                            }
                        },
                        {
                            "type": "object",
                            "required": ["action"],
                            "additionalProperties": false,
                            "properties": { "action": { "const": null } }
                        }
                    ]
                }),
            ),
            (
                "listen",
                json!({
                    "type": "object",
                    "required": ["intent", "urgent"],
                    "additionalProperties": false,
                    "properties": {
                        "intent": { "enum": ["chat", "sleep", "stop", "search"] },
                        "urgent": { "type": "boolean" }
                    }
                }),
            ),
            (
                "reflect",
                json!({
                    "type": "object",
                    "required": ["category", "when", "summary"],
                    "additionalProperties": false,
                    "properties": {
                        "category": { "enum": ["fact", "plan", "todo"] },
                        "when": { "type": "string", "x-wire-format": "local-minute" },
                        "summary": { "type": "string", "minLength": 1, "maxLength": 64 }
                    }
                }),
            ),
            (
                "subtitle",
                json!({
                    "type": "object",
                    "required": ["text"],
                    "additionalProperties": false,
                    "properties": {
                        "text": { "type": "string", "minLength": 1, "maxLength": 128 }
                    }
                }),
            ),
            (
                "onboarding",
                json!({
                    "type": "object",
                    "x-unordered": true,
                    "required": ["name", "confirmed"],
                    "additionalProperties": false,
                    "properties": {
                        "name": { "type": "string", "minLength": 1, "maxLength": 24 },
                        "confirmed": { "type": "boolean" },
                        "note": { "type": "string", "maxLength": 32 }
                    }
                }),
            ),
            (
                "vision",
                json!({
                    "type": "object",
                    "required": ["scene", "confidence"],
                    "additionalProperties": false,
                    "properties": {
                        "scene": { "type": "string", "minLength": 1, "maxLength": 64 },
                        "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
                    }
                }),
            ),
        ];

        let vocab_a: Vec<Vec<u8>> = (0..128u8).map(|b| vec![b]).collect();
        let mut vocab_b = vocab_a.clone();
        vocab_b.push(b"{\"text\":\"".to_vec());
        vocab_b.push(b"{\"category\":\"".to_vec());
        vocab_b.push(b"{\"scene\":\"".to_vec());
        vocab_b.push(b"{\"action\":".to_vec());
        let idx_a = VocabByteIndex::build(&vocab_a);
        let idx_b = VocabByteIndex::build(&vocab_b);
        assert_ne!(idx_a.vocab_digest(), idx_b.vocab_digest());

        for (label, schema) in &schemas {
            for (vocab, idx) in [(&vocab_a, &idx_a), (&vocab_b, &idx_b)] {
                let eos = Some((vocab.len() - 1) as u32);
                // First compile (cold or warm) and second compile (guaranteed cache hit).
                let first = JsonSchemaFsm::try_compile_cached(schema, vocab, idx).unwrap();
                let second = JsonSchemaFsm::try_compile_cached(schema, vocab, idx).unwrap();
                let uncached = JsonSchemaFsm::try_compile_uncached(schema).unwrap();
                assert!(
                    std::sync::Arc::ptr_eq(&first.nodes, &second.nodes),
                    "{label}: repeated compilation must share Arc<[CompiledNode]>"
                );

                // Root bitmask parity (with and without EOS).
                for eos_opt in [None, eos] {
                    assert_eq!(
                        first.build_token_bitmask_indexed(vocab, idx, eos_opt),
                        uncached.build_token_bitmask_indexed(vocab, idx, eos_opt),
                        "{label}: root bitmask mismatch"
                    );
                    assert_eq!(
                        second.build_token_bitmask_indexed(vocab, idx, eos_opt),
                        uncached.build_token_bitmask(vocab, eos_opt),
                        "{label}: cached root bitmask vs brute force mismatch"
                    );
                }

                // Forced-token fast-forward + post-forced bitmask parity across multiple max_k limits.
                for max_k in [0usize, 1, 2, 4, 32, 128] {
                    let mut f_cached = JsonSchemaFsm::try_compile(schema).unwrap();
                    let mut f_uncached = JsonSchemaFsm::try_compile_uncached(schema).unwrap();
                    let ckpt = f_cached.checkpoint();
                    let forced_c = f_cached.collect_forced_tokens_indexed(vocab, idx, max_k);
                    let forced_u = f_uncached.collect_forced_tokens_indexed(vocab, idx, max_k);
                    assert_eq!(forced_c, forced_u, "{label}: forced tokens mismatch for max_k={max_k}");
                    assert_eq!(
                        f_cached.build_token_bitmask_indexed(vocab, idx, eos),
                        f_uncached.build_token_bitmask_indexed(vocab, idx, eos),
                        "{label}: post-forced bitmask mismatch for max_k={max_k}"
                    );
                    // Checkpoint rollback back to Root must reproduce identical forced tokens & mask.
                    f_cached.restore(&ckpt);
                    assert_eq!(f_cached.collect_forced_tokens_indexed(vocab, idx, max_k), forced_u);
                    assert_eq!(
                        f_cached.build_token_bitmask_indexed(vocab, idx, eos),
                        f_uncached.build_token_bitmask_indexed(vocab, idx, eos),
                    );
                }
            }
        }
        let (schema_entries, vocab_entries) = compiled_schema_cache_stats();
        assert!(schema_entries >= schemas.len());
        assert!(vocab_entries >= schemas.len() * 2);
    }

    #[test]
    fn compiled_schema_cache_survives_fifo_eviction_and_cross_vocab_post_forced_lookup() {
        let target = json!({
            "type": "object",
            "required": ["evict_probe_key"],
            "additionalProperties": false,
            "properties": {
                "evict_probe_key": { "enum": ["alpha", "beta"] }
            }
        });
        let vocab_a: Vec<Vec<u8>> = (0..128u8).map(|b| vec![b]).collect();
        let mut vocab_b = vocab_a.clone();
        vocab_b.push(b"{\"evict_probe_key\":\"".to_vec());
        let idx_a = VocabByteIndex::build(&vocab_a);
        let idx_b = VocabByteIndex::build(&vocab_b);

        // Compile target and advance to PostInitialForced under vocab_a.
        let mut fsm_a = JsonSchemaFsm::try_compile(&target).unwrap();
        let mut uncached_a = JsonSchemaFsm::try_compile_uncached(&target).unwrap();
        let forced_a = fsm_a.collect_forced_tokens_indexed(&vocab_a, &idx_a, 64);
        let forced_a_ref = uncached_a.collect_forced_tokens_indexed(&vocab_a, &idx_a, 64);
        assert_eq!(forced_a, forced_a_ref);
        assert!(!forced_a.is_empty());

        // Push >256 unique schemas so `schema_cache()` FIFO-evicts `target`.
        for i in 0..280usize {
            let filler = json!({
                "type": "object",
                "required": [format!("filler_k_{i}")],
                "additionalProperties": false,
                "properties": {
                    format!("filler_k_{i}"): { "type": "boolean" }
                }
            });
            let _ = JsonSchemaFsm::try_compile(&filler).unwrap();
        }

        // Cross-vocab bitmask lookup on `fsm_a` (PostInitialForced(digest_a)) using `vocab_b`
        // must NOT alias or poison `vocab_b`'s cached post-forced mask.
        let cross_mask = fsm_a.build_token_bitmask_indexed(&vocab_b, &idx_b, None);
        let cross_ref = uncached_a.build_token_bitmask_indexed(&vocab_b, &idx_b, None);
        assert_eq!(cross_mask, cross_ref, "cross-vocab PostInitialForced mask mismatch");

        // Fresh compile of `target` must still reproduce exact forced tokens & masks for BOTH vocabs.
        for (vocab, idx) in [(&vocab_a, &idx_a), (&vocab_b, &idx_b)] {
            let mut fresh = JsonSchemaFsm::try_compile(&target).unwrap();
            let mut ref_fsm = JsonSchemaFsm::try_compile_uncached(&target).unwrap();
            assert_eq!(
                fresh.collect_forced_tokens_indexed(vocab, idx, 64),
                ref_fsm.collect_forced_tokens_indexed(vocab, idx, 64),
                "vocab_schema_cache was poisoned after FIFO eviction"
            );
            assert_eq!(
                fresh.build_token_bitmask_indexed(vocab, idx, None),
                ref_fsm.build_token_bitmask_indexed(vocab, idx, None),
                "post-forced bitmask mismatch after FIFO eviction"
            );
        }
    }

    #[test]
    fn json_field_region_tracker_distinguishes_inner_thought_and_supports_rollback() {
        use crate::sampler::DecodeFieldRegion;

        let mut tr = JsonFieldRegionTracker::new();
        assert_eq!(tr.region(), DecodeFieldRegion::Structural);

        tr.advance_bytes(br#"{"inner_thought":""#);
        assert_eq!(tr.active_key_str(), Some("inner_thought"));
        assert_eq!(tr.region(), DecodeFieldRegion::InnerThoughtValue);

        let ckpt = tr.checkpoint();
        // Escaped quotes inside inner_thought must NOT exit the string early.
        tr.advance_bytes(br#"brief \"quote\" check"#);
        assert_eq!(tr.region(), DecodeFieldRegion::InnerThoughtValue);

        // Close inner_thought and enter user-visible voice field.
        tr.advance_bytes(br#"","voice":""#);
        assert_eq!(tr.active_key_str(), Some("voice"));
        assert_eq!(tr.region(), DecodeFieldRegion::UserVisibleValue);

        tr.advance_bytes(br#"hello","voice_kana":""#);
        assert_eq!(tr.active_key_str(), Some("voice_kana"));
        assert_eq!(tr.region(), DecodeFieldRegion::UserVisibleValue);

        tr.advance_bytes(br#"kana","body":{"pose":""#);
        assert_eq!(tr.active_key_str(), Some("pose"));
        assert_eq!(tr.region(), DecodeFieldRegion::UserVisibleValue);

        // Rollback to inner_thought checkpoint restores exact state for MTP reject recovery.
        tr.restore(&ckpt);
        assert_eq!(tr.active_key_str(), Some("inner_thought"));
        assert_eq!(tr.region(), DecodeFieldRegion::InnerThoughtValue);
        assert!(tr.allows_latb_suppression());

        // Cross-quote BPE token guard inside inner_thought:
        assert!(tr.token_stays_strictly_inside_inner_thought(b"plain thought"));
        assert!(tr.token_stays_strictly_inside_inner_thought(br#"escaped \"quote\""#));
        assert!(!tr.token_stays_strictly_inside_inner_thought(br#"","voice":""#));
        assert_eq!(
            tr.effective_mtp_region(br#"","voice":""#),
            DecodeFieldRegion::Structural
        );
        // Cross-token escape: previous token ends with `\`, next token starts with `"` (escaped quote!)
        let mut tr_esc = tr.clone();
        tr_esc.advance_bytes(br#"end\"#);
        assert!(tr_esc.token_stays_strictly_inside_inner_thought(br#""still_inside"#));
        // Followed by real closing quote:
        assert!(!tr_esc.token_stays_strictly_inside_inner_thought(br#""close""#));
    }

    #[test]
    fn json_field_region_tracker_handles_arrays_nested_objects_and_latb_gating() {
        use crate::sampler::DecodeFieldRegion;

        // 1. Array of strings must NOT corrupt key/value state or misclassify elements as keys.
        let mut tr = JsonFieldRegionTracker::new();
        tr.advance_bytes(br#"{"tags":["a","b"],"#);
        assert_eq!(tr.region(), DecodeFieldRegion::Structural);
        assert!(!tr.allows_latb_suppression());

        // Inside array string element: UserVisibleValue, active_key remains "tags" (not LATB text).
        let mut tr_arr = JsonFieldRegionTracker::new();
        tr_arr.advance_bytes(br#"{"tags":["first","sec"#);
        assert_eq!(tr_arr.active_key_str(), Some("tags"));
        assert_eq!(tr_arr.region(), DecodeFieldRegion::UserVisibleValue);
        assert!(!tr_arr.allows_latb_suppression());

        // After closing array, next top-level "inner_thought" is recognized properly.
        tr.advance_bytes(br#""inner_thought":"ok"#);
        assert_eq!(tr.region(), DecodeFieldRegion::InnerThoughtValue);
        assert!(tr.allows_latb_suppression());

        // 2. Nested object with same-named "inner_thought" MUST NOT trigger InnerThoughtValue!
        let mut tr_nest = JsonFieldRegionTracker::new();
        tr_nest.advance_bytes(br#"{"meta":{"inner_thought":"nested"#);
        assert_eq!(tr_nest.active_key_str(), Some("inner_thought"));
        assert_eq!(tr_nest.region(), DecodeFieldRegion::UserVisibleValue);

        // Exiting nested object restores depth 1 so top-level "inner_thought" works cleanly.
        tr_nest.advance_bytes(br#""},"inner_thought":"top"#);
        assert_eq!(tr_nest.region(), DecodeFieldRegion::InnerThoughtValue);

        // 3. LATB gating: false on JSON keys and "body" enum, true on "voice"/"text".
        let mut tr_latb = JsonFieldRegionTracker::new();
        tr_latb.advance_bytes(br#"{"vo"#);
        assert!(!tr_latb.allows_latb_suppression(), "JSON key must never enable LATB");
        tr_latb.advance_bytes(br#"ice":"hi"#);
        assert!(tr_latb.allows_latb_suppression(), "voice text must enable LATB");
        tr_latb.advance_bytes(br#"","body":"smile"#);
        assert!(!tr_latb.allows_latb_suppression(), "body enum must never enable LATB");
    }
}
