use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use thiserror::Error;

pub use wife_infer::RUNAWAY_MAX_TOKENS;

pub const GO_ON: &str = "go_on";

/// Temporary per-turn signals produced by Listen. Permanent requirements only write via Settings.
#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TurnSignals {
    pub quiet: bool,
    pub resume_voice: bool,
    pub left: bool,
    pub he_sleeps: bool,
    pub she_sleeps: bool,
    pub intervention: Option<bool>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecoderConfig {
    pub quiet: bool,
    pub mobile: bool,
    pub allow_trailing_body: bool,
    pub allow_follow: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlushMode {
    Streaming,
    Final,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpeechContractOptions {
    pub mobile: bool,
    pub allow_body: bool,
    pub body_limits: BodyLimits,
}

/// Separate audio and visual perception models may enclose their response
/// in a Markdown JSON block. Their envelope never enters the dialogue decoder.
pub fn sensor_object(raw: &str) -> Option<Value> {
    let mut content = raw.trim();
    if let Some(marked) = content.strip_prefix("```") {
        let (format, body) = marked.split_once('\n')?;
        let fmt = format.trim().trim_end_matches('\r');
        if !fmt.is_empty() && !fmt.eq_ignore_ascii_case("json") {
            return None;
        }
        content = body.trim().strip_suffix("```").unwrap_or(body).trim();
    }
    parse_unique_json_object(content).ok()
}

/// Model task output must be one verbatim object under the same wire rules as speech.
pub fn task_object(raw: &str) -> Option<Value> {
    if !is_compact_target(raw) {
        return None;
    }
    parse_unique_json_object(raw).ok()
}

/// Check the wire layout without editing an answer or interpreting its language.
pub fn is_compact_target(raw: &str) -> bool {
    if raw.chars().count() > RUNAWAY_MAX_CHARS { return false; }
    if !raw.starts_with('{') || !raw.ends_with('}') { return false; }
    let (mut quoted, mut escaped, mut space_allowed) = (false, false, false);
    for c in raw.chars() {
        if matches!(c as u32, 10 | 13 | 0x85 | 0x2028 | 0x2029) { return false; }
        if quoted {
            if escaped { escaped = false; }
            else if c == '\\' { escaped = true; }
            else if c == '"' { quoted = false; }
        } else {
            if c == '"' { quoted = true; }
            if c.is_ascii_whitespace() && !(space_allowed && c == ' ') { return false; }
            space_allowed = matches!(c, ',' | ':');
        }
    }
    !quoted
}

/// Recursively verifies that no JSON object contains duplicate keys.
pub fn parse_unique_json_object(content: &str) -> Result<Value, ProtocolError> {
    struct UniqueValue;
    impl<'de> serde::de::Visitor<'de> for UniqueValue {
        type Value = Value;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a JSON value without duplicate keys")
        }
        fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Value, E> {
            Ok(Value::Bool(v))
        }
        fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Value, E> {
            Ok(Value::Number(v.into()))
        }
        fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Value, E> {
            Ok(Value::Number(v.into()))
        }
        fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Value, E> {
            serde_json::Number::from_f64(v)
                .map(Value::Number)
                .ok_or_else(|| E::custom("invalid float"))
        }
        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Value, E> {
            Ok(Value::String(v.to_owned()))
        }
        fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Value, E> {
            Ok(Value::String(v))
        }
        fn visit_unit<E: serde::de::Error>(self) -> Result<Value, E> {
            Ok(Value::Null)
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
            let mut out = Vec::new();
            while let Some(elem) = seq.next_element_seed(UniqueSeed)? {
                out.push(elem);
            }
            Ok(Value::Array(out))
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut input: A) -> Result<Value, A::Error> {
            let mut object = Map::new();
            while let Some(key) = input.next_key::<String>()? {
                let val = input.next_value_seed(UniqueSeed)?;
                if object.insert(key.clone(), val).is_some() {
                    return Err(serde::de::Error::custom(format!("duplicate key: {key}")));
                }
            }
            Ok(Value::Object(object))
        }
    }
    struct UniqueSeed;
    impl<'de> serde::de::DeserializeSeed<'de> for UniqueSeed {
        type Value = Value;
        fn deserialize<D: serde::Deserializer<'de>>(self, de: D) -> Result<Value, D::Error> {
            de.deserialize_any(UniqueValue)
        }
    }
    let mut de = serde_json::Deserializer::from_str(content);
    let val = serde::Deserializer::deserialize_map(&mut de, UniqueValue)
        .map_err(|e| ProtocolError(format!("invalid json: {e}")))?;
    de.end()
        .map_err(|e| ProtocolError(format!("invalid json: {e}")))?;
    Ok(val)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrailingKind {
    None,
    ThinkTag,
    DuplicateObject,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechEnvelope<'a> {
    pub json: &'a str,
    pub had_fence: bool,
    pub trailing: TrailingKind,
}

/// Extracts the first top-level JSON object from raw model output and records fence/trailing anomalies (rejects leading prose or `<think>`).
pub fn extract_speech_envelope(raw: &str) -> Result<SpeechEnvelope<'_>, ProtocolError> {
    let mut s = raw.trim_start_matches([' ', '\t', '\r', '\n']);
    if s.is_empty() {
        return Err(ProtocolError("empty output".into()));
    }
    let mut had_fence = false;
    if let Some(after_ticks) = s.strip_prefix("```") {
        let Some(nl) = after_ticks.find('\n') else {
            return Err(ProtocolError("incomplete code fence".into()));
        };
        let lang = after_ticks[..nl].trim().trim_end_matches('\r');
        if !lang.is_empty() && !lang.eq_ignore_ascii_case("json") {
            return Err(ProtocolError(format!("unsupported code fence language: {lang}")));
        }
        had_fence = true;
        s = after_ticks[nl + 1..].trim_start_matches([' ', '\t', '\r', '\n']);
    }
    if contains_prefix_think_tag(s) {
        return Err(ProtocolError("unexpected native <think> tag".into()));
    }
    if !s.starts_with('{') {
        let snippet: String = s.chars().take(20).collect();
        return Err(ProtocolError(format!("unexpected output near {snippet:?}")));
    }

    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    let mut end_idx = None;
    for (i, c) in s.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    end_idx = Some(i + c.len_utf8());
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(end) = end_idx else {
        return Err(ProtocolError("incomplete JSON object".into()));
    };
    let json_slice = &s[..end];
    let mut after = s[end..].trim();
    if had_fence {
        if let Some(rest) = after.strip_prefix("```") {
            after = rest.trim();
        }
    }
    let trailing = if after.is_empty() {
        TrailingKind::None
    } else if contains_native_think_tag(after) {
        TrailingKind::ThinkTag
    } else if after.starts_with('{') {
        TrailingKind::DuplicateObject
    } else {
        TrailingKind::Other
    };
    Ok(SpeechEnvelope {
        json: json_slice,
        had_fence,
        trailing,
    })
}

/// Streaming top-level JSON object boundary detector (shared by SSE and Speech decoding):
/// skips an optional opening ` ```json\n ` / ` ```\n ` fence and closes immediately after the matching top-level `}`.
#[derive(Debug, Default, Clone)]
pub struct JsonObjectBoundary {
    lead_buf: String,
    in_fence_header: bool,
    started: bool,
    depth: usize,
    in_str: bool,
    escaped: bool,
    closed: bool,
    had_fence: bool,
}

impl JsonObjectBoundary {
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    pub fn had_fence(&self) -> bool {
        self.had_fence
    }

    /// Feeds a chunk of text; if the top-level object closes within this chunk, returns the byte offset right after the closing `}`.
    pub fn feed(&mut self, piece: &str) -> Option<usize> {
        if self.closed {
            return Some(0);
        }
        for (i, c) in piece.char_indices() {
            if !self.started {
                if self.in_fence_header {
                    if c == '\n' {
                        self.in_fence_header = false;
                        self.lead_buf.clear();
                    }
                    continue;
                }
                if self.lead_buf.is_empty() && matches!(c, ' ' | '\t' | '\r' | '\n') {
                    continue;
                }
                if c == '{' && self.lead_buf.is_empty() {
                    self.started = true;
                    self.depth = 1;
                    continue;
                }
                if c == '`' && self.lead_buf.len() < 3 && self.lead_buf.chars().all(|x| x == '`') {
                    self.lead_buf.push('`');
                    if self.lead_buf == "```" {
                        self.had_fence = true;
                        self.in_fence_header = true;
                    }
                    continue;
                }
                // When non-whitespace precedes the first `{`, still close on that `{` (strict validity is enforced by the decoder / task_object).
                if c == '{' {
                    self.started = true;
                    self.depth = 1;
                    continue;
                }
                self.lead_buf.push(c);
                continue;
            }
            if self.in_str {
                if self.escaped {
                    self.escaped = false;
                } else if c == '\\' {
                    self.escaped = true;
                } else if c == '"' {
                    self.in_str = false;
                }
                continue;
            }
            match c {
                '"' => self.in_str = true,
                '{' => self.depth += 1,
                '}' => {
                    self.depth = self.depth.saturating_sub(1);
                    if self.depth == 0 {
                        self.closed = true;
                        return Some(i + c.len_utf8());
                    }
                }
                _ => {}
            }
        }
        None
    }
}

pub const FOLLOW_BEAT: &str = "follow_beat";
pub const VOICE: &str = "voice";
pub const VOICE_KANA: &str = "voice_kana";
pub const PAUSE_MS: (i64, i64) = (800, 1600);

pub use crate::core_types::capability::{
    BodyCapabilityGate, AUDIO_HAND_ACTS, AUDIO_INTIMATE_HEADS, CONTACTS, DAILY_SAFE_HEADS,
    DOLL_SAFE_HEADS, HANDS, HAND_ACTS, HEADS, LRS, MOODS, ORALS, PACES, PURSUES, SAFE_MOODS,
    SAFE_TONES, SECTORS, TONES,
};

/// Unified body-capability boundary for the turn: drives visible prompt enums, JSON Schema, runtime admission, and `wife-render` phase-1 redline checks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BodyLimits {
    pub doll_carrier: bool,
    pub audio_intimate: bool,
    pub doll_height_restricted: bool,
    pub first_meeting: bool,
}

impl BodyLimits {
    pub fn gate(&self) -> BodyCapabilityGate {
        BodyCapabilityGate::from_flags(crate::core_types::capability::BodyGateFlags {
            doll_carrier: self.doll_carrier,
            audio_intimate: self.audio_intimate,
            doll_height_restricted: self.doll_height_restricted,
            first_meeting: self.first_meeting,
        })
    }

    pub fn allows_key(&self, key: &str) -> bool {
        self.gate().allows_key(key)
    }

    pub fn allowed_heads(&self) -> Vec<&'static str> {
        self.gate().allowed_heads()
    }

    pub fn allowed_hands(&self) -> Vec<&'static str> {
        self.gate().allowed_hands()
    }

    pub fn allowed_hand_acts(&self) -> Vec<&'static str> {
        self.gate().allowed_hand_acts()
    }

    pub fn allowed_orals(&self) -> Vec<&'static str> {
        self.gate().allowed_orals()
    }

    pub fn allowed_contacts(&self) -> Vec<&'static str> {
        self.gate().allowed_contacts()
    }

    pub fn allowed_tones(&self) -> Vec<&'static str> {
        self.gate().allowed_tones()
    }

    pub fn allowed_moods(&self) -> Vec<&'static str> {
        self.gate().allowed_moods()
    }

    pub fn allowed_paces(&self) -> Vec<&'static str> {
        self.gate().allowed_paces()
    }

    pub fn allowed_pursues(&self) -> Vec<&'static str> {
        self.gate().allowed_pursues()
    }

    /// Phase 1: atomically validates hard redlines on the raw `body` request via `BodyCapabilityGate` before any physics solver runs.
    pub fn validate_raw_request(&self, body: &Map<String, Value>) -> Result<(), ProtocolError> {
        self.gate().validate_raw_request(body).map_err(ProtocolError)
    }
}

fn is_protocol_letter(c: char) -> bool {
    c.is_alphanumeric()
}

/// Export the exact character classes used by the decoder, independent of
/// the Unicode version embedded in the training interpreter.
pub fn speech_character_classes() -> Value {
    fn points(test: fn(char) -> bool) -> Vec<u32> {
        (0..=char::MAX as u32).filter_map(char::from_u32)
            .filter(|&c| test(c)).map(u32::from).collect()
    }
    let mut letters = Vec::new();
    let mut active = false;
    for cp in 0..=char::MAX as u32 + 1 {
        let next = char::from_u32(cp).is_some_and(is_protocol_letter);
        if next != active {
            letters.push(cp);
            active = next;
        }
    }
    json!({
        "letter_boundaries": letters,
        "whitespace": points(char::is_whitespace),
    })
}
pub use wife_infer::RUNAWAY_MAX_CHARS;

/// Deterministic structural non-empty check on model-produced Japanese `voice`.
pub fn is_valid_voice_for_language(voice: &str, _primary_language: &str) -> bool {
    let trimmed = voice.trim();
    !trimmed.is_empty() && trimmed.chars().any(is_protocol_letter)
}

/// A double beat uses the same structural test in every spoken language.
pub fn is_first_beat(text: &str) -> bool {
    !text.is_empty()
        && text.trim() == text
        && text.chars().count() <= RUNAWAY_MAX_CHARS
        && text.chars().any(is_protocol_letter)
        && !text.chars().any(|c| matches!(c as u32, 10 | 13 | 0x85 | 0x2028 | 0x2029))
        && !contains_native_think_tag(text)
}

#[derive(Debug, Error)]
#[error("{0}")]
pub struct ProtocolError(pub String);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Control {
    pub speak: bool,
    pub strategy: String,
    pub tts_emotion: String,
    /// Voice weights obtained from character state for this turn; not requested from the model.
    #[serde(skip)]
    pub voice_layers: Vec<(String, f64)>,
    pub reminds: Vec<String>,
}

impl Default for Control {
    fn default() -> Self {
        Self {
            speak: true,
            strategy: "gentle_companionship".into(),
            tts_emotion: "general".into(),
            voice_layers: Vec::new(),
            reminds: Vec::new(),
        }
    }
}

impl Control {
    pub fn voice_emotion(&self) -> &str {
        if self.tts_emotion.is_empty() {
            "general"
        } else {
            &self.tts_emotion
        }
    }
}

pub fn contains_native_think_tag(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.contains("<think>") || lower.contains("</think>")
}

fn contains_prefix_think_tag(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.starts_with("<think>") || lower.starts_with("</think>")
}

/// Returns the byte length of any trailing incomplete prefix of `<think>` / `</think>` to avoid streaming partial tags to TTS before the full tag arrives.
fn pending_think_prefix_len(s: &str) -> usize {
    const TAGS: [&str; 2] = ["<think>", "</think>"];
    let lower = s.to_ascii_lowercase();
    let max_check = lower.len().min(7);
    for len in (1..=max_check).rev() {
        if !lower.is_char_boundary(lower.len() - len) {
            continue;
        }
        let suffix = &lower[lower.len() - len..];
        if TAGS.iter().any(|t| t.starts_with(suffix)) {
            return len;
        }
    }
    0
}

pub fn parse_thought_field(key: &str, raw: &str) -> Result<String, ProtocolError> {
    if contains_native_think_tag(raw) {
        return Err(ProtocolError(
            "thought must not contain native <think> tags".into(),
        ));
    }
    let cleaned = raw.trim();
    if cleaned.is_empty() {
        return Err(ProtocolError(format!("{key} must not be empty")));
    }
    if cleaned != raw || raw.chars().count() > RUNAWAY_MAX_CHARS {
        return Err(ProtocolError(format!("invalid {key} extent")));
    }
    Ok(raw.to_owned())
}

fn is_cjk_ideograph(ch: char) -> bool {
    let cp = ch as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x2A6DF).contains(&cp)
        || (0x2A700..=0x2EBEF).contains(&cp)
        || (0x2F800..=0x2FA1F).contains(&cp)
        || (0x30000..=0x323AF).contains(&cp)
        || cp == 0x3005
}

pub fn parse_voice_kana_field(raw: &str) -> Result<String, ProtocolError> {
    if contains_native_think_tag(raw) {
        return Err(ProtocolError(
            "voice_kana must not contain native <think> tags".into(),
        ));
    }
    if raw.bytes().any(|b| b.is_ascii_alphabetic()) {
        return Err(ProtocolError(
            "voice_kana must not contain ASCII letters".into(),
        ));
    }
    if raw.chars().any(is_cjk_ideograph) {
        return Err(ProtocolError(
            "voice_kana must not contain CJK kanji".into(),
        ));
    }
    let cleaned = raw.trim();
    if cleaned.is_empty() || !cleaned.chars().any(is_protocol_letter) {
        return Err(ProtocolError("voice_kana must not be empty".into()));
    }
    if cleaned != raw || raw.chars().count() > RUNAWAY_MAX_CHARS {
        return Err(ProtocolError("invalid voice_kana extent".into()));
    }
    Ok(raw.to_owned())
}

/// Atomically validates `body`: any unknown key, wrong type, wrong slot, illegal enum, or empty object rejects the whole entry without partial retention.
pub fn validate_body(value: &Value, _mobile: bool) -> Result<Map<String, Value>, ProtocolError> {
    let Some(obj) = value.as_object() else {
        return Err(ProtocolError("body must be a JSON object".into()));
    };
    if obj.is_empty() {
        return Err(ProtocolError("body must not be empty".into()));
    }
    let allowed_for = |k: &str| -> Option<&[&str]> {
        match k {
            "head" => Some(HEADS),
            "lr" => Some(LRS),
            "sector" => Some(SECTORS),
            "hand" => Some(HANDS),
            "hand_act" => Some(HAND_ACTS),
            "oral" => Some(ORALS),
            "contact" => Some(CONTACTS),
            "tone" => Some(TONES),
            "mood" => Some(MOODS),
            "pace" => Some(PACES),
            "pursue" => Some(PURSUES),
            _ => None,
        }
    };
    let mut kept = Map::new();
    for (k, v) in obj {
        if k == "whisper_tail" {
            let Some(b) = v.as_bool() else {
                return Err(ProtocolError("invalid body field type: whisper_tail".into()));
            };
            kept.insert(k.clone(), Value::Bool(b));
            continue;
        }
        let Some(list) = allowed_for(k) else {
            return Err(ProtocolError(format!("invalid body field: {k}")));
        };
        let Some(s) = v.as_str() else {
            return Err(ProtocolError(format!("invalid body field type: {k}")));
        };
        if !list.contains(&s) {
            return Err(ProtocolError(format!("invalid body enum value: {k}={s}")));
        }
        kept.insert(k.clone(), Value::String(s.to_string()));
    }
    Ok(kept)
}

#[derive(Debug, Clone)]
pub enum DecoderEvent {
    InnerThought(String),
    Body(Map<String, Value>),
    Control(Control),
    Voice(String),
    VoiceEnd,
    VoiceKana(String),
    VoiceKanaAbsent,
    FollowBegin,
}

#[derive(Debug, Clone)]
pub struct DecodedResult {
    pub control: Control,
    pub voice: Option<String>,
    pub voice_kana: Option<String>,
    pub thought: Map<String, Value>,
    pub follow_beat: Option<Value>,
}

impl DecodedResult {
    /// Spoken Japanese utterance (`voice`).
    pub fn utterance(&self) -> &str {
        self.voice.as_deref().unwrap_or("")
    }

    /// Follow-beat spoken Japanese utterance (`follow_beat.voice`).
    pub fn follow_utterance(&self) -> Option<&str> {
        let fb = self.follow_beat.as_ref()?;
        fb.get(VOICE)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    /// Optional Japanese kana pronunciation override inside `follow_beat`.
    pub fn follow_voice_kana(&self) -> Option<&str> {
        let fb = self.follow_beat.as_ref()?;
        fb.get(VOICE_KANA)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Stage {
    Start,
    FenceHeader,
    KeyOrEnd,
    ExpectKey,
    ReadingKey,
    Colon,
    Value,
    VoiceString,
    AfterValue,
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveKey {
    Interpretation,
    InnerThought,
    Body,
    Voice,
    VoiceKana,
    FollowBeat,
}

pub struct Decoder {
    contract: Option<SpeechContract>,
    pub control: Control,
    raw_chars: usize,
    pub quiet: bool,
    pub mobile: bool,
    pub allow_body: bool,
    pub allow_trailing_body: bool,
    pub allow_follow: bool,
    pub allow_voice_kana: bool,
    utf8_buf: Vec<u8>,
    pub raw: String,
    pub pos: usize,
    stage: Stage,
    active_key: Option<ActiveKey>,
    pub voice: String,
    pub voice_seen: bool,
    pub voice_kana: Option<String>,
    pub voice_kana_seen: bool,
    voice_kana_decided: bool,
    utterance_seen: bool,
    control_emitted: bool,
    pub thought: Map<String, Value>,
    pending_thought: Map<String, Value>,
    pub thought_first: bool,
    order_locked: bool,
    pub thought_seen: bool,
    pub interpretation_seen: bool,
    pub inner_thought_seen: bool,
    pub body_seen: bool,
    pub body: Option<Map<String, Value>>,
    pub trailing_body: Option<Map<String, Value>>,
    pub follow_beat: Option<Value>,
    pub had_fence: bool,
    pub trailing_noise: TrailingKind,
    stream_hold: String,
    pub late: String,
}

impl Decoder {
    pub fn new(control: Control, cfg: DecoderConfig) -> Self {
        Self {
            contract: None,
            control,
            raw_chars: 0,
            quiet: cfg.quiet,
            mobile: cfg.mobile,
            allow_body: true,
            allow_trailing_body: cfg.allow_trailing_body,
            allow_follow: cfg.allow_follow,
            allow_voice_kana: true,
            utf8_buf: Vec::new(),
            raw: String::new(),
            pos: 0,
            stage: Stage::Start,
            active_key: None,
            voice: String::new(),
            voice_seen: false,
            voice_kana: None,
            voice_kana_seen: false,
            voice_kana_decided: false,
            utterance_seen: false,
            control_emitted: false,
            thought: Map::new(),
            pending_thought: Map::new(),
            thought_first: false,
            order_locked: false,
            thought_seen: false,
            interpretation_seen: false,
            inner_thought_seen: false,
            body_seen: false,
            body: None,
            trailing_body: None,
            follow_beat: None,
            had_fence: false,
            trailing_noise: TrailingKind::None,
            stream_hold: String::new(),
            late: String::new(),
        }
    }

    pub fn with_allow_voice_kana(mut self, allow: bool) -> Self {
        self.allow_voice_kana = allow;
        self
    }

    pub fn with_allow_body(mut self, allow: bool) -> Self {
        self.allow_body = allow;
        self
    }

    pub fn is_done(&self) -> bool {
        self.stage == Stage::Done
    }

    pub fn reply_closed(&self) -> bool {
        self.utterance_seen
    }

    pub fn stage_name(&self) -> &'static str {
        match self.stage {
            Stage::Start => "start",
            Stage::FenceHeader => "fence_header",
            Stage::KeyOrEnd => "key_or_end",
            Stage::ExpectKey => "expect_key",
            Stage::ReadingKey => "reading_key",
            Stage::Colon => "colon",
            Stage::Value => "value",
            Stage::VoiceString => "voice",
            Stage::AfterValue => "after_value",
            Stage::Done => "done",
        }
    }

    fn skip_space(&mut self) {
        let bytes = self.raw.as_bytes();
        while self.pos < bytes.len() && matches!(bytes[self.pos], b' ' | b'\r' | b'\n' | b'\t') {
            self.pos += 1;
        }
    }

    fn fail(&mut self, msg: impl Into<String>, events: &[DecoderEvent]) -> Result<(), ProtocolError> {
        let message = msg.into();
        if self.reply_closed() && !events.is_empty() {
            self.late = message;
            return Ok(());
        }
        self.late = message.clone();
        Err(ProtocolError(message))
    }

    fn off(&mut self, events: &[DecoderEvent]) -> Result<(), ProtocolError> {
        let snippet: String = self.raw[self.pos..].chars().take(20).collect();
        self.fail(format!("unexpected output near {snippet:?}"), events)
    }

    fn parse_complete_json_string(&mut self) -> Result<Option<String>, ProtocolError> {
        self.skip_space();
        if self.pos >= self.raw.len() {
            return Ok(None);
        }
        if !self.raw[self.pos..].starts_with('"') {
            return Err(ProtocolError("expected a JSON string".into()));
        }
        let slice = &self.raw[self.pos..];
        let mut in_esc = false;
        let mut end = None;
        for (i, c) in slice.char_indices().skip(1) {
            if in_esc {
                in_esc = false;
                continue;
            }
            if c == '\\' {
                in_esc = true;
            } else if c == '"' {
                end = Some(i + 1);
                break;
            }
        }
        let Some(end_off) = end else {
            return Ok(None);
        };
        let s: String = serde_json::from_str(&slice[..end_off])
            .map_err(|e| ProtocolError(format!("invalid JSON string: {e}")))?;
        self.pos += end_off;
        Ok(Some(s))
    }

    fn parse_complete_unique_object(&mut self) -> Result<Option<Value>, ProtocolError> {
        self.skip_space();
        if self.pos >= self.raw.len() {
            return Ok(None);
        }
        let slice = &self.raw[self.pos..];
        if !slice.starts_with('{') {
            return Err(ProtocolError("expected a JSON object".into()));
        }
        let mut depth = 0usize;
        let mut in_str = false;
        let mut escaped = false;
        let mut end = None;
        for (i, c) in slice.char_indices() {
            if in_str {
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == '"' {
                    in_str = false;
                }
                continue;
            }
            match c {
                '"' => in_str = true,
                '{' => depth += 1,
                '}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        end = Some(i + c.len_utf8());
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(end_off) = end else {
            return Ok(None);
        };
        let val = parse_unique_json_object(&slice[..end_off])?;
        self.pos += end_off;
        Ok(Some(val))
    }

    fn reply_char(&mut self) -> Result<Option<(String, usize)>, ProtocolError> {
        let rem = &self.raw[self.pos..];
        let first = rem.chars().next().unwrap();
        if first != '\\' {
            return Ok(Some((first.to_string(), first.len_utf8())));
        }
        if rem.len() < 2 {
            return Ok(None);
        }
        let esc = rem.as_bytes()[1];
        if esc != b'u' {
            let slice = rem
                .get(..2)
                .ok_or_else(|| ProtocolError("invalid escape".into()))?;
            let quoted = format!("\"{slice}\"");
            let s: String = serde_json::from_str(&quoted)
                .map_err(|_| ProtocolError(format!("invalid escape {slice:?}")))?;
            return Ok(Some((s, 2)));
        }
        if rem.len() < 6 {
            return Ok(None);
        }
        let code = u16::from_str_radix(
            rem.get(2..6)
                .ok_or_else(|| ProtocolError("invalid unicode escape".into()))?,
            16,
        )
        .map_err(|_| ProtocolError("invalid unicode escape".into()))?;
        let mut width = 6usize;
        if (0xD800..=0xDBFF).contains(&code) {
            let after = &rem[6..];
            if after.is_empty() || after == "\\" {
                return Ok(None);
            }
            if after.starts_with("\\u") {
                if rem.len() < 12 {
                    return Ok(None);
                }
                let low = u16::from_str_radix(
                    rem.get(8..12)
                        .ok_or_else(|| ProtocolError("invalid surrogate escape".into()))?,
                    16,
                )
                .map_err(|_| ProtocolError("invalid surrogate escape".into()))?;
                if (0xDC00..=0xDFFF).contains(&low) {
                    width = 12;
                }
            }
        }
        let slice = &rem[..width];
        let quoted = format!("\"{slice}\"");
        let s: String = serde_json::from_str(&quoted)
            .map_err(|_| ProtocolError(format!("invalid unicode escape {slice:?}")))?;
        Ok(Some((s, width)))
    }

    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Result<Vec<DecoderEvent>, ProtocolError> {
        self.utf8_buf.extend_from_slice(bytes);
        let valid_len = match std::str::from_utf8(&self.utf8_buf) {
            Ok(s) => s.len(),
            Err(e) => {
                if e.error_len().is_some() {
                    return Err(ProtocolError("invalid utf-8 stream".into()));
                }
                e.valid_up_to()
            }
        };
        let chunk = std::str::from_utf8(&self.utf8_buf[..valid_len])
            .unwrap()
            .to_string();
        self.utf8_buf.drain(..valid_len);
        self.feed(&chunk)
    }

    fn reject_think(&mut self) -> Result<Vec<DecoderEvent>, ProtocolError> {
        self.late = "unexpected native <think> tag".into();
        Err(ProtocolError(self.late.clone()))
    }

    fn publish_thought_if_ready(&mut self) {
        if self.inner_thought_seen {
            self.thought = self.pending_thought.clone();
            self.thought_seen = !self.thought.is_empty();
        }
    }

    fn accept_key(&mut self, key: &str, events: &mut Vec<DecoderEvent>) -> Result<ActiveKey, ProtocolError> {
        if let Some(spec) = self.contract {
            // Check exact wire key order before publishing any corresponding streaming event.
            let next = match spec.beat_mode {
                BeatMode::Double => {
                    if !self.utterance_seen {
                        VOICE
                    } else if self.follow_beat.is_none()
                        && spec.allow_voice_kana
                        && !self.voice_kana_seen
                        && key == VOICE_KANA
                    {
                        VOICE_KANA
                    } else if self.follow_beat.is_none() {
                        FOLLOW_BEAT
                    } else if !self.inner_thought_seen
                        && spec.allow_body
                        && !self.body_seen
                        && key == "body"
                    {
                        "body"
                    } else if !self.inner_thought_seen {
                        "inner_thought"
                    } else {
                        return Err(ProtocolError(format!("unexpected trailing field: {key}")));
                    }
                }
                BeatMode::Silent => {
                    if !self.interpretation_seen {
                        "interpretation"
                    } else if !self.inner_thought_seen {
                        "inner_thought"
                    } else if spec.allow_body && !self.body_seen {
                        "body"
                    } else {
                        return Err(ProtocolError(format!("unexpected field in silent beat: {key}")));
                    }
                }
                BeatMode::Proactive => {
                    if !self.interpretation_seen {
                        "interpretation"
                    } else if !self.inner_thought_seen {
                        "inner_thought"
                    } else if !self.utterance_seen
                        && spec.allow_body
                        && !self.body_seen
                        && key == "body"
                    {
                        "body"
                    } else if !self.utterance_seen {
                        VOICE
                    } else if spec.allow_voice_kana && !self.voice_kana_seen && key == VOICE_KANA {
                        VOICE_KANA
                    } else {
                        return Err(ProtocolError(format!("unexpected trailing field: {key}")));
                    }
                }
                BeatMode::Single | BeatMode::Continue => {
                    if !self.inner_thought_seen {
                        "inner_thought"
                    } else if !self.utterance_seen
                        && spec.allow_body
                        && !self.body_seen
                        && key == "body"
                    {
                        "body"
                    } else if !self.utterance_seen {
                        VOICE
                    } else if spec.allow_voice_kana && !self.voice_kana_seen && key == VOICE_KANA {
                        VOICE_KANA
                    } else {
                        return Err(ProtocolError(format!("unexpected trailing field: {key}")));
                    }
                }
            };
            if key != next {
                return Err(ProtocolError(format!("expected {next}, got {key}")));
            }
        }
        let ak = match key {
            "interpretation" => {
                if self.interpretation_seen
                    || self.inner_thought_seen
                    || self.utterance_seen
                    || self.body_seen
                    || (self.order_locked && !self.thought_first)
                {
                    return Err(ProtocolError("unexpected interpretation position".into()));
                }
                self.thought_first = true;
                self.order_locked = true;
                Ok(ActiveKey::Interpretation)
            }
            "inner_thought" => {
                if self.inner_thought_seen {
                    return Err(ProtocolError("duplicate inner_thought".into()));
                }
                if !self.utterance_seen {
                    if self.body_seen || (self.order_locked && !self.thought_first) {
                        return Err(ProtocolError("inner_thought must come before body/utterance or after utterance".into()));
                    }
                    self.thought_first = true;
                    self.order_locked = true;
                } else {
                    if self.thought_first {
                        return Err(ProtocolError("duplicate thought after utterance".into()));
                    }
                    self.order_locked = true;
                }
                Ok(ActiveKey::InnerThought)
            }
            "body" => {
                if !self.allow_body {
                    return Err(ProtocolError("body is not allowed on this turn".into()));
                }
                if self.body_seen {
                    return Err(ProtocolError("duplicate body".into()));
                }
                if self.interpretation_seen && !self.inner_thought_seen {
                    return Err(ProtocolError("body must not appear between interpretation and inner_thought".into()));
                }
                if !self.thought_first && self.inner_thought_seen {
                    return Err(ProtocolError("body must not appear after trailing inner_thought".into()));
                }
                if self.utterance_seen && !self.allow_trailing_body {
                    return Err(ProtocolError("trailing body is not enabled".into()));
                }
                Ok(ActiveKey::Body)
            }
            "voice" => {
                if self.utterance_seen {
                    return Err(ProtocolError("unexpected voice field".into()));
                }
                if self.interpretation_seen && !self.inner_thought_seen {
                    return Err(ProtocolError("inner_thought must appear before voice in proactive turn".into()));
                }
                if !self.order_locked {
                    self.thought_first = false;
                    self.order_locked = true;
                }
                if !self.control_emitted {
                    events.push(DecoderEvent::Control(self.control.clone()));
                    self.control_emitted = true;
                }
                Ok(ActiveKey::Voice)
            }
            "voice_kana" => {
                if !self.allow_voice_kana
                    || !self.voice_seen
                    || self.voice_kana_seen
                    || self.follow_beat.is_some()
                    || (!self.thought_first && self.inner_thought_seen)
                {
                    return Err(ProtocolError("unexpected voice_kana field".into()));
                }
                Ok(ActiveKey::VoiceKana)
            }
            "follow_beat" => {
                if !self.allow_follow || self.follow_beat.is_some() || !self.utterance_seen || self.thought_first || self.inner_thought_seen {
                    return Err(ProtocolError("unexpected follow_beat".into()));
                }
                if self.voice_seen && self.allow_voice_kana && !self.voice_kana_decided {
                    self.voice_kana_decided = true;
                    events.push(DecoderEvent::VoiceKanaAbsent);
                }
                events.push(DecoderEvent::FollowBegin);
                Ok(ActiveKey::FollowBeat)
            }
            other => Err(ProtocolError(format!("unexpected key: {other}"))),
        }?;
        if self.voice_seen
            && self.allow_voice_kana
            && !self.voice_kana_decided
            && ak != ActiveKey::VoiceKana
        {
            self.voice_kana_decided = true;
            events.push(DecoderEvent::VoiceKanaAbsent);
        }
        Ok(ak)
    }

    fn flush_voice_stream(
        &mut self,
        mode: FlushMode,
        events: &mut Vec<DecoderEvent>,
    ) -> Result<(), ProtocolError> {
        let final_flush = mode == FlushMode::Final;
        if self.contract.is_some_and(|spec| spec.beat_mode == BeatMode::Silent) && !self.voice.is_empty() {
            self.late = "silent beat must not speak".into();
            return Err(ProtocolError(self.late.clone()));
        }
        if contains_native_think_tag(&self.stream_hold) {
            self.late = "unexpected native <think> tag".into();
            return Err(ProtocolError(self.late.clone()));
        }
        let hold_len = if final_flush {
            0
        } else {
            pending_think_prefix_len(&self.stream_hold)
        };
        let emit_len = self.stream_hold.len().saturating_sub(hold_len);
        if emit_len > 0 {
            let emit = self.stream_hold[..emit_len].to_string();
            self.stream_hold.drain(..emit_len);
            if !emit.is_empty() {
                events.push(DecoderEvent::Voice(emit));
            }
        }
        Ok(())
    }

    fn check_closing_invariants(&mut self) -> Result<(), ProtocolError> {
        if let Some(spec) = self.contract {
            if spec.beat_mode == BeatMode::Silent {
                if !self.interpretation_seen
                    || !self.inner_thought_seen
                    || !self.thought_first
                    || self.utterance_seen
                    || self.follow_beat.is_some()
                    || self.body.as_ref().is_some_and(|b| !has_independent_motion(b))
                {
                    return Err(ProtocolError("incomplete or unexpected silent beat fields".into()));
                }
                return Ok(());
            }
            if !self.inner_thought_seen || self.interpretation_seen == spec.answering
                || self.thought_first != spec.thought_first
                || self.follow_beat.is_some() != (spec.beat_mode == BeatMode::Double)
                || !spec.utterance_allowed(&self.voice, self.body.as_ref())
            {
                return Err(ProtocolError("incomplete or unexpected beat fields".into()));
            }
        }
        if !self.utterance_seen {
            if self.quiet && self.interpretation_seen && self.inner_thought_seen {
                if let Some(b) = &self.body {
                    if !has_independent_motion(b) {
                        return Err(ProtocolError("silent beat body must include independent motion".into()));
                    }
                }
                return Ok(());
            }
            return Err(ProtocolError("speaking requires a voice".into()));
        }
        if self.voice.trim().is_empty() {
            if let Some(b) = &self.body {
                if !has_independent_motion(b) {
                    return Err(ProtocolError("empty voice must not include body".into()));
                }
            } else if !self.quiet {
                return Err(ProtocolError("speaking requires a voice".into()));
            }
        }
        Ok(())
    }

    pub fn feed(&mut self, text: &str) -> Result<Vec<DecoderEvent>, ProtocolError> {
        if !self.late.is_empty() {
            return Err(ProtocolError(self.late.clone()));
        }
        self.raw_chars = self.raw_chars.saturating_add(text.chars().count());
        if self.raw_chars > RUNAWAY_MAX_CHARS {
            self.late = "model output too long".into();
            return Err(ProtocolError(self.late.clone()));
        }
        self.raw.push_str(text);
        let mut events = Vec::new();
        loop {
            match self.stage {
                Stage::Start => {
                    self.skip_space();
                    let rem = &self.raw[self.pos..];
                    if rem.is_empty() {
                        break;
                    }
                    if rem.starts_with('{') {
                        self.pos += 1;
                        self.stage = Stage::KeyOrEnd;
                        continue;
                    }
                    if rem.starts_with('`') {
                        if rem.len() < 3 {
                            if "```".starts_with(rem) {
                                break;
                            }
                            self.off(&events)?;
                            break;
                        }
                        if rem.starts_with("```") {
                            self.pos += 3;
                            self.had_fence = true;
                            self.stage = Stage::FenceHeader;
                            continue;
                        }
                        self.off(&events)?;
                        break;
                    }
                    if contains_native_think_tag(rem) {
                        return self.reject_think();
                    }
                    if rem.starts_with('<') && rem.len() < 8 {
                        let low = rem.to_ascii_lowercase();
                        if "<think>".starts_with(&low) || "</think>".starts_with(&low) {
                            break;
                        }
                    }
                    self.off(&events)?;
                    break;
                }
                Stage::FenceHeader => {
                    let rem = &self.raw[self.pos..];
                    if let Some(nl) = rem.find('\n') {
                        let lang = rem[..nl].trim().trim_end_matches('\r');
                        if !lang.is_empty() && !lang.eq_ignore_ascii_case("json") {
                            self.fail(format!("unsupported code fence language: {lang}"), &events)?;
                            break;
                        }
                        self.pos += nl + 1;
                        self.stage = Stage::Start;
                        continue;
                    }
                    if rem.len() > 24 {
                        self.off(&events)?;
                    }
                    break;
                }
                Stage::KeyOrEnd => {
                    self.skip_space();
                    let rem = &self.raw[self.pos..];
                    if rem.is_empty() {
                        break;
                    }
                    if rem.starts_with('}') {
                        self.pos += 1;
                        self.publish_thought_if_ready();
                        if let Err(e) = self.check_closing_invariants() {
                            self.fail(e.0, &events)?;
                            break;
                        }
                        if self.voice_seen && self.allow_voice_kana && !self.voice_kana_decided {
                            self.voice_kana_decided = true;
                            events.push(DecoderEvent::VoiceKanaAbsent);
                        }
                        self.stage = Stage::Done;
                        continue;
                    }
                    if rem.starts_with('"') {
                        self.stage = Stage::ReadingKey;
                        continue;
                    }
                    if contains_native_think_tag(rem) {
                        return self.reject_think();
                    }
                    self.off(&events)?;
                    break;
                }
                Stage::ExpectKey => {
                    self.skip_space();
                    let rem = &self.raw[self.pos..];
                    if rem.is_empty() {
                        break;
                    }
                    if rem.starts_with('"') {
                        self.stage = Stage::ReadingKey;
                        continue;
                    }
                    if contains_native_think_tag(rem) {
                        return self.reject_think();
                    }
                    self.off(&events)?;
                    break;
                }
                Stage::ReadingKey => {
                    let Some(key) = self.parse_complete_json_string()? else {
                        break;
                    };
                    match self.accept_key(&key, &mut events) {
                        Ok(ak) => {
                            self.active_key = Some(ak);
                            self.stage = Stage::Colon;
                        }
                        Err(e) => {
                            self.fail(e.0, &events)?;
                            break;
                        }
                    }
                }
                Stage::Colon => {
                    self.skip_space();
                    let rem = &self.raw[self.pos..];
                    if rem.is_empty() {
                        break;
                    }
                    if rem.starts_with(':') {
                        self.pos += 1;
                        self.stage = Stage::Value;
                        continue;
                    }
                    self.off(&events)?;
                    break;
                }
                Stage::Value => {
                    self.skip_space();
                    let rem = &self.raw[self.pos..];
                    if rem.is_empty() {
                        break;
                    }
                    let Some(active_key) = self.active_key else {
                        self.off(&events)?;
                        break;
                    };
                    match active_key {
                        ActiveKey::Voice => {
                            if !rem.starts_with('"') {
                                self.off(&events)?;
                                break;
                            }
                            self.pos += 1;
                            self.stream_hold.clear();
                            self.stage = Stage::VoiceString;
                        }
                        ActiveKey::Interpretation => {
                            let Some(s) = self.parse_complete_json_string()? else {
                                break;
                            };
                            let clipped = match parse_thought_field("interpretation", &s) {
                                Ok(v) => v,
                                Err(e) => {
                                    self.fail(e.0, &events)?;
                                    break;
                                }
                            };
                            self.pending_thought
                                .insert("interpretation".into(), Value::String(clipped));
                            self.interpretation_seen = true;
                            self.stage = Stage::AfterValue;
                        }
                        ActiveKey::InnerThought => {
                            let Some(s) = self.parse_complete_json_string()? else {
                                break;
                            };
                            let clipped = match parse_thought_field("inner_thought", &s) {
                                Ok(v) => v,
                                Err(e) => {
                                    self.fail(e.0, &events)?;
                                    break;
                                }
                            };
                            self.pending_thought
                                .insert("inner_thought".into(), Value::String(clipped.clone()));
                            self.inner_thought_seen = true;
                            self.publish_thought_if_ready();
                            if self.thought.contains_key("inner_thought") {
                                events.push(DecoderEvent::InnerThought(clipped));
                            }
                            self.stage = Stage::AfterValue;
                        }
                        ActiveKey::VoiceKana => {
                            let Some(s) = self.parse_complete_json_string()? else {
                                break;
                            };
                            let kana = match parse_voice_kana_field(&s) {
                                Ok(v) => v,
                                Err(e) => {
                                    self.fail(e.0, &events)?;
                                    break;
                                }
                            };
                            self.voice_kana = Some(kana.clone());
                            self.voice_kana_seen = true;
                            self.voice_kana_decided = true;
                            events.push(DecoderEvent::VoiceKana(kana));
                            self.stage = Stage::AfterValue;
                        }
                        ActiveKey::Body => {
                            let Some(val) = self.parse_complete_unique_object()? else {
                                break;
                            };
                            let b = match validate_body(&val, self.mobile) {
                                Ok(v) => v,
                                Err(e) => {
                                    self.fail(e.0, &events)?;
                                    break;
                                }
                            };
                            if let Some(spec) = self.contract {
                                if let Err(e) = spec.body_limits.validate_raw_request(&b) {
                                    self.fail(e.0, &events)?;
                                    break;
                                }
                                if spec.beat_mode == BeatMode::Silent && !has_independent_motion(&b) {
                                    self.fail("silent beat body must include independent motion", &events)?;
                                    break;
                                }
                            }
                            self.body_seen = true;
                            self.body = Some(b.clone());
                            if self.utterance_seen {
                                self.trailing_body = Some(b.clone());
                                if self.voice.trim().is_empty() && !has_independent_motion(&b) {
                                    self.fail("empty voice must not include body", &events)?;
                                    break;
                                }
                                events.push(DecoderEvent::Body(b));
                            } else {
                                // Zero-lag pre-utterance body: emit immediately when `}` closes,
                                // BEFORE the first token of `voice` arrives.
                                if !self.control_emitted
                                    && !self.contract.is_some_and(|s| s.beat_mode == BeatMode::Silent)
                                {
                                    events.push(DecoderEvent::Control(self.control.clone()));
                                    self.control_emitted = true;
                                }
                                events.push(DecoderEvent::Body(b));
                            }
                            self.stage = Stage::AfterValue;
                        }
                        ActiveKey::FollowBeat => {
                            let Some(mut val) = self.parse_complete_unique_object()? else {
                                break;
                            };
                            let pause = val.get("pause_ms").and_then(|v| v.as_i64());
                            let fb_voice = val.get(VOICE).and_then(|v| v.as_str());
                            let has_kana = val.get(VOICE_KANA).is_some();
                            if fb_voice.is_some_and(contains_native_think_tag) {
                                return self.reject_think();
                            }
                            if has_kana && !self.allow_voice_kana {
                                self.fail("invalid follow_beat", &events)?;
                                break;
                            }
                            let expected_len = if has_kana { 3 } else { 2 };
                            let valid = val.as_object().is_some_and(|o| o.len() == expected_len)
                                && pause.is_some_and(|p| (PAUSE_MS.0..=PAUSE_MS.1).contains(&p))
                                && is_first_beat(&self.voice)
                                && fb_voice.is_some_and(|s| s.chars().any(is_protocol_letter));
                            if !valid {
                                self.fail("invalid follow_beat", &events)?;
                                break;
                            }
                            if has_kana {
                                let Some(raw_kana) = val.get(VOICE_KANA).and_then(Value::as_str) else {
                                    self.fail("invalid follow_beat voice_kana", &events)?;
                                    break;
                                };
                                match parse_voice_kana_field(raw_kana) {
                                    Ok(kana) => {
                                        val[VOICE_KANA] = json!(kana);
                                    }
                                    Err(e) => {
                                        self.fail(e.0, &events)?;
                                        break;
                                    }
                                }
                            }
                            let Some(raw_voice) = val[VOICE].as_str() else {
                                self.fail("invalid follow_beat", &events)?;
                                break;
                            };
                            let v_clean = raw_voice.trim();
                            if !v_clean.is_empty() {
                                val[VOICE] = json!(v_clean);
                                self.follow_beat = Some(val);
                            }
                            self.stage = Stage::AfterValue;
                        }
                    }
                }
                Stage::VoiceString => {
                    while self.pos < self.raw.len() && !self.raw[self.pos..].starts_with('"') {
                        match self.reply_char()? {
                            None => break,
                            Some((ch, w)) => {
                                self.voice.push_str(&ch);
                                self.stream_hold.push_str(&ch);
                                self.pos += w;
                            }
                        }
                    }
                    self.flush_voice_stream(FlushMode::Streaming, &mut events)?;
                    if self.pos >= self.raw.len() || !self.raw[self.pos..].starts_with('"') {
                        break;
                    }
                    self.pos += 1;
                    self.flush_voice_stream(FlushMode::Final, &mut events)?;
                    self.voice_seen = true;
                    self.utterance_seen = true;
                    if !self.voice.trim().is_empty() {
                        events.push(DecoderEvent::VoiceEnd);
                    }
                    self.stage = Stage::AfterValue;
                }
                Stage::AfterValue => {
                    self.skip_space();
                    let rem = &self.raw[self.pos..];
                    if rem.is_empty() {
                        break;
                    }
                    if rem.starts_with('}') {
                        self.pos += 1;
                        self.publish_thought_if_ready();
                        if let Err(e) = self.check_closing_invariants() {
                            self.fail(e.0, &events)?;
                            break;
                        }
                        if self.voice_seen && self.allow_voice_kana && !self.voice_kana_decided {
                            self.voice_kana_decided = true;
                            events.push(DecoderEvent::VoiceKanaAbsent);
                        }
                        self.stage = Stage::Done;
                        continue;
                    }
                    if rem.starts_with(',') {
                        if !self.thought_first && self.inner_thought_seen {
                            self.fail("inner_thought must be the last field", &events)?;
                            break;
                        }
                        self.pos += 1;
                        self.stage = Stage::ExpectKey;
                        continue;
                    }
                    if contains_native_think_tag(rem) {
                        return self.reject_think();
                    }
                    self.off(&events)?;
                    break;
                }
                Stage::Done => {
                    // Top-level object is fully closed: streaming consumer ignores subsequent objects and records observable trailing noise.
                    let mut after = self.raw[self.pos..].trim();
                    if self.had_fence {
                        if let Some(rest) = after.strip_prefix("```") {
                            after = rest.trim();
                        }
                    }
                    if !after.is_empty() {
                        self.trailing_noise = if contains_native_think_tag(after) {
                            TrailingKind::ThinkTag
                        } else if after.starts_with('{') {
                            TrailingKind::DuplicateObject
                        } else {
                            TrailingKind::Other
                        };
                    }
                    break;
                }
            }
        }
        Ok(events)
    }

    pub fn finish(&self) -> Result<DecodedResult, ProtocolError> {
        if !self.late.is_empty() {
            return Err(ProtocolError(self.late.clone()));
        }
        if self.stage != Stage::Done {
            return Err(ProtocolError(format!(
                "incomplete output (stage={})",
                self.stage_name()
            )));
        }
        if self.voice.trim().is_empty()
            && self
                .body
                .as_ref()
                .is_some_and(|b| !has_independent_motion(b))
        {
            return Err(ProtocolError("empty voice must not include body".into()));
        }
        let voice = if self.voice_seen {
            let cleaned = self.voice.trim();
            if cleaned.is_empty() && !self.voice.is_empty() {
                return Err(ProtocolError("voice contains only protocol fragments".into()));
            }
            (!cleaned.is_empty()).then(|| cleaned.to_string())
        } else {
            None
        };
        let thought = if !self.thought.is_empty() {
            self.thought.clone()
        } else {
            self.pending_thought.clone()
        };
        let result = DecodedResult {
            control: self.control.clone(),
            voice,
            voice_kana: self.voice_kana.clone(),
            thought,
            follow_beat: self.follow_beat.clone(),
        };
        if let Some(contract) = self.contract {
            contract.validate_target(&self.raw, &result)?;
        }
        Ok(result)
    }
}

/// First-meeting (S0) safety intersection sharing its source of truth with `BodyLimits::first_meeting`:
/// forbids close physical contact, intimacy, oral actions, teasing tone, and non-doll physical hand actions.
pub fn allowed_at_first_meeting(body: &Map<String, Value>) -> bool {
    BodyLimits {
        doll_carrier: false,
        audio_intimate: false,
        doll_height_restricted: false,
        first_meeting: true,
    }
    .validate_raw_request(body)
    .is_ok()
}

/// Whether `body` contains a physical posture, contact, or ASMR SFX action executable independently of speech (persists after speech stops).
/// Checks both keys and values: explicit `none` / `stay` does not count as an independent action.
pub fn has_independent_motion(body: &Map<String, Value>) -> bool {
    body.iter().any(|(k, v)| {
        let Some(s) = v.as_str() else {
            return false;
        };
        match k.as_str() {
            "head" | "hand" | "hand_act" | "oral" | "contact" => s != "none",
            "pursue" => s == "chase",
            _ => false,
        }
    })
}

/// Beat output shape for the current turn, rendered via `prompt_core.toml:beat.*`.
/// Single source of truth driving L1/L5 prompt instructions, `SpeechContract`, FSM schema, and decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BeatMode {
    Single,
    Double,
    Silent,
    Continue,
    Proactive,
}

impl Default for BeatMode {
    fn default() -> Self {
        Self::Single
    }
}

impl BeatMode {
    /// Canonical 4-token structured assistant JSON opening prefix (`I1_prefill4`).
    /// Applied strictly to unconstrained dialogue channels (`speech`, `vision`, `blind`);
    /// never applied to JSON Schema FSM auxiliary tasks or `subtitle`.
    pub const fn assistant_prefill(self) -> &'static str {
        match self {
            Self::Single | Self::Continue => "{\"inner_thought\":\"",
            Self::Proactive | Self::Silent => "{\"interpretation\":\"",
            Self::Double => "{\"voice\":\"",
        }
    }
}

/// Derived from the live scene actually sent to the main brain. The same constraints govern streaming decoding, host rendering, and offline checks.
#[derive(Debug, Clone, Copy)]
pub struct SpeechContract {
    pub beat_mode: BeatMode,
    pub answering: bool,
    pub quiet: bool,
    pub mobile: bool,
    pub allow_body: bool,
    pub allow_follow: bool,
    pub allow_voice_kana: bool,
    pub thought_first: bool,
    pub body_limits: BodyLimits,
}

impl SpeechContract {
    /// Derives `answering`/`quiet`/`allow_follow`/`thought_first` strictly from `BeatMode`
    /// so L1/L5 instructions, FSM schema, streaming decoder, and offline validator never drift.
    pub fn from_beat_mode(beat_mode: BeatMode, opts: SpeechContractOptions) -> Self {
        let (answering, quiet, allow_follow, thought_first) = match beat_mode {
            BeatMode::Single | BeatMode::Continue => (true, false, false, true),
            BeatMode::Double => (true, false, true, false),
            BeatMode::Proactive | BeatMode::Silent => (false, true, false, true),
        };
        Self {
            beat_mode,
            answering,
            quiet,
            mobile: opts.mobile,
            allow_body: opts.allow_body,
            allow_follow,
            allow_voice_kana: true,
            thought_first,
            body_limits: opts.body_limits,
        }
    }

    /// Explicitly control whether optional `voice_kana` is permitted.
    pub fn with_voice_kana(mut self, allow: bool) -> Self {
        self.allow_voice_kana = allow;
        self
    }

    /// Single canonical schema source of truth for SpeechContract (zero regex patterns).
    /// Primary dialogue runs free generation to unlock MTP; callers that explicitly need
    /// a lightweight FSM schema use this same canonical definition.
    pub fn schema(self) -> Value {
        self.fsm_schema()
    }

    /// Lightweight FSM constraint for foreground speech enforcing valid JSON closure, valid string escaping,
    /// exact top-level key order (`x-key-order`), carrier-scoped enums inside `body` (`x-unordered`),
    /// and optional JA `voice_kana` (`x-no-ascii-alpha`).
    pub fn fsm_schema(self) -> Value {
        let text = json!({"type": "string", "maxLength": RUNAWAY_MAX_CHARS});
        let kana_schema = json!({
            "type": "string",
            "minLength": 1,
            "maxLength": RUNAWAY_MAX_CHARS,
            "x-no-ascii-alpha": true
        });
        let mut props = Map::new();
        let mut required: Vec<&str> = Vec::new();
        let mut key_order: Vec<&str> = Vec::new();

        match self.beat_mode {
            BeatMode::Silent => {
                props.insert("interpretation".into(), text.clone());
                required.push("interpretation");
                key_order.push("interpretation");
                props.insert("inner_thought".into(), text.clone());
                required.push("inner_thought");
                key_order.push("inner_thought");
                if self.allow_body {
                    let mut body = self.body_limits.gate().body_json_schema();
                    body["x-unordered"] = json!(true);
                    props.insert("body".into(), body);
                    key_order.push("body");
                }
            }
            BeatMode::Proactive => {
                props.insert("interpretation".into(), text.clone());
                required.push("interpretation");
                key_order.push("interpretation");
                props.insert("inner_thought".into(), text.clone());
                required.push("inner_thought");
                key_order.push("inner_thought");
                if self.allow_body {
                    let mut body = self.body_limits.gate().body_json_schema();
                    body["x-unordered"] = json!(true);
                    props.insert("body".into(), body);
                    key_order.push("body");
                }
                props.insert(VOICE.into(), text.clone());
                required.push(VOICE);
                key_order.push(VOICE);
                if self.allow_voice_kana {
                    props.insert(VOICE_KANA.into(), kana_schema);
                    key_order.push(VOICE_KANA);
                }
            }
            BeatMode::Single | BeatMode::Continue => {
                props.insert("inner_thought".into(), text.clone());
                required.push("inner_thought");
                key_order.push("inner_thought");
                if self.allow_body {
                    let mut body = self.body_limits.gate().body_json_schema();
                    body["x-unordered"] = json!(true);
                    props.insert("body".into(), body);
                    key_order.push("body");
                }
                props.insert(VOICE.into(), text.clone());
                required.push(VOICE);
                key_order.push(VOICE);
                if self.allow_voice_kana {
                    props.insert(VOICE_KANA.into(), kana_schema);
                    key_order.push(VOICE_KANA);
                }
            }
            BeatMode::Double => {
                props.insert(VOICE.into(), text.clone());
                required.push(VOICE);
                key_order.push(VOICE);
                if self.allow_voice_kana {
                    props.insert(VOICE_KANA.into(), kana_schema.clone());
                    key_order.push(VOICE_KANA);
                }
                let mut fb_props = Map::new();
                fb_props.insert(
                    "pause_ms".into(),
                    json!({"type": "integer", "minimum": PAUSE_MS.0, "maximum": PAUSE_MS.1}),
                );
                fb_props.insert(VOICE.into(), text.clone());
                let mut fb_order = vec!["pause_ms", VOICE];
                if self.allow_voice_kana {
                    fb_props.insert(VOICE_KANA.into(), kana_schema);
                    fb_order.push(VOICE_KANA);
                }
                props.insert(
                    FOLLOW_BEAT.into(),
                    json!({
                        "type": "object",
                        "x-key-order": fb_order,
                        "properties": Value::Object(fb_props),
                        "required": ["pause_ms", VOICE],
                        "additionalProperties": false
                    }),
                );
                required.push(FOLLOW_BEAT);
                key_order.push(FOLLOW_BEAT);
                if self.allow_body {
                    let mut body = self.body_limits.gate().body_json_schema();
                    body["x-unordered"] = json!(true);
                    props.insert("body".into(), body);
                    key_order.push("body");
                }
                props.insert("inner_thought".into(), text.clone());
                required.push("inner_thought");
                key_order.push("inner_thought");
            }
        }
        json!({
            "type": "object",
            "x-key-order": key_order,
            "properties": Value::Object(props),
            "required": required,
            "additionalProperties": false
        })
    }

    /// Real-time subtitles still display when audio is missing, never substituting Chinese into a Japanese voice line.
    pub fn decoder(self, control: Control) -> Decoder {
        let mut decoder = Decoder::new(
            control,
            DecoderConfig {
                quiet: self.quiet,
                mobile: self.mobile,
                allow_trailing_body: self.allow_body,
                allow_follow: self.allow_follow,
            },
        )
        .with_allow_body(self.allow_body)
        .with_allow_voice_kana(self.allow_voice_kana);
        decoder.contract = Some(self);
        decoder
    }

    pub fn decode(self, raw: &str) -> Result<DecodedResult, ProtocolError> {
        let mut decoder = self.decoder(Control::default());
        decoder.feed(raw)?;
        decoder.finish()
    }

    fn utterance_allowed(self, spoken: &str, body: Option<&Map<String, Value>>) -> bool {
        match self.beat_mode {
            BeatMode::Silent => spoken.is_empty(),
            BeatMode::Single => !spoken.is_empty() || body.is_some_and(has_independent_motion),
            _ => !spoken.is_empty(),
        }
    }

    fn expected_fields(self, flags: ExpectedFieldFlags) -> Vec<&'static str> {
        let ExpectedFieldFlags {
            with_body,
            with_voice_kana,
        } = flags;
        let mut keys = Vec::with_capacity(5);
        match self.beat_mode {
            BeatMode::Silent => {
                keys.push("interpretation");
                keys.push("inner_thought");
                if with_body {
                    keys.push("body");
                }
            }
            BeatMode::Proactive => {
                keys.push("interpretation");
                keys.push("inner_thought");
                if with_body {
                    keys.push("body");
                }
                keys.push(VOICE);
                if with_voice_kana {
                    keys.push(VOICE_KANA);
                }
            }
            BeatMode::Single | BeatMode::Continue => {
                keys.push("inner_thought");
                if with_body {
                    keys.push("body");
                }
                keys.push(VOICE);
                if with_voice_kana {
                    keys.push(VOICE_KANA);
                }
            }
            BeatMode::Double => {
                keys.push(VOICE);
                if with_voice_kana {
                    keys.push(VOICE_KANA);
                }
                keys.push(FOLLOW_BEAT);
                if with_body {
                    keys.push("body");
                }
                keys.push("inner_thought");
            }
        }
        keys
    }

    /// Raw samples do not use field filling, truncation, or semantic checks. Having audio does not imply language, naturalness, or translation correctness.
    pub fn validate_target(self, raw: &str, decoded: &DecodedResult) -> Result<(), ProtocolError> {
        if !is_compact_target(raw) {
            return Err(ProtocolError("expected a single compact JSON object".into()));
        }
        let env = extract_speech_envelope(raw)?;
        if env.trailing != TrailingKind::None {
            return Err(ProtocolError(format!("trailing output after JSON object: {:?}", env.trailing)));
        }
        let target: Value = parse_unique_json_object(env.json)?;
        let fields: OrderedFields = serde_json::from_str(env.json)
            .map_err(|e| ProtocolError(e.to_string()))?;
        let body = target.get("body").and_then(Value::as_object);
        let has_voice_kana = target.get(VOICE_KANA).is_some();
        if has_voice_kana && (!self.allow_voice_kana || self.beat_mode == BeatMode::Silent) {
            return Err(ProtocolError("voice_kana is not allowed on this turn".into()));
        }
        if fields.0
            != self.expected_fields(ExpectedFieldFlags {
                with_body: body.is_some(),
                with_voice_kana: has_voice_kana,
            })
        {
            return Err(ProtocolError("unexpected fields for beat mode".into()));
        }
        if !self.allow_body && body.is_some() {
            return Err(ProtocolError("body is not allowed on this turn".into()));
        }
        let limits = self.body_limits;
        if let Some(b) = body {
            let valid_b = validate_body(&Value::Object(b.clone()), self.mobile)?;
            limits.validate_raw_request(&valid_b)?;
            if self.beat_mode == BeatMode::Silent && !has_independent_motion(&valid_b) {
                return Err(ProtocolError("silent beat body must include independent motion".into()));
            }
        }
        if decoded.follow_beat.is_some() != (self.beat_mode == BeatMode::Double) {
            return Err(ProtocolError("follow_beat presence does not match beat mode".into()));
        }
        for key in ["interpretation", "inner_thought"] {
            if let Some(s) = target.get(key).and_then(Value::as_str) {
                if s.chars().count() > RUNAWAY_MAX_CHARS {
                    return Err(ProtocolError(format!("{key} exceeds turn length limit")));
                }
                if decoded.thought.get(key).and_then(Value::as_str) != Some(s) {
                    return Err(ProtocolError(format!("{key} required runtime repair")));
                }
            }
        }
        if self.beat_mode == BeatMode::Silent {
            if target.get("reply").is_some() || target.get(VOICE).is_some() {
                return Err(ProtocolError("silent beat must not include reply or voice".into()));
            }
            return Ok(());
        }
        let utterance = decoded.utterance();
        if !self.utterance_allowed(utterance, body) {
            return Err(ProtocolError("utterance presence does not match beat mode".into()));
        }
        for (label, part, delivered, decoded_kana) in [
            ("beat1", Some(&target), Some(utterance), decoded.voice_kana.as_deref()),
            (
                "follow_beat",
                target.get(FOLLOW_BEAT),
                decoded.follow_utterance(),
                decoded.follow_voice_kana(),
            ),
        ] {
            let Some(part) = part else { continue };
            if part.get("reply").is_some() {
                return Err(ProtocolError(format!("{label} must not contain reply")));
            }
            let text = part[VOICE]
                .as_str()
                .ok_or_else(|| ProtocolError(format!("{label} missing {VOICE}")))?;
            if text.chars().count() > RUNAWAY_MAX_CHARS {
                return Err(ProtocolError(format!("{label} exceeds turn length limit")));
            }
            if Some(text) != delivered
                || crate::core_types::sanitize::checked(text) != text
            {
                return Err(ProtocolError(format!(
                    "{label} contains protocol fragments or required repair"
                )));
            }
            if !text.is_empty() && !text.chars().any(is_protocol_letter) {
                return Err(ProtocolError(format!(
                    "{label} lacks usable {VOICE}"
                )));
            }
            if let Some(vk) = part.get(VOICE_KANA) {
                if !self.allow_voice_kana {
                    return Err(ProtocolError(format!("{label} must not contain voice_kana")));
                }
                let vk_str = vk
                    .as_str()
                    .ok_or_else(|| ProtocolError(format!("{label} voice_kana must be string")))?;
                let parsed = parse_voice_kana_field(vk_str)?;
                if decoded_kana != Some(parsed.as_str()) {
                    return Err(ProtocolError(format!("{label} voice_kana mismatch")));
                }
            }
        }
        if let Some(fb_val) = target.get(FOLLOW_BEAT) {
            let envelope: BeatOrder = serde_json::from_str(env.json)
                .map_err(|e| ProtocolError(e.to_string()))?;
            let has_fb_kana = fb_val.get(VOICE_KANA).is_some();
            let order = if has_fb_kana {
                vec!["pause_ms", VOICE, VOICE_KANA]
            } else {
                vec!["pause_ms", VOICE]
            };
            if envelope.follow_beat.0 != order {
                return Err(ProtocolError(
                    "follow_beat field order must be pause_ms, voice[, voice_kana]".into(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct ExpectedFieldFlags {
    with_body: bool,
    with_voice_kana: bool,
}

#[derive(Deserialize)]
struct BeatOrder {
    follow_beat: OrderedFields,
}
struct OrderedFields(Vec<String>);

impl<'de> Deserialize<'de> for OrderedFields {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Keys;
        impl<'de> serde::de::Visitor<'de> for Keys {
            type Value = OrderedFields;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("fields of a beat object")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut keys = Vec::new();
                while let Some(k) = map.next_key::<String>()? {
                    map.next_value::<serde::de::IgnoredAny>()?;
                    keys.push(k);
                }
                Ok(OrderedFields(keys))
            }
        }
        deserializer.deserialize_map(Keys)
    }
}


#[cfg(test)]
#[derive(Clone, Copy)]
struct DecodeTestCase {
    answering: bool,
    quiet: bool,
    mobile: bool,
    allow_follow: bool,
    expect_thought_first: Option<bool>,
}

#[cfg(test)]
impl DecodeTestCase {
    fn answering() -> Self {
        Self {
            answering: true,
            quiet: false,
            mobile: false,
            allow_follow: false,
            expect_thought_first: None,
        }
    }

    fn answering_follow() -> Self {
        Self {
            allow_follow: true,
            ..Self::answering()
        }
    }

    fn answering_quiet() -> Self {
        Self {
            quiet: true,
            ..Self::answering()
        }
    }

    fn proactive() -> Self {
        Self {
            answering: false,
            quiet: true,
            mobile: false,
            allow_follow: false,
            expect_thought_first: None,
        }
    }
}

/// Strictly validates a complete flat speech JSON output using unified envelope + `Decoder` + schema rules.
#[cfg(test)]
fn decode_with_case(raw: &str, cfg: DecodeTestCase) -> Result<DecodedResult, ProtocolError> {
    let expect_thought_first = cfg
        .expect_thought_first
        .unwrap_or(!cfg.answering || cfg.quiet);
    let env = extract_speech_envelope(raw)?;
    if env.trailing != TrailingKind::None {
        return Err(ProtocolError(format!(
            "trailing characters after JSON object ({:?})",
            env.trailing
        )));
    }
    let parsed = parse_unique_json_object(env.json)?;
    let Some(root_obj) = parsed.as_object() else {
        return Err(ProtocolError("output must be a JSON object".into()));
    };

    let mut dec = Decoder::new(
        Control::default(),
        DecoderConfig {
            quiet: cfg.quiet,
            mobile: cfg.mobile,
            allow_trailing_body: true,
            allow_follow: cfg.allow_follow,
        },
    );
    dec.feed(raw)?;
    let res = dec.finish()?;
    if expect_thought_first {
        if !dec.thought_first {
            return Err(ProtocolError("thought must come first".into()));
        }
    } else if dec.thought_first {
        return Err(ProtocolError(
            "utterance (or optional body) must come before inner_thought".into(),
        ));
    } else if !dec.inner_thought_seen {
        return Err(ProtocolError("trailing inner_thought is required".into()));
    }
    if cfg.answering {
        if !res.thought.contains_key("inner_thought") {
            return Err(ProtocolError("answering turn requires inner_thought".into()));
        }
        if res.thought.contains_key("interpretation") {
            return Err(ProtocolError(
                "answering turn must not include interpretation".into(),
            ));
        }
    } else {
        if !res.thought.contains_key("interpretation") {
            return Err(ProtocolError("proactive turn requires interpretation".into()));
        }
        if !res.thought.contains_key("inner_thought") {
            return Err(ProtocolError("proactive turn requires inner_thought".into()));
        }
    }
    let main_utterance = res.utterance();
    if !main_utterance.is_empty() && !main_utterance.chars().any(is_protocol_letter) {
        return Err(ProtocolError("non-empty utterance must contain words".into()));
    }
    if dec.body_seen {
        let Some(body_val) = root_obj.get("body") else {
            return Err(ProtocolError("missing body object".into()));
        };
        let valid = validate_body(body_val, cfg.mobile)?;
        if main_utterance.trim().is_empty() && !has_independent_motion(&valid) {
            return Err(ProtocolError("empty voice must not include body".into()));
        }
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wife_infer::grammar::JsonSchemaFsm;

    fn contract(mode: BeatMode, options: SpeechContractOptions) -> SpeechContract {
        SpeechContract::from_beat_mode(
            mode,
            SpeechContractOptions {
                allow_body: true,
                ..options
            },
        )
    }

    fn fsm_accepts(schema: &Value, raw: &str) -> bool {
        let mut fsm = JsonSchemaFsm::compile(schema);
        fsm.advance_bytes(raw.as_bytes()) && fsm.is_complete()
    }

    fn protocol_fx() -> &'static serde_json::Value {
        static FX: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
        FX.get_or_init(|| {
            serde_json::from_str(include_str!("../../tests/fixtures/protocol.json")).unwrap()
        })
    }

    #[test]
    fn fsm_schema_pins_body_enums_to_the_current_carrier() {
        let fx = protocol_fx();
        let daily = contract(BeatMode::Single, SpeechContractOptions::default()).fsm_schema();
        for ok in fx["fsm_daily_ok"].as_array().unwrap() {
            let ok = ok.as_str().unwrap();
            assert!(fsm_accepts(&daily, ok), "{ok}");
        }
        for bad in [
            // Enum slot mismatch: daily carrier has no hand / oral, and pursue / sector accept only their own enums.
            r#"{"inner_thought":"a","body":{"hand":"hug_tight"},"voice":"b"}"#,
            r#"{"inner_thought":"a","body":{"oral":"whisper"},"voice":"b"}"#,
            r#"{"inner_thought":"a","body":{"pursue":"chay"},"voice":"b"}"#,
            r#"{"inner_thought":"a","body":{"sector":"front_close"},"voice":"b"}"#,
            r#"{"inner_thought":"a","body":{"tone":"aroused"},"voice":"b"}"#,
            r#"{"inner_thought":"a","body":{"mood":"nonexistent"},"voice":"b"}"#,
            r#"{"inner_thought":"a","body":{"pace":"turbo"},"voice":"b"}"#,
            r#"{"inner_thought":"a","body":{"whisper_tail":"yes"},"voice":"b"}"#,
            r#"{"inner_thought":"a","body":{},"voice":"b"}"#,
            r#"{"inner_thought":"a","body":{"head":"beside","head":"far_seat"},"voice":"b"}"#,
            // Legacy post-utterance body on Single beat is rejected by x-key-order FSM!
            r#"{"inner_thought":"a","voice":"b","body":{"head":"beside"}}"#,
            // Retired Route-A reply field is rejected.
            r#"{"inner_thought":"a","reply":"b"}"#,
            // Missing required field, missing closing `}`, unescaped quote inside string.
            r#"{"inner_thought":"a"}"#,
            r#"{"inner_thought":"a","voice":"b""#,
            fx["fsm_daily_bad_unescaped"].as_str().unwrap(),
            r#"{"inner_thought":"a","voice":"b","extra":1}"#,
        ] {
            assert!(!fsm_accepts(&daily, bad), "{bad}");
        }

        let doll = BodyLimits { doll_carrier: true, ..BodyLimits::default() };
        let doll_schema = contract(
            BeatMode::Single,
            SpeechContractOptions { body_limits: doll, ..Default::default() },
        )
        .fsm_schema();
        assert!(fsm_accepts(&doll_schema, r#"{"inner_thought":"a","body":{"hand_act":"hug_tight","hand":"waist"},"voice":"b"}"#));
        assert!(!fsm_accepts(&doll_schema, r#"{"inner_thought":"a","body":{"hand":"hug_tight"},"voice":"b"}"#));
        let audio = BodyLimits { audio_intimate: true, ..BodyLimits::default() };
        let audio_schema = contract(
            BeatMode::Single,
            SpeechContractOptions { body_limits: audio, ..Default::default() },
        )
        .fsm_schema();
        assert!(fsm_accepts(&audio_schema, r#"{"inner_thought":"a","body":{"oral":"kiss_ear","tone":"breathy"},"voice":"b"}"#));
        assert!(!fsm_accepts(&audio_schema, r#"{"inner_thought":"a","body":{"oral":"whisper"},"voice":"b"}"#));
        assert!(!fsm_accepts(&audio_schema, r#"{"inner_thought":"a","body":{"hand":"waist"},"voice":"b"}"#));
    }

    #[test]
    fn fsm_schema_free_text_has_only_a_length_cap() {
        let schema = contract(BeatMode::Single, SpeechContractOptions::default()).fsm_schema();
        for key in ["inner_thought", "voice"] {
            assert_eq!(schema["properties"][key], json!({"type": "string", "maxLength": RUNAWAY_MAX_CHARS}));
            assert!(schema["properties"][key].get("pattern").is_none());
        }
        let fx = protocol_fx();
        let fill = fx["fsm_fill_char"].as_str().unwrap();
        let sample = fx["fsm_long_reply_sample"].as_str().unwrap();
        let long = fill.repeat(RUNAWAY_MAX_CHARS);
        assert!(fsm_accepts(&schema, &format!(r#"{{"inner_thought":"{long}","voice":"{sample}"}}"#)));
        let over = fill.repeat(RUNAWAY_MAX_CHARS + 1);
        assert!(!fsm_accepts(&schema, &format!(r#"{{"inner_thought":"{over}","voice":"b"}}"#)));
    }

    #[test]
    fn fsm_schema_follows_the_beat_shape_of_the_turn() {
        let fx = protocol_fx();
        let double = contract(BeatMode::Double, SpeechContractOptions::default()).fsm_schema();
        assert!(fsm_accepts(&double, fx["fsm_double_ok_1"].as_str().unwrap()));
        assert!(fsm_accepts(&double, fx["fsm_double_ok_2"].as_str().unwrap()));
        assert!(!fsm_accepts(&double, fx["fsm_double_bad_pause"].as_str().unwrap()));
        assert!(!fsm_accepts(&double, fx["fsm_double_bad_reply"].as_str().unwrap()));
        let proactive = contract(BeatMode::Proactive, SpeechContractOptions::default()).fsm_schema();
        assert!(fsm_accepts(&proactive, fx["fsm_proactive_ok"].as_str().unwrap()));
        assert!(!fsm_accepts(&proactive, r#"{"inner_thought":"x","voice":"a"}"#));
        let silent = contract(BeatMode::Silent, SpeechContractOptions::default()).fsm_schema();
        assert!(fsm_accepts(&silent, fx["fsm_silent_ok"].as_str().unwrap()));
        assert!(fsm_accepts(&silent, r#"{"interpretation":"x","inner_thought":"y","body":{"head":"leaning"}}"#));
        assert!(!fsm_accepts(&silent, r#"{"interpretation":"x","inner_thought":"y","voice":""}"#));
        let ja = contract(BeatMode::Single, SpeechContractOptions::default()).fsm_schema();
        assert!(fsm_accepts(&ja, fx["fsm_ja_ok"].as_str().unwrap()));
        assert!(fsm_accepts(&ja, fx["fsm_ja_kana_ok"].as_str().unwrap()));
        assert!(!fsm_accepts(&ja, fx["fsm_ja_bad_reply"].as_str().unwrap()));
        assert_eq!(ja["properties"]["voice_kana"]["x-no-ascii-alpha"], json!(true));
        // P0-2: FSM must deterministically reject ASCII letters & unicode ASCII escapes in voice_kana.
        for bad_kana in [
            r#"{"inner_thought":"a","voice":"16GB","voice_kana":"16GB"}"#,
            r#"{"inner_thought":"a","voice":"OK","voice_kana":"OK"}"#,
            r#"{"inner_thought":"a","voice":"A","voice_kana":"\u0041"}"#,
        ] {
            assert!(!fsm_accepts(&ja, bad_kana), "FSM must reject ASCII letters in voice_kana: {bad_kana}");
        }
        let no_kana = contract(BeatMode::Single, SpeechContractOptions::default()).with_voice_kana(false);
        assert!(!no_kana.allow_voice_kana);
        assert!(no_kana.fsm_schema()["properties"].get("voice_kana").is_none());
        let ja_double = contract(BeatMode::Double, SpeechContractOptions::default()).fsm_schema();
        assert!(fsm_accepts(&ja_double, fx["fsm_ja_double_kana_ok"].as_str().unwrap()));
    }

    #[test]
    fn decode_passes_text_through_without_regex_rewriting() {
        let raw = r#"{"voice":"back already","inner_thought":"missed him"}"#;
        let result = decode_with_case(raw, DecodeTestCase::answering_follow()).unwrap();
        assert_eq!(result.utterance(), "back already");
        assert_eq!(result.thought["inner_thought"], "missed him");
    }

    #[test]
    fn canonical_schema_equals_fsm_schema_with_no_regex_patterns() {
        let limits = BodyLimits {
            doll_carrier: true,
            audio_intimate: false,
            doll_height_restricted: false,
            first_meeting: false,
        };
        let c = contract(
            BeatMode::Single,
            SpeechContractOptions { body_limits: limits, ..Default::default() },
        );
        let schema = c.schema();
        assert_eq!(schema, c.fsm_schema());
        assert!(schema["properties"]["inner_thought"].get("pattern").is_none());
        assert!(schema["properties"]["voice"].get("pattern").is_none());
        assert_eq!(schema["properties"]["voice"]["maxLength"], RUNAWAY_MAX_CHARS);
    }

    #[test]
    fn malformed_multibyte_escapes_are_errors() {
        for text in protocol_fx()["malformed_escapes"].as_array().unwrap() {
            let mut dec = Decoder::new(Control::default(), DecoderConfig::default());
            dec.raw = text.as_str().unwrap().into();
            assert!(dec.reply_char().is_err());
        }
    }

    #[test]
    fn non_ascii_garbage_where_a_literal_is_expected_is_an_error_not_a_panic() {
        for raw in protocol_fx()["garbage_inputs"].as_array().unwrap() {
            let raw = raw.as_str().unwrap();
            let mut dec = Decoder::new(Control::default(), DecoderConfig::default());
            assert!(dec.feed(raw).is_err() || dec.finish().is_err(), "{raw}");
        }
    }

    #[test]
    fn test_flat_speech_rejects_nested_thought_and_duplicate_keys() {
        let fx = protocol_fx();
        // P06: Nested thought must be rejected.
        let legacy = fx["flat_legacy"].as_str().unwrap();
        assert!(decode_with_case(legacy, DecodeTestCase::answering_follow()).is_err());
        let legacy_pro = fx["flat_legacy_pro"].as_str().unwrap();
        assert!(decode_with_case(legacy_pro, DecodeTestCase::proactive()).is_err());

        // P07: Answering turn containing interpretation must be rejected.
        let ans_interp = fx["flat_ans_interp"].as_str().unwrap();
        assert!(decode_with_case(ans_interp, DecodeTestCase::answering_follow()).is_err());

        // P08: Proactive turn missing observation or inner_thought must be rejected.
        let pro_no_inner = fx["flat_pro_no_inner"].as_str().unwrap();
        assert!(decode_with_case(pro_no_inner, DecodeTestCase::proactive()).is_err());
        let pro_no_interp = fx["flat_pro_no_interp"].as_str().unwrap();
        assert!(decode_with_case(pro_no_interp, DecodeTestCase::proactive()).is_err());

        // P09: Duplicate top-level, body, or follow_beat keys must be rejected.
        let dup_top = fx["flat_dup_top"].as_str().unwrap();
        assert!(decode_with_case(dup_top, DecodeTestCase::answering_follow()).is_err());
        let dup_body = fx["flat_dup_body"].as_str().unwrap();
        assert!(decode_with_case(dup_body, DecodeTestCase::answering_follow()).is_err());
        let dup_fb = fx["flat_dup_fb"].as_str().unwrap();
        assert!(decode_with_case(dup_fb, DecodeTestCase::answering_follow()).is_err());
    }

    #[test]
    fn test_answering_allowed_body_and_follow_permutations_and_fence() {
        let fx = protocol_fx();
        // P03: All valid answering-turn permutations parse to identical semantics.
        for raw in fx["perm_cases"].as_array().unwrap() {
            let raw = raw.as_str().unwrap();
            let res = decode_with_case(raw, DecodeTestCase::answering_follow())
                .unwrap_or_else(|e| panic!("failed {raw}: {e}"));
            assert_eq!(res.utterance(), fx["perm_expected_reply"].as_str().unwrap());
            assert_eq!(res.follow_utterance(), Some(fx["perm_expected_follow"].as_str().unwrap()));
            assert_eq!(res.thought["inner_thought"], fx["perm_expected_thought"].as_str().unwrap());
        }

        // Forbid appending body after inner_thought.
        let bad_after_thought = fx["bad_after_thought"].as_str().unwrap();
        assert!(decode_with_case(bad_after_thought, DecodeTestCase::answering_follow()).is_err());

        // S05: Reject prose prefix and unknown fence language.
        assert!(decode_with_case(fx["bad_prose_prefix"].as_str().unwrap(), DecodeTestCase::answering_follow()).is_err());
        assert!(decode_with_case(fx["bad_yaml_fence"].as_str().unwrap(), DecodeTestCase::answering_follow()).is_err());
    }

    #[test]
    fn test_empty_reply_followed_by_decoupled_body_and_atomic_body_validation() {
        let fx = protocol_fx();
        // P04: Empty voice followed by a valid independent body action must pass.
        let empty_then_body = fx["empty_then_body"].as_str().unwrap();
        assert!(decode_with_case(empty_then_body, DecodeTestCase::answering()).is_ok());

        // P05: Empty voice followed only by tone/lr/sector must be rejected.
        let empty_voice_only = fx["empty_voice_only"].as_str().unwrap();
        assert!(decode_with_case(empty_voice_only, DecodeTestCase::answering()).is_err());
        let empty_side_only = fx["empty_side_only"].as_str().unwrap();
        assert!(decode_with_case(empty_side_only, DecodeTestCase::answering()).is_err());

        // P10: Mixing valid fields with wrong-slot fields must reject the whole entry without partial retention.
        assert!(validate_body(&json!({"head":"ear","oral":"breathy"}), false).is_err());
        assert!(validate_body(&json!({"head":"beside","hand":"cup_ear"}), false).is_err());
        assert!(validate_body(&json!({"head":"front_close","lr":"front"}), false).is_err());
        assert!(validate_body(&json!({"head":"straddle","tone":"aroused"}), false).is_err());
        let mixed_raw = fx["mixed_raw"].as_str().unwrap();
        let mut dec = Decoder::new(Control::default(), DecoderConfig { allow_trailing_body: true, ..Default::default() });
        assert!(dec.feed(mixed_raw).is_err());
    }

    #[test]
    fn test_decode_rejects_punctuation_or_whitespace_only_reply_and_unclosed_brace() {
        let fx = protocol_fx();
        let punct = fx["punct_only"].as_str().unwrap();
        assert!(decode_with_case(punct, DecodeTestCase::answering_follow()).is_err());

        let punct_quiet = fx["punct_quiet"].as_str().unwrap();
        assert!(decode_with_case(punct_quiet, DecodeTestCase::answering_quiet()).is_err());

        let spaces_quiet = fx["spaces_quiet"].as_str().unwrap();
        assert!(decode_with_case(spaces_quiet, DecodeTestCase::answering_quiet()).is_err());

        let empty_quiet = fx["empty_quiet"].as_str().unwrap();
        assert!(decode_with_case(empty_quiet, DecodeTestCase::answering_quiet()).is_ok());

        let truncated = fx["truncated"].as_str().unwrap();
        assert!(decode_with_case(truncated, DecodeTestCase::answering_follow()).is_err());
    }

    #[test]
    fn test_streaming_byte_splits_think_tag_hold_and_trailing_noise() {
        let fx = protocol_fx();
        // S01/S02: Arbitrary byte splits match whole-packet decoding identically.
        let raw = fx["stream_ja_raw"].as_str().unwrap();
        let mut dec = Decoder::new(Control::default(), DecoderConfig { allow_trailing_body: true, allow_follow: true, ..Default::default() });
        let mut streamed_voice = String::new();
        let mut saw_voice_end = false;
        let mut saw_body_before_voice = false;
        let mut saw_follow_after_voice_end = false;
        for &b in raw.as_bytes() {
            for ev in dec.feed_bytes(&[b]).unwrap() {
                match ev {
                    DecoderEvent::Body(_) => {
                        assert!(streamed_voice.is_empty());
                        saw_body_before_voice = true;
                    }
                    DecoderEvent::Voice(s) => {
                        assert!(saw_body_before_voice);
                        streamed_voice.push_str(&s);
                    }
                    DecoderEvent::VoiceEnd => saw_voice_end = true,
                    DecoderEvent::FollowBegin => {
                        assert!(saw_voice_end);
                        saw_follow_after_voice_end = true;
                    }
                    _ => {}
                }
            }
        }
        assert!(saw_voice_end && saw_follow_after_voice_end && dec.is_done());
        let res = dec.finish().unwrap();
        assert_eq!(streamed_voice, fx["stream_ja_expected_voice"].as_str().unwrap());
        assert_eq!(res.thought["inner_thought"], fx["stream_ja_expected_thought"].as_str().unwrap());

        // S07: Cross-chunk think tag must not leak partial "<thi" prefix into TTS.
        let mut dec_think = Decoder::new(Control::default(), DecoderConfig { allow_trailing_body: true, ..Default::default() });
        let ev1 = dec_think.feed(fx["think_part1"].as_str().unwrap()).unwrap();
        let mut leaked = String::new();
        for ev in ev1 {
            if let DecoderEvent::Voice(s) = ev {
                leaked.push_str(&s);
            }
        }
        assert!(!leaked.contains('<'), "partial <think prefix leaked into TTS: {leaked:?}");
        assert!(dec_think.feed(fx["think_part2"].as_str().unwrap()).is_err());

        // Unicode-escaped think tag must also be rejected.
        let escaped = fx["think_escaped"].as_str().unwrap();
        assert!(decode_with_case(escaped, DecodeTestCase::answering_follow()).is_err());

        // S08/S09: Trailing </think> or second object after close: streaming finishes first object cleanly without re-executing, strict decode rejects.
        let with_tail = fx["tail_think"].as_str().unwrap();
        let expected_tail_reply = fx["tail_expected_reply"].as_str().unwrap();
        let mut dec_tail = Decoder::new(Control::default(), DecoderConfig { allow_trailing_body: true, ..Default::default() });
        dec_tail.feed(with_tail).unwrap();
        assert!(dec_tail.is_done());
        assert_eq!(dec_tail.trailing_noise, TrailingKind::ThinkTag);
        assert_eq!(dec_tail.finish().unwrap().utterance(), expected_tail_reply);
        assert!(decode_with_case(with_tail, DecodeTestCase::answering()).is_err());

        let with_dup = fx["tail_dup"].as_str().unwrap();
        let mut dec_dup = Decoder::new(Control::default(), DecoderConfig { allow_trailing_body: true, ..Default::default() });
        dec_dup.feed(with_dup).unwrap();
        assert_eq!(dec_dup.trailing_noise, TrailingKind::DuplicateObject);
        assert_eq!(dec_dup.finish().unwrap().utterance(), expected_tail_reply);
        assert!(decode_with_case(with_dup, DecodeTestCase::answering()).is_err());
    }

    #[test]
    fn test_proactive_thought_not_published_halfway() {
        let fx = protocol_fx();
        // C07: When interpretation finishes first in a proactive turn, do not expose partial thought until inner_thought arrives.
        let mut dec = Decoder::new(Control::default(), DecoderConfig { quiet: true, allow_trailing_body: true, ..Default::default() });
        dec.feed(fx["pro_part1"].as_str().unwrap()).unwrap();
        assert!(dec.thought.is_empty(), "halfway proactive thought must not be published early");
        dec.feed(fx["pro_part2"].as_str().unwrap()).unwrap();
        assert_eq!(
            dec.thought.get("interpretation").and_then(Value::as_str),
            Some(fx["pro_expected_interp"].as_str().unwrap())
        );
        assert_eq!(
            dec.thought.get("inner_thought").and_then(Value::as_str),
            Some(fx["pro_expected_inner"].as_str().unwrap())
        );
    }

    #[test]
    fn test_body_limits_redlines_block_all_three_bypass_counterexamples() {
        // Counterexample A: doll carrier must not use far-seat or far-lie postures.
        let doll = BodyLimits {
            doll_carrier: true,
            audio_intimate: false,
            doll_height_restricted: false,
            first_meeting: false,
        };
        assert!(doll.validate_raw_request(json!({"head":"far_seat"}).as_object().unwrap()).is_err());
        assert!(doll.validate_raw_request(json!({"head":"far_lie"}).as_object().unwrap()).is_err());
        assert!(doll.validate_raw_request(json!({"head":"beside","hand":"none","tone":"whisper"}).as_object().unwrap()).is_ok());

        // Counterexample B: under restricted seated height difference, chest_hug+deep_kiss is rejected before solving.
        let doll_seated = BodyLimits {
            doll_carrier: true,
            audio_intimate: false,
            doll_height_restricted: true,
            first_meeting: false,
        };
        assert!(doll_seated.validate_raw_request(json!({"head":"chest_hug","oral":"deep_kiss"}).as_object().unwrap()).is_err());
        assert!(doll_seated.validate_raw_request(json!({"head":"front_close","contact":"heartbeat","oral":"kiss_lips"}).as_object().unwrap()).is_err());
        assert!(doll_seated.validate_raw_request(json!({"head":"leaning","hand":"shoulder"}).as_object().unwrap()).is_ok());

        // Counterexample C: audio-only mode carrying physical hand/heartbeat is rejected before solving.
        let audio = BodyLimits {
            doll_carrier: false,
            audio_intimate: true,
            doll_height_restricted: false,
            first_meeting: false,
        };
        assert!(audio.validate_raw_request(json!({"head":"leaning","tone":"breathy","contact":"heartbeat"}).as_object().unwrap()).is_err());
        assert!(audio.validate_raw_request(json!({"head":"ear","hand":"waist","tone":"whisper"}).as_object().unwrap()).is_err());
        assert!(audio.validate_raw_request(json!({"head":"ear","hand_act":"cup_ear","tone":"whisper"}).as_object().unwrap()).is_ok());

        // S0 first-meeting unified safety intersection.
        assert!(allowed_at_first_meeting(json!({"head":"leaning","tone":"whisper"}).as_object().unwrap()));
        assert!(!allowed_at_first_meeting(json!({"head":"ear","oral":"ear_lick"}).as_object().unwrap()));
        assert!(!allowed_at_first_meeting(json!({"head":"chest_hug"}).as_object().unwrap()));
        assert!(!allowed_at_first_meeting(json!({"head":"lie_beside"}).as_object().unwrap()));
    }

    #[test]
    fn test_json_object_boundary_handles_fence_and_closes_on_first_object() {
        let mut b = JsonObjectBoundary::default();
        assert_eq!(b.feed("```json\n{\"voice\":\"hi\""), None);
        assert!(b.had_fence());
        let tail = ",\"inner_thought\":\"ok\"}\n```{\"extra\":1}";
        let end = b.feed(tail).unwrap();
        assert_eq!(&tail[..end], ",\"inner_thought\":\"ok\"}");
        assert!(b.is_closed());
    }

    #[test]
    fn audit_p0_1_and_p2_1_beat_mode_contract_and_independent_motion() {
        let single = SpeechContract::from_beat_mode(BeatMode::Single, SpeechContractOptions { allow_body: true, ..Default::default() });
        assert!(single.answering && !single.quiet && !single.allow_follow && single.thought_first);
        assert!(single.fsm_schema()["properties"].get("interpretation").is_none());
        assert!(single.fsm_schema()["properties"].get("follow_beat").is_none());

        let cont = SpeechContract::from_beat_mode(BeatMode::Continue, SpeechContractOptions { allow_body: true, ..Default::default() });
        assert!(cont.answering && !cont.quiet && !cont.allow_follow && cont.thought_first);

        let double = SpeechContract::from_beat_mode(BeatMode::Double, SpeechContractOptions { allow_body: true, ..Default::default() });
        assert!(double.answering && !double.quiet && double.allow_follow && !double.thought_first);
        assert!(double.fsm_schema()["properties"].get("follow_beat").is_some());

        for mode in [BeatMode::Proactive, BeatMode::Silent] {
            let c = SpeechContract::from_beat_mode(mode, SpeechContractOptions { allow_body: true, ..Default::default() });
            assert!(!c.answering && c.quiet && !c.allow_follow && c.thought_first);
            assert!(c.fsm_schema()["properties"].get("interpretation").is_some());
        }

        // P2-1: explicit `none` / `stay` must not count as independent motion
        assert!(!has_independent_motion(json!({"oral":"none"}).as_object().unwrap()));
        assert!(!has_independent_motion(json!({"hand":"none"}).as_object().unwrap()));
        assert!(!has_independent_motion(json!({"pursue":"stay"}).as_object().unwrap()));
        assert!(!has_independent_motion(json!({"tone":"whisper"}).as_object().unwrap()));
        assert!(has_independent_motion(json!({"head":"leaning"}).as_object().unwrap()));
        assert!(has_independent_motion(json!({"oral":"kiss_ear"}).as_object().unwrap()));
        assert!(has_independent_motion(json!({"pursue":"chase"}).as_object().unwrap()));
    }

    #[test]
    fn contract_enforces_complete_beats_in_streams_and_raw_targets() {
        let spec = |mode| SpeechContract::from_beat_mode(mode, SpeechContractOptions { allow_body: true, ..Default::default() });
        let single = spec(BeatMode::Single);
        let silent = spec(BeatMode::Silent);
        let double = spec(BeatMode::Double);
        let auto = spec(BeatMode::Proactive);
        let quiet = r#"{"interpretation":"i","inner_thought":"t"}"#.to_string();
        let spoken = r#"{"interpretation":"i","inner_thought":"t","voice":"ab"}"#.to_string();
        assert!(silent.decode(&quiet).is_ok());
        assert!(silent.decode(r#"{"interpretation":"i","inner_thought":"t","body":{"head":"leaning"}}"#).is_ok());
        assert!(silent.decode(r#"{"interpretation":"i","inner_thought":"t","body":{"tone":"breathy"}}"#).is_err());
        assert!(silent.decode(&spoken).is_err());
        assert!(auto.decode(&quiet).is_err());
        assert!(auto.decode(&spoken).is_ok());
        assert!(double.decode(r#"{"voice":"hi","inner_thought":"t"}"#).is_err());
        assert!(double.decode(r#"{"voice":"hi","follow_beat":{"pause_ms":900,"voice":"x"},"inner_thought":"t"}"#).is_ok());
        for invalid in ["!".to_string(), " x".into(), "x".repeat(RUNAWAY_MAX_CHARS + 1)] {
            let raw = format!(r#"{{"inner_thought":"t","voice":"{invalid}"}}"#);
            assert!(single.decode(&raw).is_err());
        }
        let mut decoder = silent.decoder(Control::default());
        for part in spoken.as_bytes().chunks(2) {
            let Ok(events) = decoder.feed_bytes(part) else { break };
            assert!(!events.iter().any(|e| matches!(e, DecoderEvent::Voice(_))));
        }
        assert!(decoder.finish().is_err());
    }

    #[test]
    fn long_speech_and_thoughts_survive_chunked_decoding_until_the_wire_guard() {
        let spec = |mode| SpeechContract::from_beat_mode(mode, SpeechContractOptions { allow_body: true, ..Default::default() });
        let text = "a".repeat(5000);
        let raw = format!(r#"{{"inner_thought":"{text}","voice":"{text}"}}"#);
        let mut decoder = spec(BeatMode::Single).decoder(Control::default());
        for part in raw.as_bytes().chunks(11) { decoder.feed_bytes(part).unwrap(); }
        assert_eq!(decoder.finish().unwrap().utterance(), text);
        let double = format!(r#"{{"voice":"ok","follow_beat":{{"pause_ms":900,"voice":"{text}"}},"inner_thought":"{text}"}}"#);
        assert!(spec(BeatMode::Double).decode(&double).is_ok());
        assert!(spec(BeatMode::Double).decode(&double.replacen("ok", &text, 1)).is_ok());
        for valid in ["a", "a... b!!", "...a...", "longer than fourteen letters"] {
            assert!(spec(BeatMode::Double).decode(&double.replacen("ok", valid, 1)).is_ok());
        }
        for invalid in ["", " ", "...", " a", "a ", "a\\nb", "a\\rb", "a<THINK>", "a</think>"] {
            assert!(spec(BeatMode::Double).decode(&double.replacen("ok", invalid, 1)).is_err());
        }
        assert!(is_first_beat(&"x".repeat(RUNAWAY_MAX_CHARS)));
        assert!(!is_first_beat(&"x".repeat(RUNAWAY_MAX_CHARS + 1)));
        let shell = r#"{"inner_thought":"t","voice":""}"#;
        let at = shell.replace(r#":"""#, &format!(":\"{}\"", "z".repeat(RUNAWAY_MAX_CHARS - shell.len())));
        assert_eq!(at.len(), RUNAWAY_MAX_CHARS);
        assert!(spec(BeatMode::Continue).decode(&at).is_ok());
        assert!(spec(BeatMode::Continue).decode(&at.replacen("zz", "zzz", 1)).is_err());
    }

    #[test]
    fn streaming_decoder_emits_body_before_first_utterance_delta_on_single_and_proactive() {
        for (mode, raw) in [
            (
                BeatMode::Single,
                r#"{"inner_thought":"thinking softly","body":{"tone":"breathy","mood":"warm","pace":"hesitant","whisper_tail":true},"voice":"hello there"}"#,
            ),
            (
                BeatMode::Proactive,
                r#"{"interpretation":"he looks tired","inner_thought":"check on him gently","body":{"tone":"breathy","mood":"tender","pace":"slow","whisper_tail":true},"voice":"hey, take a break"}"#,
            ),
        ] {
            let spec = contract(mode, SpeechContractOptions::default());
            let mut dec = spec.decoder(Control::default());
            let mut order: Vec<&'static str> = Vec::new();
            let mut body_seen_before_voice = false;
            let mut body_payload = None;
            for b in raw.as_bytes() {
                for ev in dec.feed_bytes(&[*b]).expect("valid stream") {
                    match ev {
                        DecoderEvent::InnerThought(_) => order.push("thought"),
                        DecoderEvent::Body(map) => {
                            assert!(!order.contains(&"voice"), "Body must emit BEFORE first Voice delta");
                            body_seen_before_voice = true;
                            body_payload = Some(map);
                            order.push("body");
                        }
                        DecoderEvent::Voice(_) => {
                            assert!(body_seen_before_voice, "Voice emitted before Body");
                            if order.last() != Some(&"voice") {
                                order.push("voice");
                            }
                        }
                        _ => {}
                    }
                }
            }
            assert_eq!(order, vec!["thought", "body", "voice"]);
            let body_map = body_payload.expect("body event");
            assert_eq!(body_map["tone"], json!("breathy"));
            assert_eq!(body_map["whisper_tail"], json!(true));
            let res = dec.finish().expect("finish succeeds");
            assert!(!res.utterance().is_empty());
        }
    }

    #[test]
    fn body_validates_breathy_all_12_moods_all_3_paces_whisper_tail_and_voice_kana() {
        let daily = BodyLimits::default();
        for &mood in SAFE_MOODS {
            let b = json!({"tone": "breathy", "mood": mood, "whisper_tail": true});
            let valid = validate_body(&b, false).expect("valid body");
            daily.validate_raw_request(&valid).expect("daily allows all 11 safe moods & breathy");
        }
        assert_eq!(SAFE_MOODS.len(), 11);
        assert_eq!(MOODS.len(), 12);
        let daily_aroused = validate_body(&json!({"mood": "aroused"}), false).expect("valid enum");
        assert!(
            daily.validate_raw_request(&daily_aroused).is_err(),
            "daily SpatialCompanion must reject mood=aroused"
        );
        for intimate in [
            BodyLimits { audio_intimate: true, ..BodyLimits::default() },
            BodyLimits { doll_carrier: true, ..BodyLimits::default() },
        ] {
            for &mood in MOODS {
                let b = json!({"tone": "breathy", "mood": mood, "whisper_tail": true});
                let valid = validate_body(&b, false).expect("valid body");
                intimate.validate_raw_request(&valid).expect("intimate allows all 12 moods");
            }
        }
        // P2-2: Decoder::feed records `self.late` consistently on BodyLimits violation.
        let mut bad_dec = contract(BeatMode::Single, SpeechContractOptions::default())
            .decoder(Control::default());
        assert!(
            bad_dec
                .feed(r#"{"inner_thought":"a","body":{"mood":"aroused"},"voice":"b"}"#)
                .is_err()
        );
        assert!(
            !bad_dec.late.is_empty(),
            "P2-2: BodyLimits rejection must record self.late"
        );
        assert!(bad_dec.finish().is_err());

        // P0-3: Decoder emits VoiceKanaAbsent immediately when `}` or `follow_beat` arrives without voice_kana.
        let ja_single_c = contract(BeatMode::Single, SpeechContractOptions::default());
        let mut dec_no_kana = ja_single_c.decoder(Control::default());
        let evs_single = dec_no_kana
            .feed(r#"{"inner_thought":"a","voice":"hello"}"#)
            .expect("feed ok");
        assert!(
            evs_single.iter().any(|e| matches!(e, DecoderEvent::VoiceKanaAbsent)),
            "Single without voice_kana must emit VoiceKanaAbsent immediately on `}}`"
        );

        let ja_double_c = contract(BeatMode::Double, SpeechContractOptions::default());
        let mut dec_double_no_kana = ja_double_c.decoder(Control::default());
        let evs_before_fb_end = dec_double_no_kana
            .feed(r#"{"voice":"Wait!","follow_beat":{"pause_ms":900,"voice":"Coming"#)
            .expect("partial double feed ok");
        assert!(
            evs_before_fb_end.iter().any(|e| matches!(e, DecoderEvent::VoiceKanaAbsent)),
            "Double without Beat-1 voice_kana must emit VoiceKanaAbsent immediately on follow_beat key"
        );
        for &pace in PACES {
            let b = json!({"pace": pace, "whisper_tail": false});
            let valid = validate_body(&b, false).expect("valid pace");
            daily.validate_raw_request(&valid).expect("daily allows all 3 paces");
        }
        assert_eq!(PACES.len(), 3);
        assert!(validate_body(&json!({"whisper_tail": "true"}), false).is_err());
        assert!(validate_body(&json!({"mood": "unknown_mood"}), false).is_err());
        assert!(validate_body(&json!({"pace": "rapid"}), false).is_err());

        let fx = protocol_fx();
        let ja_single = contract(BeatMode::Single, SpeechContractOptions::default());
        let mut dec = ja_single.decoder(Control::default());
        let mut seen_events: Vec<&'static str> = Vec::new();
        let mut got_kana = None;
        for b in fx["fsm_ja_kana_ok"].as_str().unwrap().as_bytes() {
            for ev in dec.feed_bytes(&[*b]).unwrap() {
                match ev {
                    DecoderEvent::Body(_) => seen_events.push("body"),
                    DecoderEvent::Voice(_) => {
                        if seen_events.last() != Some(&"voice") {
                            seen_events.push("voice");
                        }
                    }
                    DecoderEvent::VoiceKana(k) => {
                        got_kana = Some(k);
                        seen_events.push("voice_kana");
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(seen_events, vec!["body", "voice", "voice_kana"]);
        let res = dec.finish().unwrap();
        assert_eq!(res.voice_kana, got_kana);
        assert!(res.voice_kana.is_some());

        // Double beat JA with Beat-1 and follow_beat voice_kana.
        let ja_double = contract(BeatMode::Double, SpeechContractOptions::default());
        let res_double = ja_double
            .decode(fx["fsm_ja_double_kana_ok"].as_str().unwrap())
            .expect("ja double with kana");
        assert!(res_double.voice_kana.is_some());
        assert!(res_double.follow_voice_kana().is_some());

        // ASCII letters inside voice_kana must be rejected.
        assert!(ja_single
            .decode(r#"{"inner_thought":"x","voice":"16GB","voice_kana":"16GB"}"#)
            .is_err());
        // CJK Kanji inside voice_kana (single, Ext-A, Compatibility, or double follow_beat) must be rejected.
        for bad_key in [
            "voice_kana_bad_kanji_single",
            "voice_kana_bad_kanji_ext",
            "voice_kana_bad_kanji_compat",
        ] {
            let err = ja_single
                .decode(fx[bad_key].as_str().unwrap())
                .expect_err("kanji in voice_kana must fail");
            assert!(
                err.0.contains("kanji"),
                "expected kanji error for {bad_key}, got: {}",
                err.0
            );
        }
        assert!(
            ja_double
                .decode(fx["voice_kana_bad_kanji_double_fb"].as_str().unwrap())
                .is_err(),
            "kanji inside follow_beat.voice_kana must fail"
        );
        // Pure katakana/hiragana/punctuation inside voice_kana must pass.
        for ok_key in [
            "voice_kana_ok_katakana_punct",
            "voice_kana_ok_pure_katakana",
        ] {
            let res = ja_single
                .decode(fx[ok_key].as_str().unwrap())
                .expect("pure kana voice_kana must pass");
            assert!(res.voice_kana.is_some(), "missing voice_kana for {ok_key}");
        }
        // Retired Route-A reply field must be rejected.
        assert!(ja_single
            .decode(r#"{"inner_thought":"x","reply":"hi"}"#)
            .is_err());
    }
}
