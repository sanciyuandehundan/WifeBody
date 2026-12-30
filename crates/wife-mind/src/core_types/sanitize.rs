//! Layer 0 text normalization, token estimation, and streaming sentence-boundary splitter.
//! Zero regexes, zero programmatic NLP, zero imports from Layers 1-3.

use serde_json::Value;

/// Deterministic control-character / newline normalization for single-line structured sensor
/// fields. Zero regexes and zero natural-language word removal.
pub fn sanitize_untrusted_external_text(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    raw.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Approximate token counter (CJK ~1 token, ASCII words ~4 chars/token, digits ~3 chars/token).
pub fn approx_token_count(text: &str) -> usize {
    let mut count = 0;
    let mut run = 0;
    let mut width = 0;
    for c in text.chars() {
        let next = if c.is_ascii_alphabetic() {
            4
        } else if c.is_ascii_digit() {
            3
        } else {
            0
        };
        if next == 0 || next != width || run == width {
            run = 0;
        }
        if run == 0 && c != ' ' {
            count += if c.len_utf8() == 4 { 2 } else { 1 };
        }
        width = next;
        run += 1;
    }
    count
}

pub fn addon_name(id: &str) -> &str {
    match id {
        "wife-mobile" => "mobile",
        "vr-wife" => "vr",
        other => other,
    }
}

/// Display label derived directly from the OS process name (zero hardcoded third-party app tables).
pub fn program_label(process: &str) -> String {
    let trimmed = process.trim();
    trimmed
        .strip_suffix(".exe")
        .or_else(|| trimmed.strip_suffix(".EXE"))
        .unwrap_or(trimmed)
        .to_string()
}

pub fn field_str(value: &Value) -> String {
    match value {
        Value::Object(map) => map
            .iter()
            .filter_map(|(k, v)| {
                let s = field_str(v);
                if s.is_empty() {
                    None
                } else {
                    Some(format!("{k}: {s}"))
                }
            })
            .collect::<Vec<_>>()
            .join("; "),
        Value::Array(arr) => arr
            .iter()
            .map(field_str)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(", "),
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => String::new(),
    }
}

pub fn input_label(input_type: &str) -> Option<&'static str> {
    match input_type {
        "text" => Some("text"),
        "voice" => Some("voice"),
        "photo" => Some("photo"),
        _ => None,
    }
}

#[inline]
fn is_break_char(c: char) -> bool {
    wife_core::text::is_stream_break(c) || c == '\n'
}

/// Pure streaming sentence-boundary splitter. Never rewrites or strips text.
#[derive(Default)]
pub struct Saying {
    held: String,
}

impl Saying {
    pub fn feed(&mut self, piece: &str) -> String {
        self.held.push_str(piece);
        let cut = self
            .held
            .char_indices()
            .filter(|&(_, ch)| is_break_char(ch))
            .map(|(idx, ch)| idx + ch.len_utf8())
            .last()
            .unwrap_or(0);
        let out = self.held[..cut].to_string();
        self.held = self.held[cut..].to_string();
        out
    }

    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

pub fn checked(reply: &str) -> String {
    let mut saying = Saying::default();
    let mut text = saying.feed(reply);
    text.push_str(&saying.flush());
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream_char_by_char(input: &str) -> String {
        let mut s = Saying::default();
        let mut out = String::new();
        for ch in input.chars() {
            out.push_str(&s.feed(&ch.to_string()));
        }
        out.push_str(&s.flush());
        out
    }

    #[test]
    fn saying_preserves_full_text_without_rewriting() {
        let sample = "Hello there. Wait a second! Really?";
        assert_eq!(stream_char_by_char(sample), sample);
        assert_eq!(checked(sample), sample);
    }

    #[test]
    fn sanitize_normalizes_control_chars_without_word_filtering() {
        assert_eq!(
            sanitize_untrusted_external_text("hello\n\t  world\r\nagain"),
            "hello world again"
        );
    }
}
