//! Layer 2a (`senses/text_sanitize`): Shared pure sensor-text sanitization and repeat-loop guard.
//!
//! Breaks `vision -> e4b_audio` coupling: every sense calls `senses::text_sanitize` directly
//! with ZERO cross-sense imports, ZERO regular expressions, and ZERO programmatic NLP.

pub use crate::engines::traits::{
    has_char_repeat_loop, sanitize_external_data_field, sanitize_sensor_output,
};

/// Truncate a UTF-8 string cleanly at a char boundary within `max_chars` (structural budget guard only).
pub fn clamp_chars(raw: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let trimmed = raw.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let keep = max_chars.saturating_sub(1);
    let mut out: String = trimmed.chars().take(keep).collect();
    out.push(wife_core::text::ELLIPSIS);
    out
}

/// Sanitize and reject empty or char-repeat-loop degenerate sensor strings.
pub fn clean_sensor_line(raw: &str) -> Option<String> {
    let s = sanitize_sensor_output(raw)?;
    if s.is_empty() || has_char_repeat_loop(&s) {
        return None;
    }
    Some(s)
}
