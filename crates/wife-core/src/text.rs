//! Shared Unicode punctuation and sentence-boundary classification predicates.
//!
//! Single source of truth across `wife-mind`, `wife-services`, and `wife-ui` so
//! code never duplicates ad-hoc hex arrays for punctuation checks. All source code
//! stays pure ASCII; human-facing separators live in `locales/*.toml`.

/// Strong sentence-ending boundaries (full stops, exclamations, questions, ellipsis, newline).
#[inline]
pub fn is_strong_sentence_end(c: char) -> bool {
    matches!(
        c as u32,
        0x3002 | 0xFF01 | 0xFF1F | 0x2026 | 0x0021 | 0x003F | 0x000A
    )
}

/// Sentence-ending boundary without ellipsis (used for streaming splitters that chain ellipsis).
#[inline]
pub fn is_hard_sentence_end(c: char) -> bool {
    matches!(c as u32, 0x3002 | 0xFF01 | 0xFF1F | 0x0021 | 0x003F | 0x000A)
}

/// Soft clause-level separators (commas, enumeration comma, semicolons, colons, em-dash, whitespace).
#[inline]
pub fn is_soft_boundary(c: char) -> bool {
    matches!(
        c as u32,
        0xFF0C | 0x002C | 0x3001 | 0xFF1B | 0x003B | 0xFF1A | 0x003A | 0x2014 | 0x0009 | 0x0020
    )
}

/// Clause-end punctuation including ellipsis and em-dash (without ASCII space/tab).
#[inline]
pub fn is_clause_punct(c: char) -> bool {
    matches!(
        c as u32,
        0xFF0C | 0x002C | 0x3001 | 0xFF1B | 0x003B | 0xFF1A | 0x003A | 0x2026 | 0x2014
    )
}

/// Comma-like list separators (ASCII comma, fullwidth comma, ideographic comma).
#[inline]
pub fn is_comma_sep(c: char) -> bool {
    matches!(c as u32, 0x002C | 0xFF0C | 0x3001)
}

/// Weak clause break characters (comma, enumeration comma, semicolon, colon).
#[inline]
pub fn is_weak_break(c: char) -> bool {
    matches!(
        c as u32,
        0xFF0C | 0x3001 | 0xFF1B | 0xFF1A | 0x002C | 0x003B | 0x003A
    )
}

/// Streaming break characters (sentence endings, weak breaks, tilde/wave dash).
#[inline]
pub fn is_stream_break(c: char) -> bool {
    is_strong_sentence_end(c) || is_weak_break(c) || matches!(c as u32, 0xFF5E | 0x007E)
}

/// Closing quotation marks and brackets attached to the end of a spoken clause.
#[inline]
pub fn is_closing_punct(c: char) -> bool {
    matches!(
        c as u32,
        0x201D | 0x300D | 0xFF09 | 0x300B | 0x2019 | 0x3011 | 0x0029 | 0x005D
    )
}

/// Opening quotation marks and brackets.
#[inline]
pub fn is_opening_punct(c: char) -> bool {
    matches!(
        c as u32,
        0x201C | 0x300C | 0xFF08 | 0x300A | 0x2018 | 0x3010 | 0x0028 | 0x005B
    )
}

/// Punctuation that chains tightly across adjacent tokens (ellipsis, em-dash, sentence ends).
#[inline]
pub fn is_chainable_punct(c: char) -> bool {
    matches!(
        c as u32,
        0x2026 | 0x2014 | 0xFF01 | 0xFF1F | 0x0021 | 0x003F | 0x3002
    )
}

/// Colon separator (ASCII or fullwidth).
#[inline]
pub fn is_colon(c: char) -> bool {
    matches!(c as u32, 0x003A | 0xFF1A)
}

/// Semicolon or colon separator (ASCII or fullwidth).
#[inline]
pub fn is_semi_or_colon(c: char) -> bool {
    matches!(c as u32, 0x003B | 0xFF1B | 0x003A | 0xFF1A)
}

/// Trailing sentence terminator used to score completed speech lines.
#[inline]
pub fn is_terminal_punct(c: char) -> bool {
    matches!(
        c as u32,
        0x002E | 0x0021 | 0x003F | 0x3002 | 0xFF01 | 0xFF1F | 0x2026
    )
}

/// Trailing exclamation or question mark (ASCII or fullwidth).
#[inline]
pub fn is_excl_or_question(c: char) -> bool {
    matches!(c as u32, 0x0021 | 0x003F | 0xFF01 | 0xFF1F)
}

/// Trailing conversational punctuation / whitespace safe to trim from ends.
#[inline]
pub fn is_trailing_punct_or_space(c: char) -> bool {
    c.is_whitespace()
        || is_strong_sentence_end(c)
        || is_weak_break(c)
        || is_closing_punct(c)
        || is_opening_punct(c)
        || matches!(
            c as u32,
            0x002E | 0x007E | 0x0027 | 0x0022 | 0x003C | 0x003E | 0x2014 | 0xFF5E | 0x00B7
        )
}

/// Clause-level memory tokenizer punctuation separator.
#[inline]
pub fn is_memory_punct_sep(c: char) -> bool {
    matches!(c as u32, 0xFF0C | 0x3001 | 0xFF1B | 0x3002)
}

/// OCR punctuation / symbol noise predicate.
#[inline]
pub fn is_ocr_punct_or_space(c: char) -> bool {
    c.is_whitespace()
        || is_comma_sep(c)
        || is_excl_or_question(c)
        || is_closing_punct(c)
        || is_opening_punct(c)
        || is_colon(c)
        || matches!(
            c as u32,
            0x3002 | 0x002E | 0x0022 | 0x0027 | 0x002D | 0x005F | 0x007C | 0x007E | 0x2014 | 0x00B7
        )
}

/// Basic CJK ideograph / kana range check (used only for visual density / OCR line stats).
#[inline]
pub fn is_cjk_or_kana(c: char) -> bool {
    matches!(c as u32, 0x3400..=0x9FFF | 0x3040..=0x30FF)
}

#[inline]
pub fn is_han_ideograph(c: char) -> bool {
    matches!(c as u32, 0x3400..=0x9FFF)
}

/// Spoken/written word-character predicate covering Latin, Greek, Cyrillic, CJK, and Hangul.
#[inline]
pub fn is_word_script_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || matches!(
            c as u32,
            0x00C0..=0x024F
                | 0x0370..=0x03FF
                | 0x0400..=0x04FF
                | 0x3040..=0x30FF
                | 0x3400..=0x4DBF
                | 0x4E00..=0x9FFF
                | 0xAC00..=0xD7AF
                | 0xF900..=0xFAFF
                | 0xFF10..=0xFF19
                | 0xFF21..=0xFF3A
                | 0xFF41..=0xFF5A
        )
}

/// Character predicate for ASR / transcript punctuation-only guards (non-whitespace, non-alphanumeric).
#[inline]
pub fn is_splitter_punct(c: char) -> bool {
    is_hard_sentence_end(c) || is_clause_punct(c) || is_closing_punct(c)
}

/// Note-closing/quote-boundary predicate used in voice sentence chunking.
#[inline]
pub fn is_clause_end_or_closing(c: char) -> bool {
    matches!(
        c as u32,
        0x201D | 0x300D | 0xFF09 | 0x300B | 0xFF01 | 0xFF1F
    )
}

// Structural text delimiters. Display strings come from the locale catalog.
pub const BOM: char = char::from_u32(0xfeff).unwrap();
pub const ELLIPSIS: char = char::from_u32(0x2026).unwrap();
pub const EM_DASH: char = char::from_u32(0x2014).unwrap();
pub const MIDDLE_DOT: char = char::from_u32(0xb7).unwrap();
pub const BULLET: char = char::from_u32(0x2022).unwrap();
pub const JOINER: char = char::from_u32(0x200d).unwrap();
