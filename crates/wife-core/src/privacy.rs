//! Deterministic secret and PII redactor (zero regexes, 100% pure Rust scanners).

use serde_json::Value;

/// Cloud redaction mode driven by `WifeConfig::privacy_mode` / `cloud_permissions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrivacyMode {
    NoPrivacy,
    ConditionalPrivacy,
    FullPrivacy,
}

pub const REDACTION_LEVELS: &[&str] = &["basic", "enhanced", "maximum"];
pub const REDACTED: &str = "[REDACTED]";

pub fn is_os_shell_process(process: &str) -> bool {
    let lower = process.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    os_shell_table().os_shell.iter().any(|s| s == &lower)
}

pub fn is_dwell_shell_process(process: &str) -> bool {
    let lower = process.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    os_shell_table().dwell_shell.iter().any(|s| s == &lower)
}

struct SystemProcessTable {
    os_shell: Vec<String>,
    dwell_shell: Vec<String>,
}

fn os_shell_table() -> &'static SystemProcessTable {
    static TABLE: std::sync::OnceLock<SystemProcessTable> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let parsed: Value = serde_json::from_str(crate::embedded_assets::SYSTEM_PROCESSES_JSON)
            .unwrap_or(Value::Null);
        let load = |key: &str| {
            parsed[key]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.trim().to_ascii_lowercase()))
                        .collect()
                })
                .unwrap_or_default()
        };
        SystemProcessTable {
            os_shell: load("os_shell"),
            dwell_shell: load("dwell_shell"),
        }
    })
}

/// Process-ID-level privacy matching (zero title guessing and zero hardcoded third-party app lists).
/// User-specified blocked apps live in `PreferencePolicy.block_processes`, and semantic privacy
/// detection is handled by `ProcessClassifierCache`.
pub fn is_private_process(process: &str) -> bool {
    let name = process.trim().to_ascii_lowercase();
    matches!(name.as_str(), "consent.exe" | "consent")
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn redact_pem_private_keys(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find("-----BEGIN ") {
        let after_begin = &rest[start + 11..];
        let Some(end_begin) = after_begin.find("PRIVATE KEY-----") else {
            out.push_str(&rest[..start + 11]);
            rest = after_begin;
            continue;
        };
        let label = &after_begin[..end_begin];
        if !label.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b' ') {
            out.push_str(&rest[..start + 11]);
            rest = after_begin;
            continue;
        }
        let body_start = start + 11 + end_begin + 16;
        let body = &rest[body_start..];
        if let Some(end_pos) = body.find("-----END ") {
            let after_end = &body[end_pos + 9..];
            if let Some(close) = after_end.find("PRIVATE KEY-----") {
                out.push_str(&rest[..start]);
                out.push_str(REDACTED);
                rest = &after_end[close + 16..];
                continue;
            }
        }
        out.push_str(&rest[..body_start]);
        rest = body;
    }
    out.push_str(rest);
    out
}

fn redact_kv_secrets(input: &str, keys: &[&str], whole_line_keys: &[&str]) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let at_boundary = i == 0 || !is_word_byte(bytes[i - 1]);
        if at_boundary {
            let mut matched = false;
            for &key in whole_line_keys {
                let klen = key.len();
                if i + klen <= bytes.len() && bytes[i..i + klen].eq_ignore_ascii_case(key.as_bytes()) {
                    let mut j = i + klen;
                    while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                        j += 1;
                    }
                    if j < bytes.len() && (bytes[j] == b':' || bytes[j] == b'=') {
                        j += 1;
                        while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                            j += 1;
                        }
                        out.push_str(&input[i..j]);
                        out.push_str(REDACTED);
                        while j < bytes.len() && bytes[j] != b'\r' && bytes[j] != b'\n' {
                            j += 1;
                        }
                        i = j;
                        matched = true;
                        break;
                    }
                }
            }
            if matched {
                continue;
            }
            for &key in keys {
                let klen = key.len();
                if i + klen <= bytes.len() && bytes[i..i + klen].eq_ignore_ascii_case(key.as_bytes()) {
                    let mut j = i + klen;
                    while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                        j += 1;
                    }
                    if j < bytes.len() && (bytes[j] == b':' || bytes[j] == b'=') {
                        j += 1;
                        while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                            j += 1;
                        }
                        let val_start = j;
                        while j < bytes.len()
                            && !matches!(bytes[j], b' ' | b'\t' | b',' | b';' | b']' | b'}' | b'\r' | b'\n')
                        {
                            j += 1;
                        }
                        if j > val_start {
                            out.push_str(&input[i..val_start]);
                            out.push_str(REDACTED);
                            i = j;
                            matched = true;
                            break;
                        }
                    }
                }
            }
            if matched {
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_bearer_tokens(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let at_boundary = i == 0 || !is_word_byte(bytes[i - 1]);
        if at_boundary && i + 7 <= bytes.len() && bytes[i..i + 6].eq_ignore_ascii_case(b"bearer") {
            let mut j = i + 6;
            if j < bytes.len() && bytes[j].is_ascii_whitespace() {
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let start = j;
                while j < bytes.len()
                    && (bytes[j].is_ascii_alphanumeric()
                        || matches!(bytes[j], b'.' | b'_' | b'~' | b'+' | b'/' | b'=' | b'-'))
                {
                    j += 1;
                }
                if j - start >= 8 {
                    out.push_str("Bearer ");
                    out.push_str(REDACTED);
                    i = j;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_api_key_prefixes(input: &str) -> String {
    let prefixes: &[(&[u8], usize)] = &[
        (b"sk-", 16),
        (b"ghp_", 20),
        (b"gho_", 20),
        (b"ghu_", 20),
        (b"ghs_", 20),
        (b"ghr_", 20),
        (b"AKIA", 16),
        (b"AIza", 20),
    ];
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let at_boundary = i == 0 || !is_word_byte(bytes[i - 1]);
        let mut matched = false;
        if at_boundary {
            for &(pref, min_tail) in prefixes {
                if i + pref.len() <= bytes.len() && &bytes[i..i + pref.len()] == pref {
                    let mut j = i + pref.len();
                    while j < bytes.len()
                        && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'-')
                    {
                        j += 1;
                    }
                    if j - (i + pref.len()) >= min_tail && (j == bytes.len() || !is_word_byte(bytes[j])) {
                        out.push_str(REDACTED);
                        i = j;
                        matched = true;
                        break;
                    }
                }
            }
        }
        if !matched {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn redact_win_user_paths(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let at_boundary = i == 0 || !is_word_byte(bytes[i - 1]);
        if at_boundary
            && i + 9 <= bytes.len()
            && bytes[i].is_ascii_alphabetic()
            && bytes[i + 1..i + 9].eq_ignore_ascii_case(b":\\users\\")
        {
            out.push_str(&input[i..i + 9]);
            out.push_str("<user>");
            let mut j = i + 9;
            while j < bytes.len() && !matches!(bytes[j], b'\\' | b'\r' | b'\n') {
                j += 1;
            }
            i = j;
            continue;
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_emails(input: &str) -> String {
    let is_local = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'+' | b'-');
    let is_dom = |b: u8| b.is_ascii_alphanumeric() || b == b'-';
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let prev_ok = i == 0 || !is_local(bytes[i - 1]);
        if prev_ok && is_local(bytes[i]) {
            let mut j = i;
            while j < bytes.len() && is_local(bytes[j]) {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'@' && j > i {
                let mut k = j + 1;
                let mut dots = 0usize;
                let mut label_len = 0usize;
                let mut ok = true;
                while k < bytes.len() {
                    if is_dom(bytes[k]) {
                        label_len += 1;
                        k += 1;
                    } else if bytes[k] == b'.' && label_len > 0 {
                        dots += 1;
                        label_len = 0;
                        k += 1;
                    } else {
                        break;
                    }
                }
                if dots == 0 || label_len == 0 {
                    ok = false;
                }
                if ok {
                    out.push_str(REDACTED);
                    i = k;
                    continue;
                }
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_urls(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let at_boundary = i == 0 || !is_word_byte(bytes[i - 1]);
        let matched_len = if at_boundary {
            if bytes[i..].len() >= 8 && bytes[i..i + 8].eq_ignore_ascii_case(b"https://") {
                Some(8)
            } else if bytes[i..].len() >= 7 && bytes[i..i + 7].eq_ignore_ascii_case(b"http://") {
                Some(7)
            } else if bytes[i..].len() >= 6 && bytes[i..i + 6].eq_ignore_ascii_case(b"ftp://") {
                Some(6)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(plen) = matched_len {
            let mut j = i + plen;
            while j < bytes.len()
                && !bytes[j].is_ascii_whitespace()
                && !matches!(bytes[j], b']' | b'[' | b'<' | b'>' | b'{' | b'}' | b'"' | b'\'')
            {
                j += 1;
            }
            if j > i + plen {
                out.push_str(REDACTED);
                i = j;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_unix_home_paths(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let plen = if bytes[i..].len() >= 6 && bytes[i..i + 6].eq_ignore_ascii_case(b"/home/") {
            Some(6)
        } else if bytes[i..].len() >= 7 && bytes[i..i + 7].eq_ignore_ascii_case(b"/users/") {
            Some(7)
        } else {
            None
        };
        if let Some(p) = plen {
            let mut j = i + p;
            while j < bytes.len() && bytes[j] != b'/' && !bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j > i + p {
                out.push_str("/<user>");
                i = j;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_ipv4(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let at_boundary = i == 0 || !is_word_byte(bytes[i - 1]);
        if at_boundary && bytes[i].is_ascii_digit() {
            let mut k = i;
            let mut parts = 0usize;
            let mut ok = true;
            for p in 0..4 {
                let d0 = k;
                while k < bytes.len() && bytes[k].is_ascii_digit() {
                    k += 1;
                }
                let len = k - d0;
                if !(1..=3).contains(&len) {
                    ok = false;
                    break;
                }
                parts += 1;
                if p < 3 {
                    if k < bytes.len() && bytes[k] == b'.' {
                        k += 1;
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && parts == 4 && (k == bytes.len() || !is_word_byte(bytes[k])) {
                out.push_str(REDACTED);
                i = k;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_long_digits(input: &str, min_digits: usize, max_digits: usize) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let at_boundary = i == 0 || !bytes[i - 1].is_ascii_digit();
        if at_boundary && bytes[i].is_ascii_digit() {
            let mut k = i;
            let mut digits = 0usize;
            while k < bytes.len() {
                if bytes[k].is_ascii_digit() {
                    digits += 1;
                    k += 1;
                } else if (bytes[k] == b'-' || bytes[k] == b' ')
                    && k + 1 < bytes.len()
                    && bytes[k + 1].is_ascii_digit()
                    && digits < max_digits
                {
                    k += 1;
                } else {
                    break;
                }
            }
            if (min_digits..=max_digits).contains(&digits)
                && (k == bytes.len() || !bytes[k].is_ascii_digit())
            {
                out.push_str(REDACTED);
                i = k;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_cn_mobile(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let mut j = i;
        if j < bytes.len() && bytes[j] == b'+' {
            j += 1;
        }
        let z0 = j;
        while j < bytes.len() && bytes[j] == b'0' {
            j += 1;
        }
        if j + 2 <= bytes.len() && &bytes[j..j + 2] == b"86" {
            j += 2;
            while j < bytes.len() && (bytes[j] == b'-' || bytes[j] == b' ') {
                j += 1;
            }
        } else if j != i || j != z0 {
            j = i;
        }
        if j + 11 <= bytes.len()
            && bytes[j] == b'1'
            && (b'3'..=b'9').contains(&bytes[j + 1])
            && bytes[j + 2..j + 11].iter().all(|b| b.is_ascii_digit())
            && (j + 11 == bytes.len() || !bytes[j + 11].is_ascii_digit())
        {
            out.push_str(REDACTED);
            i = j + 11;
            continue;
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

pub fn redact(text: &str, level: &str) -> String {
    let max_idx = REDACTION_LEVELS
        .iter()
        .position(|&l| l == level)
        .unwrap_or(2);
    let mut out = redact_pem_private_keys(text);
    out = redact_kv_secrets(
        &out,
        &[
            "api_key",
            "api-key",
            "apikey",
            "authorization",
            "cookie",
            "password",
            "passwd",
            "pwd",
            "secret",
            "token",
        ],
        &["authorization"],
    );
    out = redact_bearer_tokens(&out);
    out = redact_api_key_prefixes(&out);
    out = redact_win_user_paths(&out);
    out = redact_emails(&out);
    if max_idx >= 1 {
        out = redact_urls(&out);
        out = redact_unix_home_paths(&out);
        out = redact_kv_secrets(
            &out,
            &[
                "account_id",
                "account_number",
                "account_no",
                "account",
                "bank_id",
                "bank_number",
                "bank_no",
                "bank",
                "card_id",
                "card_number",
                "card_no",
                "card",
            ],
            &[],
        );
        out = redact_cn_mobile(&out);
        out = redact_ipv4(&out);
    }
    if max_idx >= 2 {
        out = redact_long_digits(&out, 16, 19);
    }
    out
}

/// Applies deterministic secret redaction only to non-`system` messages so system prompts,
/// character cards, and KV-cache prefixes stay byte-identical.
pub fn redact_messages(messages: &[Value], level: &str) -> Vec<Value> {
    messages
        .iter()
        .map(|msg| {
            let mut obj = match msg.as_object() {
                Some(m) => m.clone(),
                None => return msg.clone(),
            };
            if obj.get("role").and_then(Value::as_str) == Some("system") {
                return Value::Object(obj);
            }
            if let Some(content) = obj.get("content").cloned() {
                let cleaned = match content {
                    Value::String(s) => Value::String(redact(&s, level)),
                    Value::Array(arr) => Value::Array(
                        arr.into_iter()
                            .map(|part| {
                                if let Some(mut p) = part.as_object().cloned() {
                                    if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                        p.insert("text".to_string(), Value::String(redact(t, level)));
                                    }
                                    Value::Object(p)
                                } else {
                                    part
                                }
                            })
                            .collect(),
                    ),
                    other => other,
                };
                obj.insert("content".to_string(), cleaned);
            }
            Value::Object(obj)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn authorization_and_private_key_are_redacted() {
        for level in REDACTION_LEVELS {
            let s = redact("Authorization: Bearer DEMO_MARKER_ABC\nnext line", level);
            assert!(!s.contains("DEMO_MARKER"));
            assert!(s.ends_with("next line"));
            let pk = redact(
                "-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----",
                level,
            );
            assert!(!pk.contains("abc"));
            assert!(pk.contains(REDACTED));
        }
    }

    #[test]
    fn deterministic_secrets_only_and_system_messages_untouched() {
        let sample = "date 2026-12-10\nemail: a@b.com\ncard: 6222021234567890123\nurl: https://example.com/a";
        let redacted = redact(sample, "maximum");
        assert!(redacted.contains("2026-12-10"));
        assert!(!redacted.contains("a@b.com"));
        assert!(!redacted.contains("6222021234567890123"));
        assert!(!redacted.contains("https://example.com"));

        let msgs = vec![
            json!({"role": "system", "content": "api_key=should_not_touch a@b.com"}),
            json!({"role": "user", "content": "api_key=sk-secret1234567890 a@b.com"}),
        ];
        let out = redact_messages(&msgs, "basic");
        assert_eq!(out[0]["content"], "api_key=should_not_touch a@b.com");
        assert_eq!(out[1]["content"], "api_key=[REDACTED] [REDACTED]");
    }
}
