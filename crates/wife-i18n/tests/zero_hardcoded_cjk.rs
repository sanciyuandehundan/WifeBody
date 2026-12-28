//! Zero-CJK permanent gate across the entire codebase.
//!
//! Scans EVERY `.rs`, `.cu`, `.cuh`, `.c`, `.h`, `.m`, `.swift`, `.kt`, `.java`,
//! `.py`, `.ps1`, `.js`, `.ts`, `.sh`, `.bat`, and iOS `.yml` file across:
//! - all 7 Rust crates (`src/`, `tests/`, `build.rs`, `cuda/`)
//! - `mobile/pc/`
//! - `mobile/android/`
//! - `mobile/ios/`
//! - `scripts/`
//! - `resources/`
//!
//! Rejects with zero exemptions:
//! 1. Raw CJK/fullwidth characters across all CJK, Kana, Hangul, Bopomofo, Compatibility, and Fullwidth blocks.
//! 2. Any `braced Unicode` or `\uXXXX` escape sequence decoding into those blocks.

use std::{
    fs,
    path::{Path, PathBuf},
};

#[inline]
fn is_cjk_or_fullwidth_codepoint(code: u32) -> bool {
    matches!(
        code,
        0x2E80..=0x2EFF
            | 0x3000..=0x303F
            | 0x3040..=0x30FF
            | 0x3100..=0x312F
            | 0x3130..=0x318F
            | 0x31C0..=0x31EF
            | 0x3200..=0x33FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xAC00..=0xD7AF
            | 0xF900..=0xFAFF
            | 0xFE30..=0xFE4F
            | 0xFF00..=0xFFEF
            | 0x20000..=0x2FA1F
    )
}

#[inline]
fn is_cjk_or_fullwidth(c: char) -> bool {
    is_cjk_or_fullwidth_codepoint(c as u32)
}

fn find_escaped_cjk(line: &str) -> Option<String> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i + 3 < bytes.len() {
        if bytes[i] == b'\\' && bytes[i + 1] == b'u' {
            if bytes[i + 2] == b'{' {
                if let Some(rel_end) = line[i + 3..].find('}') {
                    let hexs = &line[i + 3..i + 3 + rel_end];
                    if (4..=6).contains(&hexs.len())
                        && hexs.bytes().all(|b| b.is_ascii_hexdigit())
                    {
                        if let Ok(code) = u32::from_str_radix(hexs, 16) {
                            if is_cjk_or_fullwidth_codepoint(code) {
                                return Some(format!("{}{{{hexs}}}", "\\u"));
                            }
                        }
                    }
                }
            } else if i + 6 <= bytes.len() {
                let hexs = &line[i + 2..i + 6];
                if hexs.bytes().all(|b| b.is_ascii_hexdigit()) {
                    if let Ok(code) = u32::from_str_radix(hexs, 16) {
                        if is_cjk_or_fullwidth_codepoint(code) {
                            return Some(format!("{}{hexs}", "\\u"));
                        }
                    }
                }
            }
        }
        i += 1;
    }
    None
}

fn scan_source(source: &str) -> Vec<(usize, String)> {
    let mut hits = Vec::new();
    for (idx, line) in source.lines().enumerate() {
        if let Some(ch) = line.chars().find(|&c| is_cjk_or_fullwidth(c)) {
            hits.push((idx + 1, format!("U+{:04X}", ch as u32)));
        } else if let Some(esc) = find_escaped_cjk(line) {
            hits.push((idx + 1, esc));
        }
    }
    hits
}

fn should_skip_dir(name: &str) -> bool {
    matches!(
        name,
        "target" | ".venv" | ".build" | "build" | "DerivedData" | "Pods" | ".gradle" | "__pycache__" | ".git" | "node_modules"
    )
}

fn collect_files(dir: &Path, exts: &[&str], out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            let name = entry.file_name();
            if !should_skip_dir(&name.to_string_lossy()) {
                collect_files(&path, exts, out);
            }
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| exts.iter().any(|x| e.eq_ignore_ascii_case(x)))
        {
            out.push(path);
        }
    }
}

#[test]
fn entire_codebase_has_zero_cjk_or_escaped_cjk_anywhere() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let crates = repo_root.join("crates");
    let mut files = Vec::new();

    for name in [
        "wife-i18n",
        "wife-core",
        "wife-infer",
        "wife-mind",
        "wife-services",
        "wife-ui",
        "wife-app",
    ] {
        let crate_dir = crates.join(name);
        collect_files(
            &crate_dir.join("src"),
            &["rs", "ps1", "html", "css", "js"],
            &mut files,
        );
        collect_files(
            &crate_dir.join("assets"),
            &["html", "css", "js"],
            &mut files,
        );
        collect_files(&crate_dir.join("tests"), &["rs"], &mut files);
        collect_files(&crate_dir.join("cuda"), &["cu", "cuh"], &mut files);
        let build_rs = crate_dir.join("build.rs");
        if build_rs.is_file() {
            files.push(build_rs);
        }
    }
    collect_files(&repo_root.join("mobile/pc"), &["py", "ps1", "js", "ts"], &mut files);
    collect_files(&repo_root.join("mobile/android"), &["kt", "java"], &mut files);
    collect_files(
        &repo_root.join("mobile/ios"),
        &["swift", "m", "h", "c", "yml", "yaml"],
        &mut files,
    );
    collect_files(&repo_root.join("scripts"), &["py", "ps1"], &mut files);
    collect_files(&repo_root.join("resources"), &["py", "ps1", "js", "ts", "sh", "bat"], &mut files);
    files.sort();

    let mut violations = Vec::new();
    for file in files {
        let Ok(content) = fs::read_to_string(&file) else {
            continue;
        };
        for (line, tag) in scan_source(&content) {
            let rel = file.strip_prefix(repo_root).unwrap_or(&file);
            violations.push(format!("{}:{line}: {tag}", rel.display()));
        }
    }
    assert!(
        violations.is_empty(),
        "found {} CJK / fullwidth / escaped line(s):\n{}",
        violations.len(),
        violations.join("\n")
    );
}

#[test]
fn detects_cjk_fullwidth_and_escapes_without_range_bypass() {
    let c_zh = char::from_u32(0x4E2D).unwrap();
    let c_ja = char::from_u32(0x304B).unwrap();
    let c_fw = char::from_u32(0xFF0C).unwrap();
    let c_ko = char::from_u32(0xD55C).unwrap();
    let esc_word = format!("let x = \"{}{{{}}}\";", "\\u", "51ef");
    let esc_bypass_try = format!("let x = \"{}{{{}}}\"; // a..=b", "\\u", "4e00");
    let sample = format!(
        "// {c_zh}\nlet s = \"{c_ja}\";\nlet p = '{c_fw}';\n#[cfg(test)] mod t {{ fn f() {{ tracing::debug!(\"{c_ko}\"); }} }}\n{esc_word}\n{esc_bypass_try}\n",
    );
    let hits = scan_source(&sample);
    assert_eq!(hits.len(), 6);
    for (i, hit) in hits.iter().enumerate() {
        assert_eq!(hit.0, i + 1);
    }
}
