use std::{collections::BTreeMap, fs, path::Path};

pub const LANGS: [&str; 3] = ["zh", "ja", "en"];
pub const HIS_FILES: [&str; 4] = [
    "prompt_aux.toml",
    "ui_main.toml",
    "ui_settings.toml",
    "errors.toml",
];
pub const HER_FILES: [&str; 3] = [
    "prompt_core.toml",
    "prompt_capabilities.toml",
    "prompt_slots.toml",
];

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct I18nError(String);

#[derive(Debug, Clone)]
pub struct Template {
    pub args: Vec<String>,
    // Alternating literal fragments and indices into the canonical signature.
    pub literals: Vec<String>,
    pub slots: Vec<usize>,
}

fn identifier(s: &str) -> bool {
    s.starts_with(|c: char| c.is_ascii_lowercase())
        && s.split('_').all(|word| {
            !word.is_empty()
                && word
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        })
}

impl Template {
    pub fn parse(text: &str) -> Result<Self, &'static str> {
        if text.trim().is_empty() {
            return Err("empty value");
        }
        let mut literals = Vec::new();
        let mut names = Vec::new();
        let mut literal = String::new();
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '{' | '}' if chars.next_if_eq(&c).is_some() => literal.push(c),
                '}' => return Err("unmatched closing brace"),
                '{' => {
                    let mut name = String::new();
                    loop {
                        match chars.next() {
                            Some('}') => break,
                            Some(c) => name.push(c),
                            None => return Err("unclosed placeholder"),
                        }
                    }
                    if !identifier(&name) {
                        return Err("expected {snake_case}");
                    }
                    literals.push(std::mem::take(&mut literal));
                    names.push(name);
                }
                _ => literal.push(c),
            }
        }
        literals.push(literal);
        let mut args = names.clone();
        // Keep translation calls in source -> destination order, independent of word order.
        args.sort_by(|a, b| (a != "src_lang", a).cmp(&(b != "src_lang", b)));
        args.dedup();
        let slots = names
            .iter()
            .map(|n| args.iter().position(|a| a == n).unwrap())
            .collect();
        Ok(Self {
            args,
            literals,
            slots,
        })
    }
}

pub type Entries = BTreeMap<String, Template>;
pub struct Catalog {
    pub languages: [Entries; 3],
    pub hash: String,
}

fn flatten(lang: &str, path: &str, table: toml::Table, out: &mut Entries) -> Result<(), I18nError> {
    if table.is_empty() {
        return Err(I18nError(format!("{lang}/{path}: empty table")));
    }
    for (key, value) in table {
        let sep = if path.ends_with(':') { "" } else { "." };
        let path = format!("{path}{sep}{key}");
        let error = |reason: &str| I18nError(format!("{lang}/{path}: {reason}"));
        if !identifier(&key) {
            return Err(error("expected snake_case key"));
        }
        match value {
            toml::Value::Table(children) => flatten(lang, &path, children, out)?,
            toml::Value::String(text) => {
                let parsed = Template::parse(&text).map_err(error)?;
                out.insert(path, parsed);
            }
            _ => return Err(error("expected string")),
        }
    }
    Ok(())
}

pub fn validate<'a, S: AsRef<str> + std::fmt::Debug + 'a>(
    lang: &str,
    master: impl Iterator<Item = (&'a str, &'a [S])>,
    actual: &Entries,
) -> Result<(), I18nError> {
    let mut entries = actual.iter();
    for (path, args) in master {
        let Some((key, other)) = entries.next() else {
            return Err(I18nError(format!("{lang}/{path}: missing key")));
        };
        if key.as_str() < path {
            return Err(I18nError(format!("{lang}/{key}: orphan key")));
        }
        if key != path {
            return Err(I18nError(format!("{lang}/{path}: missing key")));
        }
        if args
            .iter()
            .map(AsRef::as_ref)
            .ne(other.args.iter().map(String::as_str))
        {
            return Err(I18nError(format!(
                "{lang}/{path}: expected {args:?}, got {:?}",
                other.args
            )));
        }
    }
    if let Some((path, _)) = entries.next() {
        return Err(I18nError(format!("{lang}/{path}: orphan key")));
    }
    Ok(())
}

pub fn load(dir: &Path) -> Result<Catalog, I18nError> {
    let mut languages: [Entries; 3] = Default::default();
    let mut hash = blake3::Hasher::new();
    for (index, lang) in LANGS.into_iter().enumerate() {
        let folder = dir.join(lang);
        let io = |e: std::io::Error| I18nError(format!("{lang}/*: {e}"));
        for item in fs::read_dir(&folder).map_err(io)? {
            let path = item.map_err(io)?.path();
            if path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
            {
                let name = path.file_name().unwrap().to_string_lossy();
                let allowed = HIS_FILES.contains(&name.as_ref())
                    || (lang == "ja" && HER_FILES.contains(&name.as_ref()));
                if !allowed {
                    return Err(I18nError(format!("{lang}/{name}: orphan file")));
                }
            }
        }
        for file in HIS_FILES {
            let source = fs::read_to_string(folder.join(file))
                .map_err(|e| I18nError(format!("{lang}/{file}: {e}")))?;
            if file.starts_with("prompt_") {
                // Fixed language/file order, length-prefixed UTF-8 to preserve file boundaries.
                hash.update(&(source.len() as u64).to_le_bytes());
                hash.update(source.as_bytes());
            }
            let table = source
                .parse::<toml::Table>()
                .map_err(|e| I18nError(format!("{lang}/{file}: {e}")))?;
            flatten(lang, &format!("{file}:"), table, &mut languages[index])?;
        }
        if index != 0 {
            validate(
                lang,
                languages[0]
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.args.as_slice())),
                &languages[index],
            )?;
        }
    }

    // Companion prompt files (her_lang) exist strictly in locales/ja/ ONLY.
    let ja_folder = dir.join("ja");
    let mut her_entries = Entries::new();
    for file in HER_FILES {
        let source = fs::read_to_string(ja_folder.join(file))
            .map_err(|e| I18nError(format!("ja/{file}: {e}")))?;
        hash.update(&(source.len() as u64).to_le_bytes());
        hash.update(source.as_bytes());
        let table = source
            .parse::<toml::Table>()
            .map_err(|e| I18nError(format!("ja/{file}: {e}")))?;
        flatten("ja", &format!("{file}:"), table, &mut her_entries)?;
    }
    for lang_entries in &mut languages {
        for (k, v) in &her_entries {
            lang_entries.insert(k.clone(), v.clone());
        }
    }

    Ok(Catalog {
        languages,
        hash: hash.finalize().to_hex().to_string(),
    })
}
