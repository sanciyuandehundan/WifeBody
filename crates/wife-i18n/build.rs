#[path = "src/catalog.rs"]
mod catalog;

use std::{collections::BTreeSet, env, fmt::Write, fs, path::PathBuf};

fn variant(name: &str) -> String {
    name.split('_')
        .map(|word| word[..1].to_ascii_uppercase() + &word[1..])
        .collect()
}

fn main() {
    let root = PathBuf::from("../../locales");
    println!("cargo:rerun-if-changed={}", root.display());
    println!("cargo:rerun-if-changed=src/catalog.rs");
    let catalog = catalog::load(&root).unwrap_or_else(|e| panic!("{e}"));
    let mut code = format!(
        "pub const PROMPT_LOCALES_BLAKE3: &str = {:?};\n",
        catalog.hash
    );
    code.push_str("static DATA: &[Entry] = &[\n");
    for (path, template) in &catalog.languages[0] {
        write!(
            code,
            "Entry{{path:{path:?}, args:&{:?}, patterns:[",
            template.args
        )
        .unwrap();
        for lang in &catalog.languages {
            let t = &lang[path];
            write!(code, "(&{:?}, &{:?}),", t.literals, t.slots).unwrap();
        }
        code.push_str("]},\n");
    }
    code.push_str("];\n");
    let mut method_names = BTreeSet::new();
    for (prefix, domain, view, text) in [
        ("prompt_", "PromptKey", "HerLocale", "PromptText"),
        ("ui_", "UiKey", "HisLocale", "UiText"),
        ("errors.", "ErrKey", "HisLocale", "UiText"),
    ] {
        let mut names = BTreeSet::new();
        let mut methods = String::new();
        let mut variants = String::new();
        for (index, (path, t)) in catalog.languages[0].iter().enumerate() {
            if !path.starts_with(prefix) {
                continue;
            }
            let name = path.split_once(':').unwrap().1.replace('.', "_");
            if t.args.is_empty() {
                let id = variant(&name);
                assert!(
                    id != "Self" && names.insert(id.clone()),
                    "zh/{path}: invalid or duplicate {domain} variant {id}"
                );
                writeln!(variants, "{id} = {index},").unwrap();
                continue;
            }
            assert!(
                method_names.insert((view, name.clone())),
                "zh/{path}: duplicate {view}::fmt_{name}"
            );
            let mut signature = String::new();
            let mut inputs = String::new();
            for arg in &t.args {
                let ty = match arg.as_str() {
                    "mins" | "secs" | "steps" | "floors" | "percent" | "count" | "switches" => {
                        "u32"
                    }
                    "meters" | "hours" => "f32",
                    "src_lang" | "dst_lang" | "her_lang" => "Lang",
                    _ => "&str",
                };
                write!(signature, ", arg_{arg}: {ty}").unwrap();
                match ty {
                    "&str" => write!(inputs, "arg_{arg},"),
                    "Lang" => write!(inputs, "arg_{arg}.code(),"),
                    _ => write!(inputs, "&arg_{arg}.to_string(),"),
                }
                .unwrap();
            }
            writeln!(methods,
                "pub fn fmt_{name}(&self{signature}) -> {text} {{ {text}(self.view.render({index}, &[{inputs}])) }}"
            ).unwrap();
        }
        let repr = if variants.is_empty() {
            ""
        } else {
            "#[repr(usize)]"
        };
        writeln!(code, "#[derive(Clone,Copy,Debug,PartialEq,Eq,Hash)] {repr} pub enum {domain} {{ {variants} }}").unwrap();
        writeln!(code, "impl {view}<'_> {{ {methods} }}").unwrap();
    }
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("locales.rs"),
        code,
    )
    .unwrap();
}
