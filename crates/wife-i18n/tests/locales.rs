use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU32, Ordering},
};
use wife_i18n::*;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locales")
}

struct Pack(PathBuf);
impl Pack {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "wife_i18n_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        let pack = Self(path);
        for lang in Lang::ALL {
            let folder = pack.0.join(lang.code());
            fs::create_dir(&folder).unwrap();
            for file in fs::read_dir(root().join(lang.code())).unwrap() {
                let file = file.unwrap();
                fs::copy(file.path(), folder.join(file.file_name())).unwrap();
            }
        }
        pack
    }
    fn change(&self, file: &str, key: &str, value: Option<&str>) {
        let path = self.0.join(file);
        let table = fs::read_to_string(&path)
            .unwrap()
            .parse::<toml::Table>()
            .unwrap();
        let (section, field) = key.split_once('.').unwrap();
        let original = table[section][field].as_str().unwrap();
        let source = fs::read_to_string(&path).unwrap();
        let line = source
            .lines()
            .find(|line| line.starts_with(&format!("{field} = ")) && line.contains(original))
            .unwrap();
        let new = value
            .map(|v| format!("{field} = {v:?}"))
            .unwrap_or_default();
        let changed = source.replacen(line, &new, 1);
        fs::write(path, changed).unwrap();
    }
}
impl Drop for Pack {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn domains_and_language_changes_are_independent() {
    let ctx = LocaleContext::new(Lang::En);
    let old = ctx.her();
    let prompt: PromptText = old.text(PromptKey::CoreIdentity);
    let ui: UiText = ctx.his().text(UiKey::MainSend);
    let fx: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/locales_cjk.json")).unwrap();
    // her_lang companion prompts are strictly Japanese only; his_lang aux prompts remain 3-way localized.
    assert_eq!(
        prompt.as_str(),
        ctx.for_lang(Lang::En).text(PromptKey::CoreIdentity).as_str(),
        "companion prompt_core is pinned to Japanese only"
    );
    assert_ne!(
        ctx.for_lang(Lang::Zh).text(PromptKey::AuxListen).as_str(),
        ctx.for_lang(Lang::En).text(PromptKey::AuxListen).as_str(),
        "his_lang aux prompts must remain distinct across zh/ja/en"
    );
    assert!(!prompt.as_str().is_empty());
    assert_eq!(ui.as_str(), "Send");
    assert_eq!(ctx.his().subtitle_language_name().as_str(), "English");
    assert!(ctx.his().fmt_error_model_load("X").as_str().contains("X"));
    assert_eq!(ctx.her().lang(), Lang::Ja);
    ctx.set_his_lang(Lang::Zh);
    assert_eq!(ctx.his().text(UiKey::MainSend).as_str(), fx["zh_send"].as_str().unwrap());
    assert_eq!(ctx.her().text(PromptKey::CoreIdentity), prompt);
    assert_eq!(ctx.her().lang(), Lang::Ja);
    assert_eq!(ctx.his().lang(), Lang::Zh);
    assert_eq!(old.lang(), Lang::Ja);
    assert_eq!(Lang::try_from_code("unknown"), None);
    assert_eq!(Lang::try_from_alias("klingon"), None);
    assert_eq!(Lang::try_from_alias("Japanese"), Some(Lang::Ja));
    assert!(ctx
        .his()
        .error(ErrKey::ErrorTimeout)
        .as_str()
        .contains(fx["zh_timeout"].as_str().unwrap()));
    let input = ctx.for_lang(ctx.his().lang());
    assert!(input.text(PromptKey::AuxListen).as_str().contains("his_utterance"));
    let workout_rendered = ctx.her().fmt_slot_workout("running", "brief").into_string();
    assert!(workout_rendered.contains("brief") && workout_rendered.contains("running"), "{workout_rendered}");
    let sub_rendered = input.fmt_aux_subtitle(Lang::Ja, Lang::Zh).into_string();
    assert!(sub_rendered.contains("ja") && sub_rendered.contains("zh"), "{sub_rendered}");
}

#[test]
fn reload_is_atomic_and_hash_covers_only_prompts() {
    let ctx = LocaleContext::default();
    let pack = Pack::new();
    let initial = ctx.her();
    assert_eq!(ctx.reload_from_dir(&pack.0).unwrap(), PROMPT_LOCALES_BLAKE3);
    pack.change("en/ui_main.toml", "main.send", Some("Send now"));
    assert_eq!(ctx.reload_from_dir(&pack.0).unwrap(), PROMPT_LOCALES_BLAKE3);
    ctx.set_his_lang(Lang::En);
    assert_eq!(ctx.his().text(UiKey::MainSend).as_str(), "Send now");
    pack.change(
        "ja/prompt_slots.toml",
        "slot.workout",
        Some("{{{kind}}} {span} {kind}"),
    );
    let hash = ctx.reload_from_dir(&pack.0).unwrap();
    assert_ne!(hash, PROMPT_LOCALES_BLAKE3);
    assert_eq!(ctx.prompt_locales_hash(), hash);
    assert_eq!(
        ctx.her().fmt_slot_workout("{span}", "7").as_str(),
        "{{span}} 7 {span}"
    );
    assert_eq!(initial.prompt_locales_hash(), PROMPT_LOCALES_BLAKE3);
    assert_ne!(
        initial.fmt_slot_workout("X", "7"),
        ctx.her().fmt_slot_workout("X", "7")
    );
    pack.change("ja/prompt_core.toml", "core.identity", None);
    assert!(ctx.reload_from_dir(&pack.0).is_err());
    assert_eq!(ctx.prompt_locales_hash(), hash);
    assert_eq!(ctx.her().fmt_slot_workout("X", "7").as_str(), "{X} 7 X");
}

#[test]
fn invalid_keys_values_and_arguments_identify_the_entry() {
    let fx: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/locales_cjk.json")).unwrap();
    for (value, reason) in [
        (None, "missing key"),
        (Some("  "), "empty value"),
        (Some("{other}"), "expected"),
        (Some("{kind}{mins"), "unclosed"),
        (Some("{badName}"), "snake_case"),
        (Some(fx["invalid_arg_cjk"].as_str().unwrap()), "snake_case"),
        (Some("{bad__arg}"), "snake_case"),
        (Some("}"), "unmatched"),
    ] {
        let pack = Pack::new();
        pack.change("ja/prompt_slots.toml", "slot.workout", value);
        let err = LocaleContext::default()
            .reload_from_dir(&pack.0)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("ja/prompt_slots.toml:slot.workout") && err.contains(reason),
            "{err}"
        );
    }
}

#[test]
fn rejects_file_and_key_drift_including_synchronized_edits() {
    let ctx = LocaleContext::default();
    let pack = Pack::new();
    let orphan = pack.0.join("en/extra.toml");
    fs::write(&orphan, "").unwrap();
    assert!(ctx
        .reload_from_dir(&pack.0)
        .unwrap_err()
        .to_string()
        .contains("en/extra.toml: orphan file"));
    fs::remove_file(orphan).unwrap();
    let retired_her = pack.0.join("zh/prompt_core.toml");
    fs::write(&retired_her, "").unwrap();
    assert!(ctx
        .reload_from_dir(&pack.0)
        .unwrap_err()
        .to_string()
        .contains("zh/prompt_core.toml: orphan file"));
    fs::remove_file(retired_her).unwrap();
    for lang in ["en", "ja", "zh"] {
        let path = pack.0.join(lang).join("errors.toml");
        let source = fs::read_to_string(&path).unwrap();
        fs::write(path, format!("{source}\nextra = 'extra'\n")).unwrap();
        let error = ctx.reload_from_dir(&pack.0).unwrap_err().to_string();
        assert!(
            error.contains("errors.toml:error.extra: orphan key"),
            "{error}"
        );
    }
    fs::remove_file(pack.0.join("ja/ui_main.toml")).unwrap();
    assert!(ctx
        .reload_from_dir(&pack.0)
        .unwrap_err()
        .to_string()
        .contains("ja/ui_main.toml:"));
}

#[test]
fn core_knowledge_keeps_zero_pink_elephant_sensory_enum_and_identity_has_no_school_persona() {
    let ctx = LocaleContext::default();
    let fx: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/locales_cjk.json")).unwrap();
    let str_vec = |key: &str| -> Vec<&str> {
        fx[key].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect()
    };
    let ja_absent = str_vec("ja_absent");
    let ja_present = str_vec("ja_present");
    let view = ctx.her();
    let knowledge = view.text(PromptKey::CoreKnowledge);
    let knowledge_low = knowledge.as_str().to_ascii_lowercase();
    for term in ja_absent {
        assert!(
            !knowledge_low.contains(&term.to_ascii_lowercase()),
            "ja core.knowledge must not enumerate forbidden sensory/negative term {term:?}: {}",
            knowledge.as_str()
        );
    }
    let identity = view.text(PromptKey::CoreIdentity);
    for term in ja_present {
        assert!(
            identity.as_str().contains(term),
            "ja core.identity missing positive persona marker {term:?}: {}",
            identity.as_str()
        );
    }
}
