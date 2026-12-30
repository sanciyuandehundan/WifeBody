//! Native JSON-Schema FSM preference-to-settings extractor (zero regex, zero keyword NLP).
//!
//! Translates a `SettingsState::Pending` owner preference row into:
//! - strictly validated `Settings` switches/fields matching `Settings::json_schema()`,
//! - a concise pure-Japanese reminder (`her_text`) rendered into L3 `[requirements]`,
//! - `needs_review` flag staging ambiguous or high-impact changes for owner confirmation.

use anyhow::{anyhow, bail, ensure, Result};
use serde_json::{json, Value};
use wife_i18n::{HerLocale, PromptKey};

use crate::cognition::brain::{production_max_tokens, AuxRequest, SamplingParams};
use crate::core_types::policy::{PreferencePolicy, PreferenceRow, Settings};

/// Validated output produced by the native JSON-Schema `settings_extract` aux call.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedPreferenceSettings {
    pub settings: Settings,
    pub her_text: String,
    pub needs_review: bool,
}

/// Native JSON Schema matching `Settings::json_schema()` + `her_text` + `needs_review`.
pub fn settings_extract_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["settings", "her_text", "needs_review"],
        "properties": {
            "settings": Settings::json_schema(),
            "her_text": {
                "type": "string",
                "minLength": 1,
                "maxLength": 600
            },
            "needs_review": {
                "type": "boolean"
            }
        }
    })
}

/// Localized system prompt for translating owner preferences into structured `Settings`.
pub fn system_prompt(her: &HerLocale<'_>) -> String {
    her.text(PromptKey::SettingsExtractSystem).into_string()
}

/// Builds `[system, user]` messages for extracting structured `Settings` from a pending row.
pub fn settings_extract_messages(
    her: &HerLocale<'_>,
    row: &PreferenceRow,
    current_policy: &PreferencePolicy,
) -> Vec<(String, String)> {
    let payload = json!({
        "requirement_id": row.id,
        "requirement": row.content,
        "previous_settings": row.settings.as_ref().map(Settings::as_json),
        "current_policy": current_policy,
        "allowed_settings_catalog": Settings::catalog(),
    });
    vec![
        ("system".to_string(), system_prompt(her)),
        ("user".to_string(), payload.to_string()),
    ]
}

/// Builds the calibrated `"profile"` task `AuxRequest` with mandatory native JSON-Schema FSM.
pub fn settings_extract_aux_request(
    her: &HerLocale<'_>,
    row: &PreferenceRow,
    current_policy: &PreferencePolicy,
) -> AuxRequest {
    AuxRequest {
        messages: settings_extract_messages(her, row, current_policy),
        schema: Some(settings_extract_schema()),
        max_tokens: production_max_tokens("profile"),
        think: false,
        think_budget: None,
        sampling: SamplingParams::for_task("profile"),
        adapter: "profile".to_string(),
        control_vectors: Vec::new(),
        task_id: "profile".to_string(),
        images: Vec::new(),
    }
}

/// Fail-closed parser validating strict schema conformance and typed `Settings` deserialization.
/// Never swallows malformed JSON or synthesizes fallback settings.
pub fn parse_settings_extract(raw: &str) -> Result<ExtractedPreferenceSettings> {
    let trimmed = raw.trim();
    ensure!(!trimmed.is_empty(), "settings_extract output is empty");
    let value: Value = serde_json::from_str(trimmed)
        .map_err(|err| anyhow!("settings_extract invalid JSON: {err}"))?;
    let obj = value
        .as_object()
        .ok_or_else(|| anyhow!("settings_extract root must be a JSON object"))?;

    ensure!(
        obj.len() == 3
            && obj.contains_key("settings")
            && obj.contains_key("her_text")
            && obj.contains_key("needs_review"),
        "settings_extract root must contain exact keys settings, her_text, and needs_review"
    );

    let settings_val = obj
        .get("settings")
        .cloned()
        .ok_or_else(|| anyhow!("settings_extract missing settings"))?;
    let settings = Settings::parse(settings_val)?;

    let her_text_raw = obj
        .get("her_text")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("settings_extract her_text must be a string"))?;
    let her_text = her_text_raw.trim().to_string();
    ensure!(
        !her_text.is_empty() && her_text.chars().count() <= 600,
        "settings_extract her_text must be 1..=600 characters"
    );

    let needs_review = obj
        .get("needs_review")
        .and_then(Value::as_bool)
        .ok_or_else(|| anyhow!("settings_extract needs_review must be a boolean"))?;

    if !wife_infer::grammar::validate_against_schema(&value, &settings_extract_schema()) {
        bail!("settings_extract payload failed native JSON schema validation");
    }

    Ok(ExtractedPreferenceSettings {
        settings,
        her_text,
        needs_review,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_types::policy::SettingsState;
    use wife_i18n::{Lang, LocaleContext};

    fn sample_pending_row() -> PreferenceRow {
        PreferenceRow {
            id: 7,
            kind: "preference".into(),
            content: "Do not look at my screen while I work".into(),
            her_text: String::new(),
            settings: Some(Settings::parse(json!({})).unwrap()),
            settings_state: SettingsState::Pending,
            proposal: None,
            settings_at: None,
            source_ids: vec![12],
            active: true,
            created_at: 1_770_000_000.0,
            source_event_id: Some(12),
        }
    }

    #[test]
    fn settings_extract_schema_and_parser_validate_strictly() {
        let raw = r#"{"settings":{"sees_screen":false,"dnd_range":[23,7]},"her_text":"Keep screen observation off while he works.","needs_review":false}"#;
        let parsed = parse_settings_extract(raw).expect("valid payload must parse");
        assert_eq!(parsed.settings.as_json()["sees_screen"], json!(false));
        assert_eq!(parsed.settings.as_json()["dnd_range"], json!([23, 7]));
        assert_eq!(parsed.her_text, "Keep screen observation off while he works.");
        assert!(!parsed.needs_review);
    }

    #[test]
    fn settings_extract_parser_fails_closed_on_malformed_or_unknown_fields() {
        for bad in [
            "",
            "not json",
            r#"{"settings":{},"her_text":"ok"}"#,
            r#"{"settings":{},"her_text":"","needs_review":false}"#,
            r#"{"settings":{"unknown_flag":false},"her_text":"ok","needs_review":false}"#,
            r#"{"settings":{"sees_screen":"no"},"her_text":"ok","needs_review":false}"#,
            r#"{"settings":{},"her_text":"ok","needs_review":false,"extra":1}"#,
        ] {
            assert!(
                parse_settings_extract(bad).is_err(),
                "invalid payload must fail closed: {bad}"
            );
        }
    }

    #[test]
    fn settings_extract_aux_request_uses_profile_task_and_localized_prompt() {
        let ctx = LocaleContext::new(Lang::En);
        let row = sample_pending_row();
        let req = settings_extract_aux_request(&ctx.her(), &row, &PreferencePolicy::default());
        assert_eq!(req.task_id, "profile");
        assert_eq!(req.adapter, "profile");
        assert!(!req.think);
        assert!(req.schema.is_some());
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].0, "system");
        assert!(!req.messages[0].1.trim().is_empty());
        assert!(req.messages[1].1.contains("Do not look at my screen"));
    }
}
