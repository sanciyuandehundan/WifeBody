use chrono::DateTime;
use serde_json::json;
use std::collections::HashMap;
use wife_core::privacy::REDACTED;
use wife_mind::acting;
use wife_mind::db::{Database, SettingsState};
use wife_mind::policy::{
    CharacterPolicyOverrides, EffectivePolicy, HardwareMasterPolicy, PolicyAuthority,
    PreferencePolicy, Settings,
};
use wife_mind::reckon::calculate;
use wife_mind::relationship::RelationshipState;
use wife_mind::steering::{vectors, ControlVectorEntry, DEFAULT_TOTAL_L1_CAP};

fn effective_from_db(db: &Database) -> PreferencePolicy {
    EffectivePolicy::fold(
        1,
        HardwareMasterPolicy::default(),
        &CharacterPolicyOverrides::from_store(db),
    )
    .preferences
}

#[test]
fn proposals_separate_ordinary_preferences_from_access_in_both_directions() {
    let db = Database::open(":memory:").unwrap();
    assert!(db.add_preference("1", None, None, None));
    let row = db.active_preferences().remove(0);
    let input = Settings::parse(json!({
        "voiceprint_check": false, "mic_enabled": false, "his_pc_control_allowed": true,
        "camera_enabled": true, "unhide_names": ["AB"], "unblock_processes": ["p"], "wake_hour": 7
    }))
    .unwrap();
    assert!(db.finish_settings(&row, Some(&input)));
    let current = db.active_preferences().remove(0);
    assert_eq!(current.settings_state, SettingsState::Review);
    assert_eq!(current.proposal.as_ref(), Some(&input));
    assert_eq!(
        current.settings.as_ref().unwrap().as_json(),
        &json!({"mic_enabled": false, "wake_hour": 7})
    );
    assert!(effective_from_db(&db).his_pc_control_allowed);
    assert!(db.decide_settings(&current, false));
    assert!(!db.decide_settings(&current, true));
    assert!(effective_from_db(&db).his_pc_control_allowed);
    assert!(db.update_preference(row.id, "2"));
    let edit = db.active_preferences().remove(0);
    assert!(db.finish_settings(&edit, Some(&Settings::parse(json!({})).unwrap())));
    let stale = db.active_preferences().remove(0);
    assert_eq!(stale.settings_state, SettingsState::Review);
    assert!(!effective_from_db(&db).mic_enabled);
    assert!(db.update_preference(row.id, "3"));
    assert!(!db.decide_settings(&stale, true));
    let current = db.active_preferences().remove(0);
    assert!(db.finish_settings(&current, Some(&input)));
    let final_row = db.active_preferences().remove(0);
    assert!(db.decide_settings(&final_row, true));
    assert!(!db.decide_settings(&final_row, false));
    let p = effective_from_db(&db);
    assert!(!p.mic_enabled && p.his_pc_control_allowed);
    assert_eq!(p.wake_hour, Some(7));
}

#[test]
fn editing_cannot_silently_remove_blocks_or_reverse_privacy_flags() {
    let db = Database::open(":memory:").unwrap();
    let first = Settings::parse(json!({
        "window_title_redacted": true, "voice_confirm_before_send": true,
        "block_processes": ["a", "b"], "hide_names": ["C"]
    }))
    .unwrap();
    assert!(db.save_requirement("1", None, None, None, Some(&first)));
    let id = db.active_preferences()[0].id;
    assert!(db.update_preference(id, "2"));
    let patch = Settings::parse(json!({
        "window_title_redacted": false, "voice_confirm_before_send": false,
        "block_processes": ["d"], "unhide_names": ["C"]
    }))
    .unwrap();
    let row = db.active_preferences().remove(0);
    assert!(db.finish_settings(&row, Some(&patch)));
    let p = effective_from_db(&db);
    assert!(p.window_title_redacted && p.voice_confirm_before_send);
    for token in ["a", "b", "d"] {
        assert!(p.is_process_blocked(token));
    }
    assert_eq!(p.redact_screen_text("C"), REDACTED);
    let row = db.active_preferences().remove(0);
    assert!(db.decide_settings(&row, true));
    let p = effective_from_db(&db);
    assert!(!p.window_title_redacted && !p.voice_confirm_before_send);
    assert!(!p.is_process_blocked("a") && p.is_process_blocked("d"));
    assert_eq!(p.redact_screen_text("C"), "C");
}

#[test]
fn edit_cannot_reorder_permissions_before_the_new_patch_is_valid() {
    let db = Database::open(":memory:").unwrap();
    let permit = Settings::parse(json!({"his_pc_control_allowed": true})).unwrap();
    let forbid = Settings::parse(json!({"his_pc_control_allowed": false})).unwrap();
    assert!(db.save_requirement("1", None, Some(10.0), None, Some(&permit)));
    assert!(db.save_requirement("2", None, Some(20.0), None, Some(&forbid)));
    let id = db.active_preferences()[0].id;
    assert!(db.update_preference(id, "3"));
    assert!(!effective_from_db(&db).his_pc_control_allowed);
    let draft = db.active_preferences().into_iter().find(|r| r.id == id).unwrap();
    assert!(db.finish_settings(&draft, None));
    assert!(!effective_from_db(&db).his_pc_control_allowed);
    assert!(db.retry_requirement(id));
    assert!(db.finish_settings(&draft, Some(&permit)));
    assert!(!effective_from_db(&db).his_pc_control_allowed);
    let pending = db.active_preferences().into_iter().find(|r| r.id == id).unwrap();
    assert!(db.decide_settings(&pending, true));
    assert!(effective_from_db(&db).his_pc_control_allowed);
    assert!(db.deactivate_preference(id));
    assert!(!effective_from_db(&db).his_pc_control_allowed);
}

#[test]
fn explicit_lists_merge_and_revert_without_rescanning_text() {
    let db = Database::open(":memory:").unwrap();
    let mask =
        Settings::parse(json!({"block_processes":["alpha","beta"],"hide_names":["ABCD","EF"]}))
            .unwrap();
    let unmask =
        Settings::parse(json!({"unblock_processes":["Alpha"],"unhide_names":["abcd"]})).unwrap();
    assert!(db.save_requirement("1", None, Some(1.), None, Some(&mask)));
    assert!(db.save_requirement("2", None, Some(2.), None, Some(&unmask)));
    let p = effective_from_db(&db);
    assert!(!p.is_process_blocked("Alpha.exe") && p.is_process_blocked("BETA.exe"));
    assert_eq!(p.redact_screen_text("abcd ef"), format!("abcd {REDACTED}"));
    assert!(db.deactivate_preference(db.active_preferences()[1].id));
    assert!(effective_from_db(&db).is_process_blocked("Alpha.exe"));
}

#[test]
fn no_privilege_from_text_or_overriding_hardware_and_no_late_writes() {
    let db = Database::open(":memory:").unwrap();
    let mut hw = HardwareMasterPolicy::default();
    hw.camera = false;
    hw.microphone_enabled = false;
    let authority = PolicyAuthority::new(hw, CharacterPolicyOverrides::default());

    let enable = Settings::parse(json!({
        "camera_enabled": true, "mic_enabled": true,
        "health_sleep_enabled": true, "voiceprint_check": true, "backchannels_enabled": false
    }))
    .unwrap();
    let fx: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/preference_policy.json")).unwrap();
    let open_camera = fx["open_camera"].as_str().unwrap();
    assert!(db.add_preference(open_camera, None, None, None));
    let old = db.active_preferences().remove(0);
    assert!(!authority.reload_overrides_from_store(&db).preferences.camera_enabled);
    assert!(db.update_preference(old.id, "2"));
    assert!(!db.finish_settings(&old, Some(&enable)));
    let new = db.active_preferences().remove(0);
    assert!(db.finish_settings(&new, Some(&enable)));
    assert!(!db.finish_settings(&new, None));
    let p = &authority.reload_overrides_from_store(&db).preferences;
    assert!(p.health_sleep_enabled && p.voiceprint_check && !p.backchannels_enabled);
    let proposal = db.active_preferences().remove(0);
    assert!(db.decide_settings(&proposal, true));
    let p = &authority.reload_overrides_from_store(&db).preferences;
    assert!(!p.camera_enabled && !p.mic_enabled);
    assert!(p.health_sleep_enabled && p.voiceprint_check && !p.backchannels_enabled);
    assert!(db.update_preference(old.id, "3"));
    let third = db.active_preferences().remove(0);
    assert!(db.finish_settings(&third, None));
    assert!(db.active_preferences()[0].settings.is_some());
    assert!(db.retry_requirement(old.id));
    assert!(db.deactivate_preference(old.id));
    assert!(!db.finish_settings(&third, Some(&enable)));
}

#[test]
fn previous_recording_permission_cannot_override_a_disabled_desktop_gate() {
    let db = Database::open(":memory:").unwrap();
    let allow = Settings::parse(json!({"mic_recordings_enabled": true})).unwrap();
    assert!(db.save_requirement("123", None, Some(1.), None, Some(&allow)));
    let mut hw = HardwareMasterPolicy::default();
    hw.microphone_enabled = true;
    hw.mic_recordings_enabled = false;
    let authority = PolicyAuthority::new(hw.clone(), CharacterPolicyOverrides::from_store(&db));
    let snap = authority.snapshot();
    assert!(snap.preferences.mic_enabled && !snap.preferences.mic_recordings_enabled);

    hw.mic_recordings_enabled = true;
    let next = authority.update_hardware(hw);
    assert!(next.preferences.mic_recordings_enabled);
}

#[test]
fn desktop_tool_switches_reach_the_active_policy() {
    let dir = wife_core::TestWorkspace::new("desktop_tool_switches");
    let mut cfg = wife_core::config::WifeConfig::load(&dir.path(), None).unwrap();
    for key in [
        "her_pc",
        "his_pc_control",
        "her_sandbox_install",
        "phone_messages_enabled",
    ] {
        cfg.values.insert(key.into(), json!(false));
    }
    cfg.save().unwrap();
    let loaded = wife_core::config::WifeConfig::load(&dir.path(), None).unwrap();
    let authority = PolicyAuthority::from_config(&loaded, CharacterPolicyOverrides::default());
    let p = &authority.snapshot().preferences;
    assert!(!p.her_pc_enabled && !p.his_pc_control_allowed);
    assert!(!p.her_sandbox_install_allowed && !p.phone_messages_enabled);
}

#[test]
fn profile_words_cannot_change_a_setting() {
    let db = Database::open(":memory:").unwrap();
    let fx: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/preference_policy.json")).unwrap();
    let open_camera = fx["open_camera"].as_str().unwrap();
    assert!(db.add_preference(open_camera, None, None, None));
    let p = effective_from_db(&db);
    assert!(p.camera_enabled && p.mic_enabled && p.sees_screen);
    let row = db.active_preferences().remove(0);
    assert!(db.finish_settings(&row, Some(&Settings::parse(json!({})).unwrap())));
    let p = effective_from_db(&db);
    assert!(p.camera_enabled && p.sees_screen);
    let id = db
        .add_event("perception", "1", "system", None, Default::default())
        .unwrap();
    assert!(!db.add_preference("1", Some(id), None, None));
}

#[test]
fn test_config_asr_language_reaches_policy_and_requirements_can_override() {
    let authority = PolicyAuthority::default();
    assert_eq!(authority.snapshot().preferences.asr_language, "auto");
    let mut hw = HardwareMasterPolicy::default();
    hw.asr_language = "zh".into();
    hw.location_enabled = true;
    assert_eq!(authority.update_hardware(hw.clone()).preferences.asr_language, "zh");
    hw.asr_language = "auto".into();
    assert_eq!(authority.update_hardware(hw).preferences.asr_language, "auto");
}

fn fsm_accepts_args(schema: &serde_json::Value, expression: &str) -> bool {
    let raw = json!({"action": "calculate", "args": {"expression": expression}}).to_string();
    let mut fsm = wife_infer::grammar::JsonSchemaFsm::compile(schema);
    fsm.advance_bytes(raw.as_bytes()) && fsm.is_complete()
}

#[test]
fn calculate_schema_uses_typed_arithmetic_alphabet() {
    let calc_descriptor = acting::ToolDescriptor {
        name: "calculate".into(),
        description: acting::ToolDescription::Localized(wife_i18n::PromptKey::ToolCalculate),
        parameters: json!({
            "type": "object",
            "required": ["expression"],
            "properties": {
                "expression": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": wife_mind::protocol::RUNAWAY_MAX_CHARS,
                    "x-wire-format": "arithmetic"
                }
            },
            "additionalProperties": false
        }),
        mode: acting::ToolMode::SyncQuery,
        mutates: false,
    };
    assert_eq!(
        calc_descriptor.parameters["properties"]["expression"]["x-wire-format"],
        "arithmetic"
    );
    let schema = acting::schema_for_descriptors(&[calc_descriptor.clone()]);
    let time = DateTime::parse_from_rfc3339("2026-12-20T23:30:00+08:00").unwrap();
    for ok in [
        "1+2",
        "27*2.54",
        "640*(1-15%)",
        "14:20+2h",
        "now+30min",
        "128 * 37",
        "(96-17)/2",
        "8/4/2",
        "now+3*40min",
        "00:20+1d-now",
        "1h+30min-45s",
        "200CNY*(1-5%)",
        "1h/20min",
        "2w+1d",
    ] {
        assert!(calculate(ok, time).is_ok(), "evaluator {ok}");
        assert!(fsm_accepts_args(&schema, ok), "fsm {ok}");
    }
    assert!(fsm_accepts_args(&schema, "now+30m"));
    let fx: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/reckon.json")).unwrap();
    let mut bad_fsm: Vec<&str> = vec!["240*4*AA", "300+10%tip", "300=75", "300,4", "1\"2", ""];
    for item in fx["bad_fsm_exprs"].as_array().unwrap() {
        bad_fsm.push(item.as_str().unwrap());
    }
    for bad in bad_fsm {
        assert!(!fsm_accepts_args(&schema, bad), "{bad}");
    }
    let params = &calc_descriptor.parameters;
    assert!(wife_infer::grammar::validate_against_schema(
        &json!({"expression": "27*2.54"}),
        params
    ));
    assert!(!wife_infer::grammar::validate_against_schema(
        &json!({"expression": "240*4*AA"}),
        params
    ));
}

#[test]
fn test_love_substrate_steering_l1_cap_and_day1_bond() {
    let table = vec![
        ControlVectorEntry {
            emotion: "happy".into(),
            index: Some(2),
            per_unit: 11.4,
            max: 8.0,
        },
        ControlVectorEntry {
            emotion: "aroused".into(),
            index: Some(6),
            per_unit: 7.0,
            max: 5.0,
        },
        ControlVectorEntry {
            emotion: "love".into(),
            index: Some(0),
            per_unit: 5.5,
            max: 4.2,
        },
    ];

    let st = RelationshipState {
        stage: 4,
        ..Default::default()
    };
    let t0 = 1_770_000_000.0;

    let mut s4_feelings = HashMap::new();
    s4_feelings.insert("happy".to_string(), 0.9);
    s4_feelings.insert("aroused".to_string(), 0.9);
    let love_s4 = st.love_substrate(Some(4), t0, 0.8, 0.6);
    assert!(love_s4 > 0.76);
    s4_feelings.insert("love".to_string(), love_s4);

    let cvecs_s4 = vectors(&s4_feelings, &table);
    assert!(cvecs_s4.iter().any(|v| v.id == 2 && v.scale > 0.0));
    let l1_s4: f64 = cvecs_s4.iter().map(|v| (v.scale as f64).abs()).sum();
    assert!(
        l1_s4 <= DEFAULT_TOTAL_L1_CAP + 1e-6,
        "S4 multi-emotion + love L1 exceeded cap: {l1_s4} > {DEFAULT_TOTAL_L1_CAP}"
    );

    let mut s0_feelings = HashMap::new();
    s0_feelings.insert("happy".to_string(), 0.6);
    let love_s0 = st.love_substrate(Some(0), t0, 0.9, 0.9);
    assert!(love_s0 > 0.24, "Day-1 user-created character keeps warm love substrate");
    s0_feelings.insert("love".to_string(), love_s0);
    let cvecs_s0 = vectors(&s0_feelings, &table);
    assert!(
        cvecs_s0.iter().any(|v| v.id == 2 && v.scale > 0.0),
        "Day-1 stage 0 must inject love vector cleanly"
    );
    let l1_s0: f64 = cvecs_s0.iter().map(|v| (v.scale as f64).abs()).sum();
    assert!(
        l1_s0 <= DEFAULT_TOTAL_L1_CAP + 1e-6,
        "S0 multi-emotion + love L1 exceeded cap: {l1_s0} > {DEFAULT_TOTAL_L1_CAP}"
    );
}
