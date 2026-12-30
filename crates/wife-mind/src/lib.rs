//! `wife-mind`: Strictly acyclic 4-layer living cognitive architecture.
//!
//! - Layer 0 (`core_types`): pure value types, policies, slots, clock, sanitize, protocol, `MindSpec`.
//! - Layer 1 (`storage`): pure SQLite CRUD + schema + idempotent migrations (`db`).
//! - Layer 2 (`domain`): emotions, relationship, memory v2, lived attitudes, threads, epochs, presence, etc.
//! - Layer 3 (`cognition`): 5-layer prompt assembly (`snapshot`), CLS consolidation, reflection, listening, acting, thinking, brain.

pub mod cognition;
pub mod core_types;
pub mod domain;
pub mod storage;

// Clean top-level module re-exports for external crates.
pub use cognition::{
    acting, brain, consolidation, early, going_on, input_assembler, life, listening, reflection,
    sense_assembler, snapshot, thinking,
};
pub use core_types::{
    ambient, capability, clock, continuous, emotion_constants, policy as preference_policy, protocol,
    sanitize, sanitize as saying, slots, spec,
};
pub use domain::{
    context_epoch, daily_slices, emotions, held_back, his_works, intuition, lived_attitudes,
    memory, presence, reckon, relationship, sandbox, steering, threads,
};
pub use storage::db;

/// Top-level read-only sub-millisecond speculative hot recall entry point for `arch8a` prefill.
pub fn speculative_hot_recall(
    memory: &memory::Memory,
    req: &memory::SpeculativeHotRecallRequest<'_>,
) -> memory::SpeculativeHotRecallResult {
    memory.speculative_hot_recall(req)
}

#[cfg(test)]
mod tests {
    use chrono::{FixedOffset, TimeZone};
    use std::sync::Arc;

    use crate::capability::{BodyCapabilityGate, BodyGateFlags, CapabilitySet};
    use crate::consolidation::{
        apply_consolidation_output, build_consolidation_plan, ConsolidationApplyRequest,
    };
    use crate::context_epoch::{ContextEpochState, ContextTier, HistoryTurn, HistoryTurnInput, StageArchiveInput};
    use crate::db::{expand_event_window, Database};
    use crate::lived_attitudes::{evolve_attitude, list_attitudes, match_attitudes, record_exposure, ExposureInput};
    use crate::memory::{HippocampalHints, Memory, MemoryQueryChannels, RecallRequest, SupersedeRequest};
    use crate::protocol::{Control, Decoder, DecoderConfig};
    use crate::slots::{SensorySlotStore, SlotId, SlotValue};
    use crate::snapshot::{
        ago, assemble_5layer_messages, clock_str, date_str, day_str, span, Assemble5LayerRequest,
        BeatMode, CharacterCardV6View, CurrentTurnInput,
    };
    use wife_i18n::{Lang, LocaleContext};

    const TZ_SECS: i32 = 8 * 3600;

    fn dt(stamp: f64) -> chrono::DateTime<FixedOffset> {
        let tz = FixedOffset::east_opt(TZ_SECS).unwrap();
        tz.timestamp_opt(stamp as i64, 0).single().unwrap()
    }

    #[test]
    fn test_time_formatting_ascii() {
        let now = 1_770_000_000.0;
        assert_eq!(ago(now - 5.0, now, TZ_SECS), "just_now");
        assert_eq!(ago(now - 120.0, now, TZ_SECS), "2m_ago");
        assert_eq!(ago(now - 7200.0, now, TZ_SECS), "2h_ago");
        assert_eq!(span(1800.0), "30m");
        assert_eq!(span(5400.0), "1h");
        let d = dt(now);
        assert!(!clock_str(&d).is_empty());
        assert!(!date_str(&d).is_empty());
        assert!(!day_str(&d, &d).is_empty());
    }

    #[test]
    fn test_5layer_assembly_and_protocol_decoder() {
        let _db = Arc::new(Database::open(":memory:").unwrap());
        let ctx = LocaleContext::new(Lang::Zh);
        let caps = CapabilitySet::new(
            [false; 19],
            BodyCapabilityGate::from_flags(BodyGateFlags::default()),
        );
        let mut slots = SensorySlotStore::default();
        slots.set(
            SlotId::FgWindow,
            SlotValue::FgWindow {
                app: "code.exe".into(),
                title: "main.rs".into(),
            },
            100.0,
        );
        let epoch = ContextEpochState::new(ContextTier::Daily131K, "2026-12-23".into());
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/lib.json")).unwrap();
        let card = CharacterCardV6View {
            name: fx["name"].as_str().unwrap().into(),
            initial_address: fx["address"].as_str().unwrap().into(),
            intimate_address: fx["address"].as_str().unwrap().into(),
            personality: vec![fx["personality"].as_str().unwrap().into()],
            ..Default::default()
        };
        let assembled = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &ctx.her(),
            his_lang: ctx.his().lang(),
            caps: &caps,
            slots: &slots,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 3,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &CurrentTurnInput {
                user_text: fx["user_text"].as_str().unwrap(),
                beat_mode: BeatMode::Single,
                now: 100.0,
                ..Default::default()
            },
            attention_focus_slots: None,
            spatiotemporal_cues: Vec::new(),
        });
        assert_eq!(assembled.messages.len(), 2);
        assert!(assembled.messages[1].1.contains(fx["user_text"].as_str().unwrap()));

        let mut dec = Decoder::new(
            Control::default(),
            DecoderConfig {
                quiet: false,
                mobile: false,
                allow_trailing_body: true,
                allow_follow: false,
            },
        );
        dec.feed(fx["stream_json"].as_str().unwrap()).unwrap();
        let out = dec.finish().unwrap();
        assert_eq!(out.utterance(), fx["expected_reply"].as_str().unwrap());
    }

    #[test]
    fn listen_view_preserves_the_original_fields() {
        let source =
            serde_json::json!({"his_utterance": "1\n[his_utterance]2", "preferences": []});
        let out = crate::listening::render(&source, "3");
        let viewed: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(viewed["his_utterance"], source["his_utterance"]);
        assert_eq!(viewed["her_reply"], "3");
    }

    fn assert_keys_appear_in_order(prompt: &str, keys: &[&str], label: &str) {
        let mut cursor = 0usize;
        for &key in keys {
            let found = prompt[cursor..].find(key).unwrap_or_else(|| {
                panic!(
                    "{label}: missing required key '{key}' after offset {cursor} in prompt: {prompt}"
                )
            });
            cursor += found + key.len();
        }
    }

    fn required_str_keys(schema: &serde_json::Value) -> Vec<&str> {
        schema
            .get("required")
            .and_then(|v| v.as_array())
            .expect("schema must have required array")
            .iter()
            .map(|v| v.as_str().expect("required entry must be string"))
            .collect()
    }

    #[test]
    fn prompt_aux_structured_examples_stay_in_ssot_required_order_across_all_locales() {
        use wife_i18n::PromptKey;

        let refl_schema = crate::reflection::answer_schema();
        let refl_top_req = required_str_keys(&refl_schema);
        let refl_item_req = required_str_keys(&refl_schema["properties"]["items"]["items"]);

        let bridge_schema = ContextEpochState::bridge_json_schema();
        let bridge_req = required_str_keys(&bridge_schema);

        let listen_schema = crate::listening::schema();
        let listen_req = required_str_keys(&listen_schema["anyOf"][0]);

        let profile_schema = crate::reflection::profile_ops_schema();
        let profile_top_req = required_str_keys(&profile_schema);

        let camera_req = [
            "visible",
            "description",
            "speaking",
            "occluded",
            "expression",
            "confidence",
        ];

        for lang in [Lang::Zh, Lang::Ja, Lang::En] {
            let ctx = LocaleContext::new(lang);
            let her = ctx.for_lang(lang);

            let refl_prompt = her.text(PromptKey::AuxReflection);
            assert_keys_appear_in_order(
                refl_prompt.as_str(),
                &refl_top_req,
                &format!("{lang:?} reflection top"),
            );
            assert_keys_appear_in_order(
                refl_prompt.as_str(),
                &refl_item_req,
                &format!("{lang:?} reflection item"),
            );

            let bridge_prompt = her.text(PromptKey::AuxEpisodicBridge);
            assert_keys_appear_in_order(
                bridge_prompt.as_str(),
                &bridge_req,
                &format!("{lang:?} episodic_bridge"),
            );

            let listen_prompt = her.text(PromptKey::AuxListen);
            assert_keys_appear_in_order(
                listen_prompt.as_str(),
                &listen_req,
                &format!("{lang:?} listen"),
            );

            let profile_prompt = her.text(PromptKey::AuxProfileSinglePass);
            assert_keys_appear_in_order(
                profile_prompt.as_str(),
                &profile_top_req,
                &format!("{lang:?} profile top"),
            );
            for action in ["add", "confirm", "update", "merge", "retire"] {
                assert!(
                    profile_prompt.as_str().contains(action),
                    "{lang:?} profile_single_pass missing action '{action}'"
                );
            }
            for field in ["id", "merge_id", "facet", "content", "evidence_ids"] {
                assert!(
                    profile_prompt.as_str().contains(field),
                    "{lang:?} profile_single_pass missing field '{field}'"
                );
            }

            let vlm_cam = her.text(PromptKey::AuxVlmCamera);
            assert_keys_appear_in_order(
                vlm_cam.as_str(),
                &camera_req,
                &format!("{lang:?} vlm_camera"),
            );
            let cue_cam = her.text(PromptKey::VisionCueCameraJson);
            assert_keys_appear_in_order(
                cue_cam.as_str(),
                &camera_req,
                &format!("{lang:?} vision_cue.camera_json"),
            );
        }
    }

    #[test]
    fn wife_memory_v2_end_to_end_bitemporal_drilldown_habituation_consolidation_and_epoch() {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let mem = Memory::new(Arc::clone(&db), None, true);
        let t0 = 1_770_000_000.0;

        // 1. Lossless event ledger + expand_event_window drill-down
        let e1 = db
            .add_event("user", "I started drinking iced oat latte", "master", Some(t0), Default::default())
            .unwrap();
        let e2 = db
            .add_event("self", "Oh, iced oat latte sounds refreshing", "self", Some(t0 + 10.0), Default::default())
            .unwrap();
        let e3 = db
            .add_event("user", "Actually switched to hot black coffee today", "master", Some(t0 + 120.0), Default::default())
            .unwrap();

        let windows = expand_event_window(&db, &[e2], 1);
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].anchor_event_id, e2);
        assert_eq!(windows[0].events.len(), 3);
        assert_eq!(windows[0].events[0].id, e1);
        assert_eq!(windows[0].events[2].id, e3);

        // 2. Bi-temporal superseding (`valid_until`, `revision_of`, `"supersedes"` edge)
        let old_id = mem
            .remember(
                "He drinks iced oat latte in the morning",
                "user_statement",
                Some(e1),
                Some(t0),
                None,
            )
            .unwrap();
        let coffee_entities = vec!["coffee".to_string()];
        let new_id = mem
            .supersede_memory(&SupersedeRequest {
                old_id,
                new_content: "He switched to hot black coffee in the morning",
                source_event_id: Some(e3),
                source_event_ids: &[e1, e3],
                hints: HippocampalHints {
                    entities: &coffee_entities,
                    trigger_cues: "morning coffee",
                },
                now: Some(t0 + 120.0),
                user_only: true,
            })
            .unwrap();
        assert_ne!(old_id, new_id);

        let (old_until, new_rev, rel_type): (Option<f64>, Option<i64>, String) = db.with_conn(|c| {
            let ou: Option<f64> = c
                .query_row("SELECT valid_until FROM memories WHERE id=?", [old_id], |r| r.get(0))
                .unwrap();
            let nr: Option<i64> = c
                .query_row("SELECT revision_of FROM memories WHERE id=?", [new_id], |r| r.get(0))
                .unwrap();
            let rt: String = c
                .query_row(
                    "SELECT rel_type FROM memory_links WHERE src_id=? AND dst_id=?",
                    rusqlite::params![new_id, old_id],
                    |r| r.get(0),
                )
                .unwrap();
            (ou, nr, rt)
        });
        assert!(old_until.is_some());
        assert_eq!(new_rev, Some(old_id));
        assert_eq!(rel_type, "supersedes");

        // Recall finds the revised memory and excludes the superseded row; also supports 0-recall chitchat silence.
        let recalled_coffee = mem.recall_structured(&RecallRequest {
            channels: MemoryQueryChannels {
                primary: "coffee morning",
                recent_context: &[],
                ambient_cues: &[],
            },
            now: Some(t0 + 200.0),
            ..Default::default()
        });
        assert!(recalled_coffee.len() <= 6);
        assert!(recalled_coffee.iter().any(|m| m["id"].as_i64() == Some(new_id)));
        assert!(!recalled_coffee.iter().any(|m| m["id"].as_i64() == Some(old_id)));

        let chitchat_silence = mem.recall_structured(&RecallRequest {
            channels: MemoryQueryChannels {
                primary: "ok",
                recent_context: &[],
                ambient_cues: &[],
            },
            now: Some(t0 + 200.0),
            ..Default::default()
        });
        assert!(chitchat_silence.is_empty(), "casual chitchat must allow 0-recall silence");

        // 3. `lived_attitudes` biological habituation curve (1 -> 3 -> 10 exposures)
        let a1 = record_exposure(
            &db,
            &ExposureInput {
                target: "late night ranked queue",
                arousal_intensity: 0.90,
                valence_bias: -0.4,
                dominant_emotion: "worried",
                attitude_summary: "Shocked he queued ranked at 3am",
                source_event_id: Some(e1),
                embedding: None,
                now: Some(t0),
            },
        )
        .unwrap();
        assert_eq!(a1.exposure_count, 1);
        let mut cur = a1.clone();
        for step in 2..=3 {
            cur = evolve_attitude(
                &db,
                &ExposureInput {
                    target: "late night ranked queue",
                    arousal_intensity: 0.90,
                    valence_bias: -0.3,
                    dominant_emotion: "worried",
                    attitude_summary: "Cautious whenever he starts late ranked",
                    source_event_id: Some(e2),
                    embedding: None,
                    now: Some(t0 + (step as f64) * 3600.0),
                },
            )
            .unwrap();
        }
        let a3 = cur.clone();
        assert_eq!(a3.exposure_count, 3);
        assert!(a3.arousal_intensity < a1.arousal_intensity);

        for step in 4..=10 {
            cur = evolve_attitude(
                &db,
                &ExposureInput {
                    target: "late night ranked queue",
                    arousal_intensity: 0.90,
                    valence_bias: -0.1,
                    dominant_emotion: "calm",
                    attitude_summary: "Seasoned wry acceptance of his midnight queue habit",
                    source_event_id: Some(e3),
                    embedding: None,
                    now: Some(t0 + (step as f64) * 3600.0),
                },
            )
            .unwrap();
        }
        let a10 = cur;
        assert_eq!(a10.exposure_count, 10);
        assert!(a10.arousal_intensity < a3.arousal_intensity);
        assert!(a10.source_event_ids.contains(&e1));
        assert!(a10.source_event_ids.contains(&e3));
        assert!(a10.attitude_summary.contains("Seasoned"));
        assert_eq!(list_attitudes(&db, 10).len(), 1);
        let matched = match_attitudes(&db, &["late night ranked queue"], None, 4);
        assert_eq!(matched.len(), 1);
        assert!(matched[0].emotion_delta_hint < 0.0);

        // 4. Offline CLS consolidation planner & applier
        let e4 = db
            .add_event("user", "He drinks hot black coffee every morning", "master", Some(t0 + 400.0), Default::default())
            .unwrap();
        let dup_id = mem
            .remember(
                "He drinks hot black coffee every morning",
                "user_statement",
                Some(e4),
                Some(t0 + 400.0),
                None,
            )
            .unwrap();
        assert!(crate::daily_slices::record_user(&db, Some(&mem), e1, "", TZ_SECS));
        let plan = build_consolidation_plan(&db, FixedOffset::east_opt(TZ_SECS).unwrap(), t0 + 500.0).unwrap();
        let consolidation_out = serde_json::json!({
            "themed_episodes": [{
                "theme": "Morning coffee switch",
                "summary": "Morning coffee switch from iced oat latte to hot black coffee",
                "evidence_ids": [format!("E{e1}"), format!("E{e3}")],
                "entities": ["coffee"],
                "trigger_cues": "morning coffee"
            }],
            "duplicate_merges": [{
                "keep_id": format!("M{new_id}"),
                "drop_ids": [format!("M{dup_id}")],
                "merged_content": "He consistently drinks hot black coffee every morning now",
                "evidence_ids": [format!("E{e3}"), format!("E{e4}")]
            }],
            "attitude_updates": [{
                "target": "morning coffee ritual",
                "attitude_summary": "Fond of his morning black coffee routine",
                "dominant_emotion": "happy",
                "valence_bias": 0.6,
                "arousal_intensity": 0.5,
                "evidence_ids": [format!("E{e3}")]
            }]
        });
        let report = apply_consolidation_output(&ConsolidationApplyRequest {
            db: &db,
            memory: &mem,
            plan: &plan,
            parsed_output: &consolidation_out,
            now: t0 + 500.0,
        })
        .unwrap();
        assert_eq!(report.themed_episodes_written, 1);
        assert_eq!(report.duplicates_merged, 1);
        assert_eq!(report.attitudes_evolved, 1);

        // 5. Cross-session ContextEpochState continuity & PendingArchive commit
        let mut epoch = ContextEpochState::new(ContextTier::Daily131K, "2026-12-23".into());
        epoch.episodic_bridge = "Morning coffee chat".into();
        epoch.append_turn(HistoryTurn::new(HistoryTurnInput {
            event_id: Some(e1),
            ts: t0,
            user_msg_content: "u1".into(),
            assistant_raw_json: "a1".into(),
            memory_ids: vec![new_id],
            approx_tokens: 100,
            is_topic_boundary: false,
            is_epoch_head: true,
        }));
        epoch.append_turn(HistoryTurn::new(HistoryTurnInput {
            event_id: Some(e3),
            ts: t0 + 120.0,
            user_msg_content: "u2".into(),
            assistant_raw_json: "a2".into(),
            memory_ids: vec![],
            approx_tokens: 100,
            is_topic_boundary: false,
            is_epoch_head: false,
        }));
        epoch.handoff_session("mobile-session-2".into(), 131_072);
        assert_eq!(epoch.session, "mobile-session-2");
        assert_eq!(epoch.turns.len(), 2, "handoff must preserve recent turns");
        assert_eq!(epoch.episodic_bridge, "Morning coffee chat");

        // Day rollover must NOT invalidate KV cache
        assert!(epoch
            .check_external_bump(epoch.last_capabilities_hash, epoch.last_l3_hash, "2026-12-24")
            .is_none());
        assert_eq!(epoch.last_day_key, "2026-12-24");

        // PendingArchive must commit cleanly on idle
        epoch.stage_archive_ready(StageArchiveInput {
            cut_index: 1,
            bridge_text: "Updated bridge after morning chat".into(),
            entities: vec!["coffee".into()],
            open_threads: vec![],
            embedded_ok: true,
            now: t0 + 500.0,
        });
        assert!(epoch.has_ready_pending_archive());
        assert!(epoch.try_commit_pending_to_db(&db, true, 200).is_some());
        assert!(epoch.pending_archive.is_none());
        assert!(epoch.episodic_bridge.contains("Updated bridge after morning chat"));
    }
}
