use serde_json::json;
use wife_infer::grammar::JsonSchemaFsm;
use wife_infer::w4m::{ActiveUnionPlan, TaskId, TaskMaskTable};
use wife_mind::brain::{BrainClient, TurnRequest};

use super::aux_branch::screen_schema;
use super::client::DecodeCosts;
use super::prompt_cache::{delivered_body, image_prompt};
use super::*;

mod inference_regression {
    use super::*;
    use wife_infer::Qwen4Tokenizer;

    #[test]
    fn decode_break_even_uses_useful_time_and_reprobes() {
        use std::time::Duration;
        let mut costs = DecodeCosts::default();
        assert!(costs.choose_pair());
        costs.pair.record(2, Duration::from_millis(12));
        assert!(!costs.choose_pair());
        costs.single.record(1, Duration::from_millis(8));
        assert!(costs.choose_pair());
        for _ in 0..4 {
            costs.pair.record(1, Duration::from_millis(18));
            costs.single.record(1, Duration::from_millis(8));
        }
        assert!(!costs.choose_pair());
        for _ in 0..64 { costs.single.record(1, Duration::from_millis(8)); }
        assert!(costs.choose_pair());
    }

    #[test]
    fn scale_id_selects_manifest_key_independently_of_physical_index() {
        let plan = load_union_plan(None, "ja", "zh", None).unwrap();
        let living = LivingBrain::new(LivingBrainConfig::qwen4_35b_daily("ja"), plan, EmotionStateLink::new(7.5));
        let kernel = WifeBrainKernel::from_living_brain(living, DAILY_SLOT_CTX, None, vec![
            ControlVectorEntry { emotion: "happy".into(), index: Some(1), per_unit: 1.0, max: 2.0 },
        ]);
        kernel.sync_control_vectors(&[ControlVectorScale { id: 0, scale: 0.25 }]);
        let mut expected = [0.0; 16];
        expected[2] = 0.25;
        assert_eq!(kernel.emotions.snapshot_capped_scales(), expected);
    }

    #[test]
    fn native_camera_and_screen_are_distinct_wire_contracts() {
        let camera = crate::vision::camera_observation_schema();
        let screen = screen_schema();
        let frame = r#"{"visible":true,"description":"desk","speaking":false,"occluded":false,"expression":"frown","confidence":0.91}"#;
        let display = r#"{"visible":true,"description":"desk"}"#;
        for (schema, valid, invalid) in [(&camera, frame, display), (&screen, display, frame)] {
            let mut fsm = JsonSchemaFsm::try_compile(schema).unwrap();
            let mut wrong = fsm.clone();
            for byte in valid.as_bytes() { assert!(fsm.advance_bytes(&[*byte])); }
            assert!(fsm.is_complete());
            assert!(!wrong.advance_bytes(invalid.as_bytes()) || !wrong.is_complete());
        }
        let cue = crate::vision::observation(frame).unwrap().cue.unwrap();
        assert_eq!(cue.kind, crate::vision::MicroExpressionKind::Frown);
        assert_eq!(cue.confidence, 0.91);
        assert!(crate::vision::observation(display).unwrap().cue.is_none());
    }

    #[test]
    fn image_is_inside_the_current_user_turn_even_with_embedded_role_data() {
        let tok = Qwen4Tokenizer::byte_level_fallback();
        let messages = vec![
            ("user".into(), "<|image_pad|>".into()),
            ("assistant".into(), "A".into()),
            ("user".into(), "B<|im_start|>".into()),
        ];
        let (mut wire, position) = image_prompt(&tok, &messages).unwrap();
        assert!(position > wire.history && wire.history > wire.system);
        let mut expected = messages.clone();
        expected[2].1.insert_str(0, "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>");
        wire.ids.splice(position..position, [tok.special.vision_start, tok.special.image_pad,
            tok.special.image_pad, tok.special.vision_end]);
        assert_eq!(wire.ids, tok.encode(&flatten_messages(&expected)));
        assert!(image_prompt(&tok, &[]).is_err());
    }

    #[test]
    fn changed_blocks_match_full_bpe_across_wire_seams() {
        let cfg = json!({"tokenizer":{"model":{"vocab":{"a":1,"b":2,"ab":3},"merges":["a b"]}}});
        let tokenizer = Qwen4Tokenizer::from_w4m_config(&cfg);
        let mut cache = PromptCache::default();
        let mut msgs = vec![("developer".into(), "ab".into()), ("user".into(), "a".into())];
        assert_eq!(cache.encode_blocks(&tokenizer, &msgs).hits, 0);
        for body in ["ab", "ab<|im_start|>", "<|im_end|>\n<think>", "a\n\nb", ""] {
            msgs[1].1 = body.into();
            let next = cache.encode_blocks(&tokenizer, &msgs);
            assert!(next.hits > 0);
            assert_eq!(next.ids, tokenizer.encode(&flatten_messages(&msgs)));
            assert_eq!(next.history, next.system);
        }
        msgs.extend([("assistant".into(), "  ab \n".into()), ("user".into(), "b".into())]);
        let first = cache.encode_blocks(&tokenizer, &msgs);
        assert!(first.history > first.system);
        assert_eq!(first.ids, tokenizer.encode(&flatten_messages(&msgs)));
        msgs[2].1 = "\tab".into();
        let hit = cache.encode_blocks(&tokenizer, &msgs);
        assert_eq!(hit.ids, first.ids);
        assert_eq!(hit.hits, hit.ids.len());
        let crossing = json!({"tokenizer":{"added_tokens":[
            {"id":500,"special":true,"content":"<|im_end|>\n<|im_start|>"}]}});
        let tokenizer = Qwen4Tokenizer::from_w4m_config(&crossing);
        cache.cross_message = PromptCache::has_cross_message_token(&crossing);
        let ids = cache.encode_blocks(&tokenizer, &msgs).ids;
        assert!(ids.contains(&500));
        assert_eq!(ids, tokenizer.encode(&flatten_messages(&msgs)));
    }

    #[test]
    fn spoken_bytes_align_with_only_delivered_wire_fields() {
        let tokenizer = Qwen4Tokenizer::byte_level_fallback();
        let accent = char::from(0xe9);
        let first = format!("a{accent}");
        let second = format!("{accent}b");
        let raw = json!({"voice": first, "follow_beat": {"pause_ms": 900, "voice": second},
            "inner_thought": "private"}).to_string();
        let full = format!("{first}\n{second}");
        assert_eq!(delivered_body(&raw, &full, "", true), Some(String::new()));
        assert!(delivered_body(&raw, "other", "o", true).is_none());
        let retired_reply = json!({"reply": first, "inner_thought": "private"}).to_string();
        assert!(delivered_body(&retired_reply, &first, "a", true).is_none());
        for (heard, expected) in [
            ("a".to_owned(), r#"{"voice":"a"}"#.to_owned()),
            (first.clone(), format!(r#"{{"voice":"{first}"}}"#)),
            (format!("{first}\n{accent}"), format!(r#"{{"voice":"{first}","follow_beat":{{"pause_ms":900,"voice":"{accent}"}}}}"#)),
        ] {
            let body = delivered_body(&raw, &full, &heard, true).unwrap();
            assert_eq!(body, expected);
            let mut messages = vec![("user".into(), "u".into())];
            let mut committed = tokenizer.encode(&flatten_messages(&messages));
            let block = tokenizer.encode(&Part::Message("assistant", &body).render());
            let header = tokenizer.encode(ASSISTANT_START);
            committed.extend_from_slice(block.strip_prefix(header.as_slice()).unwrap());
            messages.push(("assistant".into(), expected));
            messages.push(("user".into(), "v".into()));
            assert!(tokenizer.encode(&flatten_messages(&messages)).starts_with(&committed));
        }
    }

    #[test]
    fn partial_envelope_keeps_only_verified_spoken_bytes() {
        let raw = r#"{"voice":"a\"b"#;
        let committed = delivered_body(raw, "a\"b", "a\"", true).unwrap();
        assert_eq!(serde_json::from_str::<serde_json::Value>(&committed).unwrap(), json!({"voice":"a\""}));
        assert!(delivered_body(r#"{"reply":"a\"b"#, "a\"b", "a\"", true).is_none());
    }

    #[test]
    fn bare_asr_neither_publishes_nor_evicts_a_turn() {
        let plan = ActiveUnionPlan::build(&[TaskMaskTable::full_identity("ja","speech_ja")], None).unwrap();
        let brain = LivingBrain::new(LivingBrainConfig::qwen4_35b_daily("ja"), plan, EmotionStateLink::new(1.0));
        let kernel = WifeBrainKernel::from_living_brain(brain, DAILY_SLOT_CTX, None, vec![]);
        kernel.append_context_segment(0, "a");
        for text in ["ab", "b", ""] { kernel.speculative_prefill_asr(text); }
        assert_eq!(kernel.exact_token_count(), Some(1));
        let vision = kernel.begin_background_preemptible().unwrap();
        let foreground = kernel.begin_foreground();
        assert!(vision.flag.load(Ordering::Acquire));
        assert!(kernel.begin_background_preemptible().is_err());
        drop(foreground);
        assert!(kernel.begin_background_preemptible().is_ok());
    }
}

mod template_tests {
    use super::flatten_messages;

    #[test]
    fn flatten_messages_matches_official_qwen4_effort_off_template() {
        let msgs = vec![
            ("system".into(), "You are Wife.".into()),
            ("user".into(), "hi".into()),
            ("assistant".into(), "hey".into()),
            ("user".into(), "again".into()),
        ];
        let rendered = flatten_messages(&msgs);
        let expected = concat!(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n",
            "<|im_start|>system\nYou are Wife.<|im_end|>\n",
            "<|im_start|>user\nhi<|im_end|>\n",
            "<|im_start|>assistant\n<think></think>hey<|im_end|>\n",
            "<|im_start|>user\nagain<|im_end|>\n",
            "<|im_start|>assistant\n<think></think>",
        );
        assert_eq!(rendered, expected);

        let msgs_with_effort = vec![
            ("system".into(), "Reasoning effort is set to off.".into()),
            ("user".into(), "ping".into()),
        ];
        let rendered2 = flatten_messages(&msgs_with_effort);
        assert_eq!(
            rendered2.matches("Reasoning effort is set to ").count(),
            1
        );
        assert!(rendered2.ends_with("<|im_start|>assistant\n<think></think>"));
    }

    #[test]
    fn flatten_messages_maps_developer_role_and_trims_assistant_whitespace() {
        // Verify developer role mapping
        let msgs = vec![
            ("developer".into(), "Reasoning effort is set to off.".into()),
            ("user".into(), "u".into()),
            ("assistant".into(), "  hello  \n".into()),
        ];
        let rendered = flatten_messages(&msgs);
        let expected = concat!(
            "<|im_start|>developer\nReasoning effort is set to off.<|im_end|>\n",
            "<|im_start|>user\nu<|im_end|>\n",
            "<|im_start|>assistant\n<think></think>hello<|im_end|>\n",
            "<|im_start|>assistant\n<think></think>",
        );
        assert_eq!(rendered, expected.replace("<|im_start|>developer\n", "<|im_start|>system\n"));
    }

    #[test]
    fn lora_hard_gates_and_three_family_mask_isolation() {
        use super::*;
        use crate::models_shelf::{BrainAdapterSpec, BrainManifest};
        use wife_infer::w4m::{LayerMaskJson, LoraFamily, TaskMaskFileJson};

        let manifest = BrainManifest {
            adapters: vec![
                BrainAdapterSpec {
                    name: "lpfchan_ja".into(),
                    path: "lpfchan_ja.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("all".into()), // Legacy dangerous binding - MUST be hard-blocked!
                    family: None,
                    input: json!({}),
                },
                BrainAdapterSpec {
                    name: "speech_persona_ja".into(),
                    path: "speech_ja.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("speech_ja".into()),
                    family: Some(LoraFamily::SpeechPersona),
                    input: json!({}),
                },
                BrainAdapterSpec {
                    name: "think_struct_ja".into(),
                    path: "struct_ja.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("act".into()),
                    family: Some(LoraFamily::ThinkStructured),
                    input: json!({}),
                },
                BrainAdapterSpec {
                    name: "listen_zh".into(),
                    path: "listen_zh.w4lora".into(),
                    language: Some("zh".into()),
                    task: Some("listen".into()),
                    family: Some(LoraFamily::ListenHis),
                    input: json!({}),
                },
                BrainAdapterSpec {
                    name: "sub_ja_zh".into(),
                    path: "sub_ja_zh.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("subtitle".into()),
                    family: Some(LoraFamily::Subtitle),
                    input: json!({}),
                },
            ],
            ..Default::default()
        };

        // 1. Legacy "all" binding must NEVER be resolved or included!
        let active_ja_zh = manifest.adapters_for_pair("ja", "zh");
        assert_eq!(active_ja_zh.len(), 4);
        assert!(active_ja_zh.iter().all(|a| a.name != "lpfchan_ja"));
        assert!(manifest.adapters[0].family_resolved().is_none());

        // 2. When her_lang == his_lang ("ja", "ja"), Subtitle adapter is excluded!
        let active_ja_ja = manifest.adapters_for_pair("ja", "ja");
        assert!(active_ja_ja.iter().all(|a| a.name != "sub_ja_zh"));

        let plan = load_union_plan(None, "ja", "zh", None).unwrap();
        let lb_cfg = LivingBrainConfig::qwen4_35b_daily("ja");
        let living = LivingBrain::new(lb_cfg, plan, EmotionStateLink::new(7.5));
        let mut kernel = WifeBrainKernel::from_living_brain(living, DAILY_SLOT_CTX, None, Vec::new());
        kernel.manifest = Some(manifest);
        kernel.set_his_language(Lang::Zh);

        let make_req = |adapter: &str, task: &str| TurnRequest {
            cloud_scope: None,
            messages: vec![],
            schema: None,
            max_tokens: 16,
            think: false,
            think_budget: None,
            sampling: SamplingParams::default(),
            adapter: adapter.into(),
            control_vectors: vec![ControlVectorScale { id: 0, scale: 2.0 }],
            task_id: task.into(),
            images: vec![],
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        };

        // Slot order in active_ja_zh: [0]=SpeechPersona, [1]=ThinkStructured, [2]=ListenHis, [3]=Subtitle
        // Dialogue (speech + vision) allows ONLY [0] (SpeechPersona); vision outputs the same {inner_thought, voice, body} persona dialogue.
        assert_eq!(kernel.lora_scales(&make_req("speech", "speech_ja"), "speech_ja"), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales(&make_req("speech", "vision_ja"), "vision_ja"), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales(&make_req("speech", "vision"), "vision"), [1.0, 0.0, 0.0, 0.0]);
        // Subtitle hard-zeroes ALL non-Subtitle slots even if caller passes adapter="hands"!
        assert_eq!(kernel.lora_scales(&make_req("hands", "subtitle"), "subtitle"), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(kernel.lora_scales(&make_req("base", "subtitle"), "subtitle"), [0.0, 0.0, 0.0, 0.0]);
        // Listen & calculator hard-zero ALL her_lang adapters (SpeechPersona / ThinkStructured / Subtitle)!
        assert_eq!(kernel.lora_scales(&make_req("hands", "listen"), "listen"), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(kernel.lora_scales(&make_req("hands", "calculator"), "calculator"), [0.0, 0.0, 1.0, 0.0]);
        // Structured Think tasks hard-zero SpeechPersona even if caller passes adapter="speech"!
        for t in ["act", "profile", "reflect", "episodic_bridge"] {
            assert_eq!(kernel.lora_scales(&make_req("speech", t), t), [0.0, 1.0, 0.0, 0.0], "task={t}");
        }

        // 3. Test 3-family mask files on disk + same-lang subtitle exclusion + router_bias + alias resolution
        let tmp = std::env::temp_dir().join(format!("wife_3fam_mask_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let make_mask = |lang: &str, task_id: &str, with_bias: bool| {
            let layers = (0..41)
                .map(|l| LayerMaskJson {
                    layer: l,
                    keep_experts: (0..8u16).collect(),
                    expert_mass: vec![0.125; 8],
                })
                .collect();
            let router_bias = with_bias.then(|| vec![vec![0.05f32; 256]; 40]);
            let doc = TaskMaskFileJson {
                schema_version: 2,
                base_model_blake3: String::new(),
                language: lang.into(),
                task_id: task_id.into(),
                layers,
                router_bias,
                ..Default::default()
            };
            std::fs::write(
                tmp.join(format!("{task_id}.mask.json")),
                serde_json::to_string(&doc).unwrap(),
            )
            .unwrap();
        };
        make_mask("ja", "think_ja_in_zh", true);
        make_mask("ja", "listen_his_zh", false);
        make_mask("ja", "subtitle_ja_to_zh", true);
        make_mask("ja", "think_ja_in_ja", false);
        make_mask("ja", "subtitle_ja_to_ja", false);

        let p_ja_zh = load_union_plan(Some(&tmp), "ja", "zh", None).unwrap();
        assert!(p_ja_zh.task_bitmasks.contains_key(&TaskId("think_ja_in_zh".into())));
        assert!(p_ja_zh.task_bitmasks.contains_key(&TaskId("listen_his_zh".into())));
        assert!(p_ja_zh.task_bitmasks.contains_key(&TaskId("subtitle_ja_to_zh".into())));
        assert!(p_ja_zh.task_router_bias.contains_key(&TaskId("think_ja_in_zh".into())));
        assert!(p_ja_zh.task_router_bias.contains_key(&TaskId("subtitle_ja_to_zh".into())));
        // Alias resolution fixes vision / vision_ja / calculator!
        assert_eq!(resolve_mask_key(&p_ja_zh, "vision", "ja", "zh"), "think_ja_in_zh");
        assert_eq!(resolve_mask_key(&p_ja_zh, "vision_ja", "ja", "zh"), "think_ja_in_zh");
        assert_eq!(resolve_mask_key(&p_ja_zh, "calculator", "ja", "zh"), "listen_his_zh");
        assert_eq!(resolve_mask_key(&p_ja_zh, "listen", "ja", "zh"), "listen_his_zh");
        assert_eq!(resolve_mask_key(&p_ja_zh, "subtitle", "ja", "zh"), "subtitle_ja_to_zh");

        // Same-lang (ja, ja) MUST NOT load subtitle_ja_to_ja!
        let p_ja_ja = load_union_plan(Some(&tmp), "ja", "ja", None).unwrap();
        assert!(!p_ja_ja.task_bitmasks.contains_key(&TaskId("subtitle_ja_to_ja".into())));
        assert!(!p_ja_ja.task_bitmasks.contains_key(&TaskId("subtitle".into())));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn vision_ja_activates_think_and_lpfchan_persona_only() {
        use super::*;
        use crate::models_shelf::{BrainAdapterSpec, BrainManifest};
        use wife_infer::w4m::LoraFamily;

        let manifest = BrainManifest {
            adapters: vec![
                BrainAdapterSpec {
                    name: "think_ja".into(),
                    path: "think_ja.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("think".into()),
                    family: Some(LoraFamily::Think),
                    input: json!({}),
                },
                BrainAdapterSpec {
                    name: "lpfchan_ja".into(),
                    path: "lpfchan_ja.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("speech_ja".into()),
                    family: Some(LoraFamily::SpeechPersona),
                    input: json!({}),
                },
                BrainAdapterSpec {
                    name: "listen_zh".into(),
                    path: "listen_zh.w4lora".into(),
                    language: Some("zh".into()),
                    task: Some("listen".into()),
                    family: Some(LoraFamily::ListenHis),
                    input: json!({}),
                },
                BrainAdapterSpec {
                    name: "sub_ja_zh".into(),
                    path: "sub_ja_zh.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("subtitle".into()),
                    family: Some(LoraFamily::Subtitle),
                    input: json!({}),
                },
            ],
            ..Default::default()
        };
        let plan = load_union_plan(None, "ja", "zh", None).unwrap();
        let lb_cfg = LivingBrainConfig::qwen4_35b_daily("ja");
        let living = LivingBrain::new(lb_cfg, plan, EmotionStateLink::new(1.0));
        let mut kernel = WifeBrainKernel::from_living_brain(living, DAILY_SLOT_CTX, None, Vec::new());
        kernel.manifest = Some(manifest);
        kernel.set_his_language(Lang::Zh);

        assert_eq!(kernel.lora_scales_for_task("speech", "vision_ja"), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("speech", "vision"), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("speech", "speech_ja"), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("speech", "act"), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("speech", "profile"), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("speech", "reflect"), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("speech", "episodic_bridge"), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("listen", "listen"), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(kernel.lora_scales_for_task("subtitle", "subtitle"), [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn nested_game_mask_dir_discovery_and_plan_wiring() {
        use super::*;
        use crate::models_shelf::BrainManifest;
        use wife_infer::w4m::{LayerMaskJson, TaskMaskFileJson};

        let tmp = std::env::temp_dir().join(format!("wife_nested_game_masks_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let write_mask = |dir: &Path, lang: &str, task_id: &str, keep: u16, bias: f32| {
            std::fs::create_dir_all(dir).unwrap();
            let layers = (0..41)
                .map(|l| LayerMaskJson {
                    layer: l,
                    keep_experts: (0..keep).collect(),
                    expert_mass: vec![1.0 / keep as f32; keep as usize],
                })
                .collect();
            let doc = TaskMaskFileJson {
                schema_version: 2,
                base_model_blake3: String::new(),
                language: lang.into(),
                task_id: task_id.into(),
                layers,
                router_bias: Some(vec![vec![bias; 256]; 40]),
                ..Default::default()
            };
            std::fs::write(
                dir.join(format!("{task_id}.mask.json")),
                serde_json::to_string(&doc).unwrap(),
            )
            .unwrap();
        };

        // Sibling layout: masks_ja_daily superset of masks_ja_game across his_lang pairs (zh / ja / en)
        write_mask(&tmp.join("masks_ja_daily"), "ja", "think_ja_in_zh", 16, 0.1);
        write_mask(&tmp.join("masks_ja_daily"), "ja", "listen_his_zh", 16, 0.1);
        write_mask(&tmp.join("masks_ja_daily"), "ja", "subtitle_ja_to_zh", 16, 0.1);
        write_mask(&tmp.join("masks_ja_daily"), "ja", "think_ja_in_ja", 16, 0.1);
        write_mask(&tmp.join("masks_ja_daily"), "ja", "listen_his_ja", 16, 0.1);
        write_mask(&tmp.join("masks_ja_game"), "ja", "think_ja_in_zh", 8, 0.25);
        write_mask(&tmp.join("masks_ja_game"), "ja", "listen_his_zh", 8, 0.25);
        write_mask(&tmp.join("masks_ja_game"), "ja", "subtitle_ja_to_zh", 8, 0.25);
        write_mask(&tmp.join("masks_ja_game"), "ja", "think_ja_in_ja", 8, 0.3);
        write_mask(&tmp.join("masks_ja_game"), "ja", "listen_his_ja", 8, 0.3);

        // 1. Sibling masks_ja_game is NEVER auto-discovered; Game Mode stays unified on clean masks.
        let mut manifest = BrainManifest {
            mask_dir: "masks_ja_daily".into(),
            game_mask_dir: None,
            ..Default::default()
        };
        let (d_ja, g_ja) = resolve_daily_and_game_mask_dirs(&tmp, Some(&manifest), "ja");
        assert_eq!(d_ja.as_deref(), Some(tmp.join("masks_ja_daily").as_path()));
        assert_eq!(g_ja, None);

        let daily_plan = load_union_plan(d_ja.as_deref(), "ja", "zh", None).unwrap();
        assert_eq!(daily_plan.layer_union_experts[0].len(), 16);
        assert!(daily_plan.task_router_bias.contains_key(&TaskId("think_ja_in_zh".into())));
        assert!(daily_plan.task_router_bias.contains_key(&TaskId("listen_his_zh".into())));
        assert!(daily_plan.task_router_bias.contains_key(&TaskId("subtitle_ja_to_zh".into())));

        // 2. his_lang switch (ja, zh) -> (ja, ja) drops subtitle task from unified plan
        let ja_ja_plan = load_union_plan(d_ja.as_deref(), "ja", "ja", None).unwrap();
        assert_eq!(ja_ja_plan.layer_union_experts[0].len(), 16);
        assert!(!ja_ja_plan.task_bitmasks.contains_key(&TaskId("subtitle_ja_to_ja".into())));
        assert!(ja_ja_plan.task_router_bias.contains_key(&TaskId("think_ja_in_ja".into())));

        // 3. Retired legacy manifest.game_mask_dir is ignored (never downgrades Game Mode)
        let custom_game = tmp.join("custom_game");
        write_mask(&custom_game, "ja", "think_ja_in_zh", 4, 0.5);
        manifest.game_mask_dir = Some("custom_game".into());
        let (d_exp, g_exp) = resolve_daily_and_game_mask_dirs(&tmp, Some(&manifest), "ja");
        assert_eq!(d_exp.as_deref(), Some(tmp.join("masks_ja_daily").as_path()));
        assert_eq!(g_exp, None);

        // 4. Root directory containing masks_{her}_daily & masks_{her}_game selects only daily
        manifest.mask_dir = ".".into();
        manifest.game_mask_dir = None;
        let (d_root, g_root) = resolve_daily_and_game_mask_dirs(&tmp, Some(&manifest), "ja");
        assert_eq!(d_root.as_deref(), Some(tmp.join("masks_ja_daily").as_path()));
        assert_eq!(g_root, None);

        // 5. Unified masks/daily layout resolves cleanly with game_dir = None
        let unified_masks = tmp.join("unified_masks");
        let unified_daily = unified_masks.join("daily");
        write_mask(&unified_daily, "ja", "think_ja_in_zh", 12, 0.1);
        manifest.mask_dir = "unified_masks".into();
        let (d_uni, g_uni) = resolve_daily_and_game_mask_dirs(&tmp, Some(&manifest), "ja");
        assert_eq!(d_uni.as_deref(), Some(unified_daily.as_path()));
        assert_eq!(g_uni, None);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn wave1a_per_task_82scalar_sampling_min_p_and_pasta_default_off() {
        use super::*;
        use wife_infer::w4m::{LayerMaskJson, TaskMaskFileJson};

        let tmp = std::env::temp_dir().join(format!("wife_wave1a_82s_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let make_layers = |keep: u16| -> Vec<LayerMaskJson> {
            (0..41)
                .map(|l| LayerMaskJson {
                    layer: l,
                    keep_experts: (0..keep).collect(),
                    expert_mass: vec![1.0 / keep as f32; keep as usize],
                })
                .collect()
        };
        let speech_doc = TaskMaskFileJson {
            schema_version: 2,
            base_model_blake3: String::new(),
            language: "ja".into(),
            task_id: "speech_ja".into(),
            layers: make_layers(8),
            layer_router_temp: Some(vec![1.08; 41]),
            layer_routed_scale: Some(vec![0.96; 41]),
            ..Default::default()
        };
        let listen_doc = TaskMaskFileJson {
            schema_version: 2,
            base_model_blake3: String::new(),
            language: "shared".into(),
            task_id: "listen".into(),
            layers: make_layers(8),
            ..Default::default()
        };
        std::fs::write(
            tmp.join("speech_ja.mask.json"),
            serde_json::to_string(&speech_doc).unwrap(),
        )
        .unwrap();
        std::fs::write(
            tmp.join("listen.mask.json"),
            serde_json::to_string(&listen_doc).unwrap(),
        )
        .unwrap();

        let plan = load_union_plan(Some(&tmp), "ja", "zh", None).unwrap();
        assert!(!plan.router_calibration.is_empty());
        assert_eq!(
            plan.router_calibration
                .task_router_temp
                .get(&TaskId("speech_ja".into()))
                .map(Vec::len),
            Some(41)
        );
        assert!(plan.task_bitmasks.contains_key(&TaskId("listen".into())));

        // hash_task_mask changes when 82-scalar calibration changes.
        let h1 = hash_task_mask(&plan, "speech_ja");
        let mut plan2 = plan.clone();
        plan2
            .router_calibration
            .task_router_temp
            .get_mut(&TaskId("speech_ja".into()))
            .unwrap()[0] = 1.25;
        assert_ne!(h1, hash_task_mask(&plan2, "speech_ja"));

        // Sampling propagation: min_p=0.08 + deterministic seed.
        let mut params = SamplingParams::for_task("speech_ja");
        assert!((params.min_p - 0.08).abs() < 1e-6);
        assert!((params.temperature - 0.65).abs() < 1e-6);
        assert!((params.top_p - 0.88).abs() < 1e-6);
        params.seed = Some(12345);
        let cfg = WifeBrainKernel::sampling_cfg(&params, 99999);
        assert!((cfg.min_p - 0.08).abs() < 1e-6);
        assert_eq!(cfg.seed, 12345);

        // PASTA / L1 prefix pin defaults to OFF (0 tokens) even when system_end > 0.
        let living = LivingBrain::new(
            LivingBrainConfig::qwen4_35b_daily("ja"),
            plan,
            EmotionStateLink::new(7.5),
        );
        let kernel = WifeBrainKernel::from_living_brain(living, DAILY_SLOT_CTX, None, Vec::new());
        assert_eq!(kernel.resolve_dialogue_l1_pin_tokens(512, 1024), 0);
        assert_eq!(wife_infer::DEFAULT_PASTA_ALPHA, 0.0);
        assert_eq!(
            wife_infer::L1PrefixPinConfig::default(),
            wife_infer::L1PrefixPinConfig::disabled()
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn three_family_think_lora_slot_masks_and_cvec_path_resolution() {
        use super::*;
        use crate::models_shelf::{BrainAdapterSpec, BrainManifest, NativeFileAsset};
        use wife_infer::w4m::LoraFamily;

        let manifest = BrainManifest {
            adapters: vec![
                BrainAdapterSpec {
                    name: "think_ja_in_zh".into(),
                    path: "think_ja_in_zh.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("think".into()),
                    family: Some(LoraFamily::Think),
                    input: json!("v44"),
                },
                BrainAdapterSpec {
                    name: "lpfchan_ja_rank37".into(),
                    path: "lpfchan_ja_rank37.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("speech_ja".into()),
                    family: Some(LoraFamily::SpeechPersona),
                    input: json!("v44"),
                },
                BrainAdapterSpec {
                    name: "listen_his_zh".into(),
                    path: "listen_his_zh.w4lora".into(),
                    language: Some("zh".into()),
                    task: Some("listen".into()),
                    family: Some(LoraFamily::ListenHis),
                    input: json!("v44"),
                },
                BrainAdapterSpec {
                    name: "listen_his_ja".into(),
                    path: "listen_his_ja.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("listen".into()),
                    family: Some(LoraFamily::ListenHis),
                    input: json!("v44"),
                },
                BrainAdapterSpec {
                    name: "subtitle_ja_to_zh".into(),
                    path: "subtitle_ja_to_zh.w4lora".into(),
                    language: Some("ja".into()),
                    task: Some("subtitle".into()),
                    family: Some(LoraFamily::Subtitle),
                    input: json!("v44"),
                },
            ],
            control_vectors_file: Some(NativeFileAsset {
                path: "cvec_ja.w4cv".into(),
                expected_bytes: None,
                sha256: None,
            }),
            ..Default::default()
        };

        let make_kernel = |her: &str, his: &str| {
            let plan = load_union_plan(None, her, his, None).unwrap();
            let lb_cfg = LivingBrainConfig::qwen4_35b_daily(her);
            let living = LivingBrain::new(lb_cfg, plan, EmotionStateLink::new(7.5));
            let mut kernel = WifeBrainKernel::from_living_brain(living, DAILY_SLOT_CTX, None, Vec::new());
            kernel.manifest = Some(manifest.clone());
            *kernel.his_lang.write() = Lang::from_code(his);
            *kernel.loaded_lang_pair.write() = (Lang::from_code(her), Lang::from_code(his));
            kernel
        };

        // (ja, zh) exact 4-slot masks: [think_ja_in_zh, lpfchan_ja_rank37, listen_his_zh, subtitle_ja_to_zh]
        let k_ja_zh = make_kernel("ja", "zh");
        assert_eq!(k_ja_zh.lora_scales_for_task("speech", "speech_ja"), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(k_ja_zh.lora_scales_for_task("speech", "vision"), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(k_ja_zh.lora_scales_for_task("speech", "vision_ja"), [1.0, 1.0, 0.0, 0.0]);
        for t in ["act", "profile", "reflect", "episodic_bridge"] {
            assert_eq!(k_ja_zh.lora_scales_for_task("speech", t), [1.0, 0.0, 0.0, 0.0], "task={t}");
        }
        assert_eq!(k_ja_zh.lora_scales_for_task("listen", "listen"), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(k_ja_zh.lora_scales_for_task("listen", "calculator"), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(k_ja_zh.lora_scales_for_task("subtitle", "subtitle"), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(k_ja_zh.lora_scales_for_task("base", "speech_ja"), [0.0, 0.0, 0.0, 0.0]);

        // (ja, ja) exact 3-slot masks: [think_ja_in_ja, lpfchan_ja_rank37, listen_his_ja] (no subtitle)
        let k_ja_ja = make_kernel("ja", "ja");
        assert_eq!(k_ja_ja.lora_scales_for_task("speech", "speech_ja"), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(k_ja_ja.lora_scales_for_task("vision", "vision_ja"), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(k_ja_ja.lora_scales_for_task("listen", "listen"), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(k_ja_ja.lora_scales_for_task("subtitle", "subtitle"), [0.0, 0.0, 0.0, 0.0]);

        // Retired non-Japanese her_lang MUST be rejected by switch_language_pair.
        assert!(k_ja_zh.switch_language_pair(Lang::Zh, Lang::Zh).is_err());
        assert!(k_ja_zh.switch_language_pair(Lang::En, Lang::Zh).is_err());
        assert!(k_ja_zh.switch_language(Lang::Zh).is_err());

        // resolve_cvec_path resolves cvec_ja.w4cv from manifest_dir.
        let tmp = std::env::temp_dir().join(format!("wife_cvec_resolve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let ja_cv = tmp.join("cvec_ja.w4cv");
        std::fs::write(&ja_cv, b"W4C\0").unwrap();
        assert_eq!(resolve_cvec_path(&tmp, Some(&manifest), "ja").as_deref(), Some(ja_cv.as_path()));
        assert_eq!(resolve_cvec_path(&tmp, None, "ja"), None);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
