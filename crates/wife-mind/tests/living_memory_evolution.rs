use std::sync::Arc;
use std::time::Instant;

use rusqlite::Connection;
use wife_mind::cognition::consolidation::{
    apply_deterministic_maintenance, run_idle_sleep_compute,
};
use wife_mind::cognition::reflection::refresh_hot_index_after_reflection;
use wife_mind::core_types::spec::MindSpec;
use wife_mind::domain::lived_attitudes::{
    current_surprise_momentum, habituated_arousal, habituated_arousal_with_surprise,
    list_scoped_attitudes, record_scoped_exposure, update_surprise_momentum, ExposureInput,
    HabituationCurveInput, ScopedExposureInput, SurpriseObservation,
};
use wife_mind::domain::memory::{
    EmbedClient, HippocampalHints, Memory, MemoryExtra, MemoryQueryChannels, RecallRequest,
    ReconsolidationRequest, RememberRequest, SpeculativeHotRecallRequest, SurpriseEncodingAction,
};
use wife_mind::speculative_hot_recall;
use wife_mind::storage::db::{
    Database, MemoryInsertRow, NewUserUnderstanding, SurpriseRetentionUpdate, UpsertThreadRow,
};

struct OrthogonalTestEmbedder;

impl EmbedClient for OrthogonalTestEmbedder {
    fn model_name(&self) -> &str {
        "test-orthogonal"
    }

    fn thresholds(&self) -> (f64, f64, f64) {
        (0.30, 0.35, 0.42)
    }

    fn embed(&self, texts: &[String], _is_query: bool) -> anyhow::Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|t| {
                let low = t.to_ascii_lowercase();
                let mut v = vec![0.0f32; 8];
                if low.contains("rain") || low.contains("umbrella") {
                    v[0] = 1.0;
                } else if low.contains("starlight") || low.contains("rooftop") {
                    v[1] = 1.0;
                } else if low.contains("laundry") || low.contains("groceries") {
                    v[2] = 1.0;
                } else if low.contains("concert") || low.contains("violin") {
                    v[3] = 1.0;
                } else {
                    v[7] = 1.0;
                }
                v
            })
            .collect())
    }
}

fn unit_axis(dim: usize, axis: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; dim];
    v[axis] = 1.0;
    v
}

#[test]
fn idempotent_schema_migration_upgrades_legacy_wife_db_safely() {
    let work = wife_core::TestWorkspace::new("living_mem_legacy_migration");
    let db_path = work.path().join("legacy_wife.db");

    // Create a legacy pre-upgrade database missing all v2 living evolution columns and tables.
    {
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE events(
                id INTEGER PRIMARY KEY, at REAL NOT NULL, kind TEXT NOT NULL,
                speaker TEXT NOT NULL DEFAULT '', text TEXT NOT NULL DEFAULT '', meta TEXT NOT NULL DEFAULT '{}');
             CREATE TABLE memories(
                id INTEGER PRIMARY KEY, kind TEXT NOT NULL, content TEXT NOT NULL,
                created_at REAL NOT NULL, updated_at REAL NOT NULL, source_event_id INTEGER,
                embedding BLOB, source_channel TEXT NOT NULL DEFAULT '', scene_context TEXT NOT NULL DEFAULT '',
                media_type TEXT NOT NULL DEFAULT '', media_path TEXT NOT NULL DEFAULT '',
                media_meta TEXT NOT NULL DEFAULT '{}', media_embedding BLOB,
                emotion_peak REAL NOT NULL DEFAULT 0, emotion_name TEXT NOT NULL DEFAULT '',
                felt_note TEXT NOT NULL DEFAULT '', valid_from REAL, valid_until REAL,
                revision_of INTEGER, entities TEXT NOT NULL DEFAULT '[]', trigger_cues TEXT NOT NULL DEFAULT '');
             CREATE TABLE memory_links(
                src_id INTEGER NOT NULL, dst_id INTEGER NOT NULL, weight REAL NOT NULL,
                created_at REAL NOT NULL, PRIMARY KEY(src_id, dst_id));
             CREATE TABLE memory_associations(
                src_id INTEGER NOT NULL, dst_id INTEGER NOT NULL, weight REAL NOT NULL,
                co_recall_count INTEGER NOT NULL DEFAULT 1, updated_at REAL NOT NULL,
                PRIMARY KEY(src_id, dst_id));
             CREATE TABLE surprise_state(
                scope_key TEXT PRIMARY KEY, momentum REAL NOT NULL DEFAULT 0.0,
                ema_embedding BLOB, ema_emotion_peak REAL NOT NULL DEFAULT 0.0,
                ema_valence REAL NOT NULL DEFAULT 0.0, sample_count INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL);
             CREATE TABLE memory_hot_index(id INTEGER PRIMARY KEY, payload TEXT NOT NULL);
             CREATE TABLE kv(key TEXT PRIMARY KEY, value TEXT NOT NULL);
             CREATE TABLE lived_attitudes(
                id INTEGER PRIMARY KEY, target TEXT NOT NULL, target_key TEXT NOT NULL UNIQUE,
                exposure_count INTEGER NOT NULL DEFAULT 1, arousal_intensity REAL NOT NULL,
                valence_bias REAL NOT NULL DEFAULT 0.0, dominant_emotion TEXT NOT NULL DEFAULT '',
                attitude_summary TEXT NOT NULL, source_event_ids TEXT NOT NULL DEFAULT '[]',
                embedding BLOB, created_at REAL NOT NULL, updated_at REAL NOT NULL);
             INSERT INTO memories(id, kind, content, created_at, updated_at, emotion_peak)
                VALUES(1, 'user_statement', 'legacy rainy evening memory', 1000.0, 1000.0, 0.5);
             INSERT INTO memories(id, kind, content, created_at, updated_at, emotion_peak)
                VALUES(2, 'user_statement', 'legacy tea memory', 1001.0, 1001.0, 0.4);
             INSERT INTO memory_links(src_id, dst_id, weight, created_at) VALUES(1, 2, 0.7, 1002.0);
             INSERT INTO memory_associations(src_id, dst_id, weight, co_recall_count, updated_at)
                VALUES(1, 2, 0.5, 2, 1003.0);
             INSERT INTO surprise_state(scope_key, momentum, ema_emotion_peak, ema_valence, sample_count, updated_at)
                VALUES('daily_legacy', 0.42, 0.5, 0.2, 3, 1004.0);
             INSERT INTO kv(key, value) VALUES('memory_strength', '{\"1\": 2.25}');
             INSERT INTO kv(key, value) VALUES('recent_replacements', '[]');
             INSERT INTO lived_attitudes(id, target, target_key, exposure_count, arousal_intensity, attitude_summary, created_at, updated_at)
                VALUES(1, 'coffee', 'coffee', 2, 0.6, 'warm morning habit', 1000.0, 1000.0);",
        )
        .unwrap();
    }

    // Open twice to guarantee migrations are completely idempotent.
    let db1 = Arc::new(Database::open(&db_path).unwrap());
    drop(db1);
    let db = Arc::new(Database::open(&db_path).unwrap());

    // Legacy duplicate tables and hot-index table/triggers are 100% eliminated.
    assert!(!db.table_exists("memory_hot_index"));
    assert!(!db.table_exists("memory_links"));
    assert!(!db.table_exists("memory_associations"));
    assert!(!db.table_exists("surprise_state"));
    assert!(db.table_exists("memory_edges"));
    assert_eq!(db.trigger_count_with_prefix("hot_index_"), 0);
    assert!(db.get_kv("memory_strength").is_none());
    assert!(db.get_kv("recent_replacements").is_none());

    // All user data migrated cleanly into native columns and unified tables.
    let m1 = db.get_memory_metrics(1).unwrap();
    assert!((m1.salience_boost - 0.0).abs() < 1e-9);
    assert_eq!(m1.recall_count, 0);
    assert!((m1.surprise_score - 0.0).abs() < 1e-9);
    assert!((m1.retention_factor - 1.0).abs() < 1e-9);
    assert!((m1.strength - 2.25).abs() < 1e-9);

    assert_eq!(db.memory_edge_count(Some("link")), 1);
    assert_eq!(db.memory_edge_count(Some("assoc")), 1);

    let surprise_row = db.load_surprise_state("daily_legacy").unwrap();
    assert!((surprise_row.momentum - 0.42).abs() < 1e-9);
    assert_eq!(surprise_row.sample_count, 3);

    let atts = list_scoped_attitudes(&db, None, 10);
    assert_eq!(atts.len(), 1);
    assert_eq!(atts[0].scope, "daily");
    assert!((atts[0].surprise_momentum - 0.0).abs() < 1e-9);

    // Verify consolidated tables accept writes immediately after migration.
    let mem = Memory::new(Arc::clone(&db), None, true);
    let res = mem.reconsolidate_recalled(&ReconsolidationRequest {
        memory_ids: &[1],
        feedback_gain: 1.0,
        now: Some(2000.0),
    });
    assert_eq!(res.memories_boosted, 1);
    assert!(res.max_salience_after > 0.0);
    let snap = mem.rebuild_hot_index(3, Some(2000.0)).unwrap();
    assert_eq!(snap.character_epoch, 3);
    assert_eq!(snap.salient_episodes.len(), 2);
}

#[test]
fn realm_post_retrieval_reconsolidation_is_bounded_decays_and_spreads_one_hop() {
    let db = Arc::new(Database::open(":memory:").unwrap());
    let mem = Memory::new(Arc::clone(&db), Some(Arc::new(OrthogonalTestEmbedder)), true);
    let t0 = 1_780_000_000.0;

    // Two lexically and vectorially disjoint memories.
    let m_rain = mem
        .remember_rich(&RememberRequest {
            content: "We shared an umbrella in heavy rain outside the station",
            kind: "experience",
            at: Some(t0 - 600.0),
            emotion_peak: Some(0.75),
            extra: MemoryExtra {
                emotion_name: "tender",
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
    let m_star = mem
        .remember_rich(&RememberRequest {
            content: "He promised to watch starlight together on the quiet rooftop",
            kind: "experience",
            at: Some(t0 - 500.0),
            emotion_peak: Some(0.80),
            extra: MemoryExtra {
                emotion_name: "happy",
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
    let m_noise = mem
        .remember_rich(&RememberRequest {
            content: "Bought laundry detergent and groceries on Tuesday",
            kind: "user_statement",
            at: Some(t0 - 400.0),
            emotion_peak: Some(0.05),
            ..Default::default()
        })
        .unwrap();
    assert!(m_noise > 0);

    // Before co-retrieval reconsolidation, querying about rain does not pull the disjoint starlight memory.
    let before = mem.recall_structured(&RecallRequest {
        channels: MemoryQueryChannels {
            primary: "heavy rain umbrella station",
            recent_context: &[],
            ambient_cues: &[],
        },
        now: Some(t0),
        ..Default::default()
    });
    let before_ids: Vec<i64> = before.iter().filter_map(|v| v["id"].as_i64()).collect();
    assert!(before_ids.contains(&m_rain));
    assert!(!before_ids.contains(&m_star));

    // Co-recall [m_rain, m_star] repeatedly to verify atomic association strengthening and strict upper bounds.
    let living = &MindSpec::global().living_memory;
    let mut prev_w = 0.0;
    let mut prev_sal = 0.0;
    for step in 0..40 {
        let out = mem.reconsolidate_recalled(&ReconsolidationRequest {
            memory_ids: &[m_rain, m_star],
            feedback_gain: 1.0,
            now: Some(t0 + step as f64),
        });
        assert_eq!(out.memories_boosted, 2);
        assert_eq!(out.association_pairs_updated, 1);
        assert!(out.max_edge_weight_after >= prev_w);
        assert!(out.max_edge_weight_after <= living.assoc_max_weight + 1e-6);
        assert!(out.max_salience_after >= prev_sal);
        assert!(out.max_salience_after <= living.salience_max_boost + 1e-6);
        prev_w = out.max_edge_weight_after;
        prev_sal = out.max_salience_after;
    }
    assert!(prev_w > 0.90 && prev_w <= 1.0);
    assert!(prev_sal > 0.50 && prev_sal <= living.salience_max_boost + 1e-6);

    // After co-retrieval reconsolidation, querying about rain surfaces m_star via 1-hop associative spread.
    let after = mem.recall_structured(&RecallRequest {
        channels: MemoryQueryChannels {
            primary: "heavy rain umbrella station",
            recent_context: &[],
            ambient_cues: &[],
        },
        now: Some(t0 + 60.0),
        ..Default::default()
    });
    let after_ids: Vec<i64> = after.iter().filter_map(|v| v["id"].as_i64()).collect();
    assert!(after_ids.contains(&m_rain));
    assert!(
        after_ids.contains(&m_star),
        "1-hop associative diffusion must recall co-retrieved emotional memory"
    );
    assert!(!after_ids.contains(&m_noise));

    // Casual chitchat still respects the 0-recall quiet silence gate.
    let quiet = mem.recall_structured(&RecallRequest {
        channels: MemoryQueryChannels {
            primary: "ok",
            recent_context: &[],
            ambient_cues: &[],
        },
        now: Some(t0 + 60.0),
        ..Default::default()
    });
    assert!(quiet.is_empty());

    // After several half-lives, offline maintenance decays and eventually prunes unrefreshed edges.
    let far_future = t0 + living.assoc_half_life_secs * 10.0;
    let decayed = db.decay_and_prune_memory_associations(
        far_future,
        living.assoc_half_life_secs,
        living.assoc_prune_min_weight,
    );
    assert!(decayed >= 2);
    assert!(db.memory_associations_for_seeds(&[m_rain]).is_empty());
}

#[test]
fn titans_surprise_momentum_habituates_trivia_and_protects_inflections() {
    let db = Arc::new(Database::open(":memory:").unwrap());
    let mem = Memory::new(Arc::clone(&db), Some(Arc::new(OrthogonalTestEmbedder)), true);
    let t0 = 1_781_000_000.0;
    let eta = MindSpec::global().living_memory.surprise_eta;

    // Verify exact recursive update formula at dt = 0: surprise_momentum = eta * prev + (1 - eta) * novelty.
    let v_routine = unit_axis(8, 2);
    let s1 = update_surprise_momentum(
        &db,
        &SurpriseObservation {
            scope: "formula_check",
            embedding: Some(&v_routine),
            emotion_peak: 0.05,
            valence: 0.0,
            state_shift: 0.0,
            now: Some(t0),
        },
    )
    .unwrap();
    let expected_s1 = (1.0 - eta) * s1.novelty;
    assert!((s1.surprise_momentum - expected_s1).abs() < 1e-9);

    let s2 = update_surprise_momentum(
        &db,
        &SurpriseObservation {
            scope: "formula_check",
            embedding: Some(&v_routine),
            emotion_peak: 0.05,
            valence: 0.0,
            state_shift: 0.0,
            now: Some(t0),
        },
    )
    .unwrap();
    let expected_s2 = eta * s1.surprise_momentum + (1.0 - eta) * s2.novelty;
    assert!((s2.surprise_momentum - expected_s2).abs() < 1e-9);
    assert!(s2.surprise_momentum < s1.surprise_momentum);
    assert!((current_surprise_momentum(&db, "formula_check") - s2.surprise_momentum).abs() < 1e-9);

    // Stream of repetitive mundane trivia into memory: first encodes, subsequent duplicates habituate-merge.
    let first_trivia = mem
        .remember_with_surprise(
            &RememberRequest {
                content: "Did routine laundry and bought groceries again",
                kind: "user_statement",
                at: Some(t0),
                emotion_peak: Some(0.05),
                ..Default::default()
            },
            &SurpriseObservation {
                scope: "stream",
                embedding: Some(&v_routine),
                emotion_peak: 0.05,
                valence: 0.0,
                state_shift: 0.0,
                now: Some(t0),
            },
        )
        .unwrap();
    let first_id = match first_trivia.action {
        SurpriseEncodingAction::EncodedNormal { memory_id }
        | SurpriseEncodingAction::EncodedProtected { memory_id } => memory_id,
        other => panic!("expected initial encode, got {other:?}"),
    };

    // Repeated mundane entries with identical vector & low emotion collapse via habituation merge.
    let mut merged_count = 0usize;
    for step in 1..=5 {
        let content = format!("Routine laundry and groceries errand #{step}");
        let res = mem
            .remember_with_surprise(
                &RememberRequest {
                    content: &content,
                    kind: "user_statement",
                    at: Some(t0 + (step as f64) * 30.0),
                    emotion_peak: Some(0.05),
                    ..Default::default()
                },
                &SurpriseObservation {
                    scope: "stream",
                    embedding: Some(&v_routine),
                    emotion_peak: 0.05,
                    valence: 0.0,
                    state_shift: 0.0,
                    now: Some(t0 + (step as f64) * 30.0),
                },
            )
            .unwrap();
        if let SurpriseEncodingAction::HabituatedMerged { existing_id } = res.action {
            assert_eq!(existing_id, first_id);
            merged_count += 1;
        }
    }
    assert!(
        merged_count >= 4,
        "repetitive mundane trivia should trigger habituation merge, got {merged_count}"
    );

    // Sudden orthogonal high-emotion inflection event gets durable protected encoding.
    let v_inflection = unit_axis(8, 3);
    let inflection = mem
        .remember_with_surprise(
            &RememberRequest {
                content: "He surprised me with front-row violin concert tickets on our anniversary",
                kind: "experience",
                at: Some(t0 + 200.0),
                emotion_peak: Some(0.92),
                extra: MemoryExtra {
                    emotion_name: "happy",
                    ..Default::default()
                },
                ..Default::default()
            },
            &SurpriseObservation {
                scope: "stream",
                embedding: Some(&v_inflection),
                emotion_peak: 0.92,
                valence: 0.95,
                state_shift: 0.85,
                now: Some(t0 + 200.0),
            },
        )
        .unwrap();
    let protected_id = match inflection.action {
        SurpriseEncodingAction::EncodedProtected { memory_id } => memory_id,
        other => panic!("expected EncodedProtected for high-surprise inflection, got {other:?}"),
    };
    assert!(inflection.salience_boost >= 0.15);
    assert!(inflection.retention_factor >= 1.5);

    // Also store a normal low-surprise memory with emotion_peak = 0.50 to compare offline decay protection.
    let normal_id = mem
        .remember(
            "Mildly pleasant afternoon tea break",
            "user_statement",
            None,
            Some(t0 + 200.0),
            Some(0.50),
        )
        .unwrap();
    assert!(db.update_memory_surprise_retention(&SurpriseRetentionUpdate {
        memory_id: normal_id,
        surprise_score: 0.05,
        salience_boost: 0.0,
        retention_factor: 0.5,
        high_surprise_threshold: 0.65,
        inflection_emotion_floor: 0.70,
    }));
    assert!(db.set_memory_updated_at(normal_id, t0 - 172_800.0));
    assert!(db.set_memory_updated_at(protected_id, t0 - 172_800.0));

    let _maint = apply_deterministic_maintenance(&db, t0 + 300.0);
    let prot_peak = db.get_memory_metrics(protected_id).unwrap().emotion_peak;
    let norm_peak = db.get_memory_metrics(normal_id).unwrap().emotion_peak;
    // Protected memory retains a much higher fraction of its emotion_peak than habituated trivia.
    assert!((prot_peak / 0.92) > (norm_peak / 0.50));

    // HabitusMem scoped attitudes: gaming scope and late_night scope stay isolated,
    // and high surprise momentum dishabituates arousal above routine decay.
    let routine_curve = habituated_arousal(0.85, 0.85, 5, 600.0);
    let dishab_curve = habituated_arousal_with_surprise(&HabituationCurveInput {
        prev_arousal: 0.85,
        incoming_arousal: 0.85,
        next_count: 5,
        elapsed_secs: 600.0,
        surprise_momentum: 0.80,
    });
    assert!(dishab_curve > routine_curve);

    let g1 = record_scoped_exposure(
        &db,
        &ScopedExposureInput {
            exposure: ExposureInput {
                target: "ranked queue",
                arousal_intensity: 0.80,
                valence_bias: -0.2,
                dominant_emotion: "worried",
                attitude_summary: "Tense during evening ranked match",
                source_event_id: None,
                embedding: Some(&v_routine),
                now: Some(t0),
            },
            scope: "gaming",
            state_shift: 0.1,
        },
    )
    .unwrap();
    let g2 = record_scoped_exposure(
        &db,
        &ScopedExposureInput {
            exposure: ExposureInput {
                target: "ranked queue",
                arousal_intensity: 0.80,
                valence_bias: -0.2,
                dominant_emotion: "worried",
                attitude_summary: "Used to evening ranked matches",
                source_event_id: None,
                embedding: Some(&v_routine),
                now: Some(t0 + 60.0),
            },
            scope: "gaming",
            state_shift: 0.0,
        },
    )
    .unwrap();
    let ln1 = record_scoped_exposure(
        &db,
        &ScopedExposureInput {
            exposure: ExposureInput {
                target: "ranked queue",
                arousal_intensity: 0.90,
                valence_bias: -0.6,
                dominant_emotion: "worried",
                attitude_summary: "Really worried when he queues at 3am",
                source_event_id: None,
                embedding: Some(&v_inflection),
                now: Some(t0 + 120.0),
            },
            scope: "late_night",
            state_shift: 0.7,
        },
    )
    .unwrap();
    assert_eq!(g1.scope, "gaming");
    assert_eq!(g2.attitude.exposure_count, 2);
    assert_eq!(ln1.scope, "late_night");
    assert_eq!(ln1.attitude.exposure_count, 1);
    assert_eq!(list_scoped_attitudes(&db, Some("gaming"), 8).len(), 1);
    assert_eq!(list_scoped_attitudes(&db, Some("late_night"), 8).len(), 1);
}

#[test]
fn idle_sleep_hot_index_speculative_recall_is_epoch_safe_readonly_and_submillisecond() {
    let db = Arc::new(Database::open(":memory:").unwrap());
    let mem = Memory::new(Arc::clone(&db), Some(Arc::new(OrthogonalTestEmbedder)), true);
    let t0 = 1_782_000_000.0;

    let e1 = db
        .add_event("user", "Let us catch the violin concert next Friday", "master", Some(t0), Default::default())
        .unwrap();
    let due_at = t0 + 86400.0;
    db.upsert_thread(&UpsertThreadRow {
        subject: "violin_concert",
        summary: "Violin concert date next Friday",
        weight: 0.9,
        follow_up_at: Some(due_at),
        follow_up_until: None,
        due_at: Some(due_at),
        now: t0,
        source_event_id: Some(e1),
        owner: "shared",
        wake: "",
    })
    .unwrap();

    let m1 = mem
        .remember_hippocampal(&RememberRequest {
            content: "Shared umbrella under heavy rain after work",
            kind: "experience",
            source_event_id: Some(e1),
            at: Some(t0 - 120.0),
            emotion_peak: Some(0.85),
            extra: MemoryExtra {
                scene_context: "rainy station",
                emotion_name: "tender",
                felt_note: "felt safe walking beside him",
            },
            hints: HippocampalHints {
                entities: &["umbrella".to_string(), "station".to_string()],
                trigger_cues: "rain umbrella",
            },
            ..Default::default()
        })
        .unwrap();
    let m2 = mem
        .remember_hippocampal(&RememberRequest {
            content: "Watched starlight on the rooftop after the rain cleared",
            kind: "experience",
            source_event_id: Some(e1),
            at: Some(t0 - 60.0),
            emotion_peak: Some(0.88),
            extra: MemoryExtra {
                scene_context: "rooftop night",
                emotion_name: "happy",
                felt_note: "wanted the night to last forever",
            },
            hints: HippocampalHints {
                entities: &["rooftop".to_string(), "starlight".to_string()],
                trigger_cues: "rooftop starlight",
            },
            ..Default::default()
        })
        .unwrap();
    let _ = mem.reconsolidate_recalled(&ReconsolidationRequest {
        memory_ids: &[m1, m2],
        feedback_gain: 1.0,
        now: Some(t0),
    });

    let _ = record_scoped_exposure(
        &db,
        &ScopedExposureInput {
            exposure: ExposureInput {
                target: "rainy evenings",
                arousal_intensity: 0.72,
                valence_bias: 0.65,
                dominant_emotion: "tender",
                attitude_summary: "Fond of cozy rainy evenings with him",
                source_event_id: Some(e1),
                embedding: Some(&unit_axis(8, 0)),
                now: Some(t0),
            },
            scope: "intimate",
            state_shift: 0.2,
        },
    )
    .unwrap();
    db.add_user_understanding(&NewUserUnderstanding {
        facet: "likes",
        content: "Enjoys classical violin performances",
        status: "confirmed",
        evidence_ids: &[format!("E{e1}")],
        seen_count: 3,
        locked: false,
        created_stage: 2,
        now: t0,
    })
    .unwrap();

    // Run deterministic idle sleep-time compute channel for character epoch 7 (strictly in-RAM HotIndex).
    let sleep_report = run_idle_sleep_compute(&mem, 7, t0 + 10.0).unwrap();
    assert_eq!(sleep_report.hot_index.character_epoch, 7);
    assert!(!sleep_report.hot_index.active_threads.is_empty());
    assert!(!sleep_report.hot_index.salient_episodes.is_empty());
    assert!(!sleep_report.hot_index.emotional_anchors.is_empty());
    assert!(!sleep_report.hot_index.core_attitudes.is_empty());
    assert!(!sleep_report.hot_index.core_profiles.is_empty());
    assert!(!db.table_exists("memory_hot_index"));

    // Record DB counters before speculative_hot_recall to prove zero side effects.
    let recalls_before = db.get_memory_metrics(m1).unwrap().recall_count
        + db.get_memory_metrics(m2).unwrap().recall_count;
    let assoc_count_before = db.memory_edge_count(Some("assoc"));

    // Sub-millisecond hot recall via top-level API.
    let q_vec = unit_axis(8, 0);
    let hot = speculative_hot_recall(
        &mem,
        &SpeculativeHotRecallRequest {
            character_epoch: 7,
            query_text: "rain umbrella station",
            query_vector: Some(&q_vec),
            ..Default::default()
        },
    );
    assert!(hot.epoch_matched);
    assert!(hot.cache_hit);
    assert_eq!(hot.episodes[0].id, m1);
    assert!(!hot.threads.is_empty());
    assert!(!hot.anchors.is_empty());
    assert!(!hot.anchors[0].neighbors.is_empty());
    assert!(!hot.attitudes.is_empty());
    assert!(!hot.profiles.is_empty());

    // Verify strictly read-only / zero side effects.
    let recalls_after = db.get_memory_metrics(m1).unwrap().recall_count
        + db.get_memory_metrics(m2).unwrap().recall_count;
    let assoc_count_after = db.memory_edge_count(Some("assoc"));
    assert_eq!(recalls_before, recalls_after);
    assert_eq!(assoc_count_before, assoc_count_after);

    // Character epoch mismatch must NEVER leak epoch 7 data.
    let wrong_epoch = speculative_hot_recall(
        &mem,
        &SpeculativeHotRecallRequest {
            character_epoch: 8,
            query_text: "rain umbrella",
            ..Default::default()
        },
    );
    assert!(!wrong_epoch.epoch_matched);
    assert!(wrong_epoch.episodes.is_empty());
    assert!(wrong_epoch.threads.is_empty());
    assert!(wrong_epoch.anchors.is_empty());

    // Fresh Memory handle starts cold in RAM until explicitly rebuilt (zero DB hot-index table).
    let cold_mem = Memory::new(Arc::clone(&db), None, true);
    let cold_miss = speculative_hot_recall(
        &cold_mem,
        &SpeculativeHotRecallRequest {
            character_epoch: 7,
            query_text: "violin concert",
            ..Default::default()
        },
    );
    assert!(!cold_miss.epoch_matched);
    cold_mem.rebuild_hot_index(7, Some(t0 + 15.0)).unwrap();
    let warm_hit = speculative_hot_recall(
        &cold_mem,
        &SpeculativeHotRecallRequest {
            character_epoch: 7,
            query_text: "violin concert",
            ..Default::default()
        },
    );
    assert!(warm_hit.epoch_matched);
    assert!(warm_hit.cache_hit);

    // Explicit epoch invalidation clears RAM cache immediately.
    cold_mem.invalidate_hot_index(9);
    let after_inval = speculative_hot_recall(
        &cold_mem,
        &SpeculativeHotRecallRequest {
            character_epoch: 9,
            query_text: "violin concert",
            ..Default::default()
        },
    );
    assert!(!after_inval.epoch_matched);

    // Reflection hook rebuilds hot index for the new epoch cleanly.
    let refreshed = refresh_hot_index_after_reflection(&mem, 9, t0 + 30.0).unwrap();
    assert_eq!(refreshed.character_epoch, 9);

    // Measure microsecond latency over 1,000 hot-cache queries.
    let req = SpeculativeHotRecallRequest {
        character_epoch: 9,
        query_text: "rain umbrella starlight rooftop violin",
        query_vector: Some(&q_vec),
        ..Default::default()
    };
    // Warm up once.
    let _ = speculative_hot_recall(&mem, &req);
    let iterations = 1_000usize;
    let mut samples_ns = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        let res = speculative_hot_recall(&mem, &req);
        let elapsed_ns = start.elapsed().as_nanos() as u64;
        assert!(res.epoch_matched && res.cache_hit);
        samples_ns.push(elapsed_ns);
    }
    samples_ns.sort_unstable();
    let avg_us = (samples_ns.iter().sum::<u64>() as f64) / (iterations as f64) / 1000.0;
    let p50_us = (samples_ns[iterations / 2] as f64) / 1000.0;
    let p95_us = (samples_ns[(iterations * 95) / 100] as f64) / 1000.0;
    let p99_us = (samples_ns[(iterations * 99) / 100] as f64) / 1000.0;
    eprintln!(
        "[HOT-INDEX-BENCH] iterations={iterations} avg={avg_us:.2}us p50={p50_us:.2}us p95={p95_us:.2}us p99={p99_us:.2}us"
    );
    assert!(
        avg_us < 1000.0,
        "speculative_hot_recall must be sub-millisecond, got avg={avg_us:.2}us"
    );
}

#[test]
fn regression_b1_hot_index_invalidates_on_same_epoch_delete_supersede_and_misheard() {
    let db = Arc::new(Database::open(":memory:").unwrap());
    let mem = Memory::new(Arc::clone(&db), Some(Arc::new(OrthogonalTestEmbedder)), true);
    let t0 = 1_783_000_000.0;

    let e1 = db
        .add_event("user", "Shared umbrella in rain", "master", Some(t0), Default::default())
        .unwrap();
    let e2 = db
        .add_event("user", "Watched starlight on rooftop", "master", Some(t0 + 10.0), Default::default())
        .unwrap();
    let m1 = mem
        .remember_rich(&RememberRequest {
            content: "Shared umbrella in heavy rain",
            kind: "user_statement",
            source_event_id: Some(e1),
            at: Some(t0),
            emotion_peak: Some(0.8),
            ..Default::default()
        })
        .unwrap();
    let m2 = mem
        .remember_rich(&RememberRequest {
            content: "Watched starlight on the quiet rooftop",
            kind: "user_statement",
            source_event_id: Some(e2),
            at: Some(t0 + 10.0),
            emotion_peak: Some(0.8),
            ..Default::default()
        })
        .unwrap();
    let _ = mem.reconsolidate_recalled(&ReconsolidationRequest {
        memory_ids: &[m1, m2],
        feedback_gain: 1.0,
        now: Some(t0 + 20.0),
    });

    // 1. Same-epoch explicit invalidation clears RAM cache immediately.
    mem.rebuild_hot_index(11, Some(t0 + 30.0)).unwrap();
    assert!(speculative_hot_recall(
        &mem,
        &SpeculativeHotRecallRequest {
            character_epoch: 11,
            query_text: "rain",
            ..Default::default()
        }
    )
    .epoch_matched);
    mem.invalidate_hot_index(11);
    let after_same_epoch_inval = speculative_hot_recall(
        &mem,
        &SpeculativeHotRecallRequest {
            character_epoch: 11,
            query_text: "rain",
            ..Default::default()
        },
    );
    assert!(!after_same_epoch_inval.epoch_matched);
    assert!(after_same_epoch_inval.episodes.is_empty());

    // 2. Deleting a memory bumps AtomicU64 hot_generation and immediately invalidates in-RAM HotIndex.
    mem.rebuild_hot_index(11, Some(t0 + 40.0)).unwrap();
    assert!(mem.delete(m2));
    let after_delete = speculative_hot_recall(
        &mem,
        &SpeculativeHotRecallRequest {
            character_epoch: 11,
            query_text: "starlight",
            ..Default::default()
        },
    );
    assert!(!after_delete.epoch_matched);
    assert!(after_delete.episodes.is_empty());

    // 3. Superseding a memory immediately invalidates the in-RAM HotIndex.
    mem.rebuild_hot_index(11, Some(t0 + 50.0)).unwrap();
    let m1_new = mem
        .supersede_memory(&wife_mind::domain::memory::SupersedeRequest {
            old_id: m1,
            new_content: "Shared umbrella in soft drizzle",
            source_event_id: Some(e1),
            source_event_ids: &[e1],
            hints: HippocampalHints::default(),
            now: Some(t0 + 60.0),
            user_only: true,
        })
        .unwrap();
    assert!(m1_new != m1);
    assert!(!speculative_hot_recall(
        &mem,
        &SpeculativeHotRecallRequest {
            character_epoch: 11,
            query_text: "rain",
            ..Default::default()
        }
    )
    .epoch_matched);

    // 4. Marking the source event misheard via typed Listen correction immediately invalidates
    //    the in-RAM HotIndex, and rebuilding afterwards excludes the misheard memory.
    let mut voice_meta = serde_json::Map::new();
    voice_meta.insert("channel".into(), serde_json::json!("voice"));
    voice_meta.insert("input_type".into(), serde_json::json!("voice"));
    let e_voice = db
        .add_event("user", "Shared umbrella in rain voice", "master", Some(t0 + 62.0), voice_meta)
        .unwrap();
    let m_voice = mem
        .remember_rich(&RememberRequest {
            content: "Shared umbrella in soft drizzle voice",
            kind: "user_statement",
            source_event_id: Some(e_voice),
            at: Some(t0 + 62.0),
            emotion_peak: Some(0.85),
            ..Default::default()
        })
        .unwrap();
    let m3 = mem
        .remember_rich(&RememberRequest {
            content: "Violin concert rehearsal",
            kind: "user_statement",
            at: Some(t0 + 65.0),
            emotion_peak: Some(0.8),
            ..Default::default()
        })
        .unwrap();
    let _ = mem.reconsolidate_recalled(&ReconsolidationRequest {
        memory_ids: &[m_voice, m3],
        feedback_gain: 1.0,
        now: Some(t0 + 70.0),
    });
    let e_fix = db
        .add_event("user", "No I said train not rain", "master", Some(t0 + 74.0), Default::default())
        .unwrap();
    mem.rebuild_hot_index(11, Some(t0 + 75.0)).unwrap();
    assert!(wife_mind::cognition::listening::note_correction(
        &db,
        e_fix,
        wife_mind::cognition::listening::Correction::Transcript(e_voice),
    ));
    assert!(!speculative_hot_recall(
        &mem,
        &SpeculativeHotRecallRequest {
            character_epoch: 11,
            query_text: "umbrella",
            ..Default::default()
        }
    )
    .epoch_matched);

    let rebuilt = mem.rebuild_hot_index(11, Some(t0 + 80.0)).unwrap();
    assert!(!rebuilt.salient_episodes.iter().any(|e| e.id == m_voice));
    assert!(!rebuilt.emotional_anchors.iter().any(|a| a.memory_id == m_voice));
    for anc in &rebuilt.emotional_anchors {
        assert!(!anc.neighbors.iter().any(|n| n.memory_id == m_voice));
    }
}

#[test]
fn regression_b2_cold_loaded_hot_index_matches_warm_vector_ranking() {
    let db = Arc::new(Database::open(":memory:").unwrap());
    let warm_mem = Memory::new(Arc::clone(&db), Some(Arc::new(OrthogonalTestEmbedder)), true);
    let t0 = 1_784_000_000.0;

    // m_rain (axis 0) has slightly higher emotion_peak than m_star (axis 1),
    // so WITHOUT vectors m_rain ranks #1; WITH query_vector = axis 1, m_star MUST rank #1!
    let m_rain = warm_mem
        .remember_rich(&RememberRequest {
            content: "Heavy rain outside the station",
            kind: "experience",
            at: Some(t0),
            emotion_peak: Some(0.85),
            ..Default::default()
        })
        .unwrap();
    let m_star = warm_mem
        .remember_rich(&RememberRequest {
            content: "Starlight on the rooftop",
            kind: "experience",
            at: Some(t0 - 10.0),
            emotion_peak: Some(0.75),
            ..Default::default()
        })
        .unwrap();
    let _ = warm_mem.reconsolidate_recalled(&ReconsolidationRequest {
        memory_ids: &[m_rain, m_star],
        feedback_gain: 1.0,
        now: Some(t0 + 5.0),
    });

    let att_rain = record_scoped_exposure(
        &db,
        &ScopedExposureInput {
            exposure: ExposureInput {
                target: "rainy walk",
                arousal_intensity: 0.85,
                valence_bias: 0.5,
                dominant_emotion: "tender",
                attitude_summary: "Warm umbrella walks",
                source_event_id: None,
                embedding: Some(&unit_axis(8, 0)),
                now: Some(t0),
            },
            scope: "daily",
            state_shift: 0.1,
        },
    )
    .unwrap();
    let att_star = record_scoped_exposure(
        &db,
        &ScopedExposureInput {
            exposure: ExposureInput {
                target: "rooftop stargazing",
                arousal_intensity: 0.70,
                valence_bias: 0.6,
                dominant_emotion: "happy",
                attitude_summary: "Quiet night sky together",
                source_event_id: None,
                embedding: Some(&unit_axis(8, 1)),
                now: Some(t0),
            },
            scope: "daily",
            state_shift: 0.1,
        },
    )
    .unwrap();

    warm_mem.rebuild_hot_index(21, Some(t0 + 10.0)).unwrap();

    let q_star = unit_axis(8, 1);
    let req = SpeculativeHotRecallRequest {
        character_epoch: 21,
        query_text: "",
        query_vector: Some(&q_star),
        ..Default::default()
    };
    let warm_res = speculative_hot_recall(&warm_mem, &req);
    assert!(warm_res.epoch_matched && warm_res.cache_hit);
    assert_eq!(warm_res.episodes[0].id, m_star);
    assert_eq!(warm_res.anchors[0].memory_id, m_star);
    assert_eq!(warm_res.attitudes[0].id, att_star.attitude.id);
    assert_ne!(att_rain.attitude.id, att_star.attitude.id);

    // Fresh in-RAM rebuild on a second Memory handle produces identical vector ranking.
    let fresh_mem = Memory::new(Arc::clone(&db), None, true);
    fresh_mem.rebuild_hot_index(21, Some(t0 + 10.0)).unwrap();
    let fresh_res = speculative_hot_recall(&fresh_mem, &req);
    assert!(fresh_res.epoch_matched && fresh_res.cache_hit);
    assert_eq!(fresh_res.episodes[0].id, warm_res.episodes[0].id);
    assert_eq!(fresh_res.anchors[0].memory_id, warm_res.anchors[0].memory_id);
    assert_eq!(fresh_res.attitudes[0].id, warm_res.attitudes[0].id);
}

#[test]
fn regression_b3_protected_memory_never_downgraded_and_unreliable_events_skipped() {
    let db = Arc::new(Database::open(":memory:").unwrap());
    let mem = Memory::new(Arc::clone(&db), Some(Arc::new(OrthogonalTestEmbedder)), true);
    let t0 = 1_785_000_000.0;

    // 1. Unreliable (misheard) source event must be rejected BEFORE mutating surprise_state or memories.
    let mut bad_meta = serde_json::Map::new();
    bad_meta.insert("misheard".into(), serde_json::json!(1));
    let e_bad = db
        .add_event("user", "Misheard violin concert", "master", Some(t0), bad_meta)
        .unwrap();
    let v_concert = unit_axis(8, 3);
    let skipped = mem
        .remember_with_surprise(
            &RememberRequest {
                content: "Misheard violin concert",
                kind: "user_statement",
                source_event_id: Some(e_bad),
                at: Some(t0),
                emotion_peak: Some(0.95),
                ..Default::default()
            },
            &SurpriseObservation {
                scope: "b3_guard",
                embedding: Some(&v_concert),
                emotion_peak: 0.95,
                valence: 0.8,
                state_shift: 0.9,
                now: Some(t0),
            },
        )
        .unwrap();
    assert_eq!(skipped.action, SurpriseEncodingAction::Skipped);
    assert!(db.load_surprise_state("b3_guard").is_none());

    // 2. Encode a high-emotion / high-surprise protected memory on axis 3.
    let e_good = db
        .add_event("user", "Anniversary violin concert tickets", "master", Some(t0 + 10.0), Default::default())
        .unwrap();
    let prot = mem
        .remember_with_surprise(
            &RememberRequest {
                content: "Anniversary violin concert tickets",
                kind: "user_statement",
                source_event_id: Some(e_good),
                at: Some(t0 + 10.0),
                emotion_peak: Some(0.92),
                ..Default::default()
            },
            &SurpriseObservation {
                scope: "b3_stream",
                embedding: Some(&v_concert),
                emotion_peak: 0.92,
                valence: 0.9,
                state_shift: 0.8,
                now: Some(t0 + 10.0),
            },
        )
        .unwrap();
    let prot_id = match prot.action {
        SurpriseEncodingAction::EncodedProtected { memory_id } => memory_id,
        other => panic!("expected EncodedProtected, got {other:?}"),
    };
    let prot_before = db.get_memory_metrics(prot_id).unwrap();
    let prot_surprise_before = prot_before.surprise_score;
    let prot_ret_before = prot_before.retention_factor;
    assert!(prot_ret_before >= 1.5);

    // 3. Repeated low-emotion events with the SAME vector & content drive momentum low,
    //    yet MUST NEVER downgrade the protected memory's surprise_score or retention_factor.
    for step in 1..=6 {
        let _ = mem
            .remember_with_surprise(
                &RememberRequest {
                    content: "Anniversary violin concert tickets",
                    kind: "user_statement",
                    at: Some(t0 + 10.0 + (step as f64) * 15.0),
                    emotion_peak: Some(0.05),
                    ..Default::default()
                },
                &SurpriseObservation {
                    scope: "b3_stream",
                    embedding: Some(&v_concert),
                    emotion_peak: 0.05,
                    valence: 0.0,
                    state_shift: 0.0,
                    now: Some(t0 + 10.0 + (step as f64) * 15.0),
                },
            )
            .unwrap();
    }
    let prot_after = db.get_memory_metrics(prot_id).unwrap();
    assert!(prot_after.surprise_score >= prot_surprise_before - 1e-9);
    assert!(prot_after.retention_factor >= prot_ret_before - 1e-9);

    // 4. Habituated merge on a routine non-protected row preserves source_event_ids and hints.
    let v_routine = unit_axis(8, 2);
    let e_r1 = db
        .add_event("user", "Did laundry morning", "master", Some(t0 + 200.0), Default::default())
        .unwrap();
    let e_r2 = db
        .add_event("user", "Did laundry evening", "master", Some(t0 + 230.0), Default::default())
        .unwrap();
    // Seed low-momentum routine baseline first.
    let first_r = mem
        .remember_with_surprise(
            &RememberRequest {
                content: "Routine laundry chores",
                kind: "user_statement",
                source_event_id: Some(e_r1),
                at: Some(t0 + 200.0),
                emotion_peak: Some(0.05),
                ..Default::default()
            },
            &SurpriseObservation {
                scope: "b3_routine",
                embedding: Some(&v_routine),
                emotion_peak: 0.05,
                valence: 0.0,
                state_shift: 0.0,
                now: Some(t0 + 200.0),
            },
        )
        .unwrap();
    let routine_id = match first_r.action {
        SurpriseEncodingAction::EncodedNormal { memory_id } => memory_id,
        other => panic!("expected EncodedNormal, got {other:?}"),
    };
    let mut merged_seen = false;
    for step in 1..=4 {
        let extra_entities = vec!["detergent".to_string()];
        let out = mem
            .remember_with_surprise(
                &RememberRequest {
                    content: &format!("Routine laundry groceries errand {step}"),
                    kind: "user_statement",
                    source_event_id: Some(e_r2),
                    source_event_ids: &[e_r2],
                    at: Some(t0 + 200.0 + (step as f64) * 20.0),
                    emotion_peak: Some(0.05),
                    hints: HippocampalHints {
                        entities: &extra_entities,
                        trigger_cues: "laundry_day",
                    },
                    ..Default::default()
                },
                &SurpriseObservation {
                    scope: "b3_routine",
                    embedding: Some(&v_routine),
                    emotion_peak: 0.05,
                    valence: 0.0,
                    state_shift: 0.0,
                    now: Some(t0 + 200.0 + (step as f64) * 20.0),
                },
            )
            .unwrap();
        if let SurpriseEncodingAction::HabituatedMerged { existing_id } = out.action {
            assert_eq!(existing_id, routine_id);
            merged_seen = true;
        }
    }
    assert!(merged_seen);
    let rm = db.get_memory_metrics(routine_id).unwrap();
    assert!(
        rm.source_event_ids_json.contains(&e_r1.to_string())
            && rm.source_event_ids_json.contains(&e_r2.to_string())
    );
    assert!(rm.entities_json.contains("detergent"));
    assert!(rm.trigger_cues.contains("laundry_day"));
}

#[test]
fn regression_b4_realm_strict_one_hop_no_two_hop_leak_and_atomic_strength_tx() {
    let db = Arc::new(Database::open(":memory:").unwrap());
    let mem = Memory::new(Arc::clone(&db), Some(Arc::new(OrthogonalTestEmbedder)), true);
    let t0 = 1_786_000_000.0;

    // Three lexically & vectorially disjoint memories: A (rain), B (starlight), C (concert).
    let m_a = mem
        .remember_rich(&RememberRequest {
            content: "Heavy rain umbrella outside the station",
            kind: "experience",
            at: Some(t0 - 300.0),
            emotion_peak: Some(0.8),
            ..Default::default()
        })
        .unwrap();
    let m_b = mem
        .remember_rich(&RememberRequest {
            content: "Starlight on the rooftop balcony",
            kind: "experience",
            at: Some(t0 - 200.0),
            emotion_peak: Some(0.8),
            ..Default::default()
        })
        .unwrap();
    let m_c = mem
        .remember_rich(&RememberRequest {
            content: "Violin concert encore in autumn",
            kind: "experience",
            at: Some(t0 - 100.0),
            emotion_peak: Some(0.8),
            ..Default::default()
        })
        .unwrap();

    // Build strong 1-hop chains A<->B and B<->C, with NO direct A<->C association edge.
    for step in 0..8 {
        let _ = mem.reconsolidate_recalled(&ReconsolidationRequest {
            memory_ids: &[m_a, m_b],
            feedback_gain: 1.0,
            now: Some(t0 + (step as f64) * 5.0),
        });
        let _ = mem.reconsolidate_recalled(&ReconsolidationRequest {
            memory_ids: &[m_b, m_c],
            feedback_gain: 1.0,
            now: Some(t0 + (step as f64) * 5.0 + 1.0),
        });
    }

    // Querying A must recall A (direct) and B (strict 1-hop), and MUST NOT leak C (2-hop)!
    let recalled = mem.recall_structured(&RecallRequest {
        channels: MemoryQueryChannels {
            primary: "heavy rain umbrella station",
            recent_context: &[],
            ambient_cues: &[],
        },
        now: Some(t0 + 100.0),
        ..Default::default()
    });
    let ids: Vec<i64> = recalled.iter().filter_map(|v| v["id"].as_i64()).collect();
    assert!(ids.contains(&m_a));
    assert!(ids.contains(&m_b), "strict 1-hop neighbor B must be recalled");
    assert!(
        !ids.contains(&m_c),
        "2-hop association C must NOT leak through PPR shared adjacency"
    );

    // Verify native memories.strength + recall_count + memory_edges stay synchronized (zero kv['memory_strength']).
    assert!(db.get_kv("memory_strength").is_none());
    let m_a_metrics = db.get_memory_metrics(m_a).unwrap();
    assert!(m_a_metrics.strength > 1.0);
    assert!(m_a_metrics.recall_count >= 8);
    assert!(db.memory_edge_count(Some("assoc")) >= 4);

    // Verify NaN / Infinity safety across reconsolidation & habituation helpers.
    let nan_out = mem.reconsolidate_recalled(&ReconsolidationRequest {
        memory_ids: &[m_a, m_b],
        feedback_gain: f64::NAN,
        now: Some(f64::NAN),
    });
    assert_eq!(nan_out.memories_boosted, 2);
    assert!(nan_out.max_salience_after.is_finite());
    assert!(nan_out.max_edge_weight_after.is_finite());
    let nan_hab = habituated_arousal_with_surprise(&HabituationCurveInput {
        prev_arousal: f64::NAN,
        incoming_arousal: f64::INFINITY,
        next_count: 3,
        elapsed_secs: f64::NAN,
        surprise_momentum: f64::NAN,
    });
    assert!(nan_hab.is_finite());
}

#[test]
fn regression_r3_b1_concurrent_hot_index_invalidation_and_expired_anchor_isolation() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;

    let db = Arc::new(Database::open(":memory:").unwrap());
    let mem = Arc::new(Memory::new(
        Arc::clone(&db),
        Some(Arc::new(OrthogonalTestEmbedder)),
        true,
    ));
    let t0 = 1_787_000_000.0;

    // 1. Concurrent stress: readers hammering speculative_hot_recall / load_persisted_hot_index
    //    while writer repeatedly rebuilds, deletes a sentinel memory, and invalidates.
    let mut keep_ids = Vec::new();
    for i in 0..4 {
        let id = mem
            .remember_rich(&RememberRequest {
                content: &format!("Persistent rainy station memory #{i}"),
                kind: "experience",
                at: Some(t0 - (i as f64) * 10.0),
                emotion_peak: Some(0.8),
                ..Default::default()
            })
            .unwrap();
        keep_ids.push(id);
    }
    let _ = mem.reconsolidate_recalled(&ReconsolidationRequest {
        memory_ids: &keep_ids,
        feedback_gain: 1.0,
        now: Some(t0),
    });

    let done = Arc::new(AtomicBool::new(false));
    let mut readers = Vec::new();
    for _ in 0..3 {
        let mem_c = Arc::clone(&mem);
        let done_c = Arc::clone(&done);
        readers.push(thread::spawn(move || {
            let qv = unit_axis(8, 0);
            while !done_c.load(Ordering::Acquire) {
                let _ = speculative_hot_recall(
                    &mem_c,
                    &SpeculativeHotRecallRequest {
                        character_epoch: 31,
                        query_text: "rain station",
                        query_vector: Some(&qv),
                        ..Default::default()
                    },
                );
            }
        }));
    }

    for round in 0..40 {
        let now = t0 + (round as f64) * 5.0;
        let sentinel = mem
            .remember_rich(&RememberRequest {
                content: &format!("Ephemeral rooftop sentinel #{round}"),
                kind: "user_statement",
                at: Some(now),
                emotion_peak: Some(0.85),
                ..Default::default()
            })
            .unwrap();
        mem.rebuild_hot_index(31, Some(now + 1.0)).unwrap();
        assert!(mem.delete(sentinel));
        mem.invalidate_hot_index(31);
        let after = speculative_hot_recall(
            &mem,
            &SpeculativeHotRecallRequest {
                character_epoch: 31,
                query_text: "rooftop sentinel",
                ..Default::default()
            },
        );
        assert!(
            !after.episodes.iter().any(|e| e.id == sentinel),
            "deleted sentinel {sentinel} resurrected into hot recall"
        );
    }
    done.store(true, Ordering::Release);
    for h in readers {
        h.join().unwrap();
    }

    // 2. Expired web_search memory with association edges must never enter emotional_anchors
    //    when rebuild_hot_index is called directly.
    let expired_web_ts = t0 - 45.0 * 86400.0;
    let m_web = mem
        .remember_rich(&RememberRequest {
            content: "Expired weather search snippet",
            kind: "web_search",
            at: Some(expired_web_ts),
            emotion_peak: Some(0.9),
            ..Default::default()
        })
        .unwrap();
    assert!(db.set_memory_updated_at(m_web, expired_web_ts));
    let _ = mem.reconsolidate_recalled(&ReconsolidationRequest {
        memory_ids: &[keep_ids[0], m_web],
        feedback_gain: 1.0,
        now: Some(t0 + 500.0),
    });
    let snap = mem.rebuild_hot_index(31, Some(t0 + 501.0)).unwrap();
    assert!(!snap.salient_episodes.iter().any(|e| e.id == m_web));
    assert!(!snap.emotional_anchors.iter().any(|a| a.memory_id == m_web));
    for anc in &snap.emotional_anchors {
        assert!(!anc.neighbors.iter().any(|n| n.memory_id == m_web));
    }

    // 3. Legacy row with source_event_id set and source_event_ids='[]' preserves original event ID on merge.
    let e_old = db
        .add_event("user", "Old laundry errand", "master", Some(t0 + 600.0), Default::default())
        .unwrap();
    let e_new = db
        .add_event("user", "New laundry errand", "master", Some(t0 + 620.0), Default::default())
        .unwrap();
    let v_routine = unit_axis(8, 2);
    let blob: Vec<u8> = v_routine.iter().flat_map(|f| f.to_le_bytes()).collect();
    let legacy_id = db
        .insert_memory(&MemoryInsertRow {
            kind: "user_statement",
            content: "Legacy laundry chore",
            created_at: t0 + 600.0,
            updated_at: t0 + 600.0,
            source_event_id: Some(e_old),
            source_event_ids_json: "[]",
            embedding: Some(&blob),
            source_channel: "",
            scene_context: "",
            media_type: "",
            media_path: "",
            media_meta_json: "{}",
            media_embedding: None,
            emotion_peak: 0.05,
            emotion_name: "",
            felt_note: "",
            valid_from: t0 + 600.0,
            entities_json: "[]",
            trigger_cues: "",
        })
        .unwrap();
    assert!(db.update_memory_surprise_retention(&SurpriseRetentionUpdate {
        memory_id: legacy_id,
        surprise_score: 0.05,
        salience_boost: 0.0,
        retention_factor: 0.5,
        high_surprise_threshold: 0.65,
        inflection_emotion_floor: 0.70,
    }));
    // Prime low-surprise baseline in scope so next identical vector triggers habituated merge.
    for step in 0..3 {
        let _ = update_surprise_momentum(
            &db,
            &SurpriseObservation {
                scope: "legacy_merge_scope",
                embedding: Some(&v_routine),
                emotion_peak: 0.05,
                valence: 0.0,
                state_shift: 0.0,
                now: Some(t0 + 605.0 + (step as f64) * 2.0),
            },
        )
        .unwrap();
    }
    let merged = mem
        .remember_with_surprise(
            &RememberRequest {
                content: "Routine laundry groceries repeat",
                kind: "user_statement",
                source_event_id: Some(e_new),
                at: Some(t0 + 620.0),
                emotion_peak: Some(0.05),
                ..Default::default()
            },
            &SurpriseObservation {
                scope: "legacy_merge_scope",
                embedding: Some(&v_routine),
                emotion_peak: 0.05,
                valence: 0.0,
                state_shift: 0.0,
                now: Some(t0 + 620.0),
            },
        )
        .unwrap();
    assert_eq!(
        merged.action,
        SurpriseEncodingAction::HabituatedMerged {
            existing_id: legacy_id
        }
    );
    let src_ids_json = db.get_memory_metrics(legacy_id).unwrap().source_event_ids_json;
    assert!(src_ids_json.contains(&e_old.to_string()));
    assert!(src_ids_json.contains(&e_new.to_string()));
}

#[test]
fn regression_r3_b2_unicode_japanese_targets_isolated_in_surprise_state() {
    use wife_mind::domain::lived_attitudes::normalize_scope_key;

    let db = Arc::new(Database::open(":memory:").unwrap());
    let t0 = 1_788_000_000.0;

    // Construct two distinct Japanese katakana UTF-8 strings from raw UTF-8 bytes (pure ASCII source).
    let ja_target_a = String::from_utf8(vec![
        0xE3, 0x82, 0xB3, 0xE3, 0x83, 0xBC, 0xE3, 0x83, 0x92, 0xE3, 0x83, 0xBC,
    ])
    .unwrap();
    let ja_target_b = String::from_utf8(vec![
        0xE3, 0x83, 0xA9, 0xE3, 0x83, 0xBC, 0xE3, 0x83, 0xA1, 0xE3, 0x83, 0xB3,
    ])
    .unwrap();
    assert_ne!(ja_target_a, ja_target_b);

    // Keys must be distinct for different non-ASCII strings and identical for whitespace-padded repeats.
    let key_a = normalize_scope_key(&format!("attitude_{ja_target_a}"));
    let key_a_pad = normalize_scope_key(&format!("  attitude_{ja_target_a}  "));
    let key_b = normalize_scope_key(&format!("attitude_{ja_target_b}"));
    assert_eq!(key_a, key_a_pad);
    assert_ne!(key_a, key_b);

    // Long ASCII keys sharing >48-char prefix must also stay collision-free,
    // and 31-char underscore-boundary inputs must be strictly idempotent with zero double underscores.
    let long_a = normalize_scope_key(
        "attitude_very_long_shared_prefix_for_companion_scope_isolation_alpha",
    );
    let long_b = normalize_scope_key(
        "attitude_very_long_shared_prefix_for_companion_scope_isolation_beta",
    );
    assert_ne!(long_a, long_b);
    for boundary_case in [
        "attitude_late_night::abcdefghij_extra",
        "attitude_very_long_shared_pref_x_and_more_chars_past_48",
        "_______________________________extra_long_underscores",
        long_a.as_str(),
        key_a.as_str(),
        key_b.as_str(),
    ] {
        let k1 = normalize_scope_key(boundary_case);
        let k2 = normalize_scope_key(&k1);
        assert_eq!(k1, k2, "normalize_scope_key must be idempotent for {boundary_case}");
        assert!(!k1.contains("__"), "normalized key must not contain '__': {k1}");
        assert!(k1.len() <= 48, "normalized key must stay <= 48 chars: {k1}");
    }

    // Record repeated exposures to Japanese target A in "late_night" scope, then first exposure to target B.
    let v_a = unit_axis(8, 0);
    let v_b = unit_axis(8, 1);
    let mut last_a = None;
    for step in 0..4 {
        let upd = record_scoped_exposure(
            &db,
            &ScopedExposureInput {
                exposure: ExposureInput {
                    target: &ja_target_a,
                    arousal_intensity: 0.25,
                    valence_bias: 0.2,
                    dominant_emotion: "calm",
                    attitude_summary: "Familiar night beverage",
                    source_event_id: None,
                    embedding: Some(&v_a),
                    now: Some(t0 + (step as f64) * 30.0),
                },
                scope: "late_night",
                state_shift: 0.0,
            },
        )
        .unwrap();
        last_a = Some(upd);
    }
    let first_b = record_scoped_exposure(
        &db,
        &ScopedExposureInput {
            exposure: ExposureInput {
                target: &ja_target_b,
                arousal_intensity: 0.85,
                valence_bias: 0.6,
                dominant_emotion: "happy",
                attitude_summary: "Unexpected midnight noodle craving",
                source_event_id: None,
                embedding: Some(&v_b),
                now: Some(t0 + 150.0),
            },
            scope: "late_night",
            state_shift: 0.5,
        },
    )
    .unwrap();

    let final_a = last_a.unwrap();
    assert_ne!(final_a.surprise.scope_key, first_b.surprise.scope_key);
    assert_eq!(final_a.surprise.sample_count, 4);
    assert_eq!(first_b.surprise.sample_count, 1);
    assert!(final_a.surprise.vector_novelty < 0.01);
    assert!(first_b.surprise.vector_novelty > 0.99);
    assert!(final_a.surprise.surprise_momentum < first_b.surprise.surprise_momentum);
}

#[test]
fn sealed_write_boundary_and_one_way_input_pipeline_end_to_end() {
    use std::collections::HashMap;
    use wife_i18n::{Lang, LocaleContext};
    use wife_mind::cognition::brain::{production_max_tokens, SamplingParams, TurnRequest};
    use wife_mind::cognition::input_assembler::{InputAssembleRequest, InputAssembler};
    use wife_mind::cognition::listening::{
        build_scene, extract_online_turn_signals, ListenSceneInput, SyncToolIntent,
    };
    use wife_mind::cognition::snapshot::{CharacterCardV6View, CurrentTurnInput};
    use wife_mind::core_types::capability::RuntimeHardwareState;
    use wife_mind::core_types::policy::PolicyAuthority;
    use wife_mind::core_types::protocol::BeatMode;
    use wife_mind::core_types::provenance::{
        AddonInteraction, DeliveredReplyInput, DeliveredSelfReply, DesktopOwnerChannel,
        TrustLevel, VerifiedOwnerUtterance,
    };
    use wife_mind::core_types::slots::{
        AddonStateEntry, SensePayload, SenseSlotId, SenseSlotStore, SlotValue,
    };
    use wife_mind::domain::context_epoch::{ContextEpochState, ContextTier};

    let db = Arc::new(Database::open(":memory:").unwrap());
    let now = 1_789_000_000.0;

    // 1. Sealed VerifiedOwnerUtterance + DeliveredSelfReply write cleanly to owner ledger.
    let owner_u = VerifiedOwnerUtterance::from_desktop(
        DesktopOwnerChannel::Voice,
        "desk-main",
        "please calculate 200 times 0.8",
        now,
    )
    .unwrap()
    .with_msg_id("msg-sealed-1");
    let (eid, inserted) = db.record_owner_utterance(&owner_u).unwrap();
    assert!(inserted && eid > 0);
    assert!(db.verified_owner_event(eid).is_some());

    let reply = DeliveredSelfReply::new(DeliveredReplyInput {
        turn_id: 42,
        channel: "desktop".into(),
        session: "desk-main".into(),
        delivered_text: "That is 160!".into(),
        at: now + 2.0,
        played_status: "full".into(),
        follow_beat: false,
        meta: Default::default(),
    })
    .unwrap();
    let self_eid = db.record_delivered_reply(&reply).unwrap();
    assert!(self_eid > eid);

    // Third-party addon interaction cannot escalate trust and is type-incompatible with record_owner_utterance.
    let addon = AddonInteraction::new(
        "touhou-little-maid",
        "world-1",
        "nightfall",
        TrustLevel::OwnerDirect,
        now + 3.0,
    )
    .unwrap();
    assert_eq!(addon.trust(), TrustLevel::UntrustedExternal);

    // 2. Single-source PolicyAuthority -> CapabilitySet -> SenseSlotStore -> SenseAssembler -> InputAssembler -> TurnRequest.
    let authority = PolicyAuthority::default();
    let effective = authority.snapshot();
    assert_eq!(effective.to_sensory_gates_json()["addons_acting_allowed"], true);
    let caps = effective.to_capability_set(&RuntimeHardwareState::default());

    let mut store = SenseSlotStore::from_capabilities(&caps);
    store
        .set_payload(
            SenseSlotId::TimeAnchor,
            SensePayload::Value(SlotValue::TimeAnchor {
                anchor: "2026-12-30 21:00".into(),
            }),
            now,
        )
        .unwrap();
    store
        .set_payload(
            SenseSlotId::HerActivity,
            SensePayload::Value(SlotValue::HerActivity {
                summary: "checked weather forecast".into(),
            }),
            now,
        )
        .unwrap();
    store
        .set_payload(
            SenseSlotId::Calculation,
            SensePayload::Value(SlotValue::Calculation {
                result: "200*0.8 = 160".into(),
            }),
            now,
        )
        .unwrap();
    store
        .upsert_addon_state(
            AddonStateEntry {
                addon_id: addon.addon_id().into(),
                summary: addon.text().into(),
                abilities: vec!["follow".into()],
                updated_at: now,
                ttl_secs: Some(120.0),
                trust: addon.trust(),
            },
            now,
        )
        .unwrap();

    let ctx = LocaleContext::new(Lang::Zh);
    let her = ctx.her();

    // Online Listen scene consumes SenseSlotStore + VerifiedOwnerUtterance directly (zero TurnContext).
    let scene = build_scene(&ListenSceneInput {
        utterance: &owner_u,
        event_id: Some(eid),
        slots: &store,
        her: &her,
        now_label: "2026-12-30 21:00",
        now: now + 1.0,
        timeline: &[],
        memories: &[],
        preferences: &[],
        open_threads: &[],
        unsure: false,
    });
    assert_eq!(scene["his_utterance"], owner_u.text());
    assert!(scene["senses"].as_array().unwrap().len() >= 4);

    let signals = extract_online_turn_signals(&serde_json::json!({
        "intent": "calculate",
        "note_kind": "none",
        "action_need": "none",
        "feeling_impact": "praise"
    }));
    assert!(!signals.stop_requested);
    assert_eq!(signals.sync_tool_intent, Some(SyncToolIntent::Calculate));
    assert_eq!(signals.immediate_emotion.as_deref(), Some("praise"));

    // Sealed AssembledBrainInput flows into TurnRequest (zero raw messages bypass).
    let epoch = ContextEpochState::new(ContextTier::Daily131K, "2026-12-30".into());
    let card = CharacterCardV6View {
        name: "Hana".into(),
        ..Default::default()
    };
    let revs = HashMap::new();
    let turn = CurrentTurnInput {
        user_text: owner_u.text(),
        recalled_memories: &[],
        beat_mode: BeatMode::Single,
        now: now + 1.0,
    };
    let assembled = InputAssembler::assemble(&InputAssembleRequest {
        her: &her,
        his_lang: Lang::Zh,
        caps: &caps,
        slots: &store,
        epoch: &epoch,
        card: &card,
        user_understanding: &[],
        requirements_her_text: &[],
        relationship_stage: 2,
        lived_attitudes: &[],
        self_narrative: &[],
        turn: &turn,
        last_sense_revisions: &revs,
        foreground_allowlist: None,
    });
    assert!(assembled.current_user_content().contains("200*0.8 = 160"));
    assert!(assembled.current_user_content().contains("checked weather forecast"));
    assert!(assembled.current_user_content().contains("nightfall"));

    let turn_req = TurnRequest {
        input: assembled,
        max_tokens: production_max_tokens("speech_ja"),
        think: false,
        think_budget: None,
        sampling: SamplingParams::default(),
        adapter: String::new(),
        control_vectors: Vec::new(),
        task_id: "speech_ja".into(),
        images: Vec::new(),
        epoch_checkpoint_id: Some(epoch.epoch_id),
        assistant_prefill: None,
    };
    assert_eq!(turn_req.messages().len(), 2);
}
