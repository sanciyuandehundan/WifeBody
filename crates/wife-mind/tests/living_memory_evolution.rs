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
use wife_mind::storage::db::{Database, NewUserUnderstanding};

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
             CREATE TABLE lived_attitudes(
                id INTEGER PRIMARY KEY, target TEXT NOT NULL, target_key TEXT NOT NULL UNIQUE,
                exposure_count INTEGER NOT NULL DEFAULT 1, arousal_intensity REAL NOT NULL,
                valence_bias REAL NOT NULL DEFAULT 0.0, dominant_emotion TEXT NOT NULL DEFAULT '',
                attitude_summary TEXT NOT NULL, source_event_ids TEXT NOT NULL DEFAULT '[]',
                embedding BLOB, created_at REAL NOT NULL, updated_at REAL NOT NULL);
             INSERT INTO memories(id, kind, content, created_at, updated_at, emotion_peak)
                VALUES(1, 'user_statement', 'legacy rainy evening memory', 1000.0, 1000.0, 0.5);
             INSERT INTO lived_attitudes(id, target, target_key, exposure_count, arousal_intensity, attitude_summary, created_at, updated_at)
                VALUES(1, 'coffee', 'coffee', 2, 0.6, 'warm morning habit', 1000.0, 1000.0);",
        )
        .unwrap();
    }

    // Open twice to guarantee migrations are completely idempotent.
    let db1 = Arc::new(Database::open(&db_path).unwrap());
    drop(db1);
    let db = Arc::new(Database::open(&db_path).unwrap());

    let (salience, recalls, surprise, retention): (f64, i64, f64, f64) = db.with_conn(|c| {
        c.query_row(
            "SELECT salience_boost, recall_count, surprise_score, retention_factor FROM memories WHERE id=1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        )
        .unwrap()
    });
    assert!((salience - 0.0).abs() < 1e-9);
    assert_eq!(recalls, 0);
    assert!((surprise - 0.0).abs() < 1e-9);
    assert!((retention - 1.0).abs() < 1e-9);

    let (scope, smom): (String, f64) = db.with_conn(|c| {
        c.query_row(
            "SELECT scope, surprise_momentum FROM lived_attitudes WHERE id=1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap()
    });
    assert_eq!(scope, "daily");
    assert!((smom - 0.0).abs() < 1e-9);

    // Verify new tables exist and accept writes immediately after migration.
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
    assert_eq!(snap.salient_episodes.len(), 1);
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
    db.with_conn(|c| {
        c.execute(
            "UPDATE memories SET updated_at=?1, retention_factor=0.5, surprise_score=0.05 WHERE id=?2",
            rusqlite::params![t0 - 172_800.0, normal_id],
        )
        .unwrap();
        c.execute(
            "UPDATE memories SET updated_at=?1 WHERE id=?2",
            rusqlite::params![t0 - 172_800.0, protected_id],
        )
        .unwrap();
    });

    let _maint = apply_deterministic_maintenance(&db, t0 + 300.0);
    let (prot_peak, norm_peak): (f64, f64) = db.with_conn(|c| {
        let p: f64 = c
            .query_row("SELECT emotion_peak FROM memories WHERE id=?", [protected_id], |r| r.get(0))
            .unwrap();
        let n: f64 = c
            .query_row("SELECT emotion_peak FROM memories WHERE id=?", [normal_id], |r| r.get(0))
            .unwrap();
        (p, n)
    });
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
    db.execute(
        "INSERT INTO threads(subject, summary, status, weight, follow_up_at, due_at, created_at, updated_at, source_event_id, owner, wake) \
         VALUES(?1, ?2, 'open', 0.9, ?3, ?3, ?4, ?4, ?5, 'shared', '')",
        &[&"violin_concert", &"Violin concert date next Friday", &due_at, &t0, &e1],
    )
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

    // Run deterministic idle sleep-time compute channel for character epoch 7.
    let sleep_report = run_idle_sleep_compute(&mem, 7, t0 + 10.0).unwrap();
    assert_eq!(sleep_report.hot_index.character_epoch, 7);
    assert!(!sleep_report.hot_index.active_threads.is_empty());
    assert!(!sleep_report.hot_index.salient_episodes.is_empty());
    assert!(!sleep_report.hot_index.emotional_anchors.is_empty());
    assert!(!sleep_report.hot_index.core_attitudes.is_empty());
    assert!(!sleep_report.hot_index.core_profiles.is_empty());
    assert!(db.load_hot_index().is_some());

    // Record DB counters before speculative_hot_recall to prove zero side effects.
    let recalls_before: i64 = db.with_conn(|c| {
        c.query_row("SELECT SUM(recall_count) FROM memories", [], |r| r.get(0)).unwrap()
    });
    let assoc_count_before: i64 = db.with_conn(|c| {
        c.query_row("SELECT COUNT(*) FROM memory_associations", [], |r| r.get(0)).unwrap()
    });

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
    let recalls_after: i64 = db.with_conn(|c| {
        c.query_row("SELECT SUM(recall_count) FROM memories", [], |r| r.get(0)).unwrap()
    });
    let assoc_count_after: i64 = db.with_conn(|c| {
        c.query_row("SELECT COUNT(*) FROM memory_associations", [], |r| r.get(0)).unwrap()
    });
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

    // Cold reload from persisted DB on a fresh Memory handle sharing the DB works only on matching epoch.
    let cold_mem = Memory::new(Arc::clone(&db), None, true);
    let cold_hit = speculative_hot_recall(
        &cold_mem,
        &SpeculativeHotRecallRequest {
            character_epoch: 7,
            query_text: "violin concert",
            ..Default::default()
        },
    );
    assert!(cold_hit.epoch_matched);
    assert!(!cold_hit.cache_hit);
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
