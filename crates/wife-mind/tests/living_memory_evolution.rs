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

    // 1. Same-epoch explicit invalidation must clear BOTH RAM cache and persisted DB row.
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
    assert!(db.load_hot_index().is_none());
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

    // 2. Deleting a memory immediately invalidates both RAM cache and persisted DB hot index.
    mem.rebuild_hot_index(11, Some(t0 + 40.0)).unwrap();
    assert!(mem.delete(m2));
    assert!(db.load_hot_index().is_none());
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

    // 3. Superseding a memory immediately invalidates the hot index.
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
    assert!(db.load_hot_index().is_none());
    assert!(!speculative_hot_recall(
        &mem,
        &SpeculativeHotRecallRequest {
            character_epoch: 11,
            query_text: "rain",
            ..Default::default()
        }
    )
    .epoch_matched);

    // 4. Marking the source event misheard immediately invalidates the hot index,
    //    and rebuilding afterwards excludes the misheard memory from episodes and anchors.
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
        memory_ids: &[m1_new, m3],
        feedback_gain: 1.0,
        now: Some(t0 + 70.0),
    });
    mem.rebuild_hot_index(11, Some(t0 + 75.0)).unwrap();
    db.with_conn(|c| {
        c.execute(
            "UPDATE events SET meta = json_set(meta, '$.misheard', 1) WHERE id = ?1",
            [e1],
        )
        .unwrap();
    });
    assert!(db.load_hot_index().is_none());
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
    assert!(!rebuilt.salient_episodes.iter().any(|e| e.id == m1_new));
    assert!(!rebuilt.emotional_anchors.iter().any(|a| a.memory_id == m1_new));
    for anc in &rebuilt.emotional_anchors {
        assert!(!anc.neighbors.iter().any(|n| n.memory_id == m1_new));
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

    // Cold handle reading the persisted snapshot must hydrate vectors and produce identical ranking.
    let cold_mem = Memory::new(Arc::clone(&db), None, true);
    let cold_res = speculative_hot_recall(&cold_mem, &req);
    assert!(cold_res.epoch_matched && !cold_res.cache_hit);
    assert_eq!(cold_res.episodes[0].id, warm_res.episodes[0].id);
    assert_eq!(cold_res.anchors[0].memory_id, warm_res.anchors[0].memory_id);
    assert_eq!(cold_res.attitudes[0].id, warm_res.attitudes[0].id);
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
    let (prot_surprise_before, prot_ret_before): (f64, f64) = db.with_conn(|c| {
        c.query_row(
            "SELECT surprise_score, retention_factor FROM memories WHERE id=?1",
            [prot_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap()
    });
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
    let (prot_surprise_after, prot_ret_after): (f64, f64) = db.with_conn(|c| {
        c.query_row(
            "SELECT surprise_score, retention_factor FROM memories WHERE id=?1",
            [prot_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap()
    });
    assert!(prot_surprise_after >= prot_surprise_before - 1e-9);
    assert!(prot_ret_after >= prot_ret_before - 1e-9);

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
    let (src_ids_raw, ent_raw, cues_raw): (String, String, String) = db.with_conn(|c| {
        c.query_row(
            "SELECT source_event_ids, entities, trigger_cues FROM memories WHERE id=?1",
            [routine_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .unwrap()
    });
    assert!(src_ids_raw.contains(&e_r1.to_string()) && src_ids_raw.contains(&e_r2.to_string()));
    assert!(ent_raw.contains("detergent"));
    assert!(cues_raw.contains("laundry_day"));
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

    // Verify single-transaction atomicity of kv["memory_strength"] + memories + memory_associations:
    // aborting the memory_associations write must roll back memory_strength and recall_count together.
    let strength_before = db.get_kv("memory_strength");
    let count_before: i64 = db.with_conn(|c| {
        c.query_row("SELECT recall_count FROM memories WHERE id=?1", [m_a], |r| r.get(0)).unwrap()
    });
    db.with_conn(|c| {
        c.execute_batch(
            "CREATE TRIGGER abort_assoc_write BEFORE UPDATE ON memory_associations \
             BEGIN SELECT RAISE(ABORT, 'simulated failure'); END;",
        )
        .unwrap();
    });
    let failed_out = mem.reconsolidate_recalled(&ReconsolidationRequest {
        memory_ids: &[m_a, m_b],
        feedback_gain: 1.0,
        now: Some(t0 + 120.0),
    });
    assert_eq!(failed_out.memories_boosted, 0);
    assert_eq!(db.get_kv("memory_strength"), strength_before);
    let count_after: i64 = db.with_conn(|c| {
        c.query_row("SELECT recall_count FROM memories WHERE id=?1", [m_a], |r| r.get(0)).unwrap()
    });
    assert_eq!(count_after, count_before);
    db.with_conn(|c| {
        c.execute_batch("DROP TRIGGER abort_assoc_write;").unwrap();
    });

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
                let _ = mem_c.load_persisted_hot_index(31);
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
    db.with_conn(|c| {
        c.execute(
            "UPDATE memories SET updated_at=?1 WHERE id=?2",
            rusqlite::params![expired_web_ts, m_web],
        )
        .unwrap();
    });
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
    let legacy_id: i64 = db.with_conn(|c| {
        let blob: Vec<u8> = v_routine.iter().flat_map(|f| f.to_le_bytes()).collect();
        c.execute(
            "INSERT INTO memories(kind, content, created_at, updated_at, source_event_id, source_event_ids, embedding, emotion_peak, surprise_score, retention_factor) \
             VALUES('user_statement', 'Legacy laundry chore', ?1, ?1, ?2, '[]', ?3, 0.05, 0.05, 0.5)",
            rusqlite::params![t0 + 600.0, e_old, blob],
        )
        .unwrap();
        c.last_insert_rowid()
    });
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
    let src_ids_json: String = db.with_conn(|c| {
        c.query_row(
            "SELECT source_event_ids FROM memories WHERE id=?1",
            [legacy_id],
            |r| r.get(0),
        )
        .unwrap()
    });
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
