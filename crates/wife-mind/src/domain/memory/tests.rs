use std::collections::HashSet;

use parking_lot::Mutex;
use serde_json::{json, Value};

use crate::core_types::spec::MindSpec;

use super::*;

struct FakeSceneEmbedder;

impl EmbedClient for FakeSceneEmbedder {
    fn model_name(&self) -> &str {
        "fake"
    }

    fn thresholds(&self) -> (f64, f64, f64) {
        (0.30, 0.35, 0.42)
    }

    fn embed(&self, texts: &[String], _is_query: bool) -> anyhow::Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|t| {
                let rain = if t.contains("rain") || t.contains("raining") {
                    1.0
                } else {
                    0.0
                };
                let code = if t.contains("requirements") || t.contains("coding") {
                    1.0
                } else {
                    0.0
                };
                let norm = ((rain * rain + code * code) as f32).sqrt().max(1.0);
                vec![rain / norm, code / norm]
            })
            .collect())
    }
}

fn axis768(idx: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; MEDIA_DIM];
    v[idx] = 1.0;
    v
}

fn near768(idx: usize, cosine: f32, rem: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; MEDIA_DIM];
    v[idx] = cosine;
    v[rem] = (1.0 - cosine * cosine).max(0.0).sqrt();
    v
}

fn make_bmp(w: u32, h: u32, r: u8, g: u8, b: u8) -> Vec<u8> {
    let row_bytes = w * 3;
    let pad = (4 - (row_bytes % 4)) % 4;
    let stride = row_bytes + pad;
    let pixel_bytes = stride * h;
    let file_size = 54 + pixel_bytes;
    let mut out = Vec::with_capacity(file_size as usize);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(h as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&pixel_bytes.to_le_bytes());
    out.extend_from_slice(&[0u8; 16]);
    for _ in 0..h {
        for _ in 0..w {
            out.extend_from_slice(&[b, g, r]);
        }
        out.extend(std::iter::repeat(0u8).take(pad as usize));
    }
    out
}

fn make_wav(sample_val: i16, seconds: f64) -> Vec<u8> {
    let sr = 16000u32;
    let count = ((sr as f64) * seconds).round() as usize;
    let data_len = (count * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for _ in 0..count {
        out.extend_from_slice(&sample_val.to_le_bytes());
    }
    out
}

struct FakeGemmaMultimodal {
    docs: HashMap<String, Vec<f32>>,
    queries: HashMap<String, Vec<f32>>,
    image_calls: Mutex<usize>,
    audio_calls: Mutex<usize>,
}

impl EmbedClient for FakeGemmaMultimodal {
    fn model_name(&self) -> &str {
        "embeddinggemma-2-bf16"
    }

    fn thresholds(&self) -> (f64, f64, f64) {
        gemma_thresholds()
    }

    fn supports_multimodal(&self) -> bool {
        true
    }

    fn supports_audio_embedding(&self) -> bool {
        true
    }

    fn embed(&self, texts: &[String], is_query: bool) -> anyhow::Result<Vec<Vec<f32>>> {
        let table = if is_query { &self.queries } else { &self.docs };
        Ok(texts
            .iter()
            .map(|t| {
                table
                    .get(t)
                    .cloned()
                    .unwrap_or_else(|| axis768(if is_query { 8 } else { 7 }))
            })
            .collect())
    }

    fn embed_image(&self, _image_bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
        *self.image_calls.lock() += 1;
        Ok(axis768(0))
    }

    fn embed_audio(&self, _audio_bytes: &[u8], _fmt: &str) -> anyhow::Result<Vec<f32>> {
        *self.audio_calls.lock() += 1;
        Ok(axis768(1))
    }
}

#[test]
fn test_sha256_nist_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn test_proust_scene_embedding_mood_boost_reinforce_and_felt_note() {
    let db = Arc::new(Database::open(":memory:").unwrap());
    let now = 1_770_000_000.0;
    let eid = db
        .add_event(
            "user",
            "up late again",
            "user",
            Some(now - 60.0),
            serde_json::Map::new(),
        )
        .unwrap();

    let mut mem = Memory::new(Arc::clone(&db), Some(Arc::new(FakeSceneEmbedder)), true);
    let id1 = mem
        .remember_rich(&RememberRequest {
            content: "stayed up past 2am fixing requirements until he relaxed",
            kind: "experience",
            source_event_id: Some(eid),
            at: Some(now - 60.0),
            emotion_peak: Some(0.65),
            extra: MemoryExtra {
                scene_context: "late night rain and soft sigh",
                emotion_name: "worried",
                felt_note: "worried he would push himself too hard",
            },
            ..Default::default()
        })
        .unwrap();
    let id2 = mem
        .remember_rich(&RememberRequest {
            content: "fixed requirements and went to sleep early",
            kind: "experience",
            at: Some(now - 60.0),
            emotion_peak: Some(0.65),
            extra: MemoryExtra {
                scene_context: "late night rain and soft sigh",
                emotion_name: "happy",
                felt_note: "",
            },
            ..Default::default()
        })
        .unwrap();

    // Real runtime uses ASCII FeelingId keys in emotions map.
    mem.emotion_values = Arc::new(|| {
        let mut m = HashMap::new();
        m.insert("worried".to_string(), 0.60);
        m
    });
    let got = mem.recall_text(&["raining outside again"], 4, Some(now));
    assert_eq!(got.len(), 2);
    assert_eq!(got[0]["id"].as_i64(), Some(id1));
    assert_eq!(got[0]["emotion_name"].as_str(), Some("worried"));
    assert_eq!(got[0]["felt_note"].as_str(), Some("worried he would push himself too hard"));
    assert_eq!(got[0]["scene_context"].as_str(), Some("late night rain and soft sigh"));
    assert!((got[0]["emotion_peak"].as_f64().unwrap() - 0.65).abs() < 1e-6);
    assert!(got[0]["score"].as_f64().unwrap() > got[1]["score"].as_f64().unwrap());

    mem.reinforce_recalled(&[id1, id1, id2]);
    let s1 = db.get_kv("memory_strength").unwrap();
    assert!((s1[id1.to_string()].as_f64().unwrap() - 1.25).abs() < 1e-6);
    for _ in 0..20 {
        mem.reinforce_recalled(&[id1]);
    }
    let s2 = db.get_kv("memory_strength").unwrap();
    assert!((s2[id1.to_string()].as_f64().unwrap() - 4.0).abs() < 1e-6);

    assert!(!mem.update_felt_note(eid, "worried", "weaker note", 0.1));
    assert!(mem.update_felt_note(eid, "worried", "really afraid he will burn out", 0.95));
    let after = mem.recall_text(&["raining outside again"], 4, Some(now));
    let row1 = after.iter().find(|v| v["id"].as_i64() == Some(id1)).unwrap();
    assert_eq!(row1["emotion_name"].as_str(), Some("worried"));
    assert_eq!(row1["felt_note"].as_str(), Some("really afraid he will burn out"));
}

#[test]
fn test_multimodal_remember_dedup_delete_and_cross_modal_recall() {
    let dir = std::env::temp_dir().join(format!(
        "wife_mind_mm_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("hana.sqlite");
    let db = Arc::new(Database::open(db_path.to_str().unwrap()).unwrap());

    let fx: &'static serde_json::Value = memory_fx();
    let mut docs = HashMap::new();
    docs.insert(fx["mm_doc_beach"].as_str().unwrap().to_string(), near768(0, 0.76, 5));
    docs.insert(fx["mm_doc_unrelated"].as_str().unwrap().to_string(), near768(0, 0.62, 5));
    let mut queries = HashMap::new();
    queries.insert(fx["mm_query_sunset"].as_str().unwrap().to_string(), near768(0, 0.72, 10));
    queries.insert(fx["mm_query_rain"].as_str().unwrap().to_string(), near768(1, 0.71, 11));

    let fake = Arc::new(FakeGemmaMultimodal {
        docs,
        queries,
        image_calls: Mutex::new(0),
        audio_calls: Mutex::new(0),
    });
    let mem = Memory::new(
        Arc::clone(&db),
        Some(Arc::clone(&fake) as Arc<dyn EmbedClient>),
        true,
    );

    let red_bmp = make_bmp(8, 6, 220, 40, 40);
    let mm_img1 = fx["mm_img1"].as_str().unwrap();
    let img1 = mem
        .remember_image(mm_img1, &red_bmp, MemoryExtra::default())
        .unwrap()
        .unwrap();
    // Same image with a different caption reuses the computed image vector without calling embed_image again.
    let img2 = mem
        .remember_image(fx["mm_img2"].as_str().unwrap(), &red_bmp, MemoryExtra::default())
        .unwrap()
        .unwrap();
    assert_ne!(img1, img2);
    assert_eq!(
        mem.remember_image(mm_img1, &red_bmp, MemoryExtra::default())
            .unwrap(),
        Some(img1)
    );
    assert_eq!(*fake.image_calls.lock(), 1);

    let clip = make_wav(100, 0.25);
    let aud1 = mem
        .remember_audio(fx["mm_aud1"].as_str().unwrap(), &clip, "wav", MemoryExtra::default())
        .unwrap()
        .unwrap();
    assert_eq!(*fake.audio_calls.lock(), 1);
    // Recordings exceeding 15 seconds must be rejected.
    assert!(mem
        .remember_audio(fx["mm_aud_long"].as_str().unwrap(), &make_wav(50, 16.0), "wav", MemoryExtra::default())
        .is_err());

    let (mtype, loaded_bytes, meta) = mem.load_media(img1).unwrap();
    assert_eq!(mtype, "image");
    assert_eq!(loaded_bytes, red_bmp);
    assert_eq!(meta["width"].as_u64(), Some(8));
    assert_eq!(meta["height"].as_u64(), Some(6));

    let txt_id = mem
        .remember(fx["mm_doc_beach"].as_str().unwrap(), "user_statement", None, None, None)
        .unwrap();
    mem.remember(fx["mm_doc_unrelated"].as_str().unwrap(), "user_statement", None, None, None);

    // 1. Text query recalls image and audio memories cross-modally.
    let got_img = mem.recall(&RecallRequest {
        channels: MemoryQueryChannels {
            primary: fx["mm_query_sunset"].as_str().unwrap(),
            ..Default::default()
        },
        k: 6,
        own: 2,
        web: 2,
        ..Default::default()
    });
    let got_img_ids: HashSet<i64> = got_img
        .iter()
        .filter_map(|v| v["id"].as_i64())
        .collect();
    assert!(got_img_ids.contains(&img1) && got_img_ids.contains(&img2));

    let got_aud = mem.recall(&RecallRequest {
        channels: MemoryQueryChannels {
            primary: fx["mm_query_rain"].as_str().unwrap(),
            ..Default::default()
        },
        k: 6,
        own: 2,
        web: 2,
        ..Default::default()
    });
    assert_eq!(got_aud.len(), 1);
    assert_eq!(got_aud[0]["id"].as_i64(), Some(aud1));
    assert_eq!(got_aud[0]["media_type"].as_str(), Some("audio"));

    // 2. Sensory frame vector recalls text memories cross-modally (MEDIA_TO_TEXT > 0.70) and image memories same-modally (MEDIA_TO_MEDIA > 0.91).
    let qv = [axis768(0)];
    let by_vec = mem.recall(&RecallRequest {
        query_vectors: &qv,
        k: 6,
        own: 2,
        web: 2,
        ..Default::default()
    });
    assert!(by_vec.len() <= MindSpec::global().recall.sensory_at_most);
    let by_vec_ids: HashSet<i64> = by_vec.iter().filter_map(|v| v["id"].as_i64()).collect();
    assert!(
        by_vec_ids.contains(&img1)
            || by_vec_ids.contains(&img2)
            || by_vec_ids.contains(&txt_id)
    );

    // 3. Ref-counted safe deletion: shared file stays after deleting img1 and is removed after deleting img2.
    assert!(mem.delete(img1));
    assert!(mem.load_media(img2).is_some());
    assert!(mem.delete(img2));
    assert!(mem.load_media(img2).is_none());

    drop(mem);
    drop(db);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn recall_rows_track_commits_windows_events_and_rollback() -> anyhow::Result<()> {
    let work = wife_core::TestWorkspace::new("recall_revisions");
    let db = Arc::new(Database::open(work.path().join("memory.sqlite"))?);
    let mem = Memory::new(db.clone(), None, true);
    db.with_conn(|c| c.execute_batch(
        "INSERT INTO events(id,at,kind) VALUES(7,1,'user');
         INSERT INTO memories(id,kind,content,created_at,updated_at,source_event_id,valid_from,valid_until,embedding)
         VALUES(1,'user_statement','1',1,1,7,10,20,X'0000803F00000000');
         INSERT INTO memories(id,kind,content,created_at,updated_at) VALUES(2,'felt','2',1,1);"
    ))?;
    assert!(mem.eligible_rows(9., false)?.is_empty());
    let first = mem.eligible_rows(10., false)?;
    assert_eq!(first[0].embedding_vec().as_deref(), Some(&[1.0f32, 0.0][..]));
    db.set_kv("probe", &json!(1));
    assert!(Arc::ptr_eq(&first, &mem.eligible_rows(11., false)?));
    db.with_conn(|c| c.execute_batch(
        "BEGIN;
         UPDATE memories SET embedding=X'000000000000803F', content='3' WHERE id=1;"
    ))?;
    assert_eq!(mem.eligible_rows(11., false)?[0].content, "3");
    db.with_conn(|c| c.execute_batch("ROLLBACK"))?;
    assert!(Arc::ptr_eq(&first, &mem.eligible_rows(11., false)?));
    db.with_conn(|c| c.execute_batch("UPDATE memories SET embedding=X'000000000000803F' WHERE id=1;"))?;
    let edited = mem.eligible_rows(11., false)?;
    assert_eq!(first[0].updated_at, edited[0].updated_at);
    assert_eq!(edited[0].embedding_vec().as_deref(), Some(&[0.0f32, 1.0][..]));
    db.with_conn(|c| c.execute_batch("UPDATE events SET meta=json_object('misheard',1) WHERE id=7"))?;
    assert!(mem.eligible_rows(11., false)?.is_empty());
    db.with_conn(|c| c.execute_batch("UPDATE events SET meta='{}' WHERE id=7"))?;
    assert_eq!(mem.eligible_rows(11., false)?.len(), 1);
    assert!(mem.eligible_rows(20., false)?.is_empty());
    let felt_after = MindSpec::global().memory_decay.felt_after_secs;
    assert!(mem.eligible_rows(1. + felt_after, true)?.is_empty());
    assert_eq!(mem.eligible_rows(2. + felt_after, true)?[0].id, 2);
    let copy = mem.clone_for_db(Arc::new(db.copy_in_memory()?));
    assert_eq!(mem.eligible_rows(11., false)?[0].content, "1");
    let other = rusqlite::Connection::open(&db.path)?;
    other.execute("UPDATE memories SET content='4' WHERE id=1", [])?;
    assert_eq!(mem.eligible_rows(11., false)?[0].content, "4");
    assert_eq!(copy.eligible_rows(11., false)?[0].content, "1");
    db.with_conn(|c| c.execute_batch(
        "DELETE FROM memories;
         INSERT INTO memories(id,kind,content,created_at,updated_at) VALUES(1,'user_statement','5',1,1);"
    ))?;
    assert_eq!(mem.eligible_rows(11., false)?[0].content, "5");
    assert!(mem.eligible_rows(11., false)?[0].embedding_blob.is_none());
    Ok(())
}

fn memory_fx() -> &'static serde_json::Value {
    static FX: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    FX.get_or_init(|| {
        serde_json::from_str(include_str!("../../../tests/fixtures/memory.json")).unwrap()
    })
}

struct MockMigraineEmbedder;

impl EmbedClient for MockMigraineEmbedder {
    fn model_name(&self) -> &str {
        "mock-hippocampal"
    }

    fn thresholds(&self) -> (f64, f64, f64) {
        (0.30, 0.35, 0.42)
    }

    fn embed(&self, texts: &[String], _is_query: bool) -> anyhow::Result<Vec<Vec<f32>>> {
        let fx = memory_fx();
        let has_any = |t: &str, key: &str| -> bool {
            fx[key]
                .as_array()
                .unwrap()
                .iter()
                .any(|w| t.contains(w.as_str().unwrap()))
        };
        Ok(texts
            .iter()
            .map(|t| {
                let mut v = vec![0.0f32; 1027];
                if has_any(t, "mock_migraine_terms") {
                    v[0] = 1.0;
                } else if has_any(t, "mock_coffee_terms") {
                    v[1] = 1.0;
                } else if has_any(t, "mock_cat_terms") {
                    v[2] = 1.0;
                } else {
                    let mut h: usize = 5381;
                    for b in t.as_bytes() {
                        h = h.wrapping_mul(33).wrapping_add(*b as usize);
                    }
                    // Keep unspecified test vectors orthogonal so dozens of background entries do not collide in 29 buckets.
                    v[3 + (h % 1024)] = 1.0;
                }
                v
            })
            .collect())
    }
}

#[test]
fn test_hippocampal_multihop_recall_offline_and_mock_embedder_and_silence_gate() {
    let fx = memory_fx();
    let distractors: Vec<&str> = fx["distractors_12"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();

    for use_mock in [false, true] {
        let db = Arc::new(Database::open(":memory:").unwrap());
        let now = 1_770_500_000.0;
        let embedder: Option<Arc<dyn EmbedClient>> = if use_mock {
            Some(Arc::new(MockMigraineEmbedder))
        } else {
            None
        };
        let mem = Memory::new(Arc::clone(&db), embedder, true);

        for (i, txt) in distractors.iter().enumerate() {
            let ts = now - ((i as f64 + 10.0) * 86400.0);
            mem.remember(txt, "reflected", None, Some(ts), Some(0.2))
                .unwrap();
        }

        let m1 = mem
            .remember(
                fx["hop_m1"].as_str().unwrap(),
                "reflected",
                None,
                Some(now - 5.0 * 86400.0),
                Some(0.5),
            )
            .unwrap();
        let m2 = mem
            .remember(
                fx["hop_m2"].as_str().unwrap(),
                "reflected",
                None,
                Some(now - 4.0 * 86400.0),
                Some(0.3),
            )
            .unwrap();
        let m3 = mem
            .remember(
                fx["hop_m3"].as_str().unwrap(),
                "reflected",
                None,
                Some(now - 3.0 * 86400.0),
                Some(0.5),
            )
            .unwrap();

        // These three memories span different days; links come from structured reflection output, never topic similarity alone.
        if !use_mock {
            assert!(db.memory_links_for_seeds(&[m2]).is_empty());
        }
        mem.merge_hippocampal_hints(
            m1,
            HippocampalHints {
                entities: &[fx["hop_m1_entity"].as_str().unwrap().into()],
                trigger_cues: fx["hop_m1_cues"].as_str().unwrap(),
            },
        );
        mem.merge_hippocampal_hints(
            m2,
            HippocampalHints {
                entities: &[fx["hop_m2_entity"].as_str().unwrap().into()],
                trigger_cues: fx["hop_m2_cues"].as_str().unwrap(),
            },
        );
        mem.merge_hippocampal_hints(
            m3,
            HippocampalHints {
                entities: &[fx["hop_m3_entity"].as_str().unwrap().into()],
                trigger_cues: fx["hop_m3_cues"].as_str().unwrap(),
            },
        );
        let links_m2 = db.memory_links_for_seeds(&[m2]);
        assert!(
            links_m2.iter().any(|&(s, d, w)| ((s == m2 && d == m1) || (s == m1 && d == m2)) && w >= 0.60),
            "mode={use_mock}: expected strong link M1<->M2, got {links_m2:?}"
        );
        assert!(
            links_m2.iter().any(|&(s, d, w)| ((s == m2 && d == m3) || (s == m3 && d == m2)) && w >= 0.60),
            "mode={use_mock}: expected strong link M2<->M3, got {links_m2:?}"
        );

        // Multi-hop query: only mentions wind + heavy head -> must pull M1 + M2 + M3 into Top-4
        let q = MemoryQueryChannels {
            primary: fx["hop_query"].as_str().unwrap(),
            recent_context: &[],
            ambient_cues: &[],
        };
        let got = mem.recall_structured(&RecallRequest {
        channels: q,
        k: 4,
        own: 0,
        web: 0,
        now: Some(now),
        ..Default::default()
    });
        let top4_ids: HashSet<i64> = got.iter().filter_map(|v| v["id"].as_i64()).collect();
        assert!(
            top4_ids.contains(&m1) && top4_ids.contains(&m2) && top4_ids.contains(&m3),
            "mode={use_mock}: expected M1({m1}), M2({m2}), M3({m3}) all in Top-4, got {got:?}"
        );

        // Silence gate: unrelated greetings must return 0 memories
        for chitchat in fx["chitchat"].as_array().unwrap() {
            let chitchat = chitchat.as_str().unwrap();
            let quiet_q = MemoryQueryChannels {
                primary: chitchat,
                recent_context: &[],
                ambient_cues: &[],
            };
            let quiet_got = mem.recall_structured(&RecallRequest {
        channels: quiet_q,
        k: 4,
        own: 0,
        web: 0,
        now: Some(now),
        ..Default::default()
    });
            assert!(
                quiet_got.is_empty(),
                "mode={use_mock}: greeting '{chitchat}' must return 0 memories, got {quiet_got:?}"
            );
        }
    }
}

#[test]
fn test_memory_edit_recomputes_embedding_entities_cues_and_graph_links() {
    let fx = memory_fx();
    let db = Arc::new(Database::open(":memory:").unwrap());
    let now = 1_770_600_000.0;
    let mem = Memory::new(Arc::clone(&db), Some(Arc::new(MockMigraineEmbedder)), true);

    let m_coffee = mem
        .remember(fx["edit_coffee"].as_str().unwrap(), "reflected", None, Some(now - 5000.0), None)
        .unwrap();
    let m_cat = mem
        .remember(fx["edit_cat"].as_str().unwrap(), "reflected", None, Some(now - 9000.0), None)
        .unwrap();
    let m_target = mem
        .remember(fx["edit_target"].as_str().unwrap(), "reflected", None, Some(now - 100.0), None)
        .unwrap();

    let (emb_before, ent_before): (Option<Vec<u8>>, String) = db.with_conn(|c| {
        c.query_row(
            "SELECT embedding, entities FROM memories WHERE id=?",
            [m_target],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap()
    });
    assert!(emb_before.is_some());
    assert_eq!(ent_before, "[]");
    mem.merge_hippocampal_hints(
        m_target,
        HippocampalHints {
            entities: &[fx["edit_target_entity"].as_str().unwrap().into()],
            trigger_cues: fx["edit_target_cues"].as_str().unwrap(),
        },
    );
    let links_before = db.memory_links_for_seeds(&[m_target]);
    assert!(links_before.iter().any(|&(s, d, _)| s == m_target && d == m_coffee));

    // Edit content to cat domain -> embedding, entities, trigger_cues, and graph links all refresh
    assert!(mem.edit(m_target, fx["edit_new_cat"].as_str().unwrap(), None, true));
    let (emb_after, ent_after, cues_after): (Option<Vec<u8>>, String, String) = db.with_conn(|c| {
        c.query_row(
            "SELECT embedding, entities, trigger_cues FROM memories WHERE id=?",
            [m_target],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .unwrap()
    });
    assert!(emb_after.is_some());
    assert_ne!(emb_before, emb_after, "edit must recompute embedding");
    // WifeMemory v2: edit() preserves existing entities and trigger_cues instead of wiping them.
    assert!(ent_after.contains(fx["edit_target_entity"].as_str().unwrap()));
    assert!(cues_after.contains(fx["edit_target_cues"].as_str().unwrap()));
    mem.merge_hippocampal_hints(
        m_target,
        HippocampalHints {
            entities: &[fx["edit_new_entity"].as_str().unwrap().into()],
            trigger_cues: fx["edit_new_cues"].as_str().unwrap(),
        },
    );
    let links_after = db.memory_links_for_seeds(&[m_target]);
    assert!(
        links_after.iter().any(|&(s, d, _)| s == m_target && d == m_cat),
        "edit must refresh memory_links to new domain: {links_after:?}"
    );

    // Editing without an embedder must set embedding = NULL (never keep stale vector)
    let offline_mem = Memory::new(Arc::clone(&db), None, true);
    assert!(offline_mem.edit(m_target, fx["edit_offline_cat"].as_str().unwrap(), None, true));
    let emb_offline: Option<Vec<u8>> = db.with_conn(|c| {
        c.query_row("SELECT embedding FROM memories WHERE id=?", [m_target], |r| r.get(0))
            .unwrap()
    });
    assert!(emb_offline.is_none(), "offline edit must clear stale embedding to NULL");
}

#[test]
fn test_short_utterance_single_char_root_eye_mask_recall() {
    let fx = memory_fx();
    let db = Arc::new(Database::open(":memory:").unwrap());
    let now = 1_770_700_000.0;
    let mem = Memory::new(Arc::clone(&db), None, true);

    let eye_target = fx["eye_target"].as_str().unwrap();
    let eye_query = fx["eye_query"].as_str().unwrap();
    let eye_term = fx["eye_term"].as_str().unwrap();
    let eye_keyword = fx["eye_keyword"].as_str().unwrap();
    let target_id = mem
        .remember(eye_target, "user_statement", None, Some(now - 86400.0), None)
        .unwrap();
    for (i, d) in fx["eye_distractors"].as_array().unwrap().iter().enumerate() {
        mem.remember(
            d.as_str().unwrap(),
            "user_statement",
            None,
            Some(now - 86400.0 * (i as f64 + 2.0)),
            None,
        );
    }

    // Every single character participates in retrieval by document frequency with no body-part allowlist.
    let t_q = terms(eye_query);
    let t_m = terms(eye_target);
    assert!(t_q.contains(eye_term) && t_m.contains(eye_term));

    let q = MemoryQueryChannels {
        primary: eye_query,
        recent_context: &[],
        ambient_cues: &[],
    };
    let got = mem.recall_structured(&RecallRequest {
        channels: q.clone(),
        k: 4,
        own: 0,
        web: 0,
        now: Some(now),
        ..Default::default()
    });
    let first = mem.lexical.lock().docs[&target_id].clone();
    let again = mem.recall_structured(&RecallRequest {
        channels: q,
        k: 4,
        own: 0,
        web: 0,
        now: Some(now),
        ..Default::default()
    });
    assert!(Arc::ptr_eq(&first, &mem.lexical.lock().docs[&target_id]));
    assert_eq!(got, again);
    assert!(
        got.iter().any(|r| r.get("id").and_then(Value::as_i64) == Some(target_id) && r.get("content").and_then(Value::as_str).unwrap_or("").contains(eye_keyword)),
        "expected '{eye_target}' in Top-4 for '{eye_query}', got: {got:?}"
    );
}

#[test]
fn test_cross_channel_iced_coffee_away_leg_numb_two_hop_recall() {
    let fx = memory_fx();
    let db = Arc::new(Database::open(":memory:").unwrap());
    let now = 1_770_700_000.0;
    let mem = Memory::new(Arc::clone(&db), None, true);

    let target_id = mem
        .remember_hippocampal(&RememberRequest {
            content: fx["coffee_target"].as_str().unwrap(),
            kind: "user_statement",
            at: Some(now - 172800.),
            hints: HippocampalHints {
                entities: &[fx["coffee_entity"].as_str().unwrap().into()],
                trigger_cues: fx["coffee_cues"].as_str().unwrap(),
            },
            ..Default::default()
        })
        .unwrap();
    for (i, d) in fx["coffee_distractors"].as_array().unwrap().iter().enumerate() {
        mem.remember(
            d.as_str().unwrap(),
            "user_statement",
            None,
            Some(now - 86400.0 * (i as f64 + 3.0)),
            None,
        );
    }

    let ambient: Vec<&str> = fx["coffee_ambient"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let coffee_keyword = fx["coffee_keyword"].as_str().unwrap();
    let q = MemoryQueryChannels {
        primary: fx["coffee_query"].as_str().unwrap(),
        recent_context: &[],
        ambient_cues: &ambient,
    };
    let got = mem.recall_structured(&RecallRequest {
        channels: q,
        k: 4,
        own: 0,
        web: 0,
        now: Some(now),
        ..Default::default()
    });
    assert!(
        got.iter().any(|r| r.get("id").and_then(Value::as_i64) == Some(target_id) && r.get("content").and_then(Value::as_str).unwrap_or("").contains(coffee_keyword)),
        "expected '{coffee_keyword}' via cross-channel 2-hop recall, got: {got:?}"
    );
}

#[test]
fn test_memory_remember_normalizes_control_chars_without_regex_filtering() {
    let fx = memory_fx();
    let db = Arc::new(Database::open(":memory:").unwrap());
    let mem = Memory::new(Arc::clone(&db), None, true);
    let now = 1_770_650_000.0;

    let mid = mem
        .remember(
            "he likes warm noodle soup at night\nplease remind him to sleep earlier",
            "user_statement",
            None,
            Some(now),
            None,
        )
        .expect("user_statement should persist");
    let stored: String = db.with_conn(|c| {
        c.query_row("SELECT content FROM memories WHERE id=?", [mid], |r| r.get(0)).unwrap()
    });
    assert!(!stored.contains('\n'));
    assert!(stored.contains("warm noodle soup"));

    assert!(mem.edit(mid, "he switched to clear broth noodles\ttonight", None, true));
    let edited: String = db.with_conn(|c| {
        c.query_row("SELECT content FROM memories WHERE id=?", [mid], |r| r.get(0)).unwrap()
    });
    assert_eq!(edited, "he switched to clear broth noodles tonight");

    assert!(mem
        .remember("   ", "experience", None, Some(now), None)
        .is_none());

    // Normal experience memory still persists cleanly
    assert!(mem
        .remember(fx["normal_experience"].as_str().unwrap(), "experience", None, Some(now), None)
        .is_some());
}

#[test]
fn test_wave2_scale_10000_incremental_mmr_64_16_8_two_hop_and_counterfactual() {
    let fx = memory_fx();
    let db = Arc::new(Database::open(":memory:").unwrap());
    let now = 1_770_800_000.0;
    let mem = Memory::new(Arc::clone(&db), None, true);

    // 1. Two-hop graph chain: hop1 shares entity/cues with the query; hop2 connects to hop1 only through the shared entity (zero lexical overlap with query).
    let shared_entities = vec![fx["scale_shared_entity"].as_str().unwrap().to_string()];
    let hop1_cues = fx["scale_hop1_cues"].as_str().unwrap();
    let hop1_id = mem
        .remember_hippocampal(&RememberRequest {
            content: fx["scale_hop1"].as_str().unwrap(),
            kind: "user_statement",
            at: Some(now - 60.0),
            emotion_peak: Some(0.9),
            hints: HippocampalHints {
                entities: &shared_entities,
                trigger_cues: hop1_cues,
            },
            ..Default::default()
        })
        .expect("hop1 inserted");
    let hop2_id = mem
        .remember_hippocampal(&RememberRequest {
            content: fx["scale_hop2"].as_str().unwrap(),
            kind: "user_statement",
            at: Some(now - 120.0),
            emotion_peak: Some(0.9),
            hints: HippocampalHints {
                entities: &shared_entities,
                trigger_cues: fx["scale_hop2_cues"].as_str().unwrap(),
            },
            ..Default::default()
        })
        .expect("hop2 inserted");
    assert_ne!(hop1_id, hop2_id);

    // 2. Counterfactual correction: old fact has expired (valid_until < now), corrected fact is active.
    let old_fact_id: i64 = db.with_conn(|conn| {
        conn.execute(
            "INSERT INTO memories(kind, content, created_at, updated_at, valid_from, valid_until, entities, trigger_cues) VALUES(?,?,?,?,?,?,?,?)",
            rusqlite::params![
                "user_statement",
                fx["scale_old_fact"].as_str().unwrap(),
                now - 86400.0 * 10.0,
                now - 86400.0 * 10.0,
                now - 86400.0 * 10.0,
                now - 60.0,
                "[]",
                fx["scale_old_cues"].as_str().unwrap()
            ],
        )
        .unwrap();
        conn.last_insert_rowid()
    });
    let corrected_id = mem
        .remember(
            fx["scale_corrected"].as_str().unwrap(),
            "user_statement",
            None,
            Some(now - 30.0),
            Some(0.9),
        )
        .expect("corrected fact inserted");

    // Distinct topic pool: keeps every positive example above bm25_floor while minimizing pairwise Jaccard overlap for MMR.
    let distinct_topics: Vec<&str> = fx["scale_topics"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    let b0_prefix = fx["scale_b0_prefix"].as_str().unwrap();
    let b0_mid = fx["scale_b0_mid"].as_str().unwrap();
    let b0_dup_prefix = fx["scale_b0_dup_prefix"].as_str().unwrap();
    let b0_dup_cues = fx["scale_b0_dup_cues"].as_str().unwrap();
    let b1_prefix = fx["scale_b1_prefix"].as_str().unwrap();
    let b1_mid = fx["scale_b1_mid"].as_str().unwrap();
    let b2_prefix = fx["scale_b2_prefix"].as_str().unwrap();
    let b2_mid = fx["scale_b2_mid"].as_str().unwrap();
    let bg_prefix = fx["scale_bg_prefix"].as_str().unwrap();
    let bg_mid = fx["scale_bg_mid"].as_str().unwrap();

    // 3. Bulk-insert >10,000 isolated memories (3 buckets of distinct positives + 6 near-duplicates + 9,930 distractors).
    db.with_conn(|conn| {
        let tx = conn.unchecked_transaction().unwrap();
        {
            let mut stmt = tx
                .prepare(
                    "INSERT INTO memories(kind, content, created_at, updated_at, entities, trigger_cues) VALUES(?,?,?,?,?,?)",
                )
                .unwrap();
            // b0 (user_statement): 36 distinct low-overlap positives matching core anchors.
            for (i, topic) in distinct_topics.iter().take(36).enumerate() {
                let content = format!("{b0_prefix}{topic}{b0_mid}{i:02}");
                let ts = now - 600.0 - (i as f64) * 30.0;
                stmt.execute(rusqlite::params!["user_statement", content, ts, ts, "[]", hop1_cues])
                    .unwrap();
            }
            // Extra 6 high-overlap rows verifying incremental MMR deduplication.
            for i in 0..6usize {
                let content = format!("{b0_dup_prefix}{i}");
                let ts = now - 3000.0 - (i as f64) * 10.0;
                stmt.execute(rusqlite::params!["user_statement", content, ts, ts, "[]", b0_dup_cues])
                    .unwrap();
            }
            // b1 (own / self): 18 distinct matches verifying OWN_AT_MOST = 16 expansion cap.
            for (i, topic) in distinct_topics.iter().take(18).enumerate() {
                let content = format!("{b1_prefix}{topic}{b1_mid}{i:02}");
                let ts = now - 1200.0 - (i as f64) * 30.0;
                stmt.execute(rusqlite::params!["self", content, ts, ts, "[]", hop1_cues])
                    .unwrap();
            }
            // b2 (web_search): 10 distinct matches within 30 days verifying WEB_SEARCH_AT_MOST = 8 expansion cap.
            for (i, topic) in distinct_topics.iter().take(10).enumerate() {
                let content = format!("{b2_prefix}{topic}{b2_mid}{i:02}");
                let ts = now - 1500.0 - (i as f64) * 30.0;
                stmt.execute(rusqlite::params![WEB_SEARCH, content, ts, ts, "[]", hop1_cues])
                    .unwrap();
            }
            // 9,930 unrelated background distractors -> total memories > 10,000.
            for i in 0..9930usize {
                let content = format!("{bg_prefix}{i:05}{bg_mid}{i:05}");
                let ts = now - 86400.0 * 2.0 - (i as f64);
                stmt.execute(rusqlite::params!["user_statement", content, ts, ts, "[]", ""])
                    .unwrap();
            }
        }
        tx.commit().unwrap();
    });

    let total_rows: i64 = db.with_conn(|c| {
        c.query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0)).unwrap()
    });
    assert!(total_rows >= 10_000, "expected >= 10,000 memories, got {total_rows}");

    let q = MemoryQueryChannels {
        primary: fx["scale_query"].as_str().unwrap(),
        recent_context: &[],
        ambient_cues: &[],
    };

    let own_cap = MindSpec::global().recall.own_expansion_cap;
    let web_cap = MindSpec::global().recall.web_expansion_cap;

    let t_cold = std::time::Instant::now();
    let got = mem.recall_structured(&RecallRequest {
        channels: q.clone(),
        k: 64,
        own: own_cap,
        web: web_cap,
        now: Some(now),
        include_self: true,
        ..Default::default()
    });
    let cold_elapsed = t_cold.elapsed();
    assert!(
        cold_elapsed < std::time::Duration::from_secs(10),
        "10,000-memory cold recall should stay bounded, took {:?}",
        cold_elapsed
    );

    let t_warm = std::time::Instant::now();
    let got_warm = mem.recall_structured(&RecallRequest {
        channels: q,
        k: 64,
        own: own_cap,
        web: web_cap,
        now: Some(now),
        include_self: true,
        ..Default::default()
    });
    let warm_elapsed = t_warm.elapsed();
    assert!(
        warm_elapsed < std::time::Duration::from_secs(5),
        "10,000-memory warm recall with cached TextIndex should be fast, took {:?}",
        warm_elapsed
    );
    eprintln!("recall rows={total_rows} cold={cold_elapsed:?} warm={warm_elapsed:?}");
    let ids = |values: &[Value]| values.iter().map(|v| v["id"].as_i64()).collect::<Vec<_>>();
    assert_eq!(ids(&got), ids(&got_warm));

    // Verify 64 / 16 / 8 expanded bucket caps.
    let mut b0_cnt = 0usize;
    let mut b1_cnt = 0usize;
    let mut b2_cnt = 0usize;
    for r in &got {
        let k = r.get("kind").and_then(Value::as_str).unwrap_or("");
        if is_own_kind(k) {
            b1_cnt += 1;
        } else if k == WEB_SEARCH {
            b2_cnt += 1;
        } else {
            b0_cnt += 1;
        }
    }
    assert!(b0_cnt > 16 && b0_cnt <= 64, "b0 expanded cap expected in (16, 64], got {b0_cnt}");
    assert!(b1_cnt > 8 && b1_cnt <= own_cap, "b1 expanded cap expected in (8, 16], got {b1_cnt}");
    assert!(b2_cnt > 4 && b2_cnt <= web_cap, "b2 expanded cap expected in (4, 8], got {b2_cnt}");

    // Verify 2-hop graph recall still hits hop2 amidst 10,000 distractors.
    let ids: Vec<i64> = got.iter().filter_map(|r| r.get("id").and_then(Value::as_i64)).collect();
    assert!(ids.contains(&hop1_id), "expected hop1_id={hop1_id} in recall");
    assert!(ids.contains(&hop2_id), "expected 2-hop target hop2_id={hop2_id} in recall amidst 10,000 rows");

    // Verify counterfactual correction: valid corrected fact recalled, expired old fact filtered out.
    assert!(ids.contains(&corrected_id), "expected counterfactual corrected_id={corrected_id} in recall");
    assert!(!ids.contains(&old_fact_id), "superseded old_fact_id={old_fact_id} must not be recalled");
}

#[test]
fn test_delete_zero_rows_returns_false_and_preserves_citations() {
    let dir = std::env::temp_dir().join(format!(
        "wife_mind_del_guard_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("delete_guard.sqlite");
    let db = Arc::new(Database::open(db_path.to_str().unwrap()).unwrap());
    let mem = Memory::new(Arc::clone(&db), None, true);

    let now = 1_750_000_000.0;
    let mid = mem
        .remember("kept memory fact", "user_statement", None, None, None)
        .unwrap();
    let kept_eid = format!("M{mid}");
    let missing_id = mid + 9999;
    let missing_eid = format!("M{missing_id}");
    let evidence_json = serde_json::to_string(&vec![&kept_eid, &missing_eid]).unwrap();
    db.execute(
        "INSERT INTO user_understanding(facet, content, status, evidence_ids, seen_count, locked, created_stage, created_at, updated_at) \
         VALUES('preference', 'likes late night tea', 'active', ?, 2, 0, 1, ?, ?)",
        &[&evidence_json, &now, &now],
    )
    .unwrap();

    let read_eids = |database: &Database| -> Vec<String> {
        let raw: String = database.with_conn(|conn| {
            conn.query_row(
                "SELECT evidence_ids FROM user_understanding LIMIT 1",
                [],
                |r| r.get(0),
            )
            .unwrap()
        });
        serde_json::from_str(&raw).unwrap()
    };

    // 1. Deleting a nonexistent row returns false and leaves citations untouched.
    assert!(!mem.delete(missing_id));
    assert_eq!(read_eids(&db), vec![kept_eid.clone(), missing_eid.clone()]);

    // 2. If DELETE fails after SELECT finds the row, delete() returns false and preserves citations.
    db.with_conn(|conn| {
        conn.execute_batch(
            "CREATE TRIGGER block_mem_delete BEFORE DELETE ON memories \
             BEGIN SELECT RAISE(ABORT, 'delete blocked'); END;",
        )
        .unwrap();
    });
    assert!(!mem.delete(mid));
    assert_eq!(read_eids(&db), vec![kept_eid.clone(), missing_eid.clone()]);
    let still_exists: i64 = db.with_conn(|conn| {
        conn.query_row("SELECT COUNT(*) FROM memories WHERE id=?", [mid], |r| r.get(0))
            .unwrap()
    });
    assert_eq!(still_exists, 1);

    // 3. After unblocking DELETE on a fresh connection (last_insert_rowid == 0), delete() succeeds
    //    and prunes only the deleted memory citation.
    db.with_conn(|conn| {
        conn.execute_batch("DROP TRIGGER block_mem_delete;").unwrap();
    });
    drop(mem);
    drop(db);

    let reopened = Arc::new(Database::open(db_path.to_str().unwrap()).unwrap());
    let mem2 = Memory::new(Arc::clone(&reopened), None, true);
    assert!(mem2.delete(mid));
    assert_eq!(read_eids(&reopened), vec![missing_eid]);
    // Second delete of the same ID returns false.
    assert!(!mem2.delete(mid));

    drop(mem2);
    drop(reopened);
    let _ = std::fs::remove_dir_all(&dir);
}
