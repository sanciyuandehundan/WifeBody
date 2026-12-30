//! Unit tests for ContinuousMind orchestration, speculative prefill, barge-in, and delivery commit.

use super::*;
use super::turn_stream::{DeliveryCommitState, PendingDeliveryCommit};
use crate::outputs::voice::spatial_presence::BodyPlanInput;
use crate::outputs::voice::voice_out::PlaybackSettlement;
use wife_core::output_bus::{OutputBus, OutputEvent, OutputEventKind, OutputId, OutputSink};
use wife_mind::brain::{AuxRequest, TurnRequest};
use wife_mind::context_epoch::{HistoryTurn, HistoryTurnInput};
use crate::drivers::waveout_sink::NullAudioSink;
use crate::models::tts_zonos3::{AudioChunk, TTSClient};
use crate::outputs::voice::voice_out::{VoiceOutConfig, VoiceOutPipeline};
use std::sync::mpsc as std_mpsc;
use wife_core::character::Character;
use wife_mind::db::Database;
use wife_mind::emotions::{Emotions, Leanings};
use wife_mind::memory::Memory;
use wife_mind::slots::SenseSlotId;
use wife_mind::threads::Threads;

fn make_test_mind(dir: &std::path::Path, id: &str, name: &str) -> Arc<Mind> {
    std::fs::create_dir_all(dir).unwrap();
    let db = Arc::new(Database::open(&dir.join("wife.db")).unwrap());
    let tz = FixedOffset::east_opt(8 * 3600).unwrap();
    let memory = Arc::new(Memory::new(Arc::clone(&db), None, true));
    let emotions = Arc::new(Emotions::new(
        Arc::clone(&db),
        Arc::new(|| false),
        Arc::new(Leanings::default),
    ));
    let threads = Arc::new(Threads::new(Arc::clone(&db), tz.local_minus_utc()));
    let character = Character {
        id: id.into(),
        name: name.into(),
        address: "sweetheart".into(),
        initial_address: "you".into(),
        intimate_address: "sweetheart".into(),
        profile: json!({}),
        profile_path: dir.join("character_profile.json"),
        state_dir: dir.to_path_buf(),
        voice_dir: dir.join("voice"),
        primary_language: "en".into(),
    };
    let policy = Arc::new(wife_mind::policy::PolicyAuthority::new(
        Default::default(),
        wife_mind::policy::CharacterPolicyOverrides::from_store(db.as_ref()),
    ));
    Arc::new(Mind {
        character,
        db,
        policy,
        memory,
        emotions,
        threads,
        tz,
    })
}

fn set_test_ui_lang(cm: &ContinuousMind, lang: Lang) {
    let mut hw = cm.policy_authority().snapshot().hardware.clone();
    hw.ui_language = lang;
    cm.policy_authority().update_hardware(hw);
}

struct FollowBeatBrain {
    reply_json: String,
}

impl BrainClient for FollowBeatBrain {
    fn stream_turn(
        &self,
        _req: &TurnRequest,
        _cancel: &AtomicBool,
        on_chunk: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String> {
        on_chunk(&self.reply_json);
        Ok(())
    }

    fn adapter_call(
        &self,
        _req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        Ok("{}".into())
    }

    fn base_call(
        &self,
        _req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        Ok("{}".into())
    }
}

struct BlockingCompactionBrain {
    entered_tx: Mutex<Option<std_mpsc::Sender<()>>>,
    release_rx: Mutex<Option<std_mpsc::Receiver<()>>>,
    finished_tx: Mutex<Option<std_mpsc::Sender<()>>>,
}

impl BrainClient for BlockingCompactionBrain {
    fn stream_turn(
        &self,
        _req: &TurnRequest,
        _cancel: &AtomicBool,
        on_chunk: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String> {
        on_chunk(r#"{"reply":"ok","inner_thought":"ok"}"#);
        Ok(())
    }

    fn adapter_call(
        &self,
        req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        if req.task_id == "episodic_bridge" {
            if let Some(tx) = self.entered_tx.lock().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.release_rx.lock().take() {
                let _ = rx.recv_timeout(std::time::Duration::from_secs(5));
            }
            if let Some(tx) = self.finished_tx.lock().take() {
                let _ = tx.send(());
            }
            return Ok(json!({
                "bridge_text": "Character A archived summary must never pollute Character B",
                "entities": ["char_a_entity"],
                "open_threads": ["char_a_thread"]
            })
            .to_string());
        }
        Ok("{}".into())
    }

    fn base_call(
        &self,
        _req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        Ok("{}".into())
    }
}

#[test]
fn wave_d_p1_2_follow_beat_calls_begin_follow_beat_and_preserves_echo_suppression() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_wave_d_p1_2_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp.join("char_a"), "char_a", "Aoi");

    let bus = OutputBus::new();
    let ai_speaking_events = Arc::new(Mutex::new(Vec::<bool>::new()));
    let ai_c = Arc::clone(&ai_speaking_events);
    let _sub = bus.subscribe_kinds(
        &[OutputEventKind::AiSpeaking],
        Arc::new(move |ev| {
            if let OutputEvent::AiSpeaking { speaking, .. } = ev {
                ai_c.lock().push(*speaking);
            }
        }),
    );

    let mock_tts = TTSClient::with_mock(Arc::new(|_payload, _cancel, on_chunk| {
        on_chunk(AudioChunk {
            pcm: vec![1u8; 256],
            sample_rate: 24000,
            channels: 1,
            spatial: None,
            scene: None,
        })
    }));
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: Some(mock_tts),
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    }));
    let brain: Arc<dyn BrainClient> = Arc::new(FollowBeatBrain {
        reply_json: r#"{"voice":"Wait.","follow_beat":{"pause_ms":800,"voice":"Beat two second."},"inner_thought":"Two voiced beats with a brief natural pause."}"#
            .to_string(),
    });
    let cm = ContinuousMind::with_client(
        Arc::clone(&mind),
        brain,
        Arc::clone(&voice_out),
        bus.clone(),
        rt.handle().clone(),
    );
    set_test_ui_lang(&cm, Lang::En);
    cm.post_turn.set_sync_mode(true);

    let mut opts = UserInputOptions::default();
    opts.voice = true;
    opts.double_beat = Some(true);
    let outcome = cm.handle_user_input("say two beats", opts).unwrap();
    assert_eq!(outcome.follow_beat.as_deref(), Some("Beat two second."));

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while std::time::Instant::now() < deadline {
        let evs = ai_speaking_events.lock().clone();
        if evs.iter().filter(|&&b| b).count() >= 2 && evs.last() == Some(&false) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(15));
    }

    let evs = ai_speaking_events.lock().clone();
    // Verify exact open_beat_gap (false) -> begin_follow_beat (true) -> end (false) cycle!
    let mut transitions: Vec<bool> = Vec::new();
    for flag in evs {
        if transitions.last().copied() != Some(flag) {
            transitions.push(flag);
        }
    }
    assert!(
        transitions.windows(4).any(|w| w == [true, false, true, false]),
        "P1-2: expected Topic::AiSpeaking [true, false, true, false] (beat1 -> open_beat_gap -> begin_follow_beat -> end), got {transitions:?}"
    );

    let (heard, unspoken) = voice_out.heard_and_unspoken(outcome.turn_id);
    let combined = format!("{heard} {unspoken}");
    assert!(
        combined.contains("Wait."),
        "P1-2: begin_follow_beat must preserve beat 1 in full_planned_text (got heard={heard:?}, unspoken={unspoken:?})"
    );
    assert!(
        combined.contains("Beat two second."),
        "P1-2: deliver_follow_beat must preserve beat 2 in full_planned_text (got heard={heard:?}, unspoken={unspoken:?})"
    );

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn wave_d_p1_4_async_epoch_compaction_guarded_against_switch_character_race() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_wave_d_p1_4_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind_a = make_test_mind(&tmp.join("char_a"), "char_a", "Aoi");
    let mind_b = make_test_mind(&tmp.join("char_b"), "char_b", "Hana");

    let (entered_tx, entered_rx) = std_mpsc::channel();
    let (release_tx, release_rx) = std_mpsc::channel();
    let (finished_tx, finished_rx) = std_mpsc::channel();
    let brain: Arc<dyn BrainClient> = Arc::new(BlockingCompactionBrain {
        entered_tx: Mutex::new(Some(entered_tx)),
        release_rx: Mutex::new(Some(release_rx)),
        finished_tx: Mutex::new(Some(finished_tx)),
    });
    let bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let cm = ContinuousMind::with_client(
        Arc::clone(&mind_a),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        Arc::clone(&voice_out),
        bus.clone(),
        rt.handle().clone(),
    );

    let now = 1_750_000_000.0;
    let char_a_initial_epoch_id = {
        let mut st = cm.state.lock();
        let keep = st.epoch.tier.keep_recent_budget();
        for i in 0..4usize {
            st.epoch.append_turn(HistoryTurn::new(HistoryTurnInput {
                event_id: Some(i as i64 + 1),
                ts: now + (i as f64) * 600.0,
                user_msg_content: format!("char_a turn {i}"),
                assistant_raw_json: format!(r#"{{"reply":"char_a reply {i}"}}"#),
                memory_ids: Vec::new(),
                approx_tokens: keep / 2 + 512,
                is_topic_boundary: i == 2,
                is_epoch_head: i == 0,
            }));
        }
        st.epoch.save_to_db(&mind_a.db);
        st.archiving = true;
        assert!(
            st.epoch.select_natural_cut_index(300.0).is_some(),
            "test setup must produce a valid archival cut index for Character A"
        );
        st.epoch.epoch_id
    };

    // Start Character A's async compaction on the background post_turn pool.
    cm.schedule_epoch_compaction(cm.activation(), Arc::clone(&mind_a), now + 2400.0);

    // Wait until Character A's compaction is guaranteed in-flight inside adapter_call.
    entered_rx
        .recv_timeout(std::time::Duration::from_secs(3))
        .expect("Character A compaction must enter adapter_call");

    // Switch active character to Character B by creating a fresh immutable Character B ContinuousMind
    // (Domain 5 2-scope lifecycle: zero in-place set_mind mutation!).
    let cm_b = ContinuousMind::with_client(
        Arc::clone(&mind_b),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        Arc::clone(&voice_out),
        bus.clone(),
        rt.handle().clone(),
    );
    {
        let st = cm_b.state.lock();
        assert_eq!(st.mind.character.id, "char_b");
        assert!(
            !st.archiving,
            "fresh Character B session must start with st.archiving = false"
        );
        assert_eq!(st.epoch.epoch_id, 1);
        assert!(st.epoch.episodic_bridge.is_empty());
    }

    // Release Character A's in-flight compaction and wait for it to finish cleanly.
    release_tx.send(()).unwrap();
    finished_rx
        .recv_timeout(std::time::Duration::from_secs(3))
        .expect("Character A adapter_call must complete");
    // Give the background thread a brief moment to execute its post-call lock guard.
    std::thread::sleep(std::time::Duration::from_millis(80));

    // Character B's live epoch and archiving flag must remain 100% untouched!
    {
        let st = cm_b.state.lock();
        assert_eq!(st.mind.character.id, "char_b");
        assert!(!st.archiving);
        assert_eq!(
            st.epoch.epoch_id, 1,
            "Character A compaction must NOT bump Character B's epoch_id"
        );
        assert!(
            st.epoch.episodic_bridge.is_empty(),
            "Character A compaction must NOT write episodic_bridge into Character B's epoch"
        );
        assert!(
            st.epoch.pending_archive.is_none(),
            "Character A compaction must NOT stage pending_archive on Character B"
        );
    }

    // Character A's persisted DB must NOT be overwritten with Character B's empty epoch!
    let reloaded_a = ContextEpochState::load_from_db(
        &mind_a.db,
        ContextTier::Daily131K,
        "2026-12-28".into(),
    )
    .unwrap();
    assert_eq!(reloaded_a.epoch_id, char_a_initial_epoch_id);
    assert_eq!(
        reloaded_a.turns.len(),
        4,
        "P1-4: Character A's DB must retain its 4 original turns (never overwritten with Character B's 0 turns)"
    );
    assert!(
        reloaded_a.episodic_bridge.is_empty(),
        "P1-4: stale aborted compaction must not mutate Character A's DB after character switch"
    );

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

struct RecordingFollowBeatBrain {
    reply_json: String,
    delivered_commits: Mutex<Vec<(String, String)>>,
}

impl BrainClient for RecordingFollowBeatBrain {
    fn stream_turn(
        &self,
        _req: &TurnRequest,
        _cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String> {
        on_piece(&self.reply_json);
        Ok(())
    }

    fn adapter_call(
        &self,
        req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        if req.adapter == "listen" {
            return Ok(json!({
                "mood": "calm",
                "mood_intensity": 0.3,
                "intent": "chat",
                "memories": [],
                "threads": [],
                "attitude_delta": {}
            })
            .to_string());
        }
        Ok("{}".into())
    }

    fn base_call(
        &self,
        _req: &AuxRequest,
        _cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        Ok("{}".into())
    }

    fn commit_delivered_text(&self, full_generated: &str, delivered_prefix: &str) {
        self.delivered_commits
            .lock()
            .push((full_generated.to_string(), delivered_prefix.to_string()));
    }
}

struct EventRecorderSink {
    events: Arc<Mutex<Vec<OutputEvent>>>,
    aborted_turns: Arc<Mutex<Vec<i64>>>,
}

impl OutputSink for EventRecorderSink {
    fn id(&self) -> OutputId {
        OutputId::DesktopUi
    }
    fn health(&self) -> wife_core::output_bus::CapabilityHealth {
        wife_core::output_bus::CapabilityHealth::Active
    }
    fn on_event(&self, event: &OutputEvent) -> Result<()> {
        self.events.lock().push(event.clone());
        Ok(())
    }
    fn abort_turn(&self, turn_id: i64) {
        self.aborted_turns.lock().push(turn_id);
    }
}

#[test]
fn wave_e_p1_new_2_barge_in_during_follow_beat_pause_ms_and_beat1_drain() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_wave_e_p1_new_2_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);

    // --- Sub-case A: Barge-in during follow_beat `pause_ms` sleep (4000 ms) ---
    {
        let mind = make_test_mind(&tmp.join("char_gap"), "char_gap", "Aoi");
        let bus = OutputBus::new();
        let mock_tts = TTSClient::with_mock(Arc::new(|_payload, _cancel, on_chunk| {
            on_chunk(AudioChunk {
                pcm: vec![1u8; 256],
                sample_rate: 24000,
                channels: 1,
                spatial: None,
                scene: None,
            })
        }));
        let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            output_bus: bus.clone(),
            tts: Some(mock_tts),
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: "ref.wav".into(),
            voice_dir: String::new(),
            project_root: None,
            head_pose: None,
            emit_bus_replies: false,
            sleep_ambience: None,
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        }));
        let brain_rec = Arc::new(RecordingFollowBeatBrain {
            reply_json: r#"{"voice":"Wait.","follow_beat":{"pause_ms":1600,"voice":"Beat two should never play."},"inner_thought":"Two beats with a long pause."}"#
                .to_string(),
            delivered_commits: Mutex::new(Vec::new()),
        });
        let brain: Arc<dyn BrainClient> = Arc::clone(&brain_rec) as Arc<dyn BrainClient>;
        let cm = Arc::new(ContinuousMind::with_client(
            Arc::clone(&mind),
            brain,
            Arc::clone(&voice_out),
            bus.clone(),
            rt.handle().clone(),
        ));
        set_test_ui_lang(&cm, Lang::En);
        cm.post_turn.set_sync_mode(true);

        let recorded_events = Arc::new(Mutex::new(Vec::<OutputEvent>::new()));
        let aborted_turns = Arc::new(Mutex::new(Vec::<i64>::new()));
        cm.output_bus().register_sink(Arc::new(EventRecorderSink {
            events: Arc::clone(&recorded_events),
            aborted_turns: Arc::clone(&aborted_turns),
        }));
        let sub_events = Arc::clone(&recorded_events);
        let _abort_sub = bus.subscribe_kinds(
            &[OutputEventKind::TurnAborted],
            Arc::new(move |ev| {
                sub_events.lock().push(ev.clone());
            }),
        );

        let (gap_tx, gap_rx) = std_mpsc::channel::<()>();
        let gap_tx_m = Mutex::new(Some(gap_tx));
        let saw_speaking = Arc::new(AtomicBool::new(false));
        let saw_sp_c = Arc::clone(&saw_speaking);
        let _sub = bus.subscribe_kinds(
            &[OutputEventKind::AiSpeaking],
            Arc::new(move |ev| {
                if let OutputEvent::AiSpeaking { speaking: sp, .. } = ev {
                    if *sp {
                        saw_sp_c.store(true, Ordering::Release);
                    } else if saw_sp_c.load(Ordering::Acquire) {
                        if let Some(tx) = gap_tx_m.lock().take() {
                            let _ = tx.send(());
                        }
                    }
                }
            }),
        );

        let cm_c = Arc::clone(&cm);
        let barge_t = std::thread::spawn(move || {
            gap_rx
                .recv_timeout(std::time::Duration::from_secs(3))
                .expect("must enter follow_beat pause_ms gap");
            std::thread::sleep(std::time::Duration::from_millis(40));
            let t0 = std::time::Instant::now();
            let interrupted = cm_c.interrupt_active_turn(None);
            (t0, interrupted)
        });

        let mut opts = UserInputOptions::default();
        opts.voice = true;
        opts.double_beat = Some(true);
        let outcome = cm.handle_user_input("say two beats", opts).unwrap();
        let (barge_at, interrupted_flag) = barge_t.join().unwrap();
        let elapsed_after_barge = barge_at.elapsed();

        assert!(
            interrupted_flag,
            "P1-NEW-2: interrupt_active_turn MUST return true during follow_beat pause_ms sleep (st.active_cancel must stay alive)"
        );
        assert!(
            elapsed_after_barge < std::time::Duration::from_millis(600),
            "P1-NEW-2: pause_ms sleep must abort immediately on barge-in (took {elapsed_after_barge:?} instead of <600ms vs 1600ms pause)"
        );
        assert!(outcome.interrupted, "P1-NEW-2: TurnOutcome.interrupted must be true");
        assert!(
            outcome.follow_beat.is_none(),
            "P1-NEW-2: interrupted follow_beat must NOT return follow_beat text"
        );

        let evs = recorded_events.lock().clone();
        assert!(
            evs.iter().any(|e| matches!(e, OutputEvent::TurnAborted { turn_id, .. } if *turn_id == outcome.turn_id)),
            "P1-NEW-2: outputs must receive TurnAborted on follow_beat gap barge-in (got {evs:?})"
        );
        assert!(
            !evs.iter().any(|e| matches!(e, OutputEvent::VoiceDelta { follow_beat: true, .. })),
            "P1-NEW-2: must NEVER emit VoiceDelta {{ follow_beat: true }} after barge-in (got {evs:?})"
        );
        assert!(
            !evs.iter().any(|e| matches!(e, OutputEvent::TurnStreamEnded { .. })),
            "P1-NEW-2: must NEVER emit TurnStreamEnded after barge-in (got {evs:?})"
        );
        assert!(
            aborted_turns.lock().contains(&outcome.turn_id),
            "P1-NEW-2: outputs.abort_turn must run for the interrupted turn"
        );

        let commits = brain_rec.delivered_commits.lock().clone();
        assert_eq!(
            commits.len(),
            1,
            "P1-NEW-2: brain.commit_delivered_text must be called exactly once"
        );
        assert!(
            commits[0].0.contains("Wait.") && commits[0].0.contains("Beat two should never play."),
            "P1-NEW-2: commit_delivered_text full_spoken must include both beats (got {:?})",
            commits[0]
        );
        assert_eq!(
            commits[0].1, "Wait.",
            "P1-NEW-2: commit_delivered_text heard prefix must be Beat 1 only (got {:?})",
            commits[0]
        );

        match cm
            .world
            .get_sense_value(SenseSlotId::InterruptedUnsaid, unix_now() + 1.0)
        {
            Some(SlotValue::InterruptedUnsaid { words }) => {
                assert!(
                    words.contains("Beat two should never play."),
                    "P1-NEW-2: SenseSlotId::InterruptedUnsaid must hold Beat 2, got {words:?}"
                );
            }
            other => panic!("P1-NEW-2: expected SlotValue::InterruptedUnsaid, got {other:?}"),
        }

        let self_rows = mind.db.events(Some(&["self"]), 0, 0.0, 10, None);
        assert_eq!(self_rows.len(), 1, "expected 1 interrupted self row in DB");
        assert_eq!(self_rows[0].text, "Wait.");
        assert_eq!(
            self_rows[0].meta.get("interrupted").and_then(Value::as_bool),
            Some(true),
            "P1-NEW-2: interrupted self row must persist interrupted: true metadata"
        );
        assert_eq!(
            self_rows[0].meta.get("played").and_then(Value::as_str),
            Some("interrupted"),
            "P1-NEW-2: interrupted self row must persist played: interrupted metadata"
        );

        bus.stop();
    }

    // --- Sub-case B: Barge-in during Beat-1 playback drain (`open_beat_gap`) ---
    {
        let mind = make_test_mind(&tmp.join("char_drain"), "char_drain", "Hana");
        let bus = OutputBus::new();
        let (synth_started_tx, synth_started_rx) = std_mpsc::channel::<()>();
        let started_tx_m = Mutex::new(Some(synth_started_tx));
        let mock_tts = TTSClient::with_mock(Arc::new(move |_payload, cancel, _on_chunk| {
            if let Some(tx) = started_tx_m.lock().take() {
                let _ = tx.send(());
            }
            let dl = std::time::Instant::now() + std::time::Duration::from_secs(4);
            while std::time::Instant::now() < dl && !cancel.load(Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Ok(())
        }));
        let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
            output_bus: bus.clone(),
            tts: Some(mock_tts),
            sink: Arc::new(NullAudioSink::new()),
            ref_audio_path: "ref.wav".into(),
            voice_dir: String::new(),
            project_root: None,
            head_pose: None,
            emit_bus_replies: false,
            sleep_ambience: None,
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        }));
        let brain_rec = Arc::new(RecordingFollowBeatBrain {
            reply_json: r#"{"voice":"First beat draining.","follow_beat":{"pause_ms":1600,"voice":"Second beat never reached."},"inner_thought":"Draining beat one."}"#
                .to_string(),
            delivered_commits: Mutex::new(Vec::new()),
        });
        let brain: Arc<dyn BrainClient> = Arc::clone(&brain_rec) as Arc<dyn BrainClient>;
        let cm = Arc::new(ContinuousMind::with_client(
            Arc::clone(&mind),
            brain,
            Arc::clone(&voice_out),
            bus.clone(),
            rt.handle().clone(),
        ));
        set_test_ui_lang(&cm, Lang::En);
        cm.post_turn.set_sync_mode(true);

        let recorded_events = Arc::new(Mutex::new(Vec::<OutputEvent>::new()));
        let aborted_turns = Arc::new(Mutex::new(Vec::<i64>::new()));
        cm.output_bus().register_sink(Arc::new(EventRecorderSink {
            events: Arc::clone(&recorded_events),
            aborted_turns: Arc::clone(&aborted_turns),
        }));
        let sub_events = Arc::clone(&recorded_events);
        let _abort_sub = bus.subscribe_kinds(
            &[OutputEventKind::TurnAborted],
            Arc::new(move |ev| {
                sub_events.lock().push(ev.clone());
            }),
        );

        let cm_c = Arc::clone(&cm);
        let barge_t = std::thread::spawn(move || {
            synth_started_rx
                .recv_timeout(std::time::Duration::from_secs(3))
                .expect("Beat-1 synthesis must start");
            std::thread::sleep(std::time::Duration::from_millis(40));
            let t0 = std::time::Instant::now();
            let interrupted = cm_c.interrupt_active_turn(None);
            (t0, interrupted)
        });

        let mut opts = UserInputOptions::default();
        opts.voice = true;
        opts.double_beat = Some(true);
        let outcome = cm.handle_user_input("drain test", opts).unwrap();
        let (barge_at, interrupted_flag) = barge_t.join().unwrap();

        assert!(
            interrupted_flag,
            "P1-NEW-2: interrupt_active_turn MUST return true during Beat-1 open_beat_gap drain"
        );
        assert!(
            barge_at.elapsed() < std::time::Duration::from_millis(1200),
            "P1-NEW-2: Beat-1 drain must abort immediately on barge-in"
        );
        assert!(outcome.interrupted);
        assert!(outcome.follow_beat.is_none());

        let evs = recorded_events.lock().clone();
        assert!(
            evs.iter().any(|e| matches!(e, OutputEvent::TurnAborted { turn_id, .. } if *turn_id == outcome.turn_id)),
            "P1-NEW-2: Beat-1 drain barge-in must emit TurnAborted"
        );
        assert!(
            !evs.iter().any(|e| matches!(e, OutputEvent::VoiceDelta { follow_beat: true, .. })),
            "P1-NEW-2: Beat-1 drain barge-in must NEVER emit follow_beat VoiceDelta"
        );
        assert!(
            !evs.iter().any(|e| matches!(e, OutputEvent::TurnStreamEnded { .. })),
            "P1-NEW-2: Beat-1 drain barge-in must NEVER emit TurnStreamEnded"
        );
        assert_eq!(brain_rec.delivered_commits.lock().len(), 1);
        assert!(
            cm.world
                .get_sense_value(SenseSlotId::InterruptedUnsaid, unix_now() + 1.0)
                .is_some(),
            "P1-NEW-2: Beat-1 drain barge-in must record SenseSlotId::InterruptedUnsaid"
        );

        bus.stop();
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn pre_utterance_body_applies_before_first_tts_clause_and_ja_voice_kana_overrides_tts_only() {
    struct VocalScriptedBrain {
        stream_chunks: Vec<String>,
        seen_subtitles: Mutex<Vec<String>>,
    }
    impl BrainClient for VocalScriptedBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_piece: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            for ch in &self.stream_chunks {
                on_piece(ch);
            }
            Ok(())
        }
        fn adapter_call(&self, _req: &AuxRequest, _cancel: &AtomicBool) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(&self, _req: &AuxRequest, _cancel: &AtomicBool) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn subtitle_call(&self, req: &AuxRequest, _cancel: &AtomicBool) -> std::result::Result<String, String> {
            let user_msg = req.messages.last().map(|(_, c)| c.clone()).unwrap_or_default();
            self.seen_subtitles.lock().push(user_msg);
            Ok(r#"{"subtitle":"translated subtitle"}"#.into())
        }
    }

    let render_fx: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/wife_render_cjk.json"
    ))
    .unwrap();
    let target_raw = render_fx["ja_single_kana_req"]["validate_target"]
        .as_str()
        .unwrap()
        .to_string();
    let parsed_target: Value = serde_json::from_str(&target_raw).unwrap();
    let kanji_voice = parsed_target["voice"].as_str().unwrap().to_string();
    let kana_voice = parsed_target["voice_kana"].as_str().unwrap().to_string();

    let rt = tokio::runtime::Runtime::new().unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_cm_vocal_contract_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    {
        let db = Arc::new(wife_mind::db::Database::open(tmp.join("wife.db").to_str().unwrap()).unwrap());
        let ch = wife_core::character::Character {
            id: "hana_vocal".into(),
            name: "Hana".into(),
            address: "you".into(),
            initial_address: "you".into(),
            intimate_address: "you".into(),
            profile: json!({"name": "Hana", "her_lang": "ja"}),
            profile_path: tmp.join("character.json"),
            state_dir: tmp.clone(),
            voice_dir: tmp.join("voice"),
            primary_language: "ja".into(),
        };
        let emotions = Arc::new(wife_mind::emotions::Emotions::new(
            Arc::clone(&db),
            Arc::new(|| false),
            Arc::new(wife_mind::emotions::Leanings::default),
        ));
        emotions.feel_impulse("sleepy", 0.5, 1.0, Some(unix_now()));
        let mind = Arc::new(Mind {
            character: ch,
            db: Arc::clone(&db),
            policy: Arc::new(wife_mind::policy::PolicyAuthority::default()),
            memory: Arc::new(wife_mind::memory::Memory::new(Arc::clone(&db), None, true)),
            emotions,
            threads: Arc::new(wife_mind::threads::Threads::new(Arc::clone(&db), 0)),
            tz: FixedOffset::east_opt(0).unwrap(),
        });

        let bus = OutputBus::new();
        let tts_captured = Arc::new(Mutex::new(Vec::<Value>::new()));
        let tts_cb = Arc::clone(&tts_captured);
        let mock_tts = crate::models::tts_zonos3::TTSClient::with_mock(Arc::new(
            move |payload, _cancel, emit| {
                tts_cb.lock().push(payload.clone());
                emit(crate::models::traits::AudioChunk {
                    pcm: vec![2u8; 4410 * 4],
                    sample_rate: 44_100,
                    channels: 2,
                    spatial: None,
                    scene: None,
                })
            },
        ));
        let voice_out = Arc::new(VoiceOutPipeline::from_config(
            crate::outputs::voice::voice_out::VoiceOutConfig {
                output_bus: bus.clone(),
                tts: Some(mock_tts),
                sink: Arc::new(crate::drivers::waveout_sink::NullAudioSink::new()),
                ref_audio_path: "ref.wav".into(),
                voice_dir: String::new(),
                project_root: None,
                head_pose: None,
                emit_bus_replies: false,
                sleep_ambience: None,
                speak_enabled: Arc::new(AtomicBool::new(true)),
                rt_handle: rt.handle().clone(),
            },
        ));
        // Stream chunk-by-chunk across the body -> voice -> voice_kana boundary.
        let split1 = target_raw.find(r#","voice":"#).unwrap();
        let split2 = target_raw.find(r#","voice_kana":"#).unwrap();
        let brain_rec = Arc::new(VocalScriptedBrain {
            stream_chunks: vec![
                target_raw[..split1].to_string(),
                target_raw[split1..split2].to_string(),
                target_raw[split2..].to_string(),
            ],
            seen_subtitles: Mutex::new(Vec::new()),
        });
        let brain: Arc<dyn BrainClient> = Arc::clone(&brain_rec) as Arc<dyn BrainClient>;
        let cm = Arc::new(ContinuousMind::with_client(
            Arc::clone(&mind),
            brain,
            Arc::clone(&voice_out),
            bus.clone(),
            rt.handle().clone(),
        ));
        set_test_ui_lang(&cm, Lang::Zh);
        cm.post_turn.set_sync_mode(true);

        let mut opts = UserInputOptions::default();
        opts.voice = true;
        opts.input_kind = InputKind::Voice;
        opts.double_beat = Some(false);
        let outcome = cm.handle_user_input("when?", opts).unwrap();
        assert!(!outcome.interrupted);

        let dl = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while voice_out.is_speaking() && std::time::Instant::now() < dl {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        let calls = tts_captured.lock().clone();
        assert_eq!(calls.len(), 1, "expected 1 TTS call: {calls:?}");
        assert_eq!(calls[0]["text"], json!(kana_voice), "TTS must synthesize voice_kana");
        assert_eq!(calls[0]["motion"]["tone"], json!("breathy"), "pre-utterance body.tone must be applied before first TTS clause");
        assert_eq!(calls[0]["motion"]["mood"], json!("warm"), "pre-utterance body.mood must be applied");
        assert_eq!(calls[0]["motion"]["pace"], json!("slow"), "pre-utterance body.pace must be applied");
        assert_eq!(calls[0]["motion"]["whisper_tail"], json!(true), "pre-utterance body.whisper_tail must be applied");
        assert!(calls[0]["motion"]["sustained_emotions"].is_object(), "sustained DB emotion map must be attached");
        assert_eq!(calls[0]["motion"]["text_normalization"], json!(false), "voice_kana must disable text_normalization");
        // P1-2: body.mood ("warm") must NOT overwrite opts.emotion (sustained control.tts_emotion).
        assert_ne!(calls[0]["emotion"], json!("warm"), "body.mood must not overwrite opts.emotion");
        // P1-4: turn.context["her_lang"] must propagate text_lang="ja" to TTS.
        assert_eq!(calls[0]["text_lang"], json!("ja"), "her_lang must propagate to TTS text_lang");

        let sub_inputs = brain_rec.seen_subtitles.lock().clone();
        assert_eq!(sub_inputs.len(), 1);
        assert!(
            sub_inputs[0].contains(&kanji_voice),
            "subtitle_call must receive original kanji voice verbatim: {}",
            sub_inputs[0]
        );
        assert!(
            !sub_inputs[0].contains(&kana_voice),
            "subtitle_call must NOT receive kana override"
        );

        // P1-3: JA-her / JA-his uses `voice` + optional `voice_kana` with ZERO subtitle_call!
        set_test_ui_lang(&cm, Lang::Ja);
        let mut opts_ja_ja = UserInputOptions::default();
        opts_ja_ja.voice = true;
        opts_ja_ja.input_kind = InputKind::Voice;
        opts_ja_ja.double_beat = Some(false);
        let outcome_ja = cm.handle_user_input("when?", opts_ja_ja).unwrap();
        assert!(!outcome_ja.interrupted);
        assert_eq!(outcome_ja.reply, kanji_voice);
        assert_eq!(
            brain_rec.seen_subtitles.lock().len(),
            1,
            "P1-3: JA-her / JA-his must NOT invoke subtitle_call"
        );

        bus.stop();
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn contract_redlines_single_foley_owner_and_error_sfx_cancel() {
    struct RawJsonBrain {
        raw: Mutex<String>,
    }
    impl BrainClient for RawJsonBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_piece: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            on_piece(&self.raw.lock().clone());
            Ok(())
        }
        fn adapter_call(&self, _req: &AuxRequest, _cancel: &AtomicBool) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(&self, _req: &AuxRequest, _cancel: &AtomicBool) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }

    let rt = tokio::runtime::Runtime::new().unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_cm_redline_foley_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    {
        let mind = make_test_mind(&tmp, "char_rl", "Aoi");
        let _ = mind.db.add_event("user", "hi", "user", Some(unix_now() - 10.0), serde_json::Map::new());
        let bus = OutputBus::new();
        let tts_captured = Arc::new(Mutex::new(Vec::<Value>::new()));
        let tts_cb = Arc::clone(&tts_captured);
        let mock_tts = crate::models::tts_zonos3::TTSClient::with_mock(Arc::new(
            move |payload, _cancel, emit| {
                tts_cb.lock().push(payload.clone());
                emit(crate::models::traits::AudioChunk {
                    pcm: vec![2u8; 1024],
                    sample_rate: 44_100,
                    channels: 2,
                    spatial: None,
                    scene: None,
                })
            },
        ));
        let voice_out = Arc::new(VoiceOutPipeline::from_config(
            crate::outputs::voice::voice_out::VoiceOutConfig {
                output_bus: bus.clone(),
                tts: Some(mock_tts),
                sink: Arc::new(crate::drivers::waveout_sink::NullAudioSink::new()),
                ref_audio_path: "ref.wav".into(),
                voice_dir: String::new(),
                project_root: None,
                head_pose: None,
                emit_bus_replies: false,
                sleep_ambience: None,
                speak_enabled: Arc::new(AtomicBool::new(true)),
                rt_handle: rt.handle().clone(),
            },
        ));
        let brain_rec = Arc::new(RawJsonBrain {
            raw: Mutex::new(
                r#"{"inner_thought":"daily check","body":{"hand":"waist"},"voice":"hi"}"#.into(),
            ),
        });
        // Construct ClingingBreathPlayer up front via single-pass immutable ContinuousMindExtras.
        let cb = Arc::new(ClingingBreathPlayer::new(
            crate::outputs::voice::companionship_beds::ClingingBreathConfig {
                sink: Arc::new(crate::drivers::waveout_sink::NullAudioSink::new()),
                assets: crate::outputs::voice::FoleyAssetPool::empty(),
                state_provider: Arc::new(
                    crate::outputs::voice::companionship_beds::ClingingBreathContext::default,
                ),
                sidechain: None,
                room_tone_enabled: false,
            },
        ));
        let cm = ContinuousMind::with_client_and_extras(ContinuousMindClientConfig {
            mind: Arc::clone(&mind),
            brain: Arc::clone(&brain_rec) as Arc<dyn BrainClient>,
            voice_out: Arc::clone(&voice_out),
            output_bus: bus.clone(),
            rt_handle: rt.handle().clone(),
            extras: ContinuousMindExtras {
                clinging_breath: Some(Arc::clone(&cb)),
                ..Default::default()
            },
        });
        set_test_ui_lang(&cm, Lang::En);
        cm.post_turn.set_sync_mode(true);

        // 1. P1-4 + P1-2: Live SpeechContract rejects physical hand="waist" on daily SpatialCompanion AND legacy post-utterance body!
        let mut opts = UserInputOptions::default();
        opts.voice = true;
        opts.double_beat = Some(false);
        assert!(
            cm.handle_user_input("hello", opts.clone()).is_err(),
            "daily SpatialCompanion must reject physical body.hand=waist at live decode"
        );
        *brain_rec.raw.lock() =
            r#"{"inner_thought":"legacy","voice":"hi","body":{"head":"leaning"}}"#.into();
        assert!(
            cm.handle_user_input("hello", opts.clone()).is_err(),
            "P1-4: live SpeechContract must reject legacy post-utterance body on Single beat"
        );

        // 2. P1-5: When audio_intimate is active and ClingingBreathPlayer owns pre-utterance body SFX,
        //    `opts.motion["actions"]` MUST be stripped to `[]` so VoiceRenderer never double-plays foley!
        cm.world.set_sense_value(
            SenseSlotId::IntimatePhase,
            wife_mind::slots::SlotValue::IntimatePhase {
                phase: wife_mind::slots::IntimacyPhaseKind::Mutual,
                experience: wife_mind::slots::ExperienceLevel::L2,
            },
            unix_now(),
        );
        *brain_rec.raw.lock() =
            r#"{"inner_thought":"close","body":{"head":"ear","oral":"kiss_ear","tone":"breathy"},"voice":"stay close."}"#.into();
        let ok = cm.handle_user_input("come closer", opts.clone()).expect("audio_intimate turn succeeds");
        assert!(!ok.interrupted);
        let dl = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while voice_out.is_speaking() && std::time::Instant::now() < dl {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let calls = tts_captured.lock().clone();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0]["motion"]["actions"],
            json!([]),
            "P1-5: one-shot actions must be stripped from opts.motion once ClingingBreathPlayer owns pre-utterance SFX"
        );

        // 3. P1-5: When decode fails AFTER DecoderEvent::Body enqueued SFX, cancel_body_sfx MUST clear pending SFX!
        cb.cancel_body_sfx();
        let dummy_plan = cm.state.lock().presence.apply_plan(&BodyPlanInput::default(), true).unwrap();
        let gen_before = cb.enqueue_body_sfx(dummy_plan.clone(), None, TurnRoute::default());
        *brain_rec.raw.lock() =
            r#"{"inner_thought":"broken","body":{"head":"ear","oral":"kiss_ear"},"voice":"unclosed"#.into();
        assert!(cm.handle_user_input("broken", opts).is_err());
        let gen_after = cb.enqueue_body_sfx(dummy_plan, None, TurnRoute::default());
        assert!(
            gen_after >= gen_before + 3,
            "P1-5: body enqueue + error cancel_body_sfx must advance sfx_generation fence (before={gen_before}, after={gen_after})"
        );

        bus.stop();
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn card_compile_reload_preserves_expected_owner_in_handle_input_for() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let ws = wife_core::TestWorkspace::new("cm_card_compile_owner");
    let root = ws.path();
    let chars_dir = root.join("data").join("characters");
    let created = crate::mind_loop::characters::create_character(
        crate::mind_loop::characters::CreateCharacterRequest {
            characters_dir: &chars_dir,
            project_root: &root,
            name: "Aoi",
            husband_address: "you",
            primary_language: "ja",
            character_profile: "Calm and warm",
            scenario: "Quiet chats together",
        },
    )
    .unwrap();
    let mut cfg = wife_core::config::WifeConfig::load(&root, None).unwrap();
    let character =
        crate::mind_loop::characters::switch_character(&mut cfg, &created.dir).unwrap();
    let db = Arc::new(Database::open(character.db_path()).unwrap());
    let tz = FixedOffset::east_opt(0).unwrap();
    let emotions = Arc::new(Emotions::new(
        Arc::clone(&db),
        Arc::new(|| false),
        Arc::new(wife_mind::emotions::Leanings::default),
    ));
    let memory = Arc::new(wife_mind::memory::Memory::new(Arc::clone(&db), None, false));
    let threads = Arc::new(wife_mind::threads::Threads::new(Arc::clone(&db), 0));
    let mind = Arc::new(Mind {
        character,
        db: Arc::clone(&db),
        policy: Arc::new(wife_mind::policy::PolicyAuthority::default()),
        memory,
        emotions,
        threads,
        tz,
    });

    struct CompileAndSpeakBrain;
    impl BrainClient for CompileAndSpeakBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_piece: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            on_piece(r#"{"inner_thought":"warm","voice":"hello there."}"#);
            Ok(())
        }
        fn adapter_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok(r#"{"intent":"other","note_kind":"none","action_need":"none"}"#.into())
        }
        fn base_call(
            &self,
            req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            if req.task_id == "onboarding" {
                let mut exprs = serde_json::Map::new();
                for f in wife_mind::emotions::FeelingId::ALL {
                    exprs.insert(
                        f.as_str().to_string(),
                        json!(format!("natural {} reaction", f.as_str())),
                    );
                }
                return Ok(json!({
                    "scenario": "Quiet daily talks together.",
                    "summary": "Calm, warm companion.",
                    "initial_address": "you",
                    "intimate_address": "darling",
                    "baseline_feeling": "relaxed",
                    "emotion_leanings": { "relaxed": 1.2, "aroused": 1.1 },
                    "tags": {
                        "personality": ["calm", "attentive"],
                        "speech": ["short", "natural"],
                        "fillers": ["mm", "hey"],
                        "catchphrases": ["right here"],
                        "expressions": Value::Object(exprs)
                    },
                    "self": ["enjoys quiet evenings", "remembers small details"],
                    "backchannel_lines": ["mm", "yeah", "listening"]
                })
                .to_string());
            }
            Ok(r#"{"subtitle":"hello there."}"#.into())
        }
    }

    let bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(
        crate::outputs::voice::voice_out::VoiceOutConfig {
            output_bus: bus.clone(),
            tts: None,
            sink: Arc::new(crate::drivers::waveout_sink::NullAudioSink::new()),
            ref_audio_path: String::new(),
            voice_dir: String::new(),
            project_root: None,
            head_pose: None,
            emit_bus_replies: false,
            sleep_ambience: None,
            speak_enabled: Arc::new(AtomicBool::new(false)),
            rt_handle: rt.handle().clone(),
        },
    ));
    let cm = ContinuousMind::with_client(
        Arc::clone(&mind),
        Arc::new(CompileAndSpeakBrain),
        voice_out,
        bus.clone(),
        rt.handle().clone(),
    );
    set_test_ui_lang(&cm, Lang::En);
    cm.post_turn.set_sync_mode(true);

    // Snapshot owner BEFORE handle_input_for (matching wife-app main.rs on_send_text).
    let owner_before_compile = cm.active_mind();
    assert_eq!(owner_before_compile.character.profile["needs_card_compile"], json!(true));

    let mut opts = UserInputOptions::default();
    opts.voice = false;
    opts.double_beat = Some(false);
    let outcome = cm
        .handle_input_for("hi", opts.clone(), Some(&owner_before_compile))
        .expect("in-place card compile reload must not invalidate same-character owner");
    assert!(!outcome.reply.is_empty());

    // Verify card compiled & reloaded in place into a new Arc<Mind> sharing the same DB.
    let active_after = cm.active_mind();
    assert!(!Arc::ptr_eq(&owner_before_compile, &active_after));
    assert!(Arc::ptr_eq(&owner_before_compile.db, &active_after.db));
    assert_eq!(active_after.character.profile["needs_card_compile"], json!(false));

    // A genuine character switch (fresh Database instance even with same character id) MUST still be rejected.
    let fresh_db = Arc::new(Database::open(active_after.character.db_path()).unwrap());
    let switched_owner = Arc::new(Mind {
        character: active_after.character.clone(),
        db: fresh_db,
        policy: Arc::clone(&active_after.policy),
        memory: Arc::clone(&active_after.memory),
        emotions: Arc::clone(&active_after.emotions),
        threads: Arc::clone(&active_after.threads),
        tz,
    });
    assert!(
        cm.handle_input_for("stale", opts, Some(&switched_owner)).is_err(),
        "different Database instance must still be rejected as stale owner"
    );

    bus.stop();
}

#[test]
fn p0_3_rejected_playback_does_not_commit_shared_experience_or_care() {
    struct RejectSink;
    impl crate::drivers::waveout_sink::AudioSink for RejectSink {
        fn play_chunk(&self, _: &AudioChunk, _: &AtomicBool) -> anyhow::Result<bool> {
            Ok(false)
        }
        fn stop(&self) {}
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_p0_3_reject_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp, "char_voice", "Aoi");
    let bus = OutputBus::new();
    let mock = TTSClient::with_mock(Arc::new(|_, _, send| {
        send(AudioChunk {
            pcm: vec![1u8; 4096],
            sample_rate: 24000,
            channels: 1,
            spatial: None,
            scene: None,
        })
    }));
    let voice = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: Some(mock),
        sink: Arc::new(RejectSink),
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    }));
    struct DualModeMockBrain(std::sync::atomic::AtomicUsize);
    impl BrainClient for DualModeMockBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_piece: &mut dyn FnMut(&str),
        ) -> Result<(), String> {
            let idx = self.0.fetch_add(1, Ordering::AcqRel);
            if idx == 0 {
                on_piece(r#"{"inner_thought":"ok","voice":"Hello."}"#);
            } else {
                on_piece(r#"{"interpretation":"ok","inner_thought":"care","voice":"Take care."}"#);
            }
            Ok(())
        }
        fn adapter_call(&self, _: &AuxRequest, _: &AtomicBool) -> Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(&self, _: &AuxRequest, _: &AtomicBool) -> Result<String, String> {
            Ok("{}".into())
        }
    }
    let brain = Arc::new(DualModeMockBrain(std::sync::atomic::AtomicUsize::new(0)));
    let cm = ContinuousMind::with_client(
        mind.clone(),
        brain,
        voice.clone(),
        bus.clone(),
        rt.handle().clone(),
    );
    set_test_ui_lang(&cm, Lang::Ja);

    // Seed a pinned daily care item that must remain unconsumed if playback fails.
    let now = unix_now();
    let tz_offset = mind.tz.local_minus_utc();
    let care_eid = mind
        .db
        .add_event("user", "My head hurts today.", "master", Some(now), serde_json::Map::new())
        .unwrap();
    daily_slices::record_user(&mind.db, Some(&mind.memory), care_eid, "Headache", tz_offset);
    daily_slices::apply_attention(&mind.db, care_eid, true, &[], tz_offset);
    let care = daily_slices::peek_pending_care_followup(&mind.db, now, tz_offset, 0)
        .expect("pinned care should be pending before playback");

    // 1. User voiced turn with rejected sink: never reports "played", never writes self or epoch.
    let opts = UserInputOptions {
        voice: true,
        input_kind: InputKind::Voice,
        double_beat: Some(false),
        ..Default::default()
    };
    let outcome = cm.handle_user_input("test", opts).unwrap();
    let channel = voice.playback(outcome.turn_id).expect("voiced").lock().completion();
    let status = channel.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
    let self_count = mind.db.events(Some(&["self"]), 0, 0.0, 10, None).len();
    let epoch_count = cm.state.lock().epoch.turns.len();
    assert_ne!(status, "full");
    assert_ne!(outcome.played, "played");
    assert_eq!(self_count, 0, "rejected audio must not create a self event");
    assert_eq!(epoch_count, 0, "rejected audio must not append to context epoch");

    // 2. Proactive care turn with rejected sink: pinned_care must remain unconsumed for retry.
    let care_out = cm
        .run_proactive_turn_internal(ProactiveTurnRequest {
            beat_mode: BeatMode::Proactive,
            trigger_note: care.text.clone(),
            reason: "pinned_care".into(),
            voice: true,
            pending_care: Some(care),
            ..Default::default()
        })
        .unwrap();
    let care_ch = voice
        .playback(care_out.turn_id)
        .expect("care voiced")
        .lock()
        .completion();
    let care_status = care_ch.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
    assert_ne!(care_status, "full");
    assert!(
        daily_slices::peek_pending_care_followup(&mind.db, now + 10.0, tz_offset, 0).is_some(),
        "failed care playback must NOT consume pinned_care follow-up"
    );

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn p0_3_remote_receipt_promotes_once_and_never_regresses() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_p0_3_remote_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp, "char_remote", "Aoi");
    let bus = OutputBus::new();
    struct ForwardOnlySink;
    impl crate::drivers::waveout_sink::AudioSink for ForwardOnlySink {
        fn play_chunk(&self, _: &AudioChunk, _: &AtomicBool) -> anyhow::Result<bool> {
            Ok(true)
        }
        fn play_for(
            &self,
            _: &AudioChunk,
            _: &AtomicBool,
            _: i64,
            _: &TurnRoute,
        ) -> anyhow::Result<crate::models::traits::Delivery> {
            Ok(crate::models::traits::Delivery::Forwarded)
        }
        fn drain(&self, _: i64, _: &AtomicBool) -> crate::models::traits::Delivery {
            crate::models::traits::Delivery::Forwarded
        }
        fn stop(&self) {}
    }
    let mock = TTSClient::with_mock(Arc::new(|_, _, send| {
        send(AudioChunk {
            pcm: vec![1u8; 4096],
            sample_rate: 24000,
            channels: 1,
            spatial: None,
            scene: None,
        })
    }));
    let voice = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: Some(mock),
        sink: Arc::new(ForwardOnlySink),
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    }));
    let brain = Arc::new(RecordingFollowBeatBrain {
        reply_json: r#"{"inner_thought":"ok","voice":"Forwarded line."}"#.to_string(),
        delivered_commits: Mutex::new(Vec::new()),
    });
    let cm = ContinuousMind::with_client(
        mind.clone(),
        brain,
        voice.clone(),
        bus.clone(),
        rt.handle().clone(),
    );
    set_test_ui_lang(&cm, Lang::Ja);

    let opts = UserInputOptions {
        voice: true,
        input_kind: InputKind::Voice,
        double_beat: Some(false),
        route: TurnRoute::new("wife-mobile", "phone-1"),
        ..Default::default()
    };
    let outcome = cm.handle_user_input("hello", opts).unwrap();
    let ch = voice.playback(outcome.turn_id).expect("voiced").lock().completion();
    let status = ch.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
    assert_eq!(status, "forwarded");
    assert_eq!(
        mind.db.events(Some(&["self"]), 0, 0.0, 10, None).len(),
        0,
        "unconfirmed forwarded audio must stay pending"
    );
    assert_eq!(cm.state.lock().epoch.turns.len(), 0);

    // Mobile confirms playback -> promotes to self and commits epoch once.
    let upgraded = cm.record_remote_playback_receipt(RemotePlaybackReceipt {
        turn_id: outcome.turn_id,
        played: true,
        samples: 2048,
        is_final: true,
    });
    assert_eq!(upgraded, Some("full"));
    assert_eq!(mind.db.events(Some(&["self"]), 0, 0.0, 10, None).len(), 1);
    assert_eq!(cm.state.lock().epoch.turns.len(), 1);

    // Late/duplicate failure receipt must NOT regress confirmed playback or duplicate epoch.
    let late = cm.record_remote_playback_receipt(RemotePlaybackReceipt {
        turn_id: outcome.turn_id,
        played: false,
        samples: 0,
        is_final: true,
    });
    assert_eq!(late, Some("full"));
    assert_eq!(mind.db.events(Some(&["self"]), 0, 0.0, 10, None).len(), 1);
    assert_eq!(cm.state.lock().epoch.turns.len(), 1);

    // Non-final partial receipt on another turn must never prematurely upgrade to full.
    let opts2 = UserInputOptions {
        voice: true,
        input_kind: InputKind::Voice,
        double_beat: Some(false),
        route: TurnRoute::new("wife-mobile", "phone-1"),
        ..Default::default()
    };
    let out2 = cm.handle_user_input("second", opts2).unwrap();
    let ch2 = voice.playback(out2.turn_id).expect("voiced").lock().completion();
    assert_eq!(ch2.recv_timeout(std::time::Duration::from_secs(5)).unwrap(), "forwarded");
    let mid = cm.record_remote_playback_receipt(RemotePlaybackReceipt {
        turn_id: out2.turn_id,
        played: true,
        samples: 512,
        is_final: false,
    });
    assert_eq!(mid, None, "non-final mobile receipt must never upgrade turn to full");
    assert_eq!(mind.db.events(Some(&["self"]), 0, 0.0, 10, None).len(), 1);

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn p0_3_due_thread_marked_asked_only_after_confirmed_delivery() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_p0_3_due_thread_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp, "char_due", "Aoi");
    let bus = OutputBus::new();

    struct SwitchableSink(AtomicBool);
    impl crate::drivers::waveout_sink::AudioSink for SwitchableSink {
        fn play_chunk(&self, _: &AudioChunk, _: &AtomicBool) -> anyhow::Result<bool> {
            Ok(self.0.load(Ordering::Acquire))
        }
        fn play_for(
            &self,
            _: &AudioChunk,
            _: &AtomicBool,
            _: i64,
            _: &TurnRoute,
        ) -> anyhow::Result<crate::models::traits::Delivery> {
            if self.0.load(Ordering::Acquire) {
                Ok(crate::models::traits::Delivery::Forwarded)
            } else {
                Ok(crate::models::traits::Delivery::Failed)
            }
        }
        fn drain(&self, _: i64, _: &AtomicBool) -> crate::models::traits::Delivery {
            if self.0.load(Ordering::Acquire) {
                crate::models::traits::Delivery::Forwarded
            } else {
                crate::models::traits::Delivery::Failed
            }
        }
        fn stop(&self) {}
    }

    let sink = Arc::new(SwitchableSink(AtomicBool::new(false)));
    let mock = TTSClient::with_mock(Arc::new(|_, _, send| {
        send(AudioChunk {
            pcm: vec![1u8; 4096],
            sample_rate: 24000,
            channels: 1,
            spatial: None,
            scene: None,
        })
    }));
    let voice = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: Some(mock),
        sink: sink.clone(),
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    }));
    let brain = Arc::new(RecordingFollowBeatBrain {
        reply_json: r#"{"interpretation":"due","inner_thought":"ask","voice":"How did the meeting go?"}"#.to_string(),
        delivered_commits: Mutex::new(Vec::new()),
    });
    let cm = ContinuousMind::with_client(
        mind.clone(),
        brain,
        voice.clone(),
        bus.clone(),
        rt.handle().clone(),
    );
    set_test_ui_lang(&cm, Lang::Ja);

    let now = unix_now();
    mind.threads.apply(
        &[json!({
            "operation": "open",
            "owner": "her",
            "summary": "job interview",
            "follow_up_at": now - 600.0
        })],
        None,
        Some(now - 3600.0),
    );
    let due_initial = mind.threads.due(Some(now), true);
    assert_eq!(due_initial.len(), 1);
    let tid = due_initial[0].id;

    // 1. Rejected playback must NOT mark the thread as asked.
    let fail_out = cm
        .run_proactive_turn_internal(ProactiveTurnRequest {
            beat_mode: BeatMode::Proactive,
            trigger_note: "due interview".into(),
            reason: "due_thread".into(),
            voice: true,
            due_thread_id: Some(tid),
            ..Default::default()
        })
        .unwrap();
    let fail_ch = voice.playback(fail_out.turn_id).expect("voiced").lock().completion();
    assert_eq!(fail_ch.recv_timeout(std::time::Duration::from_secs(5)).unwrap(), "failed");
    assert_eq!(
        mind.threads.due(Some(now + 10.0), true).len(),
        1,
        "failed due_thread audio must not mark_asked"
    );

    // 2. Forwarded audio stays un-asked until remote confirmation arrives.
    sink.0.store(true, Ordering::Release);
    let fwd_out = cm
        .run_proactive_turn_internal(ProactiveTurnRequest {
            beat_mode: BeatMode::Proactive,
            trigger_note: "due interview".into(),
            reason: "due_thread".into(),
            voice: true,
            due_thread_id: Some(tid),
            route: TurnRoute::new("wife-mobile", "phone-1").into(),
            ..Default::default()
        })
        .unwrap();
    let fwd_ch = voice.playback(fwd_out.turn_id).expect("voiced").lock().completion();
    assert_eq!(fwd_ch.recv_timeout(std::time::Duration::from_secs(5)).unwrap(), "forwarded");
    assert_eq!(
        mind.threads.due(Some(now + 10.0), true).len(),
        1,
        "unconfirmed forwarded due_thread must not mark_asked yet"
    );

    // 3. Final remote playback confirmation marks the thread as asked.
    let status = cm.record_remote_playback_receipt(RemotePlaybackReceipt {
        turn_id: fwd_out.turn_id,
        played: true,
        samples: 2048,
        is_final: true,
    });
    assert_eq!(status, Some("full"));
    assert!(
        mind.threads.due(Some(now + 10.0), true).is_empty(),
        "confirmed due_thread playback must call mark_asked"
    );

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn p1_2_async_delivery_commit_during_turn2_prep_never_loses_turn1_epoch() {
    struct BarrierEmbedder {
        armed: AtomicBool,
        entered_tx: Mutex<Option<std_mpsc::Sender<()>>>,
        release_rx: Mutex<Option<std_mpsc::Receiver<()>>>,
    }
    impl crate::models::traits::MultimodalEmbedder for BarrierEmbedder {
        fn embed_texts(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
            if self.armed.swap(false, Ordering::AcqRel) {
                if let Some(tx) = self.entered_tx.lock().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.release_rx.lock().take() {
                    let _ = rx.recv_timeout(std::time::Duration::from_secs(5));
                }
            }
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        }
        fn embed_image_rgb(&self, _: &RgbFrame) -> anyhow::Result<Vec<f32>> {
            Ok(vec![1.0, 0.0])
        }
    }
    struct ForwardOnlySink;
    impl crate::drivers::waveout_sink::AudioSink for ForwardOnlySink {
        fn play_chunk(&self, _: &AudioChunk, _: &AtomicBool) -> anyhow::Result<bool> {
            Ok(true)
        }
        fn play_for(
            &self,
            _: &AudioChunk,
            _: &AtomicBool,
            _: i64,
            _: &TurnRoute,
        ) -> anyhow::Result<crate::models::traits::Delivery> {
            Ok(crate::models::traits::Delivery::Forwarded)
        }
        fn drain(&self, _: i64, _: &AtomicBool) -> crate::models::traits::Delivery {
            crate::models::traits::Delivery::Forwarded
        }
        fn stop(&self) {}
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_p1_2_epoch_race_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp, "char_race", "Aoi");
    let bus = OutputBus::new();
    let mock = TTSClient::with_mock(Arc::new(|_, _, send| {
        send(AudioChunk {
            pcm: vec![1u8; 4096],
            sample_rate: 24000,
            channels: 1,
            spatial: None,
            scene: None,
        })
    }));
    let voice = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: Some(mock),
        sink: Arc::new(ForwardOnlySink),
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    }));
    let brain = Arc::new(RecordingFollowBeatBrain {
        reply_json: r#"{"inner_thought":"ok","voice":"Reply line."}"#.to_string(),
        delivered_commits: Mutex::new(Vec::new()),
    });
    let (entered_tx, entered_rx) = std_mpsc::channel();
    let (release_tx, release_rx) = std_mpsc::channel();
    let embedder = Arc::new(BarrierEmbedder {
        armed: AtomicBool::new(false),
        entered_tx: Mutex::new(Some(entered_tx)),
        release_rx: Mutex::new(Some(release_rx)),
    });
    let world = Arc::new(LiveWorld::new());
    let policy = Arc::new(PolicyAuthority::new(
        Default::default(),
        CharacterPolicyOverrides::from_store(mind.db.as_ref()),
    ));
    let affective = Arc::new(AffectiveKernel::new(
        Arc::clone(&world),
        brain.clone() as Arc<dyn BrainClient>,
    ));
    let proactive_arbiter = Arc::new(ProactiveArbiter::new(
        Arc::clone(&policy),
        Arc::clone(&world),
        60.0,
    ));
    let sub = Arc::new(SubconsciousAttention::new(
        Arc::clone(&world),
        Arc::clone(&affective),
        Some(embedder.clone() as Arc<dyn crate::models::traits::MultimodalEmbedder>),
        None,
    ));
    let tool_ctx = ToolContext::default();
    let tools = Arc::new(ToolDispatcher::new(tool_ctx));
    let tool_registry = Arc::new(ToolRegistry::new(tools, Arc::clone(&policy)));
    let cm = Arc::new(ContinuousMind::new(ContinuousMindConfig {
        mind: mind.clone(),
        brain: brain.clone() as Arc<dyn BrainClient>,
        world: Arc::clone(&world),
        policy,
        affective,
        proactive_arbiter,
        subconscious: sub,
        output_bus: bus.clone(),
        voice_out: voice.clone(),
        tool_registry,
        rt_handle: rt.handle().clone(),
        extras: ContinuousMindExtras::default(),
    }));
    set_test_ui_lang(&cm, Lang::Ja);

    // Turn 1: voiced forwarded turn (pending remote receipt, epoch still empty).
    let out1 = cm
        .handle_user_input(
            "turn one",
            UserInputOptions {
                voice: true,
                input_kind: InputKind::Voice,
                double_beat: Some(false),
                route: TurnRoute::new("wife-mobile", "phone-1"),
                ..Default::default()
            },
        )
        .unwrap();
    let ch1 = voice.playback(out1.turn_id).expect("voiced").lock().completion();
    assert_eq!(ch1.recv_timeout(std::time::Duration::from_secs(5)).unwrap(), "forwarded");
    assert_eq!(cm.state.lock().epoch.turns.len(), 0);

    // Arm barrier inside ExternalAttention::select during Turn 2's off-lock preparation.
    embedder.armed.store(true, Ordering::Release);
    let cm_t2 = Arc::clone(&cm);
    let t2 = std::thread::spawn(move || {
        cm_t2
            .handle_user_input(
                "turn two",
                UserInputOptions {
                    voice: false,
                    double_beat: Some(false),
                    route: TurnRoute::new("wife-mobile", "phone-1"),
                    ..Default::default()
                },
            )
            .unwrap()
    });
    entered_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("Turn 2 must enter off-lock ExternalAttention preparation");

    // While Turn 2 is paused outside self.state.lock(), settle Turn 1 asynchronously!
    let status1 = cm.record_remote_playback_receipt(RemotePlaybackReceipt {
        turn_id: out1.turn_id,
        played: true,
        samples: 2048,
        is_final: true,
    });
    assert_eq!(status1, Some("full"));
    assert_eq!(cm.state.lock().epoch.turns.len(), 1);

    // Release Turn 2 to finish preparing and commit: Turn 1 must NOT be overwritten!
    let _ = release_tx.send(());
    let _out2 = t2.join().unwrap();
    let turns = &cm.state.lock().epoch.turns;
    assert_eq!(
        turns.len(),
        2,
        "Turn 2 off-lock preparation must preserve Turn 1's concurrent async epoch commit"
    );

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn p1_2_set_context_tier_during_offlock_prep_is_never_overwritten() {
    struct TierBarrierEmbedder {
        armed: AtomicBool,
        entered_tx: Mutex<Option<std_mpsc::Sender<()>>>,
        release_rx: Mutex<Option<std_mpsc::Receiver<()>>>,
    }
    impl crate::models::traits::MultimodalEmbedder for TierBarrierEmbedder {
        fn embed_texts(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
            if self.armed.swap(false, Ordering::AcqRel) {
                if let Some(tx) = self.entered_tx.lock().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.release_rx.lock().take() {
                    let _ = rx.recv_timeout(std::time::Duration::from_secs(5));
                }
            }
            Ok(texts.iter().map(|_| vec![1.0, 0.0]).collect())
        }
        fn embed_image_rgb(&self, _: &RgbFrame) -> anyhow::Result<Vec<f32>> {
            Ok(vec![1.0, 0.0])
        }
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_p1_2_tier_race_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp, "char_tier", "Aoi");
    let bus = OutputBus::new();
    let voice = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let brain = Arc::new(RecordingFollowBeatBrain {
        reply_json: r#"{"inner_thought":"ok","voice":"Tier safe."}"#.to_string(),
        delivered_commits: Mutex::new(Vec::new()),
    });
    let (entered_tx, entered_rx) = std_mpsc::channel();
    let (release_tx, release_rx) = std_mpsc::channel();
    let embedder = Arc::new(TierBarrierEmbedder {
        armed: AtomicBool::new(true),
        entered_tx: Mutex::new(Some(entered_tx)),
        release_rx: Mutex::new(Some(release_rx)),
    });
    let world = Arc::new(LiveWorld::new());
    let policy = Arc::new(PolicyAuthority::new(
        Default::default(),
        CharacterPolicyOverrides::from_store(mind.db.as_ref()),
    ));
    let affective = Arc::new(AffectiveKernel::new(
        Arc::clone(&world),
        brain.clone() as Arc<dyn BrainClient>,
    ));
    let proactive_arbiter = Arc::new(ProactiveArbiter::new(
        Arc::clone(&policy),
        Arc::clone(&world),
        60.0,
    ));
    let sub = Arc::new(SubconsciousAttention::new(
        Arc::clone(&world),
        Arc::clone(&affective),
        Some(embedder.clone() as Arc<dyn crate::models::traits::MultimodalEmbedder>),
        None,
    ));
    let tool_ctx = ToolContext::default();
    let tools = Arc::new(ToolDispatcher::new(tool_ctx));
    let tool_registry = Arc::new(ToolRegistry::new(tools, Arc::clone(&policy)));
    let cm = Arc::new(ContinuousMind::new(ContinuousMindConfig {
        mind: mind.clone(),
        brain: brain.clone() as Arc<dyn BrainClient>,
        world: Arc::clone(&world),
        policy,
        affective,
        proactive_arbiter,
        subconscious: sub,
        output_bus: bus.clone(),
        voice_out: voice,
        tool_registry,
        rt_handle: rt.handle().clone(),
        extras: ContinuousMindExtras::default(),
    }));
    set_test_ui_lang(&cm, Lang::Ja);
    assert_eq!(cm.context_tier(), ContextTier::Daily131K);

    let cm_turn = Arc::clone(&cm);
    let worker = std::thread::spawn(move || {
        cm_turn
            .handle_user_input(
                "tier switch check",
                UserInputOptions {
                    voice: false,
                    double_beat: Some(false),
                    ..Default::default()
                },
            )
            .unwrap()
    });
    entered_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("turn must enter off-lock ExternalAttention preparation");

    // Trigger async VRAM tier switch while turn is preparing outside self.state.lock().
    cm.apply_context_tier(true);
    assert_eq!(cm.context_tier(), ContextTier::Game32K);

    let _ = release_tx.send(());
    let _outcome = worker.join().unwrap();
    assert_eq!(
        cm.context_tier(),
        ContextTier::Game32K,
        "off-lock turn preparation must not overwrite concurrent set_context_tier update"
    );

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn p1_2_final_voice_queue_delivers_reliably_and_drops_stale_epoch() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_p1_2_voice_q_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind_a = make_test_mind(&tmp.join("a"), "char_a", "Aoi");
    let mind_b = make_test_mind(&tmp.join("b"), "char_b", "Rei");
    let bus = OutputBus::new();
    let voice = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let brain = Arc::new(RecordingFollowBeatBrain {
        reply_json: r#"{"inner_thought":"ok","voice":"Heard you."}"#.to_string(),
        delivered_commits: Mutex::new(Vec::new()),
    });
    let cm = Arc::new(ContinuousMind::with_client(
        mind_a.clone(),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        Arc::clone(&voice),
        bus.clone(),
        rt.handle().clone(),
    ));
    set_test_ui_lang(&cm, Lang::Ja);
    let world = cm.world();
    let sub = cm.subconscious();
    let pump = crate::mind_loop::schedulers::SubconsciousPump::start(
        Arc::clone(&world),
        Arc::clone(sub),
        Arc::clone(&cm),
        rt.handle(),
    );

    let owner_a = cm.activation();
    world.emit_owned(
        Arc::clone(&owner_a),
        crate::senses::world_state::SensoryPulse::UserVoice {
            timing: None,
            text: "first voice line".into(),
            alt_hint: String::new(),
            prosody: String::new(),
            route: TurnRoute::default(),
            at: unix_now(),
        },
    );
    let dl = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while mind_a.db.events(Some(&["user"]), 0, 0.0, 10, None).is_empty()
        && std::time::Instant::now() < dl
    {
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    assert_eq!(mind_a.db.events(Some(&["user"]), 0, 0.0, 10, None).len(), 1);

    // Switch A -> B -> A via fresh immutable sessions: epoch advances monotonically; stale owner_a pulses are dropped.
    let epoch_a1 = owner_a.character_activation_epoch;
    let cm_b = Arc::new(ContinuousMind::with_client(
        mind_b.clone(),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        Arc::clone(&voice),
        bus.clone(),
        rt.handle().clone(),
    ));
    let epoch_b = cm_b.activation().character_activation_epoch;
    let cm_a2 = Arc::new(ContinuousMind::with_client(
        mind_a.clone(),
        Arc::clone(&brain) as Arc<dyn BrainClient>,
        Arc::clone(&voice),
        bus.clone(),
        rt.handle().clone(),
    ));
    let epoch_a2 = cm_a2.activation().character_activation_epoch;
    assert!(epoch_a1 < epoch_b && epoch_b < epoch_a2);
    let pump_a2 = crate::mind_loop::schedulers::SubconsciousPump::start(
        Arc::clone(cm_a2.world()),
        Arc::clone(cm_a2.subconscious()),
        Arc::clone(&cm_a2),
        rt.handle(),
    );

    cm_a2.world().emit_owned(
        owner_a,
        crate::senses::world_state::SensoryPulse::UserVoice {
            timing: None,
            text: "stale voice from old A".into(),
            alt_hint: String::new(),
            prosody: String::new(),
            route: TurnRoute::default(),
            at: unix_now(),
        },
    );
    std::thread::sleep(std::time::Duration::from_millis(120));
    assert_eq!(
        mind_a.db.events(Some(&["user"]), 0, 0.0, 10, None).len(),
        1,
        "stale activation voice pulse must be dropped after A -> B -> A"
    );

    pump_a2.stop();

    pump.stop();
    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn arch7_stage1_speculative_prefill_uses_hot_recall_without_db_mutation() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_arch7_hot_recall_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp.join("a"), "char_hot", "Aoi");
    let now = unix_now();
    let mem_id = mind
        .memory
        .remember(
            "He loves drinking matcha latte on rainy evenings.",
            "user_statement",
            None,
            Some(now - 600.0),
            Some(0.85),
        )
        .unwrap();
    assert!(mem_id > 0);

    let bus = OutputBus::new();
    let voice = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let brain = Arc::new(RecordingFollowBeatBrain {
        reply_json: r#"{"inner_thought":"ok","voice":"Warm matcha sounds nice."}"#.to_string(),
        delivered_commits: Mutex::new(Vec::new()),
    });
    let cm = Arc::new(ContinuousMind::with_client(
        mind.clone(),
        brain,
        voice,
        bus.clone(),
        rt.handle().clone(),
    ));
    set_test_ui_lang(&cm, Lang::Ja);

    let epoch = cm.activation().character_activation_epoch;
    mind.memory.rebuild_hot_index(epoch, Some(now)).unwrap();
    let rev_before = mind.db.hot_index_revision();
    let events_before = mind.db.events(None, 0, 0.0, 50, None).len();

    cm.speculative_prefill_asr_for(Some(42), "Want some matcha latte tonight?");
    let dl = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while cm.speculative_prefill_metrics().hot_recall_hits == 0
        && std::time::Instant::now() < dl
    {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        cm.speculative_prefill_metrics().hot_recall_hits,
        1,
        "Stage-1 speculative prefill must hit read-only speculative_hot_recall"
    );
    assert_eq!(
        mind.db.hot_index_revision(),
        rev_before,
        "speculative prefill must perform zero DB mutations"
    );
    assert_eq!(
        mind.db.events(None, 0, 0.0, 50, None).len(),
        events_before,
        "speculative prefill must not insert DB events"
    );

    // Atomic rollback cancels speculative state cleanly with zero side effects.
    assert!(cm.cancel_speculative_prefill(Some(42)));
    assert_eq!(cm.speculative_prefill_metrics().rolled_back, 1);
    assert_eq!(mind.db.hot_index_revision(), rev_before);

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn arch8_policy_suppressed_vocal_replan_never_sticks_mind_phase_in_replanning() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_arch8_phase_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp.join("char_a"), "char_a", "Aoi");

    // Disable proactive speech so `run_proactive_turn` exits early via `suppressed_by_policy`.
    let settings = wife_mind::policy::Settings::parse(
        serde_json::json!({ "proactive_enabled": false }),
    )
    .unwrap();
    assert!(mind.db.save_requirement(
        "disable proactive",
        None,
        Some(99.0),
        None,
        Some(&settings),
    ));
    assert!(!PreferencePolicy::from_requirements(&mind.db.active_preferences()).proactive_enabled);

    let bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let brain: Arc<dyn BrainClient> = Arc::new(FollowBeatBrain {
        reply_json: r#"{"reply":"ok","inner_thought":"ok"}"#.to_string(),
    });
    let cm = ContinuousMind::with_client(
        Arc::clone(&mind),
        brain,
        voice_out,
        bus.clone(),
        rt.handle().clone(),
    );

    let dir = cm.cerebellum().evaluate_vocal_burst(
        crate::senses::cerebellum::VocalBurstEvalInput {
            channel: wife_continuous::ChannelId::AmbientCough,
            intensity: 1.0,
            phase: MindPhase::Speaking,
            tts_speaking: true,
            should_wake_conscious: true,
            now: 100.0,
        },
    );
    assert!(dir.should_replan);
    assert!(cm.apply_continuous_directive(dir, "vocal: cough"));
    assert_eq!(
        cm.mind_phase(),
        MindPhase::Idle,
        "apply_continuous_directive must never leave an unguarded Replanning state"
    );

    let outcome = cm
        .run_proactive_turn_internal(ProactiveTurnRequest {
            beat_mode: BeatMode::Continue,
            trigger_note: "vocal: cough".into(),
            reason: "vocal: cough".into(),
            voice: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(outcome.reason, "suppressed_by_policy");
    assert_eq!(
        cm.mind_phase(),
        MindPhase::Idle,
        "policy-suppressed replan must always return MindPhase to Idle"
    );

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn arch8_zero_heard_cancelled_async_tts_rolls_back_kv_once_without_committing_epoch() {
    struct RecordingDeliveryBrain {
        commits: Mutex<Vec<(String, String)>>,
    }
    impl BrainClient for RecordingDeliveryBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            on_chunk(r#"{"reply":"ok","inner_thought":"ok"}"#);
            Ok(())
        }
        fn adapter_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn commit_delivered_text(&self, full: &str, heard: &str) {
            self.commits.lock().push((full.to_string(), heard.to_string()));
        }
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_arch8_zero_heard_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp.join("char_a"), "char_a", "Aoi");
    let rec_brain = Arc::new(RecordingDeliveryBrain {
        commits: Mutex::new(Vec::new()),
    });
    let brain_dyn: Arc<dyn BrainClient> = rec_brain.clone();
    let bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let cm = ContinuousMind::with_client(
        Arc::clone(&mind),
        Arc::clone(&brain_dyn),
        voice_out,
        bus.clone(),
        rt.handle().clone(),
    );
    let owner = cm.activation();
    let commit = PendingDeliveryCommit {
        owner: Arc::clone(&owner),
        mind: Arc::clone(&mind),
        brain: brain_dyn,
        state: Arc::clone(&cm.state),
        world: Arc::clone(&cm.world),
        policy: Arc::clone(&cm.policy),
        affective: Arc::clone(&cm.affective),
        proactive_arbiter: Arc::clone(&cm.proactive_arbiter),
        livekit_turn: None,
        epoch_counter: Arc::clone(&cm.epoch_counter),
        post_turn: cm.post_turn.clone(),
        tool_registry: Arc::clone(&cm.tool_registry),
        output_bus: cm.output_bus().clone(),
        his_lang: Lang::En,
        turn_id: 77,
        user_event_id: None,
        user_text: "tell me a story".into(),
        full_spoken: "Long unspoken sentence that never played.".into(),
        raw_stream: r#"{"voice":"Long unspoken sentence that never played."}"#.into(),
        current_user_content: "tell me a story".into(),
        emitted_revisions: Vec::new(),
        emitted_memory_ids: Vec::new(),
        surfaced_spatiotemporal: Vec::new(),
        pending_care: None,
        due_thread_id: None,
        approx_total_tokens: 64,
        is_proactive: false,
        is_addon_interaction: false,
        first_event_id: None,
        now: 1_770_000_000.0,
        progress: Mutex::new(DeliveryCommitState {
            committed_epoch: false,
            consumed_cooldowns: false,
            scheduled_post_turn: false,
            rolled_back_zero_heard: false,
            committed_len: 0,
        }),
    };

    // Call twice with empty confirmed_text + cancelled status -> idempotent single KV rollback.
    for _ in 0..2 {
        commit.apply(PlaybackSettlement {
            status: "cancelled",
            first: None,
            tail: None,
            confirmed_text: String::new(),
            chat_text: false,
        });
    }
    let calls = rec_brain.commits.lock().clone();
    assert_eq!(
        calls,
        vec![("Long unspoken sentence that never played.".to_string(), String::new())],
        "zero-heard cancelled async TTS must invoke commit_delivered_text(full, \"\") once"
    );
    assert!(
        cm.state.lock().epoch.turns.is_empty(),
        "zero-heard cancelled utterance must not commit unspoken text into epoch history"
    );
    assert!(cm.pending_interrupted_thought().is_some());

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn cerebellum_callbacks_wire_overdue_silence_and_expression_directive_to_arbiter_and_output_bus() {
    use crate::senses::cerebellum::{ExpressionDirectiveEvent, MindPhase, OverdueSilenceEvent};
    use wife_core::output_bus::{CapabilityHealth, OutputEvent, OutputId, OutputSink};

    struct AuraSpy(Mutex<Vec<(String, f32)>>);
    impl OutputSink for AuraSpy {
        fn id(&self) -> OutputId {
            OutputId::DesktopUi
        }
        fn health(&self) -> CapabilityHealth {
            CapabilityHealth::Active
        }
        fn on_event(&self, event: &OutputEvent) -> anyhow::Result<()> {
            if let OutputEvent::AuraShift { emotion, intensity } = event {
                self.0.lock().push((emotion.clone(), *intensity));
            }
            Ok(())
        }
        fn abort_turn(&self, _turn_id: i64) {}
    }

    let rt = tokio::runtime::Runtime::new().unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_cerebellum_cb_wire_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp, "cerebellum_cb_wire", "Yuki");
    let bus = OutputBus::new();
    let spy = Arc::new(AuraSpy(Mutex::new(Vec::new())));
    bus.register_sink(Arc::clone(&spy) as Arc<dyn OutputSink>);
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let brain: Arc<dyn BrainClient> = Arc::new(FollowBeatBrain {
        reply_json: r#"{"inner_thought":"ok","voice":"ok"}"#.into(),
    });
    let cm = ContinuousMind::with_client(mind, brain, voice_out, bus.clone(), rt.handle().clone());

    let handles = cm.ticker_live_handles();
    let on_overdue = handles
        .callbacks
        .on_overdue_silence
        .expect("on_overdue_silence must be wired");
    let on_dir = handles
        .callbacks
        .on_expression_directive
        .expect("on_expression_directive must be wired");

    on_overdue(OverdueSilenceEvent {
        epoch: 1,
        tick_count: 100,
        wait_elapsed_secs: 14.5,
        survival_prob: 0.12,
        overdue_surprise: 0.88,
        gdn_surprise_drift: 0.20,
    });
    assert_eq!(cm.proactive_arbiter().pending_len(), 1);
    let queued = cm.proactive_arbiter().pop_pending().unwrap();
    assert_eq!(queued.source, WakeSource::CerebellumOverdue);
    assert!(
        queued.reason.contains("overdue_silence:14.5s"),
        "telemetry reason must preserve overdue_silence details, got: {}",
        queued.reason
    );
    assert!(
        !queued.trigger_text.is_empty()
            && !queued.trigger_text.chars().any(|c| c.is_ascii_alphabetic())
            && queued.trigger_text.chars().any(|c| !c.is_ascii()),
        "ProactiveTrigger text must be pure JA with zero ASCII letters, got: {}",
        queued.trigger_text
    );

    on_dir(ExpressionDirectiveEvent {
        epoch: 1,
        tick_count: 101,
        phase: MindPhase::Speaking,
        action: wife_continuous::ExpressionAction::Pause,
        surprise_scalar: 0.64,
        gdn_surprise_drift: 0.30,
        overdue_surprise: 0.10,
    });
    let shifts = spy.0.lock().clone();
    assert_eq!(shifts.len(), 1);
    assert_eq!(shifts[0].0, "shy");
    assert!((shifts[0].1 - 0.64).abs() < 1e-4);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn r6_1_user_turn_advances_relationship_somatic_seen_at_and_unlocks_audio_intimate() {
    use wife_mind::capability::CarrierMode;
    use wife_mind::emotions::SomaticState;
    use wife_mind::relationship::RelationshipState;
    use wife_mind::slots::{ExperienceLevel, IntimacyPhaseKind, SomaticKind};

    let rt = tokio::runtime::Runtime::new().unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_r6_1_companion_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp, "r6_1", "Yuki");
    let bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    struct CompanionTestBrain;
    impl BrainClient for CompanionTestBrain {
        fn stream_turn(
            &self,
            req: &TurnRequest,
            _cancel: &AtomicBool,
            on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            let user_msg = req.input.current_user_content();
            if user_msg.contains("interpretation") {
                on_chunk(r#"{"interpretation":"checking in warmly","inner_thought":"warm","voice":"hey there"}"#);
            } else {
                on_chunk(r#"{"inner_thought":"glad he is here","voice":"welcome back"}"#);
            }
            Ok(())
        }

        fn adapter_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }

        fn base_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }

    let brain: Arc<dyn BrainClient> = Arc::new(CompanionTestBrain);
    let cm = ContinuousMind::with_client(
        Arc::clone(&mind),
        brain,
        voice_out,
        bus.clone(),
        rt.handle().clone(),
    );
    set_test_ui_lang(&cm, Lang::En);
    cm.post_turn.set_sync_mode(true);

    assert!(mind.emotions.seen_at().is_none());
    assert_eq!(RelationshipState::load(&mind.db).turn_count, 0);

    // 1. Ordinary user turn updates seen_at, RelationshipState, and SomaticState.
    let mut opts = UserInputOptions::default();
    opts.voice = false;
    cm.handle_user_input("hello again", opts.clone()).unwrap();

    assert!(mind.emotions.seen_at().is_some(), "seen_at must update on user turn");
    let rel1 = RelationshipState::load(&mind.db);
    assert_eq!(rel1.turn_count, 1);
    assert_eq!(rel1.active_days, 1);
    assert!(SomaticState::load(&mind.db).updated_at > 0.0);

    let now = unix_now();
    let policy = cm.policy_authority().snapshot().preferences.clone();
    assert_eq!(
        cm.derive_live_capabilities(&policy, now).body_gate().carrier,
        CarrierMode::SpatialCompanion
    );

    // 2. Stage >= 2 unlocks AudioIntimate independently (aroused == 0, no IntimatePhase) and advances effective_address.
    let mut rel_s2 = RelationshipState::load(&mind.db);
    rel_s2.stage = 2;
    rel_s2.warm_since = Some(now);
    rel_s2.save(&mind.db);
    assert_eq!(
        rel_s2.effective_address(&mind.character.initial_address, &mind.character.intimate_address),
        "sweetheart"
    );
    assert_eq!(
        cm.derive_live_capabilities(&policy, unix_now())
            .body_gate()
            .carrier,
        CarrierMode::AudioIntimate
    );

    // 3. IntimatePhase unlocks AudioIntimate independently at stage 0 (aroused == 0).
    rel_s2.stage = 0;
    rel_s2.save(&mind.db);
    assert_eq!(
        cm.derive_live_capabilities(&policy, unix_now())
            .body_gate()
            .carrier,
        CarrierMode::SpatialCompanion
    );
    cm.world().record_intimate_phase(
        IntimacyPhaseKind::Mutual,
        ExperienceLevel::L1,
        unix_now(),
    );
    assert_eq!(
        cm.derive_live_capabilities(&policy, unix_now())
            .body_gate()
            .carrier,
        CarrierMode::AudioIntimate
    );
    cm.world().clear_sense_slot(SenseSlotId::IntimatePhase);
    assert_eq!(
        cm.derive_live_capabilities(&policy, unix_now())
            .body_gate()
            .carrier,
        CarrierMode::SpatialCompanion
    );

    // 4. Arousal >= 0.35 unlocks AudioIntimate independently at stage 0 and populates HerSomatic(Afterglow).
    mind.emotions.feel_impulse("aroused", 0.72, 0.90, Some(unix_now()));
    cm.handle_user_input("come closer", opts).unwrap();
    let somatic = SomaticState::load(&mind.db);
    assert!(somatic.afterglow >= 0.15, "afterglow should be populated");
    assert_eq!(
        cm.world().get_sense_value(SenseSlotId::HerSomatic, unix_now()),
        Some(SlotValue::HerSomatic(SomaticKind::Afterglow))
    );
    assert_eq!(
        cm.derive_live_capabilities(&policy, unix_now())
            .body_gate()
            .carrier,
        CarrierMode::AudioIntimate
    );

    // 5. Proactive turn records ClimateWarm when warm_since is active.
    cm.world().clear_sense_slot(SenseSlotId::ClimateWarm);
    let mut preq = ProactiveTurnRequest::default();
    preq.voice = false;
    preq.reason = "check_in".into();
    let _ = cm.run_proactive_turn_internal(preq).unwrap();
    assert_eq!(
        cm.world().get_sense_value(SenseSlotId::ClimateWarm, unix_now()),
        Some(SlotValue::ClimateWarm)
    );

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn r6_3_consecutive_delta_turns_with_time_anchor_bump_do_not_reemit_off_anti_hallucination() {
    struct CaptureReqBrain {
        captured: Mutex<Vec<TurnRequest>>,
    }

    impl BrainClient for CaptureReqBrain {
        fn stream_turn(
            &self,
            req: &TurnRequest,
            _cancel: &AtomicBool,
            on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            self.captured.lock().push(req.clone());
            on_chunk(r#"{"inner_thought":"ok","voice":"got it"}"#);
            Ok(())
        }

        fn adapter_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok(json!({"intent": "other", "note_kind": "none", "action_need": "none"}).to_string())
        }

        fn base_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }

    let rt = tokio::runtime::Runtime::new().unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_r6_3_delta_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp, "r6_3", "Yuki");
    let capture = Arc::new(CaptureReqBrain {
        captured: Mutex::new(Vec::new()),
    });
    let bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let cm = ContinuousMind::with_client(
        Arc::clone(&mind),
        Arc::clone(&capture) as Arc<dyn BrainClient>,
        voice_out,
        bus.clone(),
        rt.handle().clone(),
    );
    set_test_ui_lang(&cm, Lang::En);
    cm.post_turn.set_sync_mode(true);

    let mut opts = UserInputOptions::default();
    opts.voice = false;

    // Turn 1: epoch head emits OFF anti-hallucination notices for CameraScene and Hr.
    cm.handle_user_input("first turn", opts.clone()).unwrap();

    // Unrelated slot update (TimeAnchor) bumps SenseSlotStore::next_rev between Turn 1 and Turn 2.
    cm.world()
        .record_time_anchor("2099-01-01 00:01", unix_now());

    // Turn 2: delta turn MUST emit TimeAnchor update, MUST NOT spuriously re-emit CameraScene/Hr OFF!
    cm.handle_user_input("second turn", opts.clone()).unwrap();

    // Turn 3: consecutive delta turn with no slot change MUST NOT re-emit CameraScene/Hr OFF either!
    cm.handle_user_input("third turn", opts).unwrap();

    let reqs = capture.captured.lock().clone();
    assert_eq!(reqs.len(), 3);
    assert!(reqs[0].input.is_epoch_head());
    let turn1_ids: Vec<SenseSlotId> = reqs[0]
        .input
        .emitted_revisions()
        .iter()
        .map(|(id, _)| *id)
        .collect();
    assert!(turn1_ids.contains(&SenseSlotId::CameraScene));
    assert!(turn1_ids.contains(&SenseSlotId::Hr));

    assert!(
        !reqs[1].input.is_epoch_head(),
        "Turn 2 must run in Delta mode"
    );
    let turn2_ids: Vec<SenseSlotId> = reqs[1]
        .input
        .emitted_revisions()
        .iter()
        .map(|(id, _)| *id)
        .collect();
    assert!(
        turn2_ids.contains(&SenseSlotId::TimeAnchor),
        "Turn 2 must emit updated TimeAnchor, got {turn2_ids:?}"
    );
    assert!(
        !turn2_ids.contains(&SenseSlotId::CameraScene),
        "Turn 2 must NOT spuriously re-emit CameraScene OFF anti-hallucination: {turn2_ids:?}"
    );
    assert!(
        !turn2_ids.contains(&SenseSlotId::Hr),
        "Turn 2 must NOT spuriously re-emit Hr OFF anti-hallucination: {turn2_ids:?}"
    );
    assert!(!reqs[2].input.is_epoch_head(), "Turn 3 must run in Delta mode");
    let turn3_ids: Vec<SenseSlotId> = reqs[2]
        .input
        .emitted_revisions()
        .iter()
        .map(|(id, _)| *id)
        .collect();
    assert!(!turn3_ids.contains(&SenseSlotId::CameraScene));
    assert!(!turn3_ids.contains(&SenseSlotId::Hr));

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn r6_6_post_turn_lived_attitudes_uses_canonical_feeling_id_and_bounded_target() {
    use wife_mind::emotion_constants::{canonical_emotion_name, FeelingId};
    use wife_mind::lived_attitudes::list_attitudes;

    struct ApologyListenBrain;
    impl BrainClient for ApologyListenBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            on_chunk(r#"{"inner_thought":"forgive","voice":"it is alright"}"#);
            Ok(())
        }

        fn adapter_call(
            &self,
            req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            if req.task_id == "listen" {
                return Ok(json!({
                    "intent": "other",
                    "note_kind": "none",
                    "action_need": "none",
                    "feeling_impact": "apology"
                })
                .to_string());
            }
            Ok("{}".into())
        }

        fn base_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }

    let rt = tokio::runtime::Runtime::new().unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_r6_6_attitude_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp, "r6_6", "Yuki");
    let bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let cm = ContinuousMind::with_client(
        Arc::clone(&mind),
        Arc::new(ApologyListenBrain) as Arc<dyn BrainClient>,
        voice_out,
        bus.clone(),
        rt.handle().clone(),
    );
    set_test_ui_lang(&cm, Lang::En);
    cm.post_turn.set_sync_mode(true);

    let long_user_text = "sorry ".repeat(40);
    let mut opts = UserInputOptions::default();
    opts.voice = false;
    cm.handle_user_input(&long_user_text, opts).unwrap();

    let attitudes = list_attitudes(&mind.db, 10);
    assert_eq!(attitudes.len(), 1);
    let att = &attitudes[0];
    assert_eq!(att.dominant_emotion, FeelingId::Relaxed.as_str());
    assert_ne!(att.dominant_emotion, "gentle");
    assert_eq!(
        canonical_emotion_name(&att.dominant_emotion),
        att.dominant_emotion
    );
    assert!(att.target.chars().count() <= 64);
    assert_ne!(att.target, long_user_text.trim());

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn w4m1_whisper_preserves_aroused_sleep_uses_languid_and_presence_oral_persists_into_breath_ctx() {
    use super::turn_stream::BodyDirectiveInput;
    use crate::outputs::voice::spatial_presence::Presence;
    use wife_core::output_bus::{OutputRoute, OutputSink, TurnOutputControl};
    use wife_mind::brain::Turn;

    let rt = tokio::runtime::Runtime::new().unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_w4m1_audio_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp, "w4m1_a", "Yuki");
    let bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    }));
    struct NoopBrain;
    impl BrainClient for NoopBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            _on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            Ok(())
        }
        fn adapter_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }
    let cm = ContinuousMind::with_client(
        Arc::clone(&mind),
        Arc::new(NoopBrain) as Arc<dyn BrainClient>,
        Arc::clone(&voice_out),
        bus.clone(),
        rt.handle().clone(),
    );

    // 1. P0-2: body.tone="whisper" MUST preserve opts.emotion="aroused".
    let turn_aroused = Turn::new("user", "whisper to me");
    voice_out
        .on_event(&OutputEvent::TurnStarted {
            turn_id: turn_aroused.id,
            control: TurnOutputControl {
                emotion: "aroused".into(),
                route: OutputRoute::new("desktop", ""),
                voiced: true,
                proactive: false,
                input_is_text: false,
            },
        })
        .unwrap();
    let audio_limits = wife_mind::protocol::BodyLimits {
        audio_intimate: true,
        ..wife_mind::protocol::BodyLimits::default()
    };
    let whisper_body = json!({"head": "ear", "tone": "whisper", "oral": "pant"})
        .as_object()
        .unwrap()
        .clone();
    cm.apply_body_directive(BodyDirectiveInput {
        mind: &mind,
        turn: &turn_aroused,
        body: &whisper_body,
        body_limits: audio_limits,
        first_body: true,
    });
    let mut got_emo = String::new();
    voice_out.update_tts_options(turn_aroused.id, |opts| {
        got_emo = opts.emotion.clone();
    });
    assert_eq!(
        got_emo, "aroused",
        "body.tone=whisper must never clobber opts.emotion=aroused"
    );

    // 2. P0-5 + P1-1: sustained oral ("pant") persists in Presence and flows into clinging_breath_context with live emotion/voice="aroused".
    let ctx_pant = cm.clinging_breath_context();
    assert_eq!(ctx_pant.oral, "pant");
    assert_eq!(ctx_pant.emotion, "aroused");
    assert_eq!(ctx_pant.voice, "aroused");

    // One-shot oral ("kiss_cheek") clears sustained oral back to "none".
    let mut presence = Presence::new(1);
    let pant_plan = crate::outputs::voice::spatial_presence::BodyPlanInput {
        head: Some("ear".into()),
        oral: Some("ear_lick".into()),
        daily_no_body: false,
        ..Default::default()
    };
    let _ = presence.apply_plan(&pant_plan, true).unwrap();
    assert_eq!(presence.oral, "ear_lick");
    assert_eq!(presence.body_position().oral, "ear_lick");
    let oneshot_plan = crate::outputs::voice::spatial_presence::BodyPlanInput {
        head: Some("ear".into()),
        oral: Some("kiss_cheek".into()),
        daily_no_body: false,
        ..Default::default()
    };
    let _ = presence.apply_plan(&oneshot_plan, false).unwrap();
    assert_eq!(presence.oral, "none");
    assert_eq!(presence.body_position().oral, "none");

    // 3. P0-2: sleep_mode sets canonical "languid" (never "gentle") when opts.emotion != "aroused",
    //    and preserves "aroused" when opts.emotion == "aroused".
    let sleep_body = json!({"head": "lie_beside", "tone": "whisper", "sleep_mode": true})
        .as_object()
        .unwrap()
        .clone();
    cm.apply_body_directive(BodyDirectiveInput {
        mind: &mind,
        turn: &turn_aroused,
        body: &sleep_body,
        body_limits: audio_limits,
        first_body: false,
    });
    voice_out.update_tts_options(turn_aroused.id, |opts| {
        got_emo = opts.emotion.clone();
    });
    assert_eq!(got_emo, "aroused", "sleep_mode must not clobber aroused");

    let turn_calm = Turn::new("user", "goodnight");
    voice_out
        .on_event(&OutputEvent::TurnStarted {
            turn_id: turn_calm.id,
            control: TurnOutputControl {
                emotion: "general".into(),
                route: OutputRoute::new("desktop", ""),
                voiced: true,
                proactive: false,
                input_is_text: false,
            },
        })
        .unwrap();
    cm.apply_body_directive(BodyDirectiveInput {
        mind: &mind,
        turn: &turn_calm,
        body: &sleep_body,
        body_limits: audio_limits,
        first_body: true,
    });
    voice_out.update_tts_options(turn_calm.id, |opts| {
        got_emo = opts.emotion.clone();
    });
    assert_eq!(got_emo, "languid", "sleep_mode must use canonical languid (not gentle)");

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn w4m1_r10_sex_override_height_ssot_listen_scene_and_quiet_day_consolidation() {
    use crate::mind_loop::continuous_mind::post_turn::{
        build_post_turn_listen_scene, PostTurnListenSceneInput, DETERMINISTIC_MAINT_CADENCE_SECS,
        LAST_DETERMINISTIC_MAINT_KV,
    };
    use crate::outputs::voice::spatial_presence::BodySpace;
    use wife_i18n::LocaleContext;
    use wife_mind::capability::is_doll_height_restricted;
    use wife_mind::policy::Settings;
    use wife_mind::slots::{ExperienceLevel, PostureKind, SlotValue};

    struct MutualListenBrain;
    impl BrainClient for MutualListenBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            on_chunk(r#"{"inner_thought":"close","voice":"stay close"}"#);
            Ok(())
        }
        fn adapter_call(
            &self,
            req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            if req.task_id == "listen" {
                return Ok(json!({
                    "intent": "other",
                    "note_kind": "none",
                    "action_need": "none",
                    "feeling_impact": "intimate",
                    "intimate_feedback": "mutual"
                })
                .to_string());
            }
            Ok("{}".into())
        }
        fn base_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }

    let rt = tokio::runtime::Runtime::new().unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_w4m1_r10_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp, "w4m1_r10", "Yuki");
    let bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let cm = ContinuousMind::with_client(
        Arc::clone(&mind),
        Arc::new(MutualListenBrain) as Arc<dyn BrainClient>,
        voice_out,
        bus.clone(),
        rt.handle().clone(),
    );
    set_test_ui_lang(&cm, Lang::En);
    cm.post_turn.set_sync_mode(true);

    // 1. P0-3 / R10 #5: sex_experience_override persisted in DB flows into IntimatePhase ExperienceLevel!
    assert!(mind.db.add_preference("exp3_doll", None, Some(1.0), None));
    let pref_row = mind
        .db
        .active_preferences()
        .into_iter()
        .find(|r| r.content == "exp3_doll")
        .expect("preference row loaded");
    let parsed_settings = Settings::parse(json!({
        "sex_experience_override": 15,
        "doll_carrier": true
    }))
    .unwrap();
    assert!(mind.db.finish_settings(&pref_row, Some(&parsed_settings)));
    cm.policy_authority()
        .reload_overrides_from_store(mind.db.as_ref());
    let mut opts = UserInputOptions::default();
    opts.voice = false;
    cm.handle_user_input("hold me tighter", opts).unwrap();
    match cm
        .world()
        .get_sense_value(SenseSlotId::IntimatePhase, unix_now())
    {
        Some(SlotValue::IntimatePhase { experience, .. }) => {
            assert_eq!(
                experience,
                ExperienceLevel::L3,
                "sex_experience_override=15 must produce ExperienceLevel::L3 even on sex_count=0 DB"
            );
        }
        other => panic!("expected IntimatePhase with L3, got {other:?}"),
    }

    // 2. R10 #6: shared is_doll_height_restricted SSOT (HeadPosture==None fails closed, Lying unlocks, .abs() symmetric).
    assert!(is_doll_height_restricted(true, 175.0, 158.0, false));
    assert!(is_doll_height_restricted(true, 148.0, 158.0, false));
    assert!(!is_doll_height_restricted(true, 175.0, 158.0, true));
    assert!(!is_doll_height_restricted(true, 162.0, 158.0, false));
    assert!(!is_doll_height_restricted(false, 180.0, 150.0, false));

    let space_unknown = BodySpace {
        phase: None,
        stage: 2,
        doll: true,
        user_height: 148.0,
        doll_height: 158.0,
        posture: None,
    };
    assert!(space_unknown.height_restricted());
    let mut hw_doll = cm.policy_authority().snapshot().hardware.clone();
    hw_doll.doll_carrier = true;
    cm.policy_authority().update_hardware(hw_doll);
    let policy_doll = cm.policy_authority().snapshot().preferences.clone();
    assert!(policy_doll.doll_carrier);
    // HeadPosture == None with user_height=148 / doll_height=158 (abs diff = 10 >= 8) -> restricted!
    cm.set_heights_cm(148.0, 158.0);
    cm.world().clear_sense_slot(SenseSlotId::HeadPosture);
    assert!(
        cm.derive_live_capabilities(&policy_doll, unix_now())
            .body_gate()
            .doll_height_restricted
    );
    // HeadPosture == Lying -> unrestricted!
    cm.world().set_sense_power(
        SenseSlotId::HeadPosture,
        wife_mind::slots::SlotPowerState::On,
    );
    cm.world().set_sense_value(
        SenseSlotId::HeadPosture,
        SlotValue::HeadPosture {
            posture: PostureKind::Lying,
            secs: 300,
        },
        unix_now(),
    );
    assert!(
        !cm.derive_live_capabilities(&policy_doll, unix_now())
            .body_gate()
            .doll_height_restricted
    );

    // 3. R10 #3: build_post_turn_listen_scene wires full listening::build_scene fields.
    let now = 1_770_000_000.0;
    let eid = mind
        .db
        .add_event(
            "user",
            "remind me to drink water at 9pm",
            "master",
            Some(now),
            json!({"channel": "desktop", "input_type": "text"})
                .as_object()
                .unwrap()
                .clone(),
        )
        .unwrap();
    let _ = mind.memory.remember(
        "He prefers warm matcha water in the evening",
        "user_statement",
        Some(eid),
        Some(now - 60.0),
        None,
    );
    mind.db
        .add_preference("keep evenings calm", Some(eid), Some(now - 30.0), None);
    let _ = mind.threads.apply(
        &[json!({
            "operation": "open",
            "subject_key": format!("E{eid}"),
            "summary": "drink water",
            "wake": "daily",
            "follow_up_at": now + 3600.0,
            "due_at": now + 3600.0
        })],
        Some(eid),
        Some(now),
    );
    let locale_ctx = LocaleContext::new(Lang::En);
    let her = locale_ctx.her();
    let scene = build_post_turn_listen_scene(&PostTurnListenSceneInput {
        mind: &mind,
        world: cm.world(),
        her: &her,
        user_event_id: Some(eid),
        user_text: "remind me to drink water at 9pm",
        now,
    })
    .expect("listen scene built");
    assert_eq!(scene["event_id"], json!(format!("E{eid}")));
    assert!(
        scene["now"].as_str().is_some_and(|s| s.len() == 16 && s.contains('T')),
        "scene.now must be YYYY-MM-DDTHH:MM, got {:?}",
        scene["now"]
    );
    assert!(
        scene["timeline"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|it| it["id"] == json!(format!("E{eid}")))),
        "timeline must contain [E<id>]"
    );
    assert!(
        scene["preferences"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "preferences must be populated"
    );
    assert!(
        scene["open_threads"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "open_threads must be populated"
    );
    assert!(
        scene["wakes"].as_array().is_some_and(|arr| !arr.is_empty()),
        "wakes must be populated from scheduled threads"
    );
    assert!(scene["senses"].is_array(), "senses must be populated");
    assert_eq!(
        scene["his_utterance"],
        json!("remind me to drink water at 9pm")
    );

    // 4. R10 #7: quiet-day consolidation runs deterministic maintenance + fast-weight consolidation + hot index on 6h cadence!
    let web_days = wife_mind::core_types::spec::MindSpec::global()
        .memory_decay
        .web_search_days;
    let web_id = mind
        .memory
        .remember("old weather lookup", "web_search", Some(eid), Some(now), None)
        .expect("stale web_search memory inserted");
    assert!(web_id > 0);
    let consol_now = (unix_now() + (web_days + 5.0) * 86400.0).floor();
    let rep1 = cm
        .run_consolidation_pass(consol_now, false)
        .expect("quiet-day pass ok")
        .expect("quiet-day deterministic maintenance must run when cadence due");
    assert!(
        rep1.web_search_pruned >= 1,
        "expired web_search row must be pruned on quiet day"
    );
    assert_eq!(
        mind.db
            .get_kv(LAST_DETERMINISTIC_MAINT_KV)
            .and_then(|v| v.as_f64()),
        Some(consol_now)
    );
    // Inside 6h cadence window -> skipped (returns None when no LLM theme work is due).
    let rep2 = cm
        .run_consolidation_pass(consol_now + 60.0, false)
        .expect("bounded skip ok");
    assert!(rep2.is_none(), "quiet-day maintenance must respect 6h cadence");
    // After 6h cadence window -> runs again!
    let rep3 = cm
        .run_consolidation_pass(consol_now + DETERMINISTIC_MAINT_CADENCE_SECS + 10.0, false)
        .expect("post-cadence pass ok");
    assert!(rep3.is_some(), "quiet-day maintenance must run again after 6h");

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn p0_5_and_p0_12_mobile_isolation_ambient_cues_and_weekday_clock_anchor() {
    use chrono::TimeZone;
    use wife_mind::slots::{AudioKind, SlotValue};

    struct CapturingBrain {
        reqs: Arc<Mutex<Vec<TurnRequest>>>,
    }
    impl BrainClient for CapturingBrain {
        fn stream_turn(
            &self,
            req: &TurnRequest,
            _cancel: &AtomicBool,
            on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            self.reqs.lock().push(req.clone());
            on_chunk(r#"{"inner_thought":"ok","voice":"hi"}"#);
            Ok(())
        }
        fn adapter_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }

    let tmp = std::env::temp_dir().join(format!("wife_p0_5_12_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let mind = make_test_mind(&tmp.join("char"), "mika", "Mika");
    let now = unix_now();
    // Seed a realistic memory set including one tied to "celeste mountain summit" (not in user text!).
    for filler in [
        "We bought roasted green tea at the station bakery",
        "He likes rainy Sunday afternoons with jazz records",
        "We talked about fixing the desk lamp cord yesterday",
        "He cooked curry rice for dinner last weekend",
    ] {
        let _ = mind
            .memory
            .remember(filler, "experience", None, Some(now - 7200.0), None);
    }
    let _ = mind.memory.remember(
        "He loves climbing celeste mountain summit together",
        "experience",
        None,
        Some(now - 3600.0),
        None,
    );

    let reqs = Arc::new(Mutex::new(Vec::new()));
    let brain: Arc<dyn BrainClient> = Arc::new(CapturingBrain {
        reqs: Arc::clone(&reqs),
    });
    let bus = OutputBus::new();
    bus.start();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let cm = ContinuousMind::with_client(
        Arc::clone(&mind),
        brain,
        voice_out,
        bus.clone(),
        rt.handle().clone(),
    );
    cm.post_turn.set_sync_mode(true);
    let world = cm.world();

    // Populate desktop screen frame + desktop-only sense slots.
    let stamp = world.start_capture(FrameSource::Screen);
    let frame = Arc::new(crate::models::rgb_frame::RgbFrame {
        width: 8,
        height: 8,
        rgb: Arc::new(vec![120u8; 8 * 8 * 3]),
    });
    assert!(world.store_frame(stamp, frame, now));
    world.set_sense_value(
        SenseSlotId::FgWindow,
        SlotValue::FgWindow {
            app: "celeste.exe".into(),
            title: "celeste mountain summit desktop_secret".into(),
        },
        now,
    );
    world.set_sense_value(
        SenseSlotId::ScreenVision,
        SlotValue::ScreenVision {
            description: "desktop_screen_vision_marker".into(),
        },
        now,
    );
    world.set_sense_value(
        SenseSlotId::ScreenOcr,
        SlotValue::ScreenOcr {
            text: "desktop_ocr_marker".into(),
        },
        now,
    );
    world.set_sense_value(
        SenseSlotId::PcAudio,
        SlotValue::PcAudio {
            kind: AudioKind::Music,
            content: "desktop_pc_audio_autoplay".into(),
        },
        now,
    );

    // 1. Desktop turn: receives ambient_cues recall ("celeste_mountain") + pure-JA weekday clock anchor!
    let _ = cm
        .handle_user_input(
            "hey",
            UserInputOptions {
                input_kind: InputKind::Text,
                voice: false,
                attach_screen: true,
                double_beat: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
    let desktop_req = reqs.lock().pop().expect("desktop turn captured");
    let desktop_prompt: String = desktop_req
        .messages()
        .iter()
        .map(|(_, c)| c.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!desktop_req.images.is_empty(), "desktop turn should attach screen image");
    assert!(
        desktop_prompt.contains("celeste mountain summit"),
        "desktop ambient_cues must recall memory matching active FgWindow: {desktop_prompt}"
    );
    let dt = mind.tz.timestamp_opt(now as i64, 0).single().unwrap();
    let expected_anchor = wife_mind::clock::format_clock_anchor(&wife_i18n::global().her(), &dt);
    assert_eq!(format_time_anchor(now, mind.tz), expected_anchor);
    assert!(
        !expected_anchor.is_ascii(),
        "clock anchor must carry pure-JA weekday and day period: {expected_anchor}"
    );
    assert!(
        desktop_prompt.contains(&expected_anchor),
        "turn prompt must carry pure-JA weekday time anchor"
    );

    // 2. Mobile turn: MUST isolate desktop FrameSource::Screen + desktop-only sense slots!
    let _ = cm
        .handle_user_input(
            "walking outside",
            UserInputOptions {
                route: TurnRoute::new("wife-mobile", "iphone-1"),
                input_kind: InputKind::Text,
                voice: false,
                attach_screen: true,
                double_beat: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
    let mobile_req = reqs.lock().pop().expect("mobile turn captured");
    let mobile_turn_msg = &mobile_req
        .messages()
        .last()
        .expect("mobile turn user message")
        .1;
    assert!(
        mobile_req.images.is_empty(),
        "mobile turn must NOT attach desktop FrameSource::Screen"
    );
    for forbidden in [
        "desktop_secret",
        "desktop_screen_vision_marker",
        "desktop_ocr_marker",
        "desktop_pc_audio_autoplay",
        "celeste mountain summit",
    ] {
        assert!(
            !mobile_turn_msg.contains(forbidden),
            "mobile turn leaked desktop slot {forbidden}: {mobile_turn_msg}"
        );
    }

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn p0_12_screen_drift_cancels_before_first_speech_and_asks_quiet_hushes_arbiter() {
    use wife_mind::slots::SlotValue;

    struct DriftAndQuietBrain {
        world: Arc<Mutex<Option<Arc<LiveWorld>>>>,
        drift_on_stream: AtomicBool,
    }
    impl BrainClient for DriftAndQuietBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            if self.drift_on_stream.load(Ordering::Acquire) {
                on_chunk(r#"{"interpretation":"saw app A","inner_thought":"commenting on app A","#);
                // Screen switches to a totally different window BEFORE first spoken chunk!
                if let Some(world) = self.world.lock().as_ref().cloned() {
                    let now = unix_now();
                    let frame_b = crate::models::rgb_frame::RgbFrame {
                        width: 64,
                        height: 36,
                        rgb: Arc::new(vec![240u8; 64 * 36 * 3]),
                    };
                    world.observe_screen_drift("other_app.exe", "Other Tab", &frame_b);
                    world.set_sense_value(
                        SenseSlotId::FgWindow,
                        SlotValue::FgWindow {
                            app: "other_app.exe".into(),
                            title: "Other Tab".into(),
                        },
                        now,
                    );
                }
                on_chunk(r#""voice":"oh look at app A!"}"#);
            } else {
                on_chunk(r#"{"inner_thought":"understood","voice":"okay, staying quiet"}"#);
            }
            Ok(())
        }
        fn adapter_call(
            &self,
            req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            if req.task_id == "listen" {
                return Ok(json!({
                    "intent": "other",
                    "note_kind": "none",
                    "action_need": "none",
                    "quiet": "always",
                    "agreed_quiet": true
                })
                .to_string());
            }
            Ok("{}".into())
        }
        fn base_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }

    struct VoiceDeltaSpy {
        voice_deltas: Arc<Mutex<Vec<String>>>,
    }
    impl OutputSink for VoiceDeltaSpy {
        fn id(&self) -> OutputId {
            OutputId::DesktopUi
        }
        fn health(&self) -> wife_core::output_bus::CapabilityHealth {
            wife_core::output_bus::CapabilityHealth::Active
        }
        fn on_event(&self, event: &OutputEvent) -> anyhow::Result<()> {
            if let OutputEvent::VoiceDelta { text, .. } = event {
                self.voice_deltas.lock().push(text.clone());
            }
            Ok(())
        }
        fn abort_turn(&self, _turn_id: i64) {}
    }

    let tmp = std::env::temp_dir().join(format!("wife_p0_12_drift_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let mind = make_test_mind(&tmp.join("char"), "hana", "Hana");
    let bus = OutputBus::new();
    let voice_deltas = Arc::new(Mutex::new(Vec::new()));
    bus.register_sink(Arc::new(VoiceDeltaSpy {
        voice_deltas: Arc::clone(&voice_deltas),
    }));
    bus.start();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let brain_impl = Arc::new(DriftAndQuietBrain {
        world: Arc::new(Mutex::new(None)),
        drift_on_stream: AtomicBool::new(true),
    });
    let cm = ContinuousMind::with_client(
        Arc::clone(&mind),
        Arc::clone(&brain_impl) as Arc<dyn BrainClient>,
        voice_out,
        bus.clone(),
        rt.handle().clone(),
    );
    cm.post_turn.set_sync_mode(true);
    let world = cm.world();
    *brain_impl.world.lock() = Some(Arc::clone(&world));

    // 1. Pre-speech FrameDriftDetector check: observe app A, trigger screen proactive turn -> drifts -> held back!
    let now = unix_now();
    let frame_a = crate::models::rgb_frame::RgbFrame {
        width: 64,
        height: 36,
        rgb: Arc::new(vec![20u8; 64 * 36 * 3]),
    };
    world.observe_screen_drift("app_a.exe", "Page A", &frame_a);
    world.set_sense_value(
        SenseSlotId::FgWindow,
        SlotValue::FgWindow {
            app: "app_a.exe".into(),
            title: "Page A".into(),
        },
        now,
    );
    let outcome = cm
        .run_proactive_turn_internal(ProactiveTurnRequest {
            beat_mode: BeatMode::Proactive,
            trigger_note: "screen: app_a Page A".into(),
            reason: "screen_glance".into(),
            attach_screen: true,
            voice: false,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(outcome.played, "screen_drifted");
    assert!(outcome.reply.is_empty());
    assert!(
        voice_deltas.lock().is_empty(),
        "drifted proactive screen turn must emit zero spoken chunks"
    );

    // 2. asks_quiet timed hush auto-recovery via post-turn listening::apply -> ProactiveArbiter!
    brain_impl.drift_on_stream.store(false, Ordering::Release);
    let _ = cm
        .handle_user_input(
            "be quiet for a bit",
            UserInputOptions {
                input_kind: InputKind::Text,
                voice: false,
                double_beat: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
    let check_now = unix_now();
    assert!(
        cm.proactive_arbiter().is_hushed_at(check_now + 10.0),
        "asks_quiet from listening::apply must set timed hush on ProactiveArbiter"
    );
    assert!(
        !cm.proactive_arbiter()
            .is_hushed_at(check_now + wife_mind::thinking::HUSH_SECONDS + 5.0),
        "timed hush must auto-recover after HUSH_SECONDS"
    );

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn p0_12_voice_confirm_speculative_prethink_reuses_and_cancels_cleanly() {
    use std::sync::atomic::AtomicUsize;

    struct CountingVoiceBrain {
        calls: Arc<AtomicUsize>,
    }
    impl BrainClient for CountingVoiceBrain {
        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            on_chunk(&format!(
                r#"{{"inner_thought":"prethought {n}","voice":"reply {n}"}}"#
            ));
            Ok(())
        }
        fn adapter_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
        fn base_call(
            &self,
            _req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            Ok("{}".into())
        }
    }

    let tmp = std::env::temp_dir().join(format!("wife_p0_12_prethink_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let mind = make_test_mind(&tmp.join("char"), "rin", "Rin");
    let calls = Arc::new(AtomicUsize::new(0));
    let brain: Arc<dyn BrainClient> = Arc::new(CountingVoiceBrain {
        calls: Arc::clone(&calls),
    });
    let bus = OutputBus::new();
    bus.start();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let cm = Arc::new(ContinuousMind::with_client(
        Arc::clone(&mind),
        brain,
        voice_out,
        bus.clone(),
        rt.handle().clone(),
    ));
    cm.post_turn.set_sync_mode(true);

    // 1. Stage voice utterance -> background pre-think finishes behind confirm gate with 0 DB writes!
    cm.stage_pending_voice(
        "good morning".into(),
        UserInputOptions {
            input_kind: InputKind::Voice,
            voice: false,
            double_beat: Some(false),
            ..Default::default()
        },
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while !cm.pending_voice_prethink_ready() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        cm.pending_voice_prethink_ready(),
        "speculative pre-think must prepare reply behind confirm gate"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(
        mind.db.events(Some(&["user"]), 0, 0.0, 10, None).is_empty(),
        "staged voice must NOT write DB before user confirms"
    );

    // 2. Confirm unchanged -> releases pre-thought reply with ZERO duplicate brain call!
    let confirmed = cm
        .confirm_pending_voice(None)
        .unwrap()
        .expect("staged voice confirmed");
    assert_eq!(confirmed.reply, "reply 1");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "confirm_pending_voice must reuse pre-thought reply without calling brain twice"
    );
    assert_eq!(mind.db.events(Some(&["user"]), 0, 0.0, 10, None).len(), 1);

    // 3. Stage & discard -> cancels cleanly with ZERO DB mutation!
    cm.stage_pending_voice(
        "discard me".into(),
        UserInputOptions {
            input_kind: InputKind::Voice,
            voice: false,
            double_beat: Some(false),
            ..Default::default()
        },
    );
    cm.discard_pending_voice();
    assert!(cm.confirm_pending_voice(None).unwrap().is_none());
    assert_eq!(mind.db.events(Some(&["user"]), 0, 0.0, 10, None).len(), 1);

    // 4. Stage & edit -> invalidates pre-think and runs fresh brain turn for edited text!
    cm.stage_pending_voice(
        "initial draft".into(),
        UserInputOptions {
            input_kind: InputKind::Voice,
            voice: false,
            double_beat: Some(false),
            ..Default::default()
        },
    );
    let calls_before_edit = calls.load(Ordering::SeqCst);
    let edited_out = cm
        .confirm_pending_voice(Some("actually different text"))
        .unwrap()
        .expect("edited confirm");
    assert!(!edited_out.reply.is_empty());
    assert!(
        calls.load(Ordering::SeqCst) > calls_before_edit,
        "edited transcript must invalidate speculative pre-think and run fresh turn"
    );

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn r11_due_thread_and_requested_errand_execute_end_to_end_when_proactive_disabled() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_r11_due_errand_proactive_off_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp.join("char_a"), "char_a", "Aoi");

    // Disable passive proactive speech in persisted preferences.
    let settings = wife_mind::policy::Settings::parse(
        serde_json::json!({ "proactive_enabled": false }),
    )
    .unwrap();
    assert!(mind.db.save_requirement(
        "disable proactive",
        None,
        Some(99.0),
        None,
        Some(&settings),
    ));
    assert!(!PreferencePolicy::from_requirements(&mind.db.active_preferences()).proactive_enabled);

    let bus = OutputBus::new();
    let voice_out = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));
    let brain: Arc<dyn BrainClient> = Arc::new(FollowBeatBrain {
        reply_json: r#"{"interpretation":"alarm","inner_thought":"time to remind","voice":"scheduled reminder ready"}"#.into(),
    });
    let cm = ContinuousMind::with_client(
        Arc::clone(&mind),
        brain,
        voice_out,
        bus.clone(),
        rt.handle().clone(),
    );
    assert!(!cm.policy_authority().snapshot().preferences.proactive_enabled);

    let now = unix_now();
    // 1. Scheduled DueThread alarm executes end-to-end through ProactiveArbiter when proactive_enabled == false.
    mind.threads.apply(
        &[json!({
            "operation": "open",
            "owner": "her",
            "summary": "morning alarm",
            "follow_up_at": now - 120.0
        })],
        None,
        Some(now - 3600.0),
    );
    let due_list = mind.threads.due(Some(now), true);
    assert_eq!(due_list.len(), 1);
    let tid = due_list[0].id;
    let due_note = wife_mind::life::due_trigger(&due_list[0]);

    let mut due_cand = WakeCandidate::new(WakeSource::DueThread, due_note, 0.85);
    due_cand.due_thread_id = Some(tid);
    due_cand.voice = false;
    let due_out = cm
        .proactive_arbiter()
        .dispatch_with_outcome(&cm, due_cand, 14, now)
        .unwrap()
        .expect("DueThread must pass ProactiveArbiter even when proactive_enabled == false");
    assert_ne!(
        due_out.reason, "suppressed_by_policy",
        "DueThread must NOT be suppressed by run_proactive_turn_internal"
    );
    assert_eq!(due_out.reply, "scheduled reminder ready");
    assert!(
        mind.threads.due(Some(now + 10.0), true).is_empty(),
        "completed DueThread turn must mark thread as asked"
    );

    // Also verify due_thread_id.is_some() alone exempts from proactive_enabled suppression.
    let due_by_id_out = cm
        .run_proactive_turn_internal(ProactiveTurnRequest {
            beat_mode: BeatMode::Proactive,
            trigger_note: String::new(),
            reason: "custom_alarm_tag".into(),
            voice: false,
            due_thread_id: Some(tid),
            ..Default::default()
        })
        .unwrap();
    assert_ne!(due_by_id_out.reason, "suppressed_by_policy");
    assert_eq!(due_by_id_out.reply, "scheduled reminder ready");

    // 2. RequestedErrand executes end-to-end through ProactiveArbiter when proactive_enabled == false.
    let mut errand_cand = WakeCandidate::new(
        WakeSource::RequestedErrand,
        wife_i18n::global()
            .her()
            .text(wife_i18n::PromptKey::ProactiveTriggerKindManualWake)
            .into_string(),
        0.85,
    );
    errand_cand.voice = false;
    let errand_out = cm
        .proactive_arbiter()
        .dispatch_with_outcome(&cm, errand_cand, 14, now + 5.0)
        .unwrap()
        .expect("RequestedErrand must pass ProactiveArbiter even when proactive_enabled == false");
    assert_ne!(
        errand_out.reason, "suppressed_by_policy",
        "RequestedErrand must NOT be suppressed by run_proactive_turn_internal"
    );
    assert_eq!(errand_out.reply, "scheduled reminder ready");

    // 3. Passive proactive wakes remain strictly suppressed when proactive_enabled == false.
    let passive_cand = WakeCandidate::new(WakeSource::ThinkingScheduler, "idle ping", 0.70);
    assert_eq!(
        cm.proactive_arbiter()
            .try_dispatch(&cm, passive_cand, 14, now + 600.0),
        crate::mind_loop::proactive_arbiter::WakeVerdict::Rejected("proactive_disabled")
    );
    let passive_direct = cm
        .run_proactive_turn_internal(ProactiveTurnRequest {
            beat_mode: BeatMode::Proactive,
            trigger_note: String::new(),
            reason: "quiet_reason".into(),
            voice: false,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(passive_direct.reason, "suppressed_by_policy");
    assert!(passive_direct.reply.is_empty());

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}
