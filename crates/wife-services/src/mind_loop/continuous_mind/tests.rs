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
        // Seed one prior event so first_meeting == false (testing SpatialCompanion daily redlines).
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
                r#"{"inner_thought":"daily check","body":{"mood":"aroused"},"voice":"hi"}"#.into(),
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

        // 1. P1-4 + P1-2: Live SpeechContract rejects daily mood="aroused" AND legacy post-utterance body!
        let mut opts = UserInputOptions::default();
        opts.voice = true;
        opts.double_beat = Some(false);
        assert!(
            cm.handle_user_input("hello", opts.clone()).is_err(),
            "daily SpatialCompanion must reject body.mood=aroused at live decode"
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
        clinging_breath: None,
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
        precomputed_listen: Mutex::new(None),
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
    assert!(queued.trigger_text.contains("overdue_silence:14.5s"));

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
fn r6_2_engage_stop_lock_atomically_clamps_clears_retracts_forces_daily_and_blocks_false_unlocks() {
    use crate::mind_loop::affective_kernel::{DIM_AROUSED, DIM_LOVE, NUM_AFFECTIVE_DIMS};
    use std::sync::atomic::AtomicU32;
    use wife_core::output_bus::{CapabilityHealth, OutputEvent, OutputId, OutputSink, ResolvedBodyDirective};
    use wife_mind::capability::CarrierMode;
    use wife_mind::relationship::{RelationshipState, SharedMoment};
    use wife_mind::slots::{ExperienceLevel, IntimacyPhaseKind};

    struct StopSpyBrain {
        emotions: [AtomicU32; NUM_AFFECTIVE_DIMS],
        listen_queue: Mutex<std::collections::VecDeque<String>>,
    }

    impl StopSpyBrain {
        fn new(responses: Vec<String>) -> Self {
            Self {
                emotions: std::array::from_fn(|_| AtomicU32::new(0.0f32.to_bits())),
                listen_queue: Mutex::new(responses.into_iter().collect()),
            }
        }

        fn dim(&self, idx: usize) -> f32 {
            f32::from_bits(self.emotions[idx].load(Ordering::Acquire))
        }
    }

    impl BrainClient for StopSpyBrain {
        fn set_live_emotion(&self, dim: usize, value: f32) {
            if dim < NUM_AFFECTIVE_DIMS {
                self.emotions[dim].store(value.to_bits(), Ordering::Release);
            }
        }

        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            on_chunk(r#"{"inner_thought":"careful","voice":"okay, stopping now"}"#);
            Ok(())
        }

        fn adapter_call(
            &self,
            req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            if req.task_id == "listen" {
                if let Some(next) = self.listen_queue.lock().pop_front() {
                    return Ok(next);
                }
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

    struct BodySpy(Mutex<Vec<ResolvedBodyDirective>>);
    impl OutputSink for BodySpy {
        fn id(&self) -> OutputId {
            OutputId::DesktopUi
        }
        fn health(&self) -> CapabilityHealth {
            CapabilityHealth::Active
        }
        fn on_event(&self, event: &OutputEvent) -> anyhow::Result<()> {
            if let OutputEvent::BodyPlan { body, .. } = event {
                self.0.lock().push(body.clone());
            }
            Ok(())
        }
        fn abort_turn(&self, _turn_id: i64) {}
    }

    let rt = tokio::runtime::Runtime::new().unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_r6_2_stop_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp, "r6_2", "Yuki");
    let now = unix_now();

    // Seed stage=3 and an active mutual SharedMoment prior to STOP.
    let mut rel = RelationshipState::default();
    rel.stage = 3;
    rel.save(&mind.db);
    let e1 = mind
        .db
        .add_event("user", "start", "master", Some(now - 5.0), Default::default())
        .unwrap();
    assert!(!SharedMoment::observe(&mind.db, e1, "mutual", true));
    let e2 = mind
        .db
        .add_event("user", "keep going", "master", Some(now - 2.0), Default::default())
        .unwrap();
    assert!(!SharedMoment::observe(&mind.db, e2, "mutual", false));
    assert!(SharedMoment::recent(&mind.db, now).is_some());

    let spy_brain = Arc::new(StopSpyBrain::new(vec![
        // Turn 1: false unlock attempts (slower + resume_voice + intervention=allow) MUST NOT unlock!
        json!({
            "intent": "other",
            "note_kind": "none",
            "action_need": "none",
            "intimate_feedback": "slower",
            "resume_voice": true,
            "intervention": "allow"
        })
        .to_string(),
        // Turn 2: finished while locked MUST NOT increment sex_count!
        json!({
            "intent": "other",
            "note_kind": "none",
            "action_need": "none",
            "intimate_feedback": "finished"
        })
        .to_string(),
        // Turn 3: genuine mutual resume unlocks STOP lock.
        json!({
            "intent": "other",
            "note_kind": "none",
            "action_need": "none",
            "intimate_feedback": "mutual"
        })
        .to_string(),
    ]));
    let bus = OutputBus::new();
    let body_spy = Arc::new(BodySpy(Mutex::new(Vec::new())));
    bus.register_sink(Arc::clone(&body_spy) as Arc<dyn OutputSink>);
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
        Arc::clone(&spy_brain) as Arc<dyn BrainClient>,
        voice_out,
        bus.clone(),
        rt.handle().clone(),
    );
    set_test_ui_lang(&cm, Lang::En);
    cm.post_turn.set_sync_mode(true);

    // Activate aroused + love + IntimatePhase + Presence contact fields.
    cm.affective().sync_baseline_emotions(
        &[("love".into(), 0.85), ("aroused".into(), 0.90)],
        now,
    );
    assert!(spy_brain.dim(DIM_LOVE) > 0.5);
    assert!(spy_brain.dim(DIM_AROUSED) > 0.5);
    cm.world()
        .record_intimate_phase(IntimacyPhaseKind::Mutual, ExperienceLevel::L0, now);
    {
        let mut st = cm.state.lock();
        st.presence.pose = "ear".into();
        st.presence.hand = "waist".into();
        st.presence.hand_action = "caress".into();
        st.presence.contact = "chest_press".into();
    }

    // Engage atomic STOP lock!
    cm.engage_stop_lock(now);
    assert!(cm.affective().is_stop_locked());
    assert_eq!(spy_brain.dim(DIM_AROUSED), 0.0, "STOP must zero GPU aroused");
    assert_eq!(spy_brain.dim(DIM_LOVE), 0.0, "STOP must zero GPU love");
    assert!(
        cm.world().get_sense_payload(SenseSlotId::IntimatePhase, now).is_none(),
        "STOP must clear IntimatePhase slot"
    );
    assert!(
        SharedMoment::recent(&mind.db, now).is_none(),
        "STOP must clear persisted SharedMoment"
    );
    {
        let st = cm.state.lock();
        assert_eq!(st.presence.hand, "none");
        assert_eq!(st.presence.hand_action, "none");
        assert_eq!(st.presence.contact, "none");
        assert_eq!(st.presence.pose, "beside");
    }

    // Even with doll_carrier=true and stage=3, STOP lock forces SpatialCompanion (daily no-body)!
    let mut doll_policy = cm.policy_authority().snapshot().preferences.clone();
    doll_policy.doll_carrier = true;
    let caps = cm.derive_live_capabilities(&doll_policy, now);
    assert_eq!(caps.body_gate().carrier, CarrierMode::SpatialCompanion);
    assert!(!caps.body_gate().allows_key("hand"));
    assert!(!caps.body_gate().allows_key("hand_act"));
    assert!(!caps.body_gate().allows_key("oral"));
    assert!(!caps.body_gate().allows_key("contact"));
    assert!(!caps.body_gate().allowed_tones().contains(&"aroused"));

    // apply_body_directive strips all intimate fields while STOP-locked!
    let turn = wife_mind::brain::Turn::new("user", "stop");
    let mut body_map = serde_json::Map::new();
    body_map.insert("head".into(), json!("ear"));
    body_map.insert("hand".into(), json!("waist"));
    body_map.insert("hand_act".into(), json!("caress"));
    body_map.insert("oral".into(), json!("ear_lick"));
    body_map.insert("contact".into(), json!("chest_press"));
    body_map.insert("tone".into(), json!("aroused"));
    body_map.insert("mood".into(), json!("aroused"));
    cm.apply_body_directive(super::turn_stream::BodyDirectiveInput {
        mind: &mind,
        turn: &turn,
        body: &body_map,
        body_limits: wife_mind::protocol::BodyLimits {
            doll_carrier: true,
            audio_intimate: false,
            doll_height_restricted: false,
            first_meeting: false,
        },
        first_body: true,
    });
    let emitted = body_spy.0.lock().last().cloned().expect("body plan emitted");
    assert_eq!(emitted.hand.as_deref(), Some("none"));
    assert_eq!(emitted.hand_act.as_deref(), Some("none"));
    assert_eq!(emitted.oral.as_deref(), Some("none"));
    assert_eq!(emitted.contact.as_deref(), Some("none"));
    assert_ne!(emitted.tone.as_deref(), Some("aroused"));
    assert_ne!(emitted.mood.as_deref(), Some("aroused"));
    {
        let st = cm.state.lock();
        assert_eq!(st.presence.hand, "none");
        assert_eq!(st.presence.hand_action, "none");
        assert_eq!(st.presence.contact, "none");
    }

    // False unlock attempts ("slower" / resume_voice / intervention=allow) MUST NOT unlock STOP!
    let mut opts = UserInputOptions::default();
    opts.voice = false;
    cm.handle_user_input("just breathe a bit", opts.clone()).unwrap();
    assert!(
        cm.affective().is_stop_locked(),
        "slower + resume_voice + intervention=allow MUST NOT clear STOP lock"
    );
    assert_eq!(RelationshipState::load(&mind.db).sex_count, 0);

    // "finished" while STOP-locked MUST NOT increment sex_count!
    cm.handle_user_input("we are done", opts.clone()).unwrap();
    assert!(cm.affective().is_stop_locked());
    assert_eq!(RelationshipState::load(&mind.db).sex_count, 0);

    // Genuine "mutual" unlocks STOP cleanly.
    cm.handle_user_input("okay i am ready now", opts).unwrap();
    assert!(!cm.affective().is_stop_locked());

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
fn r9_1_turn_n_sync_stop_lock_engages_before_prompt_steering_recording_and_avoids_double_listen() {
    use crate::mind_loop::affective_kernel::{DIM_AROUSED, DIM_LOVE, NUM_AFFECTIVE_DIMS};
    use std::sync::atomic::AtomicU32;
    use wife_mind::relationship::{RelationshipState, SharedMoment};
    use wife_mind::slots::{ExperienceLevel, IntimacyPhaseKind};

    struct TurnNStopSpyBrain {
        emotions: [AtomicU32; NUM_AFFECTIVE_DIMS],
        call_log: Mutex<Vec<String>>,
        listen_system_prompts: Mutex<Vec<String>>,
        stream_emotions: Mutex<Vec<(f32, f32)>>,
        stream_replies: Mutex<std::collections::VecDeque<String>>,
        listen_queue: Mutex<std::collections::VecDeque<String>>,
    }

    impl TurnNStopSpyBrain {
        fn new(replies: Vec<String>, listens: Vec<String>) -> Self {
            Self {
                emotions: std::array::from_fn(|_| AtomicU32::new(0.0f32.to_bits())),
                call_log: Mutex::new(Vec::new()),
                listen_system_prompts: Mutex::new(Vec::new()),
                stream_emotions: Mutex::new(Vec::new()),
                stream_replies: Mutex::new(replies.into_iter().collect()),
                listen_queue: Mutex::new(listens.into_iter().collect()),
            }
        }

        fn dim(&self, idx: usize) -> f32 {
            f32::from_bits(self.emotions[idx].load(Ordering::Acquire))
        }
    }

    impl BrainClient for TurnNStopSpyBrain {
        fn set_live_emotion(&self, dim: usize, value: f32) {
            if dim < NUM_AFFECTIVE_DIMS {
                self.emotions[dim].store(value.to_bits(), Ordering::Release);
            }
        }

        fn stream_turn(
            &self,
            _req: &TurnRequest,
            _cancel: &AtomicBool,
            on_chunk: &mut dyn FnMut(&str),
        ) -> std::result::Result<(), String> {
            self.call_log.lock().push("stream".into());
            self.stream_emotions
                .lock()
                .push((self.dim(DIM_AROUSED), self.dim(DIM_LOVE)));
            let next = self
                .stream_replies
                .lock()
                .pop_front()
                .unwrap_or_else(|| r#"{"inner_thought":"ok","voice":"okay"}"#.into());
            on_chunk(&next);
            Ok(())
        }

        fn adapter_call(
            &self,
            req: &AuxRequest,
            _cancel: &AtomicBool,
        ) -> std::result::Result<String, String> {
            if req.task_id == "listen" {
                self.call_log.lock().push("listen".into());
                if let Some((_, sys)) = req.messages.first() {
                    self.listen_system_prompts.lock().push(sys.clone());
                }
                if let Some(next) = self.listen_queue.lock().pop_front() {
                    return Ok(next);
                }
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
        "wife_r9_1_turn_n_stop_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mind = make_test_mind(&tmp, "r9_1", "Yuki");
    let now = unix_now();

    // Seed stage=3 and an active SharedMoment + prior event so Turn N is genuinely intimate.
    let mut rel = RelationshipState::default();
    rel.stage = 3;
    rel.save(&mind.db);
    let e1 = mind
        .db
        .add_event("user", "come closer", "master", Some(now - 5.0), Default::default())
        .unwrap();
    let _ = SharedMoment::observe(&mind.db, e1, "mutual", true);
    assert!(SharedMoment::recent(&mind.db, now).is_some());

    let spy_brain = Arc::new(TurnNStopSpyBrain::new(
        vec![
            r#"{"inner_thought":"stopping immediately","voice":"okay, I will stop right away."}"#
                .into(),
            r#"{"inner_thought":"welcoming resume","voice":"I am right here with you."}"#.into(),
            r#"{"inner_thought":"casual chat","voice":"sounds good."}"#.into(),
        ],
        vec![
            // Turn 1: explicit STOP during active intimacy.
            json!({
                "intent": "other",
                "note_kind": "none",
                "action_need": "none",
                "intimate_feedback": "leave"
            })
            .to_string(),
            // Turn 2: genuine mutual resume while STOP-locked.
            json!({
                "intent": "other",
                "note_kind": "none",
                "action_need": "none",
                "intimate_feedback": "mutual"
            })
            .to_string(),
            // Turn 3: normal non-intimate chat (listen must run ONLY post-turn!).
            json!({
                "intent": "other",
                "note_kind": "none",
                "action_need": "none"
            })
            .to_string(),
        ],
    ));

    let bus = OutputBus::new();
    let cb = Arc::new(ClingingBreathPlayer::new(
        crate::outputs::voice::companionship_beds::ClingingBreathConfig {
            sink: Arc::new(NullAudioSink::new()),
            assets: crate::outputs::voice::FoleyAssetPool::empty(),
            state_provider: Arc::new(
                crate::outputs::voice::companionship_beds::ClingingBreathContext::default,
            ),
            sidechain: None,
            room_tone_enabled: false,
        },
    ));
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
    let cm = ContinuousMind::with_client_and_extras(ContinuousMindClientConfig {
        mind: Arc::clone(&mind),
        brain: Arc::clone(&spy_brain) as Arc<dyn BrainClient>,
        voice_out,
        output_bus: bus.clone(),
        rt_handle: rt.handle().clone(),
        extras: ContinuousMindExtras {
            clinging_breath: Some(Arc::clone(&cb)),
            sync_post_turn: true,
            ..Default::default()
        },
    });
    set_test_ui_lang(&cm, Lang::En);

    // Enable doll_carrier + aroused + love + IntimatePhase + active Presence contact + pending body SFX.
    let mut hw = cm.policy_authority().snapshot().hardware.clone();
    hw.doll_carrier = true;
    cm.policy_authority().update_hardware(hw);
    cm.affective().sync_baseline_emotions(
        &[("love".into(), 0.88), ("aroused".into(), 0.92)],
        now,
    );
    assert!(spy_brain.dim(DIM_AROUSED) > 0.5);
    assert!(spy_brain.dim(DIM_LOVE) > 0.5);
    cm.world()
        .record_intimate_phase(IntimacyPhaseKind::Mutual, ExperienceLevel::L0, now);
    let gen_before_stop = {
        let mut st = cm.state.lock();
        st.presence.pose = "ear".into();
        st.presence.hand = "waist".into();
        st.presence.hand_action = "caress".into();
        st.presence.contact = "chest_press".into();
        let plan = st
            .presence
            .apply_plan(&BodyPlanInput::default(), true)
            .unwrap();
        cb.enqueue_body_sfx(plan, None, TurnRoute::default())
    };

    // Turn 1 (STOP): listen MUST run synchronously BEFORE stream_turn, zeroing GPU aroused & love
    // for Turn 1 itself, resetting Presence, cancelling body SFX, preventing sex_count increment,
    // and NOT invoking listen a second time in post_turn!
    let mut opts = UserInputOptions::default();
    opts.voice = false;
    cm.handle_user_input("please stop right now", opts.clone())
        .unwrap();

    assert_eq!(
        *spy_brain.call_log.lock(),
        vec!["listen".to_string(), "stream".to_string()],
        "Turn N STOP must run listen synchronously BEFORE stream_turn and never call listen twice"
    );
    assert_eq!(
        spy_brain.stream_emotions.lock()[0],
        (0.0, 0.0),
        "Turn N stream_turn itself must execute with GPU DIM_AROUSED=0.0 and DIM_LOVE=0.0"
    );
    assert!(cm.affective().is_stop_locked());
    assert!(
        cm.world().get_sense_payload(SenseSlotId::IntimatePhase, unix_now()).is_none(),
        "Turn N STOP must clear IntimatePhase"
    );
    assert_eq!(RelationshipState::load(&mind.db).sex_count, 0);
    {
        let st = cm.state.lock();
        assert_eq!(st.presence.hand, "none");
        assert_eq!(st.presence.hand_action, "none");
        assert_eq!(st.presence.contact, "none");
        assert_eq!(st.presence.pose, "beside");
    }
    let gen_after_stop = {
        let mut st = cm.state.lock();
        let plan = st
            .presence
            .apply_plan(&BodyPlanInput::default(), true)
            .unwrap();
        cb.enqueue_body_sfx(plan, None, TurnRoute::default())
    };
    assert!(
        gen_after_stop >= gen_before_stop + 2,
        "Turn N STOP must cancel pending body SFX (before={gen_before_stop}, after={gen_after_stop})"
    );

    // Turn 2 (while STOP-locked): genuine mutual resume runs pre-reply listen with AuxListenFeedback
    // and unlocks STOP lock cleanly BEFORE Turn 2 stream_turn without double listen!
    cm.handle_user_input("okay I want to continue with you", opts.clone())
        .unwrap();
    assert!(!cm.affective().is_stop_locked());
    assert_eq!(
        *spy_brain.call_log.lock(),
        vec![
            "listen".to_string(),
            "stream".to_string(),
            "listen".to_string(),
            "stream".to_string(),
        ],
        "STOP-locked resume must also run pre-reply listen once and reuse it in post_turn"
    );
    let expected_feedback = LocaleContext::new(Lang::En)
        .for_lang(Lang::En)
        .text(wife_i18n::PromptKey::AuxListenFeedback)
        .into_string();
    assert!(
        spy_brain.listen_system_prompts.lock()[1].contains(&expected_feedback),
        "STOP-locked pre-reply listen MUST include AuxListenFeedback so genuine mutual resume works"
    );

    // Turn 3 (normal non-intimate chat): clear IntimatePhase, disable doll_carrier, zero aroused ->
    // listen MUST NOT run pre-reply (stream first, then post-turn listen!).
    let mut hw_daily = cm.policy_authority().snapshot().hardware.clone();
    hw_daily.doll_carrier = false;
    cm.policy_authority().update_hardware(hw_daily);
    cm.world().clear_sense_slot(SenseSlotId::IntimatePhase);
    cm.affective().sync_baseline_emotions(&[], unix_now());
    cm.handle_user_input("what is for lunch today?", opts)
        .unwrap();
    assert_eq!(
        *spy_brain.call_log.lock(),
        vec![
            "listen".to_string(),
            "stream".to_string(),
            "listen".to_string(),
            "stream".to_string(),
            "stream".to_string(),
            "listen".to_string(),
        ],
        "normal non-intimate turn must skip pre-reply listen (0 cost before stream_turn)"
    );

    bus.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}
