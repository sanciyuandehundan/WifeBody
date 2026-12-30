use super::*;
use super::bilingual_sync::BilingualDisplaySync;
use super::duplex::{pcm16le_to_stereo_f32, prepare_pre_speech_mask};
use super::splitter::partition_heard_labels;
use super::workers::{AudioProducer, PlayItem, TurnAudioCache};
use crate::drivers::wasapi_in::aec_monotonic_us;
use crate::drivers::waveout_sink::{Delivery, NullAudioSink};

fn fx(key: &str) -> &'static str {
    static DATA: std::sync::OnceLock<std::collections::HashMap<String, String>> =
        std::sync::OnceLock::new();
    DATA.get_or_init(|| {
        serde_json::from_str(include_str!("../../../../tests/fixtures/voice_out_cjk.json"))
            .expect("valid voice_out_cjk.json")
    })
    .get(key)
    .map(String::as_str)
    .unwrap_or_else(|| panic!("missing fixture key: {key}"))
}

#[test]
fn tts_playback_interrupt_releases_the_full_queue_and_synthesis() {
    struct WaitingSink(mpsc::Sender<()>);
    impl AudioSink for WaitingSink {
        fn play_chunk(&self, _: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
            self.0.send(()).unwrap();
            while !cancel.load(Ordering::Acquire) {
                std::thread::park_timeout(std::time::Duration::from_millis(1));
            }
            Ok(false)
        }
        fn stop(&self) {}
    }

    let rt = tokio::runtime::Runtime::new().unwrap();
    let (sink, playing) = mpsc::channel();
    let (blocked, full) = mpsc::channel();
    let (exit, done) = mpsc::channel();
    let client = TTSClient::with_mock(Arc::new(move |_, flag, send| {
        for i in 0..4 {
            if i == 3 { blocked.send(()).unwrap(); }
            let result = send(AudioChunk {
                pcm: vec![0; 4096], sample_rate: 44100, channels: 2,
                spatial: None, scene: None,
            });
            if result.is_err() {
                exit.send((i, flag.load(Ordering::Acquire))).unwrap();
                return result;
            }
        }
        panic!("unbounded playback queue")
    }));
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: OutputBus::new(),
        tts: Some(client),
        sink: Arc::new(WaitingSink(sink)),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });
    let turn = Turn::new("user", fx("user_long"));
    turn.context.lock().unwrap().insert("channel".into(), json!("voice"));
    assert!(pipe.begin_turn(&turn, &Control::default()));
    pipe.text_turn(&turn, fx("long_reply"));
    pipe.end_turn(&turn);
    let wait = std::time::Duration::from_secs(3);
    playing.recv_timeout(wait).unwrap();
    full.recv_timeout(wait).unwrap();
    let start = std::time::Instant::now();
    let receipt = pipe.playback(turn.id).unwrap();
    pipe.interrupt();
    assert_eq!(done.recv_timeout(wait).unwrap(), (3, true));
    eprintln!("playback worker exit {:?}", start.elapsed());
    assert_eq!(receipt.lock().result, Some("cancelled"));
}

#[test]
fn tts_blocked_audio_stops_on_interrupt_or_receiver_loss() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    for interrupt in [true, false] {
        let cancel = Arc::new(AtomicBool::new(false));
        let (wake, _) = tokio::sync::watch::channel(());
        let (mut tx, rx) = AudioProducer::pipe(rt.handle(), &cancel, &wake);
        let (entered, ready) = mpsc::channel();
        tx.send(PlayItem::TurnEnd).unwrap();
        tx.send(PlayItem::TurnEnd).unwrap();
        assert_eq!(tx.tx.capacity(), 0);
        let blocked = std::thread::spawn(move || {
            entered.send(()).unwrap();
            tx.send(PlayItem::TurnEnd)
        });
        ready.recv().unwrap();
        let start = std::time::Instant::now();
        if interrupt {
            cancel.store(true, Ordering::Release);
            wake.send_replace(());
        } else {
            drop(rx);
        }
        assert!(blocked.join().unwrap().is_err());
        eprintln!("blocked sender exit interrupt={interrupt} {:?}", start.elapsed());
    }
}

#[test]
fn tts_follow_preparation_observes_the_live_turn_flag() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let (entered, ready) = mpsc::channel();
    let (stopped, done) = mpsc::channel();
    let client = TTSClient::with_mock(Arc::new(move |_, cancel, _| {
        entered.send(cancel as *const AtomicBool as usize).unwrap();
        while !cancel.load(Ordering::Acquire) {
            std::thread::park_timeout(std::time::Duration::from_millis(1));
        }
        stopped.send(()).unwrap();
        Ok(())
    }));
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: OutputBus::new(),
        tts: Some(client),
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });
    let turn = Turn::new("user", fx("user_long"));
    turn.context.lock().unwrap().insert("channel".into(), json!("voice"));
    assert!(pipe.begin_turn(&turn, &Control::default()));
    pipe.set_follow_beat(turn.id, 100, fx("long_reply"), Some(fx("long_reply")));
    let token = {
        let mut guard = pipe.current.lock();
        let cur = guard.as_mut().unwrap();
        pipe.start_follow_beat_presynth_locked(cur, &mut Vec::new());
        Arc::clone(&cur.cancel)
    };
    let ptr = ready.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
    assert_eq!(ptr, Arc::as_ptr(&token) as usize);
    let start = std::time::Instant::now();
    pipe.interrupt();
    done.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
    eprintln!("follow worker exit {:?}", start.elapsed());
}

fn make_pipe(db: Option<Arc<Database>>, tts: Option<TTSClient>) -> (VoiceOutPipeline, Arc<NullAudioSink>, Arc<Mutex<Vec<Value>>>, tokio::runtime::Runtime) {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let bus = OutputBus::new();
    let replies = Arc::new(Mutex::new(Vec::new()));
    let r_clone = Arc::clone(&replies);
    bus.subscribe_kinds(
        &[wife_core::output_bus::OutputEventKind::SubtitleDelta],
        Arc::new(move |ev| {
            if let OutputEvent::SubtitleDelta {
                turn_id,
                text,
                voiced,
                is_final,
            } = ev
            {
                r_clone.lock().push(json!({
                    "turn_id": turn_id,
                    "text": text,
                    "voiced": voiced,
                    "final": is_final,
                }));
            }
        }),
    );
    let sink = Arc::new(NullAudioSink::new());
    let mut pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus,
        tts,
        sink: Arc::clone(&sink) as Arc<dyn AudioSink>,
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });
    if let Some(d) = db {
        pipe = pipe.with_db(d);
    }
    (pipe, sink, replies, rt)
}

#[test]
fn translation_failure_keeps_the_other_beat_and_marks_only_the_original() {
    let (pipe, _, replies, _rt) = make_pipe(None, None);
    let turn = Turn::new("user", "M");
    assert!(pipe.begin_text_only(&turn, &Control::default()));
    assert!(pipe.complete_translation(
        TranslationCommit {
            turn_id: turn.id,
            follow_beat: false,
            pause_ms: 0,
            original: "V1",
            subtitle: Some("T1"),
        },
        &turn.cancel,
    ));
    pipe.set_follow_beat(turn.id, 900, "", Some("V2"));
    assert!(pipe.open_beat_gap(turn.id));
    pipe.begin_follow_beat(turn.id, 900);
    assert!(pipe.complete_translation(
        TranslationCommit {
            turn_id: turn.id,
            follow_beat: true,
            pause_ms: 900,
            original: "V2",
            subtitle: None,
        },
        &turn.cancel,
    ));
    pipe.end_turn(&turn);
    let expected_t1_v2 = format!(
        "T1\n{}",
        wife_i18n::global().her().fmt_voice_tag_orig("V2")
    );
    assert_eq!(
        pipe.mobile_reply_text(turn.id).as_deref(),
        Some(expected_t1_v2.as_str())
    );
    assert!(pipe.subtitle_unavailable(turn.id));
    let events = replies.lock();
    assert_eq!(events.iter().filter(|e| e["final"] == true).count(), 1);
    let last = events.last().unwrap();
    assert_eq!(last["text"], expected_t1_v2);
}

#[test]
fn waiting_for_subtitles_honors_timeout_and_cancellation_without_replaying() {
    let sync = BilingualDisplaySync::new();
    {
        let mut state = sync.state.lock();
        state.originals = ["V1".into(), "V2".into()];
        state.follow_text = "T2".into();
    }
    let (tx, rx) = mpsc::channel();
    sync.send_when_ready(move |reply| tx.send(reply.text).unwrap());
    assert!(rx.try_recv().is_err());
    // Zero fallback substitution on timeout: returns None and marks subtitle_unavailable = true.
    assert!(sync.wait_for_display(std::time::Duration::ZERO).is_none());
    assert!(sync.state.lock().subtitle_unavailable);
    assert!(rx.try_recv().is_err());
    let stale = BilingualDisplaySync::new();
    stale.state.lock().originals[0] = "V1".into();
    stale.send_when_ready(|_| panic!("must not send final after abort"));
    stale.mark_aborted();
    assert!(stale.wait_for_display(std::time::Duration::ZERO).is_none());
}

#[test]
fn cleared_audio_forgets_motion_for_independent_synthesis() {
    let (pipe, _sink, _events, _rt) =
        make_pipe(None, Some(TTSClient::unavailable()));
    let mut turn = Turn::new("user", "A");
    turn.voice = false;
    {
        let mut ctx = turn.context.lock().unwrap();
        ctx.insert("motion".into(), json!({"head":"ear","actions":["cup_ear"]}));
        ctx.insert("side".into(), json!("left"));
        ctx.insert("closeness".into(), json!(0.95));
        ctx.insert("asmr_mode".into(), json!(true));
        ctx.insert("scene".into(), json!("asmr_ear_left"));
    }
    assert!(pipe.begin_turn(&turn, &Control::default()));
    pipe.end_turn(&turn);
    assert!(pipe.may_synthesize(Some(turn.id)));
    assert!(pipe.tts_options_for_language("general", "zh").motion.is_some());
    pipe.interrupt();
    pipe.clear_turn_audio();
    assert!(!pipe.may_synthesize(Some(turn.id)));
    assert!(pipe.may_synthesize(None));
    let next = pipe.tts_options_for_language("general", "zh");
    assert!(next.motion.is_none() && !next.asmr_mode);
    assert_eq!(next.scene, "everyday_beside_right");
    assert_eq!(next.closeness, Some(0.20));
}

#[test]
fn playback_updates_existing_events_without_reentering_policy_callbacks() {
    let db = Arc::new(Database::open(":memory:").unwrap());
    let event = db.add_event("output", "A", "she", Some(1.), Default::default()).unwrap();
    let changed = Arc::new(AtomicBool::new(false));
    let called = changed.clone();
    db.set_changed(Some(Arc::new(move || called.store(true, Ordering::Release))));
    let mut receipt = Playback::default();
    receipt.link(db.clone(), event, false);
    assert!(receipt.confirm_chat_text("A", None));
    receipt.finish("forwarded");
    assert!(!changed.load(Ordering::Acquire));
    let row = db.event(event).unwrap();
    assert_eq!(row.kind, "self");
    assert_eq!(row.meta["played"], "text");
    assert_eq!(row.meta["audio_status"], "forwarded");
    db.notify_changed();
    assert!(changed.load(Ordering::Acquire));
}

#[test]
fn first_beat_is_independent_of_cancelled_or_unconfirmed_tail() {
    let db = Arc::new(Database::open(":memory:").unwrap());
    for (offset, end) in ["cancelled", "failed", "forwarded", "partial"].iter().copied().enumerate() {
        let mut receipt = Playback::default();
        let rx = receipt.completion();
        let a = db.add_event("output", "a", "she", Some(1.), Default::default()).unwrap();
        let b = db.add_event("output", "b", "she", Some(2.), Default::default()).unwrap();
        receipt.link(db.clone(), a, false);
        assert_eq!(db.events(Some(&["self"]), 0, 0., 16, None).len(), offset);
        receipt.beat(false, "full");
        assert!(rx.try_recv().is_err());
        receipt.finish(end);
        receipt.finish("full");
        receipt.link(db.clone(), b, true);
        assert_eq!(rx.try_recv().unwrap(), end);
        assert_eq!(receipt.completion().try_recv().unwrap(), end);
        let first = db.event(a).unwrap();
        let tail = db.event(b).unwrap();
        assert_eq!(first.kind, "self");
        assert_eq!(first.meta["played"], "full");
        assert_eq!(tail.kind, "output");
        assert_eq!(tail.meta["played"], end);
    }
}

#[test]
fn test_policy_text_input_no_voice_and_subtitle_and_confirm_gates() {
    let db = Arc::new(Database::open(":memory:").unwrap());
    db.save_requirement(fx("req_no_voice_on_type"), None, Some(1.0), None, Some(&wife_mind::policy::Settings::parse(serde_json::json!({"text_input_voice_reply":false})).unwrap()));
    db.save_requirement(fx("req_no_subtitle"), None, Some(2.0), None, Some(&wife_mind::policy::Settings::parse(serde_json::json!({"reply_subtitles":false})).unwrap()));
    db.save_requirement(fx("req_confirm_send"), None, Some(3.0), None, Some(&wife_mind::policy::Settings::parse(serde_json::json!({"voice_confirm_before_send":true})).unwrap()));

    let fake_tts = Some(TTSClient::unavailable());
    let (pipe, _sink, replies, _rt) = make_pipe(Some(Arc::clone(&db)), fake_tts);

    // Text channel must NOT voice under text_input_voice_reply = false
    let text_turn = Turn::new("user", fx("user_gm"));
    text_turn
        .context
        .lock()
        .unwrap()
        .insert("channel".into(), json!("text"));
    let ctrl = Control::default();
    assert!(!pipe.should_voice(&text_turn, &ctrl));

    // Voice channel IS still allowed to voice
    let mut voice_turn = Turn::new("user", fx("user_gm"));
    voice_turn.input_is_text = false;
    voice_turn
        .context
        .lock()
        .unwrap()
        .insert("channel".into(), json!("voice"));
    assert!(pipe.should_voice(&voice_turn, &ctrl));

    // Reply subtitle policy flag reflects DB policy (reply_subtitles = false)
    assert!(pipe.begin_turn(&text_turn, &ctrl));
    pipe.text_turn(&text_turn, fx("reply_gm"));
    pipe.end_turn(&text_turn);
    let emitted = replies.lock();
    assert!(!emitted.is_empty());
    assert_eq!(emitted.last().unwrap()["voiced"], json!(false));
    assert!(!pipe.current_policy().reply_subtitles);

    // Voice confirm gate: enabled on desktop, suppressed while gaming
    assert!(pipe.requires_voice_confirm(false));
    assert!(!pipe.requires_voice_confirm(true));

    // Global voice off blocks even voice channel
    db.save_requirement(fx("req_text_only"), None, Some(4.0), None, Some(&wife_mind::policy::Settings::parse(serde_json::json!({"voice_reply_enabled":false})).unwrap()));
    assert!(!pipe.should_voice(&voice_turn, &ctrl));
}

#[test]
fn typed_silence_follows_the_input_across_devices_and_blocks_late_synthesis() {
    let db = Arc::new(Database::open(":memory:").unwrap());
    let (pipe, _sink, replies, _rt) =
        make_pipe(Some(db.clone()), Some(TTSClient::unavailable()));
    let control = Control::default();
    let mut policy = PreferencePolicy::default();
    policy.text_input_voice_reply = false;
    for channel in ["desktop", "wife-mobile", "addon", "game"] {
        let mut turn = Turn::new("user", "a");
        turn.set_route(&wife_mind::brain::TurnRoute::new(channel, "one"));
        assert!(!pipe.should_voice_with_policy(&turn, &control, &policy));
        turn.input_is_text = false;
        assert!(pipe.should_voice_with_policy(&turn, &control, &policy));
        turn.voice = false;
        assert!(!pipe.should_voice_with_policy(&turn, &control, &policy));
    }

    let mut typed = Turn::new("user", "a");
    typed.set_route(&wife_mind::brain::TurnRoute::new("wife-mobile", "one"));
    typed.voice = false;
    assert!(pipe.begin_turn(&typed, &control));
    pipe.text_turn(&typed, "m");
    pipe.end_turn(&typed);
    assert!(pipe.may_synthesize(Some(typed.id)));
    pipe.sync_policy(&policy);
    assert!(!pipe.may_synthesize(Some(typed.id)));
    pipe.turn_audio_cache.put(typed.id, "m", (vec![1, 0], 44100, 1));
    assert!(pipe.cached_turn_pcm(typed.id, "m").is_none());

    let mut voice = Turn::new("user", "v");
    voice.input_is_text = false;
    voice.voice = false;
    assert!(pipe.begin_turn(&voice, &control));
    pipe.sync_policy(&policy);
    assert!(pipe.may_synthesize(Some(voice.id)));
    pipe.set_policy_authority(Arc::new(PolicyAuthority::default()));
    assert!(!pipe.may_synthesize(Some(voice.id)));

    db.save_requirement(
        "a",
        None,
        Some(1.),
        None,
        Some(
            &wife_mind::policy::Settings::parse(json!({"text_input_voice_reply":false}))
                .unwrap(),
        ),
    );
    let auth2 = Arc::new(PolicyAuthority::new(
        Default::default(),
        wife_mind::policy::CharacterPolicyOverrides::from_store(db.as_ref()),
    ));
    pipe.set_policy_authority(auth2);
    typed.voice = true;
    assert!(pipe.begin_turn(&typed, &control));
    pipe.text_turn(&typed, "m");
    pipe.end_turn(&typed);
    let events = replies.lock();
    let last = events.last().unwrap();
    assert_eq!(last["voiced"], false);
    assert!(!pipe.may_synthesize(Some(typed.id)));
}

#[test]
fn test_reflex_backchannel_policy_and_barge_in_stop() {
    let db = Arc::new(Database::open(":memory:").unwrap());
    let (pipe, sink, _replies, _rt) = make_pipe(Some(Arc::clone(&db)), None);
    pipe.cue_cache().insert(
        "acknowledge",
        "general",
        AudioChunk {
            pcm: vec![1, 2, 3, 4],
            sample_rate: 44100,
            channels: 1,
            spatial: None,
            scene: None,
        },
    );

    // Plays reflex cue when enabled
    assert!(pipe.play_backchannel_sync("acknowledge", "general"));
    assert_eq!(*sink.chunks_played.lock(), 1);

    // Barge-in interrupt stops cue sink immediately
    pipe.interrupt();
    assert!(sink.stopped.load(Ordering::Relaxed));

    // Policy disables backchannels -> hard blocked
    sink.stopped.store(false, Ordering::SeqCst);
    db.save_requirement(fx("req_no_backchannel"), None, Some(10.0), None, Some(&wife_mind::policy::Settings::parse(serde_json::json!({"backchannels_enabled":false})).unwrap()));
    assert!(!pipe.play_backchannel_sync("acknowledge", "general"));
    assert_eq!(*sink.chunks_played.lock(), 1);
}

#[test]
fn test_split_spoken_unspoken_and_held_back_on_interrupt() {
    let (spoken, unspoken) =
        split_spoken_unspoken(fx("split_full_1"), &[fx("split_s1").to_string()]);
    assert_eq!(spoken, fx("split_s1"));
    assert_eq!(unspoken, fx("split_s2"));

    let (pipe, _sink, _replies, _rt) = make_pipe(None, None);
    let captured = Arc::new(Mutex::new(Vec::<InterruptedUtterance>::new()));
    let cap_clone = Arc::clone(&captured);
    pipe.set_on_held_back(Arc::new(move |info| {
        cap_clone.lock().push(info.clone());
    }));

    let turn = Turn::new("user", fx("user_where_tmrw"));
    assert!(pipe.begin_turn(&turn, &Control::default()));
    pipe.text_turn(&turn, fx("reply_ok_comma"));
    pipe.mark_sentence_heard(turn.id, fx("reply_ok_comma"));
    pipe.set_follow_beat(turn.id, 900, fx("fb_umbrella"), None);
    pipe.open_beat_gap(turn.id);

    let held = pipe.interrupt_beat_gap().expect("should interrupt beat gap");
    assert!(held.follow_beat);
    assert_eq!(held.spoken, fx("reply_ok_comma"));
    assert_eq!(held.unspoken, fx("fb_umbrella"));
    assert_eq!(captured.lock().len(), 1);
}

#[test]
fn test_streaming_splitter_long_story_and_punct_integrity() {
    // 1. First clause merges 1-2 char interjections/pauses (>=3 chars strong end, >=8 chars soft pause)
    let mut sp1 = StreamingSplitter::default();
    assert!(sp1.feed(fx("sp1_a")).is_empty());
    assert!(sp1.feed(fx("sp1_b")).is_empty());
    assert!(sp1.feed(fx("sp1_c")).is_empty());
    assert_eq!(
        sp1.feed(fx("sp1_d")),
        vec![fx("sp1_joined").to_string()]
    );

    let mut sp2 = StreamingSplitter::default();
    assert!(sp2.feed(fx("sp2_ok")).is_empty());
    assert_eq!(sp2.flush(), vec![fx("sp2_ok").to_string()]);

    assert_eq!(StreamingSplitter::default().feed(fx("sp_back")), vec![fx("sp_back")]);
    let mut sp3 = StreamingSplitter::default();
    assert_eq!(sp3.feed(fx("sp3_come")), vec![fx("sp3_come").to_string()]);

    // 2. ~180-char bedtime story fed token-by-token splits smoothly into 3-4 segments
    // and NEVER breaks inside repeated ellipsis/dash/chained marks or before closing quotes/brackets.
    let story = fx("bedtime_story_180");
    assert!((170..=190).contains(&story.chars().count()));

    let mut sp = StreamingSplitter::default();
    let mut segs = Vec::new();
    for ch in story.chars() {
        let s = ch.to_string();
        segs.extend(sp.feed(&s));
    }
    segs.extend(sp.flush());

    assert!(
        (3..=4).contains(&segs.len()),
        "expected 3-4 smooth segments for ~180-char story, got {}: {segs:?}",
        segs.len()
    );
    assert_eq!(segs.concat(), story);
    for seg in &segs {
        assert!(
            !seg.chars()
                .next()
                .is_some_and(wife_core::text::is_clause_end_or_closing),
            "split before closing/chained punct: {seg}"
        );
        assert!(!seg.starts_with(wife_core::text::ELLIPSIS) || seg.starts_with(&wife_core::text::ELLIPSIS.to_string().repeat(2)), "split inside ellipsis: {seg}");
        assert!(!seg.ends_with(wife_core::text::ELLIPSIS) || seg.ends_with(&wife_core::text::ELLIPSIS.to_string().repeat(2)), "split inside ellipsis: {seg}");
        assert!(!seg.starts_with(wife_core::text::EM_DASH) || seg.starts_with(&wife_core::text::EM_DASH.to_string().repeat(2)), "split inside dash: {seg}");
        assert!(!seg.ends_with(wife_core::text::EM_DASH) || seg.ends_with(&wife_core::text::EM_DASH.to_string().repeat(2)), "split inside dash: {seg}");
    }

    // 3. Unpunctuated >72 chars flushes safe prefix via split_tts_text
    let mut sp_long = StreamingSplitter::default();
    let unpunct = fx("unpunct_char").repeat(80);
    let emitted = sp_long.feed(&unpunct);
    assert!(!emitted.is_empty(), "must flush prefix when unpunctuated buffer > 72 chars");
    let mut all = emitted;
    all.extend(sp_long.flush());
    assert_eq!(all.concat(), unpunct);
    assert!(all.iter().all(|s| s.chars().count() <= 72));
}

#[test]
fn test_clean_tts_text_and_tts_options_passthrough() {
    // Pure trim pass-through: no downstream Markdown/emoji scrubbing.
    assert_eq!(clean_tts_text("  hello!  "), "hello!");
    assert_eq!(clean_tts_text(fx("clean_in_1")), fx("clean_in_1").trim());
    assert_eq!(clean_tts_text(fx("clean_in_2")), fx("clean_in_2").trim());

    // Local loopback mock HTTP server accepting all clause requests; keep Tokio runtime alive until exit.
    let rt = tokio::runtime::Runtime::new().unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let captured_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_c = Arc::clone(&captured_bodies);
    let stop_srv = Arc::new(AtomicBool::new(false));
    let stop_srv_c = Arc::clone(&stop_srv);
    let srv_handle = std::thread::spawn(move || {
        use std::io::{Read, Write};
        while !stop_srv_c.load(Ordering::Relaxed) {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if stop_srv_c.load(Ordering::Relaxed) {
                break;
            }
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut content_len = 0usize;
            let mut header_end = None;
            while let Ok(n) = stream.read(&mut tmp) {
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let hdr_str = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr_str.lines() {
                            if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                                content_len = rest.trim().parse().unwrap_or(0);
                            }
                        }
                        header_end = Some(pos + 4);
                    }
                }
                if let Some(he) = header_end {
                    if buf.len() >= he + content_len {
                        if let Ok(v) = serde_json::from_slice::<Value>(&buf[he..he + content_len]) {
                            cap_c.lock().push(v);
                        }
                        break;
                    }
                }
            }
            if header_end.is_none() {
                continue;
            }
            let mut body = Vec::new();
            body.extend_from_slice(b"WIFEPCM1");
            body.extend_from_slice(&44100u32.to_le_bytes());
            body.extend_from_slice(&2u16.to_le_bytes());
            body.extend_from_slice(&2u16.to_le_bytes());
            body.extend_from_slice(&[0u8; 64]);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(&body);
        }
    });

    let bus = OutputBus::new();
    let done_rx = {
        let (tx, rx) = std::sync::mpsc::channel();
        bus.subscribe_kinds(
            &[wife_core::output_bus::OutputEventKind::ReplyAudioDone],
            Arc::new(move |ev| {
                if let OutputEvent::ReplyAudioDone {
                    turn_id,
                    delivered_text,
                    status,
                } = ev
                {
                    let _ = tx.send(json!({
                        "turn_id": turn_id,
                        "delivered_text": delivered_text,
                        "played": status == "full",
                        "audio_status": status,
                    }));
                }
            }),
        );
        rx
    };
    let sink = Arc::new(NullAudioSink::new());
    let cap_m = Arc::clone(&captured_bodies);
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus,
        tts: Some(TTSClient::with_mock(Arc::new(move |payload, _cancel, on_chunk| {
            cap_m.lock().push(payload.clone());
            on_chunk(AudioChunk {
                pcm: vec![0u8; 64],
                sample_rate: 44100,
                channels: 2,
                spatial: None,
                scene: None,
            })
        }))),
        sink: Arc::clone(&sink) as Arc<dyn AudioSink>,
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });

    let turn = Turn::new("user", fx("user_ear_whisper"));
    {
        let mut ctx = turn.context.lock().unwrap();
        ctx.insert("channel".into(), json!("voice"));
        ctx.insert("session".into(), json!("desktop-main"));
        ctx.insert("ref_lang".into(), json!(fx("lang_ja_alt")));
        ctx.insert("text_lang".into(), json!(fx("lang_ja_alt")));
        ctx.insert("asmr_mode".into(), json!(true));
        ctx.insert("closeness".into(), json!(0.92));
        ctx.insert("side".into(), json!("left"));
        ctx.insert("scene".into(), json!("asmr_ear_left"));
        ctx.insert(
            "motion".into(),
            json!({"head": "ear", "to": "ear", "side": "left", "voice": "whisper", "utterance": 42}),
        );
    }
    let mut ctrl = Control::default();
    ctrl.tts_emotion = "affectionate".into();

    assert!(pipe.begin_turn(&turn, &ctrl));
    sink.stopped.store(false, Ordering::SeqCst);
    pipe.text_turn(&turn, &format!("{}{}", fx("ear_c1"), fx("ear_c2")));
    pipe.end_turn(&turn);

    let done_ev = done_rx
        .recv_timeout(std::time::Duration::from_secs(3))
        .expect("tts synthesis worker should finish");
    assert_eq!(done_ev["turn_id"], json!(turn.id));
    assert_eq!(done_ev["played"], json!(true));
    assert_eq!(done_ev["audio_status"], json!("full"));

    stop_srv.store(true, Ordering::SeqCst);
    let _ = std::net::TcpStream::connect(addr);
    let _ = srv_handle.join();

    assert_eq!(
        pipe.dispatched_tts_clauses(),
        vec![fx("ear_c1").to_string(), fx("ear_c2").to_string()]
    );
    let sent_list = captured_bodies.lock().clone();
    assert_eq!(sent_list.len(), 2, "parentheses are preserved without stage_dir_re: {sent_list:?}");
    assert_eq!(sent_list[0]["text"], json!(fx("ear_c1")));
    for sent in &sent_list {
        assert_eq!(sent["emotion"], json!("affectionate"));
        assert_eq!(sent["ref_lang"], json!(fx("lang_ja_alt")));
        assert_eq!(sent["text_lang"], json!(fx("lang_ja_alt")));
        assert_eq!(sent["asmr_mode"], json!(true));
        assert_eq!(sent["closeness"], json!(0.92));
        assert_eq!(sent["side"], json!("left"));
        assert_eq!(sent["scene"], json!("asmr_ear_left"));
        assert_eq!(sent["motion"]["head"], json!("ear"));
        assert_eq!(sent["motion"]["side"], json!("left"));
        assert_eq!(sent["utterance"], json!(turn.id));
    }
}

#[test]
fn test_voice_out_ducks_sleep_ambience_during_backchannel() {
    use crate::outputs::voice::sleep_ambience_dsp::{SleepAmbienceStream, SleepSoundKind, SLEEP_SR};

    struct DuckProbeSink {
        ambience: Arc<SleepAmbience>,
        ducked_peak: Mutex<f32>,
    }
    impl AudioSink for DuckProbeSink {
        fn play_chunk(&self, _chunk: &AudioChunk, _cancel: &AtomicBool) -> anyhow::Result<bool> {
            let mut stream = SleepAmbienceStream::new(SleepSoundKind::WhiteNoise, SLEEP_SR, 1.0, 0.2, 7);
            let mut last_peak = 1.0f32;
            for _ in 0..8 {
                if let Some(blk) = self.ambience.next_block(&mut stream, (SLEEP_SR / 10) as usize) {
                    last_peak = blk.iter().map(|f| f[0].abs().max(f[1].abs())).fold(0.0f32, f32::max);
                }
            }
            *self.ducked_peak.lock() = last_peak;
            Ok(true)
        }
        fn stop(&self) {}
    }

    let rt = tokio::runtime::Runtime::new().unwrap();
    let ambience = Arc::new(SleepAmbience::new(true));
    ambience.user_intent(wife_mind::intuition::Immediate::Bedtime);
    assert!(ambience.active());

    // Warm up sleep-ambience envelope to steady state before asserting speech ducking.
    let mut warm_stream = SleepAmbienceStream::new(SleepSoundKind::WhiteNoise, SLEEP_SR, 1.0, 0.2, 7);
    let mut full_peak = 0.0f32;
    for _ in 0..40 {
        if let Some(blk) = ambience.next_block(&mut warm_stream, (SLEEP_SR / 10) as usize) {
            full_peak = blk.iter().map(|f| f[0].abs().max(f[1].abs())).fold(0.0f32, f32::max);
        }
    }
    assert!(full_peak > 0.05);

    let probe = Arc::new(DuckProbeSink {
        ambience: Arc::clone(&ambience),
        ducked_peak: Mutex::new(full_peak),
    });
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: OutputBus::new(),
        tts: None,
        sink: Arc::clone(&probe) as Arc<dyn AudioSink>,
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: Some(Arc::clone(&ambience)),
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });

    pipe.cue_cache().insert(
        "listen",
        "general",
        AudioChunk {
            pcm: vec![0u8; 64],
            sample_rate: 44100,
            channels: 1,
            spatial: None,
            scene: None,
        },
    );
    assert!(pipe.play_backchannel("listen", "general"));
    for _ in 0..50 {
        if *probe.ducked_peak.lock() < full_peak * 0.45 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let ducked = *probe.ducked_peak.lock();
    assert!(ducked < full_peak * 0.45, "expected speech ducking: {ducked} vs {full_peak}");
}

#[test]
fn test_stereo_pcm_roundtrip_with_spl_lock_and_stitcher() {
    let sr = 44100u32;
    // Build full-scale 0 dBFS sine stereo; peak after HeadsetSplLock + ContinuousStreamStitcher must be <= 0.88.
    let mut raw_pcm = Vec::with_capacity(2048 * 4);
    for i in 0..2048 {
        let phase = 2.0 * std::f32::consts::PI * 440.0 * (i as f32) / (sr as f32);
        let s = (phase.sin() * 32767.0).round() as i16;
        raw_pcm.extend_from_slice(&s.to_le_bytes());
        raw_pcm.extend_from_slice(&s.to_le_bytes());
    }
    let mut stitcher = ContinuousStreamStitcher::new(sr, 14.0, HeadsetSplLock::default());
    let mut frames = Vec::new();
    pcm16le_to_stereo_f32(&raw_pcm, &mut frames);
    let mut emitted = stitcher.push_segment(&frames);
    emitted.extend(stitcher.flush());
    assert_eq!(emitted.len(), frames.len());
    let peak = emitted
        .iter()
        .fold(0.0f32, |acc, &[l, r]| acc.max(l.abs()).max(r.abs()));
    assert!(
        peak <= 0.885 && peak > 0.01,
        "HeadsetSplLock + ContinuousStreamStitcher peak out of safe range: actual={peak}"
    );
    let bytes = stereo_f32_to_pcm16(&emitted);
    assert_eq!(bytes.len(), raw_pcm.len());
}

#[test]
fn test_voice_out_stream_ended_vs_audio_done_held_back_and_beat_barrier() {
    use std::io::{Read, Write};
    use std::sync::atomic::AtomicUsize;

    // Local loopback mock TTS server returning valid mono PCM chunks per clause.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop_srv = Arc::new(AtomicBool::new(false));
    let stop_srv_c = Arc::clone(&stop_srv);
    let srv_handle = std::thread::spawn(move || {
        while !stop_srv_c.load(Ordering::Relaxed) {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if stop_srv_c.load(Ordering::Relaxed) {
                break;
            }
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut content_len = 0usize;
            let mut header_end = None;
            while let Ok(n) = stream.read(&mut tmp) {
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let hdr_str = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr_str.lines() {
                            if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                                content_len = rest.trim().parse().unwrap_or(0);
                            }
                        }
                        header_end = Some(pos + 4);
                    }
                }
                if let Some(he) = header_end {
                    if buf.len() >= he + content_len {
                        break;
                    }
                }
            }
            if header_end.is_none() {
                continue;
            }
            let mut body = Vec::new();
            body.extend_from_slice(b"WIFEPCM1");
            body.extend_from_slice(&24000u32.to_le_bytes());
            body.extend_from_slice(&1u16.to_le_bytes());
            body.extend_from_slice(&2u16.to_le_bytes());
            body.extend_from_slice(&[0u8; 64]);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(&body);
        }
    });

    struct GatedSink {
        calls: AtomicUsize,
        block_on_call: usize,
        entered_tx: Mutex<Option<mpsc::Sender<()>>>,
        release: Arc<AtomicBool>,
    }
    impl AudioSink for GatedSink {
        fn play_chunk(&self, _chunk: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            if n == self.block_on_call {
                if let Some(tx) = self.entered_tx.lock().take() {
                    let _ = tx.send(());
                }
                while !self.release.load(Ordering::Acquire) && !cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                if cancel.load(Ordering::Relaxed) {
                    return Ok(false);
                }
            }
            Ok(!cancel.load(Ordering::Relaxed))
        }
        fn stop(&self) {}
    }

    let rt = tokio::runtime::Runtime::new().unwrap();

    // 1. end() called while clause 2 is still playing -> is_speaking() stays true and interrupt captures held_back.
    let (entered_tx, entered_rx) = mpsc::channel();
    let release = Arc::new(AtomicBool::new(false));
    let sink = Arc::new(GatedSink {
        calls: AtomicUsize::new(0),
        block_on_call: 2,
        entered_tx: Mutex::new(Some(entered_tx)),
        release: Arc::clone(&release),
    });
    let bus = OutputBus::new();
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: Some(TTSClient::with_mock(Arc::new(|_payload, _cancel, on_chunk| {
            on_chunk(AudioChunk {
                pcm: vec![0u8; 64],
                sample_rate: 24000,
                channels: 1,
                spatial: None,
                scene: None,
            })
        }))),
        sink: Arc::clone(&sink) as Arc<dyn AudioSink>,
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });

    let turn = Turn::new("user", fx("user_long"));
    turn.context.lock().unwrap().insert("channel".into(), json!("voice"));
    assert!(pipe.begin_turn(&turn, &Control::default()));
    pipe.text_turn(
        &turn,
        fx("long_reply"),
    );
    pipe.end_turn(&turn);

    entered_rx
        .recv_timeout(std::time::Duration::from_secs(3))
        .expect("second clause should enter play_chunk");
    assert!(
        pipe.is_speaking(),
        "is_speaking() must stay true after end() while TTS playback is still in progress"
    );

    let held = pipe
        .interrupt_with_held_back()
        .expect("interrupt during playback after end() must preserve held_back");
    assert_eq!(held.spoken, fx("long_c1"));
    assert_eq!(pipe.heard(turn.id), fx("long_c1"));
    assert_eq!(pipe.heard_and_unspoken(turn.id).1, held.unspoken);
    assert!(
        held.unspoken.contains(fx("long_c2_part")),
        "unexpected unspoken: {}",
        held.unspoken
    );
    assert!(!pipe.is_speaking(), "is_speaking() must become false after interrupt");

    // 2. Voiced turn with whitespace-only text -> is_speaking() cleanly resets to false after end().
    let empty_turn = Turn::new("user", fx("user_nod"));
    empty_turn.context.lock().unwrap().insert("channel".into(), json!("voice"));
    assert!(pipe.begin_turn(&empty_turn, &Control::default()));
    pipe.text_turn(&empty_turn, "   ");
    pipe.end_turn(&empty_turn);
    assert!(
        !pipe.is_speaking(),
        "voiced turn with zero meaningful TTS clauses must not stay stuck speaking"
    );

    // 3. open_beat_gap must wait until beat 1 finishes before emitting AiSpeaking: false.
    let (b1_entered_tx, b1_entered_rx) = mpsc::channel();
    let b1_release = Arc::new(AtomicBool::new(false));
    let sink2 = Arc::new(GatedSink {
        calls: AtomicUsize::new(0),
        block_on_call: 1,
        entered_tx: Mutex::new(Some(b1_entered_tx)),
        release: Arc::clone(&b1_release),
    });
    let bus2 = OutputBus::new();
    let ai_speaking_false_seen = Arc::new(AtomicBool::new(false));
    let flag_c = Arc::clone(&ai_speaking_false_seen);
    bus2.subscribe_kinds(
        &[wife_core::output_bus::OutputEventKind::AiSpeaking],
        Arc::new(move |ev| {
            if matches!(ev, OutputEvent::AiSpeaking { speaking: false, .. }) {
                flag_c.store(true, Ordering::SeqCst);
            }
        }),
    );
    let pipe2 = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus2,
        tts: Some(TTSClient::with_mock(Arc::new(|_payload, _cancel, on_chunk| {
            on_chunk(AudioChunk {
                pcm: vec![0u8; 64],
                sample_rate: 24000,
                channels: 1,
                spatial: None,
                scene: None,
            })
        }))),
        sink: Arc::clone(&sink2) as Arc<dyn AudioSink>,
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    }));
    let beat_turn = Turn::new("user", fx("user_going_out"));
    beat_turn.context.lock().unwrap().insert("channel".into(), json!("voice"));
    assert!(pipe2.begin_turn(&beat_turn, &Control::default()));
    pipe2.text_turn(&beat_turn, fx("beat1_ok"));
    pipe2.set_follow_beat(beat_turn.id, 500, fx("beat2_umbrella"), None);

    b1_entered_rx
        .recv_timeout(std::time::Duration::from_secs(3))
        .expect("beat 1 should enter play_chunk");
    // begin() calls interrupt() which emits AiSpeaking:false; reset flag to observe open_beat_gap cleanly.
    ai_speaking_false_seen.store(false, Ordering::SeqCst);

    let pipe2_bg = Arc::clone(&pipe2);
    let tid = beat_turn.id;
    let gap_thread = std::thread::spawn(move || {
        pipe2_bg.open_beat_gap(tid);
    });
    std::thread::sleep(std::time::Duration::from_millis(80));
    assert!(
        !ai_speaking_false_seen.load(Ordering::SeqCst),
        "open_beat_gap must NOT emit AiSpeaking:false while beat 1 audio is still playing"
    );
    b1_release.store(true, Ordering::Release);
    gap_thread.join().unwrap();
    assert!(
        ai_speaking_false_seen.load(Ordering::SeqCst),
        "open_beat_gap must emit AiSpeaking:false once beat 1 finishes"
    );
    pipe2.interrupt();

    stop_srv.store(true, Ordering::SeqCst);
    let _ = std::net::TcpStream::connect(addr);
    let _ = srv_handle.join();
}

#[test]
fn test_p1_12_split_spoken_unspoken_preserves_uncompleted_clause() {
    // When a clause is interrupted after its first packet before ClauseEnd, heard is empty
    let full = fx("wind_full");
    let (spoken, unspoken) = split_spoken_unspoken(full, &[]);
    assert!(spoken.is_empty());
    assert_eq!(unspoken, full);

    // Once clause 1 completes (ClauseEnd committed) and clause 2 is interrupted mid-stream
    let (spoken2, unspoken2) = split_spoken_unspoken(full, &[fx("wind_c1").to_string()]);
    assert_eq!(spoken2, fx("wind_c1"));
    assert_eq!(unspoken2, fx("wind_c2"));
}

#[test]
fn test_clean_tts_text_is_pure_trim_passthrough() {
    assert_eq!(clean_tts_text("  hello!  "), "hello!");
    assert_eq!(clean_tts_text("plain {braces} kept"), "plain {braces} kept");
    assert_eq!(clean_tts_text(fx("clean_parens")), fx("clean_parens"));
}

#[test]
fn completed_pcm_is_scoped_to_the_reply_turn() {
    let cache = TurnAudioCache::default();
    let pcm = (vec![1, 0, 2, 0], 48000, 2);
    cache.begin(7, true);
    cache.put(7, fx("cache_gm"), pcm.clone());
    assert_eq!(cache.get(7, fx("cache_gm")), Some(pcm));
    assert!(cache.get(8, fx("cache_gm")).is_none());
    assert!(cache.get(7, fx("cache_gn")).is_none());
}

#[test]
fn test_clean_tts_text_preserves_parentheses_and_natural_language() {
    assert_eq!(clean_tts_text(fx("clean_parens")), fx("clean_parens"));
    assert_eq!(clean_tts_text(fx("clean_bold_out")), fx("clean_bold_out"));
}

#[test]
fn test_synthesize_oneshot_pcm_direct_bilingual_voice_and_missing_voice_error() {
    use std::io::{Read, Write};

    let tts_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let tts_addr = tts_listener.local_addr().unwrap();
    let tts_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let tts_b_c = Arc::clone(&tts_bodies);
    let stop_tts = Arc::new(AtomicBool::new(false));
    let stop_tts_c = Arc::clone(&stop_tts);
    let tts_handle = std::thread::spawn(move || {
        while !stop_tts_c.load(Ordering::Relaxed) {
            let Ok((mut stream, _)) = tts_listener.accept() else {
                break;
            };
            if stop_tts_c.load(Ordering::Relaxed) {
                break;
            }
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut content_len = 0usize;
            let mut header_end = None;
            while let Ok(n) = stream.read(&mut tmp) {
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let hdr = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr.lines() {
                            if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                                content_len = rest.trim().parse().unwrap_or(0);
                            }
                        }
                        header_end = Some(pos + 4);
                    }
                }
                if let Some(he) = header_end {
                    if buf.len() >= he + content_len {
                        if let Ok(v) = serde_json::from_slice::<Value>(&buf[he..he + content_len]) {
                            tts_b_c.lock().push(v);
                        }
                        break;
                    }
                }
            }
            let mut body = Vec::new();
            body.extend_from_slice(b"WIFEPCM1");
            body.extend_from_slice(&24000u32.to_le_bytes());
            body.extend_from_slice(&1u16.to_le_bytes());
            body.extend_from_slice(&2u16.to_le_bytes());
            body.extend_from_slice(&[1u8; 64]);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(&body);
        }
    });

    let rt = tokio::runtime::Runtime::new().unwrap();
    let tts_m = Arc::clone(&tts_bodies);
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: OutputBus::new(),
        tts: Some(TTSClient::with_mock(Arc::new(move |payload, _cancel, on_chunk| {
            tts_m.lock().push(payload.clone());
            on_chunk(AudioChunk {
                pcm: vec![1u8; 64],
                sample_rate: 24000,
                channels: 1,
                spatial: None,
                scene: None,
            })
        }))),
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: "kai_ref.wav".into(),
        voice_dir: "voices/kai".into(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });

    // 1. Direct Japanese `voice` feeds Zonos3 cleanly and sanitizes laugh-trap sobs
    let (pcm, sr, ch) = rt
        .block_on(pipe.synthesize_oneshot_pcm_with_voice(
            fx("oneshot_gn_zh"),
            Some(fx("ja_oneshot_input")),
            "languid",
            fx("lang_ja"),
        ))
        .expect("oneshot synthesis with Japanese voice should succeed");

    assert_eq!((sr, ch), (24000, 1));
    assert_eq!(pcm.len(), 128);
    let sent = tts_bodies.lock().clone();
    assert_eq!(sent.len(), 2, "expected 2 Japanese clauses, got {sent:?}");
    assert_eq!(sent[0]["text"], json!(fx("ja_oyasumi")));
    assert_eq!(sent[1]["text"], json!(fx("ja_saki_neru")));
    for req in &sent {
        assert_eq!(req["ref_lang"], json!("ja"));
        assert_eq!(req["text_lang"], json!("ja"));
        assert_eq!(req["emotion"], json!("languid"));
        assert_eq!(req["voice_dir"], json!("voices/kai"));
    }

    // 2. Bilingual role missing valid target-language voice rejects cleanly without sending Chinese to Zonos3
    tts_bodies.lock().clear();
    let missing_res = rt.block_on(pipe.synthesize_oneshot_pcm_with_voice(
        fx("oneshot_missing_ja"),
        None,
        "general",
        fx("lang_ja_alt"),
    ));
    assert!(missing_res.is_err());
    assert!(tts_bodies.lock().is_empty(), "must never send Chinese text to Japanese Zonos3");

    stop_tts.store(true, Ordering::SeqCst);
    let _ = std::net::TcpStream::connect(tts_addr);
    let _ = tts_handle.join();
}

#[test]
fn test_streaming_splitter_merges_short_ellipsis_opening() {
    // 1-2 char ellipsis openers merge into the next clause cleanly.
    for sample in [
        fx("ell_1"),
        fx("ell_2"),
    ] {
        let mut sp = StreamingSplitter::default();
        let mut segs = sp.feed(sample);
        segs.extend(sp.flush());
        assert_eq!(
            segs.len(),
            1,
            "short ellipsis opener should merge into next clause for {sample:?}, got {segs:?}"
        );
        assert_eq!(segs[0], sample);
    }
}

#[test]
fn test_voice_out_sync_releases_reply_delta_on_play_chunk_and_instant_in_text_mode() {
    use std::io::{Read, Write};
    use std::sync::atomic::AtomicUsize;

    // 1. Text-only silent mode: emit SubtitleDelta immediately on text_turn().
    let (silent_pipe, _sink, silent_replies, _silent_rt) = make_pipe(None, None);
    let silent_turn = Turn::new("user", fx("user_silent_test"));
    assert!(silent_pipe.begin_turn(&silent_turn, &Control::default()));
    silent_pipe.text_turn(&silent_turn, fx("silent_immediate"));
    {
        let evs = silent_replies.lock();
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0]["text"], json!(fx("silent_immediate")));
        assert_eq!(evs[0]["final"], json!(false));
    }
    silent_pipe.end_turn(&silent_turn);
    assert_eq!(silent_replies.lock().last().unwrap()["final"], json!(true));

    // 2. Voiced mode: release each clause delta only when its audio enters play_chunk.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop_srv = Arc::new(AtomicBool::new(false));
    let stop_srv_c = Arc::clone(&stop_srv);
    let srv_handle = std::thread::spawn(move || {
        while !stop_srv_c.load(Ordering::Relaxed) {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if stop_srv_c.load(Ordering::Relaxed) {
                break;
            }
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut content_len = 0usize;
            let mut header_end = None;
            while let Ok(n) = stream.read(&mut tmp) {
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let hdr = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr.lines() {
                            if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                                content_len = rest.trim().parse().unwrap_or(0);
                            }
                        }
                        header_end = Some(pos + 4);
                    }
                }
                if let Some(he) = header_end {
                    if buf.len() >= he + content_len {
                        break;
                    }
                }
            }
            if header_end.is_none() {
                continue;
            }
            let mut body = Vec::new();
            body.extend_from_slice(b"WIFEPCM1");
            body.extend_from_slice(&24000u32.to_le_bytes());
            body.extend_from_slice(&1u16.to_le_bytes());
            body.extend_from_slice(&2u16.to_le_bytes());
            body.extend_from_slice(&[0u8; 64]);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(&body);
        }
    });

    struct StepGateSink {
        calls: AtomicUsize,
        entered_tx: mpsc::Sender<usize>,
        allow_up_to: Arc<AtomicUsize>,
        fail_drain: AtomicBool,
    }
    impl AudioSink for StepGateSink {
        fn play_chunk(&self, _chunk: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            let _ = self.entered_tx.send(n);
            while self.allow_up_to.load(Ordering::Acquire) < n && !cancel.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Ok(!cancel.load(Ordering::Relaxed))
        }
        fn drain(&self, _turn: i64, _cancel: &AtomicBool) -> Delivery {
            if self.fail_drain.load(Ordering::Acquire) {
                Delivery::Failed
            } else {
                Delivery::Played
            }
        }
        fn stop(&self) {}
    }

    let rt = tokio::runtime::Runtime::new().unwrap();
    let bus = OutputBus::new();
    let replies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let r_c = Arc::clone(&replies);
    bus.subscribe_kinds(
        &[wife_core::output_bus::OutputEventKind::SubtitleDelta],
        Arc::new(move |ev| {
            if let OutputEvent::SubtitleDelta {
                turn_id,
                text,
                voiced,
                is_final,
            } = ev
            {
                r_c.lock().push(json!({
                    "turn_id": turn_id,
                    "text": text,
                    "voiced": voiced,
                    "final": is_final,
                }));
            }
        }),
    );
    let (done_tx, done_rx) = mpsc::channel();
    bus.subscribe_kinds(
        &[wife_core::output_bus::OutputEventKind::ReplyAudioDone],
        Arc::new(move |ev| {
            if let OutputEvent::ReplyAudioDone {
                turn_id,
                delivered_text,
                status,
            } = ev
            {
                let _ = done_tx.send(json!({
                    "turn_id": turn_id,
                    "delivered_text": delivered_text,
                    "played": status == "full",
                    "audio_status": status,
                }));
            }
        }),
    );

    let (entered_tx, entered_rx) = mpsc::channel();
    let allow_up_to = Arc::new(AtomicUsize::new(0));
    let sink = Arc::new(StepGateSink {
        calls: AtomicUsize::new(0),
        entered_tx,
        allow_up_to: Arc::clone(&allow_up_to),
        fail_drain: AtomicBool::new(false),
    });
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus,
        tts: Some(TTSClient::with_mock(Arc::new(|_payload, _cancel, on_chunk| {
            on_chunk(AudioChunk {
                pcm: vec![0u8; 64],
                sample_rate: 24000,
                channels: 1,
                spatial: None,
                scene: None,
            })
        }))),
        sink: Arc::clone(&sink) as Arc<dyn AudioSink>,
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });

    let turn = Turn::new("user", fx("user_av_sync"));
    turn.context.lock().unwrap().insert("channel".into(), json!("voice"));
    assert!(pipe.begin_turn(&turn, &Control::default()));
    pipe.text_turn(&turn, fx("sync_c1"));

    // Wait for clause 1 to enter play_chunk: only clause 1 delta should be released.
    assert_eq!(
        entered_rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap(),
        1
    );
    {
        let evs = replies.lock();
        assert_eq!(evs.len(), 1, "only clause 1 should be released on play_chunk #1: {evs:?}");
        assert_eq!(evs[0]["text"], json!(fx("sync_c1")));
        assert_eq!(evs[0]["final"], json!(false));
    }

    // Clause 1 is already in playback when the mind emits clause 2.
    pipe.text_turn(&turn, fx("sync_c2"));
    pipe.end_turn(&turn);
    // Release clause 1 and wait for clause 2 to enter play_chunk before asserting clause 2 delta.
    allow_up_to.store(1, Ordering::Release);
    assert_eq!(
        entered_rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap(),
        2
    );
    {
        let evs = replies.lock();
        assert_eq!(evs.len(), 2, "clause 2 should be released on play_chunk #2: {evs:?}");
        assert_eq!(evs[1]["text"], json!(fx("sync_both")));
        assert_eq!(evs[1]["final"], json!(false));
    }

    // Release clause 2 and await completion: final=true carries full ordered text.
    allow_up_to.store(2, Ordering::Release);
    done_rx
        .recv_timeout(std::time::Duration::from_secs(3))
        .expect("ReplyAudioDone should fire");
    {
        let evs = replies.lock();
        assert_eq!(evs.len(), 3, "expected 2 deltas + 1 final: {evs:?}");
        assert_eq!(evs[2]["final"], json!(true));
        assert_eq!(evs[2]["text"], json!(fx("sync_both")));
    }

    let cached = pipe.cached_turn_pcm(turn.id, fx("sync_both")).unwrap();
    assert!(!cached.0.is_empty());
    assert!(pipe.cached_turn_pcm(turn.id + 1, fx("sync_both")).is_none());

    // Device write fails on drain after enqueue; must not record as spoken or cache audio.
    allow_up_to.store(usize::MAX, Ordering::Release);
    sink.fail_drain.store(true, Ordering::Release);
    let db = Arc::new(Database::open(":memory:").unwrap());
    let event = db.add_event("output", "ABCD", "she", Some(1.), Default::default()).unwrap();
    let failed = Turn::new("user", "A");
    assert!(pipe.begin_turn(&failed, &Control::default()));
    let playback = pipe.playback(failed.id).unwrap();
    playback.lock().link(db.clone(), event, false);
    let done = playback.lock().completion();
    pipe.text_turn(&failed, "ABCD");
    pipe.end_turn(&failed);
    let result = done_rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
    assert_eq!(result["played"], false);
    assert_eq!(result["audio_status"], "failed");
    assert_eq!(done.try_recv().unwrap(), "failed");
    let saved = db.event(event).unwrap();
    assert_eq!(saved.kind, "output");
    assert_eq!(saved.meta["played"], "failed");
    assert!(pipe.cached_turn_pcm(failed.id, "ABCD").is_none());

    // 3. TTS failure fallback: still emits ordered text and final=true without hanging.
    stop_srv.store(true, Ordering::SeqCst);
    let _ = std::net::TcpStream::connect(addr);
    let _ = srv_handle.join();

    let (fb_pipe, _fb_sink, fb_replies, _fb_rt) =
        make_pipe(None, Some(TTSClient::unavailable()));
    let (fb_done_tx, fb_done_rx) = mpsc::channel();
    fb_pipe.output_bus.subscribe_kinds(
        &[wife_core::output_bus::OutputEventKind::ReplyAudioDone],
        Arc::new(move |ev| {
            let _ = fb_done_tx.send(ev.clone());
        }),
    );
    let fb_turn = Turn::new("user", fx("user_fb_test"));
    fb_turn.context.lock().unwrap().insert("channel".into(), json!("voice"));
    assert!(fb_pipe.begin_turn(&fb_turn, &Control::default()));
    fb_pipe.text_turn(&fb_turn, fx("fb_text"));
    fb_pipe.end_turn(&fb_turn);
    fb_done_rx
        .recv_timeout(std::time::Duration::from_secs(3))
        .expect("fallback turn must complete without hanging");
    let fb_evs = fb_replies.lock();
    assert!(
        fb_evs.iter().any(|e| e["final"] == json!(true)
            && e["text"] == json!(fx("fb_text"))),
        "fallback must deliver complete final text: {fb_evs:?}"
    );
}

#[test]
fn test_synthesize_oneshot_pcm_carries_binaural_spatial_scene_and_stereo() {
    use std::io::{Read, Write};

    let tts_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let tts_addr = tts_listener.local_addr().unwrap();
    let tts_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let tts_b_c = Arc::clone(&tts_bodies);
    let stop_tts = Arc::new(AtomicBool::new(false));
    let stop_tts_c = Arc::clone(&stop_tts);
    let tts_handle = std::thread::spawn(move || {
        while !stop_tts_c.load(Ordering::Relaxed) {
            let Ok((mut stream, _)) = tts_listener.accept() else {
                break;
            };
            if stop_tts_c.load(Ordering::Relaxed) {
                break;
            }
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut content_len = 0usize;
            let mut header_end = None;
            while let Ok(n) = stream.read(&mut tmp) {
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let hdr = String::from_utf8_lossy(&buf[..pos]);
                        for line in hdr.lines() {
                            if let Some(rest) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                                content_len = rest.trim().parse().unwrap_or(0);
                            }
                        }
                        header_end = Some(pos + 4);
                    }
                }
                if let Some(he) = header_end {
                    if buf.len() >= he + content_len {
                        if let Ok(v) = serde_json::from_slice::<Value>(&buf[he..he + content_len]) {
                            tts_b_c.lock().push(v);
                        }
                        break;
                    }
                }
            }
            if header_end.is_none() {
                continue;
            }
            // Return 44.1 kHz 2-channel binaural stereo WIFEPCM1.
            let mut body = Vec::new();
            body.extend_from_slice(b"WIFEPCM1");
            body.extend_from_slice(&44100u32.to_le_bytes());
            body.extend_from_slice(&2u16.to_le_bytes());
            body.extend_from_slice(&2u16.to_le_bytes());
            body.extend_from_slice(&[2u8; 128]);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
            let _ = stream.write_all(&body);
        }
    });

    let rt = tokio::runtime::Runtime::new().unwrap();
    let tts_m2 = Arc::clone(&tts_bodies);
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: OutputBus::new(),
        tts: Some(TTSClient::with_mock(Arc::new(move |payload, _cancel, on_chunk| {
            tts_m2.lock().push(payload.clone());
            on_chunk(AudioChunk {
                pcm: vec![2u8; 128],
                sample_rate: 44100,
                channels: 2,
                spatial: None,
                scene: None,
            })
        }))),
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: "kai_ref.wav".into(),
        voice_dir: "voices/kai".into(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });

    // 1. Default everyday emotion -> 2-ch 44.1 kHz + everyday_beside_right.
    let (_pcm1, sr1, ch1) = rt
        .block_on(pipe.synthesize_oneshot_pcm(fx("oneshot_gm_sensei"), "general", fx("lang_zh")))
        .expect("general oneshot stereo");
    assert_eq!((sr1, ch1), (44100, 2));

    // 2. shy / affectionate -> pulls closeness nearer and selects close binaural scene.
    let (_pcm2, sr2, ch2) = rt
        .block_on(pipe.synthesize_oneshot_pcm(fx("oneshot_shy"), "shy", fx("lang_zh")))
        .expect("shy oneshot stereo");
    assert_eq!((sr2, ch2), (44100, 2));

    // 3. aroused -> ultra-close 2 cm ASMR binaural positioning.
    let (_pcm3, sr3, ch3) = rt
        .block_on(pipe.synthesize_oneshot_pcm(fx("oneshot_aroused"), "aroused", fx("lang_zh")))
        .expect("aroused oneshot stereo");
    assert_eq!((sr3, ch3), (44100, 2));

    // 4. Inherit currently active left spatial state.
    {
        let mut last = pipe.last_tts_options.lock();
        last.side = "left".into();
        last.scene = "asmr_ear_left".into();
        last.closeness = Some(0.92);
    }
    let (_pcm4, sr4, ch4) = rt
        .block_on(pipe.synthesize_oneshot_pcm(fx("oneshot_left_ear"), "affectionate", fx("lang_zh")))
        .expect("inherited left oneshot stereo");
    assert_eq!((sr4, ch4), (44100, 2));

    stop_tts.store(true, Ordering::SeqCst);
    let _ = std::net::TcpStream::connect(tts_addr);
    let _ = tts_handle.join();

    let sent = tts_bodies.lock().clone();
    assert_eq!(sent.len(), 4);
    assert_eq!(sent[0]["scene"], json!("everyday_beside_right"));
    assert_eq!(sent[0]["side"], json!("right"));
    assert!(sent[0]["closeness"].as_f64().unwrap() >= 0.2);

    assert_eq!(sent[1]["scene"], json!("close_beside_right"));
    assert!(sent[1]["closeness"].as_f64().unwrap() >= 0.65);

    assert_eq!(sent[2]["scene"], json!("asmr_nsfw_2cm_right"));
    assert_eq!(sent[2]["asmr_mode"], json!(true));
    assert!(sent[2]["closeness"].as_f64().unwrap() >= 0.95);

    assert_eq!(sent[3]["scene"], json!("asmr_ear_left"));
    assert_eq!(sent[3]["side"], json!("left"));
    assert!(sent[3]["closeness"].as_f64().unwrap() >= 0.92);
}

#[test]
fn test_bilingual_voice_first_parallel_streaming_and_follow_beat_presynth() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop_srv = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop_srv);
    let tts_texts = Arc::new(Mutex::new(Vec::<String>::new()));
    let tts_texts_bg = Arc::clone(&tts_texts);

    let srv = std::thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            if stop_bg.load(Ordering::Relaxed) {
                break;
            }
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let header_end;
            loop {
                let n = stream.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if let Some(p) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    header_end = p + 4;
                    let head = String::from_utf8_lossy(&raw[..header_end]).to_string();
                    let clen = head
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.trim().eq_ignore_ascii_case("content-length").then(|| v.trim().parse::<usize>().ok())?
                        })
                        .unwrap_or(0);
                    while raw.len() < header_end + clen {
                        let n2 = stream.read(&mut buf).unwrap_or(0);
                        if n2 == 0 { break; }
                        raw.extend_from_slice(&buf[..n2]);
                    }
                    let path = head.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("");
                    let body: Value = serde_json::from_slice(&raw[header_end..header_end + clen.min(raw.len() - header_end)])
                        .unwrap_or_else(|_| json!({}));
                    if path.contains("/tts/stream") {
                        tts_texts_bg.lock().push(body["text"].as_str().unwrap_or("").to_string());
                        let mut pcm = Vec::from(*b"WIFEPCM1");
                        pcm.extend_from_slice(&44100u32.to_le_bytes());
                        pcm.extend_from_slice(&2u16.to_le_bytes());
                        pcm.extend_from_slice(&2u16.to_le_bytes());
                        pcm.extend_from_slice(&[0u8; 64]);
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            pcm.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(&pcm);
                    }
                    break;
                }
            }
        }
    });

    struct CountingSink {
        played: Mutex<Vec<usize>>,
    }
    impl AudioSink for CountingSink {
        fn play_chunk(&self, chunk: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
            if cancel.load(Ordering::Relaxed) {
                return Ok(false);
            }
            self.played.lock().push(chunk.pcm.len());
            Ok(true)
        }
        fn stop(&self) {}
    }

    let rt = tokio::runtime::Runtime::new().unwrap();
    let bus = OutputBus::new();
    let replies = Arc::new(Mutex::new(Vec::new()));
    let r_clone = Arc::clone(&replies);
    bus.subscribe_kinds(
        &[wife_core::output_bus::OutputEventKind::SubtitleDelta],
        Arc::new(move |ev| {
            if let OutputEvent::SubtitleDelta {
                turn_id,
                text,
                voiced,
                is_final,
            } = ev
            {
                r_clone.lock().push(json!({
                    "turn_id": turn_id,
                    "text": text,
                    "voiced": voiced,
                    "final": is_final,
                }));
            }
        }),
    );
    let texts_m = Arc::clone(&tts_texts);
    let tts = Some(TTSClient::with_mock(Arc::new(move |payload, _cancel, on_chunk| {
        if let Some(t) = payload["text"].as_str() {
            texts_m.lock().push(t.to_string());
        }
        on_chunk(AudioChunk {
            pcm: vec![0u8; 128],
            sample_rate: 44100,
            channels: 2,
            spatial: None,
            scene: None,
        })
    })));
    let sink = Arc::new(CountingSink {
        played: Mutex::new(Vec::new()),
    });
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus,
        tts,
        sink: Arc::clone(&sink) as Arc<dyn AudioSink>,
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });
    let clause_ends = Arc::new(Mutex::new(Vec::<String>::new()));
    let ce_bg = Arc::clone(&clause_ends);
    pipe.output_bus.subscribe_kinds(
        &[wife_core::output_bus::OutputEventKind::ClauseAudioEnded],
        Arc::new(move |ev| {
            if let OutputEvent::ClauseAudioEnded { clause_text, .. } = ev {
                ce_bg.lock().push(clause_text.clone());
            }
        }),
    );
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    pipe.output_bus.subscribe_kinds(
        &[wife_core::output_bus::OutputEventKind::ReplyAudioDone],
        Arc::new(move |_| {
            let _ = done_tx.send(());
        }),
    );

    // 1. Route B non-blocking voice-first playback: voice clauses synthesize AND play audio IMMEDIATELY
    //    without blocking on Chinese subtitles, and async subtitle publishes cleanly when ready.
    let turn = Turn::new("user", fx("user_back"));
    {
        let mut ctx = turn.context.lock().unwrap();
        ctx.insert("channel".into(), json!("voice"));
        ctx.insert("ref_lang".into(), json!(fx("lang_ja_alt")));
        ctx.insert("text_lang".into(), json!(fx("lang_ja_alt")));
    }
    let ctrl = Control::default();
    assert!(pipe.begin_turn(&turn, &ctrl));
    pipe.begin_bilingual_direct(&turn, "");
    pipe.stage_voice_for_kana(&turn, fx("bi_ja_1"));
    pipe.stage_voice_for_kana(&turn, fx("bi_ja_2"));
    let full_bi_ja = format!("{}{}", fx("bi_ja_1"), fx("bi_ja_2"));
    pipe.commit_voice_with_kana(&turn, &full_bi_ja, None);

    // Wait until Zonos3 has synthesized AND AudioSink has ALREADY played audio while subtitle hasn't arrived!
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while (tts_texts.lock().len() < 2 || sink.played.lock().is_empty())
        && std::time::Instant::now() < deadline
    {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        tts_texts.lock().clone(),
        vec![fx("bi_ja_1").to_string(), fx("bi_ja_2").to_string()],
        "voice clauses must start Zonos3 synthesis immediately in parallel before subtitle arrives"
    );
    assert!(
        !sink.played.lock().is_empty(),
        "Route B playback must play first audio packet IMMEDIATELY without waiting for Chinese subtitle"
    );
    assert!(
        replies.lock().is_empty(),
        "must NOT emit empty Topic::Reply before Chinese subtitle arrives"
    );

    // Async subtitle finishes and publishes cleanly via publish_bilingual_subtitle
    assert!(pipe.publish_bilingual_subtitle(
        turn.id,
        false,
        0,
        fx("bi_zh_sub"),
        &turn.cancel,
    ));
    pipe.end_turn(&turn);

    done_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("bilingual stream done");
    let rep_list = replies.lock().clone();
    assert!(
        rep_list.iter().all(|v| !v["text"].as_str().unwrap_or("").is_empty()),
        "no empty subtitle allowed: {rep_list:?}"
    );
    let final_msg = rep_list.last().cloned().expect("final reply");
    assert_eq!(rep_list.iter().filter(|v| v["final"] == true).count(), 1);
    assert_eq!(final_msg["text"], json!(fx("bi_zh_sub")));
    assert_eq!(final_msg["final"], json!(true));
    assert!(pipe.cached_turn_pcm(turn.id, fx("bi_zh_sub")).is_some());
    assert!(pipe.cached_turn_voice(turn.id, fx("bi_zh_sub")).is_some());
    // Cancelled/stale turn subtitle must be rejected without flashing
    let stale_cancel = AtomicBool::new(true);
    assert!(!pipe.publish_bilingual_subtitle(turn.id, false, 0, fx("stale_sub_late"), &stale_cancel));
    assert!(!pipe.publish_bilingual_subtitle(turn.id + 999, false, 0, fx("stale_sub_wrong"), &turn.cancel));
    assert!(!replies.lock().iter().any(|v| {
        let t = v["text"].as_str().unwrap_or("");
        t.contains(fx("stale_sub_late")) || t.contains(fx("stale_sub_wrong"))
    }));

    // 2. Bilingual follow_beat pre-synthesis during pause_ms gap:
    //    Beat 2 voice is synthesized into buffer during gap, NOT played until deliver_follow_beat;
    //    deliver_follow_beat plays immediately without hitting TTS again.
    tts_texts.lock().clear();
    replies.lock().clear();
    sink.played.lock().clear();
    let fb_turn = Turn::new("user", fx("user_going_out"));
    {
        let mut ctx = fb_turn.context.lock().unwrap();
        ctx.insert("channel".into(), json!("voice"));
        ctx.insert("ref_lang".into(), json!(fx("lang_ja_alt")));
        ctx.insert("text_lang".into(), json!(fx("lang_ja_alt")));
    }
    assert!(pipe.begin_turn(&fb_turn, &ctrl));
    pipe.begin_bilingual_direct(&fb_turn, "");
    pipe.stage_voice_for_kana(&fb_turn, fx("ja_matte"));
    pipe.commit_voice_with_kana(&fb_turn, fx("ja_matte"), None);
    pipe.push_bilingual_reply_piece(&fb_turn, fx("zh_wait"));
    pipe.finish_bilingual_reply(&fb_turn, fx("zh_wait"));
    pipe.set_follow_beat(fb_turn.id, 900, fx("zh_coming"), Some(fx("ja_coming")));
    pipe.open_beat_gap(fb_turn.id);

    // During pause_ms gap: beat 2 voice MUST be pre-synthesized, but NOT played or displayed yet!
    let gap_deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while tts_texts.lock().len() < 2 && std::time::Instant::now() < gap_deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        tts_texts.lock().clone(),
        vec![fx("ja_matte").to_string(), fx("ja_coming").to_string()],
        "follow_beat.voice must pre-synthesize during pause_ms gap"
    );
    let played_before_deliver = sink.played.lock().len();
    assert!(
        !replies.lock().iter().any(|v| v["text"] == json!(fx("zh_coming"))),
        "beat 2 text must wait until pause_ms expires"
    );

    // Now pause_ms expires -> deliver beat 2 from pre-synthesized buffer
    pipe.begin_follow_beat(fb_turn.id, 900);
    pipe.deliver_follow_beat(&fb_turn, fx("zh_coming"));
    pipe.end_turn(&fb_turn);
    done_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("follow_beat stream done");
    assert!(sink.played.lock().len() > played_before_deliver, "pre-synthesized beat 2 must play");
    assert_eq!(tts_texts.lock().len(), 2, "must reuse pre-synth buffer without re-calling TTS");
    let fb_final = replies.lock().last().cloned().expect("follow_beat final");
    assert_eq!(fb_final["final"], json!(true));
    assert_eq!(fb_final["text"], json!(fx("zh_wait_coming")));
    assert!(pipe.cached_turn_pcm(fb_turn.id, fx("zh_wait_coming")).is_some());
    assert!(pipe.cached_turn_pcm(fb_turn.id, fx("zh_coming")).is_none());

    // Beat 2 subtitle arrives first; beat 1 arrives after full playback and must not overwrite beat 2 alone.
    replies.lock().clear();
    let late = Turn::new("user", "M");
    late.context.lock().unwrap().insert("text_lang".into(), json!(fx("lang_ja_alt")));
    assert!(pipe.begin_turn(&late, &ctrl));
    pipe.begin_bilingual_direct(&late, "");
    pipe.stage_voice_for_kana(&late, fx("ja_matte"));
    pipe.commit_voice_with_kana(&late, fx("ja_matte"), None);
    pipe.set_follow_beat(late.id, 900, "", Some(fx("ja_coming")));
    assert!(pipe.open_beat_gap(late.id));
    assert!(pipe.publish_bilingual_subtitle(late.id, true, 900, "B", &late.cancel));
    assert!(replies.lock().is_empty());
    pipe.begin_follow_beat(late.id, 900);
    pipe.deliver_follow_beat(&late, "");
    pipe.end_turn(&late);
    done_rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
    assert!(replies.lock().iter().all(|v| v["final"] != true));
    assert!(pipe.publish_bilingual_subtitle(late.id, false, 0, "A", &late.cancel));
    assert!(!pipe.publish_bilingual_subtitle(late.id, false, 0, "C", &late.cancel));
    let events = replies.lock().clone();
    assert_eq!(events.iter().filter(|v| v["final"] == true).count(), 1);
    assert!(events.iter().all(|v| v["text"] != "A"));
    assert_eq!(events.last().unwrap()["text"], "A\nB");
    assert_eq!(pipe.mobile_reply_text(late.id).as_deref(), Some("A\nB"));
    assert!(pipe.cached_turn_pcm(late.id, "A\nB").is_some());
    assert_eq!(pipe.cached_turn_voice(late.id, "A\nB").as_deref(), Some(fx("ja_matte_coming")));

    // 3. Interrupt during pause_ms gap discards pre-synthesized buffer and records held_back
    tts_texts.lock().clear();
    replies.lock().clear();
    let int_turn = Turn::new("user", fx("user_wait"));
    {
        let mut ctx = int_turn.context.lock().unwrap();
        ctx.insert("channel".into(), json!("voice"));
        ctx.insert("ref_lang".into(), json!(fx("lang_ja_alt")));
        ctx.insert("text_lang".into(), json!(fx("lang_ja_alt")));
    }
    assert!(pipe.begin_turn(&int_turn, &ctrl));
    pipe.begin_bilingual_direct(&int_turn, "");
    pipe.stage_voice_for_kana(&int_turn, fx("ja_etto"));
    pipe.commit_voice_with_kana(&int_turn, fx("ja_etto"), None);
    pipe.push_bilingual_reply_piece(&int_turn, fx("zh_um"));
    pipe.finish_bilingual_reply(&int_turn, fx("zh_um"));
    pipe.set_follow_beat(int_turn.id, 1100, fx("zh_tmrw_umbrella"), Some(fx("ja_tmrw_umbrella")));
    pipe.open_beat_gap(int_turn.id);
    let int_deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while tts_texts.lock().len() < 2 && std::time::Instant::now() < int_deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let held = pipe.interrupt_beat_gap().expect("interrupt in gap must return held_back");
    assert!(held.follow_beat);
    assert_eq!(held.unspoken, fx("zh_tmrw_umbrella"));
    assert!(!replies.lock().iter().any(|v| v["text"] == json!(fx("zh_tmrw_umbrella"))));

    stop_srv.store(true, Ordering::SeqCst);
    let _ = std::net::TcpStream::connect(addr);
    let _ = srv.join();
}

#[test]
fn tier1_cue_cache_shuffle_bag_pre_speech_mask_and_sidechain_bus() {
    // 1. Multi-variant CueAudioCache rotates across 5 variants without consecutive repeats.
    let cache = CueAudioCache::new();
    for i in 1u8..=5u8 {
        let chunk = AudioChunk {
            pcm: vec![i; 44_100 * 4 / 2], // 500 ms stereo PCM16
            sample_rate: 44_100,
            channels: 2,
            spatial: None,
            scene: None,
        };
        cache.insert_variant("think_hold", "general", chunk);
    }
    assert_eq!(cache.variant_count("think_hold", "general"), 5);
    let mut seen = Vec::new();
    for _ in 0..10 {
        let c = cache.get("think_hold", "general").unwrap();
        seen.push(c.pcm[0]);
    }
    for w in seen.windows(2) {
        assert_ne!(w[0], w[1], "shuffle-bag must never repeat consecutively: {seen:?}");
    }
    let mut first_cycle = seen[..5].to_vec();
    first_cycle.sort_unstable();
    assert_eq!(first_cycle, vec![1, 2, 3, 4, 5], "first cycle must cover all 5 variants");

    // 2. Pre-speech latency mask trims to 300-380 ms and fades edges cleanly to zero.
    let mask = prepare_pre_speech_mask(&cache, "general", 360).expect("pre-speech mask");
    let frames = mask.pcm.len() / 4;
    assert!(
        frames >= 13_000 && frames <= 17_640,
        "pre-speech mask should be ~300-400 ms, got {frames} frames"
    );
    let first_l = i16::from_le_bytes([mask.pcm[0], mask.pcm[1]]);
    let last_l = i16::from_le_bytes([mask.pcm[mask.pcm.len() - 4], mask.pcm[mask.pcm.len() - 3]]);
    assert_eq!(first_l, 0, "pre-speech mask must fade in from 0");
    assert_eq!(last_l, 0, "pre-speech mask must fade out to 0");

    // 3. Empty cue cache returns None (never synthesizes white noise).
    let empty_cache = CueAudioCache::new();
    assert!(prepare_pre_speech_mask(&empty_cache, "general", 360).is_none());
}

#[test]
fn voice_kana_synthesizes_kana_with_text_normalization_false_while_preserving_kanji_heard() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let bus = OutputBus::new();
    let captured_texts = Arc::new(Mutex::new(Vec::<String>::new()));
    let captured_norm = Arc::new(Mutex::new(Vec::<Option<bool>>::new()));
    let t_cb = Arc::clone(&captured_texts);
    let n_cb = Arc::clone(&captured_norm);
    let mock_tts = TTSClient::with_mock(Arc::new(move |payload, _cancel, emit| {
        let txt = payload["text"].as_str().unwrap_or("").to_string();
        let norm = payload["motion"]["text_normalization"].as_bool();
        t_cb.lock().push(txt);
        n_cb.lock().push(norm);
        emit(AudioChunk {
            pcm: vec![1u8; 4410 * 4],
            sample_rate: 44_100,
            channels: 2,
            spatial: None,
            scene: None,
        })
    }));
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: Some(mock_tts),
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });

    let render_fx: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/wife_render_cjk.json"
    ))
    .unwrap();
    let target: Value = serde_json::from_str(
        render_fx["ja_single_kana_req"]["validate_target"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    let kanji_voice = target["voice"].as_str().unwrap();
    let kana_voice = target["voice_kana"].as_str().unwrap();

    let mut turn = Turn::new("user", "when?");
    turn.input_is_text = false;
    turn.voice = true;
    if let Ok(mut ctx) = turn.context.lock() {
        ctx.insert("her_lang".into(), json!("ja"));
    }
    assert!(pipe.begin_turn(&turn, &Control::default()));
    pipe.stage_voice_for_kana(&turn, kanji_voice);
    pipe.commit_voice_with_kana(&turn, kanji_voice, Some(kana_voice));
    pipe.end_turn(&turn);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while pipe.is_speaking() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    let synth = captured_texts.lock().clone();
    assert_eq!(synth.len(), 1, "expected 1 synthesized kana clause: {synth:?}");
    assert_eq!(synth[0], kana_voice, "ZONOS3 must synthesize from voice_kana");
    assert_eq!(
        captured_norm.lock().clone(),
        vec![Some(false)],
        "voice_kana synthesis must set text_normalization=false"
    );
    assert_eq!(
        pipe.heard(turn.id),
        kanji_voice,
        "heard tracking must retain original kanji voice verbatim"
    );
    bus.stop();
}

#[test]
fn partition_heard_labels_monotonic_non_empty_and_pure_kana_streaming() {
    let fx: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/wife_render_cjk.json"
    ))
    .unwrap();
    let target: Value = serde_json::from_str(
        fx["ja_single_kana_req"]["validate_target"].as_str().unwrap(),
    )
    .unwrap();
    let orig = target["voice"].as_str().unwrap();
    // Simulate kana expansion producing 3 synth clauses for 1 original clause.
    let synth_clauses = vec![
        "aaaaaaaaaa".to_string(),
        "bbbbbbbbbbbb".to_string(),
        "cccccccc".to_string(),
    ];
    let labels = partition_heard_labels(orig, &synth_clauses);
    assert_eq!(labels.len(), synth_clauses.len());
    for (i, lbl) in labels.iter().enumerate() {
        assert!(!lbl.is_empty(), "clause {i} heard_label must be non-empty");
    }
    assert_eq!(labels.concat(), orig, "concatenation must equal orig verbatim");

    // Verify pure-kana sentence streams immediately during stage_voice_for_kana without waiting for commit.
    let rt = tokio::runtime::Runtime::new().unwrap();
    let bus = OutputBus::new();
    let dispatched_during_stage = Arc::new(Mutex::new(Vec::<String>::new()));
    let d_cb = Arc::clone(&dispatched_during_stage);
    let mock_tts = TTSClient::with_mock(Arc::new(move |payload, _cancel, emit| {
        d_cb.lock()
            .push(payload["text"].as_str().unwrap_or("").to_string());
        emit(AudioChunk {
            pcm: vec![1u8; 4410 * 4],
            sample_rate: 44_100,
            channels: 2,
            spatial: None,
            scene: None,
        })
    }));
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: Some(mock_tts),
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });
    let pure_kana = fx["aux_sub_payload"]["voice_text"].as_str().unwrap();
    let pure_kana_sentence = format!("{pure_kana}!");
    let mut turn = Turn::new("user", "hi");
    turn.input_is_text = false;
    turn.voice = true;
    if let Ok(mut ctx) = turn.context.lock() {
        ctx.insert("her_lang".into(), json!("ja"));
    }
    assert!(pipe.begin_turn(&turn, &Control::default()));
    pipe.stage_voice_for_kana(&turn, &pure_kana_sentence);
    let dl = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while dispatched_during_stage.lock().is_empty() && std::time::Instant::now() < dl {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        dispatched_during_stage.lock().len(),
        1,
        "pure-kana clause must dispatch to TTS immediately during stage_voice_for_kana"
    );
    // Subsequent commit with no kana must NOT double-dispatch the already-streamed clause.
    pipe.commit_voice_with_kana(&turn, &pure_kana_sentence, None);
    pipe.end_turn(&turn);
    let dl2 = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while pipe.is_speaking() && std::time::Instant::now() < dl2 {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        dispatched_during_stage.lock().len(),
        1,
        "commit_voice_with_kana must not duplicate already-streamed pure-kana clause"
    );
    bus.stop();
}

#[test]
fn voice_kana_text_normalization_false_does_not_poison_beat2_or_next_turn() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let bus = OutputBus::new();
    let captured = Arc::new(Mutex::new(Vec::<(String, Option<bool>)>::new()));
    let cap_cb = Arc::clone(&captured);
    let mock_tts = TTSClient::with_mock(Arc::new(move |payload, _cancel, emit| {
        let txt = payload["text"].as_str().unwrap_or("").to_string();
        let norm = payload["motion"]["text_normalization"]
            .as_bool()
            .or_else(|| payload["static_pose"]["text_normalization"].as_bool());
        cap_cb.lock().push((txt, norm));
        emit(AudioChunk {
            pcm: vec![1u8; 4410 * 4],
            sample_rate: 44_100,
            channels: 2,
            spatial: None,
            scene: None,
        })
    }));
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: Some(mock_tts),
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });
    let fx: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/wife_render_cjk.json"
    ))
    .unwrap();
    let target: Value = serde_json::from_str(
        fx["ja_single_kana_req"]["validate_target"].as_str().unwrap(),
    )
    .unwrap();
    let kanji_voice = target["voice"].as_str().unwrap();
    let kana_voice = target["voice_kana"].as_str().unwrap();
    let pure_kana = fx["aux_sub_payload"]["voice_text"].as_str().unwrap();

    // Turn 1: Beat 1 WITH voice_kana, Beat 2 WITHOUT voice_kana.
    let mut t1 = Turn::new("user", "when?");
    t1.input_is_text = false;
    t1.voice = true;
    if let Ok(mut ctx) = t1.context.lock() {
        ctx.insert("her_lang".into(), json!("ja"));
    }
    assert!(pipe.begin_turn(&t1, &Control::default()));
    pipe.stage_voice_for_kana(&t1, kanji_voice);
    pipe.commit_voice_with_kana(&t1, kanji_voice, Some(kana_voice));
    pipe.set_follow_beat(t1.id, 800, pure_kana, Some(pure_kana));
    assert!(pipe.open_beat_gap(t1.id));
    pipe.begin_follow_beat(t1.id, 800);
    pipe.deliver_follow_beat(&t1, pure_kana);
    pipe.end_turn(&t1);
    let dl1 = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while pipe.is_speaking() && std::time::Instant::now() < dl1 {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    // Verify last_tts_options was NOT poisoned with text_normalization=false.
    let last_norm = pipe
        .last_tts_options
        .lock()
        .motion
        .as_ref()
        .and_then(|m| m.get("text_normalization"))
        .and_then(Value::as_bool);
    assert_ne!(last_norm, Some(false), "last_tts_options must never be poisoned with text_normalization=false");

    // Turn 2: plain JA turn WITHOUT voice_kana.
    let mut t2 = Turn::new("user", "hello");
    t2.input_is_text = false;
    t2.voice = true;
    if let Ok(mut ctx) = t2.context.lock() {
        ctx.insert("her_lang".into(), json!("ja"));
    }
    assert!(pipe.begin_turn(&t2, &Control::default()));
    pipe.stage_voice_for_kana(&t2, pure_kana);
    pipe.commit_voice_with_kana(&t2, pure_kana, None);
    pipe.end_turn(&t2);
    let dl2 = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while pipe.is_speaking() && std::time::Instant::now() < dl2 {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    let calls = captured.lock().clone();
    assert_eq!(calls.len(), 3, "expected Beat 1, Beat 2, and Turn 2 TTS calls: {calls:?}");
    assert_eq!(calls[0].1, Some(false), "Beat 1 with voice_kana must set text_normalization=false");
    assert_ne!(calls[1].1, Some(false), "Beat 2 without voice_kana must NOT inherit text_normalization=false");
    assert_ne!(calls[2].1, Some(false), "Turn 2 without voice_kana must NOT inherit text_normalization=false");
    bus.stop();
}

#[test]
fn unvoiced_route_b_ja_streams_reply_deltas_and_records_heard() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let bus = OutputBus::new();
    let replies = Arc::new(Mutex::new(Vec::<Value>::new()));
    let r_cb = Arc::clone(&replies);
    let _sub = bus.subscribe_kinds(
        &[wife_core::output_bus::OutputEventKind::SubtitleDelta],
        Arc::new(move |ev| {
            if let OutputEvent::SubtitleDelta {
                turn_id,
                text,
                voiced,
                is_final,
            } = ev
            {
                r_cb.lock().push(json!({
                    "turn_id": turn_id,
                    "text": text,
                    "voiced": voiced,
                    "final": is_final,
                }));
            }
        }),
    );

    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    });
    let fx: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/wife_render_cjk.json"
    ))
    .unwrap();
    let target: Value = serde_json::from_str(
        fx["ja_single_kana_req"]["validate_target"].as_str().unwrap(),
    )
    .unwrap();
    let kanji_voice = target["voice"].as_str().unwrap();
    let mid = kanji_voice.char_indices().nth(4).map(|(i, _)| i).unwrap();

    let mut turn = Turn::new("user", "when?");
    turn.input_is_text = true;
    turn.voice = false;
    if let Ok(mut ctx) = turn.context.lock() {
        ctx.insert("her_lang".into(), json!("ja"));
    }
    assert!(pipe.begin_text_only(&turn, &Control::default()));
    pipe.stage_voice_for_kana(&turn, &kanji_voice[..mid]);
    pipe.stage_voice_for_kana(&turn, &kanji_voice[mid..]);
    pipe.commit_voice_with_kana(&turn, kanji_voice, None);
    pipe.end_turn(&turn);

    let seen = replies.lock().clone();
    let non_finals: Vec<&str> = seen
        .iter()
        .filter(|v| v["final"] == false)
        .filter_map(|v| v["text"].as_str())
        .collect();
    assert_eq!(non_finals.len(), 2, "unvoiced Route-B JA must stream SubtitleDelta updates: {seen:?}");
    assert_eq!(non_finals[0], &kanji_voice[..mid]);
    assert_eq!(non_finals[1], kanji_voice);
    assert_eq!(
        pipe.heard(turn.id),
        kanji_voice,
        "unvoiced Route-B JA must record cur.heard verbatim"
    );
    let displayed = turn
        .context
        .lock()
        .unwrap()
        .get("displayed_text")
        .and_then(Value::as_str)
        .map(str::to_string);
    assert_eq!(displayed.as_deref(), Some(kanji_voice));
    bus.stop();
}

#[test]
fn inter_clause_whitespace_between_pure_kana_clauses_never_duplicates() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let bus = OutputBus::new();
    let captured = Arc::new(Mutex::new(Vec::<(String, Option<bool>)>::new()));
    let cap_cb = Arc::clone(&captured);
    let mock_tts = TTSClient::with_mock(Arc::new(move |payload, _cancel, emit| {
        let txt = payload["text"].as_str().unwrap_or("").to_string();
        let norm = payload["motion"]["text_normalization"]
            .as_bool()
            .or_else(|| payload["static_pose"]["text_normalization"].as_bool());
        cap_cb.lock().push((txt, norm));
        emit(AudioChunk {
            pcm: vec![1u8; 4410 * 4],
            sample_rate: 44_100,
            channels: 2,
            spatial: None,
            scene: None,
        })
    }));
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: Some(mock_tts),
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: "ref.wav".into(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });

    let fx: Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/wife_render_cjk.json"
    ))
    .unwrap();
    let target: Value = serde_json::from_str(
        fx["ja_single_kana_req"]["validate_target"].as_str().unwrap(),
    )
    .unwrap();
    let pure_kana_short = fx["aux_sub_payload"]["voice_text"].as_str().unwrap();
    let kanji_voice = target["voice"].as_str().unwrap();
    let kana_voice = target["voice_kana"].as_str().unwrap();

    // Clause 1 flushes at >=3 meaningful chars; Clause 2 (>=28 chars) follows an ASCII space
    // and flushes trimmed during stage_voice_for_kana.
    let clause1 = format!("{pure_kana_short}!");
    let clause2 = kana_voice.to_string();
    let two_clause_voice = format!("{clause1} {clause2}");

    let mut t1 = Turn::new("user", "bye");
    t1.input_is_text = false;
    t1.voice = true;
    if let Ok(mut ctx) = t1.context.lock() {
        ctx.insert("her_lang".into(), json!("ja"));
    }
    assert!(pipe.begin_turn(&t1, &Control::default()));
    pipe.stage_voice_for_kana(&t1, &two_clause_voice);
    let dl1 = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while captured.lock().len() < 2 && std::time::Instant::now() < dl1 {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        captured.lock().len(),
        2,
        "both pure-kana clauses must flush during stage_voice_for_kana"
    );
    pipe.commit_voice_with_kana(&t1, &two_clause_voice, None);
    pipe.end_turn(&t1);
    let dl2 = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while pipe.is_speaking() && std::time::Instant::now() < dl2 {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let t1_calls = std::mem::take(&mut *captured.lock());
    assert_eq!(
        t1_calls.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        vec![clause1.as_str(), clause2.as_str()],
        "inter-clause space must never cause duplicate TTS synthesis"
    );
    assert_eq!(
        pipe.heard_and_unspoken(t1.id),
        (two_clause_voice.clone(), String::new()),
        "inter-clause space must never cause duplicate cur.heard entries or corrupt split_spoken_unspoken"
    );

    // Turn 2: two flushed pure-kana clauses separated by ASCII space, followed by a held kanji
    // clause overridden by voice_kana.
    let full_voice = format!("{clause1} {clause2} {kanji_voice}");
    let full_kana = format!("{clause1} {clause2} {kana_voice}");
    let mut t2 = Turn::new("user", "when?");
    t2.input_is_text = false;
    t2.voice = true;
    if let Ok(mut ctx) = t2.context.lock() {
        ctx.insert("her_lang".into(), json!("ja"));
    }
    assert!(pipe.begin_turn(&t2, &Control::default()));
    pipe.stage_voice_for_kana(&t2, &format!("{clause1} {clause2} "));
    pipe.stage_voice_for_kana(&t2, kanji_voice);
    pipe.commit_voice_with_kana(&t2, &full_voice, Some(&full_kana));
    pipe.end_turn(&t2);
    let dl3 = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while pipe.is_speaking() && std::time::Instant::now() < dl3 {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let t2_calls = captured.lock().clone();
    assert_eq!(
        t2_calls.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>(),
        vec![clause1.as_str(), clause2.as_str(), kana_voice],
        "kanji tail must synthesize once without replaying clause 2"
    );
    assert_ne!(t2_calls[0].1, Some(false));
    assert_ne!(t2_calls[1].1, Some(false));
    assert_eq!(
        t2_calls[2].1,
        Some(false),
        "kanji tail overridden by voice_kana must set text_normalization=false"
    );
    assert_eq!(
        pipe.heard_and_unspoken(t2.id),
        (full_voice.clone(), String::new()),
        "heard must preserve pure-kana prefix + verbatim kanji tail once each"
    );
    bus.stop();
}

#[test]
fn voice_out_feeds_aec_reference_ring_and_recovers_on_hotswap_disconnect() {
    use std::sync::atomic::AtomicUsize;

    struct HotSwapTestSink {
        fail_first: AtomicBool,
        recoveries: AtomicUsize,
        played_chunks: AtomicUsize,
    }
    impl AudioSink for HotSwapTestSink {
        fn play_chunk(&self, _chunk: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
            if cancel.load(Ordering::Acquire) {
                return Ok(false);
            }
            if self.fail_first.swap(false, Ordering::AcqRel) {
                anyhow::bail!("waveOutWrite failed with code 6");
            }
            self.played_chunks.fetch_add(1, Ordering::AcqRel);
            Ok(true)
        }
        fn drain(&self, _turn: i64, cancel: &AtomicBool) -> Delivery {
            if cancel.load(Ordering::Acquire) {
                Delivery::Skipped
            } else {
                Delivery::Played
            }
        }
        fn recover_device(&self, cancel: &AtomicBool) -> bool {
            if cancel.load(Ordering::Acquire) {
                return false;
            }
            self.recoveries.fetch_add(1, Ordering::AcqRel);
            true
        }
        fn stop(&self) {}
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let bus = OutputBus::new();
    let sink = Arc::new(HotSwapTestSink {
        fail_first: AtomicBool::new(true),
        recoveries: AtomicUsize::new(0),
        played_chunks: AtomicUsize::new(0),
    });
    let ring = Arc::new(AecReferenceRing::new());
    let tone_pcm: Vec<u8> = (0..1600)
        .flat_map(|i| {
            let s = (8000.0 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin())
                as i16;
            s.to_le_bytes()
        })
        .collect();
    let tts = TTSClient::with_mock(Arc::new(move |_payload, _cancel, emit| {
        emit(AudioChunk {
            pcm: tone_pcm.clone(),
            sample_rate: 16_000,
            channels: 1,
            spatial: None,
            scene: None,
        })
    }));
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: Some(tts),
        sink: sink.clone(),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });
    pipe.set_aec_ring(Arc::clone(&ring));

    let mut turn = Turn::new("user", "hi");
    turn.input_is_text = false;
    turn.voice = true;
    assert!(pipe.begin_turn(&turn, &Control::default()));
    pipe.text_turn(&turn, "hello there.");
    pipe.end_turn(&turn);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while pipe.is_speaking() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    assert_eq!(sink.recoveries.load(Ordering::Acquire), 1);
    assert!(sink.played_chunks.load(Ordering::Acquire) >= 1);
    assert!(
        ring.buffered_samples(AecRefSource::VoicePlayback) >= 1600,
        "expected played TTS PCM in AEC reference ring"
    );
    let mut ref_buf = vec![0.0f32; 320];
    let status = ring.read_aligned(&mut ref_buf, aec_monotonic_us());
    assert!(status.has_reference);
    assert!(status.ref_rms > 0.05);
    bus.stop();
}

#[test]
fn backchannel_soft_duck_envelope_attenuates_10db_and_recovers_smoothly() {
    let spec = VoiceDuplexSpec::global();
    let mut env = BackchannelDuckEnvelope::new(16_000, spec);
    assert!((env.current_gain() - 1.0).abs() < 1e-5);

    // Engage -10 dB ducking for 100 ms (1600 samples) -> settles near 0.3162 (-10 dB).
    let mut frames = vec![[1.0f32, 1.0f32]; 1_600];
    env.apply_stereo(&mut frames, true);
    let target = env.target_duck_gain();
    assert!(
        (target - 0.31622777).abs() < 0.01,
        "expected -10 dB target (~0.316), got {target}"
    );
    assert!(
        (env.current_gain() - target).abs() < 0.02,
        "gain must reach -10 dB smoothly, got {}",
        env.current_gain()
    );
    // No abrupt jump between consecutive samples during attack.
    let max_attack_step = frames
        .windows(2)
        .map(|w| (w[1][0] - w[0][0]).abs())
        .fold(0.0f32, f32::max);
    assert!(max_attack_step < 0.02, "attack must be click-free, got {max_attack_step}");

    // Release ducking for 900 ms (14_400 samples) -> recovers smoothly back toward 1.0.
    let mut release_frames = vec![[1.0f32, 1.0f32]; 14_400];
    env.apply_stereo(&mut release_frames, false);
    assert!(
        env.current_gain() > 0.98,
        "gain must recover smoothly toward 1.0, got {}",
        env.current_gain()
    );
}

#[test]
fn voice_out_live_playback_soft_ducks_during_backchannel_without_interrupting() {
    struct DuckCaptureSink {
        peaks: Mutex<Vec<f32>>,
        duck_flag: Arc<AtomicBool>,
        idx: std::sync::atomic::AtomicUsize,
    }
    impl AudioSink for DuckCaptureSink {
        fn play_chunk(&self, chunk: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
            if cancel.load(Ordering::Acquire) {
                return Ok(false);
            }
            let n = self.idx.fetch_add(1, Ordering::AcqRel);
            let peak = chunk
                .pcm
                .chunks_exact(2)
                .map(|b| (i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).abs())
                .fold(0.0f32, f32::max);
            self.peaks.lock().push(peak);
            if n == 0 {
                self.duck_flag.store(true, Ordering::Release);
            } else if n == 2 {
                self.duck_flag.store(false, Ordering::Release);
            }
            Ok(true)
        }
        fn drain(&self, _turn_id: i64, _cancel: &AtomicBool) -> Delivery {
            Delivery::Played
        }
        fn stop(&self) {}
    }

    let rt = tokio::runtime::Runtime::new().unwrap();
    let bus = OutputBus::new();
    let pcm_chunk: Vec<u8> = (0..3_200)
        .flat_map(|_| {
            let s = (0.5f32 * 32767.0) as i16;
            let b = s.to_le_bytes();
            [b[0], b[1], b[0], b[1]]
        })
        .collect();
    let tts = TTSClient::with_mock(Arc::new(move |_payload, _cancel, emit| {
        for _ in 0..5 {
            emit(AudioChunk {
                pcm: pcm_chunk.clone(),
                sample_rate: 16_000,
                channels: 2,
                spatial: None,
                scene: None,
            })?;
        }
        Ok(())
    }));
    let tmp_duck = Arc::new(AtomicBool::new(false));
    let sink = Arc::new(DuckCaptureSink {
        peaks: Mutex::new(Vec::new()),
        duck_flag: Arc::clone(&tmp_duck),
        idx: std::sync::atomic::AtomicUsize::new(0),
    });
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: Some(tts),
        sink: sink.clone(),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });
    let pipe_duck = pipe.backchannel_duck_counter();
    let src_duck = Arc::clone(&tmp_duck);
    let stop_watch = Arc::new(AtomicBool::new(false));
    let stop_w = Arc::clone(&stop_watch);
    let watcher = std::thread::spawn(move || {
        let mut active_lease: Option<DuckLease> = None;
        while !stop_w.load(Ordering::Acquire) {
            if src_duck.load(Ordering::Acquire) {
                if active_lease.is_none() {
                    active_lease = Some(DuckLease::acquire(Arc::clone(&pipe_duck)));
                }
            } else {
                active_lease = None;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    });

    let mut turn = Turn::new("user", "keep talking");
    turn.input_is_text = false;
    turn.voice = true;
    assert!(pipe.begin_turn(&turn, &Control::default()));
    pipe.text_turn(&turn, "Here is a story with smooth backchannel ducking.");
    pipe.end_turn(&turn);

    let dl = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while pipe.is_speaking() && std::time::Instant::now() < dl {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    stop_watch.store(true, Ordering::Release);
    let _ = watcher.join();

    let peaks = sink.peaks.lock().clone();
    assert!(peaks.len() >= 3, "expected stitched chunks, got {peaks:?}");
    let min_peak = peaks.iter().copied().fold(f32::INFINITY, f32::min);
    let max_peak = peaks.iter().copied().fold(0.0f32, f32::max);
    assert!(
        min_peak < max_peak * 0.65,
        "live playback must soft-duck smoothly without aborting (peaks={peaks:?})"
    );
    bus.stop();
}

#[test]
fn streaming_splitter_first_clause_short_window_flushes_10_to_16_chars_fast() {
    // 1. Unpunctuated long first clause flushes a crisp 10-16 char startup packet well before 72 chars.
    let mut sp = StreamingSplitter::for_lang("ja");
    let long_opening = "abcdefghijklmnopqrstuvwxyz012345";
    let emitted = sp.feed(long_opening);
    assert_eq!(emitted.len(), 1);
    assert!(
        (10..=16).contains(&emitted[0].chars().count()),
        "first unpunctuated packet should be 10..=16 chars, got {:?}",
        emitted[0]
    );
    let mut all = emitted;
    all.extend(sp.flush());
    assert_eq!(all.concat(), long_opening);

    // 2. Batch flush on a multi-clause opening with a comma at char 13 splits the 13-char
    //    first packet immediately while keeping the remaining clause intact.
    let mut sp_batch = StreamingSplitter::for_lang("ja");
    let batch_text = "good morning, let us take our time and enjoy the whole afternoon together.";
    let first_split = sp_batch.feed("good morning,");
    assert_eq!(first_split, vec!["good morning,".to_string()]);
    let rest_split = sp_batch.feed(" let us take our time and enjoy the whole afternoon together.");
    let mut full = first_split;
    full.extend(rest_split);
    full.extend(sp_batch.flush());
    assert_eq!(full.join(" "), batch_text);
}

#[test]
fn voice_out_interrupt_and_clear_turn_audio_always_reset_duck_flag_and_stitch_sine_seam() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let bus = OutputBus::new();
    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    });
    // RAII DuckLease refcounts cleanly across concurrent holders and drops to 0 deterministically.
    {
        let lease_a = pipe.acquire_duck_lease();
        assert!(pipe.is_backchannel_ducked());
        {
            let _lease_b = pipe.acquire_duck_lease();
            assert_eq!(lease_a.active_count(), 2);
        }
        assert_eq!(lease_a.active_count(), 1);
        assert!(pipe.is_backchannel_ducked());
    }
    assert!(!pipe.is_backchannel_ducked());

    // Non-constant oscillating sine wave across two adjacent clauses stitched through
    // ContinuousStreamStitcher (14 ms held-back equal-power crossfade): verify zero replay
    // jump and smooth sample-to-sample continuity across the seam.
    let sr = 16_000u32;
    let freq = 440.0f32;
    let make_sine = |start: usize, len: usize| -> Vec<[f32; 2]> {
        (0..len)
            .map(|i| {
                let t = (start + i) as f32 / sr as f32;
                let s = 0.45 * (2.0 * std::f32::consts::PI * freq * t).sin();
                [s, s]
            })
            .collect()
    };
    let mut st = ContinuousStreamStitcher::new(
        sr,
        VoiceDuplexSpec::global().cross_clause_crossfade_ms,
        HeadsetSplLock {
            limit_spl_db: 0.0,
            ..HeadsetSplLock::default()
        },
    );
    let c1 = make_sine(0, 1_600);
    let c2 = make_sine(1_600, 1_600);
    let mut out = st.push_chunk(&c1, true);
    out.extend(st.push_chunk(&c2, true));
    out.extend(st.flush());
    // True held-back overlap-add reduces total length by 1 crossfade window (~224 samples),
    // proving the 14 ms tail is crossfaded rather than replayed twice.
    assert!(
        out.len() < c1.len() + c2.len(),
        "held-back overlap-add must shorten total length instead of replaying tail (len={})",
        out.len()
    );
    let max_step = out
        .windows(2)
        .map(|w| (w[1][0] - w[0][0]).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_step < 0.12,
        "non-constant sine clause seam must be click-free (max_step={max_step})"
    );
    bus.stop();
}

#[test]
fn voice_out_inline_output_bus_subscriber_querying_state_never_deadlocks() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    // Intentionally keep OutputBus UNSTARTED so `post()` dispatches synchronously inline.
    let bus = OutputBus::new();
    let pipe = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(false)),
        rt_handle: rt.handle().clone(),
    }));

    let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let pipe_sub = Arc::clone(&pipe);
    let hits_sub = Arc::clone(&hits);
    bus.subscribe_kinds(
        &[
            wife_core::output_bus::OutputEventKind::SubtitleDelta,
            wife_core::output_bus::OutputEventKind::AiSpeaking,
            wife_core::output_bus::OutputEventKind::VoicePartial,
            wife_core::output_bus::OutputEventKind::VoicePendingConfirm,
        ],
        Arc::new(move |_ev| {
            // Re-entering `self.current.lock()` from inside an inline OutputBus callback
            // would immediately self-deadlock if VoiceOutPipeline ever posted while holding it.
            let _ = pipe_sub.is_speaking();
            let _ = pipe_sub.saying();
            hits_sub.fetch_add(1, Ordering::SeqCst);
        }),
    );

    let turn = Turn::new("user", "hello");
    let ctrl = Control::default();
    assert!(pipe.begin_text_only(&turn, &ctrl));
    pipe.stage_voice_for_kana(&turn, "first ");
    pipe.text_turn(&turn, "beat.");
    pipe.set_follow_beat(turn.id, 50, "second beat.", None);
    assert!(pipe.open_beat_gap(turn.id));
    pipe.begin_follow_beat(turn.id, 50);
    pipe.deliver_follow_beat(&turn, "second beat.");
    pipe.end_turn(&turn);
    pipe.publish_voice_subtitle("heard", Some(1), true, "char-a");
    pipe.post_pending_confirm("confirm?", Some(2), true, "char-a");

    assert!(
        hits.load(Ordering::SeqCst) >= 5,
        "inline subscriber must observe events cleanly without deadlocking"
    );
}

#[test]
fn non_voiced_turn_started_interrupts_prior_voiced_turn_and_resets_duck() {
    struct BlockingSink(mpsc::Sender<()>);
    impl AudioSink for BlockingSink {
        fn play_chunk(&self, _: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
            let _ = self.0.send(());
            while !cancel.load(Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Ok(false)
        }
        fn stop(&self) {}
    }

    let rt = tokio::runtime::Runtime::new().unwrap();
    let bus = OutputBus::new();
    let (playing_tx, playing_rx) = mpsc::channel();
    let tts = TTSClient::with_mock(Arc::new(|_, _, send| {
        send(AudioChunk {
            pcm: vec![0; 4096],
            sample_rate: 44100,
            channels: 2,
            spatial: None,
            scene: None,
        })
    }));
    let pipe = Arc::new(VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: bus.clone(),
        tts: Some(tts),
        sink: Arc::new(BlockingSink(playing_tx)),
        ref_audio_path: String::new(),
        voice_dir: String::new(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: true,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    }));
    bus.register_sink(Arc::clone(&pipe) as Arc<dyn wife_core::output_bus::OutputSink>);

    // Turn 1 starts voiced and actively speaks while backchannel_duck is engaged.
    bus.emit(&OutputEvent::TurnStarted {
        turn_id: 1,
        control: wife_core::output_bus::TurnOutputControl {
            emotion: "warm".into(),
            route: wife_core::output_bus::OutputRoute::new("desktop", "desktop"),
            voiced: true,
            proactive: false,
            input_is_text: false,
        },
    });
    bus.emit(&OutputEvent::VoiceDelta {
        turn_id: 1,
        text: "first turn still speaking.".into(),
        kana: Some("first turn still speaking.".into()),
        follow_beat: false,
    });
    playing_rx
        .recv_timeout(std::time::Duration::from_secs(3))
        .expect("Turn 1 audio playback should start");
    let duck_lease = pipe.acquire_duck_lease();
    assert!(pipe.is_speaking(), "Turn 1 should be actively speaking");
    assert!(
        pipe.is_backchannel_ducked(),
        "duck lease should be active before Turn 2"
    );

    // Turn 2 starts non-voiced (silent/text-only): MUST interrupt Turn 1; dropping lease releases duck!
    bus.emit(&OutputEvent::TurnStarted {
        turn_id: 2,
        control: wife_core::output_bus::TurnOutputControl {
            emotion: "calm".into(),
            route: wife_core::output_bus::OutputRoute::new("desktop", "desktop"),
            voiced: false,
            proactive: false,
            input_is_text: true,
        },
    });
    assert!(
        !pipe.is_speaking(),
        "non-voiced TurnStarted must interrupt prior active voiced turn"
    );
    drop(duck_lease);
    assert!(
        !pipe.is_backchannel_ducked(),
        "dropping DuckLease must restore unducked state"
    );
}

#[test]
fn streaming_voice_out_enforces_live_endpoint_aware_spl_lock() {
    use crate::outputs::voice::binaural_physics::{
        HeadsetSplLock, DEFAULT_MAX_LISTENING_SPL_DB, HEADSET_NOMINAL_FULLSCALE_SPL_DB,
    };

    struct CaptureSink {
        attenuation_db: f64,
        pcm: Mutex<Vec<u8>>,
    }
    impl AudioSink for CaptureSink {
        fn play_chunk(&self, chunk: &AudioChunk, cancel: &AtomicBool) -> anyhow::Result<bool> {
            if cancel.load(Ordering::Acquire) {
                return Ok(false);
            }
            self.pcm.lock().extend_from_slice(&chunk.pcm);
            Ok(true)
        }
        fn drain(&self, _turn: i64, _cancel: &AtomicBool) -> Delivery {
            Delivery::Played
        }
        fn endpoint_attenuation_db(&self) -> f64 {
            self.attenuation_db
        }
        fn stop(&self) {}
    }

    let rt = tokio::runtime::Runtime::new().unwrap();
    let sr = 44100u32;
    // Full-scale 0 dBFS stereo sine wave (200 ms) to exercise SPL safety lock.
    let hot_pcm: Vec<u8> = (0..(sr as usize / 5))
        .flat_map(|i| {
            let s = ((2.0 * std::f64::consts::PI * 440.0 * i as f64 / sr as f64).sin() * 32000.0)
                .round() as i16;
            let b = s.to_le_bytes();
            [b[0], b[1], b[0], b[1]]
        })
        .collect();

    let run_with_attenuation = |attenuation_db: f64| -> f64 {
        let pcm_clone = hot_pcm.clone();
        let tts = TTSClient::with_mock(Arc::new(move |_, _, send| {
            send(AudioChunk {
                pcm: pcm_clone.clone(),
                sample_rate: sr,
                channels: 2,
                spatial: None,
                scene: None,
            })?;
            Ok(())
        }));
        let sink = Arc::new(CaptureSink {
            attenuation_db,
            pcm: Mutex::new(Vec::new()),
        });
        let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
            output_bus: OutputBus::new(),
            tts: Some(tts),
            sink: Arc::clone(&sink) as Arc<dyn AudioSink>,
            ref_audio_path: String::new(),
            voice_dir: String::new(),
            project_root: None,
            head_pose: None,
            emit_bus_replies: false,
            sleep_ambience: None,
            speak_enabled: Arc::new(AtomicBool::new(true)),
            rt_handle: rt.handle().clone(),
        });
        let expected_lock = HeadsetSplLock::with_endpoint_attenuation(
            DEFAULT_MAX_LISTENING_SPL_DB,
            HEADSET_NOMINAL_FULLSCALE_SPL_DB,
            attenuation_db,
        );
        assert!((pipe.live_spl_lock().fullscale_spl_db - expected_lock.fullscale_spl_db).abs() < 1e-6);

        let turn = Turn::new("user", "test spl");
        assert!(pipe.begin_turn(&turn, &Control::default()));
        pipe.text_turn(&turn, "hello.");
        pipe.end_turn(&turn);
        let rx = pipe.playback(turn.id).unwrap().lock().completion();
        let status = rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
        assert_eq!(status, "full");

        let captured = sink.pcm.lock();
        assert!(!captured.is_empty());
        let mut frames = Vec::new();
        pcm16le_to_stereo_f32(&captured, &mut frames);
        frames
            .iter()
            .fold(0.0f64, |m, &[l, r]| m.max((l as f64).abs()).max((r as f64).abs()))
    };

    let peak_full_os = run_with_attenuation(0.0);
    let peak_quiet_os = run_with_attenuation(-18.0);
    // At 0 dB system volume (88 dB nominal fullscale), 72 dB RMS / 82 dB peak must attenuate strongly (< 0.30).
    assert!(
        peak_full_os < 0.30,
        "SPL lock bypass detected at 0 dB OS volume: peak={peak_full_os}"
    );
    // When OS volume is attenuated by -18 dB, digital output retains higher amplitude safely.
    assert!(
        peak_quiet_os > peak_full_os * 2.5,
        "live endpoint attenuation must adjust SPL headroom: full={peak_full_os}, quiet={peak_quiet_os}"
    );
}

#[test]
fn voice_out_autoloads_cue_manifest_and_reloads_on_voice_version_switch() {
    use crate::outputs::voice::cue_manifest::CharacterCueManifest;

    let rt = tokio::runtime::Runtime::new().unwrap();
    let tmp = std::env::temp_dir().join(format!(
        "wife_cue_autoload_{}_{}",
        std::process::id(),
        rand::random::<u32>()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let v1 = tmp.join("v1");
    let v2 = tmp.join("v2");
    std::fs::create_dir_all(&v1).unwrap();
    std::fs::create_dir_all(&v2).unwrap();

    let sr = 44100u32;
    let write_tone_wav = |path: &std::path::Path, freq_hz: f64| {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p).unwrap();
        }
        let samples: Vec<i16> = (0..(sr as usize / 2))
            .map(|i| ((2.0 * std::f64::consts::PI * freq_hz * i as f64 / sr as f64).sin() * 12000.0) as i16)
            .collect();
        let data_len = (samples.len() * 2) as u32;
        let mut buf = Vec::with_capacity(44 + data_len as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_len).to_le_bytes());
        buf.extend_from_slice(b"WAVEfmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&sr.to_le_bytes());
        buf.extend_from_slice(&(sr * 2).to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(path, buf).unwrap();
    };

    let mut manifest_v1 = CharacterCueManifest::build_generation_plan("hana", "ja", "sig_v1", "v1", 10);
    for scene in ["think_hold", "ear_intimate_breath"] {
        let entry = &mut manifest_v1.scenes.get_mut(scene).unwrap()[0];
        write_tone_wav(&v1.join(&entry.rel_wav_path), 320.0);
        entry.ready = true;
    }
    manifest_v1.save(&v1).unwrap();

    let mut manifest_v2 = CharacterCueManifest::build_generation_plan("hana", "ja", "sig_v2", "v2", 10);
    let entry_v2 = &mut manifest_v2.scenes.get_mut("shy_react").unwrap()[0];
    write_tone_wav(&v2.join(&entry_v2.rel_wav_path), 640.0);
    entry_v2.ready = true;
    manifest_v2.save(&v2).unwrap();

    let pipe = VoiceOutPipeline::from_config(VoiceOutConfig {
        output_bus: OutputBus::new(),
        tts: None,
        sink: Arc::new(NullAudioSink::new()),
        ref_audio_path: String::new(),
        voice_dir: v1.to_string_lossy().to_string(),
        project_root: None,
        head_pose: None,
        emit_bus_replies: false,
        sleep_ambience: None,
        speak_enabled: Arc::new(AtomicBool::new(true)),
        rt_handle: rt.handle().clone(),
    });
    assert_eq!(pipe.cue_cache().len(), 2, "from_config must autoload ready cues from manifest");
    assert!(
        prepare_pre_speech_mask(pipe.cue_cache(), "general", 360).is_some(),
        "general emotion must resolve think_hold cue mask"
    );
    assert!(
        prepare_pre_speech_mask(pipe.cue_cache(), "aroused", 360).is_some(),
        "aroused emotion must resolve ear_intimate_breath cue mask"
    );

    // Switching active voice version clears v1 cues and reloads v2 manifest.
    let reloaded = pipe.set_active_voice_dir(&v2, String::new());
    assert_eq!(reloaded, 1);
    assert!(prepare_pre_speech_mask(pipe.cue_cache(), "shy", 360).is_some());
    assert!(prepare_pre_speech_mask(pipe.cue_cache(), "aroused", 360).is_none());

    let _ = std::fs::remove_dir_all(&tmp);
}
