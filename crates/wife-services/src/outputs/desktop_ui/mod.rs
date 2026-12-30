//! Layer 2b (`outputs/desktop_ui`): Typed `OutputBus` presentation/reply/thought/aura `OutputSink`.
//! Strictly Layer 2b: ZERO cross-output imports, ZERO imports of `mind_loop/` or `bootstrap`,
//! ZERO untyped `wife_core::bus::Bus` usage.

use std::sync::Arc;

use anyhow::Result;
use parking_lot::{Mutex, RwLock};
use wife_core::output_bus::{CapabilityHealth, OutputBus, OutputEvent, OutputId, OutputSink};

/// Cumulative snapshot of the active turn's desktop presentation buffers.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DesktopTurnSnapshot {
    pub turn_id: Option<i64>,
    pub emotion: String,
    pub intensity: f32,
    pub thought: String,
    pub reply: String,
    pub subtitle: String,
    pub voiced: bool,
    pub follow_beat: bool,
    pub speaking: bool,
    pub finalized: bool,
    pub aborted: bool,
}

/// Typed `OutputSink` projecting living expression events to desktop UI state & subscribers.
pub struct DesktopUiSink {
    output_bus: OutputBus,
    health: RwLock<CapabilityHealth>,
    state: Mutex<DesktopTurnSnapshot>,
    on_update: RwLock<Option<Arc<dyn Fn(&DesktopTurnSnapshot) + Send + Sync>>>,
}

impl DesktopUiSink {
    pub fn new(output_bus: OutputBus) -> Self {
        Self {
            output_bus,
            health: RwLock::new(CapabilityHealth::Active),
            state: Mutex::new(DesktopTurnSnapshot::default()),
            on_update: RwLock::new(None),
        }
    }

    pub fn output_bus(&self) -> &OutputBus {
        &self.output_bus
    }

    pub fn set_health(&self, status: CapabilityHealth) {
        *self.health.write() = status;
    }

    pub fn set_on_update(&self, cb: Option<Arc<dyn Fn(&DesktopTurnSnapshot) + Send + Sync>>) {
        *self.on_update.write() = cb;
    }

    pub fn snapshot(&self) -> DesktopTurnSnapshot {
        self.state.lock().clone()
    }

    pub fn into_arc(self) -> Arc<Self> {
        Arc::new(self)
    }

    fn notify_observer(&self, snap: &DesktopTurnSnapshot) {
        if let Some(cb) = self.on_update.read().clone() {
            cb(snap);
        }
    }
}

impl OutputSink for DesktopUiSink {
    fn id(&self) -> OutputId {
        OutputId::DesktopUi
    }

    fn health(&self) -> CapabilityHealth {
        self.health.read().clone()
    }

    fn on_event(&self, event: &OutputEvent) -> Result<()> {
        let updated = {
            let mut st = self.state.lock();
            match event {
                OutputEvent::TurnStarted { turn_id, control } => {
                    st.turn_id = Some(*turn_id);
                    st.emotion = control.emotion.clone();
                    st.thought.clear();
                    st.reply.clear();
                    st.subtitle.clear();
                    st.voiced = control.voiced;
                    st.follow_beat = false;
                    st.finalized = false;
                    st.aborted = false;
                    Some(st.clone())
                }
                OutputEvent::ThoughtDelta { turn_id, delta } => {
                    if st.turn_id != Some(*turn_id) {
                        st.turn_id = Some(*turn_id);
                        st.thought.clear();
                        st.reply.clear();
                        st.subtitle.clear();
                        st.follow_beat = false;
                        st.finalized = false;
                        st.aborted = false;
                    }
                    st.thought.push_str(delta);
                    Some(st.clone())
                }
                OutputEvent::VoiceDelta {
                    turn_id,
                    text,
                    kana,
                    follow_beat,
                } => {
                    if kana.is_some() {
                        None
                    } else {
                        if st.turn_id != Some(*turn_id) {
                            st.turn_id = Some(*turn_id);
                            st.thought.clear();
                            st.reply.clear();
                            st.subtitle.clear();
                            st.finalized = false;
                            st.aborted = false;
                        }
                        if *follow_beat {
                            st.follow_beat = true;
                        }
                        st.reply.push_str(text);
                        Some(st.clone())
                    }
                }
                OutputEvent::SubtitleDelta {
                    turn_id,
                    text,
                    voiced,
                    is_final,
                } => {
                    if st.turn_id != Some(*turn_id) {
                        st.turn_id = Some(*turn_id);
                        st.subtitle.clear();
                        st.aborted = false;
                    }
                    st.voiced = *voiced;
                    if *is_final {
                        st.subtitle = text.clone();
                        st.finalized = true;
                    } else {
                        st.subtitle.push_str(text);
                    }
                    Some(st.clone())
                }
                OutputEvent::TurnStreamEnded {
                    turn_id,
                    full_text,
                    voiced,
                    subtitle_pending,
                } => {
                    if st.turn_id == Some(*turn_id) || st.turn_id.is_none() {
                        st.turn_id = Some(*turn_id);
                        if !full_text.trim().is_empty() {
                            st.reply = full_text.clone();
                        }
                        st.voiced = *voiced;
                        if !*subtitle_pending {
                            st.finalized = true;
                        }
                        Some(st.clone())
                    } else {
                        None
                    }
                }
                OutputEvent::TurnAborted { turn_id, .. } => {
                    if st.turn_id == Some(*turn_id) {
                        st.aborted = true;
                        st.speaking = false;
                        st.finalized = false;
                        Some(st.clone())
                    } else {
                        None
                    }
                }
                OutputEvent::AiSpeaking { speaking, .. } => {
                    st.speaking = *speaking;
                    Some(st.clone())
                }
                OutputEvent::AuraShift { emotion, intensity } => {
                    st.emotion = emotion.clone();
                    st.intensity = *intensity;
                    Some(st.clone())
                }
                OutputEvent::Shutdown => {
                    st.speaking = false;
                    Some(st.clone())
                }
                _ => None,
            }
        };
        if let Some(snap) = updated {
            self.notify_observer(&snap);
        }
        Ok(())
    }

    fn abort_turn(&self, turn_id: i64) {
        let snap = {
            let mut st = self.state.lock();
            if st.turn_id == Some(turn_id) {
                st.aborted = true;
                st.speaking = false;
                st.finalized = false;
                Some(st.clone())
            } else {
                None
            }
        };
        if let Some(s) = snap {
            self.notify_observer(&s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wife_core::output_bus::{OutputRoute, TurnOutputControl};

    #[test]
    fn desktop_ui_sink_accumulates_typed_output_bus_events() {
        let bus = OutputBus::new();
        let sink = DesktopUiSink::new(bus.clone()).into_arc();
        bus.register_sink(sink.clone());

        bus.emit(&OutputEvent::TurnStarted {
            turn_id: 42,
            control: TurnOutputControl {
                emotion: "happy".into(),
                route: OutputRoute::new("desktop", ""),
                voiced: false,
                proactive: false,
                input_is_text: true,
            },
        });
        bus.emit(&OutputEvent::ThoughtDelta {
            turn_id: 42,
            delta: "he came ".into(),
        });
        bus.emit(&OutputEvent::ThoughtDelta {
            turn_id: 42,
            delta: "home early".into(),
        });
        bus.emit(&OutputEvent::VoiceDelta {
            turn_id: 42,
            text: "Welcome ".into(),
            kana: None,
            follow_beat: false,
        });
        bus.emit(&OutputEvent::VoiceDelta {
            turn_id: 42,
            text: "back!".into(),
            kana: None,
            follow_beat: false,
        });
        bus.emit(&OutputEvent::TurnStreamEnded {
            turn_id: 42,
            full_text: "Welcome back!".into(),
            voiced: false,
            subtitle_pending: false,
        });

        let snap = sink.snapshot();
        assert_eq!(snap.turn_id, Some(42));
        assert_eq!(snap.thought, "he came home early");
        assert_eq!(snap.reply, "Welcome back!");
        assert!(snap.finalized);
        assert!(!snap.aborted);

        bus.abort_turn(42, "barge_in");
        assert!(sink.snapshot().aborted);
    }
}
