//! Layer 2b (`outputs/desktop_ui`): Pure `Bus` presentation/reply/thought/aura `OutputSink`.
//! Strictly Layer 2b: ZERO cross-output imports, ZERO imports of `mind_loop/` or `bootstrap`.
//!
//! Emits events strictly conforming to `wife-ui/src/window.rs`:
//! - `Topic::Thought` carries `"inner_thought"` (and `"thought": {"inner_thought": ...}`),
//! - `Topic::Reply` carries cumulative `"text"` and `"final": bool` (never empty `"turn_start"` wipes),
//! - `Topic::ReplyCancel` carries `"turn_id"` on `TurnAborted` and `abort_turn`.

use std::sync::Arc;

use anyhow::Result;
use parking_lot::{Mutex, RwLock};
use serde_json::json;
use wife_core::bus::{Bus, Topic};

use crate::engines::traits::CapabilityHealth;
use crate::outputs::{ExpressionEvent, OutputId, OutputSink};

#[derive(Default)]
struct TurnBuffers {
    turn_id: Option<i64>,
    thought: String,
    reply: String,
    subtitle: String,
    follow_beat: bool,
}

impl TurnBuffers {
    fn reset_for(&mut self, turn_id: i64) {
        if self.turn_id != Some(turn_id) {
            self.turn_id = Some(turn_id);
            self.thought.clear();
            self.reply.clear();
            self.subtitle.clear();
            self.follow_beat = false;
        }
    }

    fn clear_if(&mut self, turn_id: i64) {
        if self.turn_id == Some(turn_id) {
            self.turn_id = None;
            self.thought.clear();
            self.reply.clear();
            self.subtitle.clear();
            self.follow_beat = false;
        }
    }
}

/// Pure `Bus` sink projecting living expression events to the borderless desktop overlay.
pub struct DesktopUiSink {
    bus: Bus,
    health: RwLock<CapabilityHealth>,
    buffers: Mutex<TurnBuffers>,
}

impl DesktopUiSink {
    pub fn new(bus: Bus) -> Self {
        Self {
            bus,
            health: RwLock::new(CapabilityHealth::Active),
            buffers: Mutex::new(TurnBuffers::default()),
        }
    }

    pub fn bus(&self) -> &Bus {
        &self.bus
    }

    pub fn set_health(&self, status: CapabilityHealth) {
        *self.health.write() = status;
    }

    pub fn into_arc(self) -> Arc<Self> {
        Arc::new(self)
    }
}

impl OutputSink for DesktopUiSink {
    fn id(&self) -> OutputId {
        OutputId::DesktopUi
    }

    fn name(&self) -> &'static str {
        "output.desktop_ui"
    }

    fn health(&self) -> CapabilityHealth {
        self.health.read().clone()
    }

    fn emit(&self, event: &ExpressionEvent) -> Result<()> {
        match event {
            ExpressionEvent::TurnStarted {
                turn_id,
                emotion,
                route_channel,
                route_session,
                voiced,
            } => {
                {
                    let mut buf = self.buffers.lock();
                    buf.turn_id = Some(*turn_id);
                    buf.thought.clear();
                    buf.reply.clear();
                    buf.subtitle.clear();
                    buf.follow_beat = false;
                }
                // Matches `wife-ui/src/window.rs` Topic::Thought reset handshake without posting an empty Reply.
                self.bus.post(
                    Topic::Thought,
                    json!({
                        "turn_id": turn_id,
                        "inner_thought": "",
                        "thought": {},
                        "emotion": emotion,
                        "channel": route_channel,
                        "session": route_session,
                        "voiced": voiced,
                    }),
                );
            }
            ExpressionEvent::ThoughtDelta { turn_id, text } => {
                let cumulative = {
                    let mut buf = self.buffers.lock();
                    buf.reset_for(*turn_id);
                    buf.thought.push_str(text);
                    buf.thought.clone()
                };
                self.bus.post(
                    Topic::Thought,
                    json!({
                        "turn_id": turn_id,
                        "inner_thought": cumulative,
                        "thought": { "inner_thought": cumulative },
                    }),
                );
            }
            ExpressionEvent::ReplyDelta {
                turn_id,
                text,
                voiced,
                follow_beat,
            } => {
                let cumulative = {
                    let mut buf = self.buffers.lock();
                    buf.reset_for(*turn_id);
                    if *follow_beat {
                        buf.follow_beat = true;
                    }
                    buf.reply.push_str(text);
                    buf.reply.clone()
                };
                if !cumulative.trim().is_empty() {
                    self.bus.post(
                        Topic::Reply,
                        json!({
                            "turn_id": turn_id,
                            "text": cumulative,
                            "voiced": voiced,
                            "follow_beat": follow_beat,
                            "final": false,
                        }),
                    );
                }
            }
            ExpressionEvent::SubtitleDelta {
                turn_id,
                text,
                voiced,
                is_final,
            } => {
                let (cumulative, had_follow_beat) = {
                    let mut buf = self.buffers.lock();
                    let fb = buf.turn_id == Some(*turn_id) && buf.follow_beat;
                    if *is_final {
                        buf.clear_if(*turn_id);
                        (text.clone(), fb)
                    } else {
                        buf.reset_for(*turn_id);
                        buf.subtitle.push_str(text);
                        (buf.subtitle.clone(), fb)
                    }
                };
                if !cumulative.trim().is_empty() {
                    let mut payload = json!({
                        "turn_id": turn_id,
                        "text": cumulative,
                        "subtitle": cumulative,
                        "voiced": voiced,
                        "final": is_final,
                    });
                    if had_follow_beat {
                        payload["follow_beat"] = json!(true);
                    }
                    self.bus.post(Topic::Reply, payload);
                }
            }
            ExpressionEvent::AuraShift { emotion, intensity } => {
                self.bus.post(
                    Topic::Presentation,
                    json!({ "kind": "aura_shift", "emotion": emotion, "intensity": intensity }),
                );
            }
            ExpressionEvent::TurnEnded {
                turn_id,
                delivered_text,
                voiced,
                subtitle_pending,
                ..
            } => {
                let (final_text, had_follow_beat) = {
                    let mut buf = self.buffers.lock();
                    let fb = buf.turn_id == Some(*turn_id) && buf.follow_beat;
                    let text = if !delivered_text.trim().is_empty() {
                        delivered_text.clone()
                    } else if !buf.subtitle.trim().is_empty() {
                        buf.subtitle.clone()
                    } else {
                        buf.reply.clone()
                    };
                    if !*subtitle_pending {
                        buf.clear_if(*turn_id);
                    }
                    (text, fb)
                };
                let mut payload = json!({
                    "turn_id": turn_id,
                    "text": final_text,
                    "voiced": voiced,
                    "final": !*subtitle_pending,
                });
                if had_follow_beat {
                    payload["follow_beat"] = json!(true);
                }
                self.bus.post(Topic::Reply, payload);
            }
            ExpressionEvent::TurnAborted { turn_id, reason } => {
                self.buffers.lock().clear_if(*turn_id);
                self.bus.post(
                    Topic::ReplyCancel,
                    json!({ "turn_id": turn_id, "reason": reason }),
                );
            }
            ExpressionEvent::ToolExecuted {
                turn_id,
                tool_name,
                ok,
                summary,
            } => {
                self.bus.post(
                    Topic::Notify,
                    json!({
                        "kind": "tool_result",
                        "turn_id": turn_id,
                        "tool": tool_name,
                        "ok": ok,
                        "summary": summary,
                    }),
                );
            }
            ExpressionEvent::CapabilityNotice { capability, health } => {
                self.bus.post(
                    Topic::Notify,
                    json!({
                        "kind": "capability_health",
                        "capability": capability,
                        "health": health,
                    }),
                );
            }
        }
        Ok(())
    }

    fn abort_turn(&self, turn_id: i64) {
        self.buffers.lock().clear_if(turn_id);
        self.bus.post(
            Topic::ReplyCancel,
            json!({ "turn_id": turn_id }),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;
    use serde_json::Value;

    #[test]
    fn desktop_ui_sink_matches_wife_ui_bus_schema() {
        let bus = Bus::new();
        let thoughts = Arc::new(Mutex::new(Vec::<Value>::new()));
        let replies = Arc::new(Mutex::new(Vec::<Value>::new()));
        let cancels = Arc::new(Mutex::new(Vec::<Value>::new()));

        let t_log = Arc::clone(&thoughts);
        bus.on(Topic::Thought, Arc::new(move |v| t_log.lock().push(v.clone())));
        let r_log = Arc::clone(&replies);
        bus.on(Topic::Reply, Arc::new(move |v| r_log.lock().push(v.clone())));
        let c_log = Arc::clone(&cancels);
        bus.on(Topic::ReplyCancel, Arc::new(move |v| c_log.lock().push(v.clone())));

        let sink = DesktopUiSink::new(bus);
        sink.emit(&ExpressionEvent::TurnStarted {
            turn_id: 42,
            emotion: "happy".into(),
            route_channel: "desktop".into(),
            route_session: String::new(),
            voiced: false,
        })
        .unwrap();
        assert!(replies.lock().is_empty(), "TurnStarted must not post empty Topic::Reply");
        assert_eq!(thoughts.lock()[0]["inner_thought"], "");

        sink.emit(&ExpressionEvent::ThoughtDelta {
            turn_id: 42,
            text: "he came ".into(),
        })
        .unwrap();
        sink.emit(&ExpressionEvent::ThoughtDelta {
            turn_id: 42,
            text: "home early".into(),
        })
        .unwrap();
        let last_thought = thoughts.lock().last().cloned().unwrap();
        assert_eq!(last_thought["turn_id"], 42);
        assert_eq!(last_thought["inner_thought"], "he came home early");
        assert_eq!(last_thought["thought"]["inner_thought"], "he came home early");

        sink.emit(&ExpressionEvent::ReplyDelta {
            turn_id: 42,
            text: "Welcome ".into(),
            voiced: false,
            follow_beat: false,
        })
        .unwrap();
        sink.emit(&ExpressionEvent::ReplyDelta {
            turn_id: 42,
            text: "back!".into(),
            voiced: false,
            follow_beat: false,
        })
        .unwrap();
        sink.emit(&ExpressionEvent::TurnEnded {
            turn_id: 42,
            delivered_text: "Welcome back!".into(),
            voiced: false,
            emotion: "happy".into(),
            proactive: false,
            route_channel: "desktop".into(),
            route_session: String::new(),
            subtitle_pending: false,
        })
        .unwrap();

        let r = replies.lock();
        assert_eq!(r.len(), 3);
        assert_eq!(r[0]["text"], "Welcome ");
        assert_eq!(r[0]["voiced"], false);
        assert_eq!(r[0]["final"], false);
        assert_eq!(r[1]["text"], "Welcome back!");
        assert_eq!(r[1]["voiced"], false);
        assert_eq!(r[1]["final"], false);
        assert_eq!(r[2]["text"], "Welcome back!");
        assert_eq!(r[2]["voiced"], false);
        assert_eq!(r[2]["final"], true);
        drop(r);

        sink.emit(&ExpressionEvent::TurnAborted {
            turn_id: 43,
            reason: "barge_in".into(),
        })
        .unwrap();
        sink.abort_turn(44);

        let c = cancels.lock();
        assert_eq!(c.len(), 2);
        assert_eq!(c[0]["turn_id"], 43);
        assert_eq!(c[0]["reason"], "barge_in");
        assert_eq!(c[1]["turn_id"], 44);
    }
}
