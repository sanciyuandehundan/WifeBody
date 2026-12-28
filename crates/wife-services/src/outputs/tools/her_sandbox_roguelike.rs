//! Optional roguelike / turn-based minigame sandbox adapter.
//!
//! Kept outside core `her_sandbox.rs` so the base Windows Sandbox host stays
//! strictly focused on `.wsb` lifecycle and generic mailbox IPC.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Roguelike / grid movement direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GridDirection {
    Up,
    Down,
    Left,
    Right,
    Wait,
}

impl GridDirection {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Up => "up",
            Self::Down => "down",
            Self::Left => "left",
            Self::Right => "right",
            Self::Wait => "wait",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "up" | "n" | "north" => Some(Self::Up),
            "down" | "s" | "south" => Some(Self::Down),
            "left" | "w" | "west" => Some(Self::Left),
            "right" | "e" | "east" => Some(Self::Right),
            "wait" | "pass" => Some(Self::Wait),
            _ => None,
        }
    }
}

/// Action verb for turn-based minigames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnVerb {
    Attack,
    Defend,
    Skill,
    Item,
    EndTurn,
}

impl TurnVerb {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Attack => "attack",
            Self::Defend => "defend",
            Self::Skill => "skill",
            Self::Item => "item",
            Self::EndTurn => "end_turn",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "attack" => Some(Self::Attack),
            "defend" => Some(Self::Defend),
            "skill" => Some(Self::Skill),
            "item" => Some(Self::Item),
            "end_turn" | "end" => Some(Self::EndTurn),
            _ => None,
        }
    }
}

/// Validated roguelike / turn-based minigame action (pure data structure; does not launch the sandbox).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoguelikeAction {
    Move {
        direction: GridDirection,
        steps: u8,
    },
    Turn {
        verb: TurnVerb,
        slot: Option<u8>,
        target_index: Option<u8>,
    },
    InspectBoard {
        region: Option<String>,
    },
}

impl RoguelikeAction {
    /// Converts into mailbox action name and argument map sent to the sandbox agent.
    pub fn to_mailbox_payload(&self) -> (&'static str, Map<String, Value>) {
        let mut map = Map::new();
        match self {
            Self::Move { direction, steps } => {
                map.insert("direction".into(), Value::String(direction.as_str().into()));
                map.insert("steps".into(), Value::from(*steps));
                ("roguelike_move", map)
            }
            Self::Turn {
                verb,
                slot,
                target_index,
            } => {
                map.insert("verb".into(), Value::String(verb.as_str().into()));
                if let Some(s) = slot {
                    map.insert("slot".into(), Value::from(*s));
                }
                if let Some(t) = target_index {
                    map.insert("target_index".into(), Value::from(*t));
                }
                ("turn_action", map)
            }
            Self::InspectBoard { region } => {
                if let Some(r) = region {
                    map.insert("region".into(), Value::String(r.clone()));
                }
                ("inspect_board", map)
            }
        }
    }
}

/// Pure static validator for optional roguelike / turn-based sandbox tool calls.
pub fn validate_roguelike_tool_args(tool_name: &str, args: &Map<String, Value>) -> Option<Result<Value>> {
    match tool_name.trim() {
        "sandbox_roguelike_move" => Some((|| {
            let dir_raw = args.get("direction").and_then(|v| v.as_str()).unwrap_or("");
            let Some(direction) = GridDirection::parse(dir_raw) else {
                bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxBadDir));
            };
            let steps = match args.get("steps") {
                None | Some(Value::Null) => 1u8,
                Some(v) => {
                    let Some(n) = v.as_u64() else {
                        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxBadSteps));
                    };
                    if !(1..=5).contains(&n) {
                        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxStepsRange));
                    }
                    n as u8
                }
            };
            let action = RoguelikeAction::Move { direction, steps };
            Ok(serde_json::to_value(action)?)
        })()),
        "sandbox_turn_action" => Some((|| {
            let verb_raw = args.get("verb").and_then(|v| v.as_str()).unwrap_or("");
            let Some(verb) = TurnVerb::parse(verb_raw) else {
                bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxBadVerb));
            };
            let slot = match args.get("slot") {
                None | Some(Value::Null) => None,
                Some(v) => {
                    let Some(n) = v.as_u64() else {
                        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxBadSlot));
                    };
                    if n > 9 {
                        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxSlotRange));
                    }
                    Some(n as u8)
                }
            };
            if matches!(verb, TurnVerb::Skill | TurnVerb::Item) && slot.is_none() {
                bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxNeedSlot));
            }
            let target_index = match args.get("target_index") {
                None | Some(Value::Null) => None,
                Some(v) => {
                    let Some(n) = v.as_u64() else {
                        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxBadTarget));
                    };
                    if n > 15 {
                        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxTargetRange));
                    }
                    Some(n as u8)
                }
            };
            let action = RoguelikeAction::Turn {
                verb,
                slot,
                target_index,
            };
            Ok(serde_json::to_value(action)?)
        })()),
        "sandbox_inspect_board" => Some((|| {
            for k in args.keys() {
                if k != "region" {
                    bail!("{}", wife_i18n::his().fmt_error_svc_sandbox_unknown_arg(k));
                }
            }
            let region = match args.get("region") {
                None | Some(Value::Null) => None,
                Some(v) => {
                    let Some(s) = v.as_str() else {
                        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxRegionStr));
                    };
                    let t = s.trim();
                    if t.chars().count() > 32 {
                        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcSandboxRegionLen));
                    }
                    (!t.is_empty()).then(|| t.to_string())
                }
            };
            Ok(serde_json::to_value(RoguelikeAction::InspectBoard { region })?)
        })()),
        _ => None,
    }
}
