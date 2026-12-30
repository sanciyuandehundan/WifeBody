//! Single co-located `ToolRegistry` uniting every tool's name, schema, localized description,
//! policy gate (`fn(&EffectivePolicy) -> bool`), execution mode (`SyncQuery` vs `AsyncErrand`),
//! mutability flag, and executor function.
//!
//! Compile-time impossible for schema, i18n description, policy gate, and executor to drift!

use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;
use wife_i18n::PromptKey;
use wife_mind::acting::{ToolDescription, ToolDescriptor, ToolMode};
use wife_mind::policy::{EffectivePolicy, PolicyAuthority};

use crate::outputs::tools::tool_dispatcher::{
    ToolContext, ToolDispatcher, ToolExecutorBackend, ToolInvocation, ToolOutcome,
};

pub type ToolPolicyGate = fn(&EffectivePolicy) -> bool;
pub type ToolContextGate = fn(&ToolContext, &EffectivePolicy) -> bool;
pub type ToolExecFn = fn(&ToolDispatcher, &ToolInvocation) -> Result<ToolOutcome>;

/// One co-located registration record for a built-in tool.
pub struct RegisteredTool {
    pub name: &'static str,
    pub description: ToolDescription,
    pub parameters: Value,
    pub policy_gate: ToolPolicyGate,
    pub context_gate: ToolContextGate,
    pub mode: ToolMode,
    pub mutates: bool,
    pub executor: ToolExecFn,
}

impl RegisteredTool {
    pub fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            name: self.name.to_string(),
            description: self.description.clone(),
            parameters: self.parameters.clone(),
            mode: self.mode,
            mutates: self.mutates,
        }
    }
}

fn gate_always(_: &EffectivePolicy) -> bool {
    true
}

fn gate_her_life(p: &EffectivePolicy) -> bool {
    p.preferences.her_life_enabled
}

fn gate_her_pc(p: &EffectivePolicy) -> bool {
    p.preferences.her_life_enabled && p.preferences.her_pc_enabled
}

fn gate_her_sandbox(p: &EffectivePolicy) -> bool {
    p.preferences.her_life_enabled
        && p.preferences.her_pc_enabled
        && p.preferences.her_sandbox_enabled
}

fn gate_her_sandbox_install(p: &EffectivePolicy) -> bool {
    gate_her_sandbox(p) && p.preferences.her_sandbox_install_allowed
}

fn gate_his_pc(p: &EffectivePolicy) -> bool {
    p.preferences.his_pc_control_allowed
}

fn ctx_always(_: &ToolContext, _: &EffectivePolicy) -> bool {
    true
}

fn ctx_chrome_search(ctx: &ToolContext, _: &EffectivePolicy) -> bool {
    ctx.chrome_search.is_some()
}

fn ctx_bilibili(ctx: &ToolContext, _: &EffectivePolicy) -> bool {
    ctx.bilibili.is_some()
}

fn ctx_her_pc(ctx: &ToolContext, _: &EffectivePolicy) -> bool {
    ctx.her_pc.is_some()
}

fn ctx_her_sandbox(ctx: &ToolContext, _: &EffectivePolicy) -> bool {
    ctx.her_sandbox.is_some()
}

fn ctx_her_world(ctx: &ToolContext, effective: &EffectivePolicy) -> bool {
    ctx.her_world
        .as_ref()
        .is_some_and(|w| w.is_allowed_by(effective))
}

fn ctx_pc_control(ctx: &ToolContext, _: &EffectivePolicy) -> bool {
    ctx.pc_control.is_some()
}

fn empty_params() -> Value {
    json!({
        "type": "object",
        "properties": {},
        "additionalProperties": false
    })
}

/// Shared canonical key enum list for `her_box_key` (1:1 with `her_sandbox_agent.ps1`).
pub const SANDBOX_KEY_ENUM: &[&str] = &[
    "up", "down", "left", "right", "space", "enter", "esc", "tab", "pageup", "pagedown",
    "w", "a", "s", "d", "z", "x",
];

/// Builds the complete canonical table of built-in tools.
pub fn builtin_tools() -> Vec<RegisteredTool> {
    vec![
        // ---- SyncQuery tools (grounded into live reply before speaking) ----
        RegisteredTool {
            name: "calculate",
            description: ToolDescription::Localized(PromptKey::ToolCalculate),
            parameters: json!({
                "type": "object",
                "required": ["expression"],
                "properties": {
                    "expression": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": wife_mind::protocol::RUNAWAY_MAX_CHARS,
                        "x-wire-format": "arithmetic"
                    }
                },
                "additionalProperties": false
            }),
            policy_gate: gate_always,
            context_gate: ctx_always,
            mode: ToolMode::SyncQuery,
            mutates: false,
            executor: |d, r| d.exec_calculate(r),
        },
        RegisteredTool {
            name: "weather",
            description: ToolDescription::Localized(PromptKey::ToolWeather),
            parameters: json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "day": { "type": "string" }
                },
                "additionalProperties": false
            }),
            policy_gate: gate_always,
            context_gate: ctx_always,
            mode: ToolMode::SyncQuery,
            mutates: false,
            executor: |d, r| d.exec_weather(r),
        },
        RegisteredTool {
            name: "look_up",
            description: ToolDescription::Localized(PromptKey::ToolLookUp),
            parameters: json!({
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": { "type": "string", "minLength": 1 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 20 }
                },
                "additionalProperties": false
            }),
            policy_gate: gate_always,
            context_gate: ctx_chrome_search,
            mode: ToolMode::SyncQuery,
            mutates: false,
            executor: |d, r| d.exec_lookup(r),
        },
        RegisteredTool {
            name: "pc_list_windows",
            description: ToolDescription::Localized(PromptKey::ToolHisPc),
            parameters: empty_params(),
            policy_gate: gate_his_pc,
            context_gate: ctx_pc_control,
            mode: ToolMode::SyncQuery,
            mutates: false,
            executor: |d, r| d.exec_pc_control(r, "pc_list_windows"),
        },
        // ---- AsyncErrand: Bilibili ----
        RegisteredTool {
            name: "bilibili_feed",
            description: ToolDescription::Localized(PromptKey::SandboxToolsBiliFeedDesc),
            parameters: empty_params(),
            policy_gate: gate_her_life,
            context_gate: ctx_bilibili,
            mode: ToolMode::AsyncErrand,
            mutates: false,
            executor: |d, r| d.exec_bilibili(r, "feed"),
        },
        RegisteredTool {
            name: "bilibili_search",
            description: ToolDescription::Localized(PromptKey::SandboxToolsBiliSearchDesc),
            parameters: json!({
                "type": "object",
                "required": ["query"],
                "properties": { "query": { "type": "string", "minLength": 1 } },
                "additionalProperties": false
            }),
            policy_gate: gate_her_life,
            context_gate: ctx_bilibili,
            mode: ToolMode::AsyncErrand,
            mutates: false,
            executor: |d, r| d.exec_bilibili(r, "search"),
        },
        RegisteredTool {
            name: "bilibili_watch",
            description: ToolDescription::Localized(PromptKey::SandboxToolsBiliWatchDesc),
            parameters: json!({
                "type": "object",
                "required": ["bvid"],
                "properties": { "bvid": { "type": "string", "minLength": 1 } },
                "additionalProperties": false
            }),
            policy_gate: gate_her_life,
            context_gate: ctx_bilibili,
            mode: ToolMode::AsyncErrand,
            mutates: false,
            executor: |d, r| d.exec_bilibili(r, "watch"),
        },
        // ---- AsyncErrand: HerPc ----
        RegisteredTool {
            name: "her_pc_start",
            description: ToolDescription::Localized(PromptKey::ToolHerPc),
            parameters: empty_params(),
            policy_gate: gate_her_pc,
            context_gate: ctx_her_pc,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_pc(r, "start"),
        },
        RegisteredTool {
            name: "her_pc_stop",
            description: ToolDescription::Localized(PromptKey::ToolHerPc),
            parameters: empty_params(),
            policy_gate: gate_her_pc,
            context_gate: ctx_her_pc,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_pc(r, "stop"),
        },
        RegisteredTool {
            name: "her_pc_open",
            description: ToolDescription::Localized(PromptKey::ToolHerPc),
            parameters: json!({
                "type": "object",
                "required": ["url"],
                "properties": { "url": { "type": "string", "minLength": 1 } },
                "additionalProperties": false
            }),
            policy_gate: gate_her_pc,
            context_gate: ctx_her_pc,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_pc(r, "open"),
        },
        RegisteredTool {
            name: "her_pc_click",
            description: ToolDescription::Localized(PromptKey::ToolHerPc),
            parameters: json!({
                "type": "object",
                "required": ["item"],
                "properties": { "item": { "type": "integer", "minimum": 1 } },
                "additionalProperties": false
            }),
            policy_gate: gate_her_pc,
            context_gate: ctx_her_pc,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_pc(r, "click"),
        },
        RegisteredTool {
            name: "her_pc_type",
            description: ToolDescription::Localized(PromptKey::ToolHerPc),
            parameters: json!({
                "type": "object",
                "required": ["text"],
                "properties": {
                    "text": { "type": "string", "minLength": 1 },
                    "enter": { "type": "boolean" }
                },
                "additionalProperties": false
            }),
            policy_gate: gate_her_pc,
            context_gate: ctx_her_pc,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_pc(r, "type"),
        },
        RegisteredTool {
            name: "her_pc_key",
            description: ToolDescription::Localized(PromptKey::ToolHerPc),
            parameters: json!({
                "type": "object",
                "required": ["key"],
                "properties": {
                    "key": { "type": "string", "minLength": 1 },
                    "times": { "type": "integer", "minimum": 1, "maximum": 50 }
                },
                "additionalProperties": false
            }),
            policy_gate: gate_her_pc,
            context_gate: ctx_her_pc,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_pc(r, "key"),
        },
        RegisteredTool {
            name: "her_pc_describe",
            description: ToolDescription::Localized(PromptKey::ToolHerPc),
            parameters: empty_params(),
            policy_gate: gate_her_pc,
            context_gate: ctx_her_pc,
            mode: ToolMode::AsyncErrand,
            mutates: false,
            executor: |d, r| d.exec_her_pc(r, "describe"),
        },
        RegisteredTool {
            name: "her_pc_view",
            description: ToolDescription::Localized(PromptKey::ToolHerPc),
            parameters: empty_params(),
            policy_gate: gate_her_pc,
            context_gate: ctx_her_pc,
            mode: ToolMode::AsyncErrand,
            mutates: false,
            executor: |d, r| d.exec_her_pc(r, "view"),
        },
        RegisteredTool {
            name: "her_pc_screenshot",
            description: ToolDescription::Localized(PromptKey::ToolHerPc),
            parameters: empty_params(),
            policy_gate: gate_her_pc,
            context_gate: ctx_her_pc,
            mode: ToolMode::AsyncErrand,
            mutates: false,
            executor: |d, r| d.exec_her_pc(r, "screenshot"),
        },
        RegisteredTool {
            name: "her_pc_status",
            description: ToolDescription::Localized(PromptKey::ToolHerPc),
            parameters: empty_params(),
            policy_gate: gate_her_pc,
            context_gate: ctx_her_pc,
            mode: ToolMode::AsyncErrand,
            mutates: false,
            executor: |d, r| d.exec_her_pc(r, "status"),
        },
        RegisteredTool {
            name: "show_her_window",
            description: ToolDescription::Localized(PromptKey::ToolHerPc),
            parameters: json!({
                "type": "object",
                "properties": {
                    "window_id": { "type": "string", "enum": ["her_pc", "her_box"] },
                    "character_id": { "type": "string" }
                },
                "additionalProperties": false
            }),
            policy_gate: gate_her_pc,
            context_gate: ctx_her_pc,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_show_her_window(r),
        },
        // ---- AsyncErrand: HerSandbox ----
        RegisteredTool {
            name: "her_box_start",
            description: ToolDescription::Localized(PromptKey::ToolHerSandbox),
            parameters: empty_params(),
            policy_gate: gate_her_sandbox,
            context_gate: ctx_her_sandbox,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_sandbox(r, "start"),
        },
        RegisteredTool {
            name: "her_box_stop",
            description: ToolDescription::Localized(PromptKey::ToolHerSandbox),
            parameters: empty_params(),
            policy_gate: gate_her_sandbox,
            context_gate: ctx_her_sandbox,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_sandbox(r, "stop"),
        },
        RegisteredTool {
            name: "her_box_park",
            description: ToolDescription::Localized(PromptKey::ToolHerSandbox),
            parameters: empty_params(),
            policy_gate: gate_her_sandbox,
            context_gate: ctx_her_sandbox,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_sandbox(r, "park"),
        },
        RegisteredTool {
            name: "her_box_show",
            description: ToolDescription::Localized(PromptKey::ToolHerSandbox),
            parameters: empty_params(),
            policy_gate: gate_her_sandbox,
            context_gate: ctx_her_sandbox,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_sandbox(r, "show"),
        },
        RegisteredTool {
            name: "her_box_describe",
            description: ToolDescription::Localized(PromptKey::ToolHerSandbox),
            parameters: empty_params(),
            policy_gate: gate_her_sandbox,
            context_gate: ctx_her_sandbox,
            mode: ToolMode::AsyncErrand,
            mutates: false,
            executor: |d, r| d.exec_her_sandbox(r, "describe"),
        },
        RegisteredTool {
            name: "her_box_screenshot",
            description: ToolDescription::Localized(PromptKey::ToolHerSandbox),
            parameters: empty_params(),
            policy_gate: gate_her_sandbox,
            context_gate: ctx_her_sandbox,
            mode: ToolMode::AsyncErrand,
            mutates: false,
            executor: |d, r| d.exec_her_sandbox(r, "screenshot"),
        },
        RegisteredTool {
            name: "her_box_status",
            description: ToolDescription::Localized(PromptKey::ToolHerSandbox),
            parameters: empty_params(),
            policy_gate: gate_her_sandbox,
            context_gate: ctx_her_sandbox,
            mode: ToolMode::AsyncErrand,
            mutates: false,
            executor: |d, r| d.exec_her_sandbox(r, "status"),
        },
        RegisteredTool {
            name: "her_box_open",
            description: ToolDescription::Localized(PromptKey::ToolHerSandbox),
            parameters: json!({
                "type": "object",
                "required": ["what"],
                "properties": { "what": { "type": "string", "minLength": 1 } },
                "additionalProperties": false
            }),
            policy_gate: gate_her_sandbox,
            context_gate: ctx_her_sandbox,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_sandbox(r, "open"),
        },
        RegisteredTool {
            name: "her_box_install",
            description: ToolDescription::Localized(PromptKey::ToolHerSandbox),
            parameters: json!({
                "type": "object",
                "required": ["url"],
                "properties": { "url": { "type": "string", "minLength": 1 } },
                "additionalProperties": false
            }),
            policy_gate: gate_her_sandbox_install,
            context_gate: ctx_her_sandbox,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_sandbox(r, "install"),
        },
        RegisteredTool {
            name: "her_box_key",
            description: ToolDescription::Localized(PromptKey::ToolHerSandbox),
            parameters: json!({
                "type": "object",
                "required": ["key"],
                "properties": {
                    "key": { "type": "string", "enum": SANDBOX_KEY_ENUM },
                    "times": { "type": "integer", "minimum": 1, "maximum": 10 }
                },
                "additionalProperties": false
            }),
            policy_gate: gate_her_sandbox,
            context_gate: ctx_her_sandbox,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_sandbox(r, "key"),
        },
        // ---- AsyncErrand: HerWorld ----
        RegisteredTool {
            name: "her_world_start",
            description: ToolDescription::Localized(PromptKey::ToolHerWorldStart),
            parameters: empty_params(),
            policy_gate: gate_her_life,
            context_gate: ctx_her_world,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_world(r, "start"),
        },
        RegisteredTool {
            name: "her_world_stop",
            description: ToolDescription::Localized(PromptKey::ToolHerWorldStop),
            parameters: json!({
                "type": "object",
                "properties": { "wait_secs": { "type": "integer", "minimum": 1, "maximum": 300 } },
                "additionalProperties": false
            }),
            policy_gate: gate_her_life,
            context_gate: ctx_her_world,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_world(r, "stop"),
        },
        RegisteredTool {
            name: "her_world_command",
            description: ToolDescription::Localized(PromptKey::ToolHerWorldCommand),
            parameters: json!({
                "type": "object",
                "required": ["command"],
                "properties": { "command": { "type": "string", "minLength": 1 } },
                "additionalProperties": false
            }),
            policy_gate: gate_her_life,
            context_gate: ctx_her_world,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_world(r, "command"),
        },
        RegisteredTool {
            name: "her_world_status",
            description: ToolDescription::Localized(PromptKey::ToolHerWorldStatus),
            parameters: empty_params(),
            policy_gate: gate_her_life,
            context_gate: ctx_her_world,
            mode: ToolMode::AsyncErrand,
            mutates: false,
            executor: |d, r| d.exec_her_world(r, "status"),
        },
        RegisteredTool {
            name: "her_world_backup",
            description: ToolDescription::Localized(PromptKey::ToolHerWorldBackup),
            parameters: empty_params(),
            policy_gate: gate_her_life,
            context_gate: ctx_her_world,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_her_world(r, "backup"),
        },
        RegisteredTool {
            name: "her_world_logs",
            description: ToolDescription::Localized(PromptKey::ToolHerWorldLogs),
            parameters: json!({
                "type": "object",
                "properties": { "max_lines": { "type": "integer", "minimum": 1, "maximum": 500 } },
                "additionalProperties": false
            }),
            policy_gate: gate_her_life,
            context_gate: ctx_her_world,
            mode: ToolMode::AsyncErrand,
            mutates: false,
            executor: |d, r| d.exec_her_world(r, "logs"),
        },
        // ---- AsyncErrand: His PC & Game Control ----
        RegisteredTool {
            name: "pc_volume",
            description: ToolDescription::Localized(PromptKey::ToolHisPc),
            parameters: json!({
                "type": "object",
                "required": ["volume_action"],
                "properties": {
                    "volume_action": { "type": "string", "enum": ["up", "down", "mute"] },
                    "steps": { "type": "integer", "minimum": 1, "maximum": 10 }
                },
                "additionalProperties": false
            }),
            policy_gate: gate_his_pc,
            context_gate: ctx_pc_control,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_pc_control(r, "pc_volume"),
        },
        RegisteredTool {
            name: "pc_media",
            description: ToolDescription::Localized(PromptKey::ToolHisPc),
            parameters: json!({
                "type": "object",
                "required": ["media_action"],
                "properties": {
                    "media_action": { "type": "string", "enum": ["play_pause", "play", "pause", "next", "previous", "stop"] }
                },
                "additionalProperties": false
            }),
            policy_gate: gate_his_pc,
            context_gate: ctx_pc_control,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_pc_control(r, "pc_media"),
        },
        RegisteredTool {
            name: "pc_focus_window",
            description: ToolDescription::Localized(PromptKey::ToolHisPc),
            parameters: json!({
                "type": "object",
                "required": ["target"],
                "properties": { "target": { "type": "string", "minLength": 1 } },
                "additionalProperties": false
            }),
            policy_gate: gate_his_pc,
            context_gate: ctx_pc_control,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_pc_control(r, "pc_focus_window"),
        },
        RegisteredTool {
            name: "pc_press_key",
            description: ToolDescription::Localized(PromptKey::ToolHisPc),
            parameters: json!({
                "type": "object",
                "required": ["key"],
                "properties": {
                    "key": { "type": "string", "minLength": 1 },
                    "game_scancode": { "type": "boolean" }
                },
                "additionalProperties": false
            }),
            policy_gate: gate_his_pc,
            context_gate: ctx_pc_control,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_pc_control(r, "pc_press_key"),
        },
        RegisteredTool {
            name: "game_key",
            description: ToolDescription::Localized(PromptKey::ToolGame),
            parameters: json!({
                "type": "object",
                "required": ["key"],
                "properties": {
                    "key": { "type": "string", "minLength": 1 },
                    "mode": { "type": "string", "enum": ["tap", "hold", "down", "up"] },
                    "duration_ms": { "type": "integer", "minimum": 10, "maximum": 5000 }
                },
                "additionalProperties": false
            }),
            policy_gate: gate_his_pc,
            context_gate: ctx_pc_control,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_pc_control(r, "game_key"),
        },
        RegisteredTool {
            name: "game_mouse",
            description: ToolDescription::Localized(PromptKey::ToolGame),
            parameters: json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["click", "move_rel", "scroll", "down", "up"] },
                    "button": { "type": "string", "enum": ["left", "right", "middle"] },
                    "x": { "type": "integer" },
                    "y": { "type": "integer" },
                    "dx": { "type": "integer" },
                    "dy": { "type": "integer" },
                    "delta": { "type": "integer" }
                },
                "additionalProperties": false
            }),
            policy_gate: gate_his_pc,
            context_gate: ctx_pc_control,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_pc_control(r, "game_mouse"),
        },
        RegisteredTool {
            name: "game_stop_input",
            description: ToolDescription::Localized(PromptKey::ToolGame),
            parameters: empty_params(),
            policy_gate: gate_his_pc,
            context_gate: ctx_pc_control,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_pc_control(r, "game_stop_input"),
        },
        RegisteredTool {
            name: "game_exit",
            description: ToolDescription::Localized(PromptKey::ToolGame),
            parameters: json!({
                "type": "object",
                "properties": { "reason": { "type": "string" } },
                "additionalProperties": false
            }),
            policy_gate: gate_his_pc,
            context_gate: ctx_pc_control,
            mode: ToolMode::AsyncErrand,
            mutates: true,
            executor: |d, r| d.exec_pc_control(r, "game_exit"),
        },
    ]
}

enum ToolBackend {
    Dispatcher(Arc<ToolDispatcher>),
    Custom(Arc<dyn ToolExecutorBackend>),
}

/// Co-located single source of truth for tool discovery, policy gating, and execution.
pub struct ToolRegistry {
    backend: ToolBackend,
    policy: Arc<PolicyAuthority>,
    builtins: Vec<RegisteredTool>,
    index: HashMap<&'static str, usize>,
}

impl ToolRegistry {
    pub fn new(dispatcher: Arc<ToolDispatcher>, policy: Arc<PolicyAuthority>) -> Self {
        Self::from_backend(ToolBackend::Dispatcher(dispatcher), policy)
    }

    /// Look up one built-in tool's canonical `ToolDescriptor` by exact name.
    pub fn builtin_descriptor(name: &str) -> Option<ToolDescriptor> {
        builtin_tools()
            .into_iter()
            .find(|t| t.name == name)
            .map(|t| t.descriptor())
    }

    /// Construct a `ToolRegistry` backed by any pluggable `ToolExecutorBackend` (e.g. sandboxed
    /// or spy executor in end-to-end tests) while preserving 100% of `EffectivePolicy` gating.
    pub fn with_backend(
        backend: Arc<dyn ToolExecutorBackend>,
        policy: Arc<PolicyAuthority>,
    ) -> Self {
        Self::from_backend(ToolBackend::Custom(backend), policy)
    }

    fn from_backend(backend: ToolBackend, policy: Arc<PolicyAuthority>) -> Self {
        let builtins = builtin_tools();
        let mut index = HashMap::with_capacity(builtins.len());
        for (i, tool) in builtins.iter().enumerate() {
            index.insert(tool.name, i);
        }
        Self {
            backend,
            policy,
            builtins,
            index,
        }
    }

    pub fn context(&self) -> ToolContext {
        match &self.backend {
            ToolBackend::Dispatcher(d) => d.context(),
            ToolBackend::Custom(_) => ToolContext::default(),
        }
    }

    pub fn mode_of(&self, tool_name: &str) -> ToolMode {
        self.index
            .get(tool_name)
            .map(|&i| self.builtins[i].mode)
            .unwrap_or(ToolMode::AsyncErrand)
    }

    /// Returns active `ToolDescriptor`s matching `effective`, live `ToolContext`, and optional
    /// `mode_filter` (`SyncQuery` vs `AsyncErrand`), plus dynamic Addon v2 tools when allowed.
    pub fn active_descriptors(
        &self,
        effective: &EffectivePolicy,
        mode_filter: Option<ToolMode>,
    ) -> Vec<ToolDescriptor> {
        let (ctx_opt, addon_tools) = match &self.backend {
            ToolBackend::Dispatcher(d) => (Some(d.context()), d.declared_addon_tools()),
            ToolBackend::Custom(b) => (None, b.declared_addon_tools()),
        };
        let mut out = Vec::new();
        for tool in &self.builtins {
            if mode_filter.is_some_and(|m| tool.mode != m) {
                continue;
            }
            if !(tool.policy_gate)(effective) {
                continue;
            }
            if let Some(ref ctx) = ctx_opt {
                if !(tool.context_gate)(ctx, effective) {
                    continue;
                }
            }
            out.push(tool.descriptor());
        }
        if effective.preferences.addons_acting_allowed
            && mode_filter.is_none_or(|m| m == ToolMode::AsyncErrand)
        {
            for raw in addon_tools {
                let Some(name) = raw.get("name").and_then(Value::as_str).filter(|s| !s.is_empty())
                else {
                    continue;
                };
                if let Some((addon_id, _)) = name.split_once('/') {
                    if effective.is_addon_disabled(addon_id) {
                        continue;
                    }
                }
                let desc = raw
                    .get("description")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(name)
                    .to_string();
                let params = raw
                    .get("parameters")
                    .cloned()
                    .filter(Value::is_object)
                    .unwrap_or_else(empty_params);
                let mutates = !raw.get("reads").and_then(Value::as_bool).unwrap_or(false);
                out.push(ToolDescriptor {
                    name: name.to_string(),
                    description: ToolDescription::Summary(desc),
                    parameters: params,
                    mode: ToolMode::AsyncErrand,
                    mutates,
                });
            }
        }
        out
    }

    /// Executes a tool through the co-located `policy_gate` + `executor` (or pluggable backend /
    /// addon delegate).
    pub fn execute(&self, req: &ToolInvocation) -> Result<ToolOutcome> {
        let effective = self.policy.snapshot();
        if let Some(&idx) = self.index.get(req.tool_name.as_str()) {
            let entry = &self.builtins[idx];
            if !(entry.policy_gate)(&effective) {
                bail!("tool '{}' denied by EffectivePolicy", req.tool_name);
            }
            return match &self.backend {
                ToolBackend::Dispatcher(d) => {
                    if !(entry.context_gate)(&d.context(), &effective) {
                        bail!("tool '{}' denied by context or addon policy", req.tool_name);
                    }
                    (entry.executor)(d, req)
                }
                ToolBackend::Custom(b) => b.execute(req),
            };
        }
        if let Some((addon_id, tool_name)) = req.tool_name.split_once('/') {
            if !addon_id.is_empty() && !tool_name.is_empty() {
                if !effective.preferences.addons_acting_allowed
                    || effective.is_addon_disabled(addon_id)
                {
                    bail!("addon tool '{}' denied by EffectivePolicy", req.tool_name);
                }
                return match &self.backend {
                    ToolBackend::Dispatcher(d) => {
                        d.exec_addon_tool(req, addon_id, tool_name, req.args.clone())
                    }
                    ToolBackend::Custom(b) => b.execute(req),
                };
            }
        }
        bail!("unknown tool: {}", req.tool_name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wife_mind::acting::{parse_plan_typed, tool_specs_from_descriptors};
    use wife_mind::policy::HardwareMasterPolicy;

    #[test]
    fn her_pc_click_schema_matches_item_integer_and_all_builtins_have_unique_names() {
        let tools = builtin_tools();
        let mut seen = std::collections::HashSet::new();
        for t in &tools {
            assert!(seen.insert(t.name), "duplicate tool name {}", t.name);
        }
        let click = tools.iter().find(|t| t.name == "her_pc_click").unwrap();
        assert_eq!(click.parameters["required"], json!(["item"]));
        assert_eq!(click.parameters["properties"]["item"]["type"], "integer");
        assert!(click.parameters["properties"].get("x").is_none());
        assert!(click.parameters["properties"].get("y").is_none());
    }

    #[test]
    fn active_descriptors_separate_sync_query_from_async_errand_and_honor_policy() {
        let mut hw = HardwareMasterPolicy::default();
        hw.his_pc_control = false;
        let auth = Arc::new(PolicyAuthority::new(hw, Default::default()));
        let disp = Arc::new(ToolDispatcher::new(ToolContext::default()));
        let reg = ToolRegistry::new(disp, Arc::clone(&auth));

        let eff = auth.snapshot();
        let sync_tools = reg.active_descriptors(&eff, Some(ToolMode::SyncQuery));
        assert!(sync_tools.iter().any(|t| t.name == "calculate"));
        assert!(sync_tools.iter().any(|t| t.name == "weather"));
        assert!(!sync_tools.iter().any(|t| t.name == "pc_list_windows"));

        let ctx = wife_i18n::LocaleContext::new(wife_i18n::Lang::Zh);
        let rendered = tool_specs_from_descriptors(&ctx.her(), &sync_tools);
        assert_eq!(rendered.len(), sync_tools.len());

        let plan = parse_plan_typed(
            &json!({"action": "calculate", "args": {"expression": "10+5"}}).to_string(),
            &sync_tools,
        )
        .unwrap();
        assert_eq!(plan.calls[0].action, "calculate");
    }

    #[test]
    fn her_world_tools_use_localized_prompt_keys_with_pure_ja_descriptions() {
        let tools = builtin_tools();
        let ctx = wife_i18n::LocaleContext::new(wife_i18n::Lang::Zh);
        let ja = ctx.her();
        let en = ctx.for_lang(wife_i18n::Lang::En);
        let expected = [
            "her_world_start",
            "her_world_stop",
            "her_world_command",
            "her_world_status",
            "her_world_backup",
            "her_world_logs",
        ];
        for name in expected {
            let tool = tools
                .iter()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("missing tool {name}"));
            assert!(
                matches!(tool.description, ToolDescription::Localized(_)),
                "{name} must use ToolDescription::Localized(PromptKey::...)"
            );
            let ja_text = tool.description.render(&ja);
            let en_text = tool.description.render(&en);
            assert!(!ja_text.is_empty() && !ja_text.is_ascii(), "{name} ja={ja_text}");
            assert_eq!(
                ja_text, en_text,
                "{name} tool description must stay pinned to pure Japanese"
            );
        }
    }

    #[test]
    fn all_ten_her_box_tools_are_gated_by_her_sandbox_enabled_and_his_pc_parity_holds() {
        let tools = builtin_tools();
        let her_box_tools: Vec<&RegisteredTool> = tools
            .iter()
            .filter(|t| t.name.starts_with("her_box_"))
            .collect();
        assert_eq!(her_box_tools.len(), 10, "expected all 10 her_box_* tools");

        let eff_off = EffectivePolicy::default();
        assert!(!eff_off.preferences.her_sandbox_enabled);
        for t in &her_box_tools {
            assert!(
                !(t.policy_gate)(&eff_off),
                "{} must be blocked when her_sandbox_enabled == false",
                t.name
            );
        }

        let mut hw_on = HardwareMasterPolicy::default();
        hw_on.her_sandbox_enabled = true;
        let eff_on = EffectivePolicy::fold(2, hw_on.clone(), &Default::default());
        for t in &her_box_tools {
            assert!(
                (t.policy_gate)(&eff_on),
                "{} must be enabled when her_sandbox_enabled == true",
                t.name
            );
        }

        hw_on.her_sandbox_install = false;
        let eff_no_install = EffectivePolicy::fold(3, hw_on.clone(), &Default::default());
        for t in &her_box_tools {
            if t.name == "her_box_install" {
                assert!(!(t.policy_gate)(&eff_no_install));
            } else {
                assert!((t.policy_gate)(&eff_no_install));
            }
        }

        // Verify ToolDescriptor::requires_his_pc_control matches gate_his_pc 1:1 across every built-in tool.
        let mut hw_no_his_pc = HardwareMasterPolicy::default();
        hw_no_his_pc.her_sandbox_enabled = true;
        hw_no_his_pc.his_pc_control = false;
        let eff_no_his_pc = EffectivePolicy::fold(4, hw_no_his_pc, &Default::default());
        for t in &tools {
            let gated_by_his_pc = (t.policy_gate)(&eff_on) && !(t.policy_gate)(&eff_no_his_pc);
            assert_eq!(
                t.descriptor().requires_his_pc_control(),
                gated_by_his_pc,
                "requires_his_pc_control drift on tool '{}'",
                t.name
            );
        }
    }

    #[test]
    fn disabled_world_addon_immediately_removes_her_world_tools_from_registry() {
        use crate::outputs::tools::her_world::{HerWorld, HerWorldConfig};

        let tmp = std::env::temp_dir().join(format!(
            "wife_reg_world_addon_{}_{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let mut cfg = HerWorldConfig::new(tmp.clone(), None);
        cfg.addon_id = "mc-her-world".to_string();

        let auth = Arc::new(PolicyAuthority::default());
        let world = Arc::new(HerWorld::new(cfg, Arc::clone(&auth)));
        let mut ctx = ToolContext::default();
        ctx.her_world = Some(world);
        let disp = Arc::new(ToolDispatcher::new(ctx));
        let reg = ToolRegistry::new(disp, Arc::clone(&auth));

        let eff_enabled = auth.snapshot();
        let active_before = reg.active_descriptors(&eff_enabled, Some(ToolMode::AsyncErrand));
        assert!(active_before.iter().any(|d| d.name == "her_world_start"));
        assert!(active_before.iter().any(|d| d.name == "her_world_status"));

        let mut hw = HardwareMasterPolicy::default();
        hw.disabled_addons.push("mc-her-world".to_string());
        let eff_disabled = auth.update_hardware(hw);
        let active_after = reg.active_descriptors(&eff_disabled, Some(ToolMode::AsyncErrand));
        for name in [
            "her_world_start",
            "her_world_stop",
            "her_world_command",
            "her_world_status",
            "her_world_backup",
            "her_world_logs",
        ] {
            assert!(
                !active_after.iter().any(|d| d.name == name),
                "{name} must be removed when world addon is disabled"
            );
        }
        assert!(
            reg.execute(&ToolInvocation {
                tool_name: "her_world_status".into(),
                args: json!({}),
                turn_id: 1,
                policy: eff_disabled.preferences.clone(),
            })
            .is_err(),
            "executing her_world_status must fail closed when world addon is disabled"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
