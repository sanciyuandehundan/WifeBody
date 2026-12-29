//! Tool JSON schema declaration builder for `ContinuousMind` acting turns.

use serde_json::{json, Value};
use wife_mind::preference_policy::PreferencePolicy;

use crate::outputs::tools::tool_dispatcher::ToolContext;

/// Builds the live tool schema list visible to the acting loop based on `ToolContext`,
/// `PreferencePolicy`, and registered addon tools.
pub fn build_declared_tools(
    tool_ctx: &ToolContext,
    policy: &PreferencePolicy,
    addon_tools: &[Value],
) -> Vec<Value> {
    let mut list = vec![
        json!({
            "name": "calculate",
            "description": "evaluate arithmetic expression",
            "parameters": {
                "type": "object",
                "required": ["expression"],
                "properties": { "expression": { "type": "string" } }
            }
        }),
        json!({
            "name": "weather",
            "description": "query local or city weather",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string" }, "day": { "type": "string" } }
            }
        }),
    ];
    if tool_ctx.chrome_search.is_some() {
        list.push(json!({
            "name": "look_up",
            "description": "web search lookup",
            "parameters": {
                "type": "object",
                "required": ["query"],
                "properties": { "query": { "type": "string" } }
            }
        }));
    }
    if tool_ctx.bilibili.is_some() && policy.her_life_enabled {
        list.extend([
            json!({
                "name": "bilibili_search",
                "description": "search videos on Bilibili",
                "parameters": {
                    "type": "object",
                    "required": ["query"],
                    "properties": { "query": { "type": "string" } }
                }
            }),
            json!({
                "name": "bilibili_feed",
                "description": "browse Bilibili feed",
                "parameters": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "bilibili_watch",
                "description": "inspect a Bilibili video by bvid",
                "parameters": {
                    "type": "object",
                    "required": ["bvid"],
                    "properties": { "bvid": { "type": "string" } }
                }
            }),
        ]);
    }
    if tool_ctx.her_pc.is_some() && policy.her_life_enabled && policy.her_pc_enabled {
        list.extend([
            json!({ "name": "her_pc_start", "description": "start her virtual desktop", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_pc_stop", "description": "stop her virtual desktop", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_pc_open", "description": "open url in her browser", "parameters": { "type": "object", "required": ["url"], "properties": { "url": { "type": "string" } } } }),
            json!({ "name": "her_pc_click", "description": "click in her browser", "parameters": { "type": "object", "required": ["x", "y"], "properties": { "x": { "type": "number" }, "y": { "type": "number" } } } }),
            json!({ "name": "her_pc_type", "description": "type text in her browser", "parameters": { "type": "object", "required": ["text"], "properties": { "text": { "type": "string" } } } }),
            json!({ "name": "her_pc_key", "description": "press key in her browser", "parameters": { "type": "object", "required": ["key"], "properties": { "key": { "type": "string" } } } }),
            json!({ "name": "her_pc_describe", "description": "describe her browser view", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_pc_view", "description": "view her browser page", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_pc_screenshot", "description": "capture her browser screenshot", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_pc_status", "description": "check her browser status", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "show_her_window", "description": "show her window preview", "parameters": { "type": "object", "properties": { "window_id": { "type": "string" } } } }),
        ]);
    }
    if tool_ctx.her_sandbox.is_some() && policy.her_life_enabled && policy.her_pc_enabled {
        list.extend([
            json!({ "name": "her_box_start", "description": "start her sandbox", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_box_stop", "description": "stop her sandbox", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_box_park", "description": "park her sandbox", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_box_show", "description": "show her sandbox window", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_box_describe", "description": "describe her sandbox", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_box_screenshot", "description": "screenshot her sandbox", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_box_status", "description": "check her sandbox status", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_box_open", "description": "open app in her sandbox", "parameters": { "type": "object", "properties": { "app": { "type": "string" } } } }),
            json!({ "name": "her_box_install", "description": "install package in her sandbox", "parameters": { "type": "object", "properties": { "package": { "type": "string" } } } }),
            json!({ "name": "her_box_key", "description": "send key to her sandbox", "parameters": { "type": "object", "required": ["key"], "properties": { "key": { "type": "string" } } } }),
        ]);
    }
    if tool_ctx.her_world.is_some() && policy.her_life_enabled && policy.her_pc_enabled {
        list.extend([
            json!({ "name": "her_world_start", "description": "start her world server", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_world_stop", "description": "stop her world server", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_world_command", "description": "run command in her world", "parameters": { "type": "object", "required": ["command"], "properties": { "command": { "type": "string" } } } }),
            json!({ "name": "her_world_status", "description": "check her world status", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_world_backup", "description": "backup her world", "parameters": { "type": "object", "properties": {} } }),
            json!({ "name": "her_world_logs", "description": "read her world logs", "parameters": { "type": "object", "properties": {} } }),
        ]);
    }
    if tool_ctx.pc_control.is_some() && policy.his_pc_control_allowed {
        list.extend([
            json!({
                "name": "pc_volume",
                "description": "adjust system volume",
                "parameters": {
                    "type": "object",
                    "required": ["volume_action"],
                    "properties": { "volume_action": { "type": "string" }, "steps": { "type": "integer" } }
                }
            }),
            json!({
                "name": "pc_media",
                "description": "control media playback",
                "parameters": {
                    "type": "object",
                    "required": ["media_action"],
                    "properties": { "media_action": { "type": "string" } }
                }
            }),
            json!({
                "name": "pc_list_windows",
                "description": "list open desktop windows",
                "parameters": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "pc_focus_window",
                "description": "focus desktop window by title or process",
                "parameters": {
                    "type": "object",
                    "required": ["target"],
                    "properties": { "target": { "type": "string" } }
                }
            }),
            json!({
                "name": "pc_press_key",
                "description": "press keyboard key",
                "parameters": {
                    "type": "object",
                    "required": ["key"],
                    "properties": { "key": { "type": "string" } }
                }
            }),
            json!({
                "name": "game_key",
                "description": "press or hold key in confirmed foreground game",
                "parameters": {
                    "type": "object",
                    "required": ["key"],
                    "properties": { "key": { "type": "string" }, "mode": { "type": "string" }, "duration_ms": { "type": "integer" } }
                }
            }),
            json!({
                "name": "game_mouse",
                "description": "click or move mouse in confirmed foreground game",
                "parameters": {
                    "type": "object",
                    "properties": { "action": { "type": "string" }, "button": { "type": "string" } }
                }
            }),
            json!({
                "name": "game_stop_input",
                "description": "release all held keys",
                "parameters": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "game_exit",
                "description": "close foreground game",
                "parameters": { "type": "object", "properties": { "reason": { "type": "string" } } }
            }),
        ]);
    }
    if policy.addons_acting_allowed {
        for tool in addon_tools {
            if tool
                .get("name")
                .and_then(Value::as_str)
                .is_some_and(|n| !n.is_empty())
            {
                list.push(tool.clone());
            }
        }
    }
    list
}
