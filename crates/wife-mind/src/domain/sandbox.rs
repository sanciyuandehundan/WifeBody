use serde_json::{json, Value};
use wife_i18n::{HerLocale, PromptKey};

pub const LOG_KEPT: usize = 500;

/// Shared key enum list for `her_pc_key` and `her_box_key` (single source of truth).
pub const SANDBOX_KEY_ENUM: &[&str] = &[
    "up", "down", "left", "right", "space", "enter", "esc", "tab", "pageup", "pagedown", "w", "a",
    "s", "d", "z", "x",
];

fn t(her: &HerLocale<'_>, key: PromptKey) -> String {
    her.text(key).into_string()
}

fn obj(required: &[&str], props: Value) -> Value {
    json!({
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": false
    })
}

pub fn calculate_tool_for_locale(her: &HerLocale<'_>) -> Value {
    json!({
        "name": "calculate",
        "reads": true,
        "per_day": 300,
        "description": t(her, PromptKey::SandboxToolsCalcDesc),
        "parameters": obj(&["expression"], json!({
            "expression": {
                "type": "string",
                "minLength": 1,
                "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS,
                "x-wire-format": "arithmetic",
                "description": t(her, PromptKey::SandboxToolsCalcExpr)
            }
        }))
    })
}

pub fn calculate_tool() -> Value {
    calculate_tool_for_locale(&wife_i18n::global().her())
}

pub fn base_tools_for_locale(her: &HerLocale<'_>) -> Vec<Value> {
    let bvid = json!({"type": "string", "x-wire-format": "video-id", "description": t(her, PromptKey::SandboxToolsBvid)});
    let plan = json!({"type": "string", "x-wire-format": "plan-id", "description": t(her, PromptKey::SandboxToolsPlanId)});
    vec![
        json!({
            "name": "note_plan", "reads": false, "per_day": 10,
            "description": t(her, PromptKey::SandboxToolsNotePlanDesc),
            "parameters": obj(&["plan"], json!({
                "plan": {"type": "string", "minLength": 1, "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS, "description": t(her, PromptKey::SandboxToolsNotePlanArg)},
                "when": {"type": "string", "minLength": 1, "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS, "description": t(her, PromptKey::SandboxToolsNotePlanWhen)}
            }))
        }),
        json!({
            "name":"note_done","reads":false,
            "description": t(her, PromptKey::SandboxToolsNoteDoneDesc),
            "parameters":obj(&[],json!({"plan":plan}))
        }),
        json!({
            "name": "bilibili_feed", "reads": true, "per_day": 10,
            "description": t(her, PromptKey::SandboxToolsBiliFeedDesc),
            "parameters": obj(&[], json!({}))
        }),
        json!({
            "name": "bilibili_search", "reads": true, "per_day": 20,
            "description": t(her, PromptKey::SandboxToolsBiliSearchDesc),
            "parameters": obj(&["keyword"], json!({
                "keyword": {"type": "string", "minLength": 1, "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS, "description": t(her, PromptKey::SandboxToolsBiliSearchKw)}
            }))
        }),
        json!({
            "name": "bilibili_watch", "reads": true, "per_day": 12,
            "description": t(her, PromptKey::SandboxToolsBiliWatchDesc),
            "parameters": obj(&["video"], json!({"video": bvid.clone()}))
        }),
        json!({
            "name": "weather", "reads": true, "per_day": 10,
            "description": t(her, PromptKey::SandboxToolsWeatherDesc),
            "parameters": obj(&["day"], json!({
                "city": {"type": "string", "minLength": 0, "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS, "description": t(her, PromptKey::SandboxToolsWeatherCity)},
                "day": {"type": "string", "enum": ["today", "tomorrow", "day_after"]}
            }))
        }),
        json!({
            "name": "look_up", "reads": true, "per_day": 20,
            "description": t(her, PromptKey::SandboxToolsLookupDesc),
            "parameters": obj(&["what"], json!({
                "what": {"type": "string", "minLength": 1, "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS, "description": t(her, PromptKey::SandboxToolsLookupWhat)}
            }))
        }),
        calculate_tool_for_locale(her),
        json!({
            "name": "tell_him", "reads": false, "per_day": 3,
            "description": t(her, PromptKey::SandboxToolsTellHimDesc),
            "parameters": obj(&["about"], json!({
                "about": {"type": "string", "minLength": 1, "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS, "description": t(her, PromptKey::SandboxToolsTellHimAbout)},
                "video": bvid.clone()
            }))
        }),
        json!({
            "name": "message_phone", "reads": false, "per_day": 6,
            "description": t(her, PromptKey::SandboxToolsMsgPhoneDesc),
            "parameters": obj(&["text"], json!({
                "text": {"type": "string", "minLength": 1, "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS, "description": t(her, PromptKey::SandboxToolsMsgPhoneText)},
                "video": bvid
            }))
        }),
    ]
}

pub fn base_tools() -> Vec<Value> {
    base_tools_for_locale(&wife_i18n::global().her())
}

pub fn her_pc_tools_for_locale(her: &HerLocale<'_>) -> Vec<Value> {
    vec![
        json!({
            "name": "her_pc_open", "reads": false, "per_day": 60,
            "description": t(her, PromptKey::SandboxToolsHerPcOpenDesc),
            "parameters": obj(&["where"], json!({"where": {"type": "string", "minLength": 1, "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS, "description": t(her, PromptKey::SandboxToolsHerPcOpenWhere)}}))
        }),
        json!({
            "name": "her_pc_click", "reads": false, "per_day": 400,
            "description": t(her, PromptKey::SandboxToolsHerPcClickDesc),
            "parameters": obj(&["item"], json!({"item": {"type": "integer", "minimum": 1, "maximum": 15}}))
        }),
        json!({
            "name": "her_pc_type", "reads": false, "per_day": 100,
            "description": t(her, PromptKey::SandboxToolsHerPcTypeDesc),
            "parameters": obj(&["text"], json!({"text": {"type": "string", "minLength": 1, "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS, "description": t(her, PromptKey::SandboxToolsHerPcTypeText)}, "enter": {"type": "boolean"}}))
        }),
        json!({
            "name": "her_pc_key", "reads": false, "per_day": 1000,
            "description": t(her, PromptKey::SandboxToolsHerPcKeyDesc),
            "parameters": obj(&["key"], json!({"key": {"type": "string", "enum": SANDBOX_KEY_ENUM}, "times": {"type": "integer", "minimum": 1, "maximum": 10}}))
        }),
    ]
}

pub fn her_pc_tools() -> Vec<Value> {
    her_pc_tools_for_locale(&wife_i18n::global().her())
}

pub fn her_box_tools_for_locale(her: &HerLocale<'_>, install: bool) -> Vec<Value> {
    let mut out = vec![
        json!({
            "name": "her_box_open", "reads": false, "per_day": 60,
            "description": t(her, PromptKey::SandboxToolsHerBoxOpenDesc),
            "parameters": obj(&["what"], json!({"what": {"type": "string", "minLength": 1, "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS, "description": t(her, PromptKey::SandboxToolsHerBoxOpenWhat)}}))
        }),
    ];
    if install {
        out.push(json!({
            "name": "her_box_install", "reads": false, "per_day": 5,
            "description": t(her, PromptKey::SandboxToolsHerBoxInstallDesc),
            "parameters": obj(&["url"], json!({"url": {"type": "string", "minLength": 1, "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS, "description": t(her, PromptKey::SandboxToolsHerBoxInstallUrl)}}))
        }));
    }
    out.push(json!({
        "name": "her_box_key", "reads": false, "per_day": 1000,
        "description": t(her, PromptKey::SandboxToolsHerBoxKeyDesc),
        "parameters": obj(&["key"], json!({"key": {"type": "string", "enum": SANDBOX_KEY_ENUM}, "times": {"type": "integer", "minimum": 1, "maximum": 10}}))
    }));
    out
}

pub fn her_box_tools(install: bool) -> Vec<Value> {
    her_box_tools_for_locale(&wife_i18n::global().her(), install)
}

pub fn show_her_window_tool_for_locale(her: &HerLocale<'_>) -> Value {
    json!({
        "name": "show_her_window", "reads": false, "per_day": 20,
        "description": t(her, PromptKey::SandboxToolsShowHerWinDesc),
        "parameters": obj(&["window_id"], json!({"window_id": {"type": "string", "enum": ["her_pc", "her_box"]}}))
    })
}

pub fn show_her_window_tool() -> Value {
    show_her_window_tool_for_locale(&wife_i18n::global().her())
}

pub fn his_pc_tools_for_locale(her: &HerLocale<'_>) -> Vec<Value> {
    vec![
        json!({
            "name": "pc_volume", "reads": false, "per_day": 30,
            "description": t(her, PromptKey::SandboxToolsPcVolDesc),
            "parameters": obj(&["action"], json!({"action": {"type": "string", "enum": ["up", "down", "mute"]}, "steps": {"type": "integer", "minimum": 1, "maximum": 10}}))
        }),
        json!({
            "name": "pc_media", "reads": false, "per_day": 40,
            "description": t(her, PromptKey::SandboxToolsPcMediaDesc),
            "parameters": obj(&["action"], json!({"action": {"type": "string", "enum": ["play_pause", "next", "previous", "stop"]}}))
        }),
        json!({
            "name": "pc_list_windows", "reads": true, "per_day": 40,
            "description": t(her, PromptKey::SandboxToolsPcListWinDesc),
            "parameters": obj(&[], json!({}))
        }),
        json!({
            "name": "pc_focus_window", "reads": false, "per_day": 30,
            "description": t(her, PromptKey::SandboxToolsPcFocusWinDesc),
            "parameters": obj(&["target"], json!({"target": {"type": "string", "minLength": 1, "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS, "description": t(her, PromptKey::SandboxToolsPcFocusTarget)}}))
        }),
        json!({
            "name": "game_key", "reads": false, "per_day": 120,
            "description": t(her, PromptKey::SandboxToolsGameKeyDesc),
            "parameters": obj(&["mode", "key"], json!({"mode": {"type": "string", "enum": ["tap", "hold"]}, "key": {"type": "string", "minLength": 1, "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS}, "duration_ms": {"type": "integer", "minimum": 10, "maximum": 2000}}))
        }),
        json!({
            "name": "game_mouse", "reads": false, "per_day": 120,
            "description": t(her, PromptKey::SandboxToolsGameMouseDesc),
            "parameters": obj(&["action"], json!({
                "action": {"type": "string", "enum": ["click", "move_rel"]},
                "button": {"type": "string", "enum": ["left", "right", "middle"]},
                "x": {"type": "integer"}, "y": {"type": "integer"},
                "dx": {"type": "integer"}, "dy": {"type": "integer"}
            }))
        }),
        json!({
            "name": "game_stop_input", "reads": false, "per_day": 60,
            "description": t(her, PromptKey::SandboxToolsGameStopDesc),
            "parameters": obj(&[], json!({}))
        }),
        json!({
            "name": "game_exit", "reads": false, "per_day": 10,
            "description": t(her, PromptKey::SandboxToolsGameExitDesc),
            "parameters": obj(&[], json!({"reason": {"type": "string", "minLength": 1, "maxLength": crate::core_types::protocol::RUNAWAY_MAX_CHARS}}))
        }),
    ]
}

pub fn his_pc_tools() -> Vec<Value> {
    his_pc_tools_for_locale(&wife_i18n::global().her())
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SandboxAbilityFlags {
    pub pc: bool,
    pub box_on: bool,
    pub install: bool,
    pub his_pc: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SandboxToolCapabilities {
    pub away: bool,
    pub phone: bool,
    pub pc: bool,
    pub own_time: bool,
    pub box_on: bool,
    pub install: bool,
    pub his_pc: bool,
}

/// Authoritative definitions for host built-in tools (single source of truth): fetch schemas built directly by the Rust host.
/// Externally copied definitions with matching names are ignored to prevent drift in `pattern` or enum constraints.
pub fn host_tool_for_locale(her: &HerLocale<'_>, name: &str) -> Option<Value> {
    base_tools_for_locale(her)
        .into_iter()
        .chain(tools_for_locale(
            her,
            SandboxToolCapabilities {
                away: false,
                phone: false,
                pc: true,
                own_time: true,
                box_on: true,
                install: true,
                his_pc: false,
            },
        ))
        .chain(his_pc_tools_for_locale(her))
        .find(|t| t.get("name").and_then(Value::as_str) == Some(name))
}

pub fn host_tool(name: &str) -> Option<Value> {
    host_tool_for_locale(&wife_i18n::global().her(), name)
}

pub fn abilities_for_locale(her: &HerLocale<'_>, flags: SandboxAbilityFlags) -> Vec<String> {
    let mut items = vec![t(her, PromptKey::SandboxToolsAbBase)];
    if flags.pc {
        items.push(t(her, PromptKey::SandboxToolsAbPc));
    }
    if flags.pc && flags.box_on {
        let extra = if flags.install {
            t(her, PromptKey::SandboxToolsAbBoxInstall)
        } else {
            String::new()
        };
        items.push(her.fmt_sandbox_tools_ab_box(&extra).into_string());
    }
    if flags.his_pc {
        items.push(t(her, PromptKey::SandboxToolsAbHisPc));
    }
    items
}

pub fn abilities(flags: SandboxAbilityFlags) -> Vec<String> {
    abilities_for_locale(&wife_i18n::global().her(), flags)
}

pub fn tools_for_locale(her: &HerLocale<'_>, caps: SandboxToolCapabilities) -> Vec<Value> {
    let mut selected: Vec<Value> = base_tools_for_locale(her)
        .into_iter()
        .filter(|t| {
            let n = t.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if caps.away && !caps.phone {
                n != "tell_him" && n != "message_phone"
            } else if caps.away {
                n != "tell_him"
            } else {
                n != "message_phone"
            }
        })
        .collect();
    if caps.pc {
        selected.extend(her_pc_tools_for_locale(her));
        selected.push(show_her_window_tool_for_locale(her));
        if caps.box_on {
            selected.extend(her_box_tools_for_locale(her, caps.install));
        }
    }
    if caps.own_time {
        selected.push(json!({"name":"interest","reads":false,
            "description": t(her, PromptKey::SandboxToolsInterestDesc),
            "parameters":obj(&["topic","share"],json!({
                "topic":{"type":"string","minLength":1,"maxLength":crate::core_types::protocol::RUNAWAY_MAX_CHARS},
                "share":{"type":"boolean"}
            }))}));
    }
    if caps.own_time && !caps.away {
        selected.push(json!({"name":"presence","reads":false,
            "description": t(her, PromptKey::SandboxToolsPresenceDesc),
            "parameters":obj(&["move"],json!({
                "move":{"type":"string","enum":["near","stay","away","inhale","exhale","rustle"]},
                "side":{"type":"string","enum":["left","right"]}
            }))}));
    }
    if caps.his_pc && !caps.own_time {
        selected.extend(his_pc_tools_for_locale(her));
    }
    selected
}

pub fn tools_for(caps: SandboxToolCapabilities) -> Vec<Value> {
    tools_for_locale(&wife_i18n::global().her(), caps)
}
