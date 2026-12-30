use crate::core_types::clock::{render_timeline_line, TimelineItem};
use crate::core_types::protocol::task_object;
use crate::core_types::sanitize::sanitize_untrusted_external_text;
use crate::storage::db::{Database, NewThought};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use wife_core::character::Character;
use wife_i18n::{HerLocale, Lang, LocaleContext, PromptKey};

/// Execution mode for a registered tool in the unified 2-mode agency model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolMode {
    /// Grounded synchronously into the live reply before speaking (e.g. calculate, weather, look_up).
    SyncQuery,
    /// Executed asynchronously after reply or during autonomous `her_life` ticks (e.g. her_pc, bilibili, her_world, addons).
    AsyncErrand,
}

/// Self-owned tool description: either a localized built-in `PromptKey` or a sanitized runtime summary
/// (for dynamic `her_world_*` or third-party Addon v2 tools).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolDescription {
    Localized(PromptKey),
    Summary(String),
}

impl ToolDescription {
    pub fn render(&self, her: &HerLocale<'_>) -> String {
        match self {
            Self::Localized(key) => her.text(*key).into_string(),
            Self::Summary(text) => sanitize_untrusted_external_text(text),
        }
    }
}

/// Generic tool metadata descriptor consumed uniformly by `acting` without hardcoded match-arm outages.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolDescriptor {
    pub name: String,
    pub description: ToolDescription,
    pub parameters: Value,
    pub mode: ToolMode,
    pub mutates: bool,
}

impl ToolDescriptor {
    pub fn to_declared_json(&self, her: &HerLocale<'_>) -> Value {
        json!({
            "name": self.name,
            "reads": !self.mutates,
            "mode": self.mode,
            "description": self.description.render(her),
            "parameters": self.parameters,
        })
    }
}

pub struct ActRenderRequest<'a> {
    pub name: &'a str,
    pub address: &'a str,
    pub identity: &'a str,
    pub tools: &'a [Value],
    pub state: &'a Value,
    pub wishes: &'a [String],
    pub recent_lines: &'a [String],
    pub trigger: &'a str,
    pub rounds: &'a [Value],
    pub notes_map: Option<&'a [(String, Vec<String>)]>,
    pub state_label: &'a str,
}

pub const STEPS: usize = 6;
pub const WAITS: usize = 3;
pub const MADE_WAY: &str = "made_way";
pub const OPEN_FOR: f64 = 600.0;
pub const RECENT: usize = 6;

pub fn py_json_dumps(v: &Value) -> String {
    let mut out = String::new();
    write_py_json(&mut out, v);
    out
}

fn write_py_json(out: &mut String, v: &Value) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            out.push_str(&serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()));
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string()));
                out.push_str(": ");
                write_py_json(out, val);
            }
            out.push('}');
        }
    }
}

pub fn system_prompt(her: &HerLocale<'_>, tools_catalog: &str) -> String {
    her.fmt_aux_act(tools_catalog).into_string()
}

pub fn who_she_is(base: &str, character: &Character) -> String {
    let ctx = LocaleContext::new(Lang::Ja);
    who_she_is_with_locale(base, character, &ctx.her())
}

pub fn who_she_is_with_locale(base: &str, character: &Character, her: &HerLocale<'_>) -> String {
    who_she_is_for_profile(base, &character.profile, her)
}

pub fn who_she_is_for_profile(base: &str, profile: &Value, her: &HerLocale<'_>) -> String {
    let tags = profile
        .get("runtime_persona")
        .and_then(|v| v.get("tags"))
        .unwrap_or(&Value::Null);
    let pick = |keys: &[&str]| -> String {
        for k in keys {
            if let Some(val) = tags.get(*k) {
                let s = if let Some(arr) = val.as_array() {
                    arr.iter()
                        .take(3)
                        .filter_map(|i| i.as_str().map(str::trim).filter(|s| !s.is_empty()))
                        .collect::<Vec<_>>()
                        .join(", ")
                } else if let Some(s) = val.as_str() {
                    s.trim().to_string()
                } else {
                    String::new()
                };
                if !s.is_empty() {
                    return s;
                }
            }
        }
        "-".to_string()
    };
    let style = pick(&["style", "personality"]);
    let initiative = pick(&["initiative", "attitude"]);
    let interests = pick(&["interests", "preferences"]);
    let sensitivity = pick(&["sensitivity", "boundaries"]);
    let persona = her
        .fmt_aux_act_persona(&initiative, &interests, &sensitivity, &style)
        .into_string();
    format!("{base}\n\n{persona}")
}

/// Shared strict ASCII JSON Schema for single-step tool planning and response validation.
pub fn schema(declared: &[Value]) -> Value {
    let mut variants = Vec::new();
    for t in declared {
        let Some(name) = t["name"].as_str().filter(|s| !s.is_empty()) else {
            continue;
        };
        let mut params = t
            .get("parameters")
            .cloned()
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        params["type"] = json!("object");
        if !params["properties"].is_object() {
            params["properties"] = json!({});
        }
        params["additionalProperties"] = json!(false);
        let mut required = vec!["action"];
        if params["required"].as_array().is_some_and(|r| !r.is_empty()) {
            required.push("args");
        }
        variants.push(json!({
            "type": "object",
            "properties": {
                "action": {"const": name},
                "args": params,
                "continue": {"type": "boolean"},
                "share": {"type": "boolean"}
            },
            "required": required,
            "additionalProperties": false
        }));
    }
    variants.push(json!({
        "type": "object",
        "properties": {"action": {"const": null}},
        "required": ["action"],
        "additionalProperties": false
    }));
    json!({"type": "object", "anyOf": variants})
}

fn localized_tool_desc(her: &HerLocale<'_>, tool_name: &str, declared: &Value) -> anyhow::Result<String> {
    let key = match tool_name {
        "calculate" => Some(PromptKey::ToolCalculate),
        "look_up" => Some(PromptKey::ToolLookUp),
        "bilibili_feed" => Some(PromptKey::SandboxToolsBiliFeedDesc),
        "bilibili_search" => Some(PromptKey::SandboxToolsBiliSearchDesc),
        "bilibili_watch" => Some(PromptKey::SandboxToolsBiliWatchDesc),
        "weather" => Some(PromptKey::ToolWeather),
        "note_plan" => Some(PromptKey::ToolNote),
        "note_done" => Some(PromptKey::ToolNoteDone),
        "tell_him" => Some(PromptKey::ToolTellHim),
        "message_phone" => Some(PromptKey::ToolMessagePhone),
        "interest" => Some(PromptKey::SandboxToolsInterestDesc),
        "presence" => Some(PromptKey::SandboxToolsPresenceDesc),
        n if n.starts_with("pc_") => Some(PromptKey::ToolHisPc),
        n if n.starts_with("her_pc_") || n == "show_her_window" => Some(PromptKey::ToolHerPc),
        n if n.starts_with("her_box_") => Some(PromptKey::ToolHerSandbox),
        n if n.starts_with("game_") => Some(PromptKey::ToolGame),
        _ => None,
    };
    if let Some(k) = key {
        return Ok(her.text(k).into_string());
    }
    if let Some(summary) = declared
        .get("description")
        .and_then(Value::as_str)
        .map(sanitize_untrusted_external_text)
        .filter(|s| !s.is_empty())
    {
        return Ok(summary);
    }
    anyhow::bail!("tool '{tool_name}' has neither a registered PromptKey nor a non-empty description")
}

/// Builds strict JSON Schema directly from generic `&[ToolDescriptor]` (built-ins, `her_world_*`, and addons).
pub fn schema_for_descriptors(descriptors: &[ToolDescriptor]) -> Value {
    let declared: Vec<Value> = descriptors
        .iter()
        .map(|d| {
            json!({
                "name": d.name,
                "parameters": d.parameters,
            })
        })
        .collect();
    schema(&declared)
}

/// Projects generic `&[ToolDescriptor]` into prompt tool entries uniformly (zero hardcoded tool-name outages).
pub fn tools_from_descriptors(her: &HerLocale<'_>, descriptors: &[ToolDescriptor]) -> Vec<Value> {
    descriptors
        .iter()
        .filter(|d| !d.name.trim().is_empty())
        .map(|d| {
            let mut param_map = serde_json::Map::new();
            if let Some(props) = d
                .parameters
                .get("properties")
                .and_then(Value::as_object)
            {
                for (k, v) in props {
                    let type_str = if let Some(arr) = v.get("enum").and_then(|e| e.as_array()) {
                        let choices = arr
                            .iter()
                            .map(|x| x.as_str().map(str::to_string).unwrap_or_else(|| x.to_string()))
                            .collect::<Vec<_>>()
                            .join("|");
                        format!("enum({choices})")
                    } else {
                        v.get("type").and_then(|x| x.as_str()).unwrap_or("string").to_string()
                    };
                    param_map.insert(k.clone(), Value::String(type_str));
                }
            }
            let desc = d.description.render(her);
            json!({
                "action": d.name,
                "mutates": d.mutates,
                "mode": d.mode,
                "description": desc,
                "args": Value::Object(param_map),
            })
        })
        .collect()
}

/// Validates and parses a single-step tool plan directly against generic `&[ToolDescriptor]`.
pub fn parse_plan_for_descriptors(raw: &str, descriptors: &[ToolDescriptor]) -> Option<Value> {
    let step = task_object(raw)?;
    if !wife_infer::grammar::validate_against_schema(&step, &schema_for_descriptors(descriptors)) {
        return None;
    }
    if step["action"].is_null() {
        return Some(json!({"calls": [], "continue": false, "share": false}));
    }
    let name = step["action"].as_str()?;
    let args = step.get("args").cloned().unwrap_or_else(|| json!({}));
    Some(json!({
        "calls": [{"action": name, "args": args}],
        "continue": step["continue"] == true,
        "share": step["share"] == true
    }))
}

pub fn tools_from(declared: &[Value]) -> anyhow::Result<Vec<Value>> {
    tools_from_locale(&wife_i18n::global().her(), declared)
}

pub fn tools_from_locale(her: &HerLocale<'_>, declared: &[Value]) -> anyhow::Result<Vec<Value>> {
    declared
        .iter()
        .map(|t| {
            let name = t.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let mut param_map = serde_json::Map::new();
            if let Some(props) = t
                .get("parameters")
                .and_then(|v| v.get("properties"))
                .and_then(|v| v.as_object())
            {
                for (k, v) in props {
                    let type_str = if let Some(arr) = v.get("enum").and_then(|e| e.as_array()) {
                        let choices = arr
                            .iter()
                            .map(|x| x.as_str().map(str::to_string).unwrap_or_else(|| x.to_string()))
                            .collect::<Vec<_>>()
                            .join("|");
                        format!("enum({choices})")
                    } else {
                        v.get("type").and_then(|x| x.as_str()).unwrap_or("string").to_string()
                    };
                    param_map.insert(k.clone(), Value::String(type_str));
                }
            }
            let desc = localized_tool_desc(her, name, t)?;
            Ok(json!({
                "action": name,
                "mutates": !t.get("reads").and_then(|v| v.as_bool()).unwrap_or(false),
                "description": desc,
                "args": Value::Object(param_map),
            }))
        })
        .collect()
}

pub fn format_tool_catalog(her: &HerLocale<'_>, tools: &[Value]) -> String {
    tools
        .iter()
        .map(|t| {
            let name = t["action"].as_str().unwrap_or("");
            let desc = t["description"].as_str().unwrap_or("");
            let args = py_json_dumps(&t["args"]);
            her.fmt_tool_entry(&args, desc, name).into_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn messages(system: String, request: String) -> Vec<(String, String)> {
    vec![("system".into(), system), ("user".into(), request)]
}

/// Independent arithmetic planner running in `his_lang`.
pub fn calculator_messages(trigger: &str, second: bool) -> Vec<(String, String)> {
    calculator_messages_for_lang(Lang::Zh, trigger, second)
}

/// Calculator few-shot examples: spoken phrases from locales `calc_shot` mapped to expressions.
/// Pass 1 anchors discounts, thresholds, and clock offsets; pass 2 anchors splits, unit conversions, and tips.
fn calculator_examples(view: &wife_i18n::HerLocale<'_>, second: bool) -> [(String, &'static str); 3] {
    use PromptKey::*;
    let (keys, expressions) = if second {
        ([CalcShotCheckA, CalcShotCheckB, CalcShotCheckC], ["180/3", "5*1000", "120*(1+10%)"])
    } else {
        ([CalcShotFirstA, CalcShotFirstB, CalcShotFirstC], ["200*0.8", "350-30", "14:00+45min"])
    };
    [0, 1, 2].map(|i| (view.text(keys[i]).into_string(), expressions[i]))
}

pub fn calculator_messages_with_locale(
    locale_ctx: &wife_i18n::LocaleContext,
    his_lang: Lang,
    trigger: &str,
    second: bool,
) -> Vec<(String, String)> {
    let view = locale_ctx.for_lang(his_lang);
    let sys = if second {
        view.text(PromptKey::AuxCalculatorCheck).into_string()
    } else {
        view.fmt_aux_calculator("1").into_string()
    };
    let examples = calculator_examples(&view, second);
    let mut out = vec![("system".into(), sys)];
    for (example, expression) in examples {
        out.push(("user".into(), example));
        out.push((
            "assistant".into(),
            json!({"action": "calculate", "args": {"expression": expression}}).to_string(),
        ));
    }
    out.push(("user".into(), trigger.to_string()));
    out
}

pub fn calculator_messages_for_lang(
    his_lang: Lang,
    trigger: &str,
    second: bool,
) -> Vec<(String, String)> {
    let ctx = LocaleContext::new(his_lang);
    calculator_messages_with_locale(&ctx, his_lang, trigger, second)
}

pub fn render(req: &ActRenderRequest<'_>) -> String {
    let mut out = vec![
        format!("[self] {} ({}); {}", req.name, req.address, req.identity),
        String::new(),
        "[tools]".to_string(),
    ];
    for t in req.tools {
        let mode = if t.get("mutates").and_then(|v| v.as_bool()).unwrap_or(false) {
            "write"
        } else {
            "read"
        };
        let tname = t.get("action").and_then(|v| v.as_str()).unwrap_or("");
        let desc = t.get("description").and_then(|v| v.as_str()).unwrap_or("");
        let args = t.get("args").cloned().unwrap_or_else(|| json!({}));
        let args_str = if args.as_object().is_some_and(|o| !o.is_empty()) {
            format!("; args={}", py_json_dumps(&args))
        } else {
            String::new()
        };
        out.push(format!("- {tname} ({mode}): {desc}{args_str}"));
    }
    if !req.wishes.is_empty() {
        out.push(String::new());
        out.push("[requirements]".to_string());
        out.extend(req.wishes.iter().cloned());
    }
    if let Some(nmap) = req.notes_map {
        for (title, lines) in nmap {
            if !lines.is_empty() {
                out.push(String::new());
                out.push(format!("[{title}]"));
                out.extend(lines.iter().cloned());
            }
        }
    }
    if !req.recent_lines.is_empty() {
        out.push(String::new());
        out.push("[recent]".to_string());
        for line in req.recent_lines {
            out.push(format!("  {line}"));
        }
    }
    let state_json = if req.state.is_null() { json!({}) } else { req.state.clone() };
    out.push(String::new());
    out.push(format!("[{}] {}", req.state_label, py_json_dumps(&state_json)));
    out.push(String::new());
    out.push(format!("[task] {}", req.trigger));
    if !req.rounds.is_empty() {
        out.push(String::new());
        out.push("[rounds]".to_string());
        for (idx, r) in req.rounds.iter().enumerate() {
            let calls_arr = r
                .get("calls")
                .and_then(|v| v.as_array())
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let calls_str = if calls_arr.is_empty() {
                "none".to_string()
            } else {
                calls_arr
                    .iter()
                    .map(|c| {
                        let action = c.get("action").and_then(|v| v.as_str()).unwrap_or("");
                        let args = c.get("args").cloned().unwrap_or_else(|| json!({}));
                        format!("{action}{}", py_json_dumps(&args))
                    })
                    .collect::<Vec<_>>()
                    .join("; ")
            };
            let thought = r.get("thought").and_then(|v| v.as_str()).unwrap_or("");
            let res = r.get("results").cloned().unwrap_or_else(|| json!([]));
            out.push(format!(
                "  #{}: {} -> {} -> {}",
                idx + 1,
                thought,
                calls_str,
                py_json_dumps(&res)
            ));
        }
    }
    out.join("\n")
}

/// Builds recent timeline & note sections for tool planning directly from canonical
/// `TimelineItem`s, open threads, and memory lines (zero `TurnContext` backdoor).
pub fn moment_from_timeline(
    timeline: &[TimelineItem],
    open_threads: Vec<String>,
    memories: Vec<String>,
    since: f64,
) -> (Vec<String>, Vec<(String, Vec<String>)>) {
    let mut lines = timeline
        .iter()
        .rev()
        .filter(|item| {
            item.ts >= since
                && !item.unsure
                && !item.misheard
                && !item.disputed
                && item.kind != "held_back"
        })
        .take(64)
        .map(render_timeline_line)
        .collect::<Vec<_>>();
    lines.reverse();
    (
        lines,
        vec![
            ("open_threads".into(), open_threads),
            ("memories".into(), memories),
        ],
    )
}

/// Validates strictly against the declared tool schema and converts to the executor call list.
pub fn parse_plan(raw: &str, tools: &[Value]) -> Option<Value> {
    let step = task_object(raw)?;
    if !wife_infer::grammar::validate_against_schema(&step, &schema(tools)) {
        return None;
    }
    if step["action"].is_null() {
        return Some(json!({"calls": [], "continue": false, "share": false}));
    }
    let name = step["action"].as_str()?;
    let args = step.get("args").cloned().unwrap_or_else(|| json!({}));
    Some(json!({
        "calls": [{"action": name, "args": args}],
        "continue": step["continue"] == true,
        "share": step["share"] == true
    }))
}

pub fn kept_in(db: &Database, thought: &str) {
    let payload = json!({"inner_thought": thought});
    let _ = db.add_thought(&NewThought {
        trigger: "act",
        event_id: None,
        speak: false,
        strategy: "",
        reply: "",
        thought: &payload,
        at: None,
    });
}

#[cfg(test)]
mod plan_tests {
    use super::*;

    #[test]
    fn each_step_has_one_declared_tool_or_no_action() {
        let tools = crate::domain::sandbox::tools_for(
            crate::domain::sandbox::SandboxToolCapabilities {
                his_pc: true,
                ..Default::default()
            },
        );
        for bad in [
            json!({"calls": []}),
            json!({"tool": "calculate", "args": {"expression": "1+2"}}),
            json!({"tool": null}),
            json!({"action": "no_such_tool"}),
            json!({"action": "calculate", "args": {"expression": 1}}),
            json!({"action": "calculate"}),
            json!({"action": null, "args": {}}),
            json!({"action": "pc_volume", "args": {"action": "down", "steps": 500}}),
            json!({"action": "pc_media", "args": {"action": "next", "extra": false}}),
            json!({"action": "pc_media", "args": {"action": "anything"}}),
        ] {
            assert!(parse_plan(&bad.to_string(), &tools).is_none(), "{bad}");
        }
        let sample = json!({"action": "calculate", "args": {"expression": "1+2"}, "continue": true});
        let valid = parse_plan(&sample.to_string(), &tools).unwrap();
        assert_eq!(valid["calls"][0], json!({"action": "calculate", "args": {"expression": "1+2"}}));
        assert_eq!(valid["continue"], true);
        assert!(parse_plan(&json!({"action": null}).to_string(), &tools).unwrap()["calls"]
            .as_array()
            .unwrap()
            .is_empty());
    }

    #[test]
    fn ja_act_and_calc_prompts_have_zero_chinese_leak() {
        let ctx = LocaleContext::new(Lang::Zh);
        let ja_view = ctx.her();
        let zh_view = ctx.for_lang(Lang::Zh);
        let tools = tools_from_locale(&ja_view, &[crate::sandbox::calculate_tool()]).unwrap();
        let catalog = format_tool_catalog(&ja_view, &tools);
        let sys = system_prompt(&ja_view, &catalog);
        let zh_tools = tools_from_locale(&zh_view, &[crate::sandbox::calculate_tool()]).unwrap();
        let zh_catalog = format_tool_catalog(&zh_view, &zh_tools);
        let zh_sys = system_prompt(&zh_view, &zh_catalog);
        assert_eq!(sys, ja_view.fmt_aux_act(&catalog).into_string());
        assert_ne!(sys, zh_sys);
        assert!(sys.contains(&catalog));
        assert!(!sys.contains(&zh_catalog));
        let calc = calculator_messages_for_lang(Lang::Ja, "1+2", true);
        assert_eq!(calc[0].1, ja_view.text(PromptKey::AuxCalculatorCheck).into_string());
        assert_ne!(calc[0].1, zh_view.text(PromptKey::AuxCalculatorCheck).into_string());
        assert!(tools_from_locale(&ja_view, &[json!({"name": "unknown_tool", "reads": true})]).is_err());
    }

    #[test]
    fn calculator_few_shots_are_spoken_phrases_with_valid_expressions() {
        let now = chrono::DateTime::parse_from_rfc3339("2026-12-25T10:00:00+08:00").unwrap();
        let schema = schema(&[crate::sandbox::calculate_tool()]);
        for lang in [Lang::Zh, Lang::Ja, Lang::En] {
            for second in [false, true] {
                let msgs = calculator_messages_for_lang(lang, "trigger", second);
                assert_eq!(msgs.len(), 1 + 3 * 2 + 1);
                for pair in msgs[1..7].chunks(2) {
                    let (said, plan) = (&pair[0].1, &pair[1].1);
                    // User examples must be natural spoken phrases, not bare symbol echoes.
                    assert!(said.chars().any(|c| c.is_alphabetic() || !c.is_ascii()), "{said}");
                    let call: Value = serde_json::from_str(plan).unwrap();
                    let expr = call["args"]["expression"].as_str().unwrap();
                    assert!(crate::reckon::calculate(expr, now).is_ok(), "{expr}");
                    let mut fsm = wife_infer::grammar::JsonSchemaFsm::compile(&schema);
                    assert!(fsm.advance_bytes(plan.as_bytes()) && fsm.is_complete(), "{plan}");
                    for banned in ["560", "240", "32", "450", "300"] {
                        assert!(!said.contains(banned) && !expr.contains(banned), "{said} {expr}");
                    }
                }
            }
        }
    }

    #[test]
    fn calculator_few_shots_follow_his_lang_when_her_lang_differs() {
        let ctx = LocaleContext::new(Lang::Zh);
        let zh = ctx.for_lang(Lang::Zh);
        let ja = ctx.for_lang(Lang::Ja);
        let first = calculator_messages_with_locale(&ctx, Lang::Zh, "300*0.7", false);
        assert_eq!(first[0].1, zh.fmt_aux_calculator("1").into_string());
        assert_eq!(first[1].1, zh.text(PromptKey::CalcShotFirstA).into_string());
        assert_eq!(first[3].1, zh.text(PromptKey::CalcShotFirstB).into_string());
        assert_eq!(first[5].1, zh.text(PromptKey::CalcShotFirstC).into_string());
        assert_ne!(first[1].1, ja.text(PromptKey::CalcShotFirstA).into_string());
        let second = calculator_messages_with_locale(&ctx, Lang::Zh, "300*0.7", true);
        assert_eq!(second[0].1, zh.text(PromptKey::AuxCalculatorCheck).into_string());
        assert_eq!(second[1].1, zh.text(PromptKey::CalcShotCheckA).into_string());
        assert_eq!(second[3].1, zh.text(PromptKey::CalcShotCheckB).into_string());
        assert_eq!(second[5].1, zh.text(PromptKey::CalcShotCheckC).into_string());
        assert_ne!(second[1].1, ja.text(PromptKey::CalcShotCheckA).into_string());
    }

    #[test]
    fn schema_lists_declared_tools_before_the_null_branch() {
        let s = schema(&[crate::sandbox::calculate_tool()]);
        let variants = s["anyOf"].as_array().unwrap();
        assert_eq!(variants.len(), 2);
        assert_eq!(variants[0]["properties"]["action"]["const"], "calculate");
        assert_eq!(variants[1]["properties"]["action"].get("const"), Some(&Value::Null));
    }

    #[test]
    fn act_prompt_prefers_a_fitting_tool_in_every_language() {
        for lang in [Lang::Zh, Lang::Ja, Lang::En] {
            let ctx = LocaleContext::new(lang);
            let sys = system_prompt(&ctx.for_lang(lang), "TOOL_CATALOG");
            assert!(sys.contains("TOOL_CATALOG") && sys.contains("null") && sys.contains("args"), "{lang:?}");
        }
    }

    #[test]
    fn generic_tool_descriptors_support_her_world_and_custom_addons_without_outage() {
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        let descriptors = vec![
            ToolDescriptor {
                name: "calculate".into(),
                description: ToolDescription::Localized(PromptKey::ToolCalculate),
                parameters: json!({
                    "type": "object",
                    "properties": {"expression": {"type": "string", "minLength": 1}},
                    "required": ["expression"],
                    "additionalProperties": false
                }),
                mode: ToolMode::SyncQuery,
                mutates: false,
            },
            ToolDescriptor {
                name: "her_world_status".into(),
                description: ToolDescription::Summary("Check her_world server status".into()),
                parameters: json!({"type": "object", "properties": {}, "additionalProperties": false}),
                mode: ToolMode::AsyncErrand,
                mutates: false,
            },
            ToolDescriptor {
                name: "mc_wave".into(),
                description: ToolDescription::Summary("Wave to player in companion world".into()),
                parameters: json!({
                    "type": "object",
                    "properties": {"hand": {"type": "string", "enum": ["left", "right"]}},
                    "required": ["hand"],
                    "additionalProperties": false
                }),
                mode: ToolMode::AsyncErrand,
                mutates: true,
            },
        ];

        let rendered = tools_from_descriptors(&her, &descriptors);
        assert_eq!(rendered.len(), 3);
        let catalog = format_tool_catalog(&her, &rendered);
        assert!(catalog.contains("her_world_status"));
        assert!(catalog.contains("mc_wave"));
        assert!(catalog.contains("calculate"));

        let parsed = parse_plan_for_descriptors(
            &json!({"action": "mc_wave", "args": {"hand": "right"}, "share": true}).to_string(),
            &descriptors,
        )
        .unwrap();
        assert_eq!(parsed["calls"][0]["action"], "mc_wave");
        assert_eq!(parsed["share"], true);

        let parsed_world = parse_plan_for_descriptors(
            &json!({"action": "her_world_status"}).to_string(),
            &descriptors,
        )
        .unwrap();
        assert_eq!(parsed_world["calls"][0]["action"], "her_world_status");
    }
}
