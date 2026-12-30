//! Layer 2b (`outputs/tools/tool_dispatcher`): Standalone production tool execution dispatcher.
//!
//! Strictly Layer 2b:
//! - Executes real calls into `HerPc`, `HerSandbox`, `HerWorld`, `PcController`, `BilibiliClient`,
//!   `ChromeGoogleSearch`, `lookup`, `wife_mind::reckon`, and `AddonToolDelegate` (for addon tools).
//! - ZERO fake `ok: true` stubs: returns explicit `Err(...)` or `ToolOutcome { ok: false, .. }`
//!   whenever a backend, policy gate, argument, or addon peer is unavailable.
//! - ZERO cross-output imports: communicates with `outputs/addons` strictly via `crate::outputs::AddonToolDelegate`.

use std::future::Future;
use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
use chrono::Local;
use parking_lot::RwLock;
use serde_json::{json, Value};
use wife_mind::preference_policy::PreferencePolicy;
use wife_mind::reckon;

use crate::drivers::pc_control::PcController;
use crate::drivers::win32_window::ForegroundSnapshot;
use crate::outputs::tools::bilibili::BilibiliClient;
use crate::outputs::tools::browser_common::block_on_async_with_handle;
use crate::outputs::tools::chrome_search::ChromeGoogleSearch;
use crate::outputs::tools::her_pc::HerPc;
use crate::outputs::tools::her_sandbox::{validate_second_batch_tool_args, HerSandbox};
use crate::outputs::tools::her_world::HerWorld;
use crate::outputs::tools::lookup::{self, UserLocationStore};
use crate::outputs::{
    AddonToolDelegate, BusCapabilityHealth, OutputEvent, OutputId, OutputSink,
};

const DEFAULT_WORLD_STOP_WAIT_SECS: u64 = 15;

/// Typed invocation request passed to `ToolDispatcher::execute`.
#[derive(Debug, Clone)]
pub struct ToolInvocation {
    pub tool_name: String,
    pub args: Value,
    pub turn_id: i64,
    pub policy: PreferencePolicy,
}

/// Typed tool execution result returned to Layer 3 (`mind_loop`).
#[derive(Debug, Clone)]
pub struct ToolOutcome {
    pub tool_name: String,
    pub ok: bool,
    pub summary: String,
    pub payload: Value,
}

/// Trait boundary for pluggable/testable tool execution (zero inline `test_override` hooks).
pub trait ToolExecutorBackend: Send + Sync {
    fn execute(&self, req: &ToolInvocation) -> Result<ToolOutcome>;

    fn update_context(&self, _ctx: ToolContext) {}

    fn declared_addon_tools(&self) -> Vec<Value> {
        Vec::new()
    }
}

/// Bundle of real local tool drivers owned by `ToolDispatcher`.
#[derive(Clone, Default)]
pub struct ToolContext {
    pub pc_control: Option<Arc<PcController>>,
    pub her_pc: Option<Arc<HerPc>>,
    pub her_sandbox: Option<Arc<HerSandbox>>,
    pub her_world: Option<Arc<HerWorld>>,
    pub chrome_search: Option<Arc<ChromeGoogleSearch>>,
    pub bilibili: Option<Arc<BilibiliClient>>,
    pub show_her_pc: Option<Arc<dyn Fn(&str) -> Result<()> + Send + Sync>>,
}

/// Callback returning the currently confirmed foreground game target for game-input verification.
pub type GameTargetProvider = Arc<dyn Fn() -> Option<ForegroundSnapshot> + Send + Sync>;

/// Standalone Layer-2b tool dispatcher enforcing `PreferencePolicy` gates explicitly.
pub struct ToolDispatcher {
    ctx: RwLock<ToolContext>,
    rt_handle: Option<tokio::runtime::Handle>,
    user_location: Option<Arc<UserLocationStore>>,
    addon_delegate: Option<Arc<dyn AddonToolDelegate>>,
    game_target: Option<GameTargetProvider>,
}

impl ToolDispatcher {
    pub fn new(ctx: ToolContext) -> Self {
        Self {
            ctx: RwLock::new(ctx),
            rt_handle: tokio::runtime::Handle::try_current().ok(),
            user_location: None,
            addon_delegate: None,
            game_target: None,
        }
    }

    pub fn with_rt_handle(mut self, handle: tokio::runtime::Handle) -> Self {
        self.rt_handle = Some(handle);
        self
    }

    pub fn with_user_location(mut self, store: Arc<UserLocationStore>) -> Self {
        self.user_location = Some(store);
        self
    }

    pub fn with_addon_delegate(mut self, delegate: Arc<dyn AddonToolDelegate>) -> Self {
        self.addon_delegate = Some(delegate);
        self
    }

    pub fn with_game_target_provider(mut self, provider: GameTargetProvider) -> Self {
        self.game_target = Some(provider);
        self
    }

    pub fn context(&self) -> ToolContext {
        self.ctx.read().clone()
    }

    pub fn update_context_in_place(&self, ctx: ToolContext) {
        *self.ctx.write() = ctx;
    }

    pub fn has_addon_delegate(&self) -> bool {
        self.addon_delegate.is_some()
    }

    pub fn has_user_location(&self) -> bool {
        self.user_location.is_some()
    }

    fn run_async<F, T>(&self, fut: F) -> Result<T>
    where
        F: Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        block_on_async_with_handle(self.rt_handle.as_ref(), fut)
    }

    fn exec_calculate(&self, req: &ToolInvocation) -> Result<ToolOutcome> {
        let expr = req.args["expression"]
            .as_str()
            .or_else(|| req.args["expr"].as_str())
            .unwrap_or("")
            .trim();
        if expr.is_empty() {
            bail!("calculate missing expression");
        }
        let now = Local::now();
        let val = reckon::calculate(expr, now.into()).map_err(|e| anyhow!("{e}"))?;
        Ok(ToolOutcome {
            tool_name: req.tool_name.clone(),
            ok: true,
            summary: val.clone(),
            payload: json!({ "expression": expr, "result": val }),
        })
    }

    fn exec_weather(&self, req: &ToolInvocation) -> Result<ToolOutcome> {
        let city = req.args["city"].as_str().unwrap_or("").trim().to_string();
        let raw_day = req.args["day"].as_str().unwrap_or("today").trim();
        let day = if raw_day.is_empty() {
            "today".to_string()
        } else {
            raw_day.to_string()
        };

        let line = if lookup::is_local_city_placeholder(&city) {
            if !req.policy.location_enabled {
                bail!("weather local lookup denied by PreferencePolicy::location_enabled");
            }
            let Some(ref store) = self.user_location else {
                bail!("user location store unavailable for local weather lookup");
            };
            let store_c = Arc::clone(store);
            let day_c = day.clone();
            self.run_async(async move {
                let loc = store_c
                    .resolve_for_weather_async(true)
                    .await?
                    .ok_or_else(|| anyhow!("current user location unavailable"))?;
                let place = loc.display_place();
                lookup::fetch_weather_by_coords(loc.lat, loc.lon, &place, &day_c).await
            })??
        } else {
            let city_c = city.clone();
            let day_c = day.clone();
            self.run_async(async move { lookup::fetch_weather(&city_c, &day_c).await })??
        };

        Ok(ToolOutcome {
            tool_name: req.tool_name.clone(),
            ok: true,
            summary: line.clone(),
            payload: json!({ "city": city, "day": day, "forecast": line }),
        })
    }

    fn exec_lookup(&self, req: &ToolInvocation) -> Result<ToolOutcome> {
        let Some(search) = self.ctx.read().chrome_search.clone() else {
            bail!("chrome_search backend unavailable");
        };
        let query = req.args["what"]
            .as_str()
            .or_else(|| req.args["query"].as_str())
            .unwrap_or("")
            .trim();
        if query.is_empty() {
            bail!("web search missing query");
        }
        let limit = req.args["limit"]
            .as_u64()
            .map(|v| v.clamp(1, 20) as usize)
            .unwrap_or(5);
        let res = search.search(query, limit)?;
        let summary = res.format_for_model();
        Ok(ToolOutcome {
            tool_name: req.tool_name.clone(),
            ok: true,
            summary,
            payload: serde_json::to_value(&res).unwrap_or_else(|_| json!({})),
        })
    }

    fn exec_bilibili(&self, req: &ToolInvocation, sub: &str) -> Result<ToolOutcome> {
        let Some(bili) = self.ctx.read().bilibili.clone() else {
            bail!("bilibili client unavailable");
        };
        let bili_c = Arc::clone(&bili);
        let action = sub.to_string();
        let args = req.args.clone();
        let (summary, payload) = self.run_async(async move {
            match action.as_str() {
                "feed" => {
                    let items = bili_c.feed().await?;
                    let lines: Vec<String> = items
                        .iter()
                        .take(8)
                        .map(|it| {
                            format!(
                                "{} \"{}\" ({})",
                                it.get("bvid").and_then(Value::as_str).unwrap_or(""),
                                it.get("title").and_then(Value::as_str).unwrap_or(""),
                                it.pointer("/owner/name")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                            )
                        })
                        .collect();
                    Ok::<_, anyhow::Error>((lines.join("; "), json!({ "items": items })))
                }
                "search" => {
                    let kw = args["keyword"]
                        .as_str()
                        .or_else(|| args["query"].as_str())
                        .unwrap_or("")
                        .trim();
                    if kw.is_empty() {
                        bail!("bilibili_search missing keyword");
                    }
                    let items = bili_c.search(kw).await?;
                    let lines: Vec<String> = items
                        .iter()
                        .take(8)
                        .map(|it| {
                            format!(
                                "{} \"{}\" ({})",
                                it.get("bvid").and_then(Value::as_str).unwrap_or(""),
                                it.get("title").and_then(Value::as_str).unwrap_or(""),
                                it.get("author").and_then(Value::as_str).unwrap_or("")
                            )
                        })
                        .collect();
                    Ok((lines.join("; "), json!({ "keyword": kw, "items": items })))
                }
                "watch" => {
                    let bvid = args["video"]
                        .as_str()
                        .or_else(|| args["bvid"].as_str())
                        .unwrap_or("")
                        .trim();
                    if bvid.is_empty() {
                        bail!("bilibili_watch missing video bvid");
                    }
                    let desc = bili_c.watch(bvid).await?;
                    Ok((desc.clone(), json!({ "bvid": bvid, "summary": desc })))
                }
                other => bail!("unsupported bilibili action: {other}"),
            }
        })??;

        Ok(ToolOutcome {
            tool_name: req.tool_name.clone(),
            ok: true,
            summary,
            payload,
        })
    }

    fn exec_her_pc(&self, req: &ToolInvocation, sub: &str) -> Result<ToolOutcome> {
        let Some(her_pc) = self.ctx.read().her_pc.clone() else {
            bail!("her_pc capability unavailable");
        };
        if !req.policy.her_life_enabled || !req.policy.her_pc_enabled {
            bail!("her_pc denied by PreferencePolicy");
        }
        her_pc.set_policy(req.policy.clone());
        match sub {
            "start" => {
                her_pc.start()?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: "her_pc started".into(),
                    payload: serde_json::to_value(her_pc.status()).unwrap_or_else(|_| json!({})),
                })
            }
            "stop" => {
                her_pc.stop();
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: "her_pc stopped".into(),
                    payload: serde_json::to_value(her_pc.status()).unwrap_or_else(|_| json!({})),
                })
            }
            "open" => {
                let target = req.args["where"]
                    .as_str()
                    .or_else(|| req.args["url"].as_str())
                    .unwrap_or("")
                    .trim();
                if target.is_empty() {
                    bail!("her_pc_open missing target url/query");
                }
                let page = her_pc.open(target)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: page.clone(),
                    payload: json!({ "target": target, "page": page }),
                })
            }
            "click" => {
                let item = req.args["item"].as_u64().unwrap_or(0) as usize;
                if item == 0 {
                    bail!("her_pc_click missing 1-based item index");
                }
                let page = her_pc.click(item)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: page.clone(),
                    payload: json!({ "item": item, "page": page }),
                })
            }
            "type" | "type_text" => {
                let text = req.args["text"].as_str().unwrap_or("");
                if text.is_empty() {
                    bail!("her_pc_type missing text");
                }
                let enter = req.args["enter"].as_bool().unwrap_or(false);
                her_pc.type_text(text, enter)?;
                let summary = wife_i18n::global()
                    .her()
                    .fmt_conv_t_her_pc_typed(text)
                    .into_string();
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "text": text, "enter": enter }),
                })
            }
            "key" => {
                let key = req.args["key"].as_str().unwrap_or("").trim();
                if key.is_empty() {
                    bail!("her_pc_key missing key");
                }
                let times = req.args["times"].as_u64().unwrap_or(1).clamp(1, 50) as usize;
                her_pc.key(key, times)?;
                let summary = wife_i18n::global()
                    .her()
                    .fmt_conv_t_her_pc_key(times as u32, key)
                    .into_string();
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "key": key, "times": times }),
                })
            }
            "describe" => {
                let desc = her_pc.describe()?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: desc.clone(),
                    payload: json!({ "description": desc }),
                })
            }
            "view" => {
                let view = her_pc.view()?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: format!("{} ({})", view.title, view.url),
                    payload: serde_json::to_value(&view).unwrap_or_else(|_| json!({})),
                })
            }
            "screenshot" => {
                let b64 = her_pc.screenshot_base64()?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: format!("screenshot captured ({} bytes base64)", b64.len()),
                    payload: json!({ "png_base64": b64 }),
                })
            }
            "status" => {
                let st = her_pc.status();
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: format!("her_pc running={}", st.running),
                    payload: serde_json::to_value(&st).unwrap_or_else(|_| json!({})),
                })
            }
            other => bail!("unsupported her_pc action: {other}"),
        }
    }

    fn exec_her_sandbox(&self, req: &ToolInvocation, sub: &str) -> Result<ToolOutcome> {
        let Some(sb) = self.ctx.read().her_sandbox.clone() else {
            bail!("her_sandbox capability unavailable");
        };
        if !req.policy.her_life_enabled || !req.policy.her_pc_enabled {
            bail!("her_sandbox denied by PreferencePolicy");
        }
        sb.set_policy(req.policy.clone());
        match sub {
            "start" => {
                let id = sb.start()?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: format!("sandbox started: {id}"),
                    payload: json!({ "sandbox_id": id }),
                })
            }
            "stop" => {
                sb.stop()?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: "sandbox stopped".into(),
                    payload: json!({ "running": false }),
                })
            }
            "park" => {
                sb.park();
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: "sandbox parked".into(),
                    payload: json!({ "parked": true }),
                })
            }
            "show" => {
                let v = sb.show()?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: v.to_string(),
                    payload: v,
                })
            }
            "describe" => {
                let desc = sb.describe()?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: desc.clone(),
                    payload: json!({ "description": desc }),
                })
            }
            "screenshot" => {
                let png = sb.screenshot()?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: format!("sandbox screenshot captured ({} bytes)", png.len()),
                    payload: json!({ "byte_len": png.len() }),
                })
            }
            "status" => {
                let payload = json!({
                    "available": sb.available(),
                    "running": sb.running(),
                    "sandbox_id": sb.sandbox_id(),
                    "install_allowed": sb.install_allowed(),
                });
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: format!("sandbox running={}", sb.running()),
                    payload,
                })
            }
            "open" | "install" | "key" => {
                if sub == "install" && !req.policy.her_sandbox_install_allowed {
                    bail!("her_sandbox install denied by PreferencePolicy::her_sandbox_install_allowed");
                }
                let wait = match sub {
                    "open" => 15.0,
                    "install" => 120.0,
                    _ => 10.0,
                };
                let arg_map = req.args.as_object().cloned().unwrap_or_default();
                let v = sb.ask(sub, arg_map, wait)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: v.to_string(),
                    payload: v,
                })
            }
            "roguelike_move" | "roguelike_turn" | "roguelike_inspect" | "sandbox_show_window" => {
                let arg_map = req.args.as_object().cloned().unwrap_or_default();
                let validated = validate_second_batch_tool_args(sub, &arg_map)?;
                let v = sb.ask(
                    sub,
                    validated.as_object().cloned().unwrap_or_default(),
                    15.0,
                )?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: v.to_string(),
                    payload: v,
                })
            }
            other => bail!("unsupported her_sandbox action: {other}"),
        }
    }

    fn exec_her_world(&self, req: &ToolInvocation, sub: &str) -> Result<ToolOutcome> {
        let Some(hw) = self.ctx.read().her_world.clone() else {
            bail!("her_world capability unavailable");
        };
        if !req.policy.her_life_enabled {
            bail!("her_world denied by PreferencePolicy::her_life_enabled");
        }
        hw.set_policy(req.policy.clone());
        match sub {
            "start" => {
                let pid = hw.start()?;
                let summary = wife_i18n::global()
                    .her()
                    .fmt_conv_t_world_started(&pid.to_string())
                    .into_string();
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "pid": pid }),
                })
            }
            "stop" => {
                let wait = req.args["wait_secs"]
                    .as_u64()
                    .unwrap_or(DEFAULT_WORLD_STOP_WAIT_SECS);
                hw.stop(wait)?;
                let summary = wife_i18n::global()
                    .her()
                    .text(wife_i18n::PromptKey::ConvTWorldStopped)
                    .into_string();
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "stopped": true }),
                })
            }
            "command" => {
                let cmd = req.args["command"]
                    .as_str()
                    .or_else(|| req.args["cmd"].as_str())
                    .unwrap_or("")
                    .trim();
                if cmd.is_empty() {
                    bail!("her_world command missing command string");
                }
                let summary = if hw.status().rcon_enabled {
                    hw.rcon_command(cmd).or_else(|_| {
                        hw.command(cmd).map(|()| {
                            wife_i18n::global()
                                .her()
                                .fmt_conv_t_cmd_sent(cmd)
                                .into_string()
                        })
                    })?
                } else {
                    hw.command(cmd)?;
                    wife_i18n::global()
                        .her()
                        .fmt_conv_t_cmd_sent(cmd)
                        .into_string()
                };
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: summary.clone(),
                    payload: json!({ "command": cmd, "response": summary }),
                })
            }
            "rcon" => {
                let cmd = req.args["command"]
                    .as_str()
                    .or_else(|| req.args["cmd"].as_str())
                    .unwrap_or("")
                    .trim();
                if cmd.is_empty() {
                    bail!("her_world rcon missing command string");
                }
                let resp = hw.rcon_command(cmd)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: resp.clone(),
                    payload: json!({ "command": cmd, "response": resp }),
                })
            }
            "status" => {
                let st = hw.status();
                let summary = wife_i18n::global()
                    .her()
                    .fmt_conv_t_world_status(
                        &st.rcon_enabled.to_string(),
                        &st.ready.to_string(),
                        &st.running.to_string(),
                    )
                    .into_string();
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: serde_json::to_value(&st).unwrap_or_else(|_| json!({})),
                })
            }
            "backup" => {
                let path = hw.backup()?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: format!("world backup saved: {}", path.display()),
                    payload: json!({ "backup_path": path.display().to_string() }),
                })
            }
            "logs" => {
                let max_lines = req.args["max_lines"].as_u64().unwrap_or(40).clamp(1, 500) as usize;
                let lines = hw.tail_latest_log(max_lines)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: lines.join("\n"),
                    payload: json!({ "lines": lines }),
                })
            }
            other => bail!("unsupported her_world action: {other}"),
        }
    }

    fn verify_game_target(&self, pc: &PcController) -> Result<ForegroundSnapshot> {
        let provider = self
            .game_target
            .as_ref()
            .ok_or_else(|| anyhow!("no confirmed foreground game target provider"))?;
        let target = provider()
            .ok_or_else(|| anyhow!("foreground game target is not confirmed"))?;
        pc.verify_game(&target)?;
        Ok(target)
    }

    fn exec_pc_control(&self, req: &ToolInvocation, sub: &str) -> Result<ToolOutcome> {
        let Some(pc) = self.ctx.read().pc_control.clone() else {
            bail!("pc_control driver unavailable");
        };
        if !req.policy.his_pc_control_allowed {
            bail!("pc_control denied by user PreferencePolicy");
        }
        pc.set_policy(req.policy.clone());
        match sub {
            "press_key" | "pc_press_key" => {
                let key = req.args["key"].as_str().unwrap_or("").trim();
                if key.is_empty() {
                    bail!("press_key missing key");
                }
                let scancode = req.args["game_scancode"].as_bool().unwrap_or(false);
                pc.press_key(key, scancode)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: format!("pressed key {key}"),
                    payload: json!({ "key": key, "game_scancode": scancode }),
                })
            }
            "press_combo" => {
                let keys: Vec<&str> = req.args["keys"]
                    .as_array()
                    .map(|arr| arr.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                if keys.is_empty() {
                    bail!("press_combo missing keys array");
                }
                pc.press_combo(&keys)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: format!("pressed combo {}", keys.join("+")),
                    payload: json!({ "keys": keys }),
                })
            }
            "key_down" => {
                let key = req.args["key"].as_str().unwrap_or("").trim();
                if key.is_empty() {
                    bail!("key_down missing key");
                }
                let scancode = req.args["game_scancode"].as_bool().unwrap_or(false);
                pc.key_down(key, scancode)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: format!("key down {key}"),
                    payload: json!({ "key": key }),
                })
            }
            "key_up" => {
                let key = req.args["key"].as_str().unwrap_or("").trim();
                if key.is_empty() {
                    bail!("key_up missing key");
                }
                let scancode = req.args["game_scancode"].as_bool().unwrap_or(false);
                pc.key_up(key, scancode)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: format!("key up {key}"),
                    payload: json!({ "key": key }),
                })
            }
            "hold_key" => {
                let key = req.args["key"].as_str().unwrap_or("").trim();
                if key.is_empty() {
                    bail!("hold_key missing key");
                }
                let duration_ms = req.args["duration_ms"].as_u64().unwrap_or(200);
                let scancode = req.args["game_scancode"].as_bool().unwrap_or(false);
                let summary = pc.hold_key(key, duration_ms, scancode)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "key": key, "duration_ms": duration_ms }),
                })
            }
            "move_mouse" | "move_mouse_to" => {
                let x = req.args["x"]
                    .as_i64()
                    .ok_or_else(|| anyhow!("move_mouse missing x"))? as i32;
                let y = req.args["y"]
                    .as_i64()
                    .ok_or_else(|| anyhow!("move_mouse missing y"))? as i32;
                pc.move_mouse_to(x, y)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: format!("moved mouse to ({x}, {y})"),
                    payload: json!({ "x": x, "y": y }),
                })
            }
            "move_mouse_rel" => {
                let dx_opt = req.args["dx"].as_i64();
                let dy_opt = req.args["dy"].as_i64();
                if dx_opt.is_none() && dy_opt.is_none() {
                    bail!("move_mouse_rel missing dx/dy");
                }
                let dx = dx_opt.unwrap_or(0) as i32;
                let dy = dy_opt.unwrap_or(0) as i32;
                let summary = pc.move_mouse_rel(dx, dy)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "dx": dx, "dy": dy }),
                })
            }
            "mouse_click" => {
                let btn = req.args["button"].as_str().unwrap_or("").trim();
                if btn.is_empty() {
                    bail!("mouse_click missing button");
                }
                let x = req.args["x"].as_i64().map(|v| v as i32);
                let y = req.args["y"].as_i64().map(|v| v as i32);
                let summary = pc.mouse_click(btn, x, y)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "button": btn, "x": x, "y": y }),
                })
            }
            "mouse_down" => {
                let btn = req.args["button"].as_str().unwrap_or("").trim();
                if btn.is_empty() {
                    bail!("mouse_down missing button");
                }
                pc.mouse_down(btn)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: format!("mouse down {btn}"),
                    payload: json!({ "button": btn }),
                })
            }
            "mouse_up" => {
                let btn = req.args["button"].as_str().unwrap_or("").trim();
                if btn.is_empty() {
                    bail!("mouse_up missing button");
                }
                pc.mouse_up(btn)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: format!("mouse up {btn}"),
                    payload: json!({ "button": btn }),
                })
            }
            "mouse_scroll" => {
                let delta = req.args["delta"]
                    .as_i64()
                    .ok_or_else(|| anyhow!("mouse_scroll missing delta"))? as i32;
                let summary = pc.mouse_scroll(delta)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "delta": delta }),
                })
            }
            "volume" | "pc_volume" => {
                let act = req.args["volume_action"]
                    .as_str()
                    .or_else(|| req.args["action"].as_str().filter(|a| *a != "volume"))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| anyhow!("pc_volume missing volume_action"))?;
                let steps = req.args["steps"].as_u64().unwrap_or(1) as usize;
                let summary = pc.adjust_volume(act, steps)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "action": act, "steps": steps }),
                })
            }
            "media" | "pc_media" => {
                let act = req.args["media_action"]
                    .as_str()
                    .or_else(|| req.args["action"].as_str().filter(|a| *a != "media"))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| anyhow!("pc_media missing media_action"))?;
                let summary = pc.media_control(act)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "action": act }),
                })
            }
            "list_windows" | "pc_list_windows" => {
                let ws = pc.list_windows()?;
                let summary = ws
                    .iter()
                    .take(15)
                    .map(|w| format!("{}({})", w.title, w.process))
                    .collect::<Vec<_>>()
                    .join("; ");
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "windows": ws.iter().map(|w| json!({"hwnd": w.hwnd, "title": w.title, "process": w.process})).collect::<Vec<_>>() }),
                })
            }
            "focus_window" | "pc_focus_window" => {
                let target = req.args["target"].as_str().unwrap_or("").trim();
                if target.is_empty() {
                    bail!("focus_window missing target");
                }
                let win = pc.focus_window(target)?;
                let summary = wife_i18n::global()
                    .her()
                    .fmt_conv_t_win_focused(&win.title)
                    .into_string();
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "hwnd": win.hwnd, "title": win.title, "process": win.process }),
                })
            }
            "safe_release" | "game_stop_input" => {
                let n = pc.safe_release();
                let summary = wife_i18n::global()
                    .her()
                    .fmt_conv_t_keys_released(n as u32)
                    .into_string();
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "released": n }),
                })
            }
            "game_key" => {
                let _ = self.verify_game_target(&pc)?;
                let mode = req.args["mode"].as_str().unwrap_or("tap");
                let key = req.args["key"].as_str().unwrap_or("").trim();
                if key.is_empty() {
                    bail!("game_key missing key");
                }
                let summary = if mode == "hold" {
                    let ms = req.args["duration_ms"].as_u64().unwrap_or(200);
                    pc.hold_key(key, ms, true)?
                } else {
                    pc.press_key(key, true)?;
                    wife_i18n::global()
                        .her()
                        .fmt_conv_t_key_tapped(key)
                        .into_string()
                };
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "key": key, "mode": mode }),
                })
            }
            "game_mouse" => {
                let _ = self.verify_game_target(&pc)?;
                let act = req.args["action"]
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| anyhow!("game_mouse missing action"))?;
                let summary = match act {
                    "move_rel" => {
                        let dx_opt = req.args["dx"].as_i64();
                        let dy_opt = req.args["dy"].as_i64();
                        if dx_opt.is_none() && dy_opt.is_none() {
                            bail!("game_mouse move_rel missing dx/dy");
                        }
                        let dx = dx_opt.unwrap_or(0) as i32;
                        let dy = dy_opt.unwrap_or(0) as i32;
                        pc.move_mouse_rel(dx, dy)?
                    }
                    "scroll" => {
                        let delta = req.args["delta"]
                            .as_i64()
                            .ok_or_else(|| anyhow!("game_mouse scroll missing delta"))?
                            as i32;
                        pc.mouse_scroll(delta)?
                    }
                    "click" => {
                        let btn = req.args["button"].as_str().unwrap_or("").trim();
                        if btn.is_empty() {
                            bail!("game_mouse click missing button");
                        }
                        let x = req.args["x"].as_i64().map(|v| v as i32);
                        let y = req.args["y"].as_i64().map(|v| v as i32);
                        pc.mouse_click(btn, x, y)?
                    }
                    other => bail!("unsupported game_mouse action: {other}"),
                };
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: req.args.clone(),
                })
            }
            "game_exit" => {
                let target = self.verify_game_target(&pc)?;
                let default_reason = wife_i18n::global()
                    .her()
                    .text(wife_i18n::PromptKey::ConvTGameCloseReason)
                    .into_string();
                let reason = req.args["reason"].as_str().unwrap_or(&default_reason);
                let summary = pc.close_game(&target, reason)?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "closed": target.title }),
                })
            }
            other => bail!("unsupported pc_control action: {other}"),
        }
    }

    fn exec_show_her_window(&self, req: &ToolInvocation) -> Result<ToolOutcome> {
        if !req.policy.her_life_enabled || !req.policy.her_pc_enabled {
            bail!("show_her_window denied by PreferencePolicy");
        }
        let wid = req.args["window_id"].as_str().unwrap_or("her_pc");
        match wid {
            "her_box" => {
                let Some(sb) = self.ctx.read().her_sandbox.clone() else {
                    bail!("her_sandbox capability unavailable");
                };
                let v = sb.show()?;
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary: v.to_string(),
                    payload: v,
                })
            }
            "her_pc" => {
                let Some(show) = self.ctx.read().show_her_pc.clone() else {
                    bail!("her_pc preview window callback disconnected");
                };
                let char_id = req.args["character_id"].as_str().unwrap_or("");
                show(char_id)?;
                let summary = wife_i18n::global()
                    .her()
                    .text(wife_i18n::PromptKey::ConvTWinOpened)
                    .into_string();
                Ok(ToolOutcome {
                    tool_name: req.tool_name.clone(),
                    ok: true,
                    summary,
                    payload: json!({ "window_id": "her_pc" }),
                })
            }
            other => bail!("unknown her window target: {other}"),
        }
    }

    fn exec_addon_tool(
        &self,
        req: &ToolInvocation,
        addon_id: &str,
        tool_name: &str,
        arguments: Value,
    ) -> Result<ToolOutcome> {
        if !req.policy.addons_acting_allowed {
            bail!("addon tool denied by PreferencePolicy::addons_acting_allowed");
        }
        let Some(ref delegate) = self.addon_delegate else {
            bail!("addon tool delegate unavailable for {addon_id}/{tool_name}");
        };
        let del = Arc::clone(delegate);
        let aid = addon_id.to_string();
        let tname = tool_name.to_string();
        let what = req.args["what"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("{aid}/{tname}"));
        let res = self.run_async(async move {
            del.dispatch_addon_tool(&aid, &tname, arguments, &what).await
        })?;
        Ok(ToolOutcome {
            tool_name: req.tool_name.clone(),
            ok: res.ok,
            summary: if res.told.is_empty() {
                res.message.clone()
            } else {
                res.told.clone()
            },
            payload: serde_json::to_value(&res).unwrap_or_else(|_| json!({})),
        })
    }
}

impl ToolExecutorBackend for ToolDispatcher {
    fn update_context(&self, ctx: ToolContext) {
        self.update_context_in_place(ctx);
    }

    fn declared_addon_tools(&self) -> Vec<Value> {
        self.addon_delegate
            .as_ref()
            .map(|d| d.declared_tools())
            .unwrap_or_default()
    }

    fn execute(&self, req: &ToolInvocation) -> Result<ToolOutcome> {
        match req.tool_name.as_str() {
            "calculate" => self.exec_calculate(req),
            "weather" => self.exec_weather(req),
            "look_up" | "web_search" => self.exec_lookup(req),

            "bilibili" => {
                let sub = req.args["action"].as_str().unwrap_or("");
                self.exec_bilibili(req, sub)
            }
            "bilibili_feed" => self.exec_bilibili(req, "feed"),
            "bilibili_search" => self.exec_bilibili(req, "search"),
            "bilibili_watch" => self.exec_bilibili(req, "watch"),

            "her_pc" => {
                let sub = req.args["action"].as_str().unwrap_or("");
                self.exec_her_pc(req, sub)
            }
            "her_pc_start" => self.exec_her_pc(req, "start"),
            "her_pc_stop" => self.exec_her_pc(req, "stop"),
            "her_pc_open" => self.exec_her_pc(req, "open"),
            "her_pc_click" => self.exec_her_pc(req, "click"),
            "her_pc_type" => self.exec_her_pc(req, "type"),
            "her_pc_key" => self.exec_her_pc(req, "key"),
            "her_pc_describe" => self.exec_her_pc(req, "describe"),
            "her_pc_view" => self.exec_her_pc(req, "view"),
            "her_pc_screenshot" => self.exec_her_pc(req, "screenshot"),
            "her_pc_status" => self.exec_her_pc(req, "status"),
            "show_her_window" => self.exec_show_her_window(req),

            "her_sandbox" => {
                let sub = req.args["action"].as_str().unwrap_or("");
                self.exec_her_sandbox(req, sub)
            }
            "her_box_start" => self.exec_her_sandbox(req, "start"),
            "her_box_stop" => self.exec_her_sandbox(req, "stop"),
            "her_box_park" => self.exec_her_sandbox(req, "park"),
            "her_box_show" => self.exec_her_sandbox(req, "show"),
            "her_box_describe" => self.exec_her_sandbox(req, "describe"),
            "her_box_screenshot" => self.exec_her_sandbox(req, "screenshot"),
            "her_box_status" => self.exec_her_sandbox(req, "status"),
            "her_box_open" => self.exec_her_sandbox(req, "open"),
            "her_box_install" => self.exec_her_sandbox(req, "install"),
            "her_box_key" => self.exec_her_sandbox(req, "key"),
            "roguelike_move" | "roguelike_turn" | "roguelike_inspect" | "sandbox_show_window" => {
                self.exec_her_sandbox(req, req.tool_name.as_str())
            }

            "her_world" => {
                let sub = req.args["action"].as_str().unwrap_or("");
                self.exec_her_world(req, sub)
            }
            "her_world_start" => self.exec_her_world(req, "start"),
            "her_world_stop" => self.exec_her_world(req, "stop"),
            "her_world_command" => self.exec_her_world(req, "command"),
            "her_world_rcon" => self.exec_her_world(req, "rcon"),
            "her_world_status" => self.exec_her_world(req, "status"),
            "her_world_backup" => self.exec_her_world(req, "backup"),
            "her_world_logs" => self.exec_her_world(req, "logs"),

            "pc_control" => {
                let sub = req.args["action"].as_str().unwrap_or("");
                self.exec_pc_control(req, sub)
            }
            "pc_volume" | "pc_media" | "pc_list_windows" | "pc_focus_window" | "pc_press_key"
            | "game_key" | "game_mouse" | "game_stop_input" | "game_exit" => {
                self.exec_pc_control(req, req.tool_name.as_str())
            }

            "addon_tool" => {
                let addon_id = req.args["addon_id"].as_str().unwrap_or("").trim();
                let tool_name = req.args["tool_name"].as_str().unwrap_or("").trim();
                if addon_id.is_empty() || tool_name.is_empty() {
                    bail!("addon_tool missing addon_id or tool_name");
                }
                let arguments = req.args.get("arguments").cloned().unwrap_or_else(|| json!({}));
                self.exec_addon_tool(req, addon_id, tool_name, arguments)
            }

            other => {
                let stripped = other.strip_prefix("addon:").unwrap_or(other);
                if let Some((addon_id, tool_name)) = stripped.split_once('/') {
                    if !addon_id.is_empty() && !tool_name.is_empty() {
                        return self.exec_addon_tool(req, addon_id, tool_name, req.args.clone());
                    }
                }
                bail!("unknown tool: {other}")
            }
        }
    }
}

impl OutputSink for ToolDispatcher {
    fn id(&self) -> OutputId {
        OutputId::Tools
    }

    fn health(&self) -> BusCapabilityHealth {
        BusCapabilityHealth::Active
    }

    fn on_event(&self, event: &OutputEvent) -> Result<()> {
        if let OutputEvent::TurnAborted { turn_id, .. } = event {
            self.abort_turn(*turn_id);
        }
        Ok(())
    }

    fn abort_turn(&self, _turn_id: i64) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drivers::pc_control::{InputBackend, KeyStroke, MouseEvent, WindowInfo};
    use crate::outputs::AddonToolOutcome;
    use parking_lot::Mutex;

    struct RecordingInputBackend {
        events: Arc<Mutex<Vec<String>>>,
    }

    impl InputBackend for RecordingInputBackend {
        fn foreground(&self) -> (isize, String, String) {
            (1, "notepad.exe".into(), "Notes".into())
        }
        fn send_vk(&self, stroke: KeyStroke) -> Result<()> {
            self.events
                .lock()
                .push(format!("vk:{}:{}", stroke.vk, stroke.key_up));
            Ok(())
        }
        fn send_mouse(&self, event: MouseEvent) -> Result<()> {
            self.events.lock().push(format!("mouse:{event:?}"));
            Ok(())
        }
        fn enum_windows(&self) -> Vec<WindowInfo> {
            vec![WindowInfo {
                hwnd: 101,
                title: "Notes".into(),
                process: "notepad.exe".into(),
            }]
        }
        fn focus_window(&self, hwnd: isize) -> Result<()> {
            self.events.lock().push(format!("focus:{hwnd}"));
            Ok(())
        }
        fn close_window(&self, hwnd: isize, _expected_pid: u32) -> Result<bool> {
            self.events.lock().push(format!("close:{hwnd}"));
            Ok(true)
        }
    }

    struct MockAddonDelegate {
        fail_tool: bool,
    }

    impl AddonToolDelegate for MockAddonDelegate {
        fn dispatch_addon_tool(
            &self,
            addon_id: &str,
            tool_name: &str,
            arguments: Value,
            what: &str,
        ) -> std::pin::Pin<Box<dyn Future<Output = AddonToolOutcome> + Send + '_>> {
            let ok = !self.fail_tool;
            let msg = format!("{addon_id}/{tool_name}({arguments})");
            let what_s = what.to_string();
            Box::pin(async move {
                AddonToolOutcome {
                    ok,
                    status: if ok { "succeeded" } else { "failed" }.into(),
                    message: msg.clone(),
                    said: msg,
                    told: what_s,
                }
            })
        }

        fn has_declared_tool(&self, _addon_id: &str, _tool_name: &str) -> bool {
            true
        }
    }

    #[test]
    fn calculate_executes_real_reckon() {
        let disp = ToolDispatcher::new(ToolContext::default());
        let res = disp
            .execute(&ToolInvocation {
                tool_name: "calculate".into(),
                args: json!({ "expression": "200*0.8" }),
                turn_id: 1,
                policy: PreferencePolicy::default(),
            })
            .unwrap();
        assert!(res.ok);
        assert!(res.summary.contains("160"));
    }

    #[test]
    fn pc_control_dispatches_full_mouse_keyboard_window_actions() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut policy = PreferencePolicy::default();
        policy.his_pc_control_allowed = true;
        let pc = Arc::new(PcController::with_policy(
            Box::new(RecordingInputBackend {
                events: Arc::clone(&log),
            }),
            policy.clone(),
        ));
        let disp = ToolDispatcher::new(ToolContext {
            pc_control: Some(pc),
            ..Default::default()
        });

        let move_res = disp
            .execute(&ToolInvocation {
                tool_name: "pc_control".into(),
                args: json!({ "action": "move_mouse_to", "x": 120, "y": 240 }),
                turn_id: 1,
                policy: policy.clone(),
            })
            .unwrap();
        assert!(move_res.ok);

        let click_res = disp
            .execute(&ToolInvocation {
                tool_name: "pc_control".into(),
                args: json!({ "action": "mouse_click", "button": "left" }),
                turn_id: 2,
                policy: policy.clone(),
            })
            .unwrap();
        assert!(click_res.ok);

        let win_res = disp
            .execute(&ToolInvocation {
                tool_name: "pc_focus_window".into(),
                args: json!({ "target": "Notes" }),
                turn_id: 3,
                policy: policy.clone(),
            })
            .unwrap();
        assert!(win_res.ok);
        assert_eq!(win_res.payload["hwnd"], 101);

        let evs = log.lock();
        assert!(evs.iter().any(|e| e.contains("mouse:") && e.contains("120") && e.contains("240")));
        assert!(evs.iter().any(|e| e == "focus:101"));
    }

    #[test]
    fn no_fake_ok_stubs_for_her_pc_sandbox_world_or_unknown_actions() {
        let tmp = wife_core::TestWorkspace::new("tool_dispatcher_honest");
        let mut policy = PreferencePolicy::default();
        policy.her_life_enabled = true;
        policy.her_pc_enabled = true;
        let her_pc = Arc::new(HerPc::new(tmp.path().join("her_pc"), policy.clone()));
        let her_sandbox = Arc::new(HerSandbox::new(
            tmp.path().join("her_sandbox"),
            tmp.path().to_path_buf(),
            policy.clone(),
        ));
        let disp = ToolDispatcher::new(ToolContext {
            her_pc: Some(her_pc),
            her_sandbox: Some(her_sandbox),
            ..Default::default()
        });

        // Empty/unsupported actions MUST return Err, never fake ok: true!
        for tool in ["her_pc", "her_sandbox", "her_world", "bilibili"] {
            let res = disp.execute(&ToolInvocation {
                tool_name: tool.into(),
                args: json!({ "action": "nonexistent_action" }),
                turn_id: 1,
                policy: policy.clone(),
            });
            assert!(res.is_err(), "{tool} must fail honestly on unsupported action");
        }

        // Real status queries work honestly without faking execution.
        let pc_status = disp
            .execute(&ToolInvocation {
                tool_name: "her_pc_status".into(),
                args: json!({}),
                turn_id: 2,
                policy: policy.clone(),
            })
            .unwrap();
        assert!(pc_status.ok);
        assert_eq!(pc_status.payload["running"], false);

        let sb_status = disp
            .execute(&ToolInvocation {
                tool_name: "her_box_status".into(),
                args: json!({}),
                turn_id: 3,
                policy,
            })
            .unwrap();
        assert!(sb_status.ok);
        assert_eq!(sb_status.payload["running"], false);
    }

    #[test]
    fn addon_tool_delegation_respects_policy_and_propagates_failure() {
        let mut policy = PreferencePolicy::default();
        policy.addons_acting_allowed = true;

        let disp_ok = ToolDispatcher::new(ToolContext::default())
            .with_addon_delegate(Arc::new(MockAddonDelegate { fail_tool: false }));
        let ok_res = disp_ok
            .execute(&ToolInvocation {
                tool_name: "mc-maid/open_chest".into(),
                args: json!({ "x": 1 }),
                turn_id: 10,
                policy: policy.clone(),
            })
            .unwrap();
        assert!(ok_res.ok);
        assert_eq!(ok_res.payload["status"], "succeeded");

        let disp_fail = ToolDispatcher::new(ToolContext::default())
            .with_addon_delegate(Arc::new(MockAddonDelegate { fail_tool: true }));
        let fail_res = disp_fail
            .execute(&ToolInvocation {
                tool_name: "mc-maid/open_chest".into(),
                args: json!({}),
                turn_id: 11,
                policy: policy.clone(),
            })
            .unwrap();
        assert!(!fail_res.ok, "failed addon tool must report ok: false");

        policy.addons_acting_allowed = false;
        assert!(disp_ok
            .execute(&ToolInvocation {
                tool_name: "mc-maid/open_chest".into(),
                args: json!({}),
                turn_id: 12,
                policy,
            })
            .is_err());
    }

    #[test]
    fn empty_args_never_trigger_hazardous_pc_control_or_her_pc_defaults() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut policy = PreferencePolicy::default();
        policy.his_pc_control_allowed = true;
        policy.her_life_enabled = true;
        policy.her_pc_enabled = true;
        let pc = Arc::new(PcController::with_policy(
            Box::new(RecordingInputBackend {
                events: Arc::clone(&log),
            }),
            policy.clone(),
        ));
        let tmp = wife_core::TestWorkspace::new("tool_dispatcher_no_hazard_defaults");
        let her_pc = Arc::new(HerPc::new(tmp.path().join("her_pc"), policy.clone()));
        let disp = ToolDispatcher::new(ToolContext {
            pc_control: Some(pc),
            her_pc: Some(her_pc),
            ..Default::default()
        });

        for (tool, args) in [
            ("pc_volume", json!({})),
            ("pc_media", json!({})),
            ("pc_control", json!({ "action": "volume" })),
            ("pc_control", json!({ "action": "media" })),
            ("pc_control", json!({ "action": "move_mouse_rel" })),
            ("pc_control", json!({ "action": "mouse_click" })),
            ("pc_control", json!({ "action": "mouse_down" })),
            ("pc_control", json!({ "action": "mouse_up" })),
            ("game_mouse", json!({})),
            ("her_pc_type", json!({})),
        ] {
            let res = disp.execute(&ToolInvocation {
                tool_name: tool.into(),
                args,
                turn_id: 1,
                policy: policy.clone(),
            });
            assert!(res.is_err(), "{tool} with empty args must return Err");
        }
        assert!(
            log.lock().is_empty(),
            "empty args must emit zero OS input events, got {:?}",
            *log.lock()
        );
    }
}
