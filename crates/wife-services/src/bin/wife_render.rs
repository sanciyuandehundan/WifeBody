//! Offline host prompt renderer CLI (`wife-render`).
//!
//! Reads one JSON request per line from `stdin` (NDJSON) and writes one JSON response per line to
//! `stdout`, invoking the exact 5-layer `wife-mind::snapshot::assemble_5layer_messages` path used by
//! the live host. Supports `--locales-dir <path>` and emits `prompt_locales_hash` on every response.

use anyhow::{Context, Result};
use chrono::DateTime;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{self, BufRead, BufWriter, Write};
use wife_i18n::Lang;
use wife_mind::acting::{self, ActRenderRequest};
use wife_mind::capability::{
    BodyCapabilityGate, BodyGateFlags, CapabilityId, CapabilitySet, TurnInputPresence,
};
use wife_mind::context_epoch::{
    ContextEpochState, ContextTier, HistoryTurn, HistoryTurnInput as EpochHistoryTurnInput,
};
use wife_mind::listening;
use wife_mind::protocol::{self, SpeechContractOptions};
use wife_mind::reflection;
use wife_mind::sandbox;
use wife_mind::slots::SensorySlotStore;
use wife_mind::snapshot::{
    self, assemble_5layer_messages, format_clock_anchor, Assemble5LayerRequest, BeatMode,
    CharacterCardV6View, CurrentTurnInput,
};

fn default_at() -> String {
    "2026-12-23T13:00:00Z".to_string()
}

fn default_true() -> bool {
    true
}

fn default_stage() -> u8 {
    3
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
struct RoleInput {
    id: String,
    name: String,
    address: String,
    initial_address: Option<String>,
    intimate_address: Option<String>,
    primary_language: String,
    profile: Value,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
struct RelationshipInput {
    #[serde(default = "default_stage")]
    stage: u8,
}

impl Default for RelationshipInput {
    fn default() -> Self {
        Self {
            stage: default_stage(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct HistoryTurnInput {
    event_id: Option<i64>,
    ts: f64,
    user_msg_content: String,
    assistant_raw_json: String,
    memory_ids: Vec<i64>,
    approx_tokens: usize,
    is_topic_boundary: bool,
    is_epoch_head: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StructuredSlotInput {
    slot: wife_mind::slots::SlotId,
    value: wife_mind::slots::SlotValue,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RecalledMemV5 {
    id: i64,
    text: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
struct RenderRequest {
    her_lang: Option<String>,
    his_lang: Option<String>,
    episodic_bridge: Option<String>,
    history: Vec<HistoryTurnInput>,
    capabilities: Option<Vec<CapabilityId>>,
    structured_slots: Vec<StructuredSlotInput>,
    #[serde(default)]
    spatiotemporal_cues: Vec<wife_mind::slots::SpatiotemporalCue>,
    recalled_memories_v5: Vec<RecalledMemV5>,
    transient_events: Vec<String>,
    beat_mode: Option<BeatMode>,
    time_anchor: Option<String>,
    user_understanding_v5: Vec<String>,
    requirements_her_text: Vec<String>,
    needs_full_snapshot: Option<bool>,
    emitted_slot_revisions: Option<HashMap<wife_mind::slots::SlotId, u64>>,
    injected_memory_ids: Vec<i64>,
    context_per_slot: usize,
    role: RoleInput,
    #[serde(default = "default_at")]
    at: String,
    user_text: String,
    why: String,
    #[serde(default = "default_true")]
    sees_screen: bool,
    /// True when this turn genuinely includes his photo or screen content.
    photo_seen: bool,
    screen_seen: bool,
    visual_requested: bool,
    relationship: RelationshipInput,
    doll_carrier: bool,
    /// Explicitly declare audio-only intimate session; defaults to `capabilities` containing `audio_intimate`.
    audio_intimate_active: Option<bool>,
    intimacy_mutual: bool,
    mobile: bool,
    validate_target: Option<String>,
    aux_kind: Option<String>,
    aux_payload: Option<Value>,
}

impl Default for RenderRequest {
    fn default() -> Self {
        Self {
            her_lang: None,
            his_lang: None,
            episodic_bridge: None,
            history: Vec::new(),
            capabilities: None,
            structured_slots: Vec::new(),
            spatiotemporal_cues: Vec::new(),
            recalled_memories_v5: Vec::new(),
            transient_events: Vec::new(),
            beat_mode: None,
            time_anchor: None,
            user_understanding_v5: Vec::new(),
            requirements_her_text: Vec::new(),
            needs_full_snapshot: None,
            emitted_slot_revisions: None,
            injected_memory_ids: Vec::new(),
            context_per_slot: snapshot::ContextBudget::DEFAULT_SLOT,
            role: RoleInput::default(),
            at: default_at(),
            user_text: String::new(),
            why: String::new(),
            sees_screen: true,
            photo_seen: false,
            screen_seen: false,
            visual_requested: false,
            relationship: RelationshipInput::default(),
            doll_carrier: false,
            audio_intimate_active: None,
            intimacy_mutual: false,
            mobile: false,
            validate_target: None,
            aux_kind: None,
            aux_payload: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ValidationResult {
    valid: bool,
    error: Option<String>,
    parsed: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MessageOut {
    role: String,
    content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RenderResponse {
    task_id: String,
    messages: Vec<MessageOut>,
    role_card: String,
    effective_senses: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    body_limits: Option<protocol::BodyLimits>,
    schema: Value,
    stable_prefix: String,
    prompt_locales_hash: String,
    validation: Option<ValidationResult>,
}

fn pick_role_address(req: &RenderRequest, explicit: Option<&str>, key: &str) -> String {
    explicit
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            req.role
                .profile
                .get("runtime_persona")
                .and_then(|rp| rp.get(key))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            req.role
                .profile
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or(req.role.address.trim())
        .to_string()
}

fn validate_speech_target(raw: &str, contract: protocol::SpeechContract) -> ValidationResult {
    match contract.decode(raw) {
        Ok(_) => ValidationResult {
            valid: true,
            error: None,
            parsed: protocol::parse_unique_json_object(raw).ok(),
        },
        Err(err) => ValidationResult { valid: false, error: Some(err.0), parsed: None },
    }
}

/// Only machine-readable fields cross the boundary. Python never authors the prompt.
fn production_contract() -> Result<Value> {
    use wife_mind::brain::{production_max_tokens, sampling_as_json, SamplingParams};
    let mut doc: Value = serde_json::from_str(wife_core::embedded_assets::PROTOCOL_CONTRACT_JSON)?;
    doc["speech_character_classes"] = protocol::speech_character_classes();
    doc["generation_limits"] = json!({
        "max_tokens": wife_mind::brain::RUNAWAY_MAX_TOKENS,
        "max_chars": protocol::RUNAWAY_MAX_CHARS,
    });
    doc["beat_mode_prefill_prefix"] = json!({
        "single": BeatMode::Single.assistant_prefill(),
        "continue": BeatMode::Continue.assistant_prefill(),
        "proactive": BeatMode::Proactive.assistant_prefill(),
        "silent": BeatMode::Silent.assistant_prefill(),
        "double": BeatMode::Double.assistant_prefill(),
    });
    doc["qsa_l1_prefix_pin"] = json!({
        "default_pasta_alpha": wife_infer::DEFAULT_PASTA_ALPHA,
    });
    doc["body_enum_tables"] = json!({
        "heads_all": protocol::HEADS,
        "daily_safe_heads": protocol::DAILY_SAFE_HEADS,
        "audio_intimate_heads": protocol::AUDIO_INTIMATE_HEADS,
        "doll_safe_heads": protocol::DOLL_SAFE_HEADS,
        "lrs": protocol::LRS,
        "sectors": protocol::SECTORS,
        "hands": protocol::HANDS,
        "hand_acts": protocol::HAND_ACTS,
        "audio_hand_acts": protocol::AUDIO_HAND_ACTS,
        "orals": protocol::ORALS,
        "contacts": protocol::CONTACTS,
        "tones": protocol::SAFE_TONES,
        "tones_all": protocol::TONES,
        "safe_moods": protocol::SAFE_MOODS,
        "moods": protocol::MOODS,
        "paces": protocol::PACES,
        "pursues": protocol::PURSUES,
    });
    doc["speech_limits"] = json!({
        "fsm_text": protocol::RUNAWAY_MAX_CHARS,
        "reply": protocol::RUNAWAY_MAX_CHARS,
        "voice": protocol::RUNAWAY_MAX_CHARS,
        "voice_kana": protocol::RUNAWAY_MAX_CHARS,
        "long_reply": protocol::RUNAWAY_MAX_CHARS,
        "thought": protocol::RUNAWAY_MAX_CHARS,
        "pause_ms": protocol::PAUSE_MS,
    });
    let mut tasks = serde_json::Map::new();
    for name in ["speech", "vision", "blind", "act", "profile", "reflect", "episodic_bridge",
                 "listen", "calculator", "subtitle"] {
        let mask = wife_infer::TaskId(if name == "speech" { "speech_ja" } else { name }.to_owned());
        tasks.insert(name.to_string(), json!({
            "sampling": sampling_as_json(&SamplingParams::for_task(name)),
            "max_new_tokens": production_max_tokens(name),
            "weight": mask.default_weight(),
            "dialogue": wife_infer::w4m::TaskFamily::is_dialogue(name),
        }));
    }
    doc["tasks"] = Value::Object(tasks);
    Ok(doc)
}

struct AuxRenderCtx<'a> {
    kind: &'a str,
    req: &'a RenderRequest,
    dt: &'a DateTime<chrono::FixedOffset>,
    her_lang: Lang,
    his_lang: Lang,
    locale_ctx: &'a wife_i18n::LocaleContext,
}

fn render_aux_with_ctx(ctx: AuxRenderCtx<'_>) -> Result<RenderResponse> {
    let AuxRenderCtx {
        kind,
        req,
        dt,
        her_lang,
        his_lang,
        locale_ctx,
    } = ctx;
    let her_view = locale_ctx.for_lang(her_lang);
    let payload = req.aux_payload.as_ref().cloned().unwrap_or_else(|| json!({}));
    let init_addr = pick_role_address(req, req.role.initial_address.as_deref(), "initial_address");

    let (raw_messages, schema, aux_tools_opt): (Vec<(String, String)>, Value, Option<Vec<Value>>) =
        match kind {
            "listen" => {
                let intimate_active = payload
                    .get("intimate_active")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let prompt = if let Some(p) = payload.get("prompt").and_then(Value::as_str) {
                    p.to_string()
                } else if let Some(scene) = payload.get("scene") {
                    let reply = payload.get("reply").and_then(Value::as_str).unwrap_or("");
                    listening::render(scene, reply)
                } else {
                    listening::render(&json!({"his_utterance": req.user_text}), "")
                };
                (
                    listening::feedback_messages_with_locale(
                        locale_ctx,
                        his_lang,
                        prompt,
                        intimate_active,
                    ),
                    listening::schema(),
                    None,
                )
            }
            "act" => {
                // Always override built-in tools with the host authoritative definition; keep caller schemas only for unknown names.
                let declared: Vec<Value> = payload
                    .get("tools")
                    .and_then(Value::as_array)
                    .map(|tools| {
                        tools
                            .iter()
                            .map(|t| {
                                t.get("name")
                                    .and_then(Value::as_str)
                                    .and_then(|n| sandbox::host_tool_for_locale(&her_view, n))
                                    .unwrap_or_else(|| t.clone())
                            })
                            .collect()
                    })
                    .unwrap_or_else(|| vec![sandbox::calculate_tool_for_locale(&her_view)]);
                let tools = acting::tools_from_locale(&her_view, &declared)?;
                let catalog = acting::format_tool_catalog(&her_view, &tools);
                let sys = acting::who_she_is_for_profile(
                    &acting::system_prompt(&her_view, &catalog),
                    &req.role.profile,
                    &her_view,
                );
                let user_prompt = if let Some(prompt) = payload.get("prompt").and_then(Value::as_str) {
                    prompt.to_string()
                } else {
                    let strings = |key: &str| -> Vec<String> {
                        payload
                            .get(key)
                            .and_then(Value::as_array)
                            .map(|arr| arr.iter().filter_map(Value::as_str).map(str::to_string).collect())
                            .unwrap_or_default()
                    };
                    let trigger = payload
                        .get("request")
                        .or_else(|| payload.get("trigger"))
                        .and_then(Value::as_str)
                        .unwrap_or(req.user_text.as_str());
                    let name = payload
                        .get("role_name")
                        .and_then(Value::as_str)
                        .unwrap_or(req.role.name.as_str());
                    let address = payload
                        .get("role_address")
                        .and_then(Value::as_str)
                        .unwrap_or(init_addr.as_str());
                    let rounds: Vec<Value> = payload
                        .get("rounds")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();
                    let wishes = strings("wishes");
                    let recent_lines = strings("recent_lines");
                    acting::render(&ActRenderRequest {
                        name,
                        address,
                        identity: "companion",
                        tools: &tools,
                        state: payload.get("state").unwrap_or(&Value::Null),
                        wishes: &wishes,
                        recent_lines: &recent_lines,
                        trigger,
                        rounds: &rounds,
                        notes_map: None,
                        state_label: "state",
                    })
                };
                (
                    acting::messages(sys, user_prompt),
                    acting::schema(&declared),
                    Some(declared),
                )
            }
            "calculator" => {
                let trigger = payload
                    .get("trigger")
                    .and_then(Value::as_str)
                    .unwrap_or(req.user_text.as_str());
                let second = payload
                    .get("second")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let calc_tools = vec![sandbox::calculate_tool_for_locale(&her_view)];
                (
                    acting::calculator_messages_with_locale(locale_ctx, his_lang, trigger, second),
                    acting::schema(&calc_tools),
                    Some(calc_tools),
                )
            }
            "reflect" => {
                let sys = reflection::system_prompt(&her_view);
                let body = payload
                    .get("prompt")
                    .or_else(|| payload.get("transcript"))
                    .and_then(Value::as_str)
                    .unwrap_or(req.user_text.as_str());
                let user_prompt = if body.starts_with("[now] ") || body.contains("\n[now] ") {
                    body.to_string()
                } else {
                    let anchor = format_clock_anchor(&her_view, dt);
                    format!("[now] {anchor}\n\n{body}")
                };
                (
                    vec![("system".into(), sys), ("user".into(), user_prompt)],
                    reflection::answer_schema(),
                    None,
                )
            }
            "profile_single_pass" => {
                let sys = reflection::profile_single_pass_prompt(&her_view);
                let user_prompt = payload
                    .get("prompt")
                    .and_then(Value::as_str)
                    .unwrap_or(req.user_text.as_str())
                    .to_string();
                (
                    vec![("system".into(), sys), ("user".into(), user_prompt)],
                    reflection::profile_ops_schema(),
                    None,
                )
            }
            "episodic_bridge" => {
                let sys = her_view
                    .text(wife_i18n::PromptKey::AuxEpisodicBridge)
                    .into_string();
                let user_prompt = payload
                    .get("slice_text")
                    .or_else(|| payload.get("prompt"))
                    .and_then(Value::as_str)
                    .unwrap_or(req.user_text.as_str())
                    .to_string();
                (
                    vec![("system".into(), sys), ("user".into(), user_prompt)],
                    ContextEpochState::bridge_json_schema(),
                    None,
                )
            }
            "subtitle" => {
                let voice_text = payload
                    .get("voice_text")
                    .or_else(|| payload.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or(req.user_text.as_str());
                let role_name = payload
                    .get("role_name")
                    .and_then(Value::as_str)
                    .unwrap_or(req.role.name.as_str());
                let role_addr = payload
                    .get("role_address")
                    .and_then(Value::as_str)
                    .unwrap_or(init_addr.as_str());
                let recent_ctx: Vec<String> = payload
                    .get("recent_ctx")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                let turn_req =
                    wife_services::conversation::ConversationCoordinator::build_subtitle_request_with_locale(
                        &wife_services::conversation::SubtitleRequestInput {
                            locale_ctx,
                            her_lang,
                            his_lang,
                            role_name,
                            role_address: role_addr,
                            recent_ctx: &recent_ctx,
                            voice_text,
                            cloud_scope: None,
                        },
                    );
                (
                    turn_req.messages,
                    turn_req.schema.unwrap_or_else(|| json!({})),
                    None,
                )
            }
            other => anyhow::bail!("unsupported aux_kind: {other}"),
        };

    let validation = req.validate_target.as_deref().map(|raw| {
        let Some(val) = protocol::task_object(raw) else {
            return ValidationResult {
                valid: false,
                error: Some("invalid JSON object".into()),
                parsed: None,
            };
        };
        if !wife_infer::grammar::validate_against_schema(&val, &schema) {
            return ValidationResult {
                valid: false,
                error: Some(format!("aux_kind={kind} output failed JSON schema validation")),
                parsed: None,
            };
        }
        let semantic_ok = match kind {
            "listen" => listening::parse(raw).is_some(),
            "act" | "calculator" => aux_tools_opt
                .as_deref()
                .is_some_and(|tools| acting::parse_plan(raw, tools).is_some()),
            "episodic_bridge" => ContextEpochState::parse_bridge_response(raw).is_some(),
            "subtitle" => val["subtitle"].as_str().is_some_and(|s| !s.trim().is_empty()),
            _ => true,
        };
        if !semantic_ok {
            return ValidationResult {
                valid: false,
                error: Some(format!("aux_kind={kind} output failed strict parser check")),
                parsed: None,
            };
        }
        ValidationResult {
            valid: true,
            error: None,
            parsed: Some(val),
        }
    });

    let messages: Vec<MessageOut> = raw_messages
        .into_iter()
        .map(|(role, content)| MessageOut { role, content })
        .collect();
    let stable_prefix = messages.first().map(|m| m.content.clone()).unwrap_or_default();

    Ok(RenderResponse {
        task_id: (if kind == "profile_single_pass" { "profile" } else { kind }).to_owned(),
        messages,
        role_card: String::new(),
        effective_senses: json!({
            "pipeline": "aux",
            "aux_kind": kind,
            "her_lang": her_lang.code(),
            "his_lang": his_lang.code(),
        }),
        body_limits: None,
        schema,
        stable_prefix,
        prompt_locales_hash: locale_ctx.prompt_locales_hash(),
        validation,
    })
}

fn render_with_ctx(
    req: &RenderRequest,
    locale_ctx: &wife_i18n::LocaleContext,
) -> Result<RenderResponse> {
    let dt = DateTime::parse_from_rfc3339(&req.at)
        .with_context(|| format!("invalid RFC3339 timestamp: {}", req.at))?;
    let now = dt.timestamp() as f64 + (dt.timestamp_subsec_nanos() as f64) * 1e-9;

    let raw_her_lang = req
        .her_lang
        .as_deref()
        .or_else(|| req.role.profile.get("her_lang").and_then(Value::as_str))
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            (!req.role.primary_language.trim().is_empty()).then_some(req.role.primary_language.as_str())
        });
    let her_lang = match raw_her_lang {
        None => Lang::Ja,
        Some(raw) => {
            if Lang::try_from_alias(raw) != Some(Lang::Ja) {
                anyhow::bail!(
                    "unsupported her_lang {raw:?}: only Japanese (\"ja\") companion characters are supported"
                );
            }
            Lang::Ja
        }
    };
    let his_lang = match req.his_lang.as_deref() {
        None => Lang::Zh,
        Some(raw) => Lang::try_from_alias(raw)
            .ok_or_else(|| anyhow::anyhow!("unsupported his_lang {raw:?}"))?,
    };

    if let Some(aux_kind) = req.aux_kind.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return render_aux_with_ctx(AuxRenderCtx {
            kind: aux_kind,
            req,
            dt: &dt,
            her_lang,
            his_lang,
            locale_ctx,
        });
    }

    let her_view = locale_ctx.for_lang(her_lang);

    let mut flags = [false; 19];
    let doll_carrier = req.doll_carrier
        || req
            .capabilities
            .as_ref()
            .is_some_and(|c| c.contains(&CapabilityId::DollCarrier));
    let height_limited = req
        .capabilities
        .as_ref()
        .is_some_and(|c| c.contains(&CapabilityId::DollCarrierHeightLimited));
    let first_meeting = req.relationship.stage == 0;
    let audio_intimate_active = req.audio_intimate_active.unwrap_or_else(|| {
        req.capabilities
            .as_ref()
            .is_some_and(|c| c.contains(&CapabilityId::AudioIntimate))
    });
    let audio_intimate = !doll_carrier && audio_intimate_active && !first_meeting;
    if let Some(cap_list) = &req.capabilities {
        for &cid in cap_list {
            flags[cid as usize] = true;
        }
    } else {
        flags[CapabilityId::ScreenVision as usize] = req.sees_screen;
        flags[CapabilityId::ScreenText as usize] = req.sees_screen;
        flags[CapabilityId::AmbientAudio as usize] = true;
        flags[CapabilityId::SpatialCompanion as usize] = !doll_carrier;
        flags[CapabilityId::DollCarrier as usize] = doll_carrier;
        flags[CapabilityId::NotebookPlans as usize] = true;
    }
    flags[CapabilityId::AudioIntimate as usize] = audio_intimate;
    let gate = BodyCapabilityGate::from_flags(BodyGateFlags {
        doll_carrier,
        audio_intimate,
        doll_height_restricted: height_limited,
        first_meeting,
    });
    let caps = CapabilitySet::new(flags, gate).with_turn_inputs(TurnInputPresence {
        photo_now: req.photo_seen,
        screen_now: req.screen_seen,
    });

    let mut store = SensorySlotStore::new();
    for item in &req.structured_slots {
        store.set_if_allowed(item.slot, item.value.clone(), &caps, now);
    }

    let tier = ContextTier::from_n_ctx(req.context_per_slot);
    let mut epoch = ContextEpochState::new(tier, dt.format("%Y-%m-%d").to_string());
    if let Some(bridge) = &req.episodic_bridge {
        epoch.episodic_bridge = bridge.clone();
    }
    for h in &req.history {
        let approx = if h.approx_tokens > 0 {
            h.approx_tokens
        } else {
            snapshot::approx_token_count(&h.user_msg_content)
                + snapshot::approx_token_count(&h.assistant_raw_json)
                + 8
        };
        epoch.append_turn(HistoryTurn::new(EpochHistoryTurnInput {
            event_id: h.event_id,
            ts: if h.ts > 0.0 { h.ts } else { now },
            user_msg_content: h.user_msg_content.clone(),
            assistant_raw_json: h.assistant_raw_json.clone(),
            memory_ids: h.memory_ids.clone(),
            approx_tokens: approx,
            is_topic_boundary: h.is_topic_boundary,
            is_epoch_head: h.is_epoch_head,
        }));
    }
    if let Some(revs) = &req.emitted_slot_revisions {
        for (&slot, &rev) in revs {
            epoch.record_emitted_rev(slot, rev);
        }
    }
    epoch.mark_memories_injected(&req.injected_memory_ids);
    epoch.needs_full_snapshot = req.needs_full_snapshot.unwrap_or(epoch.turns.is_empty());

    let init_addr = pick_role_address(req, req.role.initial_address.as_deref(), "initial_address");
    let intm_addr = pick_role_address(req, req.role.intimate_address.as_deref(), "intimate_address");
    let card = CharacterCardV6View::from_profile(
        &req.role.name,
        &init_addr,
        &intm_addr,
        &req.role.profile,
    );

    let recalled: Vec<(i64, String)> = req
        .recalled_memories_v5
        .iter()
        .map(|m| (m.id, m.text.clone()))
        .collect();
    let default_anchor = format_clock_anchor(&her_view, &dt);
    let time_anchor = req.time_anchor.as_deref().or(Some(default_anchor.as_str()));

    let beat_mode = req.beat_mode.unwrap_or_else(|| {
        if req.user_text.trim().is_empty() {
            BeatMode::Proactive
        } else {
            BeatMode::Single
        }
    });
    anyhow::ensure!(beat_mode != BeatMode::Continue || req.user_text.is_empty(),
        "Continue requires an empty current user turn");
    let assembled = assemble_5layer_messages(&Assemble5LayerRequest {
        her: &her_view,
        his_lang,
        caps: &caps,
        slots: &store,
        epoch: &epoch,
        card: &card,
        user_understanding: &req.user_understanding_v5,
        requirements_her_text: &req.requirements_her_text,
        relationship_stage: req.relationship.stage,
        lived_attitudes: &[],
        self_narrative: &[],
        turn: &CurrentTurnInput {
            user_text: &req.user_text,
            recalled_memories: &recalled,
            transient_events: &req.transient_events,
            time_anchor,
            beat_mode,
            trigger_note: (!req.why.trim().is_empty()).then_some(req.why.as_str()),
            intimacy_mutual: req.intimacy_mutual,
            now,
        },
        attention_focus_slots: None,
        spatiotemporal_cues: req.spatiotemporal_cues.clone(),
    });

    let messages: Vec<MessageOut> = assembled
        .messages
        .into_iter()
        .map(|(role, content)| MessageOut { role, content })
        .collect();
    let stable_prefix = messages.first().map(|m| m.content.clone()).unwrap_or_default();

    let body_limits = protocol::BodyLimits {
        doll_carrier,
        audio_intimate,
        doll_height_restricted: height_limited,
        first_meeting,
    };
    let contract = protocol::SpeechContract::from_beat_mode(
        beat_mode,
        SpeechContractOptions {
            mobile: req.mobile,
            allow_body: true,
            body_limits,
        },
    );
    let schema = contract.fsm_schema();
    let validation = req
        .validate_target
        .as_deref()
        .map(|raw| validate_speech_target(raw, contract));

    let visual_seen = req.photo_seen || req.screen_seen || (req.visual_requested && assembled.emitted_revisions.iter()
        .any(|(slot, _)| matches!(slot, wife_mind::slots::SlotId::ScreenVision | wife_mind::slots::SlotId::CameraScene)));
    let route = wife_infer::TaskId::dialogue(her_lang.code(), wife_infer::w4m::DialogueVisual {
        requested: req.visual_requested,
        seen: visual_seen,
    });
    Ok(RenderResponse {
        // The exported protocol indexes task families independently of locale.
        task_id: route.0.strip_suffix(&format!("_{}", her_lang.code())).unwrap_or(&route.0).to_owned(),
        messages,
        role_card: assembled.system_l3,
        effective_senses: json!({
            "pipeline": "v5",
            "beat_mode": beat_mode,
            "reply_cap": protocol::RUNAWAY_MAX_CHARS,
            "doll_height_restricted": height_limited,
            "first_meeting": first_meeting,
            "body_mode": if doll_carrier { "doll_carrier" } else if audio_intimate { "audio_intimate" } else { "daily" },
            "body_limits": body_limits,
            "her_lang": her_lang.code(),
            "his_lang": his_lang.code(),
            "epoch_head": assembled.is_epoch_head,
            "approx_total_tokens": assembled.approx_total_tokens,
            "enabled_capabilities": caps.enabled_ids(),
            "closed_channels": caps.closed_channels(),
            "emitted_slot_revisions": assembled.emitted_revisions,
            "emitted_memory_ids": assembled.emitted_memory_ids,
        }),
        body_limits: Some(body_limits),
        schema,
        stable_prefix,
        prompt_locales_hash: locale_ctx.prompt_locales_hash(),
        validation,
    })
}

fn main() -> Result<()> {
    let locale_ctx = wife_i18n::LocaleContext::default();
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).is_some_and(|v| v == "contract") {
        println!("{}", production_contract()?);
        return Ok(());
    }
    let validate = args.get(1).is_some_and(|v| v == "validate");
    let mut i = if validate { 2 } else { 1 };
    while i < args.len() {
        if args[i] == "--locales-dir" && i + 1 < args.len() {
            let dir = std::path::Path::new(&args[i + 1]);
            locale_ctx
                .reload_from_dir(dir)
                .with_context(|| format!("failed loading locales from {}", dir.display()))?;
            i += 2;
            continue;
        }
        anyhow::bail!("unexpected argument: {}", args[i]);
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for (line_no, line_res) in stdin.lock().lines().enumerate() {
        let line = line_res.with_context(|| format!("failed reading stdin line {}", line_no + 1))?;
        let trimmed = line.trim().trim_start_matches(wife_core::text::BOM);
        if trimmed.is_empty() {
            continue;
        }
        let req: RenderRequest = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSON on line {}", line_no + 1))?;
        let resp = render_with_ctx(&req, &locale_ctx)?;
        if validate {
            let validation = resp.validation.context("validate requires validate_target")?;
            serde_json::to_writer(&mut out, &json!({
                "valid": validation.valid,
                "error": validation.error,
                "task_id": resp.task_id,
                "prompt_locales_hash": resp.prompt_locales_hash,
                "messages": resp.messages,
                "schema": resp.schema,
            }))?;
        } else {
            serde_json::to_writer(&mut out, &resp)?;
        }
        out.write_all(b"\n")?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fx_val() -> &'static Value {
        static DATA: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
        DATA.get_or_init(|| {
            serde_json::from_str(include_str!("../../tests/fixtures/wife_render_cjk.json"))
                .expect("valid wife_render_cjk.json")
        })
    }

    fn fx(key: &str) -> &'static str {
        fx_val()
            .get(key)
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("missing fixture key: {key}"))
    }

    fn fx_json(key: &str) -> &'static Value {
        fx_val()
            .get(key)
            .unwrap_or_else(|| panic!("missing fixture json key: {key}"))
    }

    fn fx_strs(key: &str) -> Vec<&'static str> {
        fx_json(key)
            .as_array()
            .unwrap_or_else(|| panic!("fixture key not array: {key}"))
            .iter()
            .map(|v| v.as_str().expect("array item must be string"))
            .collect()
    }

    fn default_render_state_anchor(her_view: &wife_i18n::HerLocale<'_>) -> String {
        let mut flags = [false; 19];
        flags[CapabilityId::ScreenVision as usize] = true;
        flags[CapabilityId::ScreenText as usize] = true;
        flags[CapabilityId::AmbientAudio as usize] = true;
        flags[CapabilityId::SpatialCompanion as usize] = true;
        flags[CapabilityId::NotebookPlans as usize] = true;
        CapabilitySet::new(flags, BodyCapabilityGate::from_flags(BodyGateFlags::default()))
            .render_state_anchor(her_view)
            .into_string()
    }

    #[test]
    fn kv_prefix_is_byte_identical_across_turns() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();
        let req1: RenderRequest = serde_json::from_value(fx_json("kv_req1").clone())?;
        let resp1 = render_with_ctx(&req1, &ctx)?;
        assert_eq!(resp1.messages.len(), 2);
        assert_eq!(resp1.prompt_locales_hash, wife_i18n::PROMPT_LOCALES_BLAKE3);
        let assistant1 = fx("kv_assistant1");

        let mut req2_val = fx_json("kv_req2").clone();
        req2_val["history"][0]["user_msg_content"] = json!(resp1.messages[1].content);
        req2_val["history"][0]["assistant_raw_json"] = json!(assistant1);
        let req2: RenderRequest = serde_json::from_value(req2_val)?;
        let resp2 = render_with_ctx(&req2, &ctx)?;
        assert_eq!(resp2.messages.len(), 4);
        assert_eq!(resp1.messages[0].content, resp2.messages[0].content);
        assert_eq!(resp1.messages[1].content, resp2.messages[1].content);
        assert_eq!(resp2.messages[2].content, assistant1);
        assert!(!resp2.messages[3].content.contains(fx("kv_not_in_turn2")));
        assert!(resp2.messages[3].content.contains(fx("kv_in_turn2")));
        Ok(())
    }

    #[test]
    fn her_lang_ja_has_zero_chinese_prompt_leak() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();
        let req: RenderRequest = serde_json::from_value(fx_json("ja_req").clone())?;
        let resp = render_with_ctx(&req, &ctx)?;
        assert_eq!(resp.messages[0].role, "system");
        assert!(resp.messages[1].content.contains("XYZ_HIS_RAW_INPUT"));
        let joined = format!("{}\n{}", resp.messages[0].content, resp.messages[1].content);
        for zh_leak in fx_strs("ja_zh_leaks") {
            assert!(
                !joined.contains(zh_leak),
                "Chinese prompt leak {zh_leak:?} found in ja render:\n{joined}"
            );
        }
        Ok(())
    }

    #[test]
    fn stop_validation_and_redlines_and_screen_text_bugfix() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();

        // sees_screen=false with capabilities=None must disable ScreenText too
        let no_screen: RenderRequest = serde_json::from_value(fx_json("no_screen_req").clone())?;
        let ns_resp = render_with_ctx(&no_screen, &ctx)?;
        let caps_val = ns_resp.effective_senses["enabled_capabilities"].as_array().unwrap();
        assert!(!caps_val.iter().any(|v| v == "screen_vision"));
        assert!(!caps_val.iter().any(|v| v == "screen_text"));

        // address fallback reads runtime_persona.{initial_address,intimate_address}
        let addr_req: RenderRequest = serde_json::from_value(fx_json("addr_req").clone())?;
        let addr_resp = render_with_ctx(&addr_req, &ctx)?;
        assert!(addr_resp.role_card.contains(fx("addr_expected")));

        Ok(())
    }

    #[test]
    fn aux_kind_renders_all_seven_entries_with_valid_schema_and_hash() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();
        for item in fx_json("aux_cases").as_array().expect("aux_cases array") {
            let kind = item["kind"].as_str().unwrap();
            let payload = item["payload"].clone();
            let valid_target = item["valid_target"].as_str().unwrap();
            let req: RenderRequest = serde_json::from_value(json!({
                "her_lang": "ja",
                "his_lang": "zh",
                "aux_kind": kind,
                "aux_payload": payload,
                "validate_target": valid_target
            }))?;
            let resp = render_with_ctx(&req, &ctx)?;
            assert!(!resp.messages.is_empty(), "empty messages for {kind}");
            assert!(resp.schema.is_object(), "schema not object for {kind}");
            assert_eq!(resp.prompt_locales_hash, wife_i18n::PROMPT_LOCALES_BLAKE3);
            let v = resp.validation.unwrap();
            assert!(v.valid, "validation failed for {kind}: {:?}", v.error);
        }
        Ok(())
    }

    #[test]
    fn bundled_character_cards_load_cleanly_without_zh_leak_in_ja_cards() -> Result<()> {
        let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let ctx = wife_i18n::LocaleContext::default();
        let zh_only_markers = fx_strs("zh_only_markers");

        for item in fx_json("bundled_cards").as_array().expect("bundled_cards") {
            let rel_path = item["path"].as_str().unwrap();
            let expected_lang = item["lang"].as_str().unwrap();
            let path = repo_root.join(rel_path);
            let raw = std::fs::read_to_string(&path)?;
            let profile: Value = serde_json::from_str(raw.trim_start_matches(wife_core::text::BOM))?;
            assert_eq!(profile["her_lang"].as_str(), Some(expected_lang), "{rel_path}");
            let name = profile["runtime_persona"]["character_name"]
                .as_str()
                .unwrap_or("Hana");
            let req: RenderRequest = serde_json::from_value(json!({
                "her_lang": expected_lang,
                "his_lang": "zh",
                "role": { "name": name, "profile": profile },
                "user_text": if expected_lang == "ja" { fx("user_ja_home") } else { fx("user_zh_home") }
            }))?;
            let resp = render_with_ctx(&req, &ctx)?;
            assert!(!resp.role_card.is_empty(), "{rel_path}");
            if expected_lang == "ja" {
                for &marker in &zh_only_markers {
                    assert!(
                        !resp.role_card.contains(marker),
                        "Simplified Chinese leak {marker:?} found in {rel_path} role_card:\n{}",
                        resp.role_card
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn t4c_l1_contract_switches_by_beat_mode_and_renames_body_follow_to_pursue() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();

        // 1. BeatMode::Single (her_lang=ja ONLY): no follow_beat, raw JSON declaration, and pursue instead of legacy follow.
        for item in fx_json("t4c_single_cases").as_array().expect("t4c_single_cases") {
            let lang = item["lang"].as_str().unwrap();
            if lang != "ja" {
                let bad_req: RenderRequest = serde_json::from_value(json!({
                    "her_lang": lang,
                    "his_lang": "zh",
                    "beat_mode": "single",
                    "user_text": item["user_text"].as_str().unwrap(),
                }))?;
                assert!(
                    render_with_ctx(&bad_req, &ctx).is_err(),
                    "retired non-Japanese her_lang {lang:?} must be rejected"
                );
                continue;
            }
            let user_text = item["user_text"].as_str().unwrap();
            let raw_ok_marker = item["raw_ok_marker"].as_str().unwrap();
            let body_head_marker = item["body_head_marker"].as_str().unwrap();
            let req: RenderRequest = serde_json::from_value(json!({
                "her_lang": "ja",
                "his_lang": "zh",
                "beat_mode": "single",
                "user_text": user_text,
            }))?;
            let resp = render_with_ctx(&req, &ctx)?;
            // Static mode-agnostic JSON envelope rule lives in L1 (byte-stable across BeatModes);
            // per-mode top-level key order lives exclusively in L5 `[beat]`.
            let sys = &resp.messages[0].content;
            let l5 = &resp.messages.last().expect("rendered messages").content;
            let her_view = ctx.her();
            assert!(!sys.contains("follow_beat"), "ja Single system leaked follow_beat:\n{sys}");
            assert!(!sys.contains("\nfollow "), "ja Single system leaked old body.follow:\n{sys}");
            assert!(!sys.contains("interpretation"), "ja Single system leaked interpretation:\n{sys}");
            assert!(sys.contains("JSON"), "ja Single missing JSON declaration:\n{sys}");
            assert!(sys.contains(her_view.text(wife_i18n::PromptKey::BodyHeaderLabel).as_str()), "ja Single missing body heading:\n{sys}");
            assert!(sys.contains("pursue"), "ja Single missing pursue:\n{sys}");
            let beat_hdr = format!("[{}]", her_view.text(wife_i18n::PromptKey::SectionBeat).as_str());
            let beat_pos = l5.find(&beat_hdr).expect("beat section in L5");
            let beat_schema = &l5[beat_pos..];
            let schema_open = beat_schema.find("{\"").expect("JSON schema in L5 beat");
            let mut depth = 0usize;
            let mut schema_close = None;
            for (offset, ch) in beat_schema[schema_open..].char_indices() {
                match ch {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            schema_close = Some(schema_open + offset + 1);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let default_template =
                &beat_schema[schema_open..schema_close.expect("balanced closing brace in L5 beat schema")];
            let p_t = default_template
                .find("inner_thought")
                .expect("inner_thought in L5 beat schema");
            let p_b = default_template
                .find("\"body\"")
                .expect("body-first in L5 beat schema");
            let p_s = default_template
                .find("\"voice\"")
                .expect("voice in L5 beat schema");
            assert!(
                p_t < p_b && p_b < p_s,
                "ja Single L5 body-first order mismatch:\n{l5}"
            );
            assert!(
                !default_template.contains("voice_kana"),
                "ja Single default L5 JSON template must omit voice_kana:\n{default_template}"
            );
            assert_eq!(
                resp.schema["x-key-order"],
                json!(["inner_thought", "body", "voice", "voice_kana"])
            );
            let expected_anchor = default_render_state_anchor(&her_view);
            assert!(
                !expected_anchor.is_empty() && !expected_anchor.bytes().any(|b| b.is_ascii()),
                "state anchor must be non-empty and zero-ASCII: {expected_anchor:?}"
            );
            assert!(
                l5.ends_with(&expected_anchor),
                "ja Single L5 missing zero-ASCII physical state anchor {expected_anchor:?}:\n{l5}"
            );
            assert!(sys.contains(her_view.text(wife_i18n::PromptKey::CoreIdentity).as_str()), "ja identity mismatch:\n{sys}");
            assert!(resp.schema["properties"].get("voice_kana").is_some());
            assert_eq!(resp.schema["properties"]["voice_kana"]["x-no-ascii-alpha"], json!(true));
            let _ = (raw_ok_marker, body_head_marker);
            assert!(resp.schema["properties"].get("follow_beat").is_none());
            assert!(resp.schema["properties"]["body"]["properties"].get("pursue").is_some());
            assert!(resp.schema["properties"]["body"]["properties"].get("mood").is_some());
            assert!(resp.schema["properties"]["body"]["properties"].get("pace").is_some());
            assert!(resp.schema["properties"]["body"]["properties"].get("whisper_tail").is_some());
            assert!(resp.schema["properties"]["body"]["properties"].get("follow").is_none());
        }

        // 2. BeatMode::Double (ja only; retired non-ja rejected): voice -> follow_beat (with pause_ms) -> body -> inner_thought.
        for item in fx_json("t4c_double_cases").as_array().expect("t4c_double_cases") {
            let lang = item["lang"].as_str().unwrap();
            let speech_key = item["speech_key"].as_str().unwrap();
            let valid_double = item["valid_double"].as_str().unwrap();
            let req: RenderRequest = serde_json::from_value(json!({
                "her_lang": lang,
                "his_lang": "zh",
                "beat_mode": "double",
                "user_text": fx("t4c_user_come"),
                "validate_target": valid_double,
            }))?;
            if lang != "ja" {
                assert!(render_with_ctx(&req, &ctx).is_err());
                continue;
            }
            let resp = render_with_ctx(&req, &ctx)?;
            // BeatMode::Double contract lives in L5 to keep L1 byte-stable across BeatModes.
            let l5 = &resp.messages.last().expect("rendered messages").content;
            let quoted_speech = format!("\"{speech_key}\"");
            let pos_speech = l5.find(&quoted_speech).expect("speech key in double L5");
            let pos_fb = l5.find("\"follow_beat\"").expect("follow_beat in double L5");
            let pos_pause = l5.find("\"pause_ms\"").expect("pause_ms in double L5");
            let pos_thought = l5.rfind("\"inner_thought\"").expect("inner_thought in double L5");
            assert!(
                pos_speech < pos_fb && pos_fb < pos_pause && pos_pause < pos_thought,
                "{lang} Double key order mismatch: speech={pos_speech} fb={pos_fb} pause={pos_pause} thought={pos_thought}\n{l5}"
            );
            assert_eq!(
                resp.schema["x-key-order"],
                json!(["voice", "voice_kana", "follow_beat", "body", "inner_thought"])
            );
            assert!(resp.schema["properties"].get("follow_beat").is_some());
            let v = resp.validation.unwrap();
            assert!(v.valid, "{lang} double JSON failed validation: {:?}", v.error);
        }

        // 3. body: {"pursue": "stay"} passes; legacy body: {"follow": "stay"} is rejected.
        let pursue_ok: RenderRequest = serde_json::from_value(fx_json("t4c_pursue_ok").clone())?;
        let v_ok = render_with_ctx(&pursue_ok, &ctx)?.validation.unwrap();
        assert!(v_ok.valid, "body.pursue=stay must pass: {:?}", v_ok.error);

        let follow_bad: RenderRequest = serde_json::from_value(fx_json("t4c_follow_bad").clone())?;
        let v_bad = render_with_ctx(&follow_bad, &ctx)?.validation.unwrap();
        assert!(!v_bad.valid, "legacy body.follow=stay must be rejected");
        assert!(
            v_bad.error.unwrap_or_default().contains("follow"),
            "rejection error should mention invalid follow field"
        );

        Ok(())
    }

    fn enabled_caps(resp: &RenderResponse) -> Vec<String> {
        resp.effective_senses["enabled_capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect()
    }

    #[test]
    fn audio_intimate_follows_the_explicit_active_flag_only() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();
        let render = |extra: Value| -> Result<RenderResponse> {
            let mut req = json!({
                "her_lang": "ja",
                "capabilities": ["spatial_companion", "notebook_plans"],
                "user_text": fx("audio_user_closer")
            });
            req.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            render_with_ctx(&serde_json::from_value(req)?, &ctx)
        };
        let has = |resp: &RenderResponse| enabled_caps(resp).iter().any(|c| c == "audio_intimate");

        let daily = render(json!({}))?;
        assert!(!has(&daily));
        assert!(!daily.messages[0].content.contains("oral=\"none\""));
        assert!(!has(&render(json!({"audio_intimate_active": false}))?));
        let active = render(json!({"audio_intimate_active": true}))?;
        assert!(has(&active));
        assert!(active.schema["properties"]["body"]["properties"]["oral"].is_object());
        // capability list alone still declares the carrier; an explicit false wins
        assert!(has(&render(json!({"capabilities": ["audio_intimate", "notebook_plans"]}))?));
        assert!(!has(&render(json!({"capabilities": ["audio_intimate"], "audio_intimate_active": false}))?));
        // doll carrier and first meeting never run on the audio-only carrier
        assert!(!has(&render(json!({"audio_intimate_active": true, "doll_carrier": true}))?));
        assert!(!has(&render(json!({"audio_intimate_active": true, "relationship": {"stage": 0}}))?));

        // Exact per-probe body_limits emitted at top-level and inside effective_senses.
        let expected_daily = protocol::BodyLimits::default();
        assert_eq!(daily.body_limits, Some(expected_daily));
        assert_eq!(daily.effective_senses["body_limits"], json!(expected_daily));

        let expected_audio = protocol::BodyLimits {
            audio_intimate: true,
            ..Default::default()
        };
        assert_eq!(active.body_limits, Some(expected_audio));
        assert_eq!(active.effective_senses["body_limits"], json!(expected_audio));

        let doll_restricted = render(json!({
            "doll_carrier": true,
            "capabilities": ["doll_carrier", "doll_carrier_height_limited"],
            "relationship": {"stage": 0}
        }))?;
        let expected_doll = protocol::BodyLimits {
            doll_carrier: true,
            audio_intimate: false,
            doll_height_restricted: true,
            first_meeting: true,
        };
        assert_eq!(doll_restricted.body_limits, Some(expected_doll));
        assert_eq!(doll_restricted.effective_senses["body_limits"], json!(expected_doll));
        Ok(())
    }

    #[test]
    fn aux_contracts_match_the_live_host_inputs() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();
        let aux = |kind: &str, lang: &str, payload: Value, target: Option<&str>| -> Result<RenderResponse> {
            let mut req = json!({
                "her_lang": lang, "his_lang": "zh", "aux_kind": kind, "aux_payload": payload,
                "role": {"name": "Hana", "initial_address": "you"}
            });
            if let Some(t) = target {
                req["validate_target"] = json!(t);
            }
            render_with_ctx(&serde_json::from_value(req)?, &ctx)
        };

        // subtitle: her_lang -> his_lang
        let sub = aux("subtitle", "ja", fx_json("aux_sub_payload").clone(), None)?;
        assert!(
            sub.messages[0].content.contains("ja") && sub.messages[0].content.contains("zh"),
            "{}",
            sub.messages[0].content
        );

        // act: real [self]/[tools]/[state]/[task] user input, tool-first schema
        let act = aux(
            "act",
            "ja",
            fx_json("aux_act_payload").clone(),
            Some(r#"{"action":"calculate","args":{"expression":"1+2"}}"#),
        )?;
        let user = &act.messages[1].content;
        for part in [
            "[self] Hana (you); companion",
            "[tools]",
            "- calculate",
            "[recent]",
            "[state] {",
            fx("aux_act_task"),
        ] {
            assert!(user.contains(part), "act user input missing {part:?}:\n{user}");
        }
        assert!(act.messages[0].content.contains("calculate"));
        let variants = act.schema["anyOf"].as_array().unwrap();
        assert_eq!(variants[0]["properties"]["action"]["const"], "calculate");
        assert_eq!(variants.last().unwrap()["properties"]["action"].get("const"), Some(&Value::Null));
        assert!(act.validation.unwrap().valid);
        let raw_prompt = aux("act", "ja", json!({"prompt": "RAW_PROMPT"}), None)?;
        assert_eq!(raw_prompt.messages[1].content, "RAW_PROMPT");

        // profile_single_pass: per-op anyOf with action and profile IDs
        let add = r#"{"ops":[{"action":"add","facet":"likes","content":"coffee","evidence_ids":["E1"]}]}"#;
        let bad = r#"{"ops":[{"action":"add","facet":"likes","long_term_eid":"E1"}]}"#;
        let ok = aux("profile_single_pass", "ja", json!({"prompt": "[E1] him: coffee"}), Some(add))?;
        assert_eq!(ok.schema["properties"]["ops"]["items"]["anyOf"].as_array().unwrap().len(), 5);
        assert!(ok.validation.unwrap().valid);
        let rejected = aux("profile_single_pass", "ja", json!({"prompt": "x"}), Some(bad))?;
        assert!(!rejected.validation.unwrap().valid);

        // reflect: injects local timestamp anchor and enforces typed local minutes
        let refl = aux("reflect", "ja", fx_json("aux_refl_payload").clone(), None)?;
        assert!(refl.messages[1].content.starts_with("[now] 2026-12-23"), "{}", refl.messages[1].content);

        // listen: wake only with plan + time
        let plan = r#"{"intent":"other","note_kind":"plan","action_need":"none","time":"2026-12-24T07:30","wake":"once"}"#;
        let request = r#"{"intent":"other","note_kind":"request","action_need":"none","time":"2026-12-24T07:30","wake":"once"}"#;
        assert!(aux("listen", "ja", fx_json("aux_listen_payload").clone(), Some(plan))?.validation.unwrap().valid);
        assert!(!aux("listen", "ja", fx_json("aux_listen_payload").clone(), Some(request))?.validation.unwrap().valid);
        Ok(())
    }

    #[test]
    fn l1_perception_and_double_beat_structure_match_the_host() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();
        let req: RenderRequest = serde_json::from_value(json!({
            "her_lang": "ja", "his_lang": "zh", "beat_mode": "double", "user_text": "x"
        }))?;
        let resp = render_with_ctx(&req, &ctx)?;
        let her_view = ctx.her();
        let combined = resp
            .messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(combined.contains(her_view.text(wife_i18n::PromptKey::CoreKnowledge).as_str()));
        assert!(combined.contains("800") && combined.contains("1600"), "ja missing double-beat pause range:\n{combined}");
        assert_eq!(resp.schema["properties"]["voice"]["maxLength"], protocol::RUNAWAY_MAX_CHARS);
        let follow = &resp.schema["properties"]["follow_beat"];
        assert_eq!(follow["required"], json!(["pause_ms", "voice"]));
        assert_eq!(follow["additionalProperties"], false);
        assert!(follow["properties"].get("body").is_none());
        Ok(())
    }

    #[test]
    fn audit_p0_1_silent_and_empty_user_align_l1_and_fsm_schema() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();
        // Silent + non-empty user_text: both L1 and FSM schema require `interpretation`
        let mut silent_val = fx_json("audit_silent_req").clone();
        silent_val["her_lang"] = json!("ja");
        let silent: RenderRequest = serde_json::from_value(silent_val)?;
        let sr = render_with_ctx(&silent, &ctx)?;
        assert!(sr.messages.last().unwrap().content.contains("interpretation"));
        assert!(sr.schema["properties"].get("interpretation").is_some());
        assert!(sr.validation.unwrap().valid);

        // Omitted beat_mode + empty user_text defaults to Proactive: both L5 and FSM require `interpretation`
        let empty_u: RenderRequest = serde_json::from_value(json!({
            "her_lang": "ja",
            "user_text": ""
        }))?;
        let er = render_with_ctx(&empty_u, &ctx)?;
        assert!(er.messages.last().unwrap().content.contains("interpretation"));
        assert!(er.schema["properties"].get("interpretation").is_some());
        Ok(())
    }

    #[test]
    fn audit_p1_3_locales_dir_applies_to_listen_calculator_and_subtitle() -> Result<()> {
        let base_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locales");
        let tmp = std::env::temp_dir().join(format!("wife_render_loc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        for lang in ["zh", "ja", "en"] {
            let src = base_dir.join(lang);
            let dst = tmp.join(lang);
            std::fs::create_dir_all(&dst)?;
            for entry in std::fs::read_dir(&src)? {
                let entry = entry?;
                let target = dst.join(entry.file_name());
                let mut content = std::fs::read_to_string(entry.path())?;
                if lang == "zh" && entry.file_name() == "prompt_aux.toml" {
                    content = content
                        .replace("listen = \"", "listen = \"LOC_MARK_LISTEN ")
                        .replace("calculator = \"", "calculator = \"LOC_MARK_CALC ");
                }
                if lang == "ja" && entry.file_name() == "prompt_aux.toml" {
                    content = content.replace("subtitle = \"", "subtitle = \"LOC_MARK_SUB ");
                }
                std::fs::write(target, content)?;
            }
        }
        let ctx = wife_i18n::LocaleContext::default();
        ctx.reload_from_dir(&tmp)?;
        let listen = render_with_ctx(
            &serde_json::from_value(json!({"her_lang":"ja","his_lang":"zh","aux_kind":"listen","aux_payload":{"his_utterance":"hi"}}))?,
            &ctx,
        )?;
        let calc = render_with_ctx(
            &serde_json::from_value(json!({"her_lang":"ja","his_lang":"zh","aux_kind":"calculator","aux_payload":{"trigger":"1+2"}}))?,
            &ctx,
        )?;
        let sub = render_with_ctx(
            &serde_json::from_value(fx_json("audit_sub_req").clone())?,
            &ctx,
        )?;
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(listen.messages[0].content.contains("LOC_MARK_LISTEN"), "{}", listen.messages[0].content);
        assert!(calc.messages[0].content.contains("LOC_MARK_CALC"), "{}", calc.messages[0].content);
        assert!(sub.messages[0].content.contains("LOC_MARK_SUB"), "{}", sub.messages[0].content);
        Ok(())
    }

    #[test]
    fn act_render_takes_builtin_tool_schema_from_host_not_from_caller() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();
        // Stale caller-provided calculate schema without pattern, plus an unknown custom tool.
        let stale_calculate = json!({
            "name": "calculate", "reads": true,
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "minLength": 1, "maxLength": wife_mind::protocol::RUNAWAY_MAX_CHARS}},
                "required": ["expression"], "additionalProperties": false
            }
        });
        let custom = json!({
            "name": "game_probe", "reads": true,
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": false}
        });
        let resp = render_with_ctx(
            &serde_json::from_value(json!({
                "her_lang": "ja", "his_lang": "zh", "aux_kind": "act",
                "aux_payload": {"tools": [stale_calculate, custom], "request": fx("act_calc_req")}
            }))?,
            &ctx,
        )?;
        let variants = resp.schema["anyOf"].as_array().expect("act schema anyOf");
        let expr = variants
            .iter()
            .find(|v| v["properties"]["action"]["const"] == "calculate")
            .map(|v| &v["properties"]["args"]["properties"]["expression"])
            .expect("calculate variant");
        assert_eq!(expr["x-wire-format"], "arithmetic");
        assert!(variants.iter().any(|v| v["properties"]["action"]["const"] == "game_probe"));

        // Unregistered tool without an i18n PromptKey fails closed.
        let unregistered = json!({
            "name": "custom_probe", "reads": true,
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": false}
        });
        assert!(render_with_ctx(
            &serde_json::from_value(json!({
                "her_lang": "ja", "his_lang": "zh", "aux_kind": "act",
                "aux_payload": {"tools": [unregistered], "request": fx("act_calc_req")}
            }))?,
            &ctx,
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn validate_target_rejects_missing_interpretation_extra_interpretation_and_wrong_key_order() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();
        let check = |mode: &str, user_text: &str, target: &str| -> Result<ValidationResult> {
            let req: RenderRequest = serde_json::from_value(json!({
                "her_lang": "ja",
                "his_lang": "en",
                "beat_mode": mode,
                "user_text": user_text,
                "validate_target": target,
            }))?;
            Ok(render_with_ctx(&req, &ctx)?.validation.unwrap())
        };

        // 1. Proactive/Silent missing interpretation or inner_thought -> invalid.
        let p_no_interp = check("proactive", "", r#"{"inner_thought":"Quiet room.","voice":"Hey."}"#)?;
        assert!(!p_no_interp.valid, "proactive missing interpretation must fail");
        let p_no_thought = check("proactive", "", r#"{"interpretation":"He is back.","voice":"Hey."}"#)?;
        assert!(!p_no_thought.valid, "proactive missing inner_thought must fail");
        let s_no_interp = check("silent", "quiet", r#"{"inner_thought":"Let him rest."}"#)?;
        assert!(!s_no_interp.valid, "silent missing interpretation must fail");
        let s_no_thought = check("silent", "quiet", r#"{"interpretation":"He wants quiet."}"#)?;
        assert!(!s_no_thought.valid, "silent missing inner_thought must fail");
        let s_with_voice = check("silent", "quiet", r#"{"interpretation":"He wants quiet.","inner_thought":"Let him rest.","voice":""}"#)?;
        assert!(!s_with_voice.valid, "silent beat must omit reply/voice");
        let s_valid = check("silent", "quiet", r#"{"interpretation":"He wants quiet.","inner_thought":"Let him rest."}"#)?;
        assert!(s_valid.valid, "silent beat without voice must pass: {:?}", s_valid.error);
        let s_valid_motion = check("silent", "quiet", r#"{"interpretation":"He wants quiet.","inner_thought":"Lean closer quietly.","body":{"head":"leaning"}}"#)?;
        assert!(s_valid_motion.valid, "silent beat with independent motion must pass: {:?}", s_valid_motion.error);
        let s_vocal_only_body = check("silent", "quiet", r#"{"interpretation":"He wants quiet.","inner_thought":"Stay quiet.","body":{"tone":"breathy"}}"#)?;
        assert!(!s_vocal_only_body.valid, "silent beat with vocal-only body must fail");

        // 2. Single/Double/Continue carrying interpretation -> invalid.
        let single_interp = check("single", "hi", r#"{"interpretation":"He waved.","inner_thought":"Glad.","voice":"Hey."}"#)?;
        assert!(!single_interp.valid, "single with interpretation must fail");
        let cont_interp = check("continue", "", r#"{"interpretation":"Waiting.","inner_thought":"Keep going.","voice":"Then we left."}"#)?;
        assert!(!cont_interp.valid, "continue with interpretation must fail");
        let double_interp = check(
            "double",
            "come",
            r#"{"interpretation":"He called.","voice":"Coming.","follow_beat":{"pause_ms":900,"voice":"Right there."},"inner_thought":"Heading over."}"#,
        )?;
        assert!(!double_interp.valid, "double with interpretation must fail");

        // 3. Reversed thought_first order -> invalid.
        let reversed_single = check("single", "hi", r#"{"voice":"Hey.","inner_thought":"Glad he is here."}"#)?;
        assert!(!reversed_single.valid, "single with voice before inner_thought must fail");
        let reversed_double = check(
            "double",
            "come",
            r#"{"inner_thought":"Heading over.","voice":"Coming.","follow_beat":{"pause_ms":900,"voice":"Right there."}}"#,
        )?;
        assert!(!reversed_double.valid, "double with inner_thought first must fail");
        Ok(())
    }

    #[test]
    fn validate_matches_production_route_and_aux_closure() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();
        let render = |raw| render_with_ctx(&serde_json::from_value(raw)?, &ctx);
        for (requested, seen, expected) in [(false, false, "speech"), (true, false, "blind"), (true, true, "vision")] {
            let resp = render(json!({"visual_requested": requested, "screen_seen": seen, "user_text": "a"}))?;
            assert_eq!(resp.task_id, expected);
            assert_eq!(production_contract()?["tasks"][expected]["dialogue"], true);
        }
        for (kind, invalid) in [
            ("episodic_bridge", r#"{"bridge":" ","entities":[],"open_threads":[]}"#),
            ("listen", r#"{"action_need":"none","intent":"other","note_kind":"plan","time":"2026-10-10","wake":"once"}"#),
            ("subtitle", r#"{"subtitle":" "}"#),
        ] {
            let resp = render(json!({"her_lang":"ja","his_lang":"zh","aux_kind":kind,"validate_target":invalid}))?;
            assert!(!resp.validation.unwrap().valid);
        }
        Ok(())
    }

    #[test]
    fn exported_protocol_matches_the_embedded_runtime_contract() -> Result<()> {
        let embedded: Value = serde_json::from_str(wife_core::embedded_assets::PROTOCOL_CONTRACT_JSON)?;
        let exported: Value = serde_json::from_slice(&serde_json::to_vec(&production_contract()?)?)?;
        assert_eq!(embedded, exported);
        let calculator = &exported["tasks"]["calculator"]["sampling"];
        assert_eq!(calculator["temperature"], 0.0);
        assert_eq!(calculator["dry_multiplier"], 0.0);
        assert_eq!(exported["body_enum_tables"]["tones"], json!(["normal", "whisper", "breathy"]));
        assert_eq!(exported["body_enum_tables"]["moods"].as_array().unwrap().len(), 12);
        assert_eq!(exported["body_enum_tables"]["paces"], json!(["slow", "fast", "hesitant"]));
        assert_eq!(exported["speech_limits"]["voice_kana"], protocol::RUNAWAY_MAX_CHARS);
        assert_eq!(
            exported["beat_mode_prefill_prefix"]["single"],
            json!(BeatMode::Single.assistant_prefill())
        );
        assert_eq!(
            exported["beat_mode_prefill_prefix"]["proactive"],
            json!(BeatMode::Proactive.assistant_prefill())
        );
        assert_eq!(
            exported["beat_mode_prefill_prefix"]["double"],
            json!(BeatMode::Double.assistant_prefill())
        );
        assert_eq!(
            exported["qsa_l1_prefix_pin"]["default_pasta_alpha"],
            json!(wife_infer::DEFAULT_PASTA_ALPHA)
        );
        Ok(())
    }

    #[test]
    fn his_lang_renders_identical_pure_ja_prompts_with_zero_p3_bridge_and_state_anchor() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();
        let her_view = ctx.her();
        let expected_anchor = default_render_state_anchor(&her_view);
        assert!(
            !expected_anchor.is_empty() && !expected_anchor.bytes().any(|b| b.is_ascii()),
            "state anchor must be non-empty and zero-ASCII: {expected_anchor:?}"
        );
        let zh_leaks = fx_strs("ja_zh_leaks");
        let zh_only_markers = fx_strs("zh_only_markers");

        for mode_str in ["single", "continue", "proactive", "silent", "double"] {
            let user_text = if matches!(mode_str, "continue" | "proactive") { "" } else { "hello" };
            let req_zh: RenderRequest = serde_json::from_value(json!({
                "her_lang": "ja",
                "his_lang": "zh",
                "beat_mode": mode_str,
                "user_text": user_text,
            }))?;
            let req_en: RenderRequest = serde_json::from_value(json!({
                "her_lang": "ja",
                "his_lang": "en",
                "beat_mode": mode_str,
                "user_text": user_text,
            }))?;
            let req_ja: RenderRequest = serde_json::from_value(json!({
                "her_lang": "ja",
                "his_lang": "ja",
                "beat_mode": mode_str,
                "user_text": user_text,
            }))?;
            let resp_zh = render_with_ctx(&req_zh, &ctx)?;
            let resp_en = render_with_ctx(&req_en, &ctx)?;
            let resp_ja = render_with_ctx(&req_ja, &ctx)?;

            assert_eq!(resp_zh.prompt_locales_hash, wife_i18n::PROMPT_LOCALES_BLAKE3);
            assert_eq!(resp_zh.messages[0].content, resp_en.messages[0].content);
            assert_eq!(resp_zh.messages[0].content, resp_ja.messages[0].content);
            assert_eq!(resp_zh.messages[1].content, resp_en.messages[1].content);
            assert_eq!(resp_zh.messages[1].content, resp_ja.messages[1].content);

            let l1 = &resp_zh.messages[0].content;
            let l5 = &resp_zh.messages[1].content;
            assert!(
                l5.ends_with(&expected_anchor),
                "L5 on mode={mode_str} must end with zero-ASCII state anchor {expected_anchor:?}:\n{l5}"
            );
            for leak in &zh_leaks {
                assert!(
                    !l1.contains(leak) && !l5.contains(leak),
                    "Chinese prompt leak {leak:?} found on mode={mode_str}:\nL1:\n{l1}\nL5:\n{l5}"
                );
            }
            for marker in &zh_only_markers {
                assert!(
                    !l1.contains(marker) && !l5.contains(marker),
                    "Simplified Chinese P3/prompt marker {marker:?} found on mode={mode_str}:\nL1:\n{l1}\nL5:\n{l5}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn tier2_vocal_contract_renders_and_validates_body_first_and_ja_voice_kana() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();

        // 1. JA Single beat: inner_thought -> body(breathy, mood, pace, whisper_tail) -> voice.
        let ja_plain: RenderRequest = serde_json::from_value(json!({
            "her_lang": "ja",
            "his_lang": "zh",
            "beat_mode": "single",
            "user_text": "hi",
            "validate_target": r#"{"inner_thought":"soft moment","body":{"tone":"breathy","mood":"tender","pace":"hesitant","whisper_tail":true},"voice":"ok"}"#
        }))?;
        let resp_plain = render_with_ctx(&ja_plain, &ctx)?;
        assert!(resp_plain.validation.as_ref().unwrap().valid, "{:?}", resp_plain.validation);
        assert_eq!(
            resp_plain.schema["x-key-order"],
            json!(["inner_thought", "body", "voice", "voice_kana"])
        );

        // 2. Legacy post-utterance body on Single beat must fail contract validation.
        let legacy_order: RenderRequest = serde_json::from_value(json!({
            "her_lang": "ja",
            "his_lang": "zh",
            "beat_mode": "single",
            "user_text": "hi",
            "validate_target": r#"{"inner_thought":"soft moment","voice":"ok","body":{"tone":"breathy"}}"#
        }))?;
        assert!(!render_with_ctx(&legacy_order, &ctx)?.validation.unwrap().valid);

        // 3. JA Route-B Single beat with body-first AND optional voice_kana.
        let ja_single: RenderRequest = serde_json::from_value(fx_json("ja_single_kana_req").clone())?;
        let resp_ja = render_with_ctx(&ja_single, &ctx)?;
        assert!(resp_ja.validation.as_ref().unwrap().valid, "{:?}", resp_ja.validation);
        assert_eq!(
            resp_ja.schema["x-key-order"],
            json!(["inner_thought", "body", "voice", "voice_kana"])
        );
        assert_eq!(resp_ja.schema["properties"]["voice_kana"]["x-no-ascii-alpha"], json!(true));

        // 4. JA Route-B Double beat with voice_kana on both Beat 1 and follow_beat.
        let ja_double: RenderRequest = serde_json::from_value(fx_json("ja_double_kana_req").clone())?;
        let resp_ja_d = render_with_ctx(&ja_double, &ctx)?;
        assert!(resp_ja_d.validation.as_ref().unwrap().valid, "{:?}", resp_ja_d.validation);
        assert_eq!(
            resp_ja_d.schema["x-key-order"],
            json!(["voice", "voice_kana", "follow_beat", "body", "inner_thought"])
        );
        assert_eq!(
            resp_ja_d.schema["properties"]["follow_beat"]["x-key-order"],
            json!(["pause_ms", "voice", "voice_kana"])
        );

        // 5. Retired non-Japanese her_lang (en / zh) must be rejected cleanly.
        for retired in ["en", "zh"] {
            let retired_req: RenderRequest = serde_json::from_value(json!({
                "her_lang": retired,
                "his_lang": "zh",
                "beat_mode": "single",
                "user_text": "hi"
            }))?;
            assert!(
                render_with_ctx(&retired_req, &ctx).is_err(),
                "retired her_lang={retired} must be rejected"
            );
        }

        Ok(())
    }

    #[test]
    fn spatiotemporal_cues_render_pure_ja_neutral_facts_without_english_leak() -> Result<()> {
        let ctx = wife_i18n::LocaleContext::default();
        let her_view = ctx.her();

        // Omitting spatiotemporal_cues preserves default empty Vec for full backwards compatibility.
        let baseline_req: RenderRequest = serde_json::from_value(json!({
            "her_lang": "ja",
            "his_lang": "zh",
            "beat_mode": "proactive",
            "user_text": "",
            "needs_full_snapshot": true
        }))?;
        assert!(baseline_req.spatiotemporal_cues.is_empty());
        let baseline_resp = render_with_ctx(&baseline_req, &ctx)?;
        let baseline_l5 = &baseline_resp.messages.last().expect("baseline L5").content;

        // Passing spatiotemporal_cues renders localized neutral Japanese facts from locales/ja/prompt_slots.toml.
        let cues_req: RenderRequest = serde_json::from_value(json!({
            "her_lang": "ja",
            "his_lang": "zh",
            "beat_mode": "proactive",
            "user_text": "",
            "needs_full_snapshot": true,
            "spatiotemporal_cues": [
                { "kind": "ambient_darkening", "mins": 45 },
                { "kind": "prolonged_still_posture", "mins": 90 },
                { "kind": "voice_fatigue_persistence", "count": 3, "mins": 25 }
            ]
        }))?;
        assert_eq!(cues_req.spatiotemporal_cues.len(), 3);
        let resp = render_with_ctx(&cues_req, &ctx)?;
        let l5 = &resp.messages.last().expect("rendered L5").content;

        let expected_lines = [
            wife_mind::slots::render_spatiotemporal_cue(
                &her_view,
                &wife_mind::slots::SpatiotemporalCue::AmbientDarkening { mins: 45 },
            ),
            wife_mind::slots::render_spatiotemporal_cue(
                &her_view,
                &wife_mind::slots::SpatiotemporalCue::ProlongedStillPosture { mins: 90 },
            ),
            wife_mind::slots::render_spatiotemporal_cue(
                &her_view,
                &wife_mind::slots::SpatiotemporalCue::VoiceFatiguePersistence { count: 3, mins: 25 },
            ),
        ];

        let snapshot_header = format!("[{}]\n", her_view.text(wife_i18n::PromptKey::SectionSnapshot).as_str());
        let snapshot_start = l5
            .find(&snapshot_header)
            .expect("rendered L5 must contain localized snapshot section");
        let after_header = &l5[snapshot_start + snapshot_header.len()..];
        let snapshot_body = after_header
            .split("\n[")
            .next()
            .unwrap_or(after_header);
        let snapshot_lines: Vec<&str> = snapshot_body.lines().collect();
        assert_eq!(snapshot_lines.len(), expected_lines.len());

        for expected in &expected_lines {
            assert!(!expected.is_empty());
            assert!(
                !expected.bytes().any(|b| b.is_ascii_alphabetic()),
                "expected pure Japanese spatiotemporal line had ASCII letters: {expected:?}"
            );
            assert!(
                !baseline_l5.contains(expected.as_str()),
                "baseline render without cues must not include {expected:?}"
            );
            assert!(
                snapshot_body.contains(expected.as_str()),
                "L5 snapshot missing rendered Japanese spatiotemporal cue {expected:?}:\n{l5}"
            );
        }

        // Snapshot body containing only these Japanese cues must have zero ASCII/English leaks.
        assert!(
            !snapshot_body.bytes().any(|b| b.is_ascii_alphabetic()),
            "ASCII/English leak found in Japanese spatiotemporal snapshot section:\n{snapshot_body}"
        );
        for english_leak in [
            "ambient_darkening",
            "prolonged_still_posture",
            "voice_fatigue_persistence",
            "spatiotemporal",
            "minutes",
            "darkening",
            "posture",
            "fatigue",
        ] {
            assert!(
                !l5.contains(english_leak),
                "English leak {english_leak:?} found in rendered L5:\n{l5}"
            );
        }

        Ok(())
    }
}
