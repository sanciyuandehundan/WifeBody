//! Layer 2b (`outputs/addons/actions`): Capability-checked addon tool declaration, schema validation, and RPC dispatch.

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};
use tokio_tungstenite::tungstenite::Message;
use wife_mind::preference_policy::PreferencePolicy;

use crate::outputs::addons::auth::AddonAuth;
use crate::outputs::addons::frame::{
    encode_addon_event, is_valid_tool_name, truncate_chars,
    PROTOCOL_MAX_METADATA_CHARS, PROTOCOL_MAX_TEXT_CHARS,
};

/// Typed dispatch request keeping `AddonActions::dispatch` strictly <= 5 params.
pub struct ActionDispatchRequest<'a> {
    pub peer_id: u64,
    pub tool_name: &'a str,
    pub arguments: Value,
    pub what: &'a str,
    pub timeout_override: Option<Duration>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_tool_schema")]
    pub parameters: Value,
    #[serde(default)]
    pub reads: bool,
    #[serde(default)]
    pub cancellable: bool,
    #[serde(default = "default_tool_timeout")]
    pub timeout_seconds: f64,
}

fn default_tool_schema() -> Value {
    json!({"type": "object", "properties": {}, "additionalProperties": false})
}

fn default_tool_timeout() -> f64 {
    30.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeclaredTool {
    pub full_name: String,
    pub addon_id: String,
    pub spec: ToolSpec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionStatus {
    Succeeded,
    Failed,
    Cancelled,
    Unknown,
    Denied,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionResult {
    pub status: ActionStatus,
    pub message: String,
    pub said: String,
    pub told: String,
}

impl ActionResult {
    fn format_told(what: &str, status: ActionStatus, message: &str, said: &str) -> String {
        match status {
            ActionStatus::Succeeded => {
                if said.is_empty() {
                    wife_i18n::global().her().fmt_addon_msg_done(what).into_string()
                } else {
                    wife_i18n::global().her().fmt_addon_msg_done_said(said, what).into_string()
                }
            }
            ActionStatus::Unknown => wife_i18n::global().her().fmt_addon_msg_unknown(what).into_string(),
            ActionStatus::Denied => wife_i18n::global().her().fmt_addon_msg_denied(what).into_string(),
            ActionStatus::Failed | ActionStatus::Cancelled => {
                if message.is_empty() {
                    wife_i18n::global().her().fmt_addon_msg_failed(what).into_string()
                } else {
                    wife_i18n::global().her().fmt_addon_msg_failed_msg(message, what).into_string()
                }
            }
        }
    }

    pub(crate) fn build(what: &str, status: ActionStatus, message: impl Into<String>, said: impl Into<String>) -> Self {
        let message = truncate_chars(&message.into(), PROTOCOL_MAX_TEXT_CHARS);
        let said = truncate_chars(&said.into(), PROTOCOL_MAX_TEXT_CHARS);
        let told = Self::format_told(what, status, &message, &said);
        Self {
            status,
            message,
            said,
            told,
        }
    }
}

/// Validates action arguments against a self-contained JSON Schema object declaration
/// via the single-source-of-truth `wife_infer::grammar::validate_against_schema` validator.
pub fn validate_tool_arguments(schema: &Value, args: &Value) -> std::result::Result<(), String> {
    let Some(schema_obj) = schema.as_object() else {
        return Err(wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonSchemaNotObj).into_string());
    };
    if schema_obj.get("type").and_then(|v| v.as_str()) != Some("object") {
        return Err(wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonParamsNotObj).into_string());
    }
    let Some(arg_obj) = args.as_object() else {
        return Err(wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonArgsNotObj).into_string());
    };
    if wife_infer::grammar::validate_against_schema(args, schema) {
        return Ok(());
    }
    if let Some(required) = schema_obj.get("required").and_then(|v| v.as_array()) {
        for req in required {
            if let Some(key) = req.as_str() {
                if !arg_obj.contains_key(key) {
                    return Err(wife_i18n::his().fmt_error_svc_addon_missing_arg(key).into_string());
                }
            }
        }
    }
    let props = schema_obj.get("properties").and_then(|v| v.as_object());
    let forbid_extra = schema_obj
        .get("additionalProperties")
        .and_then(|v| v.as_bool())
        == Some(false);
    for (k, v) in arg_obj {
        let prop_schema = props.and_then(|p| p.get(k));
        let Some(prop_val) = prop_schema else {
            if forbid_extra {
                return Err(wife_i18n::his().fmt_error_svc_addon_extra_arg(k).into_string());
            }
            if let Some(add_schema @ Value::Object(_)) = schema_obj.get("additionalProperties") {
                if !wife_infer::grammar::validate_against_schema(v, add_schema) {
                    return Err(wife_i18n::his().fmt_error_svc_addon_extra_arg(k).into_string());
                }
            }
            continue;
        };
        if !wife_infer::grammar::validate_against_schema(v, prop_val) {
            if let Some(ps) = prop_val.as_object() {
                if ps.get("enum").and_then(|e| e.as_array()).is_some_and(|en| !en.contains(v)) {
                    return Err(wife_i18n::his().fmt_error_svc_addon_bad_arg_enum(k).into_string());
                }
                if let Some(expected_ty) = ps.get("type").and_then(|t| t.as_str()) {
                    return Err(wife_i18n::his().fmt_error_svc_addon_bad_arg_type(k, expected_ty).into_string());
                }
            }
            return Err(wife_i18n::his().fmt_error_svc_addon_bad_arg_type(k, "schema").into_string());
        }
    }
    Err(wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonArgsNotObj).into_string())
}

struct PeerTools {
    addon_id: String,
    session: String,
    tools: HashMap<String, ToolSpec>,
}

struct PendingActionCall {
    peer_id: u64,
    tx: Option<oneshot::Sender<(ActionStatus, String, String)>>,
}

pub struct AddonActions {
    policy: Arc<RwLock<PreferencePolicy>>,
    tools: RwLock<HashMap<u64, PeerTools>>,
    calls: RwLock<HashMap<String, PendingActionCall>>,
    call_seq: AtomicU64,
}

impl AddonActions {
    pub fn new(policy: Arc<RwLock<PreferencePolicy>>) -> Self {
        Self {
            policy,
            tools: RwLock::new(HashMap::new()),
            calls: RwLock::new(HashMap::new()),
            call_seq: AtomicU64::new(1),
        }
    }

    /// Replaces the declared action manifest for a connected peer (`tools.register`).
    pub fn register(
        &self,
        peer_id: u64,
        addon_id: &str,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let session = body
            .get("session")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let raw_tools = body
            .get("tools")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let mut parsed = HashMap::new();
        let mut full_names = Vec::with_capacity(raw_tools.len());
        for item in raw_tools {
            let Some(obj) = item.as_object() else {
                return Err((400, wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonDeclNotObj).into_string()));
            };
            let Some(name) = obj.get("name").and_then(|v| v.as_str()) else {
                return Err((400, wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonDeclNoName).into_string()));
            };
            if !is_valid_tool_name(name) || parsed.contains_key(name) {
                return Err((400, wife_i18n::his().fmt_error_svc_addon_bad_tool_name(name).into_string()));
            }
            let parameters = obj
                .get("parameters")
                .cloned()
                .unwrap_or_else(default_tool_schema);
            if parameters.get("type").and_then(|v| v.as_str()) != Some("object") {
                return Err((400, wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonParamsNotObj).into_string()));
            }
            let timeout = obj
                .get("timeout_seconds")
                .and_then(|v| v.as_f64())
                .unwrap_or(30.0)
                .clamp(1.0, 600.0);
            let spec = ToolSpec {
                name: name.to_string(),
                description: truncate_chars(
                    obj.get("description").and_then(|v| v.as_str()).unwrap_or(""),
                    PROTOCOL_MAX_METADATA_CHARS,
                ),
                parameters,
                reads: obj.get("reads").and_then(|v| v.as_bool()).unwrap_or(false),
                cancellable: obj
                    .get("cancellable")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                timeout_seconds: timeout,
            };
            full_names.push(format!("{addon_id}/{name}"));
            parsed.insert(name.to_string(), spec);
        }
        self.tools.write().insert(
            peer_id,
            PeerTools {
                addon_id: addon_id.to_string(),
                session,
                tools: parsed,
            },
        );
        Ok(json!({"ok": true, "tools": full_names}))
    }

    pub fn declared(&self) -> Vec<DeclaredTool> {
        let guard = self.tools.read();
        let mut out = Vec::new();
        for entry in guard.values() {
            for spec in entry.tools.values() {
                out.push(DeclaredTool {
                    full_name: format!("{}/{}", entry.addon_id, spec.name),
                    addon_id: entry.addon_id.clone(),
                    spec: spec.clone(),
                });
            }
        }
        out
    }

    pub fn of_peer(&self, peer_id: u64) -> Vec<ToolSpec> {
        self.tools
            .read()
            .get(&peer_id)
            .map(|e| e.tools.values().cloned().collect())
            .unwrap_or_default()
    }

    pub fn of_addon(&self, addon_id: &str) -> Vec<ToolSpec> {
        self.tools
            .read()
            .values()
            .filter(|e| e.addon_id == addon_id)
            .flat_map(|e| e.tools.values().cloned())
            .collect()
    }

    /// Resolves a waiting host-dispatched action when the add-on sends `tools.result`.
    pub fn complete_result(
        &self,
        peer_id: u64,
        body: &Value,
    ) -> std::result::Result<Value, (u16, String)> {
        let id = body
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let status_str = body.get("status").and_then(|v| v.as_str()).unwrap_or("");
        let mut calls = self.calls.write();
        let Some(pending) = calls.get_mut(&id) else {
            return Ok(json!({"accepted": false}));
        };
        if pending.peer_id != peer_id || pending.tx.is_none() {
            return Ok(json!({"accepted": false}));
        }
        let status = match status_str {
            "succeeded" => ActionStatus::Succeeded,
            "failed" => ActionStatus::Failed,
            "cancelled" => ActionStatus::Cancelled,
            _ => return Err((400, wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonBadStatus).into_string())),
        };
        let message = body
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let said = body
            .get("result")
            .and_then(|v| v.as_object())
            .and_then(|m| m.get("message"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if let Some(tx) = pending.tx.take() {
            let _ = tx.send((status, message, said));
        }
        Ok(json!({"accepted": true}))
    }

    /// Dispatches a `tool.call` to an online peer and awaits its receipt with timeout.
    /// Hard-gated by `PreferencePolicy::addons_acting_allowed`.
    pub async fn dispatch(
        &self,
        peer_tx: &mpsc::Sender<Message>,
        req: ActionDispatchRequest<'_>,
    ) -> ActionResult {
        let ActionDispatchRequest {
            peer_id,
            tool_name,
            arguments,
            what,
            timeout_override,
        } = req;
        // Hard host policy gate: refuse before touching the peer when disabled.
        if !self.policy.read().addons_acting_allowed {
            return ActionResult::build(
                what,
                ActionStatus::Denied,
                "addons_acting_allowed=false",
                "",
            );
        }

        let (session, spec) = {
            let guard = self.tools.read();
            let Some(entry) = guard.get(&peer_id) else {
                return ActionResult::build(what, ActionStatus::Failed, wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonUnregistered).as_str(), "");
            };
            let Some(spec) = entry.tools.get(tool_name) else {
                return ActionResult::build(what, ActionStatus::Failed, wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonUndeclared).as_str(), "");
            };
            (entry.session.clone(), spec.clone())
        };

        if let Err(err) = validate_tool_arguments(&spec.parameters, &arguments) {
            return ActionResult::build(what, ActionStatus::Failed, err, "");
        }

        let seq = self.call_seq.fetch_add(1, Ordering::Relaxed);
        let call_id = format!("act-{seq:08x}-{}", &AddonAuth::generate_token()[..8]);
        let (tx, rx) = oneshot::channel();
        self.calls.write().insert(
            call_id.clone(),
            PendingActionCall {
                peer_id,
                tx: Some(tx),
            },
        );

        let frame = encode_addon_event(
            "tool.call",
            json!({
                "id": call_id,
                "session": session,
                "name": tool_name,
                "arguments": arguments,
            }),
        );
        let wait_dur =
            timeout_override.unwrap_or_else(|| Duration::from_secs_f64(spec.timeout_seconds));

        let outcome = if peer_tx.send(Message::Text(frame)).await.is_err() {
            (ActionStatus::Unknown, String::new(), String::new())
        } else {
            match tokio::time::timeout(wait_dur, rx).await {
                Ok(Ok(res)) => res,
                Ok(Err(_)) => (ActionStatus::Unknown, String::new(), String::new()),
                Err(_) => {
                    if spec.cancellable {
                        let cancel_frame = encode_addon_event("tool.cancel", json!({"id": call_id}));
                        let _ = peer_tx.try_send(Message::Text(cancel_frame));
                    }
                    (ActionStatus::Unknown, wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcAddonTimeout).into_string(), String::new())
                }
            }
        };

        self.calls.write().remove(&call_id);
        ActionResult::build(what, outcome.0, outcome.1, outcome.2)
    }

    pub fn disconnected(&self, peer_id: u64) {
        self.tools.write().remove(&peer_id);
        let mut calls = self.calls.write();
        for pending in calls.values_mut() {
            if pending.peer_id == peer_id {
                if let Some(tx) = pending.tx.take() {
                    let _ = tx.send((ActionStatus::Unknown, String::new(), String::new()));
                }
            }
        }
    }
}
