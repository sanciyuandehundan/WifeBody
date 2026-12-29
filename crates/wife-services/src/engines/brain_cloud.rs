//! Layer 0 (`engines/brain_cloud`): Cloud brain client built on `wife_infer::cloud::CloudEndpoint`
//! with hard egress gating, tiered privacy redaction, and live switch/reload cancellation.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Result};
use parking_lot::RwLock;
use wife_core::privacy::{redact as redact_privacy_text, PrivacyMode};
use wife_infer::cloud::CloudEndpoint;
use wife_mind::brain::{BrainClient, SamplingParams, TurnRequest};
use wife_mind::db::Database;
use wife_mind::preference_policy::PreferencePolicy;

use crate::engines::traits::{TextCondenser, TextLlm};

/// Cloud brain client built on `wife_infer::cloud::CloudEndpoint` for `full_cloud` mode.
pub struct CloudBrainClient {
    pub endpoint: CloudEndpoint,
    transport: std::result::Result<reqwest::Client, String>,
    revision: Arc<AtomicU64>,
    pub rt_handle: tokio::runtime::Handle,
    db: RwLock<Arc<Database>>,
    privacy_mode: RwLock<PrivacyMode>,
    redaction_level: RwLock<String>,
}

impl CloudBrainClient {
    pub fn new(
        endpoint: CloudEndpoint,
        rt_handle: tokio::runtime::Handle,
        db: Arc<Database>,
        privacy_mode: PrivacyMode,
        redaction_level: impl Into<String>,
    ) -> Self {
        Self {
            transport: endpoint.http_client().map_err(|e| e.to_string()),
            revision: Default::default(),
            endpoint,
            rt_handle,
            db: RwLock::new(db),
            privacy_mode: RwLock::new(privacy_mode),
            redaction_level: RwLock::new(redaction_level.into()),
        }
    }

    pub fn set_db(&self, db: Arc<Database>) {
        let mut current = self.db.write();
        *current = db;
        self.revision.fetch_add(1, Ordering::AcqRel);
    }

    pub fn set_privacy(&self, privacy_mode: PrivacyMode, redaction_level: impl Into<String>) {
        let mut current = self.privacy_mode.write();
        *current = privacy_mode;
        *self.redaction_level.write() = redaction_level.into();
        self.revision.fetch_add(1, Ordering::AcqRel);
    }

    pub fn privacy_mode(&self) -> PrivacyMode {
        *self.privacy_mode.read()
    }

    pub fn redaction_level(&self) -> String {
        self.redaction_level.read().clone()
    }

    pub fn sanitize_messages(
        &self,
        raw: &[(String, String)],
    ) -> std::result::Result<Vec<(String, String)>, String> {
        let live_db = Arc::clone(&self.db.read());
        let mode = *self.privacy_mode.read();
        let level = self.redaction_level.read().clone();
        let policy = PreferencePolicy::from_db(&live_db);
        if live_db.desktop.read().local || !policy.cloud_allowed || mode == PrivacyMode::FullPrivacy
        {
            return Err(wife_i18n::his()
                .error(wife_i18n::ErrKey::ErrorSvcRtCloudOff)
                .into_string());
        }
        let apply_cond = mode == PrivacyMode::ConditionalPrivacy;
        Ok(raw
            .iter()
            .map(|(role, content)| {
                // Never run redaction on system messages to protect persona cards and KV cache prefixes.
                if role == "system" {
                    return (role.clone(), content.clone());
                }
                let mut text = policy.redact_screen_text(content);
                if apply_cond {
                    text = redact_privacy_text(&text, &level);
                }
                (role.clone(), text)
            })
            .collect())
    }

    fn call_cloud(
        &self,
        req: &TurnRequest,
        cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        let mut text = String::new();
        self.deliver_cloud(req, cancel, false, &mut |s| text.push_str(s))?;
        Ok(text)
    }

    fn deliver_cloud(
        &self,
        req: &TurnRequest,
        cancel: &AtomicBool,
        streaming: bool,
        on_piece: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String> {
        let revision = self.revision.load(Ordering::Acquire);
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".to_string());
        }
        let db = self.db.read().clone();
        let selected = db.desktop.read().cloud.clone();
        match (&req.cloud_scope, &selected) {
            (Some(scope), Some(g)) if scope.is_current(&db, g) => {}
            (Some(_), _) => {
                return Err(wife_i18n::his()
                    .error(wife_i18n::ErrKey::ErrorSvcRtCloudChanged)
                    .into_string())
            }
            (None, None) => {
                return Err(wife_i18n::his()
                    .error(wife_i18n::ErrKey::ErrorSvcRtCloudUninit)
                    .into_string())
            }
            (None, Some(g))
                if ["title", "screen", "media", "audio", "memory"]
                    .iter()
                    .any(|k| g[*k] != true) =>
            {
                return Err(wife_i18n::his()
                    .error(wife_i18n::ErrKey::ErrorSvcRtCloudUnscoped)
                    .into_string())
            }
            _ => {}
        }
        let messages = self.sanitize_messages(&req.messages)?;
        let live = || {
            if cancel.load(Ordering::Acquire) {
                return Err("cancelled".to_string());
            }
            let settings = db.desktop.read();
            if revision != self.revision.load(Ordering::Acquire)
                || !Arc::ptr_eq(&db, &self.db.read())
                || settings.local
                || settings.cloud != selected
            {
                return Err(wife_i18n::his()
                    .error(wife_i18n::ErrKey::ErrorSvcRtCloudChanged)
                    .into_string());
            }
            Ok(())
        };
        live()?;
        let client = self.transport.clone()?;
        let ep = self.endpoint.clone();
        let max_tokens = req.max_tokens.min(wife_mind::brain::RUNAWAY_MAX_TOKENS);
        let temp = req.sampling.temperature;
        let gate = self.revision.clone();
        let handle = if tokio::runtime::Handle::try_current().is_err()
            && self.rt_handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread
        {
            self.rt_handle.clone()
        } else {
            static IO: std::sync::OnceLock<std::io::Result<tokio::runtime::Runtime>> =
                std::sync::OnceLock::new();
            IO.get_or_init(|| {
                tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(1)
                    .thread_name("wife-cloud")
                    .enable_all()
                    .build()
            })
            .as_ref()
            .map_err(|e| e.to_string())?
            .handle()
            .clone()
        };
        let (tx, rx) =
            std::sync::mpsc::sync_channel::<std::result::Result<Option<String>, String>>(8);
        let task = handle.spawn(async move {
            if gate.load(Ordering::Acquire) != revision {
                return;
            }
            let send = |item| match tx.try_send(item) {
                Ok(()) => true,
                Err(std::sync::mpsc::TrySendError::Disconnected(_)) => false,
                Err(std::sync::mpsc::TrySendError::Full(item)) => {
                    tokio::task::block_in_place(|| tx.send(item).is_ok())
                }
            };
            let result = ep
                .complete(&client, &messages, max_tokens, temp, streaming, |piece| {
                    anyhow::ensure!(
                        gate.load(Ordering::Acquire) == revision && send(Ok(Some(piece))),
                        "cancelled"
                    );
                    Ok(())
                })
                .await;
            send(result.map(|_| None).map_err(|e| e.to_string()));
        });
        struct AbortRequest(tokio::task::JoinHandle<()>);
        impl Drop for AbortRequest {
            fn drop(&mut self) {
                self.0.abort();
            }
        }
        let _request = AbortRequest(task);
        loop {
            let item = rx.recv_timeout(Duration::from_millis(12));
            live()?;
            match item {
                Ok(Ok(Some(piece))) => on_piece(&piece),
                Ok(Ok(None)) => return Ok(()),
                Ok(Err(err)) => return Err(err),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("cancelled".into())
                }
            }
        }
    }
}

impl BrainClient for CloudBrainClient {
    fn serves(&self, _adapter: &str) -> bool {
        true
    }

    fn stream_turn(
        &self,
        req: &TurnRequest,
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> std::result::Result<(), String> {
        self.deliver_cloud(req, cancel, true, on_piece)
    }

    fn adapter_call(
        &self,
        req: &TurnRequest,
        cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        self.call_cloud(req, cancel)
    }

    fn base_call(
        &self,
        req: &TurnRequest,
        cancel: &AtomicBool,
    ) -> std::result::Result<String, String> {
        self.call_cloud(req, cancel)
    }
}

impl TextLlm for CloudBrainClient {
    fn stream_generate(
        &self,
        req: &TurnRequest,
        cancel: &AtomicBool,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<()> {
        self.stream_turn(req, cancel, on_piece)
            .map_err(|e| anyhow!(e))
    }

    fn generate_text(&self, req: &TurnRequest, cancel: &AtomicBool) -> Result<String> {
        self.base_call(req, cancel).map_err(|e| anyhow!(e))
    }
}

impl TextCondenser for CloudBrainClient {
    fn condense(
        &self,
        existing_gist: &str,
        new_lines: &[String],
        char_budget: usize,
        cancel: &AtomicBool,
    ) -> Result<String> {
        let joined = new_lines.join("\n");
        let her = wife_i18n::global().her();
        let budget = char_budget.min(u32::MAX as usize) as u32;
        let sys = her.fmt_condense_system(budget).into_string();
        let usr = if existing_gist.trim().is_empty() {
            joined
        } else {
            her.fmt_condense_input_with_prev(&joined, existing_gist)
                .into_string()
        };
        let req = TurnRequest {
            cloud_scope: None,
            messages: vec![("system".into(), sys), ("user".into(), usr)],
            schema: None,
            max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
            think: false,
            think_budget: None,
            sampling: SamplingParams::greedy(),
            adapter: String::new(),
            control_vectors: Vec::new(),
            task_id: "reflect".into(),
            images: Vec::new(),
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        };
        let raw = self.base_call(&req, cancel).map_err(|e| anyhow!(e))?;
        Ok(raw.trim().to_string())
    }

    fn analyze_json_with_schema(
        &self,
        prompt: &str,
        schema: serde_json::Value,
        cancel: &AtomicBool,
    ) -> Result<String> {
        let req = TurnRequest {
            cloud_scope: None,
            messages: vec![("user".into(), prompt.to_string())],
            schema: Some(schema),
            max_tokens: wife_mind::brain::RUNAWAY_MAX_TOKENS,
            think: false,
            think_budget: None,
            sampling: SamplingParams::greedy(),
            adapter: String::new(),
            control_vectors: Vec::new(),
            task_id: "reflect".into(),
            images: Vec::new(),
            epoch_checkpoint_id: None,
            assistant_prefill: None,
        };
        let raw = self.base_call(&req, cancel).map_err(|e| anyhow!(e))?;
        Ok(raw.trim().to_string())
    }
}
