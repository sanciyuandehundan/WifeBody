//! Layer 3 (`mind_loop/preference_settings`): Asynchronous `SettingsState::Pending` translator.
//!
//! Drains `SettingsState::Pending` rows from `Database`, invokes the calibrated `"profile"` task
//! via `BrainClient::adapter_call` with the mandatory native JSON-Schema FSM
//! (`wife_mind::settings_extract`), persists validated `Settings` + pure-JA `her_text` through
//! `Database::finish_settings_staged`, reloads `PolicyAuthority`, and triggers an optional UI
//! projection refresh callback.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use tokio::sync::Notify;
use tokio::task::JoinHandle;
use wife_i18n::LocaleContext;
use wife_mind::brain::BrainClient;
use wife_mind::db::Database;
use wife_mind::policy::{PolicyAuthority, PreferenceRow, SettingsState};
use wife_mind::settings_extract::{parse_settings_extract, settings_extract_aux_request};

/// Optional callback invoked after one or more pending preferences are applied to `PolicyAuthority`.
pub type SettingsUpdatedCallback = Arc<dyn Fn() + Send + Sync>;

/// Background worker translating `SettingsState::Pending` owner preferences into structured
/// `Settings` and pure-JA `her_text` via native JSON-Schema FSM.
pub struct PreferenceSettingsWorker {
    db: Arc<Database>,
    policy: Arc<PolicyAuthority>,
    brain: Arc<dyn BrainClient>,
    cancel: Arc<AtomicBool>,
    on_updated: Option<SettingsUpdatedCallback>,
}

impl PreferenceSettingsWorker {
    pub fn new(
        db: Arc<Database>,
        policy: Arc<PolicyAuthority>,
        brain: Arc<dyn BrainClient>,
        cancel: Arc<AtomicBool>,
        on_updated: Option<SettingsUpdatedCallback>,
    ) -> Self {
        Self {
            db,
            policy,
            brain,
            cancel,
            on_updated,
        }
    }

    /// Sweeps all currently `SettingsState::Pending` rows once, returning the number of rows
    /// transitioned cleanly (`Ready` or `Review`). Malformed brain outputs fail closed to
    /// `SettingsState::Failed` without modifying existing `settings_json`.
    pub async fn process_pending_once(&self) -> usize {
        if self.cancel.load(Ordering::Acquire) {
            return 0;
        }
        let pending: Vec<PreferenceRow> = self
            .db
            .active_preferences()
            .into_iter()
            .filter(|row| row.settings_state == SettingsState::Pending)
            .collect();
        if pending.is_empty() {
            return 0;
        }

        let db = Arc::clone(&self.db);
        let policy = Arc::clone(&self.policy);
        let brain = Arc::clone(&self.brain);
        let cancel = Arc::clone(&self.cancel);
        let on_updated = self.on_updated.clone();

        tokio::task::spawn_blocking(move || {
            let mut processed = 0usize;
            let mut any_changed = false;

            for row in pending {
                if cancel.load(Ordering::Acquire) {
                    break;
                }
                let eff = policy.snapshot();
                let locale_ctx = LocaleContext::new(eff.hardware.ui_language);
                let her = locale_ctx.her();
                let req = settings_extract_aux_request(&her, &row, &eff.preferences);
                let raw = match brain.adapter_call(&req, &cancel) {
                    Ok(raw) => raw,
                    Err(err) => {
                        tracing::warn!(
                            pref_id = row.id,
                            %err,
                            "preference settings brain call failed; leaving row pending"
                        );
                        continue;
                    }
                };
                if cancel.load(Ordering::Acquire) {
                    break;
                }
                match parse_settings_extract(&raw) {
                    Ok(extracted) => {
                        let mut updated_row = row.clone();
                        updated_row.her_text = extracted.her_text;
                        if db.finish_settings_staged(
                            &updated_row,
                            Some(&extracted.settings),
                            extracted.needs_review,
                        ) {
                            processed += 1;
                            any_changed = true;
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            pref_id = row.id,
                            %err,
                            "preference settings extraction failed schema validation; marking failed"
                        );
                        if db.finish_settings(&row, None) {
                            any_changed = true;
                        }
                    }
                }
            }

            if any_changed {
                policy.reload_overrides_from_store(db.as_ref());
                if let Some(cb) = on_updated {
                    cb();
                }
            }
            processed
        })
        .await
        .unwrap_or(0)
    }

    /// Spawns the background worker with an immediate startup sweep followed by on-demand
    /// wakeups via the returned `Notify` handle. Set `cancel` to `true` and call
    /// `notify.notify_one()` to stop cleanly.
    pub fn spawn(
        self: Arc<Self>,
        rt: &tokio::runtime::Handle,
    ) -> (Arc<Notify>, JoinHandle<()>) {
        let notify = Arc::new(Notify::new());
        let wake = Arc::clone(&notify);
        let handle = rt.spawn(async move {
            if !self.cancel.load(Ordering::Acquire) {
                let _ = self.process_pending_once().await;
            }
            loop {
                if self.cancel.load(Ordering::Acquire) {
                    break;
                }
                wake.notified().await;
                if self.cancel.load(Ordering::Acquire) {
                    break;
                }
                let _ = self.process_pending_once().await;
            }
        });
        (notify, handle)
    }
}
