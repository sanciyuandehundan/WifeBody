//! One synchronous owner for a retryable input, including overlapping RPCs.
//! Durable outcomes live with the event in the character database.

use super::continuous_mind::{TurnOutcome, UserInputOptions};
use crate::senses::world_state::Activation;
use anyhow::{ensure, Result};
use parking_lot::Mutex;
use serde_json::json;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

#[derive(PartialEq, Eq, Hash, Clone)]
struct Key {
    epoch: u64,
    channel: String,
    session: String,
    id: String,
}

struct Flight {
    content: String,
    result: OnceLock<Result<TurnOutcome, String>>,
}

#[derive(Default)]
pub(super) struct Inbox(Mutex<HashMap<Key, Arc<Flight>>>);

impl Inbox {
    pub fn submit(
        &self,
        owner: &Activation,
        text: &str,
        opts: &UserInputOptions,
        run: impl FnOnce(Option<&str>) -> Result<TurnOutcome>,
    ) -> Result<TurnOutcome> {
        owner.check()?;
        let Some(id) = opts.msg_id.as_deref() else { return run(None) };
        ensure!(!id.trim().is_empty(), "empty message ID");
        let key = Key {
            epoch: owner.character_activation_epoch,
            channel: opts.route.channel.clone(),
            session: opts.route.session.clone(),
            id: id.to_owned(),
        };
        // Keep original pixels out of the event log. Output transport preferences
        // may change on reconnect and do not change the underlying input.
        let mut hash = blake3::Hasher::new();
        hash.update(&serde_json::to_vec(&json!([
            text, opts.input_kind.as_str(), opts.about, opts.seen,
            opts.attach_camera, opts.attach_screen, opts.visual_requested,
        ]))?);
        for image in &opts.extra_images {
            hash.update(&image.width.to_le_bytes());
            hash.update(&image.height.to_le_bytes());
            hash.update(&image.rgb);
        }
        let content = hash.finalize().to_hex().to_string();
        let flight = {
            let mut flights = self.0.lock();
            let entry = flights.entry(key.clone()).or_insert_with(|| Arc::new(Flight {
                content: content.clone(),
                result: OnceLock::new(),
            }));
            ensure!(entry.content == content, "message ID reused with different content");
            entry.clone()
        };
        let result = flight.result.get_or_init(|| run(Some(&content)).map_err(|e| format!("{e:#}")));
        let mut flights = self.0.lock();
        if flights.get(&key).is_some_and(|f| Arc::ptr_eq(f, &flight)) {
            flights.remove(&key);
        }
        drop(flights);
        owner.check()?;
        result.clone().map_err(anyhow::Error::msg)
    }
}
