//! Compile-time write-boundary provenance & trust types.
//!
//! Replaces downstream SQL tag-and-exclude filters with Rust type-level isolation:
//! - `VerifiedOwnerUtterance` is constructible ONLY via verified desktop or paired/voiceprint
//!   mobile constructors and is the SOLE utterance type accepted by owner memory, `user_profile`,
//!   `preferences`, and `his_pc_control` write paths.
//! - `DeliveredSelfReply` records ONLY actually delivered assistant speech/text (post-barge-in).
//! - `AddonInteraction` represents third-party addon turns (`AppFact` / `UntrustedExternal`) and
//!   is compile-time impossible to pass into owner profile, preference, or `his_pc_control` APIs.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Explicit provenance trust level attached to external/addon sense slots and interactions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrustLevel {
    OwnerDirect,
    AppFact,
    UntrustedExternal,
}

impl Default for TrustLevel {
    fn default() -> Self {
        Self::UntrustedExternal
    }
}

/// Verified local desktop owner input channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DesktopOwnerChannel {
    Text,
    Voice,
    Photo,
}

/// Verified paired/voiceprint mobile owner input channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MobileOwnerChannel {
    PairedText,
    PairedPhoto,
    VoiceprintVerified,
}

/// Canonical verified owner channel discriminator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "origin", content = "kind", rename_all = "snake_case")]
pub enum OwnerChannel {
    Desktop(DesktopOwnerChannel),
    Mobile(MobileOwnerChannel),
}

impl OwnerChannel {
    pub const fn channel_str(self) -> &'static str {
        match self {
            Self::Desktop(DesktopOwnerChannel::Text) => "text",
            Self::Desktop(DesktopOwnerChannel::Voice) => "voice",
            Self::Desktop(DesktopOwnerChannel::Photo) => "desktop",
            Self::Mobile(_) => "mobile",
        }
    }

    pub const fn input_type_str(self) -> &'static str {
        match self {
            Self::Desktop(DesktopOwnerChannel::Text)
            | Self::Mobile(MobileOwnerChannel::PairedText) => "text",
            Self::Desktop(DesktopOwnerChannel::Voice)
            | Self::Mobile(MobileOwnerChannel::VoiceprintVerified) => "voice",
            Self::Desktop(DesktopOwnerChannel::Photo)
            | Self::Mobile(MobileOwnerChannel::PairedPhoto) => "photo",
        }
    }

    pub const fn is_voice(self) -> bool {
        matches!(
            self,
            Self::Desktop(DesktopOwnerChannel::Voice)
                | Self::Mobile(MobileOwnerChannel::VoiceprintVerified)
        )
    }

    pub const fn is_mobile(self) -> bool {
        matches!(self, Self::Mobile(_))
    }
}

/// Sealed owner utterance constructible ONLY from verified desktop or paired/voiceprint mobile inputs.
/// Compile-time impossible to forge from third-party addons, OCR, screen, search, or ambient senses.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifiedOwnerUtterance {
    channel: OwnerChannel,
    session: String,
    text: String,
    at: f64,
    msg_id: Option<String>,
    meta: Map<String, Value>,
}

impl VerifiedOwnerUtterance {
    fn build(
        channel: OwnerChannel,
        session: impl Into<String>,
        text: impl Into<String>,
        at: f64,
    ) -> anyhow::Result<Self> {
        let text = text.into();
        anyhow::ensure!(
            !text.trim().is_empty() && !text.contains('\0'),
            "verified owner utterance text must be non-empty and NUL-free"
        );
        anyhow::ensure!(at.is_finite(), "verified owner utterance timestamp must be finite");
        Ok(Self {
            channel,
            session: session.into(),
            text,
            at,
            msg_id: None,
            meta: Map::new(),
        })
    }

    pub fn from_desktop(
        channel: DesktopOwnerChannel,
        session: impl Into<String>,
        text: impl Into<String>,
        at: f64,
    ) -> anyhow::Result<Self> {
        Self::build(OwnerChannel::Desktop(channel), session, text, at)
    }

    pub fn from_verified_mobile(
        channel: MobileOwnerChannel,
        session: impl Into<String>,
        text: impl Into<String>,
        at: f64,
    ) -> anyhow::Result<Self> {
        Self::build(OwnerChannel::Mobile(channel), session, text, at)
    }

    pub fn with_msg_id(mut self, msg_id: impl Into<String>) -> Self {
        let s = msg_id.into();
        self.msg_id = (!s.trim().is_empty()).then_some(s);
        self
    }

    pub fn with_meta(mut self, meta: Map<String, Value>) -> Self {
        self.meta = meta;
        self
    }

    pub const fn trust(&self) -> TrustLevel {
        TrustLevel::OwnerDirect
    }

    pub const fn channel(&self) -> OwnerChannel {
        self.channel
    }

    pub fn channel_str(&self) -> &'static str {
        self.channel.channel_str()
    }

    pub fn input_type_str(&self) -> &'static str {
        self.channel.input_type_str()
    }

    pub fn session(&self) -> &str {
        &self.session
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub const fn at(&self) -> f64 {
        self.at
    }

    pub fn msg_id(&self) -> Option<&str> {
        self.msg_id.as_deref()
    }

    pub fn meta(&self) -> &Map<String, Value> {
        &self.meta
    }

    /// Builds normalized metadata JSON for storage in the owner dialogue ledger.
    pub fn to_event_meta(&self) -> Map<String, Value> {
        let mut out = self.meta.clone();
        out.insert("channel".into(), Value::String(self.channel_str().to_string()));
        out.insert(
            "input_type".into(),
            Value::String(self.input_type_str().to_string()),
        );
        if !self.session.is_empty() {
            out.insert("session".into(), Value::String(self.session.clone()));
        }
        out.insert("trust".into(), Value::String("owner_direct".to_string()));
        out
    }
}

/// Construction input for `DeliveredSelfReply`.
#[derive(Debug, Clone)]
pub struct DeliveredReplyInput {
    pub turn_id: i64,
    pub channel: String,
    pub session: String,
    pub delivered_text: String,
    pub at: f64,
    pub played_status: String,
    pub follow_beat: bool,
    pub meta: Map<String, Value>,
}

/// Sealed record of her actually delivered reply text (strictly post-barge-in truncation).
#[derive(Debug, Clone, PartialEq)]
pub struct DeliveredSelfReply {
    turn_id: i64,
    channel: String,
    session: String,
    delivered_text: String,
    at: f64,
    played_status: String,
    follow_beat: bool,
    meta: Map<String, Value>,
}

impl DeliveredSelfReply {
    pub fn new(input: DeliveredReplyInput) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !input.delivered_text.trim().is_empty() && !input.delivered_text.contains('\0'),
            "delivered self reply text must be non-empty and NUL-free"
        );
        anyhow::ensure!(input.at.is_finite(), "delivered self reply timestamp must be finite");
        let played = match input.played_status.trim() {
            "full" | "text" | "done" | "partial" => input.played_status.trim().to_string(),
            other => anyhow::bail!("invalid delivered played_status: {other:?}"),
        };
        Ok(Self {
            turn_id: input.turn_id,
            channel: input.channel,
            session: input.session,
            delivered_text: input.delivered_text,
            at: input.at,
            played_status: played,
            follow_beat: input.follow_beat,
            meta: input.meta,
        })
    }

    pub const fn turn_id(&self) -> i64 {
        self.turn_id
    }

    pub fn channel(&self) -> &str {
        &self.channel
    }

    pub fn session(&self) -> &str {
        &self.session
    }

    pub fn delivered_text(&self) -> &str {
        &self.delivered_text
    }

    pub const fn at(&self) -> f64 {
        self.at
    }

    pub fn played_status(&self) -> &str {
        &self.played_status
    }

    pub const fn follow_beat(&self) -> bool {
        self.follow_beat
    }

    pub fn to_event_meta(&self) -> Map<String, Value> {
        let mut out = self.meta.clone();
        out.insert("turn_id".into(), Value::from(self.turn_id));
        if !self.channel.is_empty() {
            out.insert("channel".into(), Value::String(self.channel.clone()));
        }
        if !self.session.is_empty() {
            out.insert("session".into(), Value::String(self.session.clone()));
        }
        out.insert("played".into(), Value::String(self.played_status.clone()));
        if self.follow_beat {
            out.insert("follow_beat".into(), Value::Bool(true));
        }
        out
    }
}

/// Distinct third-party addon turn type (`turn.submit`).
/// Trust is strictly clamped to `AppFact | UntrustedExternal` (NEVER `OwnerDirect`) and is
/// compile-time incompatible with `VerifiedOwnerUtterance` write boundaries.
#[derive(Debug, Clone, PartialEq)]
pub struct AddonInteraction {
    addon_id: String,
    session: String,
    text: String,
    trust: TrustLevel,
    at: f64,
}

impl AddonInteraction {
    pub fn new(
        addon_id: impl Into<String>,
        session: impl Into<String>,
        text: impl Into<String>,
        requested_trust: TrustLevel,
        at: f64,
    ) -> anyhow::Result<Self> {
        let addon_id = addon_id.into();
        let text = text.into();
        anyhow::ensure!(!addon_id.trim().is_empty(), "addon_id must not be empty");
        anyhow::ensure!(
            !text.trim().is_empty() && !text.contains('\0'),
            "addon interaction text must be non-empty and NUL-free"
        );
        anyhow::ensure!(at.is_finite(), "addon interaction timestamp must be finite");
        // Never allow an addon to escalate itself to OwnerDirect.
        let trust = match requested_trust {
            TrustLevel::AppFact => TrustLevel::AppFact,
            TrustLevel::OwnerDirect | TrustLevel::UntrustedExternal => {
                TrustLevel::UntrustedExternal
            }
        };
        Ok(Self {
            addon_id,
            session: session.into(),
            text,
            trust,
            at,
        })
    }

    pub fn addon_id(&self) -> &str {
        &self.addon_id
    }

    pub fn session(&self) -> &str {
        &self.session
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub const fn trust(&self) -> TrustLevel {
        self.trust
    }

    pub const fn at(&self) -> f64 {
        self.at
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addon_interaction_cannot_escalate_to_owner_direct() {
        let addon = AddonInteraction::new(
            "touhou-little-maid",
            "world-1",
            "monster nearby",
            TrustLevel::OwnerDirect,
            100.0,
        )
        .unwrap();
        assert_eq!(addon.trust(), TrustLevel::UntrustedExternal);

        let fact = AddonInteraction::new(
            "touhou-little-maid",
            "world-1",
            "entered village",
            TrustLevel::AppFact,
            101.0,
        )
        .unwrap();
        assert_eq!(fact.trust(), TrustLevel::AppFact);
    }

    #[test]
    fn verified_owner_utterance_and_delivered_reply_validate_inputs() {
        let u = VerifiedOwnerUtterance::from_desktop(
            DesktopOwnerChannel::Voice,
            "desk-1",
            "good morning",
            100.0,
        )
        .unwrap()
        .with_msg_id("m-1");
        assert_eq!(u.trust(), TrustLevel::OwnerDirect);
        assert_eq!(u.channel_str(), "voice");
        assert_eq!(u.input_type_str(), "voice");
        assert_eq!(u.msg_id(), Some("m-1"));
        assert!(VerifiedOwnerUtterance::from_desktop(
            DesktopOwnerChannel::Text,
            "",
            "   ",
            100.0
        )
        .is_err());

        let r = DeliveredSelfReply::new(DeliveredReplyInput {
            turn_id: 7,
            channel: "desktop".into(),
            session: "desk-1".into(),
            delivered_text: "morning!".into(),
            at: 101.0,
            played_status: "full".into(),
            follow_beat: false,
            meta: Map::new(),
        })
        .unwrap();
        assert_eq!(r.delivered_text(), "morning!");
        assert_eq!(r.played_status(), "full");
    }
}
