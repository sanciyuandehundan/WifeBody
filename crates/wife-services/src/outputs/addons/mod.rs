//! Layer 2b (`outputs/addons`): Modular Addon Wire Protocol v2 WebSocket gateway & transport layer.
//!
//! Strictly acyclic Layer 2b:
//! - ZERO `Weak<ConversationCoordinator>`, ZERO `Weak<PerceptionWatcher>`, ZERO `ContinuousMind`,
//!   ZERO `runtime::*`, ZERO `vision::*`, ZERO cross-output imports.
//! - Talks to Layer 2a/3 strictly through the narrow `InboundSenseSink` trait.
//! - NEVER returns fake `{"accepted": true}` on dropped camera/voice/photo/voiceprint RPCs:
//!   returns explicit `503` whenever the inbound sink or required capability is unavailable.

pub mod actions;
pub mod auth;
pub mod frame;
pub mod lease;
pub mod process_mgr;
pub mod ws_server;

pub use actions::*;
pub use auth::*;
pub use frame::*;
pub use lease::*;
pub use process_mgr::*;
pub use ws_server::*;

pub use crate::senses::inbound::{
    ExpressionSnapshot, InboundSenseSink, MobileAudioUplinkChunk, SpatialAudioMeta,
};
