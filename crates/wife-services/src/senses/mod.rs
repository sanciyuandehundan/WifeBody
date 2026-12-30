//! Layer 2a (`senses`): Plug-and-play sensory input sockets.
//!
//! Strictly acyclic Layer 2a:
//! - Every sense imports ONLY `engines/`, `drivers/`, `senses::world_state`, and `senses::text_sanitize`.
//! - ZERO cross-sense imports (`senses/screen` never imports `senses/camera`, etc.).
//! - ZERO imports of `outputs/`, `mind_loop/`, or `bootstrap`.
//! - Senses NEVER invoke brain turns or mutate audio output directly; they write strictly into
//!   `LiveWorld` (38/38 `SlotId`s) and broadcast zero-copy `SensoryPulse`s.

pub mod ambient;
pub mod camera;
pub mod cerebellum;
pub mod desktop_os;
pub mod game_world;
pub mod inbound;
pub mod mic_voice;
pub mod mobile;
pub mod pc_audio;
pub mod screen;
pub mod spatiotemporal;
pub mod text_sanitize;
pub mod world_state;

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use parking_lot::RwLock;

use crate::models::traits::CapabilityHealth;
use crate::senses::world_state::LiveWorld;

/// Unique identifier for each plug-and-play sensory socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SenseId {
    Screen,
    Camera,
    MicVoice,
    PcAudio,
    Ambient,
    DesktopOs,
    Mobile,
    GameWorld,
}

impl SenseId {
    pub const fn health_key(self) -> &'static str {
        match self {
            Self::Screen => "sense.screen",
            Self::Camera => "sense.camera",
            Self::MicVoice => "sense.mic_voice",
            Self::PcAudio => "sense.pc_audio",
            Self::Ambient => "sense.ambient",
            Self::DesktopOs => "sense.desktop_os",
            Self::Mobile => "sense.mobile",
            Self::GameWorld => "sense.game_world",
        }
    }
}

/// Plug-and-play input socket contract implemented by every sense module.
pub trait SenseSocket: Send + Sync {
    fn id(&self) -> SenseId;
    fn name(&self) -> &'static str;
    fn health(&self) -> CapabilityHealth;
    fn start(&self) -> Result<()>;
    fn stop(&self);
}

/// Hot-pluggable registry managing independent sensory sockets.
/// Unplugging any single sense marks its health `CapabilityHealth::Unavailable` in `LiveWorld`
/// while leaving all remaining senses and the living mind completely operational.
pub struct SenseRegistry {
    world: Arc<LiveWorld>,
    sockets: RwLock<HashMap<SenseId, Arc<dyn SenseSocket>>>,
}

impl SenseRegistry {
    pub fn new(world: Arc<LiveWorld>) -> Self {
        Self {
            world,
            sockets: RwLock::new(HashMap::new()),
        }
    }

    pub fn plug(&self, socket: Arc<dyn SenseSocket>) {
        let id = socket.id();
        self.world.set_health(id.health_key(), socket.health());
        self.sockets.write().insert(id, socket);
    }

    pub fn unplug(&self, id: SenseId, reason: impl Into<String>) -> bool {
        let removed = self.sockets.write().remove(&id);
        if let Some(sock) = removed {
            sock.stop();
            self.world
                .set_health(id.health_key(), CapabilityHealth::unavailable(reason));
            true
        } else {
            self.world
                .set_health(id.health_key(), CapabilityHealth::unavailable(reason));
            false
        }
    }

    pub fn start_all(&self) -> Vec<(SenseId, Result<()>)> {
        let list: Vec<(SenseId, Arc<dyn SenseSocket>)> = self
            .sockets
            .read()
            .iter()
            .map(|(k, v)| (*k, Arc::clone(v)))
            .collect();
        let mut results = Vec::with_capacity(list.len());
        for (id, sock) in list {
            let res = sock.start();
            self.world.set_health(id.health_key(), sock.health());
            results.push((id, res));
        }
        results
    }

    pub fn stop_all(&self) {
        let list: Vec<Arc<dyn SenseSocket>> = self.sockets.read().values().cloned().collect();
        for sock in list {
            sock.stop();
        }
    }

    pub fn health_report(&self) -> HashMap<SenseId, CapabilityHealth> {
        self.sockets
            .read()
            .iter()
            .map(|(k, v)| (*k, v.health()))
            .collect()
    }
}
