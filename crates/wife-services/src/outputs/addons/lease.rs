//! Layer 2b (`outputs/addons/lease`): Exclusive microphone listen-lease arbitration.

use parking_lot::RwLock;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct LeaseHolder {
    pub peer_id: u64,
    pub addon_id: String,
    pub has_target: bool,
    pub expires_at: Instant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LeaseOutcome {
    Acquired,
    Renewed,
    Released,
    Denied {
        holder_addon_id: String,
        remaining_ms: u64,
    },
}

impl LeaseOutcome {
    pub fn granted(&self) -> bool {
        matches!(self, Self::Acquired | Self::Renewed)
    }
}

/// Exclusive audio/microphone input lease preventing add-ons and host from competing.
pub struct ListenLease {
    holder: RwLock<Option<LeaseHolder>>,
}

impl Default for ListenLease {
    fn default() -> Self {
        Self::new()
    }
}

impl ListenLease {
    pub fn new() -> Self {
        Self {
            holder: RwLock::new(None),
        }
    }

    /// Acquires or renews the exclusive lease for `peer_id`.
    /// Rejects competing peers while an unexpired lease is held by another peer.
    pub fn acquire(
        &self,
        peer_id: u64,
        addon_id: &str,
        ttl: Duration,
        has_target: bool,
    ) -> LeaseOutcome {
        let now = Instant::now();
        let mut guard = self.holder.write();
        if let Some(cur) = guard.as_ref() {
            if now >= cur.expires_at {
                *guard = None;
            }
        }
        if !has_target {
            if guard.as_ref().map(|h| h.peer_id) == Some(peer_id) {
                *guard = None;
            }
            return LeaseOutcome::Released;
        }
        match guard.as_mut() {
            None => {
                *guard = Some(LeaseHolder {
                    peer_id,
                    addon_id: addon_id.to_string(),
                    has_target: true,
                    expires_at: now + ttl,
                });
                LeaseOutcome::Acquired
            }
            Some(cur) if cur.peer_id == peer_id => {
                cur.expires_at = now + ttl;
                cur.has_target = true;
                LeaseOutcome::Renewed
            }
            Some(cur) => {
                let remaining_ms = cur.expires_at.saturating_duration_since(now).as_millis() as u64;
                LeaseOutcome::Denied {
                    holder_addon_id: cur.addon_id.clone(),
                    remaining_ms,
                }
            }
        }
    }

    pub fn renew(&self, peer_id: u64, ttl: Duration) -> bool {
        let now = Instant::now();
        let mut guard = self.holder.write();
        if let Some(cur) = guard.as_mut() {
            if now >= cur.expires_at {
                *guard = None;
                return false;
            }
            if cur.peer_id == peer_id {
                cur.expires_at = now + ttl;
                return true;
            }
        }
        false
    }

    pub fn release(&self, peer_id: u64) -> bool {
        let mut guard = self.holder.write();
        if guard.as_ref().map(|h| h.peer_id) == Some(peer_id) {
            *guard = None;
            true
        } else {
            false
        }
    }

    /// Reclaims an expired lease and returns `true` if one was cleaned up.
    pub fn reclaim_if_expired(&self) -> bool {
        let mut guard = self.holder.write();
        if let Some(cur) = guard.as_ref() {
            if Instant::now() >= cur.expires_at {
                *guard = None;
                return true;
            }
        }
        false
    }

    pub fn current_holder(&self) -> Option<LeaseHolder> {
        let now = Instant::now();
        let mut guard = self.holder.write();
        if let Some(cur) = guard.as_ref() {
            if now >= cur.expires_at {
                *guard = None;
                return None;
            }
            return Some(cur.clone());
        }
        None
    }

    pub fn is_held(&self) -> bool {
        self.current_holder().is_some()
    }

    pub fn holder_peer_id(&self) -> Option<u64> {
        self.current_holder().map(|h| h.peer_id)
    }

    /// Returns `true` when an active add-on holds the mic/ASR lease so desktop mic yields.
    pub fn host_mic_blocked(&self) -> bool {
        self.is_held()
    }
}
