use crate::core_types::protocol::{task_object, RUNAWAY_MAX_CHARS};
use crate::core_types::slots::SlotId;
use crate::core_types::spec::MindSpec;
use crate::storage::db::{CommitEpisodicArchiveRow, Database};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use wife_i18n::Lang;

#[derive(Debug, Clone)]
pub struct HistoryTurnInput {
    pub event_id: Option<i64>,
    pub ts: f64,
    pub user_msg_content: String,
    pub assistant_raw_json: String,
    pub memory_ids: Vec<i64>,
    pub approx_tokens: usize,
    pub is_topic_boundary: bool,
    pub is_epoch_head: bool,
}

#[derive(Debug, Clone)]
pub struct StageArchiveInput {
    pub cut_index: usize,
    pub bridge_text: String,
    pub entities: Vec<String>,
    pub open_threads: Vec<String>,
    pub embedded_ok: bool,
    pub now: f64,
}

/// Context window tier governing soft/hard watermarks and retained recent history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextTier {
    /// Daily 131K main slot: soft 72K, hard 96K, keep ~48K recent raw turns.
    Daily131K,
    /// Game 32K main slot: soft 18K, hard 24K, keep ~12K recent raw turns.
    Game32K,
}

impl ContextTier {
    pub fn from_n_ctx(n_ctx: usize) -> Self {
        if n_ctx >= 64_000 {
            Self::Daily131K
        } else {
            Self::Game32K
        }
    }

    pub const fn soft_watermark(self) -> usize {
        match self {
            Self::Daily131K => 72_000,
            Self::Game32K => 18_000,
        }
    }

    pub const fn hard_watermark(self) -> usize {
        match self {
            Self::Daily131K => 96_000,
            Self::Game32K => 24_000,
        }
    }

    pub const fn keep_recent_budget(self) -> usize {
        match self {
            Self::Daily131K => 48_000,
            Self::Game32K => 12_000,
        }
    }
}

/// One immutable append-only historical turn in L4.
/// Preserves the exact sensory delta/snapshot, recalled memories, his raw utterance (`his_lang`),
/// and her raw JSON response (`her_lang`) as emitted at that turn so the KV prefix stays byte-stable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoryTurn {
    pub event_id: Option<i64>,
    pub ts: f64,
    pub user_msg_content: String,
    pub assistant_raw_json: String,
    #[serde(default)]
    pub memory_ids: Vec<i64>,
    #[serde(default)]
    pub approx_tokens: usize,
    #[serde(default)]
    pub is_topic_boundary: bool,
    #[serde(default)]
    pub is_epoch_head: bool,
}

impl HistoryTurn {
    pub fn new(input: HistoryTurnInput) -> Self {
        Self {
            event_id: input.event_id,
            ts: input.ts,
            user_msg_content: input.user_msg_content,
            assistant_raw_json: input.assistant_raw_json,
            memory_ids: input.memory_ids,
            approx_tokens: input.approx_tokens,
            is_topic_boundary: input.is_topic_boundary,
            is_epoch_head: input.is_epoch_head,
        }
    }

    pub fn messages(&self) -> [(String, String); 2] {
        [
            ("user".to_string(), self.user_msg_content.clone()),
            ("assistant".to_string(), self.assistant_raw_json.clone()),
        ]
    }
}

/// Staged background archive produced on Slot 1 after hitting the soft watermark.
/// Trimming L4 is strictly forbidden until `archived_ready == true`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingArchive {
    pub cut_index: usize,
    pub bridge_text: String,
    pub entities: Vec<String>,
    pub open_threads: Vec<String>,
    pub embedded_ok: bool,
    pub archived_ready: bool,
    pub created_at: f64,
    pub cut_event_id: Option<i64>,
}

/// Why an epoch bump occurred.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpochBumpReason {
    SlideIdle,
    SlideHardWatermark,
    CapabilityChanged,
    L3BackgroundChanged,
    CharacterSwitched,
    DayRolled,
}

/// Four-layer zero-amnesia sliding archival state machine managing L3/L4/L5 stability.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextEpochState {
    pub epoch_id: u64,
    #[serde(default)]
    pub session: String,
    pub tier: ContextTier,
    pub episodic_bridge: String,
    pub turns: Vec<HistoryTurn>,
    pub emitted_slot_revisions: Vec<u64>,
    pub injected_memory_ids: HashSet<i64>,
    pub pending_archive: Option<PendingArchive>,
    pub needs_full_snapshot: bool,
    pub last_capabilities_hash: u64,
    pub last_l3_hash: u64,
    pub last_her_lang: Lang,
    pub last_day_key: String,
    pub last_bump_reason: Option<EpochBumpReason>,
}

impl Default for ContextEpochState {
    fn default() -> Self {
        Self::new(ContextTier::Daily131K, Lang::Zh, String::new())
    }
}

impl ContextEpochState {
    pub fn new(tier: ContextTier, her_lang: Lang, day_key: String) -> Self {
        Self {
            epoch_id: 1,
            session: String::new(),
            tier,
            episodic_bridge: String::new(),
            turns: Vec::new(),
            emitted_slot_revisions: vec![0; SlotId::ALL.len()],
            injected_memory_ids: HashSet::new(),
            pending_archive: None,
            needs_full_snapshot: true,
            last_capabilities_hash: 0,
            last_l3_hash: 0,
            last_her_lang: her_lang,
            last_day_key: day_key,
            last_bump_reason: None,
        }
    }

    pub fn from_n_ctx(n_ctx: usize, her_lang: Lang, day_key: String) -> Self {
        Self::new(ContextTier::from_n_ctx(n_ctx), her_lang, day_key)
    }

    pub fn set_tier_for_n_ctx(&mut self, n_ctx: usize) {
        self.tier = ContextTier::from_n_ctx(n_ctx);
    }

    pub fn total_history_tokens(&self) -> usize {
        self.turns.iter().map(|t| t.approx_tokens).sum()
    }

    pub fn current_prefix_tokens(&self, system_tokens: usize, current_user_tokens: usize) -> usize {
        system_tokens + self.total_history_tokens() + current_user_tokens
    }

    pub fn should_prepare_archive(&self, current_tokens: usize) -> bool {
        self.pending_archive.is_none()
            && current_tokens >= self.tier.soft_watermark()
            && self.turns.len() >= 2
    }

    pub fn should_hard_bump(&self, current_tokens: usize) -> bool {
        current_tokens >= self.tier.hard_watermark()
    }

    /// Selects a natural topic/silence boundary that preserves at least `keep_recent_budget()`
    /// tokens of verbatim recent turns whenever possible. Returns `None` if there is nothing safe
    /// to trim yet.
    pub fn select_natural_cut_index(&self, silence_gap_secs: f64) -> Option<usize> {
        if self.turns.len() < 2 {
            return None;
        }
        let keep_budget = self.tier.keep_recent_budget();
        let mut suffix_tokens = 0usize;
        let mut max_cut = 0usize;
        for (idx, turn) in self.turns.iter().enumerate().rev() {
            suffix_tokens += turn.approx_tokens;
            if suffix_tokens >= keep_budget {
                max_cut = idx;
                break;
            }
        }
        if max_cut == 0 {
            return None;
        }

        // Prefer the latest natural topic/silence boundary within `1..=max_cut`.
        for idx in (1..=max_cut).rev() {
            let prev = &self.turns[idx - 1];
            let curr = &self.turns[idx];
            if curr.is_topic_boundary || (curr.ts - prev.ts) >= silence_gap_secs {
                return Some(idx);
            }
        }

        // Fall back to `max_cut` only when no explicit boundary existed in the older window.
        Some(max_cut)
    }

    /// Slice of historical turns scheduled to be condensed into `episodic_bridge` + memories.
    pub fn slice_for_archive(&self, cut_index: usize) -> &[HistoryTurn] {
        let end = cut_index.min(self.turns.len());
        &self.turns[..end]
    }

    /// Stage the result of Slot 1 background condensation.
    /// `archived_ready` becomes `true` ONLY after embeddings/memories are persisted and the
    /// bridge text is non-empty.
    pub fn stage_archive_ready(&mut self, input: StageArchiveInput) -> bool {
        let clamped_cut = input.cut_index.min(self.turns.len());
        if clamped_cut == 0 {
            return false;
        }
        let trimmed = input.bridge_text.trim().to_string();
        let ready = input.embedded_ok && !trimmed.is_empty();
        if !ready || input.cut_index != clamped_cut || clamped_cut == self.turns.len() {
            return false;
        }
        let cut_event_id = self.turns[clamped_cut - 1].event_id;
        self.pending_archive = Some(PendingArchive {
            cut_index: clamped_cut,
            bridge_text: trimmed,
            entities: input.entities,
            open_threads: input.open_threads,
            embedded_ok: input.embedded_ok,
            archived_ready: ready,
            created_at: input.now,
            cut_event_id,
        });
        ready
    }

    pub fn has_ready_pending_archive(&self) -> bool {
        self.pending_archive.as_ref().is_some_and(|p| p.archived_ready)
    }

    /// Bounds `episodic_bridge` length deterministically via `MindSpec` segment & char limits
    /// so repeated epoch slides never bloat L3 unboundedly.
    pub fn compact_episodic_bridge(&mut self) {
        let spec = &MindSpec::global().epoch;
        let max_segs = spec.max_episodic_bridge_segments.max(1);
        let max_chars = spec.max_episodic_bridge_chars.max(200);
        let mut segs: Vec<&str> = self
            .episodic_bridge
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if segs.len() > max_segs {
            let keep_from = segs.len() - max_segs;
            segs = segs[keep_from..].to_vec();
        }
        while segs.len() > 1 {
            let total: usize = segs.iter().map(|s| s.chars().count() + 1).sum();
            if total <= max_chars {
                break;
            }
            segs.remove(0);
        }
        let mut joined = segs.join("\n");
        if joined.chars().count() > max_chars {
            let total = joined.chars().count();
            joined = joined.chars().skip(total - max_chars).collect();
        }
        self.episodic_bridge = joined;
    }

    /// Cross-device session handoff (desktop <-> mobile) preserving recent verbatim turns and
    /// `episodic_bridge` continuity instead of wiping to a blank epoch.
    pub fn handoff_session(&mut self, new_session: &str, n_ctx: usize) {
        let trimmed = new_session.trim();
        if trimmed.is_empty() {
            return;
        }
        self.set_tier_for_n_ctx(n_ctx);
        if !self.session.is_empty() && self.session != trimmed {
            self.epoch_id = self.epoch_id.saturating_add(1);
            self.emitted_slot_revisions.fill(0);
            self.needs_full_snapshot = true;
        }
        self.session = trimmed.to_string();
    }

    /// Session handoff with DB provenance check: preserves conversational turns and
    /// `episodic_bridge` across sessions while scoping photo-bearing turns strictly to their
    /// original session so raw photo perception evidence never leaks across distinct sessions.
    pub fn handoff_session_with_db(&mut self, db: &Database, new_session: &str, n_ctx: usize) {
        let trimmed = new_session.trim();
        if trimmed.is_empty() {
            return;
        }
        let changed = !self.session.is_empty() && self.session != trimmed;
        self.handoff_session(trimmed, n_ctx);
        if changed {
            self.turns.retain(|turn| {
                let Some(eid) = turn.event_id else {
                    return true;
                };
                let Some(ev) = db.event(eid) else {
                    return true;
                };
                ev.meta["input_type"].as_str() != Some("photo")
            });
            self.injected_memory_ids = self
                .turns
                .iter()
                .flat_map(|t| t.memory_ids.iter().copied())
                .collect();
        }
    }

    /// Persist this epoch state and newly archived bridge row atomically to SQLite.
    pub fn commit_archive_to_db(
        &self,
        db: &Database,
        pending: &PendingArchive,
        epoch_id: u64,
        her_lang: &str,
    ) -> anyhow::Result<()> {
        let serialized = serde_json::to_string(self)?;
        db.commit_episodic_archive(&CommitEpisodicArchiveRow {
            epoch_state_json: &serialized,
            epoch_id,
            her_lang,
            bridge_text: &pending.bridge_text,
            entities: &pending.entities,
            open_threads: &pending.open_threads,
            cut_event_id: pending.cut_event_id,
            now: pending.created_at,
        })
    }

    /// Attempts to commit any staged `PendingArchive` on subsequent idle/watermark turns and
    /// persists the committed bridge atomically so staged archives never stall permanently.
    pub fn try_commit_pending_to_db(
        &mut self,
        db: &Database,
        idle_now: bool,
        current_tokens: usize,
    ) -> Option<EpochBumpReason> {
        let staged = self.pending_archive.clone()?;
        if !staged.archived_ready {
            return None;
        }
        let old_epoch_id = self.epoch_id;
        let her_lang = self.last_her_lang;
        let mut next = self.clone();
        let reason = next.try_commit_epoch_bump(idle_now, current_tokens)?;
        if next.commit_archive_to_db(db, &staged, old_epoch_id, her_lang.code()).is_ok() {
            *self = next;
            Some(reason)
        } else {
            None
        }
    }

    /// Discard a failed/stale staged archive without trimming any live history.
    pub fn clear_pending_archive(&mut self) {
        self.pending_archive = None;
    }

    /// Attempt to commit a pending archive and bump the epoch.
    /// Never trims history unless `pending.archived_ready == true`.
    pub fn try_commit_epoch_bump(
        &mut self,
        idle_now: bool,
        current_tokens: usize,
    ) -> Option<EpochBumpReason> {
        let pending = self.pending_archive.as_ref()?;
        if !pending.archived_ready {
            return None;
        }
        let hard = self.should_hard_bump(current_tokens);
        if !idle_now && !hard {
            return None;
        }
        let pending = self.pending_archive.take()?;
        let cut = pending.cut_index.min(self.turns.len());
        if cut > 0 {
            self.turns.drain(..cut);
        }
        if !pending.bridge_text.is_empty() {
            if self.episodic_bridge.is_empty() {
                self.episodic_bridge = pending.bridge_text;
            } else {
                self.episodic_bridge.push('\n');
                self.episodic_bridge.push_str(&pending.bridge_text);
            }
            self.compact_episodic_bridge();
        }
        let reason = if hard {
            EpochBumpReason::SlideHardWatermark
        } else {
            EpochBumpReason::SlideIdle
        };
        self.perform_bump_reset(reason);
        Some(reason)
    }

    /// Check the other three bump triggers:
    /// 1) Capability/carrier change (L2 changed)
    /// 2) Long-term profile reflection update or day rollover (L3 changed)
    /// 3) Character switch (`her_lang` changed)
    pub fn check_external_bump(
        &mut self,
        capabilities_hash: u64,
        l3_hash: u64,
        her_lang: Lang,
        day_key: &str,
    ) -> Option<EpochBumpReason> {
        let first_init = self.last_capabilities_hash == 0 && self.last_l3_hash == 0 && self.turns.is_empty() && self.last_her_lang == her_lang;
        if first_init {
            self.last_capabilities_hash = capabilities_hash;
            self.last_l3_hash = l3_hash;
            self.last_her_lang = her_lang;
            self.last_day_key = day_key.to_string();
            return None;
        }

        // Day rollover updates `last_day_key` silently without invalidating KV cache
        // (L3 does not embed the date; L5 `[time]` anchor already signals the new calendar day).
        if self.last_day_key != day_key {
            self.last_day_key = day_key.to_string();
        }

        let reason = if self.last_her_lang != her_lang {
            Some(EpochBumpReason::CharacterSwitched)
        } else if self.last_capabilities_hash != capabilities_hash {
            Some(EpochBumpReason::CapabilityChanged)
        } else if self.last_l3_hash != l3_hash {
            Some(EpochBumpReason::L3BackgroundChanged)
        } else {
            None
        };

        if let Some(r) = reason {
            let old_lang = self.last_her_lang;
            self.last_capabilities_hash = capabilities_hash;
            self.last_l3_hash = l3_hash;
            self.last_her_lang = her_lang;
            self.last_day_key = day_key.to_string();
            if old_lang != her_lang {
                self.episodic_bridge.clear();
                self.turns.clear();
                self.pending_archive = None;
            }
            self.perform_bump_reset(r);
        }
        reason
    }

    fn perform_bump_reset(&mut self, reason: EpochBumpReason) {
        self.epoch_id = self.epoch_id.saturating_add(1);
        self.emitted_slot_revisions.fill(0);
        self.injected_memory_ids = self.turns.iter()
            .flat_map(|t| t.memory_ids.iter().copied()).collect();
        self.needs_full_snapshot = true;
        self.last_bump_reason = Some(reason);
    }

    pub fn last_emitted_rev(&self, slot: SlotId) -> u64 {
        self.emitted_slot_revisions
            .get(slot as usize)
            .copied()
            .unwrap_or(0)
    }

    pub fn record_emitted_rev(&mut self, slot: SlotId, rev: u64) {
        let idx = slot as usize;
        if idx >= self.emitted_slot_revisions.len() {
            self.emitted_slot_revisions.resize(idx + 1, 0);
        }
        if rev > self.emitted_slot_revisions[idx] {
            self.emitted_slot_revisions[idx] = rev;
        }
    }

    pub fn mark_memories_injected(&mut self, ids: &[i64]) {
        for &id in ids {
            self.injected_memory_ids.insert(id);
        }
    }

    pub fn filter_uninjected_memory_ids(&self, candidates: &[i64]) -> Vec<i64> {
        candidates
            .iter()
            .copied()
            .filter(|id| !self.injected_memory_ids.contains(id))
            .collect()
    }

    pub fn append_turn(&mut self, turn: HistoryTurn) {
        self.mark_memories_injected(&turn.memory_ids);
        self.needs_full_snapshot = false;
        self.turns.push(turn);
    }

    pub fn load_from_db(db: &Database, tier: ContextTier, her_lang: Lang, day_key: String) -> Self {
        let Some(val) = db.get_kv("context_epoch_state") else {
            let mut s = Self::new(tier, her_lang, day_key);
            if let Some(bridge) = db.latest_episodic_bridge(her_lang.code()) {
                s.episodic_bridge = bridge;
            }
            return s;
        };
        serde_json::from_value::<Self>(val)
            .map(|mut s| {
                s.tier = tier;
                // Sensor revisions are process-local. Never compare them across hub lifetimes.
                s.emitted_slot_revisions = vec![0; SlotId::ALL.len()];
                s.needs_full_snapshot = true;
                s.try_commit_epoch_bump(true, 0);
                s
            })
            .unwrap_or_else(|_| Self::new(tier, her_lang, day_key))
    }

    pub fn save_to_db(&self, db: &Database) {
        if let Ok(val) = serde_json::to_value(self) {
            db.set_kv("context_epoch_state", &val);
        }
    }

    pub fn l4_messages(&self) -> Vec<(String, String)> {
        let mut out = Vec::with_capacity(self.turns.len() * 2);
        for turn in &self.turns {
            out.push(("user".to_string(), turn.user_msg_content.clone()));
            out.push(("assistant".to_string(), turn.assistant_raw_json.clone()));
        }
        out
    }

    /// Parse structured JSON returned by the `episodic_bridge` Slot 1 prompt.
    pub fn parse_bridge_response(raw: &str) -> Option<(String, Vec<String>, Vec<String>)> {
        let obj: Value = task_object(raw)?;
        let bridge = obj.get("bridge")?.as_str()?.trim().to_string();
        if bridge.is_empty() {
            return None;
        }
        if obj.as_object()?.len() != 3 {
            return None;
        }
        let strings = |key: &str| -> Option<Vec<String>> {
            obj.get(key)?.as_array()?.iter().map(|v| v.as_str().map(str::trim))
                .collect::<Option<Vec<_>>>().map(|values| values.into_iter()
                    .filter(|s| !s.is_empty()).map(str::to_owned).collect())
        };
        let entities = strings("entities")?;
        let open_threads = strings("open_threads")?;
        Some((bridge, entities, open_threads))
    }

    pub fn bridge_json_schema() -> Value {
        serde_json::json!({
            "type": "object",
            "required": ["bridge", "entities", "open_threads"],
            "additionalProperties": false,
            "properties": {
                "bridge": { "type": "string", "minLength": 1, "maxLength": RUNAWAY_MAX_CHARS },
                "entities": { "type": "array", "items": { "type": "string" } },
                "open_threads": { "type": "array", "items": { "type": "string" } }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_turn(ev: i64, ts: f64, mem_ids: Vec<i64>, tokens: usize, boundary: bool) -> HistoryTurn {
        HistoryTurn::new(HistoryTurnInput {
            event_id: Some(ev),
            ts,
            user_msg_content: format!("U{ev}"),
            assistant_raw_json: format!(r#"{{"inner_thought":"t{ev}","reply":"r{ev}"}}"#),
            memory_ids: mem_ids,
            approx_tokens: tokens,
            is_topic_boundary: boundary,
            is_epoch_head: false,
        })
    }

    #[test]
    fn zero_amnesia_sliding_archive_and_instant_recall_reset() {
        let mut st = ContextEpochState::new(ContextTier::Game32K, Lang::Zh, "2026-12-23".into());
        assert_eq!(st.tier.soft_watermark(), 18_000);
        assert_eq!(st.tier.hard_watermark(), 24_000);
        assert_eq!(st.tier.keep_recent_budget(), 12_000);

        // 7 turns * 3000 = 21K (above 18K soft, below 24K hard)
        st.append_turn(mk_turn(1, 100.0, vec![101], 3_000, false));
        st.append_turn(mk_turn(2, 120.0, vec![102], 3_000, false));
        st.append_turn(mk_turn(3, 900.0, vec![103], 3_000, true));
        st.append_turn(mk_turn(4, 920.0, vec![104], 3_000, false));
        st.append_turn(mk_turn(5, 940.0, vec![105], 3_000, false));
        st.append_turn(mk_turn(6, 960.0, vec![106], 3_000, false));
        st.append_turn(mk_turn(7, 980.0, vec![107], 3_000, false));
        st.record_emitted_rev(SlotId::FgWindow, 5);

        let total = st.current_prefix_tokens(500, 100);
        assert!(st.should_prepare_archive(total));
        assert!(st.injected_memory_ids.contains(&101));

        let cut = st.select_natural_cut_index(300.0).expect("must pick boundary");
        assert_eq!(cut, 2, "must prefer the topic/silence boundary before turn 3");

        // Before embeddings finish, trimming is strictly forbidden.
        assert!(!st.stage_archive_ready(StageArchiveInput {
            cut_index: cut,
            bridge_text: "early bridge".into(),
            entities: vec![],
            open_threads: vec![],
            embedded_ok: false,
            now: 1000.0,
        }));
        assert!(st.try_commit_epoch_bump(true, total).is_none());
        assert_eq!(st.turns.len(), 7);

        // Once bridge + embeddings succeed, idle commit slides L4 cleanly.
        assert!(st.stage_archive_ready(StageArchiveInput {
            cut_index: cut,
            bridge_text: "early bridge summary".into(),
            entities: vec!["EldenRing".into()],
            open_threads: vec!["watch ep13".into()],
            embedded_ok: true,
            now: 1001.0,
        }));
        // Not idle and below hard watermark: stays staged without cutting hot conversation.
        assert!(st.try_commit_epoch_bump(false, total).is_none());
        assert_eq!(st.turns.len(), 7);

        let reason = st.try_commit_epoch_bump(true, total).expect("idle commit");
        assert_eq!(reason, EpochBumpReason::SlideIdle);
        assert_eq!(st.epoch_id, 2);
        assert_eq!(st.episodic_bridge, "early bridge summary");
        assert_eq!(st.turns.len(), 5);
        assert_eq!(st.turns[0].event_id, Some(3));
        assert!(st.needs_full_snapshot);
        assert_eq!(st.last_emitted_rev(SlotId::FgWindow), 0);
        // Slid-out memory 101 is immediately recallable again in L5.
        assert_eq!(st.injected_memory_ids, HashSet::from([103, 104, 105, 106, 107]));
        assert_eq!(st.filter_uninjected_memory_ids(&[101, 102, 103]), vec![101, 102]);
        st.check_external_bump(1, 2, Lang::Zh, "2026-12-23");
        // Day rollover updates day key silently without spuriously invalidating KV cache.
        assert_eq!(st.check_external_bump(1, 2, Lang::Zh, "2026-12-24"), None);
        assert_eq!(st.last_day_key, "2026-12-24");
        assert_eq!(st.turns.len(), 5);
        assert_eq!(st.episodic_bridge, "early bridge summary");
    }

    #[test]
    fn failed_archive_is_retryable_and_malformed_bridge_cannot_trim() {
        let mut st = ContextEpochState::default();
        for id in 1..=4 {
            st.append_turn(mk_turn(id, id as f64, vec![], 24_000, false));
        }
        assert_eq!(st.select_natural_cut_index(300.), Some(2));
        assert!(!st.stage_archive_ready(StageArchiveInput {
            cut_index: 2,
            bridge_text: "x".into(),
            entities: vec![],
            open_threads: vec![],
            embedded_ok: false,
            now: 1.,
        }));
        assert!(st.should_prepare_archive(96_000));
        for raw in [r#"{"bridge":"x"}"#, r#"{"bridge":"x","entities":[2],"open_threads":[]}"#,
                    r#"{"bridge":"x","entities":[],"open_threads":[],"extra":0}"#] {
            assert!(ContextEpochState::parse_bridge_response(raw).is_none());
        }
    }

    #[test]
    fn real_local_three_characters_and_dbs_load_safely() {
        for hl in ["zh", "ja", "en"] {
            let db = Database::open(":memory:").unwrap();
            db.add_event("user", "hello", "user", Some(100.0), serde_json::Map::new()).unwrap();
            let ev_count: i64 = db.with_conn(|c| {
                c.query_row("SELECT COUNT(*) FROM events", [], |r| r.get(0)).unwrap()
            });
            assert_eq!(ev_count, 1, "in-memory DB for {hl} must persist events");
            let _ = db.active_preferences();
            let _ = db.latest_episodic_bridge(hl);
        }
    }
}
