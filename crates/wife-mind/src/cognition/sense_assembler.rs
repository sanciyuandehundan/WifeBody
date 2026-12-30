//! Assembler 1 (`SenseAssembler`): blind strict-order iterator over `SENSE_LIST`.
//!
//! Architectural invariant:
//! - Iterates strictly in compile-time `SENSE_LIST` order (never inverts).
//! - ZERO per-sense `if slot.id == ...` or `match slot.id` branches.
//! - Each slot in `SenseSlotStore` owns its own ON payload, OFF anti-hallucination vs empty
//!   policy, `TurnScopedOn` lifecycle, and declarative `suppressed_by` rule.

use crate::core_types::capability::{BodyCapabilityGate, CarrierMode};
use crate::core_types::slots::{
    RenderMode, SenseSlot, SenseSlotId, SenseSlotSpec, SenseSlotStore, SlotRenderQuery, SENSE_LIST,
};
use std::collections::{HashMap, HashSet};
use wife_i18n::{HerLocale, PromptKey, PromptText};

/// Inputs governing one L5 sense-block assembly pass.
#[derive(Debug, Clone)]
pub struct SenseAssembleRequest<'a> {
    pub now: f64,
    pub mode: RenderMode,
    pub last_revisions: &'a HashMap<SenseSlotId, u64>,
    /// Optional salience allowlist provided by `ExternalAttention`.
    /// When `None`, every slot is eligible. When `Some(allowed)`, essential slots and OFF
    /// anti-hallucination slots are always included alongside slots present in `allowed`.
    pub foreground_allowlist: Option<&'a HashSet<SenseSlotId>>,
}

impl<'a> SenseAssembleRequest<'a> {
    pub fn full_epoch_head(now: f64, last_revisions: &'a HashMap<SenseSlotId, u64>) -> Self {
        Self {
            now,
            mode: RenderMode::FullEpochHead,
            last_revisions,
            foreground_allowlist: None,
        }
    }

    pub fn delta(now: f64, last_revisions: &'a HashMap<SenseSlotId, u64>) -> Self {
        Self {
            now,
            mode: RenderMode::Delta,
            last_revisions,
            foreground_allowlist: None,
        }
    }

    pub fn with_allowlist(mut self, allowlist: &'a HashSet<SenseSlotId>) -> Self {
        self.foreground_allowlist = Some(allowlist);
        self
    }

    pub fn allows_slot(&self, spec: &SenseSlotSpec, slot: &SenseSlot) -> bool {
        let Some(allowed) = self.foreground_allowlist else {
            return true;
        };
        if spec.essential || (slot.is_off() && slot.has_anti_hallucination()) {
            return true;
        }
        allowed.contains(&spec.id)
    }

    pub fn last_rev(&self, id: SenseSlotId) -> u64 {
        self.last_revisions.get(&id).copied().unwrap_or(0)
    }
}

/// Sealed output produced ONLY by Assembler 1 (`SenseAssembler`) inside `sense_assembler.rs`.
/// Private fields prevent any caller outside `sense_assembler.rs` from forging sensory lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssembledSenseBlock {
    lines: Vec<String>,
    emitted_revisions: Vec<(SenseSlotId, u64)>,
    anchor_pairs: Vec<String>,
}

impl AssembledSenseBlock {
    pub fn lines(&self) -> &[String] {
        &self.lines
    }

    pub fn emitted_revisions(&self) -> &[(SenseSlotId, u64)] {
        &self.emitted_revisions
    }

    pub fn anchor_pairs(&self) -> &[String] {
        &self.anchor_pairs
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    pub fn joined_lines(&self) -> String {
        self.lines.join("\n")
    }

    /// Formats the trailing zero-ASCII symbolic carrier + sensor state anchor line.
    pub fn render_state_anchor(
        &self,
        her: &HerLocale<'_>,
        gate: BodyCapabilityGate,
    ) -> PromptText {
        let carrier_key = match gate.carrier {
            CarrierMode::SpatialCompanion => PromptKey::StateAnchorCarrierDaily,
            CarrierMode::AudioIntimate => PromptKey::StateAnchorCarrierAudio,
            CarrierMode::DollCarrier if gate.doll_height_restricted => {
                PromptKey::StateAnchorCarrierDollShort
            }
            CarrierMode::DollCarrier => PromptKey::StateAnchorCarrierDoll,
        };
        let carrier = her.text(carrier_key);
        let sensors = self.anchor_pairs.concat();
        her.fmt_state_anchor_line(carrier.as_str(), &sensors)
    }
}

/// Stateless Assembler 1 namespace blindly concatenating self-owned slot outputs in `SENSE_LIST` order.
pub struct SenseAssembler;

impl SenseAssembler {
    /// Collects OFF anti-hallucination lines for L2 in strict `SENSE_LIST` order.
    /// ON slots and all 51 `OffPolicy::Empty` slots emit nothing.
    pub fn assemble_l2_off_block(store: &SenseSlotStore, her: &HerLocale<'_>) -> Vec<PromptText> {
        let mut out = Vec::new();
        for spec in SENSE_LIST {
            if let Some(text) = store.slot(spec.id).render_l2_off(her) {
                out.push(text);
            }
        }
        out
    }

    /// Collects L5 active slot payloads, epoch-head/transition OFF anti-hallucination notices,
    /// emitted revision pairs, and ordered trailing `StateAnchor` pairs in strict `SENSE_LIST` order.
    pub fn assemble(
        store: &SenseSlotStore,
        her: &HerLocale<'_>,
        req: &SenseAssembleRequest<'_>,
    ) -> AssembledSenseBlock {
        Self::assemble_l5_sense_block(store, her, req)
    }

    /// Collects L5 active slot payloads, epoch-head/transition OFF anti-hallucination notices,
    /// emitted revision pairs, and ordered trailing `StateAnchor` pairs in strict `SENSE_LIST` order.
    pub fn assemble_l5_sense_block(
        store: &SenseSlotStore,
        her: &HerLocale<'_>,
        req: &SenseAssembleRequest<'_>,
    ) -> AssembledSenseBlock {
        let mut lines = Vec::new();
        let mut emitted_revisions = Vec::new();
        let mut ranked_anchors: Vec<(u8, String)> = Vec::new();

        for spec in &SENSE_LIST {
            let slot = store.slot(spec.id);
            if let Some((rank, pair)) = slot.anchor_pair(her) {
                ranked_anchors.push((rank, pair.into_string()));
            }
            if !req.allows_slot(spec, slot) {
                continue;
            }
            let query = SlotRenderQuery {
                now: req.now,
                mode: req.mode,
                last_emitted_rev: req.last_rev(spec.id),
            };
            if let Some(rendered) = store.render_slot(spec.id, her, &query) {
                lines.push(rendered.text);
                emitted_revisions.push((spec.id, rendered.revision));
            }
        }

        ranked_anchors.sort_by_key(|(rank, _)| *rank);
        let anchor_pairs = ranked_anchors.into_iter().map(|(_, pair)| pair).collect();

        AssembledSenseBlock {
            lines,
            emitted_revisions,
            anchor_pairs,
        }
    }
}

/// Convenience wrapper for `SenseAssembler::assemble_l2_off_block`.
pub fn assemble_l2_off_block(store: &SenseSlotStore, her: &HerLocale<'_>) -> Vec<PromptText> {
    SenseAssembler::assemble_l2_off_block(store, her)
}

/// Convenience wrapper for `SenseAssembler::assemble_l5_sense_block`.
pub fn assemble_l5_sense_block(
    store: &SenseSlotStore,
    her: &HerLocale<'_>,
    req: &SenseAssembleRequest<'_>,
) -> AssembledSenseBlock {
    SenseAssembler::assemble_l5_sense_block(store, her, req)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_types::capability::{CapabilitySet, RuntimeHardwareState};
    use crate::core_types::policy::PreferencePolicy;
    use crate::core_types::provenance::TrustLevel;
    use crate::core_types::slots::{
        AddonStateEntry, HrLevel, InputKind, OffReason, PostureKind, ProsodyKind, SensePayload,
        SlotPowerState, SlotValue, SpatiotemporalCue,
    };
    use wife_i18n::{Lang, LocaleContext};

    fn enable_all(store: &mut SenseSlotStore) {
        for spec in SENSE_LIST {
            store.set_power(spec.id, SlotPowerState::On);
        }
    }

    #[test]
    fn strict_sense_list_order_invariance_regardless_of_write_order() {
        let mut store = SenseSlotStore::new();
        enable_all(&mut store);

        // Write in reverse order of SENSE_LIST
        store
            .upsert_addon_state(
                AddonStateEntry {
                    addon_id: "mc".into(),
                    summary: "village night".into(),
                    abilities: vec![],
                    updated_at: 100.0,
                    ttl_secs: None,
                    trust: TrustLevel::AppFact,
                },
                100.0,
            )
            .unwrap();
        store
            .set_payload(
                SenseSlotId::Hr,
                SensePayload::Value(SlotValue::Hr(HrLevel::Elevated)),
                100.0,
            )
            .unwrap();
        store
            .set_payload(
                SenseSlotId::VoiceProsody,
                SensePayload::Value(SlotValue::VoiceProsody(ProsodyKind::Tired)),
                100.0,
            )
            .unwrap();
        store
            .set_payload(
                SenseSlotId::FgWindow,
                SensePayload::Value(SlotValue::FgWindow {
                    app: "code.exe".into(),
                    title: "main.rs".into(),
                }),
                100.0,
            )
            .unwrap();

        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        let revs = HashMap::new();
        let req = SenseAssembleRequest::full_epoch_head(105.0, &revs);
        let block = assemble_l5_sense_block(&store, &her, &req);

        let emitted_ids: Vec<SenseSlotId> = block
            .emitted_revisions()
            .iter()
            .map(|(id, _)| *id)
            .collect();
        assert_eq!(
            emitted_ids,
            vec![
                SenseSlotId::FgWindow,
                SenseSlotId::VoiceProsody,
                SenseSlotId::Hr,
                SenseSlotId::AddonState,
            ]
        );
        for pair in emitted_ids.windows(2) {
            assert!(pair[0].index() < pair[1].index());
        }
        assert_eq!(block.lines().len(), 4);
    }

    #[test]
    fn off_non_hallucination_slots_produce_zero_pink_elephant_while_5_anti_hallucination_emit() {
        let mut store = SenseSlotStore::new();
        for spec in SENSE_LIST {
            store.set_power(spec.id, SlotPowerState::off(OffReason::DisabledByUser));
        }

        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();

        let l2 = assemble_l2_off_block(&store, &her);
        assert_eq!(l2.len(), 5);
        assert_eq!(l2[0].as_str(), her.text(PromptKey::ClosedScreen).as_str());
        assert_eq!(l2[1].as_str(), her.text(PromptKey::ClosedAmbient).as_str());
        assert_eq!(l2[2].as_str(), her.text(PromptKey::ClosedSight).as_str());
        assert_eq!(l2[3].as_str(), her.text(PromptKey::ClosedHeartbeat).as_str());
        assert_eq!(l2[4].as_str(), her.text(PromptKey::ClosedPc).as_str());

        let revs = HashMap::new();
        let req = SenseAssembleRequest::full_epoch_head(100.0, &revs);
        let block = assemble_l5_sense_block(&store, &her, &req);
        assert_eq!(block.lines.len(), 5);
        assert_eq!(
            block
                .emitted_revisions
                .iter()
                .map(|(id, _)| *id)
                .collect::<Vec<_>>(),
            vec![
                SenseSlotId::ScreenVision,
                SenseSlotId::AmbientSound,
                SenseSlotId::CameraScene,
                SenseSlotId::Hr,
                SenseSlotId::PcControlGate,
            ]
        );
    }

    #[test]
    fn delta_mode_skips_unchanged_revisions_and_emits_on_update_or_power_off_transition() {
        let mut store = SenseSlotStore::new();
        enable_all(&mut store);
        store
            .set_payload(
                SenseSlotId::ScreenVision,
                SensePayload::Value(SlotValue::ScreenVision {
                    description: "editor".into(),
                }),
                100.0,
            )
            .unwrap();
        store
            .set_payload(
                SenseSlotId::InputMode,
                SensePayload::Value(SlotValue::InputMode(InputKind::Voice)),
                100.0,
            )
            .unwrap();

        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();

        // Turn 1: epoch head emits both ON payloads
        let mut last_revs = HashMap::new();
        let b1 = assemble_l5_sense_block(
            &store,
            &her,
            &SenseAssembleRequest::full_epoch_head(105.0, &last_revs),
        );
        assert_eq!(b1.lines.len(), 2);
        for (id, rev) in &b1.emitted_revisions {
            last_revs.insert(*id, *rev);
        }

        // Turn 2: unchanged delta emits 0 lines
        let b2 = assemble_l5_sense_block(
            &store,
            &her,
            &SenseAssembleRequest::delta(110.0, &last_revs),
        );
        assert!(b2.is_empty());

        // Turn 3: ScreenVision turns OFF -> delta emits its anti-hallucination notice once
        store.set_power(
            SenseSlotId::ScreenVision,
            SlotPowerState::off(OffReason::DisabledByUser),
        );
        let b3 = assemble_l5_sense_block(
            &store,
            &her,
            &SenseAssembleRequest::delta(115.0, &last_revs),
        );
        assert_eq!(b3.lines, vec![her.text(PromptKey::ClosedScreen).into_string()]);
        for (id, rev) in &b3.emitted_revisions {
            last_revs.insert(*id, *rev);
        }

        // Turn 4: still OFF -> delta skips repeated anti-hallucination notice
        let b4 = assemble_l5_sense_block(
            &store,
            &her,
            &SenseAssembleRequest::delta(120.0, &last_revs),
        );
        assert!(b4.is_empty());
    }

    #[test]
    fn allowlist_and_suppressed_by_work_declaratively_and_state_anchor_matches_capability_set() {
        let mut policy = PreferencePolicy::default();
        policy.sees_screen = true;
        policy.ambient_audio_enabled = true;
        policy.camera_enabled = false;
        policy.heart_rate_enabled = false;
        policy.his_pc_control_allowed = false;
        policy.motion_activity_enabled = true;
        let hw = RuntimeHardwareState {
            motion_head_available: true,
            ..Default::default()
        };
        let caps = CapabilitySet::from_policy(&policy, &hw);

        let mut store = SenseSlotStore::new();
        store.apply_capabilities(&caps);
        store
            .set_payload(
                SenseSlotId::FgWindow,
                SensePayload::Value(SlotValue::FgWindow {
                    app: "browser.exe".into(),
                    title: "docs".into(),
                }),
                100.0,
            )
            .unwrap();
        store
            .set_payload(
                SenseSlotId::VoiceProsody,
                SensePayload::Value(SlotValue::VoiceProsody(ProsodyKind::Happy)),
                100.0,
            )
            .unwrap();
        store
            .set_payload(
                SenseSlotId::HeadPosture,
                SensePayload::Value(SlotValue::HeadPosture {
                    posture: PostureKind::Sitting,
                    secs: 1800,
                }),
                100.0,
            )
            .unwrap();
        store.set_power(SenseSlotId::CameraTrend, SlotPowerState::On);
        store
            .set_payload(
                SenseSlotId::CameraTrend,
                SensePayload::Trend(SpatiotemporalCue::ProlongedStillPosture { mins: 60 }),
                100.0,
            )
            .unwrap();

        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        let revs = HashMap::new();
        // Allowlist permits CameraTrend + HeadPosture, omits FgWindow; VoiceProsody is essential.
        let mut allow = HashSet::new();
        allow.insert(SenseSlotId::CameraTrend);
        allow.insert(SenseSlotId::HeadPosture);
        let req = SenseAssembleRequest::full_epoch_head(110.0, &revs).with_allowlist(&allow);
        let block = assemble_l5_sense_block(&store, &her, &req);

        let ids: Vec<SenseSlotId> = block.emitted_revisions.iter().map(|(id, _)| *id).collect();
        // FgWindow filtered out; HeadPosture suppressed by CameraTrend;
        // VoiceProsody kept (essential); CameraScene/Hr/PcControlGate kept (OFF anti-hallucination).
        assert!(!ids.contains(&SenseSlotId::FgWindow));
        assert!(!ids.contains(&SenseSlotId::HeadPosture));
        assert!(ids.contains(&SenseSlotId::VoiceProsody));
        assert!(ids.contains(&SenseSlotId::CameraTrend));
        assert!(ids.contains(&SenseSlotId::CameraScene));
        assert!(ids.contains(&SenseSlotId::Hr));
        assert!(ids.contains(&SenseSlotId::PcControlGate));

        // Exact StateAnchor parity with CapabilitySet::render_state_anchor!
        let anchor_from_assembler = block.render_state_anchor(&her, caps.body_gate());
        let anchor_from_caps = caps.render_state_anchor(&her);
        assert_eq!(anchor_from_assembler.as_str(), anchor_from_caps.as_str());
    }
}
