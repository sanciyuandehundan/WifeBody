//! Assembler 2 (`InputAssembler`): modular 5-layer KV-cache-optimal brain input assembler.
//!
//! Strict one-way pipeline:
//!   `SenseSlotStore` (47 self-owned slots in `SENSE_LIST` order)
//!     -> Assembler 1 (`SenseAssembler`: L2 OFF anti-hallucination + L5 `SenseBlock` + `StateAnchor`)
//!     -> Assembler 2 (`InputAssembler`: L1 Core + L2 Capabilities/BodyGate + L3 Profile/LTM + L4 Context + L5 SenseBlock/Beat/StateAnchor)
//!
//! Architectural invariants:
//! - L1 is byte-identical across all 5 `BeatMode`s, all capabilities, and all carriers (`<= 1500` tok).
//! - L2 obtains OFF anti-hallucination notices strictly via `SenseAssembler::assemble_l2_off_block`
//!   (ZERO per-sense `if/else` branches!).
//! - L5 obtains sensory/trend/OFF notices and `StateAnchor` pairs strictly via
//!   `SenseAssembler::assemble_l5_sense_block` in fixed `SENSE_LIST` order.

use crate::cognition::sense_assembler::{SenseAssembleRequest, SenseAssembler, SenseBlock};
use crate::cognition::snapshot::{
    compute_l3_hash, relationship_stage_key, CharacterCardV6View, CurrentTurnInput,
};
use crate::core_types::capability::{CapabilityId, CapabilitySet};
use crate::core_types::protocol::BeatMode;
use crate::core_types::sanitize::approx_token_count;
use crate::core_types::slots::{RenderMode, SenseSlotId, SenseSlotStore, SENSE_LIST};
use crate::domain::context_epoch::ContextEpochState;
use std::collections::{HashMap, HashSet};
use wife_i18n::{HerLocale, Lang, PromptKey, PromptText};

/// Inputs to the L1+L2+L3 system message rendered by `InputAssembler`.
pub struct BrainSystemInput<'a> {
    pub her: &'a HerLocale<'a>,
    pub caps: &'a CapabilitySet,
    pub slots: &'a SenseSlotStore,
    pub episodic_bridge: &'a str,
    pub card: &'a CharacterCardV6View,
    pub user_understanding: &'a [String],
    pub requirements_her_text: &'a [String],
    pub relationship_stage: u8,
    pub lived_attitudes: &'a [String],
    pub self_narrative: &'a [String],
}

/// Rendered L1+L2+L3 system prompt decomposed by KV-cache prefix layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrainSystemPrompt {
    pub message: String,
    pub l1: String,
    pub l2: String,
    pub l3: String,
}

/// Typed 1-parameter request struct for `InputAssembler::assemble`.
pub struct InputAssembleRequest<'a> {
    pub her: &'a HerLocale<'a>,
    /// Active user language (`his_lang`); companion prompt assembly remains 100% pure Japanese.
    pub his_lang: Lang,
    pub caps: &'a CapabilitySet,
    pub slots: &'a SenseSlotStore,
    pub epoch: &'a ContextEpochState,
    pub card: &'a CharacterCardV6View,
    pub user_understanding: &'a [String],
    pub requirements_her_text: &'a [String],
    pub relationship_stage: u8,
    pub lived_attitudes: &'a [String],
    pub self_narrative: &'a [String],
    pub turn: &'a CurrentTurnInput<'a>,
    /// Last emitted revision per `SenseSlotId` for KV-stable delta turns.
    pub last_sense_revisions: &'a HashMap<SenseSlotId, u64>,
    /// Optional salience allowlist from `ExternalAttention`.
    pub foreground_allowlist: Option<&'a HashSet<SenseSlotId>>,
}

/// Complete 5-layer KV-cache-optimal input ready for `Brain`.
#[derive(Debug, Clone)]
pub struct AssembledInput {
    pub messages: Vec<(String, String)>,
    pub system_l1: String,
    pub system_l2: String,
    pub system_l3: String,
    pub current_user_content: String,
    pub sense_block: SenseBlock,
    pub state_anchor: String,
    pub emitted_revisions: Vec<(SenseSlotId, u64)>,
    pub emitted_memory_ids: Vec<i64>,
    pub is_epoch_head: bool,
    pub approx_total_tokens: usize,
    pub capabilities_hash: u64,
    pub l3_hash: u64,
}

/// Inputs for rendering the L5 trailing user message once slot lines and anchor are assembled.
pub(crate) struct L5UserMessageInput<'a> {
    pub her: &'a HerLocale<'a>,
    pub epoch: &'a ContextEpochState,
    pub turn: &'a CurrentTurnInput<'a>,
    pub is_epoch_head: bool,
    pub slot_lines: &'a [String],
    pub state_anchor: &'a str,
}

/// Output of `InputAssembler::assemble_l5_user_message`.
pub(crate) struct L5UserMessageOutput {
    pub content: String,
    pub emitted_memory_ids: Vec<i64>,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// Stateless Assembler 2 combining L1 Core + L2 Capabilities/OFF + L3 Profile/LTM + L4 Context + L5 SenseBlock/Beat/StateAnchor.
pub struct InputAssembler;

impl InputAssembler {
    /// Layer 1: byte-constant `prompt_core.toml` shared verbatim across all 5 `BeatMode`s.
    pub fn render_l1(her: &HerLocale<'_>) -> String {
        [
            PromptKey::CoreIdentity,
            PromptKey::CoreCloseness,
            PromptKey::CoreKnowledge,
            PromptKey::CoreThought,
            PromptKey::CoreJsonContract,
            PromptKey::CoreCapabilities,
        ]
        .into_iter()
        .map(|key| her.text(key).into_string())
        .collect::<Vec<_>>()
        .join("\n")
    }

    /// Layer 2: `StateAnchorLegend` + enabled capabilities + self-owned OFF anti-hallucination
    /// notices via `SenseAssembler::assemble_l2_off_block` + `BodyCapabilityGate`.
    /// ZERO per-sense `if/else` exceptions!
    pub fn render_l2(
        caps: &CapabilitySet,
        store: &SenseSlotStore,
        her: &HerLocale<'_>,
    ) -> String {
        let mut lines: Vec<PromptText> = Vec::with_capacity(28);
        lines.push(her.text(PromptKey::StateAnchorLegend));
        lines.extend(
            CapabilityId::ALL
                .into_iter()
                .filter(|&id| caps.is_enabled(id))
                .map(|id| her.text(id.prompt_key())),
        );
        lines.extend(SenseAssembler::assemble_l2_off_block(store, her));
        lines.extend(caps.body_gate().render_lines(her));
        lines
            .into_iter()
            .map(PromptText::into_string)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Layer 3: character card, user understanding, requirements, relationship stage,
    /// lived attitudes, self narrative, and episodic bridge.
    pub fn render_l3(req: &BrainSystemInput<'_>) -> String {
        let her = req.her;
        let mut l3_sections = Vec::new();
        let intimate_stage = req.relationship_stage >= 2;
        l3_sections.push(format!(
            "[{}]\n{}",
            her.text(PromptKey::SectionCharacter).as_str(),
            req.card.render_l3(her, intimate_stage)
        ));
        if !req.user_understanding.is_empty() {
            l3_sections.push(format!(
                "[{}]\n- {}",
                her.text(PromptKey::SectionAboutHim).as_str(),
                req.user_understanding.join("\n- ")
            ));
        }
        if !req.requirements_her_text.is_empty() {
            l3_sections.push(format!(
                "[{}]\n- {}",
                her.text(PromptKey::SectionRequirements).as_str(),
                req.requirements_her_text.join("\n- ")
            ));
        }
        l3_sections.push(format!(
            "[{}]\n{}",
            her.text(PromptKey::SectionRelationship).as_str(),
            her.text(relationship_stage_key(req.relationship_stage)).as_str()
        ));
        if !req.lived_attitudes.is_empty() {
            l3_sections.push(format!(
                "[{}]\n- {}",
                her.text(PromptKey::SectionLivedAttitudes).as_str(),
                req.lived_attitudes.join("\n- ")
            ));
        }
        if !req.self_narrative.is_empty() {
            l3_sections.push(format!(
                "[{}]\n- {}",
                her.text(PromptKey::SectionSelfNarrative).as_str(),
                req.self_narrative.join("\n- ")
            ));
        }
        if !req.episodic_bridge.trim().is_empty() {
            l3_sections.push(format!(
                "[{}]\n{}",
                her.text(PromptKey::SectionEpisodicBridge).as_str(),
                req.episodic_bridge.trim()
            ));
        }
        l3_sections.join("\n\n")
    }

    /// Renders the complete L1+L2+L3 system message suitable for both speculative prefill and
    /// full turn assembly.
    pub fn render_system(req: &BrainSystemInput<'_>) -> BrainSystemPrompt {
        let l1 = Self::render_l1(req.her);
        let l2 = Self::render_l2(req.caps, req.slots, req.her);
        let l3 = Self::render_l3(req);
        let message = if l2.is_empty() {
            format!("{l1}\n\n{l3}")
        } else {
            format!("{l1}\n{l2}\n\n{l3}")
        };
        BrainSystemPrompt {
            message,
            l1,
            l2,
            l3,
        }
    }

    /// Renders the `[beat]` contract line for any of the 5 `BeatMode`s.
    pub fn render_beat_line(her: &HerLocale<'_>, beat_mode: BeatMode) -> String {
        match beat_mode {
            BeatMode::Single => format!(
                "{} {}",
                her.text(PromptKey::BeatSingle).as_str(),
                her.text(PromptKey::CoreJsonSingleVoice).as_str()
            ),
            BeatMode::Double => her.text(PromptKey::CoreJsonDoubleVoice).into_string(),
            BeatMode::Silent => her.text(PromptKey::BeatSilent).into_string(),
            BeatMode::Continue => format!(
                "{} {}",
                her.text(PromptKey::BeatContinue).as_str(),
                her.text(PromptKey::CoreJsonSingleVoice).as_str()
            ),
            BeatMode::Proactive => format!(
                "{} {}",
                her.text(PromptKey::BeatProactive).as_str(),
                her.text(PromptKey::CoreJsonProactiveVoice).as_str()
            ),
        }
    }

    /// Computes a deterministic hash covering enabled capabilities, carrier gate, and slot
    /// anti-hallucination OFF states for KV-cache epoch invalidation checks.
    pub fn compute_capabilities_hash(caps: &CapabilitySet, store: &SenseSlotStore) -> u64 {
        let gate = caps.body_gate();
        let off_slots: Vec<&'static str> = SENSE_LIST
            .iter()
            .filter_map(|spec| {
                let slot = store.slot(spec.id);
                (slot.is_off() && slot.has_anti_hallucination()).then_some(spec.id.as_str())
            })
            .collect();
        let payload = serde_json::json!({
            "flags": caps.enabled_ids(),
            "carrier": gate.carrier,
            "height_limited": gate.doll_height_restricted,
            "first_meeting": gate.first_meeting,
            "off_anti_hallucination": off_slots,
        });
        fnv1a_64(payload.to_string().as_bytes())
    }

    pub(crate) fn assemble_l5_user_message(input: &L5UserMessageInput<'_>) -> L5UserMessageOutput {
        let her = input.her;
        let epoch = input.epoch;
        let turn = input.turn;
        let mut l5_sections = Vec::new();

        if !input.slot_lines.is_empty() {
            let heading = if input.is_epoch_head {
                her.text(PromptKey::SectionSnapshot)
            } else {
                her.text(PromptKey::SectionChanges)
            };
            l5_sections.push(format!(
                "[{}]\n{}",
                heading.as_str(),
                input.slot_lines.join("\n")
            ));
        }

        if !turn.transient_events.is_empty() {
            l5_sections.push(format!(
                "[{}]\n{}",
                her.text(PromptKey::SectionEvents).as_str(),
                turn.transient_events.join("\n")
            ));
        }

        let mut emitted_memory_ids = Vec::new();
        let mut recalled_lines = Vec::new();
        for (mem_id, text) in turn.recalled_memories {
            if *mem_id > 0 && epoch.injected_memory_ids.contains(mem_id) {
                continue;
            }
            let t = text.trim();
            if t.is_empty() {
                continue;
            }
            if *mem_id > 0 {
                emitted_memory_ids.push(*mem_id);
            }
            recalled_lines.push(t.to_string());
        }
        if !recalled_lines.is_empty() {
            l5_sections.push(format!(
                "[{}]\n- {}",
                her.text(PromptKey::SectionRecall).as_str(),
                recalled_lines.join("\n- ")
            ));
        }

        if let Some(anchor) = turn.time_anchor.map(str::trim).filter(|s| !s.is_empty()) {
            l5_sections.push(format!(
                "[{}] {anchor}",
                her.text(PromptKey::SectionTime).as_str()
            ));
        }

        if !turn.user_text.is_empty() {
            l5_sections.push(format!(
                "[{}] {}",
                her.text(PromptKey::SectionHisWords).as_str(),
                turn.user_text
            ));
        }

        if let Some(note) = turn.trigger_note.map(str::trim).filter(|s| !s.is_empty()) {
            if !input.slot_lines.iter().any(|line| line == note) {
                l5_sections.push(note.to_string());
            }
        }

        let beat_line = Self::render_beat_line(her, turn.beat_mode);
        l5_sections.push(format!(
            "[{}] {beat_line}",
            her.text(PromptKey::SectionBeat).as_str()
        ));
        l5_sections.push(input.state_anchor.to_string());

        L5UserMessageOutput {
            content: l5_sections.join("\n"),
            emitted_memory_ids,
        }
    }

    /// Runs the complete 2-stage modular assembly (`SenseAssembler` -> `InputAssembler`)
    /// directly over the 47-slot `SenseSlotStore`.
    pub fn assemble(req: &InputAssembleRequest<'_>) -> AssembledInput {
        let _his_lang = req.his_lang;
        let BrainSystemPrompt {
            message: system_msg,
            l1: system_l1,
            l2: system_l2,
            l3: system_l3,
        } = Self::render_system(&BrainSystemInput {
            her: req.her,
            caps: req.caps,
            slots: req.slots,
            episodic_bridge: &req.epoch.episodic_bridge,
            card: req.card,
            user_understanding: req.user_understanding,
            requirements_her_text: req.requirements_her_text,
            relationship_stage: req.relationship_stage,
            lived_attitudes: req.lived_attitudes,
            self_narrative: req.self_narrative,
        });

        // L4: exact append-only KV-cache-stable conversation history.
        let mut messages = Vec::with_capacity(req.epoch.turns.len() * 2 + 2);
        messages.push(("system".to_string(), system_msg));
        for hist in &req.epoch.turns {
            messages.push(("user".to_string(), hist.user_msg_content.clone()));
            messages.push(("assistant".to_string(), hist.assistant_raw_json.clone()));
        }

        // L5: invoke Assembler 1 (`SenseAssembler`) in strict `SENSE_LIST` order.
        let is_epoch_head = req.epoch.needs_full_snapshot || req.epoch.turns.is_empty();
        let mode = if is_epoch_head {
            RenderMode::FullEpochHead
        } else {
            RenderMode::Delta
        };
        let sense_req = SenseAssembleRequest {
            now: req.turn.now,
            mode,
            last_revisions: req.last_sense_revisions,
            foreground_allowlist: req.foreground_allowlist,
        };
        let sense_block = SenseAssembler::assemble_l5_sense_block(req.slots, req.her, &sense_req);
        let state_anchor = sense_block
            .render_state_anchor(req.her, req.caps.body_gate())
            .into_string();

        let l5 = Self::assemble_l5_user_message(&L5UserMessageInput {
            her: req.her,
            epoch: req.epoch,
            turn: req.turn,
            is_epoch_head,
            slot_lines: &sense_block.lines,
            state_anchor: &state_anchor,
        });
        messages.push(("user".to_string(), l5.content.clone()));

        let approx_total_tokens = messages
            .iter()
            .map(|(_, c)| approx_token_count(c) + 4)
            .sum();
        let capabilities_hash = Self::compute_capabilities_hash(req.caps, req.slots);
        let l3_hash = compute_l3_hash(&system_l3);
        let emitted_revisions = sense_block.emitted_revisions.clone();

        AssembledInput {
            messages,
            system_l1,
            system_l2,
            system_l3,
            current_user_content: l5.content,
            sense_block,
            state_anchor,
            emitted_revisions,
            emitted_memory_ids: l5.emitted_memory_ids,
            is_epoch_head,
            approx_total_tokens,
            capabilities_hash,
            l3_hash,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cognition::snapshot::{
        assemble_5layer_messages, Assemble5LayerRequest, CharacterCardV6View,
    };
    use crate::core_types::capability::{
        BodyCapabilityGate, BodyGateFlags, CapabilityId, TurnInputPresence,
    };
    use crate::core_types::slots::{
        ExternalSourceKind, HrLevel, InputKind, OffReason, PostureKind, ProsodyKind, SensePayload,
        SensorySlotStore, SlotId, SlotPowerState, SlotValue, SomaticKind, SpatiotemporalCue,
    };
    use crate::domain::context_epoch::{ContextTier, HistoryTurn, HistoryTurnInput};
    use wife_i18n::{Lang, LocaleContext};

    fn empty_gate() -> BodyCapabilityGate {
        BodyCapabilityGate::from_flags(BodyGateFlags::default())
    }

    fn enable_all_slots(store: &mut SenseSlotStore) {
        for spec in SENSE_LIST {
            store.set_power(spec.id, SlotPowerState::On);
        }
    }

    fn sample_card() -> CharacterCardV6View {
        CharacterCardV6View {
            name: "Hana".into(),
            initial_address: "you".into(),
            intimate_address: "dear".into(),
            personality: vec!["honest".into()],
            ..Default::default()
        }
    }

    #[test]
    fn l1_is_byte_identical_across_all_5_beat_modes_and_within_budget() {
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        let caps = CapabilitySet::new([false; 19], empty_gate());
        let store = SenseSlotStore::from_capabilities(&caps);
        let epoch = ContextEpochState::new(ContextTier::Daily131K, "2026-12-30".into());
        let card = sample_card();
        let revs = HashMap::new();

        let mut baseline_l1 = String::new();
        for mode in [
            BeatMode::Single,
            BeatMode::Double,
            BeatMode::Proactive,
            BeatMode::Silent,
            BeatMode::Continue,
        ] {
            let turn = CurrentTurnInput {
                user_text: if matches!(mode, BeatMode::Proactive | BeatMode::Continue) {
                    ""
                } else {
                    "hi"
                },
                beat_mode: mode,
                now: 100.0,
                ..Default::default()
            };
            let out = InputAssembler::assemble(&InputAssembleRequest {
                her: &her,
                his_lang: Lang::Zh,
                caps: &caps,
                slots: &store,
                epoch: &epoch,
                card: &card,
                user_understanding: &[],
                requirements_her_text: &[],
                relationship_stage: 2,
                lived_attitudes: &[],
                self_narrative: &[],
                turn: &turn,
                last_sense_revisions: &revs,
                foreground_allowlist: None,
            });
            if baseline_l1.is_empty() {
                baseline_l1 = out.system_l1.clone();
            } else {
                assert_eq!(out.system_l1, baseline_l1, "L1 drifted on {mode:?}");
            }
            assert!(
                approx_token_count(&out.system_l1) <= 1500,
                "L1 exceeded 1500 tokens: {}",
                approx_token_count(&out.system_l1)
            );
            assert!(!out.system_l1.contains("follow_beat"));
            assert!(!out.system_l1.contains("interpretation"));
            assert!(out.current_user_content.ends_with(&out.state_anchor));
            assert_eq!(
                out.state_anchor,
                caps.render_state_anchor(&her).into_string()
            );
        }
    }

    #[test]
    fn strict_sense_list_order_preserved_in_l5_regardless_of_write_order() {
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        let caps = CapabilitySet::new([true; 19], empty_gate());
        let mut store = SenseSlotStore::new();
        enable_all_slots(&mut store);

        // Write in reverse SENSE_LIST order.
        store
            .set_payload(
                SenseSlotId::ExternalContext,
                SensePayload::Value(SlotValue::ExternalContext {
                    source: ExternalSourceKind::Addon,
                    content: "nightfall near village".into(),
                }),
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
                    title: "input_assembler.rs".into(),
                }),
                100.0,
            )
            .unwrap();

        let epoch = ContextEpochState::new(ContextTier::Daily131K, "2026-12-30".into());
        let card = sample_card();
        let revs = HashMap::new();
        let turn = CurrentTurnInput {
            user_text: "hello",
            beat_mode: BeatMode::Single,
            now: 105.0,
            ..Default::default()
        };
        let out = InputAssembler::assemble(&InputAssembleRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &store,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &turn,
            last_sense_revisions: &revs,
            foreground_allowlist: None,
        });

        let ids: Vec<SenseSlotId> = out.emitted_revisions.iter().map(|(id, _)| *id).collect();
        assert_eq!(
            ids,
            vec![
                SenseSlotId::FgWindow,
                SenseSlotId::VoiceProsody,
                SenseSlotId::Hr,
                SenseSlotId::ExternalContext,
            ]
        );
        for pair in ids.windows(2) {
            assert!(pair[0].index() < pair[1].index());
        }
        // Verify exact line order in assembled L5 text.
        let mut cursor = 0usize;
        for line in &out.sense_block.lines {
            let pos = out.current_user_content[cursor..]
                .find(line.as_str())
                .expect("every SenseBlock line must appear in L5 in strict order");
            cursor += pos + line.len();
        }
    }

    #[test]
    fn off_anti_hallucination_emits_5_while_42_off_empty_produce_zero_pink_elephant() {
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        let caps = CapabilitySet::new([false; 19], empty_gate());
        let mut store = SenseSlotStore::new();
        for spec in SENSE_LIST {
            store.set_power(spec.id, SlotPowerState::off(OffReason::DisabledByUser));
        }
        let epoch = ContextEpochState::new(ContextTier::Daily131K, "2026-12-30".into());
        let card = sample_card();
        let revs = HashMap::new();
        let turn = CurrentTurnInput {
            user_text: "hi",
            beat_mode: BeatMode::Single,
            now: 100.0,
            ..Default::default()
        };
        let out = InputAssembler::assemble(&InputAssembleRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &store,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &turn,
            last_sense_revisions: &revs,
            foreground_allowlist: None,
        });

        let expected_off_keys = [
            PromptKey::ClosedScreen,
            PromptKey::ClosedAmbient,
            PromptKey::ClosedSight,
            PromptKey::ClosedHeartbeat,
            PromptKey::ClosedPc,
        ];
        for key in expected_off_keys {
            let text = her.text(key);
            assert!(out.system_l2.contains(text.as_str()), "missing {key:?} in L2");
            assert!(
                out.current_user_content.contains(text.as_str()),
                "missing {key:?} in L5 epoch head"
            );
        }
        // Only the 5 anti-hallucination slots emit in L5; the 42 OffPolicy::Empty slots emit 0 lines.
        assert_eq!(out.sense_block.lines.len(), 5);
        assert_eq!(
            out.emitted_revisions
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
    fn turn_scoped_photo_suppresses_closed_sight_and_reverts_cleanly() {
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        let caps = CapabilitySet::new([false; 19], empty_gate());
        let mut store = SenseSlotStore::from_capabilities(&caps);
        let epoch = ContextEpochState::new(ContextTier::Daily131K, "2026-12-30".into());
        let card = sample_card();
        let revs = HashMap::new();
        let turn = CurrentTurnInput {
            user_text: "look at this",
            beat_mode: BeatMode::Single,
            now: 100.0,
            ..Default::default()
        };

        store.set_turn_scoped_on(SenseSlotId::CameraScene, 7);
        store
            .set_payload(
                SenseSlotId::CameraScene,
                SensePayload::Value(SlotValue::CameraScene {
                    description: "coffee mug on desk".into(),
                }),
                100.0,
            )
            .unwrap();

        let with_photo = InputAssembler::assemble(&InputAssembleRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &store,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &turn,
            last_sense_revisions: &revs,
            foreground_allowlist: None,
        });
        let closed_sight = her.text(PromptKey::ClosedSight).into_string();
        assert!(!with_photo.system_l2.contains(&closed_sight));
        assert!(with_photo.current_user_content.contains("coffee mug on desk"));
        assert_eq!(
            with_photo.state_anchor,
            caps.with_turn_inputs(TurnInputPresence {
                photo_now: true,
                screen_now: false,
            })
            .render_state_anchor(&her)
            .into_string()
        );

        let reverted = store.end_turn(7);
        assert_eq!(reverted, vec![SenseSlotId::CameraScene]);
        let after_turn = InputAssembler::assemble(&InputAssembleRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &store,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &turn,
            last_sense_revisions: &revs,
            foreground_allowlist: None,
        });
        assert!(after_turn.system_l2.contains(&closed_sight));
        assert!(!after_turn.current_user_content.contains("coffee mug on desk"));
    }

    #[test]
    fn kv_prefix_stability_and_parity_with_snapshot_5layer_assembler() {
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        let mut flags = [false; 19];
        flags[CapabilityId::ScreenVision as usize] = true;
        flags[CapabilityId::AmbientAudio as usize] = true;
        flags[CapabilityId::Camera as usize] = true;
        flags[CapabilityId::HeartRate as usize] = true;
        flags[CapabilityId::HisPcControl as usize] = true;
        flags[CapabilityId::MotionHead as usize] = true;
        let caps = CapabilitySet::new(flags, empty_gate());

        let mut sense_store = SenseSlotStore::from_capabilities(&caps);
        sense_store
            .set_payload(
                SenseSlotId::FgWindow,
                SensePayload::Value(SlotValue::FgWindow {
                    app: "code.exe".into(),
                    title: "main.rs".into(),
                }),
                100.0,
            )
            .unwrap();
        sense_store
            .set_payload(
                SenseSlotId::InputMode,
                SensePayload::Value(SlotValue::InputMode(InputKind::Voice)),
                100.0,
            )
            .unwrap();
        sense_store
            .set_payload(
                SenseSlotId::HeadPosture,
                SensePayload::Value(SlotValue::HeadPosture {
                    posture: PostureKind::Sitting,
                    secs: 1800,
                }),
                100.0,
            )
            .unwrap();
        sense_store
            .set_payload(
                SenseSlotId::CameraTrend,
                SensePayload::Trend(SpatiotemporalCue::ProlongedStillPosture { mins: 60 }),
                100.0,
            )
            .unwrap();

        let mut legacy_store = SensorySlotStore::new();
        legacy_store.set(
            SlotId::FgWindow,
            SlotValue::FgWindow {
                app: "code.exe".into(),
                title: "main.rs".into(),
            },
            100.0,
        );
        legacy_store.set(SlotId::InputMode, SlotValue::InputMode(InputKind::Voice), 100.0);
        legacy_store.set(
            SlotId::HeadPosture,
            SlotValue::HeadPosture {
                posture: PostureKind::Sitting,
                secs: 1800,
            },
            100.0,
        );

        let mut epoch = ContextEpochState::new(ContextTier::Daily131K, "2026-12-30".into());
        let card = sample_card();
        let about = vec!["prefers oolong tea".to_string()];
        let reqs = vec!["be concise when coding".to_string()];
        let attitudes = vec!["calm about late-night coding".to_string()];
        let narrative = vec!["watched rain together".to_string()];
        let memories = vec![(11i64, "talked about ramen yesterday".to_string())];
        let turn1 = CurrentTurnInput {
            user_text: "still coding",
            recalled_memories: &memories,
            transient_events: &[],
            time_anchor: Some("22:30"),
            beat_mode: BeatMode::Single,
            trigger_note: None,
            intimacy_mutual: false,
            now: 110.0,
        };

        let mut last_revs = HashMap::new();
        let a1 = InputAssembler::assemble(&InputAssembleRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &sense_store,
            epoch: &epoch,
            card: &card,
            user_understanding: &about,
            requirements_her_text: &reqs,
            relationship_stage: 3,
            lived_attitudes: &attitudes,
            self_narrative: &narrative,
            turn: &turn1,
            last_sense_revisions: &last_revs,
            foreground_allowlist: None,
        });
        let legacy1 = assemble_5layer_messages(&Assemble5LayerRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &legacy_store,
            epoch: &epoch,
            card: &card,
            user_understanding: &about,
            requirements_her_text: &reqs,
            relationship_stage: 3,
            lived_attitudes: &attitudes,
            self_narrative: &narrative,
            turn: &turn1,
            attention_focus_slots: None,
            spatiotemporal_cues: vec![SpatiotemporalCue::ProlongedStillPosture { mins: 60 }],
        });

        // 100% parity on L1, L2, L3, full system prompt, L5 content, and StateAnchor!
        assert_eq!(a1.system_l1, legacy1.system_l1);
        assert_eq!(a1.system_l2, legacy1.system_l2);
        assert_eq!(a1.system_l3, legacy1.system_l3);
        assert_eq!(a1.messages[0].1, legacy1.messages[0].1);
        assert_eq!(a1.current_user_content, legacy1.current_user_content);
        assert_eq!(a1.emitted_memory_ids, legacy1.emitted_memory_ids);
        // Declarative suppression hid HeadPosture in both assemblers.
        assert!(!a1
            .emitted_revisions
            .iter()
            .any(|(id, _)| *id == SenseSlotId::HeadPosture));

        // Turn 2: KV prefix (system + turn 1) stays byte-identical and delta suppresses unchanged slots & memory #11.
        for &(id, rev) in &a1.emitted_revisions {
            last_revs.insert(id, rev);
        }
        epoch.append_turn(HistoryTurn::new(HistoryTurnInput {
            event_id: Some(1),
            ts: 110.0,
            user_msg_content: a1.current_user_content.clone(),
            assistant_raw_json: r#"{"inner_thought":"ok","voice":"ok"}"#.into(),
            memory_ids: a1.emitted_memory_ids.clone(),
            approx_tokens: 120,
            is_topic_boundary: false,
            is_epoch_head: true,
        }));
        let memories_t2 = vec![
            (11i64, "talked about ramen yesterday".to_string()),
            (12i64, "bought matcha biscuits".to_string()),
        ];
        let turn2 = CurrentTurnInput {
            user_text: "taking a break",
            recalled_memories: &memories_t2,
            beat_mode: BeatMode::Double,
            now: 130.0,
            ..Default::default()
        };
        let a2 = InputAssembler::assemble(&InputAssembleRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &sense_store,
            epoch: &epoch,
            card: &card,
            user_understanding: &about,
            requirements_her_text: &reqs,
            relationship_stage: 3,
            lived_attitudes: &attitudes,
            self_narrative: &narrative,
            turn: &turn2,
            last_sense_revisions: &last_revs,
            foreground_allowlist: None,
        });
        assert!(!a2.is_epoch_head);
        assert_eq!(a2.messages[0].1, a1.messages[0].1);
        assert_eq!(a2.messages[1].1, a1.messages[1].1);
        assert!(a2.emitted_revisions.is_empty());
        assert_eq!(a2.emitted_memory_ids, vec![12]);
        assert!(a2.current_user_content.contains("bought matcha biscuits"));
        assert!(!a2.current_user_content.contains("talked about ramen yesterday"));
    }

    #[test]
    fn intimate_phase_slot_owns_mutual_signal_in_canonical_order_with_delta_dedup() {
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        let caps = CapabilitySet::new([true; 19], empty_gate());
        let mut store = SenseSlotStore::from_capabilities(&caps);
        store
            .set_payload(
                SenseSlotId::HerSomatic,
                SensePayload::Value(SlotValue::HerSomatic(SomaticKind::Afterglow)),
                100.0,
            )
            .unwrap();
        store
            .set_payload(
                SenseSlotId::IntimatePhase,
                SensePayload::IntimacyMutualSignal,
                100.0,
            )
            .unwrap();
        store
            .set_payload(
                SenseSlotId::BackAfter,
                SensePayload::Value(SlotValue::BackAfter { secs: 120 }),
                100.0,
            )
            .unwrap();

        let mut epoch = ContextEpochState::new(ContextTier::Daily131K, "2026-12-30".into());
        let card = sample_card();
        let mut last_revs = HashMap::new();
        let turn1 = CurrentTurnInput {
            user_text: "hi",
            beat_mode: BeatMode::Single,
            now: 105.0,
            ..Default::default()
        };
        let a1 = InputAssembler::assemble(&InputAssembleRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &store,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 3,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &turn1,
            last_sense_revisions: &last_revs,
            foreground_allowlist: None,
        });
        let ids: Vec<SenseSlotId> = a1.emitted_revisions.iter().map(|(id, _)| *id).collect();
        assert_eq!(
            ids,
            vec![
                SenseSlotId::HerSomatic,
                SenseSlotId::IntimatePhase,
                SenseSlotId::BackAfter,
            ]
        );
        let mutual_line = her.text(PromptKey::IntimacyMutualSignal).into_string();
        assert!(a1.current_user_content.contains(&mutual_line));

        // Turn 2 (Delta): unchanged IntimatePhase slot is NOT re-emitted.
        for &(id, rev) in &a1.emitted_revisions {
            last_revs.insert(id, rev);
        }
        epoch.append_turn(HistoryTurn::new(HistoryTurnInput {
            event_id: Some(1),
            ts: 105.0,
            user_msg_content: a1.current_user_content.clone(),
            assistant_raw_json: r#"{"inner_thought":"ok","voice":"ok"}"#.into(),
            memory_ids: Vec::new(),
            approx_tokens: 60,
            is_topic_boundary: false,
            is_epoch_head: true,
        }));
        let turn2 = CurrentTurnInput {
            user_text: "still here",
            beat_mode: BeatMode::Single,
            intimacy_mutual: true,
            now: 110.0,
            ..Default::default()
        };
        let a2 = InputAssembler::assemble(&InputAssembleRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &caps,
            slots: &store,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 3,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &turn2,
            last_sense_revisions: &last_revs,
            foreground_allowlist: None,
        });
        assert!(a2.emitted_revisions.is_empty());
        assert!(!a2.current_user_content.contains(&mutual_line));
    }

    #[test]
    fn capability_turn_scoped_photo_and_screen_revert_cleanly_across_l2_l5_and_anchor() {
        let ctx = LocaleContext::new(Lang::Zh);
        let her = ctx.her();
        let base_caps = CapabilitySet::new([false; 19], empty_gate());
        let photo_caps = base_caps.with_turn_inputs(TurnInputPresence {
            photo_now: true,
            screen_now: false,
        });
        let mut store = SenseSlotStore::from_capabilities(&photo_caps);
        store
            .set_payload(
                SenseSlotId::CameraScene,
                SensePayload::Value(SlotValue::CameraScene {
                    description: "tea cup".into(),
                }),
                100.0,
            )
            .unwrap();

        let epoch = ContextEpochState::new(ContextTier::Daily131K, "2026-12-30".into());
        let card = sample_card();
        let mut revs = HashMap::new();
        let turn1 = CurrentTurnInput {
            user_text: "look",
            beat_mode: BeatMode::Single,
            now: 100.0,
            ..Default::default()
        };
        let closed_sight = her.text(PromptKey::ClosedSight).into_string();

        let out1 = InputAssembler::assemble(&InputAssembleRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &photo_caps,
            slots: &store,
            epoch: &epoch,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &turn1,
            last_sense_revisions: &revs,
            foreground_allowlist: None,
        });
        assert!(!out1.system_l2.contains(&closed_sight));
        assert!(out1.current_user_content.contains("tea cup"));
        assert_eq!(out1.state_anchor, photo_caps.render_state_anchor(&her).into_string());
        for &(id, rev) in &out1.emitted_revisions {
            revs.insert(id, rev);
        }

        // Next turn drops photo_now -> apply_capabilities(&base_caps) reverts cleanly to Off!
        store.apply_capabilities(&base_caps);
        let mut epoch2 = epoch.clone();
        epoch2.append_turn(HistoryTurn::new(HistoryTurnInput {
            event_id: Some(1),
            ts: 100.0,
            user_msg_content: out1.current_user_content.clone(),
            assistant_raw_json: r#"{"inner_thought":"ok","voice":"ok"}"#.into(),
            memory_ids: Vec::new(),
            approx_tokens: 60,
            is_topic_boundary: false,
            is_epoch_head: true,
        }));
        let out2 = InputAssembler::assemble(&InputAssembleRequest {
            her: &her,
            his_lang: Lang::Zh,
            caps: &base_caps,
            slots: &store,
            epoch: &epoch2,
            card: &card,
            user_understanding: &[],
            requirements_her_text: &[],
            relationship_stage: 2,
            lived_attitudes: &[],
            self_narrative: &[],
            turn: &CurrentTurnInput {
                user_text: "next",
                beat_mode: BeatMode::Single,
                now: 110.0,
                ..Default::default()
            },
            last_sense_revisions: &revs,
            foreground_allowlist: None,
        });
        assert!(out2.system_l2.contains(&closed_sight));
        assert!(out2.current_user_content.contains(&closed_sight));
        assert!(!out2.current_user_content.contains("tea cup"));
        assert_eq!(out2.state_anchor, base_caps.render_state_anchor(&her).into_string());
    }
}
