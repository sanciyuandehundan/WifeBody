# Host Dialogue Contract

Both realtime inference and offline rendering (`wife-render.exe`) generate the system messages and current turn solely through [snapshot.rs](../crates/wife-mind/src/cognition/snapshot.rs) (`assemble_5layer_messages`). [protocol.rs](../crates/wife-mind/src/core_types/protocol.rs) defines `SpeechContract`, `Decoder`, `BeatMode`, `validate_body`, and the single canonical `fsm_schema()` contract. The active native `.w4m` v2 brain manifest determines the runtime layout.

## 5-Layer KV-Cache Layout

- **L1 (`system_l1`)**: Eternal core instructions from `locales/ja/prompt_core.toml`. Byte-stable across all turns and across all 5 `BeatMode` switches (`Single` / `Double` / `Proactive` / `Silent` / `Continue`) so the 144K/40K KV prefix stays cache-hot.
- **L2 (`system_l2`)**: Gated positive capabilities and legal `body` enums for the active presence carrier (`locales/ja/prompt_capabilities.toml`).
- **L3 (`system_l3`)**: Slow-changing character card v6, confirmed understanding of him, active lived attitudes (`lived_attitudes`), requirements, relationship stage, and episodic bridge (all rendered in `her_lang = ja`).
- **L4 (`messages[1..=2N]`)**: Strictly append-only committed history turns (only committed once actually delivered, including proactive, continuation, and bedtime turns; interrupted turns commit only delivered tokens).
- **L5 (`messages[2N+1]`)**: Current turn snapshot (on epoch head) or incremental slot delta across the 38 `LiveWorld` `SlotId`s ([slots.rs](../crates/wife-mind/src/core_types/slots.rs)), transient events, deduplicated recalled `WifeMemory v2` memories, time anchor, his raw utterance, and the per-turn `[beat]` instruction (`BeatMode`).

## Context, Language Separation & Senses

- **Strict `her_lang = ja` vs. `his_lang` Separation**: Companion speech and companion prompt context are **pure Japanese only** (`normalize_primary_language` always resolves to `"ja"`; non-Japanese `zh`/`en` companion characters are permanently retired). User UI labels, error messages, user ASR input, and real-time host-translated subtitles follow `his_lang` (`locales/{zh,ja,en}/*.toml`).
- Timestamps carry explicit timezone offsets. Timeline entries record `ts` (event time) and `received_at` (arrival time) in Unix seconds.
- Window entries use `modality=window` with `process`, `title`, `activity`, and `watching_video`. Program display names reuse OS process/window metadata with zero hardcoded third-party app tables.
- External sensor text is isolated by JSON/field protocol boundaries with zero regex sanitization or natural-language word filtering.
- Intimacy state uses `relationship.stage` (`S0–S4`), `intimacy_tier` (`0–3`), `sex_count` (`L0–L3`), and `SlotId::IntimatePhase` (`approach` / `mutual` / `slower` / `aftercare`).
- Carrier states and posture constraints follow [emotional_audio_and_nsfw_asmr_design.md](emotional_audio_and_nsfw_asmr_design.md). Posture comes from authorized live sensors or `PostureKind::Unknown` (never fabricated).

## Output Contract (Pure-Japanese `voice` + `voice_kana` & Vocal `body`)

- Every spoken beat emits pure Japanese **`voice`** alongside optional **`voice_kana`** (pure kana pronunciation guide with zero ASCII letters and zero `<think>` tags, validated by `parse_voice_kana_field`), never mixing dual kanji+kana inside `voice` and never emitting simultaneous `voice` + `reply`. The host asynchronously translates `voice` into `his_lang` subtitles on a non-preemptible `subtitle` branch.
- **Tier-2 Vocal & Spatial `body` Object**: Atomically validated by `validate_body` (any unknown key, wrong type, illegal enum, or empty object rejects the whole `body` block without partial retention). Supports spatial/posture/contact fields (`head`, `lr`, `sector`, `hand`, `hand_act`, `oral`, `contact`, `pursue`) and vocal steering controls (`tone`, `mood`, `pace`, boolean `whisper_tail`) so `ZONOS3-Mini` vocal steering applies immediately from chunk 0.
- Ordinary replies (`BeatMode::Single`, `BeatMode::Continue`, and trailing on `BeatMode::Double`) output top-level `inner_thought`. `BeatMode::Proactive` and `BeatMode::Silent` output top-level first-person `interpretation` followed by `inner_thought`. `BeatMode::Silent` omits/forbids the `voice` key entirely (sending `"voice"` fails validation), while `BeatMode::Single` permits `"voice": ""` when `body` carries independent motion (`body.is_some_and(has_independent_motion)`).
- Primary dialogue (`Speech`) runs **100% free generation** (no FSM schema attached) to unlock lossless stochastic `blk.40` MTP speculative decoding. Auxiliary structured channels (`listen`, `act`, `calculator`, `reflection`, `profile_single_pass`, `episodic_bridge`, `vision`, `subtitle`) use native Rust JSON Schema FSM decoding with Forced-Token Fast-Forward.
- `BeatMode::Double` primary-beat rules, runaway ceilings (`RUNAWAY_MAX_TOKENS` / `RUNAWAY_MAX_CHARS`, never tight artificial reply caps), and `follow_beat.pause_ms` bounds (`PAUSE_MS = (800, 1600)`) are sourced solely from [protocol.rs](../crates/wife-mind/src/core_types/protocol.rs) and [protocol_contract.json](../resources/protocol_contract.json).

## Training Version Isolation

Offline training and calibration rounds invoke strictly the frozen `wife-render.exe` compiled for that isolated round. Updating the host contract requires starting a new isolated round with a freshly built `wife-render.exe`—never mutating frozen historical rounds or hand-stitching prompts externally.
