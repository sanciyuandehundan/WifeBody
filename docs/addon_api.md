# Host Add-on API

Desktop `WifeBody` and local add-ons communicate over a persistent bidirectional WebSocket at `ws://127.0.0.1:18765/v1/addon` (port configured via `addon_api_port`). Bindings, per-port tokens, and mobile pairing data stay strictly local on disk. Single binary uploads are capped at **32 MiB** (`MAX_UPLOAD_BYTES`).

Host implementation: [ws_server.rs](../crates/wife-services/src/outputs/addons/ws_server.rs) (Layer 2b, talking upstream strictly via `InboundSenseSink`, plus [frame.rs](../crates/wife-services/src/outputs/addons/frame.rs), [auth.rs](../crates/wife-services/src/outputs/addons/auth.rs), [actions.rs](../crates/wife-services/src/outputs/addons/actions.rs), [lease.rs](../crates/wife-services/src/outputs/addons/lease.rs), [mobile_relay.rs](../crates/wife-services/src/outputs/addons/mobile_relay.rs), and [process_mgr.rs](../crates/wife-services/src/outputs/addons/process_mgr.rs)). Client libraries (Python, Java, C#) and the Wire Protocol v1 spec live in the sibling `AddonSDKWife` repository.

## Zero-Fake-Success & Strict Layering

- Unavailable or dropped RPCs always return explicit error status (`503`)—the server never fabricates `{"accepted": true}` when a downstream capability is unavailable.
- `AddonApiServer::start()` fails fast on TCP bind failure.

## Dialogue Turn Lifecycle

1. **Handshake & `health`**: Authenticate via `AddonAuth::authenticate_http_request` + `hello`, then query `health` to record `character`, `name`, `avatar_id`, and `sensory_gates`. Service readiness flags reflect real `CapabilityHealth` of assembled local components; actual capture/playback still depends on live devices and authorization. Fetch `avatar` whenever `avatar_id` changes.
2. **Subscriptions (`subscribe`)**: Declare `session`, `topics`, and audio ownership per client. Subscribe to `reply.delta`, `reply.final`, `reply.cancel`, and `reply.audio_done` for streaming UI updates, correlating each turn by `turn_id` and distinguishing secondary beats via `follow_beat`.
3. **User Input (`input` / `user.message` / `mobile.text`)**: Submit authentic user `text` with `session`, `character`, `msg_id`, `input_type` (`text` / `voice` / `photo`), and optional `unsure`. Place image observations in `seen`. Route third-party voices, screen changes, and app facts through `events` / `state.update` (never submit media dialogue as user speech).
4. **Sync vs. Async Submission**: `wait=true` blocks for `reply`, `emotion`, `turn_id`, and `voice_allowed`; async calls return `accepted` immediately and stream results via subscriptions. Reuse `msg_id` on retries; re-check target character after switches.
5. **Voice Gating**: `voice` (or `present`) requests live Japanese `ZONOS3-Mini` TTS subject to global voice settings, input modality (mute-on-typing applies uniformly across PC, mobile, photos, and add-ons), and active character. When `voice_allowed=false`, display text/subtitles only.
6. **Cancellation (`cancel`)**: Scoped by `turn_id` to the caller's subscribed session. Report completed, cancelled, and unplayed streams distinctly.

## Audio, Observation & Voiceprints

- **Binary PCM Streaming & Multi-Chunk Uploads**: Outbound audio follows sample rate and channel count announced in `binary.start`. Inbound multi-chunk binary uploads use `upload.start` -> N binary chunks -> `upload.end`. Acknowledge playback via `audio-result` (`id`, `turn_id`, `samples`, `played`, `final`; exposed as `playback_finished` in SDKs). Mobile relay marks completion only after the final frame actually plays out samples.
- **Audio Routing & Overlays**: `subscribe` accepts `audio`, `has_target`, `desktop_audio`, `audio_owner`, `hide_desktop_captions`, and `hide_desktop_transcripts`. Hiding desktop overlays never alters saved preferences or stops ASR. Subscribe to `presence` for desktop `away` transitions.
- **ASR Lease (`listen`)**: Renew short leases (`listen`, `has_target`, `ttl_ms`) to receive `voice.final` while the user is actively focused inside an app with an in-world target; respect the returned `granted` flag. Distinct from the host brain's `Listen` comprehension task.
- **Media RPCs (`stt`, `voiceprint`, `see`, `tts`, `tts.cancel`, `character.info`, `history.get`)**: Mobile audio uploads use `speaker=phone` against the separate mobile `WeSpeaker CAM++` voiceprint store managed via `voiceprint` / `mobile.voiceprint` (`add`/`clear`/`count`). `see` runs vision description (returning unknown/error when unavailable). `tts` reuses existing turn audio when available and falls back to text/subtitles if synthesis is unavailable (never speaking `his_lang` subtitles through the Japanese voice).

## Tools & Capabilities

- Register callable actions via `tools.register` (name, self-contained JSON Schema parameters, timeout, cancellable flag). Host issues `tool.call`; add-ons reply via `tools.result` (`succeeded` / `failed` / `cancelled`) and honor `tool.cancel`. Only verified `succeeded` outcomes record an action as done—timeouts and disconnects never promote to success. Externally completed app actions report via `action-result`.
- `voice-bank` queries the active character's pre-generated add-on voice bank and returns `{ready_clips, lines, available, character, her_lang, reason}` (`reason` is `"ready"`, `"voice_bank_empty"`, or `"voice_bank_not_generated"`). App-supplied `context`, `state.update`, and `abilities` provide factual situational context only (routed into change-only `SlotId::ExternalContext` with `ExternalSourceKind::Addon`) and never grant device permissions.

## Mobile Bridge (`wife-mobile`)

Reserved add-on ID `wife-mobile` (`MOBILE_ADDON_ID`) handles chat, real-time calls, and headphone audio relay. Authorized telemetry channels map to `mobile.camera`, `mobile.photo`, `mobile.voice`, `mobile.voiceprint`, `mobile.biometrics`, `mobile.health`, `mobile.motion`, `mobile.device`, `mobile.life_state`, and `mobile.relay`; sleep mode toggles explicitly via `mobile.sleep` (`on: bool`). Phones act strictly as thin companion terminals—character identity, avatars, personality, memories, and voiceprint models are configured exclusively on the PC host, and phones never run local brains (`offline` returns `501` for mobile and `403` for other add-ons). See [Mobile Companion](../mobile/README.md).
