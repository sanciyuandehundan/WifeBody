# WifeLink v2 Mobile-to-PC Protocol

`pc/mobile`, `ios/WifeLink`, and `android/app/src/main/java/io/wife/mobile/link` share identical pairing, session, and packet framing rules. Byte-exact cross-platform test vectors live in `pc/tests/vectors.json`; adding optional application JSON fields never alters cryptographic primitives, packet headers, or test vectors.

## Host Boundary

The PC bridge connects to native Rust `WifeBody` at `ws://127.0.0.1:18765/v1/addon` as `wife-mobile` via `AddonSDKWife`. Phones connect exclusively to the user's PC; identity, memory, and brain inference stay strictly on the host. No third-party STUN, relay, or push servers are used (public DHT is optional for encrypted address discovery only).

| Flow | Bridge <-> Host Interaction |
|---|---|
| Presence | `health` syncs `name`, `character`, `awake`, `mobile_sleep`, and `sensory_gates`. `subscribe` updates context, audio ownership, and call routing; `presence` signals desktop away status. |
| Avatar | When `health.avatar_id` is non-empty, bridge fetches Base64 JPEG via `avatar` and re-encodes as URL-safe `b64` for WifeLink; otherwise falls back to PC-configured per-character avatar. |
| Chat | `stt` uploads 16 kHz mono WAV (`speaker=phone`). `see` uploads JPEG and places the visual description into `input.seen`. `input` submits message ID, character, session, and `input_type`. `voice` requests live voice only; when `voice_allowed=false`, text displays without audio (or later fetches WAV via `tts` by `turn_id` when permitted). |
| Live Audio | `send_uplink_audio` streams PCM16 under one stream ID (terminated by an empty chunk). Downlink `binary.start`, chunks, and `binary.end` dispatch via SDK; playback completion reports back through `audio-result`. |
| Relay & Sleep | `mobile.relay` leases/renews/releases playback routing; `mobile.sleep` sets sleep mode explicitly by `session` and boolean `on` (never inferred from chat text). `relay.script` binds spatial trajectories by stream ID. |
| Voiceprint | `voiceprint` supports `action=count/add/clear` (WAV attached only for `add`). Bridge trusts host `count` and returns errors without mutating local counts. |

## Cryptographic Notation

- `hk(ikm, info, n=32)`: HKDF-SHA256 with fixed salt `b"wife-mobile/1"` and byte string `info`.
- `seal(key, obj, aad)`: `nonce (12 random bytes) || ChaCha20-Poly1305(key, nonce, utf8(compact_json(obj)), aad)`; `open` is the inverse.
- `b64`: unpadded base64url. `ms`: Unix timestamp in milliseconds.
- Handshake messages carry `t` (ms) and `id` (random 8-byte `b64`); receivers reject timestamps skewed by more than 5 minutes and duplicate `id`s.
- Endpoints format as `"1.2.3.4:5"` or `"[2001:db8::1]:5"`.

## Ports & Packet Prefixes

The PC binds UDP port `18766` on IPv4 and IPv6; phones use ephemeral OS-assigned ports. Leading bytes demultiplex packets: `d` (bencoded DHT dictionary), `WP1` (pairing), `WM1` (handshake), `WC` (encrypted session).

## One-Time Pairing (`WP1`)

1. PC generates a one-time 32-byte secret `S` and ephemeral X25519 keypair `pc` in memory only (discarded after 5 minutes, cancel, or completion; never written to disk).
2. QR URI: `wife://pair?v=1&pc=<b64(pc_pub)>&s=<b64(S)>&n=<url_encoded_pc_name>&l=<ip:port,...>`.
3. Phone generates ephemeral X25519 keypair `ph` and derives link key `K = hk(X25519(ph_priv, pc_pub) || S, b"link" || pc_pub || ph_pub)`. Passive QR capture cannot compute `K`.
4. Phone sends to each `l` address (and `255.255.255.255:18766` on platforms permitting broadcast):
   `b"WP1" || ph_pub || seal(hk(S, b"pair"), {"name", "t", "id"}, aad=b"WP1" || ph_pub)`.
5. PC decrypts with active `S`, computes `K`, assigns an 8-byte `dev` ID, saves `{dev, name, K}` (`K` protected with Windows DPAPI), erases `S`, and replies:
   `b"WP1" || ph_pub || seal(K, {"type":"paired","dev":b64(dev), ...here fields...}, aad=b"WP1" || ph_pub)`.
6. Phone verifies `K`, stores `K`, `dev`, and `here` in OS secure storage (Android Keystore / iOS Keychain), and discards `ph_priv`. `K` is never displayed in UI. Forgetting a device on PC deletes `K` permanently.

## Handshake (`WM1`)

Wrapped as `b"WM1" || dev || seal(K, msg, aad=b"WM1" || dev)`. PC replies to the observed source address.

| Message | Direction | Payload |
|---|---|---|
| `where` | Phone -> PC | LAN discovery on app launch, foreground, or Wi-Fi connect. |
| `here` | PC -> Phone | `{"name","find","lan":[...],"away":[...],"nodes":[...]}` (`find` in `mail`/`ipv6`/`dht`/`pair`). |
| `offer` | Phone -> PC | `{"sid":b64(4B),"e":b64(ephemeral_x25519_pub),"ping":secs}`. |
| `answer` | PC -> Phone | `{"sid","re":offer_id,"e":b64(pc_ephemeral_pub)}`. |

Dialing sends `offer` every 500 ms up to 5 seconds across candidate LAN/away addresses; the first valid `answer` wins and supersedes any previous session for the same `dev`.

## Direct LAN, USB & Hotspot Traffic Guard

Same-Wi-Fi connects directly over LAN; USB cable on iOS carries lossless audio with lowest latency. When using Personal Hotspot (BT PAN or USB hotspot adapters), PC **Hotspot Traffic Guard** configures `IgnoreDefaultRoutes Enabled`, `RouterDiscovery Disabled`, `InterfaceMetric 9999`, and removes `0.0.0.0/0` and `::/0` on those adapters only (leaving normal Wi-Fi untouched) so direct phone links stay intact without leaking PC internet traffic over cellular. The bridge audits every 30 s and reports `state.bt_pan_protected`.

## Remote Discovery (`find` Modes)

All remote modes require direct reachability to home PC UDP `18766` (IPv6 firewall allow or IPv4 port forward + Windows Firewall rule).

| Mode | Behavior |
|---|---|
| `mail` | On 5 s dial timeout, client fetches latest encrypted beacon from its own IMAP Drafts folder (`aad=b"wife-mail/1" \|\| dev`, subject `[WifeLink] <b64(dev)>`, body `WME1:<b64(dev)>:<b64(payload)>`). PC writes on change and every 6 h via TLS IMAP 993 `APPEND` (no SMTP/push); cleans superseded authenticated drafts via `UID EXPUNGE` when UIDPLUS is supported. |
| `ipv6` | Updates `away` on pairing, LAN `here`, or in-session `here` pushes; supports manual encrypted `wife://here?v=1&d=<b64(dev)>&p=<b64(payload)>` (`aad=b"wife-here/1" \|\| dev`). |
| `dht` | BEP 5/42/43/44 mutable item (`salt=b"pc"`, daily Ed25519 key derived via `hk(K, b"dht" \|\| be32(day))`, `seal(K, here, aad=b"pc") <= 1000 B`). PC republishes hourly; phone queries read-only (`"ro":1`) only on dial failure using PC-supplied nodes. |
| `pair` | Retains paired or manually imported `away` address while continuing LAN updates. |

Encrypted beacons omit `nodes`, `type`, `id`, and keys, remain valid offline without the 5-minute handshake window, and match the `beacon` vectors in `pc/tests/vectors.json`.

## Encrypted Session (`WC`)

- **Forward-Secret Session Keys**: `ks = hk(X25519(my_e_priv, peer_e_pub) || K, b"call" || sid || e_phone || e_pc, 64)` -> first 32 B phone->PC, last 32 B PC->phone. Ephemeral keys are wiped after derivation.
- **Packet Format**: `b"WC" || sid(4) || n(8, be64 starting at 1 per direction) || ChaCha20-Poly1305(dir_key, nonce=0x00000000||n, plaintext, aad=first_14_bytes)`.
- **Anti-Replay & Roaming**: 64-packet sliding window; PC updates peer endpoint on each authenticated packet.
- **Ping Cadence**: Foreground 5 s, background/standby 45 s; disconnect after `4 * ping` (min 20 s) without authenticated packets.

### Plaintext Frame Types
| Type | Payload |
|---|---|
| `0x01` ping / `0x02` pong | 8-byte ms timestamp echoed back for NAT keepalive. |
| `0x03` voice | 2-byte seq + one 20 ms Opus frame (uplink: 16 kHz mono 24 kbps voice; downlink: 48 kHz stereo 64 kbps for calls/sleep when `sleep:true`, ~80 ms jitter buffer). |
| `0x04` msg | 4-byte seq + 1-byte `more` (`0` last, `1` more) + up to 1000 B UTF-8 JSON fragment (32-fragment window, 300 ms retransmit, 8 MiB PC reassembly cap). |
| `0x05` ack | 4-byte highest contiguous received message seq. |
| `0x06` bye | Graceful session close. |
| `0x07` relay | Unretransmitted live audio relay record (<= 1200 B over UDP). |

### Session JSON Messages
Chat messages carry random 8-byte `id` (`b64`) and `t` (`ms`). Delivery is acknowledged via `got` (`ids: [{"id", "rev"}]`) with per-device 200-item pending queues on PC and strict ID deduplication on both ends.

- **Phone -> PC**:
  - `hello` (`app`: `open`/`standby`/`fetch`, `avatar_id`, `voice_replies`, `device_state`, `sleep`, optional `need_mail`)
  - `prefs` (`voice_replies`, `device_state`), `state` (`avatar_id`), `bt-pan` (`on`), `relay-retry`, `pace` (`ping`)
  - `say` (`id`, `t`, `text`, optional `voice`), `voice` (`id`, `t`, `ms`, `opus` as length-prefixed frames), `photo` (`id`, `t`, `jpeg` <= 1600 px long edge, optional `text`/`voice`)
  - `call` (`on`, `near`), `sleep` (`on`), `enroll` (`opus` or `clear:true`)
  - Optional gated telemetry (all default OFF; forwarded only when authorized on both phone and host):
    - `camera_frame` (`ts`, `trigger`, `facing`, `jpeg` 512 px short edge, memory-only -> `mobile.camera`)
    - `biometrics` (`source`, `bpm`, `baseline_bpm`, `delta_bpm`, `trend`, `quality`, `ts_ms` via standard BLE `0x180D` or authorized wearable/HealthKit sensor; 15 s or `>= 8 bpm` delta -> `mobile.biometrics`)
    - `health` (`ts`, optional `sleep`, `activity`, `workout`, `audio_exposure` -> `mobile.health`)
    - `life_state` (`ts`, optional `network`, `motion` >= 45 s sustain, `head` nod/shake/posture, `device` battery/charging/lock/headphone connection -> `mobile.life_state`)
- **PC -> Phone**:
  - `her` (`id`, `t`, `text`, optional `ms`/`opus`/`link`/`relay_stream`/`her`/`character`; duplicate `id` with bumped `rev` attaches voice to a text message)
  - `heard` (`id`, `text`, `ok`; `ok=false` when mobile voiceprint mismatches)
  - `reply` (`turn`, `text`, `final`, optional `voiced`), `cancel` (`turn`), `speech` (`turn`, `on`)
  - `state` (`name`, `character`, `avatar_id`, `awake`, `away`, `voiceprint`, `gates`: `camera`/`heart_rate`/`health_sleep`/`motion_activity`/`device_state`, optional `sleep`, `bt_pan_protected`)
  - `avatar` (`id`, `jpeg` 160x160), `sleep` (`on`, optional `note`), `voiceprint` (`count`, optional `error`), `here`, `mail_cfg` (when requested via `hello.need_mail` or forced sync)

## Dedicated Transports & Audio Relay (USB / UDP / BLE)

USB, UDP, and BLE sessions may stay open concurrently; messages and audio arbitrate strictly by **USB > UDP > BLE** (flushing stale buffers on switch). Real-time calls require UDP.

- **USB Tunnel**: Connects to `127.0.0.1:27015` forwarded to device `127.0.0.1:24680`. Handshake prefix `WMR1`, ephemeral X25519 + pairing key `K` via WifeLink HKDF, 4-byte length-prefixed ChaCha20-Poly1305 records (`aad=WMR1`, max 16 KiB).
- **BLE GATT**: Service `7b5c9f10-3e4a-4b2c-9d61-57494645424c`; characteristics `...9f11` (PC->phone framed write-with-response), `...9f12` (phone->PC framed notify), `...9f13` (PC->phone unacknowledged live audio datagrams). Handshake prefix `WMB1`, HKDF info `relay/ble/1`, explicit 8-byte sequence `n` (`aad=WMB1||n`), 64-packet anti-replay window, max 16 KiB per record. Optional `messages:true` negotiation enables Track 6 UTF-8 JSON session tunneling (`512 B` chunks, `4 MiB` max); optional `media_20ms:true` selects 960-frame Opus media packets when MTU permits (default 480 frames).
- **Relay Record Header**: Big-endian `u8 track, u64 route, u64 stream, u64 sample` (48 kHz sample clock). Tracks: `0` control JSON, `1` PC stereo media, `2` Wife mono, `3` sleep stereo, `4` spatial script JSON, `5` host-rendered stereo, `6` tunneled session JSON. USB carries 16-bit LE PCM; BLE/UDP carry 48 kHz Opus.
- **Acoustic Rules**: WASAPI loopback mirrors 48 kHz stereo by exact endpoint ID without opening the PC mic. Both host and phone enforce `reverb=0.0` with zero synthetic white noise. Optional `relay.script` (`rate`, `start`, `frames`, `voiceFrames`, `moveFrames`, `positions`, optional `contact`, `cup_ear`) drives head-tracked mono spatialization and 460 Hz / 1280 Hz / >3100 Hz `cup_ear` near-ear resonance (14 ms crossfade + unified limiter). Playback progress reports actual output samples (`progress`, `played`) per stream so host beat pauses and follow-beats trigger strictly on verified delivery.
