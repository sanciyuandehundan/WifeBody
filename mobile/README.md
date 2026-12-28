# WifeBody Mobile Companion

iOS and Android clients connect to the same desktop `WifeBody` instance. Character identity, memory, emotion, and continuity follow the active desktop character. The phone handles interaction, authorized perception, and playback only—phones never run local models.

Full wire specification: [protocol.md](protocol.md).

## First-Time Pairing & Daily Use

1. Launch `Wife.exe` and open **Settings -> Mobile**. Connect phone and PC to the same Wi-Fi, click **Show Pairing QR**, and scan on the phone. Pairing QR codes are single-use and expire after 5 minutes or on cancel.
2. **Chat & Voice Calls**: Send text, push-to-talk voice messages, camera photos, gallery photos, play voice replies, or open shared video links. Tap the call button for real-time voice calls with toggles for near-PC, sleep mode, mute, and speakerphone. Call captions remain visible for 2 seconds after she finishes speaking.
3. **Themes & Preferences**: Choose System, Cream Day, or Candlelight Night themes, plus voice-reply and auto-play preferences. iOS 26 uses native Liquid Glass surfaces (falling back to warm opaque surfaces when Reduce Transparency is enabled or on iOS 16–25). Desktop windows remain opaque.
4. **Mobile Voiceprint**: Stored separately from the desktop microphone profile on the PC. Record one utterance at a time after PC confirmation (5 utterances per batch; additional enrollment supported). Clearing chat affects only the current character's local phone history; clearing voiceprints requires separate confirmation.
5. **Avatars**: Follow the active character automatically, preferring the host avatar with local fallback support.

## Headphones & PC Audio Relay

Supports standard wired, USB, and Bluetooth stereo headphones (neutral default acoustic profile + optional in-ear profile; zero single-brand hardware lock-in). Handing off between desktop and phone preserves continuity without fabricating a new headphone-put-on event.

- Select a playback endpoint in PC **Settings -> Mobile**, then tap the headphone relay icon in chat. Toggle sitting/lying posture, recenter forward orientation, and balance PC media, her voice, and sleep audio independently.
- PC media capture mirrors the selected WASAPI output without muting the physical device. Removing headphones pauses relay instead of switching to the phone speaker. Stop headphone relay before placing a real-time call.
- Blank binaural soundstage (`reverb=0.0`). Authentic foley is mixed by the host; missing clips stay silent (the phone never synthesizes fake white noise). Pre-spatialized stereo plays directly; scripted mono tracks rotate with head orientation and support `cup_ear` near-ear resonance. Final SPL depends on system volume and headphone hardware.
- Android's headphone panel provides sleep mode and mute controls.

## Transport, Privacy & Remote Reachability

- The local PC bridge (`pc/`) connects to `ws://127.0.0.1:18765/v1/addon` via `AddonSDKWife` as `wife-mobile`. Phone-to-PC communication uses [WifeLink v2](protocol.md), prioritizing USB > LAN/Wi-Fi > BLE for chat and headphone relay (real-time voice calls require UDP).
- All mobile sensors (camera frames, heart rate via standard BLE `0x180D` or authorized HealthKit, health/sleep summaries, motion, and device state) default to **OFF** and activate only when both phone and desktop permissions are enabled. Camera perception frames stay strictly in memory and never enter the photo library.
- Background keep-alive (optional on iOS) increases battery usage; disabling it retrieves queued messages on foreground open or background refresh. Lock-screen sleep mode runs independently until stopped, disconnected, or interrupted by a system call.

### Nearby (Home / Desk)
1. **Same Wi-Fi**: Direct automatic LAN connection after pairing.
2. **USB Direct (iPhone)**: Lossless PCM audio and lowest latency over cable without enabling Personal Hotspot.
3. **Personal Hotspot (BT PAN / USB)**: Enable **Hotspot Traffic Guard** on the PC (requires elevation) so Windows routes only direct PC-to-phone traffic over those adapters without leaking general internet traffic over cellular data. Standard Wi-Fi hotspots are unaffected.

### Away From Home (Direct End-to-End, Zero Third-Party Relay)
The phone dials the home PC's public IPv6 address or mapped public IPv4 UDP port `18766` (allow UDP 18766 in both router and Windows Firewall).
- **Encrypted Self-IMAP Draft Beacon**: Configure an IMAP host (default TLS port 993), account, and app-specific password on the PC (stored via Windows DPAPI; synced over encrypted session to iPhone Keychain). When the home IP changes, the PC writes an encrypted beacon to its own Drafts folder (no SMTP email sent). The phone checks Drafts only when direct dialing fails.
- **Manual Encrypted Address / QR**: Copy or scan a per-device `wife://here` address beacon from the PC to update the remote address without re-pairing or replacing pairing key `K`.
- **Direct IPv6 / Public DHT (BEP 5/42/43/44) / Home-Only**: Optional discovery modes. Once resolved, all chat, audio, and photos travel 100% end-to-end encrypted directly between phone and PC.

## Build & Verification

### PC Bridge (`pc/`)
Keep `WifeBody` and `AddonSDKWife` in sibling directories for development. Requires Python 3.10+ (and a C11 compiler for native audio tests):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
```

`pc/data/` stores device registrations, preferences, and pending queues—never commit it to Git.

#### Local PC Bridge Control API
When `mobile_enabled` is on, `WifeBody` runs `mobile/pc/main.py --headless` on UDP `18766`, writing `pc/wife-binding.json` and atomically publishing `pc/data/ctrl.json` (`port`, `token`, `pid`). Send UTF-8 JSON requests to `http://127.0.0.1:<port>` with `Authorization: Bearer <token>` (`401` unauthorized, `400` with `error` on invalid params):

| Endpoint | Behavior |
|---|---|
| `GET /v1/status` | Online phones, paired devices, addressing mode, relay, hotspot guard, audio endpoints, startup toggle, mail (`has_password` only), and active pairing state. |
| `POST /v1/pair/begin`, `/v1/pair/cancel` | Start (returns `uri`, 5-min `expires_at`, boolean `qr_matrix` with 2-cell quiet zone) or cancel one-time pairing. |
| `POST /v1/device/here_uri`, `/v1/device/forget` | Given `dev`, generate a device-specific encrypted `uri`/`qr_matrix` (`has_away`) or disconnect and erase the device key. |
| `POST /v1/settings` | Update `relay_endpoint`, `relay_bluetooth`, `relay_remote`, `find` (`mail`/`ipv6`/`dht`/`pair`), `mapped_ipv4`, or `starts_with_windows`; returns `ok` and full `status`. |
| `POST /v1/pan_guard` | Toggle boolean `enabled` for hotspot route guard; returns `ok`, `available`, `protected`, `message`. |
| `POST /v1/mail`, `/v1/mail/clear` | Save/test (`test=true`) IMAP beacon settings (`host`, `port`, `user`, `password`) or clear stored credentials. |
| `POST /v1/shutdown` | Graceful bridge shutdown (removes `ctrl.json`). |

### iOS (`ios/`)
`ios/App` (SwiftUI UI & device services) and `ios/WifeLink` (protocol, binaural positioning, C audio ring), targeting iOS 16+ with Xcode 26 and XcodeGen. [GitHub Actions CI](../.github/workflows/ios.yml) runs `swift test`, native audio tests, project generation, and Release build on `macos-26`, outputting `Wife-unsigned.ipa`.

### Android (`android/`)
Requires JDK 21, Android SDK 37, Build Tools 36.1.0, NDK 29.0.14206865, and CMake 3.31.6. Set `sdk.dir` in `android/local.properties`, place `libopus 1.5.2` source in `android/third_party/opus/`, and run `.\gradlew.bat :app:testDebugUnitTest :app:assembleDebug` inside `android/`. Cross-platform protocol test vectors live in `pc/tests/vectors.json`.

License: [AGPL-3.0-only](LICENSE) | [iOS Third-Party Notices](ios/App/THIRD_PARTY_NOTICES.txt) | [Android Third-Party Notices](android/app/src/main/assets/THIRD_PARTY_NOTICES.txt)
