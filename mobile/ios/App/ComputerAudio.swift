import AVFoundation
import SwiftUI
import WifeLink

final class ComputerAudio: ObservableObject {
    @Published private(set) var enabled = false
    @Published private(set) var usbAvailable = false
    @Published private(set) var relayAvailable = false
    @Published private(set) var status = L("relay.status.off")
    @Published private(set) var tracking = false
    @Published private(set) var roomAnchored = false
    @Published private(set) var settling = false
    @Published var profile = HeadPose.Profile.desk { didSet { mixer.pose.profile = profile } }
    @Published var mediaVolume = 0.8 { didSet { mixer.mediaGain = Float(mediaVolume) } }
    @Published var wifeVolume = 0.8 { didSet { mixer.wifeGain = Float(wifeVolume) } }
    @Published var bedVolume = 0.6 { didSet { mixer.bedGain = Float(bedVolume) } }
    var spatialAudioEnabled: Bool = true { didSet { mixer.spatialAudioEnabled = spatialAudioEnabled } }
    var muted = false { didSet { mixer.muted = muted } }
    var relayMixer: RelayMixer? { mixer.running ? mixer : nil }
    var hasLiveVoice: Bool { mixer.hasLiveVoice }
    func relayedVoice(_ stream: UInt64) -> Bool { mixer.relayedVoice(stream) }
    var stopMessage: () -> Void = {}
    var voiceEnded: () -> Void = {}

    private enum Via: Int, Hashable {
        case bluetooth = 0, wireless = 1, usb = 2
        var label: String {
            switch self {
            case .bluetooth: return L("relay.via.bluetooth")
            case .wireless: return L("relay.via.wireless")
            case .usb: return L("relay.via.usb")
            }
        }
    }
    private struct Route: Equatable {
        let via: Via
        let token: UInt64
    }
    private let usb: RelayUSB
    private let ble: RelayBLE
    private let mixer = RelayMixer()
    private var effect: AVAudioUnit?
    private var creatingEffect = false
    private var session: Session?
    private var timer: DispatchSourceTimer?
    private var offered: [Via: Route] = [:]
    @Published private var active: Route?
    private var mediaStream: UInt64 = 0
    var activity: String? { active.map { $0.via.label + (settling ? L("relay.activity.sleep") : L("relay.activity.playing")) } }
    private var lastPulse = 0.0
    private var lastReady = 0.0
    private var nextPrepare = 0.0
    private var interrupted = false
    private var recording = false
    private var wantsBed = false
    private let incomingLock = NSLock()
    private var incoming: [(Data, Session)] = []
    private var draining = false

    init(usb: RelayUSB, ble: RelayBLE) {
        self.usb = usb
        self.ble = ble
        usb.record = { [weak self] in self?.receive($0, via: .usb) }
        ble.record = { [weak self] in self?.receive($0, via: .bluetooth) }
        mixer.report = { [weak self] stream, sample, whole, final in
            if final { DispatchQueue.main.async { [weak self] in self?.voiceEnded() } }
            guard let self, let active = self.active else { return }
            self.send(active, final ? "played" : "progress", stream: stream, sample: sample, info: ["whole": whole])
        }
        let notifications = NotificationCenter.default
        _ = notifications.addObserver(forName: AVAudioSession.routeChangeNotification, object: nil, queue: .main) {
            [weak self] _ in self?.routeChanged()
        }
        _ = notifications.addObserver(forName: .AVAudioEngineConfigurationChange, object: PhoneAudio.shared.engine, queue: .main) {
            [weak self] _ in DispatchQueue.main.async { self?.routeChanged() }
        }
        _ = notifications.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: .main) {
            [weak self] note in
            guard let self, self.enabled else { return }
            let type = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            self.interrupted = type == AVAudioSession.InterruptionType.began.rawValue
            if self.interrupted { self.pause(L("relay.status.interrupted")) }
            else { self.prepare() }
        }
    }

    func setEnabled(_ on: Bool) {
        if on && offered.isEmpty && session == nil {
            status = L("relay.status.paused")
            return
        }
        guard enabled != on else { return }
        enabled = on
        if !on {
            session?.message(["type": "relay-listen", "on": false])
            pause(L("relay.status.off"))
            timer?.cancel()
            timer = nil
            wantsBed = false
            return
        }
        if session != nil {
            session?.message(["type": "relay-listen", "on": true])
        }
        status = L("relay.status.preparing")
        let timer = DispatchSource.makeTimerSource(queue: .main)
        timer.schedule(deadline: .now(), repeating: .milliseconds(15), leeway: .milliseconds(3))
        timer.setEventHandler { [weak self] in self?.tick() }
        timer.resume()
        self.timer = timer
        lastReady = -100
        nextPrepare = 0
        prepare()
    }

    func setSession(_ session: Session?) {
        if self.session === session { return }
        lost(.wireless)
        self.session = session
        refreshAvailability()
        if enabled, let session {
            session.message(["type": "relay-listen", "on": true])
        }
    }

    func usbEnded() {
        usbAvailable = false
        lost(.usb)
        refreshAvailability()
        if enabled && !relayAvailable {
            setEnabled(false)
        }
    }
    func bluetoothEnded() {
        lost(.bluetooth)
        refreshAvailability()
    }

    private func refreshAvailability() {
        usbAvailable = offered[.usb] != nil
        relayAvailable = !offered.isEmpty || session != nil
    }

    private func preferredOfferedRoute() -> Route? {
        if let r = offered[.usb] { return r }
        if let r = offered[.wireless] { return r }
        return offered[.bluetooth]
    }

    func enqueue(_ bytes: Data, session: Session) {
        incomingLock.lock()
        if incoming.count < 48 { incoming.append((bytes, session)) }
        let schedule = !draining
        draining = true
        incomingLock.unlock()
        if schedule { DispatchQueue.main.async { [weak self] in self?.drain() } }
    }

    private func drain() {
        incomingLock.lock()
        let packets = incoming
        incoming.removeAll(keepingCapacity: true)
        draining = false
        incomingLock.unlock()
        for (bytes, session) in packets where self.session === session {
            if let record = RelayRecord(bytes) { receive(record, via: .wireless) }
        }
    }

    func wireless(_ message: [String: Any]) {
        if message["type"] as? String == "relay-status" {
            if enabled && active == nil, let note = message["note"] as? String { status = note }
        } else if let bytes = (message["data"] as? String).flatMap(Crypto.unb64), let record = RelayRecord(bytes) {
            receive(record, via: .wireless)
        }
    }

    func prepareAnchorPanel() {
        if tracking { mixer.pose.requestCompassWindow(seconds: 5) }
        roomAnchored = mixer.pose.hasRoomAnchor
    }

    func calibrate() {
        if mixer.pose.calibrate() {
            roomAnchored = mixer.pose.hasRoomAnchor
            if let active { send(active, "calibrate", info: ["position": profile.rawValue]) }
        } else {
            status = L("relay.status.turn_head")
        }
    }

    func alignToRoom() {
        if mixer.pose.alignToRoom() {
            status = L("relay.status.room_aligned")
        } else if !mixer.pose.hasRoomAnchor {
            status = L("relay.status.calibrate_first")
        } else {
            status = L("relay.status.move_phone_away")
        }
    }

    func sleep() {
        guard let active else { return }
        wantsBed.toggle()
        send(active, "sleep", info: ["on": wantsBed])
    }

    func stopSleep() {
        wantsBed = false
        if let active {
            send(active, "sleep", info: ["on": false])
        }
        settling = false
    }

    func parkForRecording(voiceprint: Bool = false) -> (PhoneAudio.Mode, () -> Void) {
        // Always use voice-processed .record for voiceprint enrollment to match call acoustics; keep .bedRecord for normal relayed messages.
        let mode: PhoneAudio.Mode = (!voiceprint && PhoneAudio.shared.stereoHeadphones) ? .bedRecord : .record
        recording = true
        pause(L("relay.status.recording_paused"))
        return (mode, { [weak self] in
            guard let self else { return }
            self.recording = false
            self.nextPrepare = 0
            self.prepare()
        })
    }

    private func lost(_ via: Via) {
        offered.removeValue(forKey: via)
        if active?.via == via {
            clear()
            status = L("relay.status.paused")
        }
    }

    private func clear() {
        mixer.reset(wifi: false)
        active = nil
        mediaStream = 0
        settling = false
    }

    private func pause(_ note: String) {
        offered.values.forEach { send($0, "ready", info: ["on": false]) }
        if mixer.running { stopMessage() }
        clear()
        mixer.stop()
        tracking = false
        status = note
    }

    private func routeChanged() {
        guard enabled, !recording, !interrupted else { return }
        if mixer.running && (!PhoneAudio.shared.stereoHeadphones || !PhoneAudio.shared.engine.isRunning) {
            pause(L("relay.status.headphone_changed"))
        }
        prepare()
    }

    private func prepare() {
        guard enabled, !offered.isEmpty, !interrupted, !recording, !mixer.running else { return }
        guard let effect else {
            if !creatingEffect {
                creatingEffect = true
                RelayLimiter.make { [weak self] effect in
                    guard let self else { return }
                    self.creatingEffect = false
                    self.effect = effect
                    if effect == nil { self.status = L("relay.status.open_failed") }
                    else { self.prepare() }
                }
            }
            return
        }
        let now = ProcessInfo.processInfo.systemUptime
        guard now >= nextPrepare else { return }
        nextPrepare = now + 2
        do {
            try mixer.start(effect)
            status = L("relay.status.ready_preparing")
            lastReady = -100
        } catch {
            status = (error as? MicEncoder.Problem)?.errorDescription ?? L("relay.status.open_failed_reconnect")
        }
    }

    private func send(_ to: Route, _ action: String, stream: UInt64 = 0, sample: UInt64 = 0, info: [String: Any] = [:]) {
        let data = JSON.data(info.merging(["action": action]) { _, new in new })
        let record = RelayRecord(.control, route: to.token, stream: stream, sample: sample, payload: data)
        switch to.via {
        case .usb: usb.send(record, reliable: true)
        case .bluetooth: ble.send(record)
        case .wireless:
            if action == "played" || action == "sleep" {
                session?.confirmRelay(record.bytes)
            } else {
                session?.sendRelay(record.bytes)
            }
        }
    }

    private func receive(_ record: RelayRecord, via: Via) {
        let path = Route(via: via, token: record.route)
        if record.track == .control, let body = JSON.object(record.payload), body["action"] as? String == "offer" {
            offered[via] = path
            refreshAvailability()
            if !enabled {
                status = via == .usb ? L("relay.status.usb_ready") : L("relay.status.off")
            }
            if enabled {
                prepare()
                send(path, "ready", info: ["on": mixer.running])
            }
            return
        }
        guard enabled else { return }
        if record.track != .control {
            if path == active && mixer.running && (record.track != .media || record.stream == mediaStream) {
                if record.track == .media { lastPulse = ProcessInfo.processInfo.systemUptime }
                mixer.receive(record)
            }
            return
        }
        guard let body = JSON.object(record.payload), let action = body["action"] as? String else { return }
        guard offered[via] == path else { return }
        switch action {
        case "active":
            let now = ProcessInfo.processInfo.systemUptime
            guard mixer.running else { return }
            if let current = active, current.via.rawValue > path.via.rawValue {
                return
            }
            if active == path && record.stream < mediaStream { return }
            let mediaMs = (body["media_ms"] as? NSNumber)?.int32Value ?? 10
            let frames = max(480, mediaMs * 48)
            if active != path || record.stream != mediaStream {
                clear()
                mixer.reset(wifi: via == .wireless, bluetooth: via == .bluetooth, mediaFrames: frames)
                mediaStream = record.stream
                active = path
                status = via.label + L("relay.activity.playing")
                if wantsBed { send(path, "sleep", info: ["on": true]) }
            }
            lastPulse = now
        case "inactive", "error":
            guard action == "error" || active == path else { return }
            if active == path { clear() }
            if active == nil { status = (body["note"] as? String) ?? L("relay.status.paused") }
        case "sleep":
            if active == path {
                settling = body["on"] as? Bool ?? false
                wantsBed = settling
            }
        default:
            if active == path { mixer.control(record, body) }
        }
    }

    func sendHeadPose(yawDeg: Float, pitchDeg: Float, rollDeg: Float, tsMs: Int64) {
        guard let target = active ?? preferredOfferedRoute() else { return }
        send(target, "head_pose", info: [
            "yaw_deg": yawDeg,
            "pitch_deg": pitchDeg,
            "roll_deg": rollDeg,
            "ts_ms": tsMs,
        ])
    }

    private func tick() {
        let now = ProcessInfo.processInfo.systemUptime
        if now >= nextPrepare && PhoneAudio.shared.stereoHeadphones { prepare() }
        if now - lastReady >= 0.75 {
            lastReady = now
            offered.values.forEach { send($0, "ready", info: ["on": mixer.running]) }
        }
        if active != nil && now - lastPulse > 3 {
            clear()
            status = L("relay.status.pc_interrupted")
        }
        mixer.tick()
        if tracking != mixer.pose.tracking { tracking = mixer.pose.tracking }
        if roomAnchored != mixer.pose.hasRoomAnchor { roomAnchored = mixer.pose.hasRoomAnchor }
    }
}
