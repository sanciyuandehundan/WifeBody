import AVFoundation
import BackgroundTasks
import CoreHaptics
import MediaPlayer
import Network
import SwiftUI
import UIKit
import UserNotifications
import WidgetKit
import WifeLink
import WifeLocale

/// Global iPhone app state: PC link (USB > Wi-Fi/BT-PAN > BLE), cellular handoff reconnect, background keep-alive, and away wakeup.
final class Wife: ObservableObject {
    static let shared = Wife()
    static let fetchTask = "io.wife.mobile.fetch"

    @Published var appearance = AppearanceMode(rawValue: UserDefaults.standard.string(forKey: "appearance") ?? "") ?? .system {
        didSet { UserDefaults.standard.set(appearance.rawValue, forKey: "appearance") }
    }
    @Published var voiceMode = WifeVoiceMode(rawValue: UserDefaults.standard.string(forKey: "voiceMode") ?? "") ?? .always {
        didSet { UserDefaults.standard.set(voiceMode.rawValue, forKey: "voiceMode") }
    }
    @Published var outputDevice = WifeOutputDevice(rawValue: UserDefaults.standard.string(forKey: "outputDevice") ?? "") ?? .headphones {
        didSet {
            UserDefaults.standard.set(outputDevice.rawValue, forKey: "outputDevice")
            applyOutputDeviceRoute()
        }
    }
    @Published var iconStyle = WifeIconStyle(rawValue: UserDefaults.standard.string(forKey: "iconStyle") ?? "") ?? .auto {
        didSet {
            UserDefaults.standard.set(iconStyle.rawValue, forKey: "iconStyle")
            applyAlternateAppIcon()
        }
    }
    @Published var lanDirectEnabled = Wife.defaultTrueBool(forKey: "lanDirectEnabled") {
        didSet { UserDefaults.standard.set(lanDirectEnabled, forKey: "lanDirectEnabled") }
    }
    @Published var headGesturesEnabled = Wife.defaultTrueBool(forKey: "headGesturesEnabled") {
        didSet {
            UserDefaults.standard.set(headGesturesEnabled, forKey: "headGesturesEnabled")
            updateSensors()
        }
    }
    @Published var spatialAudioEnabled = Wife.defaultTrueBool(forKey: "spatialAudioEnabled") {
        didSet {
            UserDefaults.standard.set(spatialAudioEnabled, forKey: "spatialAudioEnabled")
            computerAudio.spatialAudioEnabled = spatialAudioEnabled
        }
    }
    @Published var hapticsEnabled = Wife.defaultTrueBool(forKey: "hapticsEnabled") {
        didSet { UserDefaults.standard.set(hapticsEnabled, forKey: "hapticsEnabled") }
    }
    @Published var actionButtonAction = WifeQuickActionKind(rawValue: UserDefaults.standard.string(forKey: "actionButtonAction") ?? "") ?? .wake {
        didSet { UserDefaults.standard.set(actionButtonAction.rawValue, forKey: "actionButtonAction") }
    }
    @Published var lockLeftAction = WifeQuickActionKind(rawValue: UserDefaults.standard.string(forKey: "lockLeftAction") ?? "") ?? .wake {
        didSet { UserDefaults.standard.set(lockLeftAction.rawValue, forKey: "lockLeftAction") }
    }
    @Published var lockRightAction = WifeQuickActionKind(rawValue: UserDefaults.standard.string(forKey: "lockRightAction") ?? "") ?? .photo {
        didSet { UserDefaults.standard.set(lockRightAction.rawValue, forKey: "lockRightAction") }
    }
    @Published var backTapEnabled = Wife.defaultTrueBool(forKey: "backTapEnabled") {
        didSet { UserDefaults.standard.set(backTapEnabled, forKey: "backTapEnabled") }
    }
    @Published var dynamicIslandEnabled = Wife.defaultTrueBool(forKey: "dynamicIslandEnabled") {
        didSet {
            UserDefaults.standard.set(dynamicIslandEnabled, forKey: "dynamicIslandEnabled")
            syncLiveActivity()
        }
    }
    @Published var lockLiveActivityEnabled = Wife.defaultTrueBool(forKey: "lockLiveActivityEnabled") {
        didSet {
            UserDefaults.standard.set(lockLiveActivityEnabled, forKey: "lockLiveActivityEnabled")
            syncLiveActivity()
        }
    }
    @Published var standbyEnabled = Wife.defaultTrueBool(forKey: "standbyEnabled") {
        didSet {
            UserDefaults.standard.set(standbyEnabled, forKey: "standbyEnabled")
            syncLiveActivity()
        }
    }
    @Published var seaBurstToken = 0
    @Published var seaBurstAmount: Double = 0
    @Published var pendingQuickAction: WifeQuickActionKind?

    @Published var paired = false
    @Published var computer = ""
    @Published var hostUiLang: String = L10n.currentHostUiLang()
    @Published var her = L("her.default_name")
    @Published private(set) var avatar: UIImage?
    @Published private(set) var connectionVia: String?
    @Published private(set) var rttMs: Int?
    var connected: Bool { connectionVia != nil }
    var connectionStatus: String {
        if connected { return L("conn.connected") }
        return connecting ? L("conn.connecting") : L("conn.disconnected")
    }
    var connectionModeLabel: String {
        if !paired { return L("conn.unpaired") }
        if connected {
            if lanDirectEnabled && (usb.session || !away) {
                return L("conn.lan_direct")
            }
            return stayConnected ? L("conn.away_reconnect") : L("conn.connected")
        }
        if connecting { return L("conn.connecting") }
        return stayConnected ? L("conn.away_reconnect") : L("conn.manual")
    }
    var isStreamingReply: Bool {
        speaking || !typing.isEmpty || waitingForVoice
    }
    var latestHerWhisper: String {
        if !typing.isEmpty { return typing }
        if !caption.isEmpty { return caption }
        return items.last(where: { !$0.his && !$0.text.isEmpty })?.text ?? ""
    }
    var liveActivityStatusText: String {
        if !connected { return L("presence.waiting") }
        if isStreamingReply { return L("presence.speaking") }
        if sleeping || computerAudio.settling { return L("presence.sleeping") }
        switch voiceMode {
        case .always: return L("voice.status.always")
        case .hold: return L("voice.status.hold")
        case .off: return L("voice.status.off")
        }
    }
    var enabledSensorCount: Int {
        var n = 0
        if healthSleepEnabled { n += 1 }
        if heartRateEnabled { n += 1 }
        if motionActivityEnabled { n += 1 }
        if deviceStateEnabled { n += 1 }
        if locationEnabled { n += 1 }
        return n
    }
    @Published var connecting = false
    @Published var awake: Bool?
    @Published var away = false
    @Published var sleepAvailable = false
    @Published var sleeping = false
    @Published var pcBtPanProtected: Bool?
    @Published var muted = false {
        didSet {
            voice?.muted = muted
            bedtime?.muted = muted
            computerAudio.muted = muted
            if muted {
                autoVoiceQueue.removeAll()
                player.stop()
                flushAllBufferedText()
            }
        }
    }
    @Published var items: [Item] = []
    @Published var typing = ""
    @Published private(set) var waitingForVoice = false
    @Published private(set) var caption = ""
    @Published private(set) var speaking = false
    private var captionTiming = CallCaptionTiming()
    private var captionTurn: Int64? { captionTiming.turn }
    private var captionExpiry: DispatchWorkItem?

    var presence: String {
        if !connected { return connecting ? L("presence.searching") : L("presence.waiting") }
        if awake == false { return L("presence.resting") }
        if speaking || !typing.isEmpty || waitingForVoice { return L("presence.speaking") }
        if sleeping || computerAudio.settling { return L("presence.sleeping") }
        return awake == true ? L("presence.with_you") : L("presence.waking")
    }
    private var repairingFromAddressScan = false

    @Published var inCall = false
    @Published var near = true
    @Published var speaker = true {
        didSet {
            voice?.speaker = speaker
            syncProximityMonitoring()
        }
    }
    @Published var voiceReplies = UserDefaults.standard.bool(forKey: "voiceReplies") {
        didSet {
            UserDefaults.standard.set(voiceReplies, forKey: "voiceReplies")
            if !voiceReplies { flushAllBufferedText() }
            sendPreferences()
        }
    }
    @Published var autoPlayVoice = UserDefaults.standard.object(forKey: "autoPlayVoice") as? Bool ?? true {
        didSet {
            UserDefaults.standard.set(autoPlayVoice, forKey: "autoPlayVoice")
            if !autoPlayVoice {
                autoVoiceQueue.removeAll()
                flushAllBufferedText()
            }
        }
    }
    @Published var stayConnected = UserDefaults.standard.object(forKey: "stayConnected") as? Bool ?? true {
        didSet {
            UserDefaults.standard.set(stayConnected, forKey: "stayConnected")
            if !front { background() }
            updateNetworkWatch()
            updateSensors()
        }
    }
    @Published var mailConfig: MailConfig?
    @Published var mailSyncedFromPC = false
    @Published var addressNote = ""
    @Published var checkingMail = false
    @Published var cameraEnabled = UserDefaults.standard.bool(forKey: "cameraEnabled") {
        didSet {
            UserDefaults.standard.set(cameraEnabled, forKey: "cameraEnabled")
            updateSensors()
        }
    }
    private static func defaultTrueBool(forKey key: String) -> Bool {
        UserDefaults.standard.object(forKey: key) as? Bool ?? true
    }
    @Published var heartRateEnabled = Wife.defaultTrueBool(forKey: "heartRateEnabled") {
        didSet {
            UserDefaults.standard.set(heartRateEnabled, forKey: "heartRateEnabled")
            updateSensors()
        }
    }
    @Published var healthSleepEnabled = Wife.defaultTrueBool(forKey: "healthSleepEnabled") {
        didSet {
            UserDefaults.standard.set(healthSleepEnabled, forKey: "healthSleepEnabled")
            updateSensors()
        }
    }
    @Published var motionActivityEnabled = Wife.defaultTrueBool(forKey: "motionActivityEnabled") {
        didSet {
            UserDefaults.standard.set(motionActivityEnabled, forKey: "motionActivityEnabled")
            updateSensors()
        }
    }
    @Published var deviceStateEnabled = Wife.defaultTrueBool(forKey: "deviceStateEnabled") {
        didSet {
            UserDefaults.standard.set(deviceStateEnabled, forKey: "deviceStateEnabled")
            sendPreferences()
            updateSensors()
        }
    }
    @Published var locationEnabled = UserDefaults.standard.bool(forKey: "locationEnabled") {
        didSet {
            UserDefaults.standard.set(locationEnabled, forKey: "locationEnabled")
            if !locationEnabled {
                currentCitySummary = ""
                locationMonitor.clearLatest()
            }
            updateSensors()
        }
    }
    @Published var currentCitySummary = ""
    @Published var note = ""

    let keep = Vault()
    let chat = Chat()
    let player = Player()
    private lazy var usb: RelayUSB = {
        let tunnel = RelayUSB(vault: keep)
        tunnel.received = { [weak self] in self?.heard($0) }
        tunnel.connected = { [weak self] in self?.usbConnected() }
        tunnel.disconnected = { [weak self] in
            guard let self else { return }
            self.computerAudio.usbEnded()
            self.updateConnection()
            self.updateNetworkWatch()
            self.updateSensors()
            if self.session == nil && (self.front || self.stayConnected || self.computerAudio.enabled) {
                self.reconnectImmediately(reopenSockets: true)
            }
        }
        return tunnel
    }()
    lazy var computerAudio: ComputerAudio = {
        let relay = ComputerAudio(usb: usb, ble: bluetooth)
        relay.stopMessage = { [weak self] in self?.player.stop() }
        relay.voiceEnded = { [weak self] in self?.playNextVoice() }
        return relay
    }()
    private lazy var bluetooth: RelayBLE = {
        let ble = RelayBLE(vault: keep)
        ble.received = { [weak self] in self?.heard($0) }
        ble.connected = { [weak self] in self?.bluetoothConnected() }
        ble.disconnected = { [weak self] in
            guard let self else { return }
            self.computerAudio.bluetoothEnded()
            self.updateConnection()
            // Leaving Bluetooth range: bring up cellular IPv6 or DHT wireless session immediately.
            if self.session == nil && (self.front || self.stayConnected || self.computerAudio.enabled) {
                self.reconnectImmediately(reopenSockets: true)
            }
        }
        return ble
    }()
    private let phoneAudio = PhoneAudio.shared
    private let cameraSampler = CameraSampler()
    private let heartRateMonitor = HeartRateMonitor()
    private let healthLifeMonitor = HealthLifeMonitor()
    private let lifeStateMonitor = LifeStateMonitor(headPose: .shared)
    private let locationMonitor = LocationMonitor()
    @Published private var hostGates: [String: Bool] = [:]
    @Published var hostSessionEpoch: UInt64 = 0
    @Published var hostPolicyVersion: UInt64 = 0
    @Published var hostHerLang: String = ""
    private var hasHostStateWatermark: Bool = false
    lazy var link: WifeLink.Link = {
        let link = WifeLink.Link(keep: keep)
        link.onHere = { [weak self] _ in DispatchQueue.main.async { self?.refresh() } }
        link.onSocketLost = { [weak self] in
            DispatchQueue.main.async {
                guard let self, self.paired, self.front || self.stayConnected || self.computerAudio.enabled || self.inCall else { return }
                self.reconnectImmediately(reopenSockets: true)
            }
        }
        return link
    }()
    private var session: Session?
    private var voice: Voice?
    private var bedtime: Voice?
    private var ticker: DispatchSourceTimer?
    private let work = DispatchQueue(label: "wife", qos: .userInitiated)
    private let netQueue = DispatchQueue(label: "wife.netpath", qos: .utility)
    private var mailAttempted = false
    private var netMonitor: NWPathMonitor?
    private var netSignature = ""
    private var bgReconnectTask: UIBackgroundTaskIdentifier = .invalid
    private var front = false
    private var attempts = 0
    private var retry: DispatchWorkItem?
    private var resendWork: DispatchWorkItem?
    private var fetching: BGAppRefreshTask?
    private var fetchQuiet: DispatchWorkItem?
    private struct QueuedVoice {
        let id: String
        let voice: Data?
        let turn: Int64?
        let partText: String?
        let relay: UInt64?
    }

    private struct BufferedHer {
        var message: [String: Any]
        let id: String
        let turn: Int64?
        let store: Chat
        var rev: Int
        var voice: Data?
        var ms: Int
        let relayStream: UInt64?
    }

    private var autoVoiceQueue: [QueuedVoice] = []
    private var currentVoiceItem: QueuedVoice?
    private var streamedVoiceTurns = Set<Int64>()
    private var activeVoiceParts: [Int64: Int] = [:]
    private var releasedCueTurns = Set<Int64>()
    private var bufferedHers: [String: BufferedHer] = [:]
    private var bufferedReplyTurn: Int64?
    private var bufferedReplyText = ""
    private var bufferTimeouts: [Int64: DispatchWorkItem] = [:]
    private var cueGeneration: UInt64 = 0
    private var sentItems = Set<String>()
    private var character = ""
    private var rawHerName = ""
    private var avatarID = ""
    private var sharedAvatarKey = ""
    private var sharedAvatarJPEG: Data?
    private var avatarFile: URL {
        let key = ChatCharacter.key(character: avatarID) ?? "none"
        return FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("wife-avatar-\(key).jpg")
    }

    private var hapticEngine: CHHapticEngine?
    private var proximityObserver: NSObjectProtocol?

    init() {
        refresh()
        computerAudio.spatialAudioEnabled = spatialAudioEnabled
        HeadPose.shared.onHeadPoseUpdate = { [weak self] yaw, pitch, roll, tsMs in
            guard let self, self.spatialAudioEnabled else { return }
            self.computerAudio.sendHeadPose(yawDeg: yaw, pitchDeg: pitch, rollDeg: roll, tsMs: tsMs)
        }
        player.started = { [weak self] id in self?.voicePlaybackStarted(id) }
        player.finished = { [weak self] in self?.voicePlaybackFinished() }
        phoneAudio.beforeRecording = { [weak self] voiceprint in
            guard let self else { return (.record, {}) }
            self.player.stop()
            if self.computerAudio.enabled { return self.computerAudio.parkForRecording(voiceprint: voiceprint) }
            self.bedtime?.pausePlayback()
            return (.record, { [weak self] in self?.bedtime?.resumePlayback() })
        }
        initSensors()
        configureRemoteCommands()
        configureProximityMonitoring()
        prepareHapticEngine()
        applyOutputDeviceRoute()
        muted = (voiceMode == .off)
        _ = NotificationCenter.default.addObserver(forName: AVAudioSession.routeChangeNotification, object: nil,
                                                queue: .main) { [weak self] change in
            guard let self else { return }
            self.syncProximityMonitoring()
            guard self.bedtime != nil,
                  change.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt ==
                    AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue else { return }
            self.send(["type": "sleep", "on": false])
            self.stopBedtime()
            self.note = L("note.headphone_sleep_stopped")
        }
    }

    func refresh() {
        let saved = keep.load()
        paired = saved["key"] != nil
        mailConfig = (saved["mail"] as? [String: Any]).flatMap { MailConfig(fields: $0) }
        mailSyncedFromPC = mailConfig != nil && (saved["mailSynced"] as? Bool) == true
        computer = (saved["here"] as? [String: Any])?["name"] as? String ?? ""
        showRole(name: saved["her"] as? String ?? "", character: saved["character"] as? String ?? "")
        selectAvatar(saved["avatar_id"] as? String ?? "")
    }

    private func showRole(name: String, character: String) {
        self.character = character
        self.rawHerName = name
        let title = name.isEmpty ? L("her.default_name") : name
        let nameChanged = (her != title)
        if nameChanged { her = title }
        let key = ChatCharacter.key(character: character) ?? "unassigned"
        if key != chat.key {
            clearCaption()
            chat.switchCharacter(key: key)
            resetChatPlayback()
            typing = ""
            items = chat.items
            syncLiveActivity()
        } else if nameChanged {
            syncLiveActivity()
        }
    }

    private func resetChatPlayback() {
        voice?.discardPlayback()
        bedtime?.discardPlayback()
        computerAudio.relayMixer?.stopVoice()
        resendWork?.cancel()
        resendWork = nil
        sentItems.removeAll()
        autoVoiceQueue.removeAll()
        currentVoiceItem = nil
        streamedVoiceTurns.removeAll()
        failedVoiceTurns.removeAll()
        activeVoiceParts.removeAll()
        releasedCueTurns.removeAll()
        bufferedHers.removeAll()
        bufferedReplyTurn = nil
        bufferedReplyText = ""
        bufferTimeouts.values.forEach { $0.cancel() }
        bufferTimeouts.removeAll()
        cueGeneration &+= 1
        waitingForVoice = false
        player.stop()
    }

    private func applyHostUiLang(_ raw: String?) {
        let normalized = LocaleResolver.normalizeHostUiLang(raw)
        guard normalized != hostUiLang else { return }
        L10n.setHostUiLang(normalized)
        hostUiLang = normalized
        locationMonitor.setHostUiLang(normalized)
        if rawHerName.isEmpty {
            let title = L("her.default_name")
            if her != title { her = title }
        }
        updateConnection()
        syncLiveActivity()
        WidgetCenter.shared.reloadAllTimelines()
    }

    private func rememberRole(_ message: [String: Any]) {
        let name = message["name"] as? String ?? ""
        let character = (message["character"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !character.isEmpty else { return }
        let saved = keep.load()
        let id = message["avatar_id"] as? String ?? ""
        if saved["her"] as? String != name || saved["character"] as? String != character || saved["avatar_id"] as? String != id {
            keep.update {
                $0["her"] = name
                $0["character"] = character
                $0["avatar_id"] = id
            }
        }
        showRole(name: name, character: character)
        selectAvatar(id)
    }

    private func chatStore(for message: [String: Any]) -> Chat? {
        guard let key = ChatCharacter.key(character: message["character"] as? String ?? "") else { return nil }
        return chat.store(for: key)
    }

    func clearChat(key: String) {
        guard chat.key == key else { return }
        do {
            try chat.clear()
            resetChatPlayback()
            typing = ""
            items = chat.items
            syncLiveActivity()
        } catch {
            note = L("note.clear_chat_failed")
        }
    }

    // --- Foreground, background keep-alive, and network handoff ---

    func foreground() {
        front = true
        syncProximityMonitoring()
        endBackgroundReconnectTask()
        phoneAudio.stay(false)
        refresh()
        updateDedicatedLinks()
        updateNetworkWatch()
        updateSensors()
        healthLifeMonitor.refreshNow()
        UNUserNotificationCenter.current().removeAllDeliveredNotifications()
        guard paired else { return }
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
        if let session, !session.closed, !link.socketsDead {
            pace(session, 5)
            send(hello("open"))
            return
        }
        send(hello("open"))
        reconnectImmediately(reopenSockets: true, queryLan: true)
    }

    func background() {
        front = false
        syncProximityMonitoring()
        autoVoiceQueue.removeAll()
        flushAllBufferedText()
        scheduleFetch()
        updateDedicatedLinks()
        updateNetworkWatch()
        updateSensors()
        guard !inCall else { return }
        guard paired, stayConnected || computerAudio.enabled || bedtime != nil else {
            phoneAudio.stay(false)
            retry?.cancel()
            retry = nil
            session?.hangUp()
            return
        }
        phoneAudio.stay(stayConnected)
        if let session {
            pace(session, 45)
        } else if stayConnected {
            reconnectImmediately(reopenSockets: true)
        }
        send(hello("standby"))
    }

    private func updateDedicatedLinks() {
        if paired && (front || stayConnected || computerAudio.enabled) {
            _ = computerAudio
            try? usb.start()
            bluetooth.start()
        } else {
            usb.stop()
            bluetooth.stop()
        }
    }

    /// Watches Wi-Fi <-> cellular handoffs independently of sensor toggles; rebuilds UDP sockets and reconnects immediately when leaving home Wi-Fi.
    private func updateNetworkWatch() {
        let shouldWatch = paired && (front || stayConnected || computerAudio.enabled || sleeping || inCall)
        if shouldWatch {
            guard netMonitor == nil else { return }
            let monitor = NWPathMonitor()
            monitor.pathUpdateHandler = { [weak self] path in
                let kind: String
                if path.status != .satisfied {
                    kind = "none"
                } else if path.usesInterfaceType(.wifi) {
                    kind = "wifi"
                } else if path.usesInterfaceType(.cellular) {
                    kind = "cellular"
                } else if path.usesInterfaceType(.wiredEthernet) {
                    kind = "wired"
                } else {
                    kind = "other"
                }
                let sig = "\(kind):\(path.status == .satisfied)"
                DispatchQueue.main.async { [weak self] in
                    self?.handleNetworkPath(signature: sig, satisfied: path.status == .satisfied)
                }
            }
            monitor.start(queue: netQueue)
            netMonitor = monitor
        } else {
            netMonitor?.cancel()
            netMonitor = nil
            netSignature = ""
        }
    }

    private func handleNetworkPath(signature: String, satisfied: Bool) {
        let previous = netSignature
        netSignature = signature
        guard !previous.isEmpty, previous != signature, satisfied else { return }
        // Network interface changed (Wi-Fi <-> cellular): old socket bindings are stale; reopen and dial immediately without waiting for 180 s timeout.
        if let old = session {
            old.close()
        }
        reconnectImmediately(reopenSockets: true, queryLan: signature.hasPrefix("wifi:"))
    }

    private func beginBackgroundReconnectTask() {
        guard !front, bgReconnectTask == .invalid else { return }
        bgReconnectTask = UIApplication.shared.beginBackgroundTask(withName: "WifeReconnect") { [weak self] in
            self?.endBackgroundReconnectTask()
        }
    }

    private func endBackgroundReconnectTask() {
        guard bgReconnectTask != .invalid else { return }
        let task = bgReconnectTask
        bgReconnectTask = .invalid
        UIApplication.shared.endBackgroundTask(task)
    }

    private func reconnectImmediately(reopenSockets: Bool, queryLan: Bool = false, allowMail: Bool = true) {
        guard paired else { return }
        retry?.cancel()
        retry = nil
        attempts = 0
        mailAttempted = !allowMail
        if !front && stayConnected {
            phoneAudio.stay(true)
            beginBackgroundReconnectTask()
        }
        work.async {
            if reopenSockets && self.link.session == nil {
                self.link.reopen()
            }
            if queryLan {
                self.link.whereIs()
            }
            DispatchQueue.main.async { self.connect() }
        }
    }

    private func pace(_ session: Session, _ seconds: Int) {
        session.pingEvery = TimeInterval(seconds)
        session.message(["type": "pace", "ping": seconds])
    }

    func scheduleFetch() {
        let request = BGAppRefreshTaskRequest(identifier: Wife.fetchTask)
        request.earliestBeginDate = Date(timeIntervalSinceNow: 15 * 60)
        try? BGTaskScheduler.shared.submit(request)
    }

    func fetch(_ task: BGAppRefreshTask) {
        scheduleFetch()
        DispatchQueue.main.async {
            guard self.paired, !self.front, !self.connected else {
                task.setTaskCompleted(success: true)
                return
            }
            self.fetching = task
            task.expirationHandler = { DispatchQueue.main.async { self.fetched() } }
            self.work.async {
                self.link.reopen()
                DispatchQueue.main.async { self.connect() }
            }
            self.quietThenFetched(after: 25)
        }
    }

    private func quietThenFetched(after seconds: Double) {
        fetchQuiet?.cancel()
        let done = DispatchWorkItem { [weak self] in self?.fetched() }
        fetchQuiet = done
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds, execute: done)
    }

    private func fetched() {
        guard let task = fetching else { return }
        fetching = nil
        fetchQuiet?.cancel()
        if !front { session?.hangUp() }
        task.setTaskCompleted(success: true)
    }

    // --- Session & channel priority (USB > Wi-Fi/BT-PAN > BLE) ---

    private func sendPreferences() {
        send(["type": "prefs", "voice_replies": voiceReplies, "device_state": deviceStateEnabled])
    }

    private var needsMail: Bool {
        mailConfig == nil && (keep.load()["mailCleared"] as? Bool) != true
    }

    private func hello(_ app: String) -> [String: Any] {
        ["type": "hello", "app": app, "need_mail": needsMail, "sleep": true, "avatar_id": avatar == nil ? "" : avatarID,
         "voice_replies": voiceReplies, "device_state": deviceStateEnabled]
    }

    @discardableResult
    private func send(_ message: [String: Any]) -> Bool {
        if usb.session && usb.message(message) {
            return true
        }
        if let session, !session.closed {
            session.message(message)
            return true
        }
        return bluetooth.message(message)
    }

    private func updateConnection() {
        var parts: [String] = []
        if usb.session { parts.append(L("relay.via.usb")) }
        if session?.closed == false { parts.append(L("relay.via.wireless")) }
        if bluetooth.session { parts.append(L("relay.via.bluetooth")) }
        let via: String? = parts.isEmpty ? nil : parts.joined(separator: L("via.join"))
        if connectionVia != via { connectionVia = via; updateSensors() }
        if connected && note == L("conn.check_pc") { note = "" }
        if !connected {
            awake = nil
            pcBtPanProtected = nil
            sleepAvailable = false
            typing = ""
            sentItems.removeAll()
            sentItemsAt.removeAll()
            if !inCall {
                flushAllBufferedText()
            }
            if !hostGates.isEmpty || hostSessionEpoch != 0 || hostPolicyVersion != 0 || hasHostStateWatermark {
                hostGates.removeAll()
                hostSessionEpoch = 0
                hostPolicyVersion = 0
                hasHostStateWatermark = false
            }
            updateSensors()
        }
        syncLiveActivity()
    }

    private func usbConnected() {
        updateConnection()
        sentItems.removeAll()
        _ = usb.message(hello(front ? "open" : "standby"))
        if locationEnabled && hostAllows("location") {
            locationMonitor.reportLatestIfAvailable()
        }
    }

    private func bluetoothConnected() {
        updateConnection()
        if !usb.session && session == nil {
            sentItems.removeAll()
            bluetooth.message(hello(front ? "open" : "standby"))
            if locationEnabled && hostAllows("location") {
                locationMonitor.reportLatestIfAvailable()
            }
        }
    }

    func connect() {
        guard paired, session == nil, !connecting else { return }
        retry?.cancel()
        retry = nil
        connecting = true
        let allowMail = !mailAttempted && !connected && mailConfig != nil
        if allowMail { mailAttempted = true }
        let staying = !front && fetching == nil
        let app = front ? "open" : staying ? "standby" : "fetch"
        let relay = computerAudio
        if staying && stayConnected { beginBackgroundReconnectTask() }
        work.async {
            if self.link.socketsDead { self.link.reopen() }
            let made = self.link.dial(ping: staying ? 45 : 5, allowMail: allowMail) { session in
                session.onMessage = { [weak self, weak session] message in DispatchQueue.main.async {
                    guard let self else { return }
                    if let type = message["type"] as? String, type.hasPrefix("relay-"),
                       self.session !== session { return }
                    self.heard(message)
                } }
                session.onAudio = { [weak self] seq, frame in (self?.voice ?? self?.bedtime)?.heard(seq, frame) }
                session.onRelay = { [weak session] bytes in
                    if let session { relay.enqueue(bytes, session: session) }
                }
                session.onRtt = { [weak self, weak session] ms in
                    DispatchQueue.main.async {
                        guard let self, self.session === session else { return }
                        self.rttMs = ms
                    }
                }
                session.onClosed = { [weak self] in DispatchQueue.main.async { self?.closed(session) } }
            }
            DispatchQueue.main.async {
                self.connecting = false
                self.endBackgroundReconnectTask()
                guard let made else {
                    if !self.connected { self.note = L("conn.check_pc") }
                    if self.fetching != nil { self.fetched() } else { self.retryLater() }
                    return
                }
                self.opened(made, app: app)
            }
        }
    }

    private func opened(_ session: Session, app: String) {
        retry?.cancel()
        retry = nil
        ticker?.cancel()
        self.session = session
        self.rttMs = nil
        computerAudio.setSession(session)
        updateConnection()
        sentItems.removeAll()
        note = ""
        attempts = 0
        mailAttempted = false
        session.message(hello(app))
        if locationEnabled && hostAllows("location") {
            locationMonitor.reportLatestIfAvailable()
        }
        let ticker = DispatchSource.makeTimerSource(queue: work)
        ticker.schedule(deadline: .now(), repeating: .milliseconds(100))
        ticker.setEventHandler { session.tick() }
        ticker.resume()
        self.ticker = ticker
    }

    private func closed(_ session: Session) {
        guard self.session === session else { return }
        ticker?.cancel()
        ticker = nil
        self.session = nil
        updateSensors()
        self.rttMs = nil
        computerAudio.setSession(nil)
        link.ended()
        updateConnection()
        resendWork?.cancel()
        resendWork = nil
        sentItems.removeAll()
        stopBedtime()
        if inCall { stopCall(tell: false) }
        send(hello(front ? "open" : "standby"))
        if fetching != nil { fetched() } else { retryLater() }
    }

    private func retryLater() {
        retry?.cancel()
        retry = nil
        guard front || stayConnected || computerAudio.enabled, paired else { return }
        attempts += 1
        let wait = [2.0, 5, 10, 30][min(attempts - 1, 3)]
        let again = DispatchWorkItem { [weak self] in self?.connect() }
        retry = again
        DispatchQueue.main.asyncAfter(deadline: .now() + wait, execute: again)
    }

    // --- Handle PC downlink messages ---

    private func heard(_ message: [String: Any]) {
        if fetching != nil { quietThenFetched(after: 3) }
        switch message["type"] as? String {
        case "relay-record", "relay-status":
            computerAudio.wireless(message)
        case "state":
            let incomingEpoch = (message["session_epoch"] as? NSNumber)?.uint64Value
            let incomingPolVer = (message["policy_version"] as? NSNumber)?.uint64Value
            let nextEpoch = incomingEpoch ?? hostSessionEpoch
            let nextPolVer = incomingPolVer ?? hostPolicyVersion
            if hasHostStateWatermark && (
                nextEpoch < hostSessionEpoch
                    || (nextEpoch == hostSessionEpoch && nextPolVer < hostPolicyVersion)
            ) {
                return
            }
            if incomingEpoch != nil || incomingPolVer != nil {
                hasHostStateWatermark = true
                hostSessionEpoch = nextEpoch
                hostPolicyVersion = nextPolVer
            }
            let wasAway = away
            let wasAwake = awake
            if let rawUiLang = message["ui_lang"] as? String {
                let normalizedUiLang = LocaleResolver.normalizeHostUiLang(rawUiLang)
                if !normalizedUiLang.isEmpty {
                    applyHostUiLang(normalizedUiLang)
                }
            }
            awake = message["awake"] as? Bool
            away = message["away"] as? Bool ?? false
            sleepAvailable = message["sleep"] as? Bool ?? false
            pcBtPanProtected = message["bt_pan_protected"] as? Bool
            if let rawHerLang = message["her_lang"] as? String, !rawHerLang.isEmpty {
                hostHerLang = rawHerLang
            }
            if let sleepSched = message["sleep_schedule"] as? [String: Any] {
                SleepSchedule.shared.updateFromHost(sleepSched)
            }
            let gates = message["sensory_gates"] as? [String: Bool] ?? [:]
            if awake != true && inCall { clearCaption() }
            if gates != hostGates || awake != wasAwake {
                hostGates = gates
                if inCall && !hostAllows("mic") {
                    stopCall(tell: true)
                }
                updateSensors()
                if awake == true {
                    lifeStateMonitor.reportBedtimeSnapshot()
                    if locationEnabled && hostAllows("location") {
                        locationMonitor.reportLatestIfAvailable()
                    }
                }
            }
            if hostAllows("health_sleep") && healthSleepEnabled {
                healthLifeMonitor.flushPendingSleepIfAuthorized()
            }
            rememberRole(message)
            if awake == true {
                resend()
            } else {
                resendWork?.cancel()
                resendWork = nil
                sentItems.removeAll()
            }
            // PC detected user left desk (away: false -> true): bring up wireless session immediately if only BLE/USB is active.
            if away && !wasAway {
                if !front && stayConnected { phoneAudio.stay(true) }
                if session == nil && (front || stayConnected || computerAudio.enabled) {
                    reconnectImmediately(reopenSockets: false)
                }
            }
        case "avatar":
            guard let id = message["id"] as? String, !id.isEmpty, id == avatarID,
                  let jpeg = (message["jpeg"] as? String).flatMap(Crypto.unb64),
                  let image = UIImage(data: jpeg) else { return }
            avatar = image
            try? jpeg.write(to: avatarFile, options: .atomic)
            refreshSharedAvatar()
            syncLiveActivity()
        case "sleep":
            if message["on"] as? Bool == true {
                startBedtime()
            } else {
                stopBedtime()
                if let reason = message["note"] as? String { note = reason }
            }
        case "her":
            herSaid(message)
        case "input_wait":
            guard let store = chatStore(for: message), store === chat else { return }
            let speech = L("input.wait_stt")
            let text = L("input.wait_text")
            if message["waiting"] as? Bool == true {
                note = message["reason"] as? String == "stt" ? speech : text
            } else if note == speech || note == text {
                note = ""
            }
        case "input_error":
            guard let id = message["id"] as? String, !id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  let store = chatStore(for: message) else { return }
            let reason = message["message"] as? String ?? L("input.rejected")
            store.update(id) { $0.pending = false; $0.deliveryError = reason }
            sentItems.remove(id)
            sentItemsAt.removeValue(forKey: id)
            if store === chat { items = chat.items; note = reason }
        case "heard":
            guard let id = message["id"] as? String, !id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  let store = chatStore(for: message) else { return }
            store.update(id) {
                $0.text = message["text"] as? String ?? ""
                $0.heard = message["ok"] as? Bool ?? true
                if message["reason"] as? String == "empty" { $0.deliveryError = L("heard.empty") }
            }
            if store === chat { items = chat.items }
        case "health_ack":
            if message["ok"] as? Bool == true, let key = message["night_key"] as? String, !key.isEmpty {
                healthLifeMonitor.acknowledgeSleep(nightKey: key)
            }
        case "got":
            guard let store = chatStore(for: message) else { return }
            for id in message["ids"] as? [String] ?? [] {
                store.update(id) { $0.pending = false }
                sentItems.remove(id)
                sentItemsAt.removeValue(forKey: id)
            }
            if store === chat {
                items = chat.items
                if awake == true { resend() }
            }
        case "reply":
            if let role = message["character"] as? String, !role.isEmpty, role != character { return }
            let final = message["final"] as? Bool == true
            let text = message["text"] as? String ?? ""
            let turn = (message["turn"] as? NSNumber)?.int64Value
            let isVoiced = (message["voiced"] as? Bool) ?? false
            if inCall {
                if let turn {
                    let previous = captionTurn
                    guard captionTiming.reply(turn, voiced: isVoiced, follow: message["follow_beat"] as? Bool == true,
                                              final: final) else { return }
                    updateCaptionTiming(previous: previous)
                    let ready = muted || !isVoiced || speaking || captionTiming.ended
                        || releasedCueTurns.contains(turn) || failedVoiceTurns.contains(turn)
                    if ready {
                        if bufferedReplyTurn == turn {
                            bufferedReplyTurn = nil
                            bufferedReplyText = ""
                            cancelBufferTimeout(for: turn)
                        }
                        if !text.isEmpty { caption = text }
                    } else if !text.isEmpty {
                        bufferedReplyTurn = turn
                        bufferedReplyText = text
                        armBufferTimeout(for: turn)
                    }
                }
                return
            }
            let canBuffer = shouldBufferVoiceText && isVoiced && (turn.map { !failedVoiceTurns.contains($0) && !releasedCueTurns.contains($0) } ?? true)
            if canBuffer {
                if let turn, streamedVoiceTurns.contains(turn) {
                    if !text.isEmpty { bufferedReplyTurn = turn; bufferedReplyText = text }
                    return
                }
                if !text.isEmpty {
                    bufferedReplyTurn = turn
                    bufferedReplyText = text
                }
                if !final || !bufferedHers.isEmpty || (turn != nil && bufferedReplyTurn == turn && !bufferedReplyText.isEmpty) {
                    if typing.isEmpty { waitingForVoice = true }
                    armBufferTimeout(for: turn ?? 0)
                }
            } else {
                waitingForVoice = false
                typing = final ? "" : text
            }
        case "voice_cue":
            handleVoiceCue(message)
        case "voice_part":
            handleVoicePart(message)
        case "voice_failed":
            let id = message["id"] as? String
            let turn = (message["turn"] as? NSNumber)?.int64Value
            if let turn { failedVoiceTurns.insert(turn) }
            releaseBufferedVoice(id: id, turn: turn)
        case "speech":
            guard inCall, let turn = (message["turn"] as? NSNumber)?.int64Value else { return }
            let previous = captionTurn
            guard let on = message["on"] as? Bool, captionTiming.speech(turn, on: on) else { return }
            updateCaptionTiming(previous: previous)
            if on { releasedCueTurns.insert(turn) }
            if bufferedReplyTurn == turn {
                if !bufferedReplyText.isEmpty { caption = bufferedReplyText }
                bufferedReplyTurn = nil
                bufferedReplyText = ""
                cancelBufferTimeout(for: turn)
            }
        case "cancel":
            let turn = (message["turn"] as? NSNumber)?.int64Value
            if let turn { cancelBufferedTurn(turn) }
            if !inCall || captionTurn == turn {
                waitingForVoice = false
                typing = ""
                clearCaption()
            }
        case "call":
            if let reason = message["note"] as? String { note = reason }
        case "mail_cfg":
            if let config = MailConfig(fields: message),
               (message["force"] as? Bool) == true || needsMail {
                saveMail(config, syncedFromPC: true)
            }
        case "here":
            work.async { self.link.remember(message) }
        case "spatial":
            if let mode = (message["pursue"] as? String) ?? ((message["body"] as? [String: Any])?["pursue"] as? String) {
                HeadPose.shared.setFollowMode(mode)
            }
        default:
            break
        }
    }

    private func selectAvatar(_ id: String) {
        let changed = (id != avatarID)
        avatarID = id
        let loaded = id.isEmpty ? nil : UIImage(contentsOfFile: avatarFile.path)
        if changed || (avatar == nil && loaded != nil) || (id.isEmpty && avatar != nil) {
            avatar = loaded
        }
        let expectedKey = avatar == nil ? "" : WifeSharedAvatarStore.sanitizedKey(avatarID)
        if changed || sharedAvatarKey != expectedKey {
            refreshSharedAvatar()
            syncLiveActivity()
        }
    }

    private func refreshSharedAvatar() {
        let saved = WifeSharedAvatarStore.save(image: avatar, key: avatarID)
        sharedAvatarKey = saved.avatarKey
        sharedAvatarJPEG = saved.jpeg
    }

    func pauseBackgroundCamera(completion: (() -> Void)? = nil) {
        cameraSampler.pauseForForegroundCamera(completion: completion)
    }

    func resumeBackgroundCamera() {
        cameraSampler.resumeAfterForegroundCamera()
    }

    private var failedVoiceTurns = Set<Int64>()

    private var shouldBufferVoiceText: Bool {
        front && voiceReplies && autoPlayVoice && !muted && !sleeping && !computerAudio.settling
    }

    private func armBufferTimeout(for key: Int64) {
        guard bufferTimeouts[key] == nil else { return }
        let item = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.bufferTimeouts.removeValue(forKey: key)
            self.failedVoiceTurns.insert(key)
            self.releaseBufferedVoice(id: nil, turn: key == 0 ? nil : key)
        }
        bufferTimeouts[key] = item
        DispatchQueue.main.asyncAfter(deadline: .now() + 35.0, execute: item)
    }

    private func cancelBufferTimeout(for key: Int64?) {
        if let key, let work = bufferTimeouts.removeValue(forKey: key) {
            work.cancel()
        }
        if key == nil, let work = bufferTimeouts.removeValue(forKey: 0) {
            work.cancel()
        }
    }

    private func handleVoiceCue(_ message: [String: Any]) {
        let turn = (message["turn"] as? NSNumber)?.int64Value
        let text = message["text"] as? String ?? ""
        cueGeneration &+= 1
        let gen = cueGeneration
        if let seq = (message["seq"] as? NSNumber)?.intValue {
            waitForCue(gen: gen, turn: turn, text: text) { [weak self] in
                guard let self else { return true }
                if self.muted || (!self.inCall && !self.sleeping) { return true }
                return (self.voice?.rendered(seq) == true) || (self.bedtime?.rendered(seq) == true)
            }
        } else if let stream = (message["relay_stream"] as? NSNumber)?.uint64Value {
            let sample = (message["sample"] as? NSNumber)?.uint64Value ?? 0
            waitForCue(gen: gen, turn: turn, text: text) { [weak self] in
                guard let self else { return true }
                guard self.front, !self.muted, let mixer = self.computerAudio.relayMixer else { return true }
                return mixer.rendered(stream, past: sample)
            }
        } else if let turn {
            releaseCue(turn: turn, text: text)
        }
    }

    private func waitForCue(gen: UInt64, turn: Int64?, text: String, ready: @escaping () -> Bool) {
        if ready() {
            if let turn { releaseCue(turn: turn, text: text) }
            return
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.01) { [weak self] in
            guard let self, self.cueGeneration == gen else { return }
            self.waitForCue(gen: gen, turn: turn, text: text, ready: ready)
        }
    }

    private func releaseCue(turn: Int64, text: String) {
        releasedCueTurns.insert(turn)
        cancelBufferTimeout(for: turn)
        waitingForVoice = false
        let shownText = text.isEmpty ? (bufferedReplyTurn == turn ? bufferedReplyText : "") : text
        if inCall && captionTurn == turn && !captionTiming.ended && !shownText.isEmpty {
            caption = shownText
        }
        let matchingIds = bufferedHers.values.filter { $0.turn == turn }.map(\.id)
        if !matchingIds.isEmpty {
            for bid in matchingIds {
                if let entry = bufferedHers.removeValue(forKey: bid) {
                    commitHerEntry(entry, skipAutoPlay: true)
                }
            }
        } else if !inCall && !shownText.isEmpty {
            typing = shownText
        }
        if bufferedReplyTurn == turn {
            bufferedReplyTurn = nil
            bufferedReplyText = ""
        }
    }

    private func handleVoicePart(_ message: [String: Any]) {
        guard let store = chatStore(for: message), store === chat else { return }
        guard let turn = (message["turn"] as? NSNumber)?.int64Value,
              let part = (message["part"] as? NSNumber)?.intValue,
              let opus = message["opus"] as? String,
              let data = Crypto.unb64(opus) else { return }
        let text = message["text"] as? String ?? ""
        if !canAutoPlayVoice {
            releaseBufferedVoice(id: nil, turn: turn)
            return
        }
        let partId = "part:\(turn):\(part)"
        streamedVoiceTurns.insert(turn)
        activeVoiceParts[turn, default: 0] += 1
        armBufferTimeout(for: turn)
        autoVoiceQueue.append(QueuedVoice(id: partId, voice: data, turn: turn, partText: text, relay: nil))
        playNextVoice()
    }

    private func voicePlaybackStarted(_ id: String) {
        if let cur = currentVoiceItem, cur.id == id {
            waitingForVoice = false
            if let partText = cur.partText, !partText.isEmpty {
                typing = partText
            }
            if let turn = cur.turn {
                cancelBufferTimeout(for: turn)
            }
        }
        if let entry = bufferedHers.removeValue(forKey: id) {
            waitingForVoice = false
            cancelBufferTimeout(for: entry.turn)
            commitHerEntry(entry, skipAutoPlay: true)
        }
    }

    private func voicePlaybackFinished() {
        if let finished = currentVoiceItem {
            currentVoiceItem = nil
            if let turn = finished.turn, finished.partText != nil {
                let left = max(0, (activeVoiceParts[turn] ?? 1) - 1)
                if left == 0 {
                    activeVoiceParts.removeValue(forKey: turn)
                    let matchingIds = bufferedHers.values.filter { $0.turn == turn }.map(\.id)
                    for bid in matchingIds {
                        if let entry = bufferedHers.removeValue(forKey: bid) {
                            commitHerEntry(entry, skipAutoPlay: true)
                        }
                    }
                    if !matchingIds.isEmpty {
                        typing = ""
                        waitingForVoice = false
                    }
                } else {
                    activeVoiceParts[turn] = left
                }
            } else if let entry = bufferedHers.removeValue(forKey: finished.id) {
                waitingForVoice = false
                cancelBufferTimeout(for: entry.turn)
                commitHerEntry(entry, skipAutoPlay: true)
            }
        }
        playNextVoice()
    }

    private func cancelBufferedTurn(_ turn: Int64) {
        cancelBufferTimeout(for: turn)
        autoVoiceQueue.removeAll { $0.turn == turn }
        activeVoiceParts.removeValue(forKey: turn)
        if currentVoiceItem?.turn == turn {
            currentVoiceItem = nil
            player.stop()
            playNextVoice()
        }
        if bufferedReplyTurn == turn {
            bufferedReplyTurn = nil
            bufferedReplyText = ""
        }
        let matchingIds = bufferedHers.values.filter { $0.turn == turn }.map(\.id)
        for bid in matchingIds {
            if let entry = bufferedHers.removeValue(forKey: bid) {
                commitHerEntry(entry, skipAutoPlay: true)
            }
        }
    }

    private func releaseBufferedVoice(id: String?, turn: Int64?) {
        cancelBufferTimeout(for: turn)
        var released = false
        if let id, let entry = bufferedHers.removeValue(forKey: id) {
            commitHerEntry(entry, skipAutoPlay: true)
            released = true
        }
        if let turn {
            let matchingIds = bufferedHers.values.filter { $0.turn == turn }.map(\.id)
            for bid in matchingIds {
                if let entry = bufferedHers.removeValue(forKey: bid) {
                    commitHerEntry(entry, skipAutoPlay: true)
                    released = true
                }
            }
            if bufferedReplyTurn == turn {
                if !released && !bufferedReplyText.isEmpty {
                    if inCall && captionTurn == turn && !captionTiming.ended { caption = bufferedReplyText }
                    else if !inCall && typing.isEmpty { typing = bufferedReplyText }
                }
                bufferedReplyTurn = nil
                bufferedReplyText = ""
            }
        } else if !released && id == nil && !bufferedReplyText.isEmpty {
            if inCall { caption = bufferedReplyText }
            else if typing.isEmpty { typing = bufferedReplyText }
            bufferedReplyTurn = nil
            bufferedReplyText = ""
        }
        if bufferedHers.isEmpty {
            waitingForVoice = false
        }
    }

    private func flushAllBufferedText() {
        cueGeneration &+= 1
        bufferTimeouts.values.forEach { $0.cancel() }
        bufferTimeouts.removeAll()
        let entries = Array(bufferedHers.values)
        bufferedHers.removeAll()
        for entry in entries {
            commitHerEntry(entry, skipAutoPlay: true)
        }
        if !bufferedReplyText.isEmpty && typing.isEmpty && entries.isEmpty && !inCall {
            typing = bufferedReplyText
        }
        bufferedReplyTurn = nil
        bufferedReplyText = ""
        waitingForVoice = false
    }

    private func herSaid(_ message: [String: Any]) {
        guard let id = message["id"] as? String,
              !id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              let store = chatStore(for: message) else { return }
        let voice = (message["opus"] as? String).flatMap(Crypto.unb64)
        let ms = (message["ms"] as? NSNumber)?.intValue ?? 0
        let turn = (message["turn"] as? NSNumber)?.int64Value
        let stream = (message["relay_stream"] as? NSNumber)?.uint64Value
        let rev = (message["rev"] as? NSNumber)?.intValue ?? (voice == nil ? 1 : 2)
        let isVoiced = (message["voiced"] as? Bool) ?? (voice != nil)

        if var existing = bufferedHers[id] {
            existing.message = message
            existing.rev = max(existing.rev, rev)
            if let voice {
                existing.voice = voice
                existing.ms = ms
            }
            bufferedHers[id] = existing
            let alreadyStreamed = turn.map { streamedVoiceTurns.contains($0) } ?? false
            let alreadyRelayed = stream.map { computerAudio.relayedVoice($0) } ?? false
            if let turn, alreadyStreamed {
                if activeVoiceParts[turn, default: 0] == 0 {
                    bufferedHers.removeValue(forKey: id)
                    cancelBufferTimeout(for: turn)
                    waitingForVoice = false
                    typing = ""
                    commitHerEntry(existing, skipAutoPlay: true)
                }
                return
            }
            if alreadyRelayed {
                if turn.map({ releasedCueTurns.contains($0) || failedVoiceTurns.contains($0) }) ?? true {
                    bufferedHers.removeValue(forKey: id)
                    cancelBufferTimeout(for: turn)
                    waitingForVoice = false
                    commitHerEntry(existing, skipAutoPlay: true)
                }
                return
            }
            if let voice {
                if canAutoPlayVoice {
                    enqueueBufferedAutoVoice(id: id, voice: voice, turn: turn, stream: stream)
                } else {
                    bufferedHers.removeValue(forKey: id)
                    cancelBufferTimeout(for: turn)
                    waitingForVoice = false
                    commitHerEntry(existing, skipAutoPlay: true)
                }
            }
            return
        }

        let alreadyStreamed = turn.map { streamedVoiceTurns.contains($0) } ?? false
        let alreadyRelayed = stream.map { computerAudio.relayedVoice($0) } ?? false
        let cueReleased = turn.map { releasedCueTurns.contains($0) } ?? false
        let voiceFailed = turn.map { failedVoiceTurns.contains($0) } ?? false
        let hasActiveParts = turn.map { activeVoiceParts[$0, default: 0] > 0 } ?? false
        let needsAudioSync = (store === chat) && shouldBufferVoiceText && isVoiced && !voiceFailed && !cueReleased && (
            hasActiveParts
            || (voice == nil && !alreadyStreamed)
            || (voice != nil && !alreadyStreamed && !alreadyRelayed && canAutoPlayVoice)
        )

        if needsAudioSync {
            let entry = BufferedHer(message: message, id: id, turn: turn, store: store, rev: rev,
                                    voice: voice, ms: ms, relayStream: stream)
            bufferedHers[id] = entry
            armBufferTimeout(for: turn ?? 0)
            if !alreadyStreamed && typing.isEmpty {
                waitingForVoice = true
            }
            if let voice, !alreadyStreamed, !alreadyRelayed, canAutoPlayVoice {
                enqueueBufferedAutoVoice(id: id, voice: voice, turn: turn, stream: stream)
            }
            return
        }

        let entry = BufferedHer(message: message, id: id, turn: turn, store: store, rev: rev,
                                voice: voice, ms: ms, relayStream: stream)
        commitHerEntry(entry, skipAutoPlay: alreadyStreamed || alreadyRelayed)
    }

    private func enqueueBufferedAutoVoice(id: String, voice: Data, turn: Int64?, stream: UInt64?) {
        if currentVoiceItem?.id == id || autoVoiceQueue.contains(where: { $0.id == id }) { return }
        autoVoiceQueue.append(QueuedVoice(id: id, voice: voice, turn: turn, partText: nil, relay: stream))
        playNextVoice()
    }

    private func commitHerEntry(_ entry: BufferedHer, skipAutoPlay: Bool) {
        let message = entry.message
        let id = entry.id
        let text = message["text"] as? String ?? ""
        let voice = entry.voice
        let ms = entry.ms
        let store = entry.store
        let new = !store.has(id)
        let newVoice = voice.map { new || store.voice(id) != $0 } ?? false
        var saved = true
        if new {
            let rawT = (message["t"] as? NSNumber)?.int64Value ?? Crypto.now()
            saved = store.add(Item(id: id, his: false, t: rawT,
                           kind: voice == nil ? .text : .voice, text: text, ms: ms, link: message["link"] as? String),
                      voice: voice)
        } else if let voice, newVoice {
            saved = store.update(id, voice: voice) {
                $0.kind = .voice
                $0.ms = ms
            }
        }
        guard saved else { return }
        send(["type": "got", "ids": [["id": id, "rev": entry.rev]]])
        guard store === chat else { return }
        if entry.turn == nil || activeVoiceParts[entry.turn!, default: 0] == 0 {
            waitingForVoice = false
            typing = ""
            if bufferedReplyTurn == entry.turn {
                bufferedReplyTurn = nil
                bufferedReplyText = ""
            }
        }
        items = chat.items
        triggerSeaBurst(0.82)
        syncLiveActivity()
        if !front, new {
            notify(message["link"] == nil ? text : LF("notify.share_link", text))
        } else if !skipAutoPlay, newVoice, canAutoPlayVoice {
            if let stream = entry.relayStream, computerAudio.relayedVoice(stream) { return }
            if let turn = entry.turn, streamedVoiceTurns.contains(turn) { return }
            if let voice {
                enqueueBufferedAutoVoice(id: id, voice: voice, turn: entry.turn, stream: entry.relayStream)
            }
        }
    }

    private var canAutoPlayVoice: Bool {
        front && autoPlayVoice && !inCall && !sleeping && !muted && !computerAudio.settling
    }

    private func playNextVoice() {
        guard !autoVoiceQueue.isEmpty else { return }
        guard canAutoPlayVoice else {
            autoVoiceQueue.removeAll()
            flushAllBufferedText()
            return
        }
        while !autoVoiceQueue.isEmpty && player.playing == nil && !computerAudio.hasLiveVoice {
            let next = autoVoiceQueue.removeFirst()
            if let stream = next.relay, computerAudio.relayedVoice(stream) {
                if let entry = bufferedHers.removeValue(forKey: next.id) {
                    commitHerEntry(entry, skipAutoPlay: true)
                }
                continue
            }
            guard let voice = next.voice ?? chat.voice(next.id) else {
                if let entry = bufferedHers.removeValue(forKey: next.id) {
                    commitHerEntry(entry, skipAutoPlay: true)
                }
                continue
            }
            currentVoiceItem = next
            player.play(next.id, voice, rate: 48000, channels: 2, relay: computerAudio.relayMixer)
            if player.playing != next.id {
                currentVoiceItem = nil
                if let turn = next.turn, next.partText != nil {
                    let left = max(0, (activeVoiceParts[turn] ?? 1) - 1)
                    if left == 0 { activeVoiceParts.removeValue(forKey: turn) } else { activeVoiceParts[turn] = left }
                }
                if let entry = bufferedHers.removeValue(forKey: next.id) {
                    commitHerEntry(entry, skipAutoPlay: true)
                }
            }
        }
    }

    private func notify(_ text: String) {
        let content = UNMutableNotificationContent()
        content.title = her
        content.body = text
        if !sleeping && !muted { content.sound = .default }
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: UUID().uuidString, content: content,
                                                                     trigger: nil))
    }

    // --- Phone uplink sending ---

    @discardableResult
    func type(_ text: String) -> Bool {
        let words = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !words.isEmpty else { return false }
        guard words.unicodeScalars.count <= 8000 else {
            note = L("note.message_too_long")
            return false
        }
        if cameraEnabled && hostAllows("camera") { cameraSampler.captureNow(trigger: "speech") }
        return post(Item(id: Crypto.b64(Crypto.bytes(8)), his: true, t: Crypto.now(), kind: .text, text: words, pending: true))
    }

    func sendVoice(_ recording: Data, ms: Int) {
        guard hostAllows("mic") else {
            note = L("call.mic_denied")
            return
        }
        if cameraEnabled && hostAllows("camera") { cameraSampler.captureNow(trigger: "speech") }
        post(Item(id: Crypto.b64(Crypto.bytes(8)), his: true, t: Crypto.now(), kind: .voice, text: "", ms: ms, pending: true),
             voice: recording)
    }

    private var sentItemsAt: [String: Date] = [:]

    func hostAllows(_ gate: String) -> Bool {
        connected && awake == true && (hostGates[gate] ?? false)
    }

    func setSense(_ key: String, _ on: Bool) {
        switch key {
        case "camera": cameraEnabled = on
        case "heart_rate": heartRateEnabled = on
        case "health_sleep": healthSleepEnabled = on
        case "motion_activity": motionActivityEnabled = on
        case "device_state": deviceStateEnabled = on
        case "location": locationEnabled = on
        default: break
        }
    }

    private func initSensors() {
        cameraSampler.onFrame = { [weak self] jpeg, trigger, facing, ts in
            guard let self, self.connected, self.front, self.cameraEnabled, self.hostAllows("camera") else { return }
            self.send(["type": "camera_frame", "ts": ts, "trigger": trigger, "facing": facing, "jpeg": Crypto.b64(jpeg)])
        }
        heartRateMonitor.onReading = { [weak self] reading in
            guard let self, self.connected, self.heartRateEnabled, self.hostAllows("heart_rate") else { return }
            self.send([
                "type": "biometrics",
                "source": reading.source,
                "bpm": reading.bpm,
                "baseline_bpm": reading.baselineBpm,
                "delta_bpm": reading.deltaBpm,
                "trend": reading.trend,
                "quality": reading.quality,
                "ts_ms": reading.tsMs,
            ])
        }
        heartRateMonitor.onUnavailable = { [weak self] reason in
            guard let self, self.heartRateEnabled else { return }
            self.heartRateEnabled = false
            self.note = reason
        }
        locationMonitor.setHostUiLang(hostUiLang)
        healthLifeMonitor.onHealth = { [weak self] payload in
            guard let self, self.connected, self.healthSleepEnabled, self.hostAllows("health_sleep") else { return }
            self.send(payload)
        }
        healthLifeMonitor.onUnavailable = { [weak self] reason in
            guard let self, self.healthSleepEnabled else { return }
            self.healthSleepEnabled = false
            self.note = reason
        }
        lifeStateMonitor.onLifeState = { [weak self] payload in
            guard let self, self.connected else { return }
            var filtered = payload
            if !(self.motionActivityEnabled && self.hostAllows("motion_activity")) {
                filtered.removeValue(forKey: "motion")
                filtered.removeValue(forKey: "head")
            }
            if !(self.deviceStateEnabled && self.hostAllows("device_state")) {
                filtered.removeValue(forKey: "device")
                filtered.removeValue(forKey: "network")
            }
            guard filtered["motion"] != nil || filtered["head"] != nil || filtered["device"] != nil || filtered["network"] != nil else { return }
            self.send(filtered)
        }
        locationMonitor.onLocation = { [weak self] location in
            guard let self else { return }
            let summary = Self.formatLocationSummary(location)
            if !summary.isEmpty {
                self.currentCitySummary = summary
            }
            guard self.connected, self.locationEnabled, self.hostAllows("location") else { return }
            self.send([
                "type": "life_state",
                "ts": Date().timeIntervalSince1970,
                "location": location,
            ])
        }
        locationMonitor.onUnavailable = { [weak self] reason in
            guard let self, self.locationEnabled else { return }
            self.locationEnabled = false
            self.note = reason
        }
    }

    private static func formatLocationSummary(_ location: [String: Any]) -> String {
        let city = (location["city"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let district = (location["district"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let adminArea = (location["admin_area"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        var parts: [String] = []
        if !city.isEmpty {
            parts.append(city)
        } else if !adminArea.isEmpty {
            parts.append(adminArea)
        }
        if !district.isEmpty && district != parts.first {
            parts.append(district)
        }
        if !parts.isEmpty {
            return LF("location.prefix", parts.joined(separator: " "))
        }
        if let lat = location["lat"] as? Double, let lon = location["lon"] as? Double {
            return LF("location.coords", lat, lon)
        }
        return ""
    }

    private func updateSensors() {
        let activeUI = front || inCall
        let keepBg = activeUI || stayConnected || sleeping || computerAudio.enabled
        cameraSampler.setActive(paired && cameraEnabled && hostAllows("camera") && front) { [weak self] in
            self?.cameraEnabled = false
            self?.note = L("note.camera_denied")
        }
        heartRateMonitor.setActive(paired && heartRateEnabled && hostAllows("heart_rate") && keepBg)
        healthLifeMonitor.setActive(paired && healthSleepEnabled && hostAllows("health_sleep") && keepBg)
        lifeStateMonitor.configure(
            motionEnabled: paired && (motionActivityEnabled || headGesturesEnabled) && hostAllows("motion_activity") && keepBg,
            deviceEnabled: paired && deviceStateEnabled && hostAllows("device_state") && keepBg
        )
        locationMonitor.setActive(paired && locationEnabled && hostAllows("location") && keepBg)
    }

    func sendPhoto(_ image: UIImage, caption: String = "") {
        let scale = min(1, 1600 / max(image.size.width, image.size.height))
        let size = CGSize(width: image.size.width * scale, height: image.size.height * scale)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        let smaller = UIGraphicsImageRenderer(size: size, format: format).image { _ in image.draw(in: CGRect(origin: .zero, size: size)) }
        guard let jpeg = smaller.jpegData(compressionQuality: 0.8) else { return }
        post(Item(id: Crypto.b64(Crypto.bytes(8)), his: true, t: Crypto.now(), kind: .photo, text: caption, pending: true),
             photo: jpeg)
    }

    @discardableResult
    private func post(_ item: Item, voice: Data? = nil, photo: Data? = nil) -> Bool {
        guard chat.key != "unassigned" else {
            note = L("note.connect_first_name")
            connect()
            return false
        }
        guard chat.add(item, voice: voice, photo: photo) else {
            note = L("note.save_failed")
            return false
        }
        items = chat.items
        if connected, awake == true {
            resend()
        } else if connected {
            send(["type": "state", "avatar_id": avatar == nil ? "" : avatarID])
        } else {
            connect()
        }
        return true
    }

    private func wire(_ item: Item) -> [String: Any] {
        var message: [String: Any] = ["id": item.id, "t": item.t, "her": her, "character": character]
        if voiceReplies { message["voice"] = true }
        switch item.kind {
        case .text:
            message["type"] = "say"
            message["text"] = item.text
        case .voice:
            message["type"] = "voice"
            message["ms"] = item.ms
            message["opus"] = Crypto.b64(chat.voice(item.id) ?? Data())
        case .photo:
            message["type"] = "photo"
            message["jpeg"] = Crypto.b64(chat.photo(item.id) ?? Data())
            if !item.text.isEmpty { message["text"] = item.text }
        }
        return message
    }

    private func resend() {
        resendWork?.cancel()
        resendWork = nil
        guard connected, awake == true, chat.key != "unassigned" else { return }
        let now = Date()
        var hasUnacked = false
        for item in chat.items where item.his && item.pending {
            if sentItems.contains(item.id) {
                if let last = sentItemsAt[item.id], now.timeIntervalSince(last) < 15.0 {
                    hasUnacked = true
                    continue
                }
            }
            guard send(wire(item)) else { return }
            sentItems.insert(item.id)
            sentItemsAt[item.id] = now
            hasUnacked = true
        }
        if hasUnacked {
            let again = DispatchWorkItem { [weak self] in
                guard let self else { return }
                self.resendWork = nil
                guard self.connected, self.awake == true else { return }
                self.resend()
            }
            resendWork = again
            DispatchQueue.main.asyncAfter(deadline: .now() + 15.0, execute: again)
        }
    }

    func play(_ item: Item, from store: Chat? = nil) {
        autoVoiceQueue.removeAll()
        currentVoiceItem = nil
        flushAllBufferedText()
        if player.playing == item.id {
            player.stop()
            return
        }
        guard !sleeping, !muted else { return }
        if let recording = (store ?? chat).voice(item.id) {
            player.play(item.id, recording, rate: item.his ? 16000 : 48000, channels: item.his ? 1 : 2, relay: computerAudio.relayMixer)
        }
    }

    func toggleSleep() {
        if computerAudio.enabled { computerAudio.sleep(); return }
        guard connected, awake == true else {
            note = L("note.connect_first")
            return
        }
        guard sleepAvailable else {
            note = L("note.sleep_unavailable")
            return
        }
        note = ""
        send(["type": "sleep", "on": !sleeping])
    }

    func stopSleep() {
        if computerAudio.enabled {
            computerAudio.stopSleep()
        }
        if sleeping {
            send(["type": "sleep", "on": false])
            stopBedtime()
        }
    }

    private func startBedtime() {
        guard let session, !sleeping, !computerAudio.enabled else { return }
        if !inCall {
            phoneAudio.stay(false)
            player.stop()
            let audio = Voice(session: session, playbackOnly: true)
            audio.muted = muted
            do {
                try audio.start()
                bedtime = audio
            } catch {
                audio.stop()
                session.message(["type": "sleep", "on": false])
                note = L("note.audio_open_failed")
                return
            }
        }
        sleeping = true
        note = ""
        updateNetworkWatch()
        updateSensors()
        syncLiveActivity()
    }

    private func stopBedtime() {
        sleeping = false
        guard let audio = bedtime else { updateNetworkWatch(); updateSensors(); syncLiveActivity(); return }
        bedtime = nil
        audio.stop()
        if !front && paired {
            if stayConnected { phoneAudio.stay(true) } else { session?.hangUp() }
        }
        updateNetworkWatch()
        updateSensors()
        syncLiveActivity()
    }

    func recordingBedtime(_ on: Bool) {
        if on { bedtime?.pausePlayback() } else { bedtime?.resumePlayback() }
    }

    // --- Live call ---

    func call() {
        guard let session else {
            note = connected ? L("call.need_wifi") : L("call.need_pc")
            connect()
            return
        }
        guard !computerAudio.enabled else {
            note = L("call.stop_relay_first")
            return
        }
        guard !sleeping else {
            note = L("call.stop_sleep_first")
            return
        }
        guard hostAllows("mic") else {
            note = L("call.mic_denied")
            return
        }
        AVCaptureDevice.requestAccess(for: .audio) { granted in
            DispatchQueue.main.async {
                guard granted, self.hostAllows("mic") else {
                    self.note = L("call.mic_denied")
                    return
                }
                guard self.session === session, !self.inCall, !self.computerAudio.enabled else { return }
                self.player.stop()
                let voice = Voice(session: session)
                voice.muted = self.muted
                voice.speaker = self.speaker
                do {
                    try voice.start()
                } catch {
                    voice.stop()
                    self.note = L("note.audio_open_failed")
                    return
                }
                self.voice = voice
                self.inCall = true
                self.syncProximityMonitoring()
                self.updateNetworkWatch()
                self.updateSensors()
                if self.cameraEnabled && self.hostAllows("camera") { self.cameraSampler.captureNow(trigger: "speech") }
                session.message(["type": "call", "on": true, "near": self.near])
            }
        }
    }

    private func updateCaptionTiming(previous: Int64?) {
        captionExpiry?.cancel()
        captionExpiry = nil
        if previous != captionTurn { caption = "" }
        let wasSpeaking = speaking
        speaking = captionTiming.speaking
        if speaking != wasSpeaking { syncLiveActivity() }
        guard let seconds = captionTiming.hideAfter else { return }
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.caption = ""
            self.captionExpiry = nil
            if let turn = self.captionTurn, self.bufferedReplyTurn == turn {
                self.bufferedReplyTurn = nil
                self.bufferedReplyText = ""
                self.cancelBufferTimeout(for: turn)
            }
        }
        captionExpiry = work
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds, execute: work)
    }

    private func clearCaption() {
        captionExpiry?.cancel()
        captionExpiry = nil
        captionTiming = CallCaptionTiming()
        caption = ""
        speaking = false
    }

    func hangUp() { stopCall(tell: true) }

    private func stopCall(tell: Bool) {
        if tell { session?.message(["type": "call", "on": false]) }
        voice?.stop()
        voice = nil
        clearCaption()
        typing = ""
        inCall = false
        sleeping = false
        syncProximityMonitoring()
        updateNetworkWatch()
        updateSensors()
        syncLiveActivity()
        if !front, let session {
            if stayConnected {
                phoneAudio.stay(true)
                pace(session, 45)
            } else {
                session.hangUp()
            }
        }
    }

    func setNear(_ near: Bool) {
        self.near = near
        if inCall { session?.message(["type": "call", "on": true, "near": near]) }
    }

    func setPanProtection(_ on: Bool) {
        send(["type": "bt-pan", "on": on])
    }

    func setComputerAudio(_ on: Bool) {
        guard !inCall else { return }
        if on && !computerAudio.relayAvailable && session == nil {
            note = L("relay.status.paused")
            return
        }
        if on {
            send(["type": "relay-retry"])
            player.stop()
            if sleeping {
                send(["type": "sleep", "on": false])
                stopBedtime()
            }
        }
        computerAudio.setEnabled(on)
        updateDedicatedLinks()
        updateNetworkWatch()
        updateSensors()
    }

    // --- CoreHaptics Continuous Gentle Breathing/Heartbeat, Headset MPRemoteCommandCenter & Proximity ---

    private func prepareHapticEngine() {
        guard CHHapticEngine.capabilitiesForHardware().supportsHaptics else { return }
        do {
            let engine = try CHHapticEngine()
            engine.isAutoShutdownEnabled = true
            engine.resetHandler = { [weak self] in
                try? self?.hapticEngine?.start()
            }
            hapticEngine = engine
        } catch {
            hapticEngine = nil
        }
    }

    func playBreathingHaptic(durationSecs: TimeInterval = 3.2) {
        guard hapticsEnabled, CHHapticEngine.capabilitiesForHardware().supportsHaptics else { return }
        if hapticEngine == nil { prepareHapticEngine() }
        guard let engine = hapticEngine else { return }
        do {
            try engine.start()
            let half = durationSecs * 0.5
            let inhale = CHHapticEvent(
                eventType: .hapticContinuous,
                parameters: [
                    CHHapticEventParameter(parameterID: .hapticIntensity, value: 0.28),
                    CHHapticEventParameter(parameterID: .hapticSharpness, value: 0.12),
                ],
                relativeTime: 0,
                duration: half
            )
            let exhale = CHHapticEvent(
                eventType: .hapticContinuous,
                parameters: [
                    CHHapticEventParameter(parameterID: .hapticIntensity, value: 0.14),
                    CHHapticEventParameter(parameterID: .hapticSharpness, value: 0.08),
                ],
                relativeTime: half,
                duration: half
            )
            let pattern = try CHHapticPattern(events: [inhale, exhale], parameters: [])
            let player = try engine.makePlayer(with: pattern)
            try player.start(atTime: 0)
        } catch {
            playHaptic(.soft)
        }
    }

    func playHeartbeatHaptic() {
        guard hapticsEnabled, CHHapticEngine.capabilitiesForHardware().supportsHaptics else { return }
        if hapticEngine == nil { prepareHapticEngine() }
        guard let engine = hapticEngine else { return }
        do {
            try engine.start()
            let lub = CHHapticEvent(
                eventType: .hapticTransient,
                parameters: [
                    CHHapticEventParameter(parameterID: .hapticIntensity, value: 0.55),
                    CHHapticEventParameter(parameterID: .hapticSharpness, value: 0.18),
                ],
                relativeTime: 0
            )
            let dub = CHHapticEvent(
                eventType: .hapticTransient,
                parameters: [
                    CHHapticEventParameter(parameterID: .hapticIntensity, value: 0.35),
                    CHHapticEventParameter(parameterID: .hapticSharpness, value: 0.14),
                ],
                relativeTime: 0.18
            )
            let pattern = try CHHapticPattern(events: [lub, dub], parameters: [])
            let player = try engine.makePlayer(with: pattern)
            try player.start(atTime: 0)
        } catch {
            playHaptic(.light)
        }
    }

    private func configureRemoteCommands() {
        let center = MPRemoteCommandCenter.shared()
        center.togglePlayPauseCommand.isEnabled = true
        center.togglePlayPauseCommand.addTarget { [weak self] _ in
            DispatchQueue.main.async { self?.cycleVoiceQuick() }
            return .success
        }
        center.playCommand.isEnabled = true
        center.playCommand.addTarget { [weak self] _ in
            DispatchQueue.main.async { self?.setVoiceMode(.always, userInitiated: true) }
            return .success
        }
        center.pauseCommand.isEnabled = true
        center.pauseCommand.addTarget { [weak self] _ in
            DispatchQueue.main.async { self?.setVoiceMode(.off, userInitiated: true) }
            return .success
        }
    }

    private var shouldEnableProximityMonitoring: Bool {
        inCall
            && front
            && outputDevice == .earpiece
            && !speaker
            && phoneAudio.isUsingBuiltInReceiverOnly
    }

    private func configureProximityMonitoring() {
        UIDevice.current.isProximityMonitoringEnabled = false
        proximityObserver = NotificationCenter.default.addObserver(
            forName: UIDevice.proximityStateDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            guard let self else { return }
            guard self.shouldEnableProximityMonitoring else {
                self.syncProximityMonitoring()
                return
            }
            if UIDevice.current.proximityState {
                try? AVAudioSession.sharedInstance().overrideOutputAudioPort(.none)
            }
        }
    }

    private func syncProximityMonitoring() {
        let shouldEnable = shouldEnableProximityMonitoring
        if UIDevice.current.isProximityMonitoringEnabled != shouldEnable {
            UIDevice.current.isProximityMonitoringEnabled = shouldEnable
        }
    }

    // --- Thin-Terminal Voice Modes, Output Routing, Quick Actions & Live Activity ---

    func triggerSeaBurst(_ amount: Double) {
        seaBurstAmount = amount
        seaBurstToken &+= 1
    }

    func playHaptic(_ style: UIImpactFeedbackGenerator.FeedbackStyle = .light) {
        guard hapticsEnabled else { return }
        let gen = UIImpactFeedbackGenerator(style: style)
        gen.impactOccurred()
    }

    func setVoiceMode(_ mode: WifeVoiceMode, userInitiated: Bool = true) {
        voiceMode = mode
        switch mode {
        case .always:
            muted = false
            autoPlayVoice = true
            triggerSeaBurst(0.60)
            if userInitiated, session != nil, !inCall, !computerAudio.enabled, !sleeping,
               AVCaptureDevice.authorizationStatus(for: .audio) == .authorized {
                call()
            }
        case .hold:
            if inCall { hangUp() }
            muted = false
            autoPlayVoice = true
            triggerSeaBurst(0.48)
        case .off:
            if inCall { hangUp() }
            muted = true
        }
        if userInitiated { playHaptic(.soft) }
        syncLiveActivity()
    }

    func cycleVoiceQuick() {
        if voiceMode == .always {
            setVoiceMode(.off, userInitiated: true)
        } else {
            setVoiceMode(.always, userInitiated: true)
        }
    }

    func applyQuickAction(_ kind: WifeQuickActionKind) {
        pendingQuickAction = kind
        switch kind {
        case .wake:
            setVoiceMode(.always, userInitiated: true)
        case .hold:
            setVoiceMode(.hold, userInitiated: true)
        case .mute:
            setVoiceMode(.off, userInitiated: true)
        case .type, .photo:
            triggerSeaBurst(0.56)
        }
    }

    func applyOutputDeviceRoute() {
        switch outputDevice {
        case .speaker:
            speaker = true
        case .earpiece, .headphones:
            speaker = false
        }
        syncProximityMonitoring()
        guard !inCall else { return }
        let audioSession = AVAudioSession.sharedInstance()
        switch outputDevice {
        case .speaker:
            try? audioSession.overrideOutputAudioPort(.speaker)
        case .earpiece, .headphones:
            try? audioSession.overrideOutputAudioPort(.none)
        }
    }

    func applyAlternateAppIcon() {
        guard UIApplication.shared.supportsAlternateIcons else { return }
        let target = iconStyle.alternateIconName
        if UIApplication.shared.alternateIconName != target {
            UIApplication.shared.setAlternateIconName(target) { _ in }
        }
    }

    func syncLiveActivity() {
        let shouldShow = paired && (dynamicIslandEnabled || lockLiveActivityEnabled)
        let snapshot = WifeActivitySnapshot(
            enabled: shouldShow,
            companionId: chat.key,
            herName: her,
            whisper: latestHerWhisper,
            statusText: liveActivityStatusText,
            voiceMode: voiceMode,
            isSpeaking: isStreamingReply,
            isConnected: connected,
            isBedtime: sleeping || computerAudio.settling,
            avatarKey: sharedAvatarKey
        )
        WifeActivityManager.shared.sync(snapshot)
        let standByState = WifeStandBySharedState(
            herName: her,
            whisper: latestHerWhisper,
            isBedtime: sleeping || computerAudio.settling,
            isConnected: connected,
            avatarJPEG: sharedAvatarJPEG,
            updatedAt: Date().timeIntervalSince1970
        )
        standByState.save()
        WidgetCenter.shared.reloadTimelines(ofKind: "io.wife.mobile.standby")
    }

    func unpair() {
        if inCall { stopCall(tell: true) }
        stopBedtime()
        setComputerAudio(false)
        usb.stop()
        bluetooth.stop()
        retry?.cancel()
        retry = nil
        session?.hangUp()
        session = nil
        keep.update { state in
            state.removeAll()
        }
        applyHostUiLang("")
        selectAvatar("")
        WifeSharedAvatarStore.clear()
        WifeStandBySharedState.clear()
        WifeActivityManager.shared.endAll()
        refresh()
        updateConnection()
        updateNetworkWatch()
        updateSensors()
        note = L("pair.unpaired")
    }

    // --- Pairing ---

    func saveMail(_ config: MailConfig?, syncedFromPC: Bool = false) {
        keep.update { saved in
            saved["mail"] = config?.fields
            saved["mailCleared"] = config == nil
            saved["mailSynced"] = (config != nil && syncedFromPC)
        }
        refresh()
        if mailConfig != config {
            addressNote = L("mail.save_failed")
        } else if config == nil {
            addressNote = L("mail.cleared")
        } else if syncedFromPC {
            addressNote = L("mail.synced")
        } else {
            addressNote = L("mail.saved")
        }
    }

    func checkMail() {
        guard !checkingMail else { return }
        checkingMail = true
        addressNote = L("mail.checking")
        let link = self.link
        DispatchQueue.global(qos: .userInitiated).async {
            let success: Bool
            do {
                try link.checkMail()
                success = true
            } catch {
                success = false
            }
            DispatchQueue.main.async {
                self.checkingMail = false
                if success { self.addressUpdated() }
                else { self.addressNote = L("mail.not_found") }
            }
        }
    }

    func applyHereURI(_ uri: String) {
        let trimmed = uri.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("wife://pair?") {
            repairingFromAddressScan = true
            addressNote = L("address.repairing")
            pair(trimmed)
            return
        }
        guard paired else { note = L("address.pair_first"); return }
        guard link.applyHereURI(trimmed) else {
            addressNote = L("address.invalid")
            return
        }
        addressUpdated()
    }

    private func addressUpdated() {
        addressNote = L("address.updated")
        if let session, !inCall, bedtime == nil {
            session.hangUp()
            closed(session)
        }
        if session == nil { reconnectImmediately(reopenSockets: true, allowMail: false) }
    }

    private func pairErrorMessage(_ err: WifeLink.Link.PairError) -> String {
        switch err {
        case .notPairingCode: return L("pair.error.not_code")
        case .computerUnreachable: return L("pair.error.unreachable")
        case .invalidOrExpiredCode: return L("pair.error.invalid")
        }
    }

    func pair(_ qr: String) {
        setComputerAudio(false)
        usb.stop()
        bluetooth.stop()
        note = L("pair.in_progress")
        let fromAddressScan = repairingFromAddressScan
        repairingFromAddressScan = false
        if !fromAddressScan { addressNote = "" }
        let name = UIDevice.current.name
        work.async {
            let problem = self.link.pair(qr, phoneName: name)
            DispatchQueue.main.async {
                self.refresh()
                let message = problem.map { self.pairErrorMessage($0) }
                self.note = message ?? ""
                if fromAddressScan {
                    self.addressNote = message ?? L("pair.repaired")
                }
                if problem == nil {
                    self.selectAvatar("")
                    self.session?.hangUp()
                    self.connect()
                    self.syncLiveActivity()
                }
                self.updateDedicatedLinks()
                self.updateNetworkWatch()
                self.updateSensors()
            }
        }
    }
}
