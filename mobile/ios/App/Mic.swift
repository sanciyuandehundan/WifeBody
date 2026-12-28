import Combine
import AVFoundation
import Copus

/// 16 kHz mono 20 ms frame Opus microphone encoder (protocol.md audio encoding).
final class MicEncoder {
    private let format = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: false)!
    private let encoder: OpaquePointer
    private var converter: AVAudioConverter?
    private var pending: [Int16] = []
    private(set) var level: Float = 0

    struct Problem: LocalizedError {
        let errorDescription: String?
    }

    init() {
        var error: Int32 = 0
        encoder = opus_encoder_create(16000, 1, OPUS_APPLICATION_VOIP, &error)!
    }

    deinit { opus_encoder_destroy(encoder) }

    func reset(_ input: AVAudioFormat) throws {
        guard input.sampleRate > 0, let converter = AVAudioConverter(from: input, to: format) else {
            throw Problem(errorDescription: LF("mic.format_failed", "\(input)"))
        }
        self.converter = converter
        pending = []
    }

    func encode(_ buffer: AVAudioPCMBuffer) -> [Data] {
        guard let converter else { return [] }
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * 16000 / buffer.format.sampleRate) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else { return [] }
        var given = false
        converter.convert(to: out, error: nil) { _, status in
            if given {
                status.pointee = .noDataNow
                return nil
            }
            given = true
            status.pointee = .haveData
            return buffer
        }
        let samples = UnsafeBufferPointer(start: out.int16ChannelData![0], count: Int(out.frameLength))
        if !samples.isEmpty {
            level = min(1, sqrt(samples.reduce(Float(0)) { $0 + Float($1) * Float($1) } / Float(samples.count)) / 6000)
        }
        pending += samples
        var frames: [Data] = []
        var packet = [UInt8](repeating: 0, count: 1500)
        while pending.count >= 320 {
            let n = pending.withUnsafeBufferPointer { opus_encode(encoder, $0.baseAddress!, 320, &packet, 1500) }
            if n > 0 { frames.append(Data(packet[0..<Int(n)])) }
            pending.removeFirst(320)
        }
        return frames
    }
}

/// Records voice messages or phone voiceprint clips; `voiceprint == true` uses the call voice-processing chain for consistent verification features.
final class Recorder: ObservableObject {
    @Published private(set) var recording = false
    @Published private(set) var level: Float = 0
    @Published private(set) var started = Date()
    private let voiceprint: Bool
    private let audio = PhoneAudio.shared
    private var mode: PhoneAudio.Mode?
    private var resume: (() -> Void)?
    private let mic = MicEncoder()
    private var frames: [Data] = []
    private let lock = NSLock()

    init(voiceprint: Bool = false) {
        self.voiceprint = voiceprint
    }

    func start() throws {
        let (mode, resume) = try audio.beforeRecording(voiceprint)
        var started = false
        var claimed = false
        var tapped = false
        let engine = audio.engine
        defer {
            if !started {
                if tapped { engine.inputNode.removeTap(onBus: 0) }
                if claimed { audio.release(mode) }
                resume()
            }
        }
        try audio.claim(mode)
        claimed = true
        if mode == .record { try engine.inputNode.setVoiceProcessingEnabled(true) }
        _ = engine.mainMixerNode
        let input = engine.inputNode.outputFormat(forBus: 0)
        try mic.reset(input)
        lock.lock()
        frames = []
        lock.unlock()
        engine.inputNode.installTap(onBus: 0, bufferSize: 1024, format: input) { [weak self] buffer, _ in
            guard let self else { return }
            let made = self.mic.encode(buffer)
            self.lock.lock()
            self.frames += made
            self.lock.unlock()
            let level = self.mic.level
            DispatchQueue.main.async { self.level = level }
        }
        tapped = true
        engine.prepare()
        try engine.start()
        self.mode = mode
        self.resume = resume
        self.started = Date()
        started = true
        recording = true
    }

    func stop() -> (Data, Int) {
        if let mode {
            audio.engine.inputNode.removeTap(onBus: 0)
            audio.release(mode)
            self.mode = nil
            resume?()
            resume = nil
        }
        recording = false
        level = 0
        lock.lock()
        defer { lock.unlock() }
        let made = frames
        frames = []
        return (Recording.pack(made), made.count * 20)
    }
}

/// Voice message player (16 kHz mono for his recordings, 48 kHz binaural stereo for her voice).
final class Player: ObservableObject {
    @Published private(set) var playing: String?
    var finished: () -> Void = {}
    var started: (String) -> Void = { _ in }

    private func observeStart(_ id: String, _ token: UInt64) {
        guard generation == token, playing == id else { return }
        if let node = player ?? relayMixer?.messageNode,
           let time = node.lastRenderTime, let position = node.playerTime(forNodeTime: time),
           position.sampleTime > 0 {
            started(id)
        } else {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.01) { [weak self] in
                self?.observeStart(id, token)
            }
        }
    }
    private let audio = PhoneAudio.shared
    private var player: AVAudioPlayerNode?
    private weak var relayMixer: RelayMixer?
    private let decodeQueue = DispatchQueue(label: "wife.message.decode", qos: .userInitiated)
    private var generation: UInt64 = 0

    func play(_ id: String, _ recording: Data, rate: Int32, channels: Int32 = 1, relay: RelayMixer?) {
        stop()
        let ch = channels == 2 ? 2 : 1
        if let relay {
            relayMixer = relay
            playing = id
            let token = generation
            decodeQueue.async { [weak self, weak relay] in
                let samples = Recording.decode(recording, rate: rate, channels: Int32(ch))
                let buffer = RelayMixer.messageBuffer(samples, channels: ch, rate: Int(rate))
                DispatchQueue.main.async {
                    guard let self, self.generation == token else { return }
                    let done = { [weak self] in
                        guard let self, self.generation == token else { return }
                        self.playing = nil
                        self.relayMixer = nil
                        self.finished()
                    }
                    guard let relay, let buffer, relay.playMessage(buffer, completion: done) else {
                        done()
                        return
                    }
                    self.observeStart(id, token)
                }
            }
            return
        }
        let samples = Recording.decode(recording, rate: rate, channels: Int32(ch))
        let frameCount = samples.count / ch
        guard frameCount > 0 else { return }
        guard let format = AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: AVAudioChannelCount(ch)),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frameCount)),
              let channelData = buffer.floatChannelData else { return }
        do { try audio.claim(.message) } catch { return }
        buffer.frameLength = AVAudioFrameCount(frameCount)
        if ch == 2 {
            let left = channelData[0]
            let right = channelData[1]
            for i in 0..<frameCount {
                left[i] = Float(samples[i * 2]) / 32768
                right[i] = Float(samples[i * 2 + 1]) / 32768
            }
        } else {
            let out = channelData[0]
            for i in 0..<frameCount { out[i] = Float(samples[i]) / 32768 }
        }
        let player = AVAudioPlayerNode()
        audio.engine.attach(player)
        audio.engine.connect(player, to: audio.engine.mainMixerNode, format: format)
        self.player = player
        playing = id
        player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self, weak player] _ in
            DispatchQueue.main.async {
                if let self, let player, self.player === player {
                    self.stop()
                    self.finished()
                }
            }
        }
        do {
            audio.engine.prepare()
            try audio.engine.start()
            guard audio.engine.isRunning else { stop(); return }
            player.play()
            observeStart(id, generation)
        } catch { stop() }
    }

    func stop() {
        generation &+= 1
        playing = nil
        if let relay = relayMixer {
            relayMixer = nil
            relay.stopMessagePlayer()
        }
        guard let player else { return }
        self.player = nil
        player.stop()
        audio.engine.stop()
        audio.engine.detach(player)
        audio.release(.message)
    }
}
