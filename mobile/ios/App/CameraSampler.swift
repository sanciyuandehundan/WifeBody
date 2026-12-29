import AVFoundation
import UIKit
import WifeLink

/// Low-power single-frame camera sampler: grabs one upright JPEG in memory on speech or configurable periodic interval, never writes to disk.
final class CameraSampler: NSObject, AVCapturePhotoCaptureDelegate {
    var onFrame: ((_ jpeg: Data, _ trigger: String, _ facing: String, _ ts: Int64) -> Void)?
    var position: AVCaptureDevice.Position = CameraSampler.savedPosition() {
        didSet {
            UserDefaults.standard.set(position == .back ? "back" : "front", forKey: "cameraPosition")
            queue.async { [weak self] in
                self?.session?.stopRunning()
                self?.session = nil
                self?.output = nil
            }
        }
    }
    var minCaptureIntervalSecs: TimeInterval = CameraSampler.savedMinInterval() {
        didSet { UserDefaults.standard.set(minCaptureIntervalSecs, forKey: "cameraMinIntervalSecs") }
    }
    var periodicIntervalSecs: TimeInterval = CameraSampler.savedPeriodicInterval() {
        didSet {
            UserDefaults.standard.set(periodicIntervalSecs, forKey: "cameraPeriodicIntervalSecs")
            queue.async { [weak self] in
                guard let self, self.active, !self.suspendedForForeground else { return }
                self.rescheduleTimerLocked()
            }
        }
    }

    private static func savedPosition() -> AVCaptureDevice.Position {
        UserDefaults.standard.string(forKey: "cameraPosition") == "back" ? .back : .front
    }
    private static func savedMinInterval() -> TimeInterval {
        let v = UserDefaults.standard.double(forKey: "cameraMinIntervalSecs")
        return v >= 0.5 ? v : 3.0
    }
    private static func savedPeriodicInterval() -> TimeInterval {
        let v = UserDefaults.standard.double(forKey: "cameraPeriodicIntervalSecs")
        return v >= 5.0 ? v : 25.0
    }

    func configure(position rawPos: String? = nil, minIntervalSecs: TimeInterval? = nil, periodicIntervalSecs: TimeInterval? = nil) {
        if let rawPos {
            position = rawPos.lowercased() == "back" ? .back : .front
        }
        if let minIntervalSecs, minIntervalSecs >= 0.5 {
            self.minCaptureIntervalSecs = minIntervalSecs
        }
        if let periodicIntervalSecs, periodicIntervalSecs >= 5.0 {
            self.periodicIntervalSecs = periodicIntervalSecs
        }
    }

    private let queue = DispatchQueue(label: "wife.camera", qos: .utility)
    private var session: AVCaptureSession?
    private var output: AVCapturePhotoOutput?
    private var timer: DispatchSourceTimer?
    private var active = false
    private var desiredActive = false
    private var suspendedForForeground = false
    private var authGeneration: UInt64 = 0
    private var inFlight = false
    private var pendingTrigger = "periodic"
    private var lastCaptureAt: TimeInterval = 0
    private var warmup: DispatchWorkItem?

    private var facingName: String { position == .front ? "front" : "back" }

    func setActive(_ on: Bool, onDenied: (() -> Void)? = nil) {
        authGeneration &+= 1
        let gen = authGeneration
        desiredActive = on
        guard on else { stop(); return }
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            start()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async {
                    guard let self, self.desiredActive, self.authGeneration == gen else { return }
                    if granted { self.start() } else { onDenied?() }
                }
            }
        default:
            onDenied?()
        }
    }

    func captureNow(trigger: String = "speech") {
        queue.async { [weak self] in
            self?.shoot(trigger: trigger)
        }
    }

    /// Releases the camera hardware immediately so an in-app live viewfinder never contends with background sampling.
    func pauseForForegroundCamera(completion: (() -> Void)? = nil) {
        queue.async { [weak self] in
            guard let self else {
                if let completion { DispatchQueue.main.async(execute: completion) }
                return
            }
            self.suspendedForForeground = true
            self.warmup?.cancel()
            self.warmup = nil
            self.timer?.cancel()
            self.timer = nil
            self.session?.stopRunning()
            self.session = nil
            self.output = nil
            self.inFlight = false
            if let completion {
                DispatchQueue.main.async(execute: completion)
            }
        }
    }

    /// Resumes background sampling after the in-app live camera sheet closes.
    func resumeAfterForegroundCamera() {
        queue.async { [weak self] in
            guard let self else { return }
            self.suspendedForForeground = false
            if self.active {
                self.rescheduleTimerLocked()
            }
        }
    }

    func stop() {
        queue.async { [weak self] in
            guard let self else { return }
            self.active = false
            self.warmup?.cancel()
            self.warmup = nil
            self.timer?.cancel()
            self.timer = nil
            self.session?.stopRunning()
            self.session = nil
            self.output = nil
            self.inFlight = false
        }
    }

    private func start() {
        queue.async { [weak self] in
            guard let self, !self.active else { return }
            self.active = true
            if !self.suspendedForForeground {
                self.rescheduleTimerLocked()
            }
        }
    }

    private func rescheduleTimerLocked() {
        timer?.cancel()
        let interval = max(5, Int(periodicIntervalSecs.rounded()))
        let t = DispatchSource.makeTimerSource(queue: self.queue)
        t.schedule(deadline: .now() + .seconds(min(3, interval)), repeating: .seconds(interval))
        t.setEventHandler { [weak self] in self?.shoot(trigger: "periodic") }
        t.resume()
        self.timer = t
    }

    private func prepareSession() -> (AVCaptureSession, AVCapturePhotoOutput)? {
        if let session, let output { return (session, output) }
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position)
                ?? AVCaptureDevice.default(for: .video),
              let input = try? AVCaptureDeviceInput(device: device) else { return nil }
        let session = AVCaptureSession()
        session.beginConfiguration()
        session.sessionPreset = .medium
        let output = AVCapturePhotoOutput()
        guard session.canAddInput(input), session.canAddOutput(output) else {
            session.commitConfiguration()
            return nil
        }
        session.addInput(input)
        session.addOutput(output)
        session.commitConfiguration()
        self.session = session
        self.output = output
        return (session, output)
    }

    private func shoot(trigger: String) {
        let now = ProcessInfo.processInfo.systemUptime
        let minInterval = max(0.5, minCaptureIntervalSecs)
        guard active, !suspendedForForeground, !inFlight, now - lastCaptureAt >= minInterval else { return }
        guard let (session, output) = prepareSession() else { return }
        inFlight = true
        pendingTrigger = trigger
        lastCaptureAt = now
        if !session.isRunning { session.startRunning() }
        let shot = DispatchWorkItem { [weak self] in
            guard let self, self.active, let output = self.output, self.session?.isRunning == true else {
                self?.finishCapture()
                return
            }
            let settings = AVCapturePhotoSettings()
            output.capturePhoto(with: settings, delegate: self)
        }
        warmup?.cancel()
        warmup = shot
        queue.asyncAfter(deadline: .now() + 0.25, execute: shot)
    }

    private func finishCapture() {
        warmup?.cancel()
        warmup = nil
        session?.stopRunning()
        inFlight = false
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        let raw = error == nil ? photo.fileDataRepresentation() : nil
        queue.async { [weak self] in
            guard let self, self.active, self.output === output else { return }
            let trigger = self.pendingTrigger
            let facing = self.facingName
            self.finishCapture()
            guard let raw, let jpeg = Self.resizeJPEG(raw, shortSide: 512, quality: 0.65) else { return }
            let ts = Crypto.now()
            DispatchQueue.main.async {
                guard self.desiredActive else { return }
                self.onFrame?(jpeg, trigger, facing, ts)
            }
        }
    }

    private static func resizeJPEG(_ data: Data, shortSide: CGFloat, quality: CGFloat) -> Data? {
        guard let image = UIImage(data: data) else { return nil }
        if isDarkImage(image) { return nil }
        let w = image.size.width, h = image.size.height
        guard w > 0, h > 0 else { return nil }
        let scale = min(1.0, shortSide / min(w, h))
        let target = CGSize(width: max(1, (w * scale).rounded()), height: max(1, (h * scale).rounded()))
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        let rendered = UIGraphicsImageRenderer(size: target, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: target))
        }
        return rendered.jpegData(compressionQuality: quality)
    }

    /// Measures average 16x16 grayscale luminance and drops dark frames (face-down or covered camera) to avoid black-screen uploads.
    private static func isDarkImage(_ image: UIImage) -> Bool {
        guard let cg = image.cgImage else { return false }
        let side = 16
        var pixels = [UInt8](repeating: 0, count: side * side)
        let colorSpace = CGColorSpaceCreateDeviceGray()
        let drawn = pixels.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) -> Bool in
            guard let ctx = CGContext(
                data: bytes.baseAddress, width: side, height: side, bitsPerComponent: 8,
                bytesPerRow: side, space: colorSpace, bitmapInfo: CGImageAlphaInfo.none.rawValue
            ) else { return false }
            ctx.interpolationQuality = .low
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: CGFloat(side), height: CGFloat(side)))
            return true
        }
        guard drawn else { return false }
        let sum = pixels.reduce(0) { $0 + Int($1) }
        return Double(sum) / Double(pixels.count) < 14.0
    }
}
