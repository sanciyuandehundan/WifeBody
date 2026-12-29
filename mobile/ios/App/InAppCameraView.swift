import AVFoundation
import PhotosUI
import SwiftUI
import UIKit

/// Native AVFoundation camera controller powering the in-app live viewfinder sheet.
final class LiveCameraController: NSObject, ObservableObject, AVCapturePhotoCaptureDelegate {
    enum AuthState: Equatable {
        case checking
        case authorized
        case denied
        case unavailable
    }

    let session = AVCaptureSession()

    @Published private(set) var authState: AuthState = .checking
    @Published private(set) var position: AVCaptureDevice.Position = .back
    @Published private(set) var flashMode: AVCaptureDevice.FlashMode = .off
    @Published private(set) var hasFlash = false
    @Published private(set) var canSwitchCamera = false
    @Published private(set) var isRunning = false
    @Published private(set) var isCapturing = false

    private let sessionQueue = DispatchQueue(label: "wife.inapp.camera", qos: .userInitiated)
    private let photoOutput = AVCapturePhotoOutput()
    private var videoInput: AVCaptureDeviceInput?
    private var configured = false
    private var shouldRun = false
    private var captureCompletion: ((UIImage?) -> Void)?
    private var observers: [NSObjectProtocol] = []

    override init() {
        super.init()
        registerSessionObservers()
    }

    deinit {
        let center = NotificationCenter.default
        for token in observers {
            center.removeObserver(token)
        }
        observers.removeAll()
    }

    private func registerSessionObservers() {
        let center = NotificationCenter.default
        observers.append(
            center.addObserver(
                forName: .AVCaptureSessionDidStartRunning,
                object: session,
                queue: .main
            ) { [weak self] _ in
                self?.isRunning = true
            }
        )
        observers.append(
            center.addObserver(
                forName: .AVCaptureSessionDidStopRunning,
                object: session,
                queue: .main
            ) { [weak self] _ in
                self?.isRunning = false
            }
        )
        observers.append(
            center.addObserver(
                forName: .AVCaptureSessionWasInterrupted,
                object: session,
                queue: .main
            ) { [weak self] _ in
                self?.isRunning = false
            }
        )
        observers.append(
            center.addObserver(
                forName: .AVCaptureSessionInterruptionEnded,
                object: session,
                queue: nil
            ) { [weak self] _ in
                guard let self else { return }
                self.sessionQueue.async { [weak self] in
                    guard let self, self.shouldRun, self.configured else { return }
                    if !self.session.isRunning {
                        self.session.startRunning()
                    }
                    let running = self.session.isRunning
                    DispatchQueue.main.async { self.isRunning = running }
                }
            }
        )
    }

    func start() {
        sessionQueue.async { [weak self] in
            self?.shouldRun = true
        }
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            authState = .authorized
            configureAndRun()
        case .notDetermined:
            authState = .checking
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                guard let self else { return }
                if granted {
                    DispatchQueue.main.async { self.authState = .authorized }
                    self.sessionQueue.async { [weak self] in
                        guard let self, self.shouldRun else { return }
                        self.configureAndRunLocked()
                    }
                } else {
                    DispatchQueue.main.async { self.authState = .denied }
                }
            }
        case .denied, .restricted:
            authState = .denied
        @unknown default:
            authState = .denied
        }
    }

    func stop(completion: (() -> Void)? = nil) {
        sessionQueue.async { [weak self] in
            guard let self else {
                if let completion { DispatchQueue.main.async(execute: completion) }
                return
            }
            self.shouldRun = false
            let pending = self.captureCompletion
            self.captureCompletion = nil
            if self.session.isRunning {
                self.session.stopRunning()
            }
            DispatchQueue.main.async {
                self.isRunning = false
                self.isCapturing = false
                pending?(nil)
                completion?()
            }
        }
    }

    func pausePreview() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.shouldRun = false
            if self.session.isRunning {
                self.session.stopRunning()
            }
            DispatchQueue.main.async { self.isRunning = false }
        }
    }

    func resumePreview() {
        guard authState == .authorized else { return }
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.shouldRun = true
            if self.configured {
                if !self.session.isRunning {
                    self.session.startRunning()
                }
                let running = self.session.isRunning
                DispatchQueue.main.async { self.isRunning = running }
            } else {
                self.configureAndRunLocked()
            }
        }
    }

    func flipCamera() {
        guard canSwitchCamera, !isCapturing else { return }
        sessionQueue.async { [weak self] in
            guard let self, self.configured else { return }
            let currentPos = self.videoInput?.device.position ?? .back
            let nextPosition: AVCaptureDevice.Position = (currentPos == .back) ? .front : .back
            guard let nextDevice = Self.cameraDevice(for: nextPosition),
                  let nextInput = try? AVCaptureDeviceInput(device: nextDevice) else { return }
            self.session.beginConfiguration()
            if let old = self.videoInput {
                self.session.removeInput(old)
            }
            if self.session.canAddInput(nextInput) {
                self.session.addInput(nextInput)
                self.videoInput = nextInput
            } else if let old = self.videoInput, self.session.canAddInput(old) {
                self.session.addInput(old)
            }
            self.session.commitConfiguration()
            let activeDevice = self.videoInput?.device
            let supportsFlash = activeDevice?.hasFlash ?? false
            let activePos = activeDevice?.position ?? currentPos
            DispatchQueue.main.async {
                self.position = activePos
                self.hasFlash = supportsFlash
                if !supportsFlash { self.flashMode = .off }
            }
        }
    }

    func cycleFlash() {
        guard hasFlash else { return }
        switch flashMode {
        case .off: flashMode = .auto
        case .auto: flashMode = .on
        case .on: flashMode = .off
        @unknown default: flashMode = .off
        }
    }

    func focus(at devicePoint: CGPoint) {
        sessionQueue.async { [weak self] in
            guard let device = self?.videoInput?.device else { return }
            do {
                try device.lockForConfiguration()
                if device.isFocusPointOfInterestSupported {
                    device.focusPointOfInterest = devicePoint
                    if device.isFocusModeSupported(.continuousAutoFocus) {
                        device.focusMode = .continuousAutoFocus
                    } else if device.isFocusModeSupported(.autoFocus) {
                        device.focusMode = .autoFocus
                    }
                }
                if device.isExposurePointOfInterestSupported {
                    device.exposurePointOfInterest = devicePoint
                    if device.isExposureModeSupported(.continuousAutoExposure) {
                        device.exposureMode = .continuousAutoExposure
                    }
                }
                device.isSubjectAreaChangeMonitoringEnabled = true
                device.unlockForConfiguration()
            } catch {
                // Ignore transient focus lock errors.
            }
        }
    }

    func capturePhoto(completion: @escaping (UIImage?) -> Void) {
        guard !isCapturing else { return }
        isCapturing = true
        let desiredFlash = flashMode
        sessionQueue.async { [weak self] in
            guard let self, self.configured, self.session.isRunning else {
                DispatchQueue.main.async {
                    self?.isCapturing = false
                    completion(nil)
                }
                return
            }
            self.captureCompletion = completion
            let settings = AVCapturePhotoSettings()
            if self.photoOutput.supportedFlashModes.contains(desiredFlash) {
                settings.flashMode = desiredFlash
            }
            let isFront = (self.videoInput?.device.position == .front)
            if let connection = self.photoOutput.connection(with: .video) {
                if #available(iOS 17.0, *) {
                    if connection.isVideoRotationAngleSupported(90) {
                        connection.videoRotationAngle = 90
                    }
                } else {
                    if connection.isVideoOrientationSupported {
                        connection.videoOrientation = .portrait
                    }
                }
                if connection.isVideoMirroringSupported {
                    connection.automaticallyAdjustsVideoMirroring = false
                    connection.isVideoMirrored = isFront
                }
            }
            self.photoOutput.capturePhoto(with: settings, delegate: self)
        }
    }

    func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
        let image: UIImage?
        if error == nil, let data = photo.fileDataRepresentation() {
            image = UIImage(data: data)
        } else {
            image = nil
        }
        sessionQueue.async { [weak self] in
            guard let self else { return }
            let done = self.captureCompletion
            self.captureCompletion = nil
            DispatchQueue.main.async {
                self.isCapturing = false
                done?(image)
            }
        }
    }

    func photoOutput(
        _ output: AVCapturePhotoOutput,
        didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings,
        error: Error?
    ) {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            let unconsumed = self.captureCompletion
            self.captureCompletion = nil
            DispatchQueue.main.async {
                self.isCapturing = false
                unconsumed?(nil)
            }
        }
    }

    private func configureAndRun() {
        sessionQueue.async { [weak self] in
            self?.configureAndRunLocked()
        }
    }

    private func configureAndRunLocked() {
        if !configured {
            let backDevice = Self.cameraDevice(for: .back)
            let frontDevice = Self.cameraDevice(for: .front)
            guard let initialDevice = backDevice ?? frontDevice ?? AVCaptureDevice.default(for: .video),
                  let input = try? AVCaptureDeviceInput(device: initialDevice) else {
                DispatchQueue.main.async { self.authState = .unavailable }
                return
            }
            session.beginConfiguration()
            session.sessionPreset = .photo
            guard session.canAddInput(input), session.canAddOutput(photoOutput) else {
                session.commitConfiguration()
                DispatchQueue.main.async { self.authState = .unavailable }
                return
            }
            session.addInput(input)
            session.addOutput(photoOutput)
            videoInput = input
            session.commitConfiguration()
            configured = true

            let initialPos = initialDevice.position
            let supportsFlash = initialDevice.hasFlash
            let canSwitch = (backDevice != nil && frontDevice != nil)
            DispatchQueue.main.async {
                self.position = initialPos
                self.hasFlash = supportsFlash
                self.canSwitchCamera = canSwitch
            }
        }
        if shouldRun && !session.isRunning {
            session.startRunning()
        }
        let running = session.isRunning
        DispatchQueue.main.async {
            self.isRunning = running
        }
    }

    private static func cameraDevice(for position: AVCaptureDevice.Position) -> AVCaptureDevice? {
        AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position)
    }
}

/// Zero-lag UIView wrapper backed directly by `AVCaptureVideoPreviewLayer` for fluid sheet resizing and tap-to-focus.
private struct LiveCameraPreviewView: UIViewRepresentable {
    let session: AVCaptureSession
    let onFocusTap: (CGPoint, CGPoint) -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(onFocusTap: onFocusTap)
    }

    func makeUIView(context: Context) -> PreviewHostView {
        let view = PreviewHostView()
        view.backgroundColor = .black
        view.previewLayer.videoGravity = .resizeAspectFill
        view.previewLayer.session = session
        let tap = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handleTap(_:)))
        view.addGestureRecognizer(tap)
        context.coordinator.hostView = view
        return view
    }

    func updateUIView(_ uiView: PreviewHostView, context: Context) {
        if uiView.previewLayer.session !== session {
            uiView.previewLayer.session = session
        }
        if let connection = uiView.previewLayer.connection {
            if #available(iOS 17.0, *) {
                if connection.isVideoRotationAngleSupported(90) {
                    connection.videoRotationAngle = 90
                }
            } else {
                if connection.isVideoOrientationSupported {
                    connection.videoOrientation = .portrait
                }
            }
        }
    }

    final class PreviewHostView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    final class Coordinator: NSObject {
        weak var hostView: PreviewHostView?
        let onFocusTap: (CGPoint, CGPoint) -> Void

        init(onFocusTap: @escaping (CGPoint, CGPoint) -> Void) {
            self.onFocusTap = onFocusTap
        }

        @objc func handleTap(_ gesture: UITapGestureRecognizer) {
            guard let hostView else { return }
            let viewPoint = gesture.location(in: hostView)
            let devicePoint = hostView.previewLayer.captureDevicePointConverted(fromLayerPoint: viewPoint)
            onFocusTap(viewPoint, devicePoint)
        }
    }
}

/// Cohesive Liquid-Glass in-app camera sheet with live viewfinder, tap-to-focus, album picker, and 1-tap send.
struct InAppCameraSheet: View {
    @EnvironmentObject var wife: Wife
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency

    let onSend: (UIImage) -> Void
    let onDismiss: () -> Void

    @StateObject private var camera = LiveCameraController()
    @State private var sheetActive = false
    @State private var previewImage: UIImage?
    @State private var pickedItem: PhotosPickerItem?
    @State private var shutterPressed = false
    @State private var shutterFlashOpacity: Double = 0
    @State private var focusPoint: CGPoint?
    @State private var focusHideWork: DispatchWorkItem?

    var body: some View {
        VStack(spacing: 0) {
            viewfinderStage
                .padding(.horizontal, 12)
                .padding(.top, 12)

            bottomControlDock
                .padding(.horizontal, 26)
                .padding(.top, 16)
                .padding(.bottom, 22)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(sheetBackground)
        .onAppear {
            sheetActive = true
            wife.pauseBackgroundCamera {
                guard sheetActive else { return }
                camera.start()
            }
        }
        .onDisappear {
            sheetActive = false
            focusHideWork?.cancel()
            focusHideWork = nil
            camera.stop {
                wife.resumeBackgroundCamera()
            }
        }
        .onChange(of: scenePhase) { phase in
            guard phase == .active && sheetActive else { return }
            if camera.authState == .denied {
                camera.start()
            } else if camera.authState == .authorized && previewImage == nil && !camera.isRunning {
                camera.resumePreview()
            }
        }
        .onChange(of: pickedItem) { item in
            guard let item else { return }
            Task {
                if let data = try? await item.loadTransferable(type: Data.self),
                   let image = UIImage(data: data) {
                    await MainActor.run {
                        camera.pausePreview()
                        withAnimation(reduceMotion ? nil : .easeOut(duration: 0.18)) {
                            previewImage = image
                        }
                    }
                }
                await MainActor.run {
                    if pickedItem == item { pickedItem = nil }
                }
            }
        }
    }

    @ViewBuilder
    private var sheetBackground: some View {
        ZStack {
            if !reduceTransparency {
                Rectangle().fill(.ultraThinMaterial)
            }
            T.sheetBackdrop
        }
        .ignoresSafeArea()
    }

    private var viewfinderStage: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 26, style: .continuous)
                .fill(Color.black.opacity(0.92))

            if let previewImage {
                Image(uiImage: previewImage)
                    .resizable()
                    .scaledToFill()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .clipped()
                    .transition(.opacity)
            } else {
                liveViewfinderContent
            }

            if shutterFlashOpacity > 0 {
                Color.white
                    .opacity(shutterFlashOpacity)
                    .allowsHitTesting(false)
            }

            if let point = focusPoint, previewImage == nil {
                Circle()
                    .strokeBorder(T.accentPeach.opacity(0.92), lineWidth: 1.5)
                    .frame(width: 64, height: 64)
                    .position(point)
                    .allowsHitTesting(false)
                    .transition(.scale(scale: 1.25).combined(with: .opacity))
            }

            VStack {
                topOverlayBar
                Spacer()
            }
            .padding(12)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .clipShape(RoundedRectangle(cornerRadius: 26, style: .continuous))
    }

    @ViewBuilder
    private var liveViewfinderContent: some View {
        switch camera.authState {
        case .authorized:
            LiveCameraPreviewView(session: camera.session) { viewPoint, devicePoint in
                camera.focus(at: devicePoint)
                showFocusReticle(at: viewPoint)
            }
        case .checking:
            ProgressView()
                .tint(T.accentPeach)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        case .denied:
            cameraFallbackState(
                icon: "camera.fill",
                message: L("camera.permission_denied"),
                showSettingsButton: true
            )
        case .unavailable:
            cameraFallbackState(
                icon: "photo.on.rectangle.angled",
                message: L("camera.unavailable"),
                showSettingsButton: false
            )
        }
    }

    private func cameraFallbackState(icon: String, message: String, showSettingsButton: Bool) -> some View {
        ZStack {
            RadialGradient(
                colors: [T.accentPeach.opacity(0.18), T.seaBase.opacity(0.94)],
                center: .init(x: 0.48, y: 0.36),
                startRadius: 12,
                endRadius: 260
            )
            VStack(spacing: 14) {
                Image(systemName: icon)
                    .font(.system(size: 32, weight: .light))
                    .foregroundStyle(T.textSecondary)
                Text(message)
                    .font(.system(size: 14))
                    .foregroundStyle(T.textSecondary)
                    .multilineTextAlignment(.center)
                    .lineSpacing(4)
                    .padding(.horizontal, 28)
                if showSettingsButton {
                    Button {
                        if let url = URL(string: UIApplication.openSettingsURLString) {
                            UIApplication.shared.open(url)
                        }
                    } label: {
                        Text(L("camera.open_settings"))
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(T.onAccent)
                            .padding(.horizontal, 18)
                            .frame(height: 38)
                            .background(T.accentGradient(colorScheme), in: Capsule())
                    }
                    .buttonStyle(.plain)
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var topOverlayBar: some View {
        HStack {
            Button {
                onDismiss()
            } label: {
                overlayIconCircle(systemName: "xmark", size: 15, weight: .semibold)
            }
            .buttonStyle(.plain)
            .accessibilityLabel(L("common.cancel"))

            Spacer()

            if previewImage == nil && camera.authState == .authorized && camera.hasFlash {
                Button {
                    wife.playHaptic(.light)
                    camera.cycleFlash()
                } label: {
                    overlayIconCircle(
                        systemName: flashIconName,
                        size: 15,
                        weight: .medium,
                        active: camera.flashMode != .off
                    )
                }
                .buttonStyle(.plain)
                .accessibilityLabel(L("camera.flash"))
            }
        }
    }

    private var flashIconName: String {
        switch camera.flashMode {
        case .off: return "bolt.slash"
        case .auto: return "bolt.badge.a"
        case .on: return "bolt.fill"
        @unknown default: return "bolt.slash"
        }
    }

    private func overlayIconCircle(
        systemName: String,
        size: CGFloat,
        weight: Font.Weight,
        active: Bool = false
    ) -> some View {
        Image(systemName: systemName)
            .font(.system(size: size, weight: weight))
            .foregroundStyle(active ? T.accentApricot : Color.white.opacity(0.94))
            .frame(width: 40, height: 40)
            .background(T.cameraOverlay, in: Circle())
            .contentShape(Circle())
    }

    private var bottomControlDock: some View {
        HStack {
            if previewImage != nil {
                Button {
                    wife.playHaptic(.light)
                    withAnimation(reduceMotion ? nil : .easeOut(duration: 0.16)) {
                        previewImage = nil
                    }
                    camera.resumePreview()
                } label: {
                    dockGlassIcon(systemName: "arrow.counterclockwise")
                }
                .buttonStyle(.plain)
                .accessibilityLabel(L("camera.retake"))

                Spacer()

                Button {
                    guard let image = previewImage else { return }
                    wife.playHaptic(.medium)
                    onSend(image)
                } label: {
                    Image(systemName: "arrow.up")
                        .font(.system(size: 22, weight: .bold))
                        .foregroundStyle(T.onAccent)
                        .frame(width: 66, height: 66)
                        .background(T.accentGradient(colorScheme), in: Circle())
                        .shadow(color: T.accent.opacity(0.36), radius: 14, y: 5)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(L("chat.send"))

                Spacer()

                albumPickerButton
            } else {
                albumPickerButton

                Spacer()

                shutterButton

                Spacer()

                if camera.authState == .authorized && camera.canSwitchCamera {
                    Button {
                        wife.playHaptic(.light)
                        camera.flipCamera()
                    } label: {
                        dockGlassIcon(systemName: "arrow.triangle.2.circlepath")
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(L("camera.flip"))
                } else {
                    Color.clear.frame(width: 48, height: 48)
                }
            }
        }
    }

    private var albumPickerButton: some View {
        PhotosPicker(selection: $pickedItem, matching: .images) {
            dockGlassIcon(systemName: "photo.on.rectangle")
        }
        .buttonStyle(.plain)
        .accessibilityLabel(L("camera.pick_album"))
    }

    private func dockGlassIcon(systemName: String) -> some View {
        Image(systemName: systemName)
            .font(.system(size: 19, weight: .medium))
            .foregroundStyle(T.textPrimary)
            .frame(width: 48, height: 48)
            .liquidGlass(Circle(), strong: false, opaque: reduceTransparency)
            .contentShape(Circle())
    }

    private var shutterButton: some View {
        let canCapture = camera.authState == .authorized && camera.isRunning && !camera.isCapturing
        return Button {
            guard canCapture else { return }
            triggerShutter()
        } label: {
            ZStack {
                Circle()
                    .strokeBorder(T.textPrimary.opacity(canCapture ? 0.34 : 0.14), lineWidth: 2.5)
                    .frame(width: 72, height: 72)
                Circle()
                    .fill(T.accentGradient(colorScheme))
                    .frame(width: 58, height: 58)
                    .opacity(canCapture ? 1.0 : 0.42)
                    .scaleEffect(shutterPressed ? 0.88 : 1.0)
                    .shadow(color: canCapture ? T.accent.opacity(0.32) : .clear, radius: 12, y: 4)
            }
            .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .disabled(!canCapture)
        .accessibilityLabel(L("camera.shutter"))
    }

    private func triggerShutter() {
        wife.playHaptic(.medium)
        if !reduceMotion {
            withAnimation(.easeOut(duration: 0.08)) {
                shutterPressed = true
                shutterFlashOpacity = 0.52
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.11) {
                withAnimation(.easeOut(duration: 0.16)) {
                    shutterPressed = false
                    shutterFlashOpacity = 0
                }
            }
        }
        camera.capturePhoto { image in
            guard sheetActive, previewImage == nil, let image else { return }
            camera.pausePreview()
            withAnimation(reduceMotion ? nil : .easeOut(duration: 0.16)) {
                previewImage = image
            }
        }
    }

    private func showFocusReticle(at point: CGPoint) {
        focusHideWork?.cancel()
        withAnimation(reduceMotion ? nil : .easeOut(duration: 0.14)) {
            focusPoint = point
        }
        let work = DispatchWorkItem {
            withAnimation(reduceMotion ? nil : .easeOut(duration: 0.25)) {
                focusPoint = nil
            }
        }
        focusHideWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.72, execute: work)
    }
}
