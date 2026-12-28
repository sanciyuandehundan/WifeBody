import AVFoundation
import SwiftUI
import UIKit

/// Scans one-time pairing codes and encrypted paired-PC address codes (native AVFoundation, avoiding silent VisionKit failures).
struct Scanner: UIViewControllerRepresentable {
    let found: (String) -> Void
    let cancel: () -> Void

    func makeUIViewController(context: Context) -> ScannerViewController {
        ScannerViewController(found: found, cancel: cancel)
    }

    func updateUIViewController(_ uiViewController: ScannerViewController, context: Context) {}
}

final class ScannerViewController: UIViewController, AVCaptureMetadataOutputObjectsDelegate {
    private let found: (String) -> Void
    private let cancel: () -> Void
    private let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "wife.scanner.session")
    private var previewLayer: AVCaptureVideoPreviewLayer?
    private let statusLabel = UILabel()
    private var configured = false
    private var shouldRun = false
    private var done = false

    init(found: @escaping (String) -> Void, cancel: @escaping () -> Void) {
        self.found = found
        self.cancel = cancel
        super.init(nibName: nil, bundle: nil)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .black

        let preview = AVCaptureVideoPreviewLayer(session: session)
        preview.videoGravity = .resizeAspectFill
        preview.frame = view.bounds
        view.layer.addSublayer(preview)
        previewLayer = preview

        var cfg = UIButton.Configuration.filled()
        cfg.title = L("common.cancel")
        cfg.cornerStyle = .capsule
        cfg.baseBackgroundColor = UIColor.black.withAlphaComponent(0.55)
        cfg.baseForegroundColor = .white
        cfg.contentInsets = NSDirectionalEdgeInsets(top: 8, leading: 16, bottom: 8, trailing: 16)
        let cancelButton = UIButton(configuration: cfg)
        cancelButton.addTarget(self, action: #selector(cancelTapped), for: .touchUpInside)
        cancelButton.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(cancelButton)

        let capsule = UIView()
        capsule.backgroundColor = UIColor.black.withAlphaComponent(0.65)
        capsule.layer.cornerRadius = 18
        capsule.clipsToBounds = true
        capsule.translatesAutoresizingMaskIntoConstraints = false

        statusLabel.text = L("scanner.hint")
        statusLabel.textColor = .white
        statusLabel.font = .systemFont(ofSize: 14, weight: .medium)
        statusLabel.numberOfLines = 0
        statusLabel.textAlignment = .center
        statusLabel.translatesAutoresizingMaskIntoConstraints = false
        capsule.addSubview(statusLabel)
        view.addSubview(capsule)

        NSLayoutConstraint.activate([
            cancelButton.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor, constant: 16),
            cancelButton.trailingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.trailingAnchor, constant: -16),

            capsule.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            capsule.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor, constant: -32),
            capsule.leadingAnchor.constraint(greaterThanOrEqualTo: view.leadingAnchor, constant: 24),
            capsule.trailingAnchor.constraint(lessThanOrEqualTo: view.trailingAnchor, constant: -24),

            statusLabel.topAnchor.constraint(equalTo: capsule.topAnchor, constant: 10),
            statusLabel.bottomAnchor.constraint(equalTo: capsule.bottomAnchor, constant: -10),
            statusLabel.leadingAnchor.constraint(equalTo: capsule.leadingAnchor, constant: 16),
            statusLabel.trailingAnchor.constraint(equalTo: capsule.trailingAnchor, constant: -16),
        ])

        checkCameraPermission()
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        previewLayer?.frame = view.bounds
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.shouldRun = true
            if self.configured && !self.session.isRunning {
                self.session.startRunning()
            }
        }
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        stopRunning()
    }

    @objc private func cancelTapped() {
        stopRunning()
        cancel()
    }

    private func setStatus(_ text: String) {
        statusLabel.text = text
    }

    private func checkCameraPermission() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            configureSession()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async {
                    guard let self else { return }
                    if granted {
                        self.configureSession()
                    } else {
                        self.setStatus(L("scanner.camera_denied"))
                    }
                }
            }
        case .denied, .restricted:
            setStatus(L("scanner.camera_denied"))
        @unknown default:
            setStatus(L("scanner.camera_denied"))
        }
    }

    private func configureSession() {
        sessionQueue.async { [weak self] in
            guard let self, !self.configured else { return }
            guard let device = AVCaptureDevice.default(for: .video),
                  let input = try? AVCaptureDeviceInput(device: device) else {
                DispatchQueue.main.async { self.setStatus(L("scanner.no_camera")) }
                return
            }
            self.session.beginConfiguration()
            let output = AVCaptureMetadataOutput()
            guard self.session.canAddInput(input), self.session.canAddOutput(output) else {
                self.session.commitConfiguration()
                DispatchQueue.main.async { self.setStatus(L("scanner.init_failed")) }
                return
            }
            self.session.addInput(input)
            self.session.addOutput(output)
            output.setMetadataObjectsDelegate(self, queue: .main)
            if output.availableMetadataObjectTypes.contains(.qr) {
                output.metadataObjectTypes = [.qr]
            }
            self.session.commitConfiguration()
            self.configured = true
            if self.shouldRun && !self.session.isRunning {
                self.session.startRunning()
            }
        }
    }

    private func stopRunning() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.shouldRun = false
            if self.session.isRunning {
                self.session.stopRunning()
            }
        }
    }

    func metadataOutput(
        _ output: AVCaptureMetadataOutput,
        didOutput metadataObjects: [AVMetadataObject],
        from connection: AVCaptureConnection
    ) {
        guard !done else { return }
        for object in metadataObjects {
            guard let code = object as? AVMetadataMachineReadableCodeObject,
                  let raw = code.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !raw.isEmpty else { continue }
            if raw.hasPrefix("wife://pair?") || raw.hasPrefix("wife://here?") {
                done = true
                UIImpactFeedbackGenerator(style: .light).impactOccurred()
                stopRunning()
                found(raw)
                return
            } else {
                setStatus(L("scanner.not_wife_qr"))
            }
        }
    }
}
