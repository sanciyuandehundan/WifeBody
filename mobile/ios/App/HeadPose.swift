import AVFoundation
import CoreMotion
import simd
import WifeLink

final class HeadPose {
    static let shared = HeadPose()

    enum Profile: String, CaseIterable {
        case desk = "desk"
        case bed = "bed"

        var displayName: String {
            switch self {
            case .desk: return L("posture.desk")
            case .bed: return L("posture.bed")
            }
        }
    }
    enum FollowMode: String { case chase, stay }

    var onMotionSample: ((CMDeviceMotion) -> Void)?
    var onMovingAwayChanged: ((Bool, Float) -> Void)?
    var onHeadPoseUpdate: ((_ yawDeg: Float, _ pitchDeg: Float, _ rollDeg: Float, _ tsMs: Int64) -> Void)?
    var spatialTrackingEnabled: Bool = true
    /// Pluggable Route 2 (ARKit 6DoF room world anchor) provider; nil keeps Route 1 (headphone motion gyro + iPhone compass) running with zero camera overhead.
    var route2Provider: SpatialWorldAnchorProvider?

    private var lastPoseEmitAt: TimeInterval = 0

    private let motion = CMHeadphoneMotionManager()
    private let phoneMotion = CMMotionManager()
    private let identity = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    private var reading: simd_quatf?
    private var stamp: TimeInterval = -1
    private var received: TimeInterval = -100
    private var compassStopAt: TimeInterval = 0
    private var phoneYaw: Float?
    private var phoneYawAt: TimeInterval = -100
    private var audioActive = false
    private var gestureMonitoring = false
    private var gestureTimer: DispatchSourceTimer?
    private(set) var orientation = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    private(set) var listenerPosition = SIMD3<Float>.zero
    private(set) var tracking = false
    private(set) var compassReady = false
    private(set) var followMode: FollowMode = .chase
    private(set) var isWalkingAway = false
    private(set) var estimatedWalkDistanceM: Float = 0
    private var gaitArmed = true
    private var lastStepPeakAt: TimeInterval = -100
    private var cadenceStepStreak = 0
    private var activityWalking = false
    private var walkStartedAt: TimeInterval = -100
    private var anchorLagOffset = SIMD3<Float>.zero
    private var springVelocity = SIMD3<Float>.zero
    private var lastPhysicsAt: TimeInterval = -100
    var profile: Profile = .desk { didSet { load() } }
    private var anchor = WorldAnchor()
    private var gestureBaselineYaw: Float?

    var activeRoute: Int { route2Provider?.isTracking6DoF == true ? 2 : 1 }
    var hasRoomAnchor: Bool { anchor.roomWorldYaw != nil || route2Provider?.hasPersistedRoomAnchor == true }
    var isAudioActive: Bool { audioActive }
    var isWalking: Bool { isWalkingAway || activityWalking }
    /// Horizontal yaw relative to the forward anchor in degrees: looking right (+x) is positive ("right"), looking left (-x) is negative ("left").
    var currentRelativeYawDegrees: Float? {
        let now = ProcessInfo.processInfo.systemUptime
        guard motion.isDeviceMotionAvailable, now - received < 0.40, let reading else {
            return nil
        }
        if let provider = route2Provider, provider.isTracking6DoF {
            return Self.relativeYawDegrees(from: orientation)
        }
        if anchor.hasHeadOffset {
            return Self.relativeYawDegrees(from: anchor.orientation(head: reading))
        }
        if let base = gestureBaselineYaw {
            let relRad = WorldAnchor.wrapAngle(-(WorldAnchor.horizontalYaw(reading) - base))
            return relRad * 180.0 / .pi
        }
        return nil
    }

    /// Convert a room-frame quaternion to horizontal yaw in degrees relative to forward (-Z; right +x positive, left -x negative).
    static func relativeYawDegrees(from oriented: simd_quatf) -> Float {
        let yawRad = WorldAnchor.wrapAngle(-WorldAnchor.horizontalYaw(oriented))
        return yawRad * 180.0 / .pi
    }

    init() { load() }

    private var compassKey: String { "relayRoomWorldYaw-" + profile.rawValue }

    private func load() {
        let saved = UserDefaults.standard.object(forKey: compassKey) as? NSNumber
        anchor = WorldAnchor(roomWorldYaw: saved?.floatValue)
        listenerPosition = .zero
        resetGaitAndLag()
        if saved != nil { requestCompassWindow(seconds: 4) }
    }

    private func resetGaitAndLag() {
        followMode = .chase
        isWalkingAway = false
        estimatedWalkDistanceM = 0
        gaitArmed = true
        lastStepPeakAt = -100
        cadenceStepStreak = 0
        activityWalking = false
        walkStartedAt = -100
        anchorLagOffset = .zero
        springVelocity = .zero
        lastPhysicsAt = -100
    }

    func setFollowMode(_ mode: String) {
        switch mode.lowercased() {
        case "stay":
            followMode = .stay
        case "chase":
            followMode = .chase
            isWalkingAway = false
        default:
            break
        }
    }

    /// Fuse pedometer/activity state (complementary to the headphone 1.5-2.2 Hz gait detector).
    func updateActivityState(isWalking: Bool, stepDelta: Int = 0) {
        let now = ProcessInfo.processInfo.systemUptime
        activityWalking = isWalking
        if stepDelta > 0 {
            estimatedWalkDistanceM = min(8.0, max(estimatedWalkDistanceM, Float(stepDelta) * 0.68))
        }
        if isWalking && !isWalkingAway {
            isWalkingAway = true
            walkStartedAt = now
            if estimatedWalkDistanceM < 1.2 { estimatedWalkDistanceM = 1.4 }
            onMovingAwayChanged?(true, estimatedWalkDistanceM)
        } else if !isWalking && isWalkingAway && now - lastStepPeakAt > 1.6 {
            isWalkingAway = false
            cadenceStepStreak = 0
            onMovingAwayChanged?(false, estimatedWalkDistanceM)
        }
    }

    /// Lightweight 1.5-2.2 Hz (0.45-0.67 s stride) gait detection reusing CMHeadphoneMotionManager userAcceleration (works even with phone on desk).
    private func processHeadphoneGait(_ sample: CMDeviceMotion, now: TimeInterval) {
        let gx = sample.gravity.x, gy = sample.gravity.y, gz = sample.gravity.z
        let gNorm = sqrt(gx * gx + gy * gy + gz * gz)
        let ax = sample.userAcceleration.x, ay = sample.userAcceleration.y, az = sample.userAcceleration.z
        let vertAcc: Double
        if gNorm > 0.2 {
            vertAcc = -(ax * gx + ay * gy + az * gz) / gNorm
        } else {
            vertAcc = sqrt(ax * ax + ay * ay + az * az)
        }

        if gaitArmed && vertAcc > 0.075 {
            gaitArmed = false
            let dt = now - lastStepPeakAt
            lastStepPeakAt = now
            if (0.45...0.67).contains(dt) {
                cadenceStepStreak += 1
                let threshold = activityWalking ? 1 : 2
                if cadenceStepStreak >= threshold {
                    if !isWalkingAway {
                        isWalkingAway = true
                        walkStartedAt = now
                        estimatedWalkDistanceM = max(estimatedWalkDistanceM, 1.35)
                    } else {
                        estimatedWalkDistanceM = min(8.0, estimatedWalkDistanceM + 0.68)
                    }
                    onMovingAwayChanged?(true, estimatedWalkDistanceM)
                }
            } else if dt > 0.67 {
                cadenceStepStreak = 1
            }
        } else if !gaitArmed && vertAcc < 0.02 {
            gaitArmed = true
        }

        if isWalkingAway && !activityWalking && now - lastStepPeakAt > 1.6 {
            isWalkingAway = false
            cadenceStepStreak = 0
            onMovingAwayChanged?(false, estimatedWalkDistanceM)
        }
    }

    func requestCompassWindow(seconds: TimeInterval = 4) {
        let now = ProcessInfo.processInfo.systemUptime
        compassStopAt = max(compassStopAt, now + seconds)
        startPhoneCompassIfNeeded()
    }

    private func startPhoneCompassIfNeeded() {
        guard phoneMotion.isDeviceMotionAvailable else { return }
        let frames = CMMotionManager.availableAttitudeReferenceFrames()
        guard frames.contains(.xMagneticNorthZVertical) else { return }
        if !phoneMotion.isDeviceMotionActive {
            phoneMotion.deviceMotionUpdateInterval = 1.0 / 20.0
            phoneMotion.startDeviceMotionUpdates(using: .xMagneticNorthZVertical)
        }
    }

    private func stopPhoneCompass() {
        if phoneMotion.isDeviceMotionActive { phoneMotion.stopDeviceMotionUpdates() }
        compassStopAt = 0
    }

    private func samplePhoneCompass(now: TimeInterval) {
        guard phoneMotion.isDeviceMotionActive else {
            compassReady = now - phoneYawAt < 3
            return
        }
        if let sample = phoneMotion.deviceMotion, sample.magneticField.accuracy != .uncalibrated {
            let q = sample.attitude.quaternion
            let quat = simd_quatf(ix: Float(q.x), iy: Float(q.y), iz: Float(q.z), r: Float(q.w))
            if let yaw = WorldAnchor.phoneWorldYaw(quaternion: quat, gravityZ: Float(sample.gravity.z)) {
                phoneYaw = yaw
                phoneYawAt = now
            }
        }
        compassReady = now - phoneYawAt < 3
        if now >= compassStopAt {
            stopPhoneCompass()
        }
    }

    private func freshPhoneYaw(now: TimeInterval) -> Float? {
        now - phoneYawAt < 3 ? phoneYaw : nil
    }

    /// Anchor current orientation and position as the room forward origin (captures Route 2 6DoF origin when mounted and tracking, keeping Route 1 compass fallback).
    func calibrate() -> Bool {
        let route2Captured = route2Provider?.isTracking6DoF == true ? (route2Provider?.captureRoomOrigin() ?? false) : false
        guard tracking, let reading else { return route2Captured }
        let now = ProcessInfo.processInfo.systemUptime
        requestCompassWindow(seconds: 3)
        samplePhoneCompass(now: now)
        let worldYaw = freshPhoneYaw(now: now)
        resetGaitAndLag()
        anchor.anchorRoom(headYaw: WorldAnchor.horizontalYaw(reading), phoneWorldYaw: worldYaw)
        if let saved = anchor.roomWorldYaw {
            UserDefaults.standard.set(saved, forKey: compassKey)
        }
        return true
    }

    /// Re-align headphones or device back to the anchored room (tries Route 2 relocation first, otherwise Route 1 phone compass alignment).
    func alignToRoom() -> Bool {
        if let provider = route2Provider, provider.isTracking6DoF, provider.relocateToRoomOrigin() {
            return true
        }
        guard tracking, let reading else { return false }
        let now = ProcessInfo.processInfo.systemUptime
        requestCompassWindow(seconds: 3)
        samplePhoneCompass(now: now)
        guard let worldYaw = freshPhoneYaw(now: now) else { return false }
        return anchor.alignToRoom(headYaw: WorldAnchor.horizontalYaw(reading), phoneWorldYaw: worldYaw)
    }

    func setGestureMonitoring(_ on: Bool) {
        guard on != gestureMonitoring else { return }
        gestureMonitoring = on
        if on {
            if !audioActive { startGestureTimer() }
        } else {
            stopGestureTimer()
            gestureBaselineYaw = nil
            if !audioActive {
                motion.stopDeviceMotionUpdates()
                stamp = -1
                reading = nil
                received = -100
                anchor.resetHeadOffset()
            }
        }
    }

    private func ensureHeadphoneMotionStarted() -> Bool {
        let permission = CMHeadphoneMotionManager.authorizationStatus()
        guard permission != .denied && permission != .restricted, motion.isDeviceMotionAvailable else { return false }
        if !motion.isDeviceMotionActive {
            motion.startDeviceMotionUpdates()
        }
        return true
    }

    private func startGestureTimer() {
        guard gestureTimer == nil else { return }
        let timer = DispatchSource.makeTimerSource(queue: .main)
        // 40 Hz sampling so fast nods and head shakes are not missed by 10 Hz polling.
        timer.schedule(deadline: .now(), repeating: .milliseconds(25), leeway: .milliseconds(5))
        timer.setEventHandler { [weak self] in self?.pollForGestures() }
        timer.resume()
        gestureTimer = timer
    }

    private func stopGestureTimer() {
        gestureTimer?.cancel()
        gestureTimer = nil
    }

    private func pollForGestures() {
        guard gestureMonitoring, !audioActive else { return }
        guard ensureHeadphoneMotionStarted() else { return }
        if let sample = motion.deviceMotion, sample.timestamp != stamp {
            if sample.timestamp - stamp > 0.4 {
                gestureBaselineYaw = nil
                anchor.resetHeadOffset()
            }
            stamp = sample.timestamp
            let now = ProcessInfo.processInfo.systemUptime
            received = now
            let q = sample.attitude.quaternion
            let audioQuat = WorldAnchor.audioQuaternion(x: Float(q.x), y: Float(q.y), z: Float(q.z), w: Float(q.w))
            reading = audioQuat
            let headYaw = WorldAnchor.horizontalYaw(audioQuat)
            if gestureBaselineYaw == nil {
                gestureBaselineYaw = headYaw
            }
            if !anchor.hasHeadOffset {
                anchor.seedIfNeeded(headYaw: headYaw, phoneWorldYaw: freshPhoneYaw(now: now))
            }
            processHeadphoneGait(sample, now: now)
            onMotionSample?(sample)
        }
    }

    func stop() {
        audioActive = false
        route2Provider?.stopAnchorSession()
        stopPhoneCompass()
        reading = nil
        received = -100
        phoneYaw = nil
        phoneYawAt = -100
        compassReady = false
        tracking = false
        listenerPosition = .zero
        resetGaitAndLag()
        anchor.resetHeadOffset()
        if gestureMonitoring {
            startGestureTimer()
        } else {
            motion.stopDeviceMotionUpdates()
            stamp = -1
        }
    }

    func update(_ node: AVAudioEnvironmentNode) {
        if !spatialTrackingEnabled {
            tracking = false
            orientation = identity
            listenerPosition = .zero
            node.listenerPosition = AVAudio3DPoint(x: 0, y: 0, z: 0)
            node.listenerVectorOrientation = AVAudio3DVectorOrientation(
                forward: AVAudio3DVector(x: 0, y: 0, z: -1),
                up: AVAudio3DVector(x: 0, y: 1, z: 0)
            )
            return
        }
        if !audioActive {
            audioActive = true
            stopGestureTimer()
        }
        let wasMotionActive = motion.isDeviceMotionActive
        if ensureHeadphoneMotionStarted(), !wasMotionActive, anchor.roomWorldYaw != nil {
            requestCompassWindow(seconds: 4)
        }
        let now = ProcessInfo.processInfo.systemUptime
        samplePhoneCompass(now: now)
        let wasTracking = tracking
        if let sample = motion.deviceMotion, sample.timestamp != stamp {
            if sample.timestamp - stamp > 0.4 {
                gestureBaselineYaw = nil
                anchor.resetHeadOffset()
            }
            stamp = sample.timestamp
            received = now
            let q = sample.attitude.quaternion
            let audioQuat = WorldAnchor.audioQuaternion(x: Float(q.x), y: Float(q.y), z: Float(q.z), w: Float(q.w))
            reading = audioQuat
            if gestureBaselineYaw == nil { gestureBaselineYaw = WorldAnchor.horizontalYaw(audioQuat) }
            if !anchor.hasHeadOffset {
                if anchor.roomWorldYaw != nil && freshPhoneYaw(now: now) == nil && !phoneMotion.isDeviceMotionActive {
                    requestCompassWindow(seconds: 3)
                }
                anchor.seedIfNeeded(headYaw: WorldAnchor.horizontalYaw(audioQuat), phoneWorldYaw: freshPhoneYaw(now: now))
            }
            processHeadphoneGait(sample, now: now)
            onMotionSample?(sample)
        }
        let headsetTracking = motion.isDeviceMotionAvailable && now - received < 0.40
        if !headsetTracking && wasTracking {
            anchor.resetHeadOffset()
        }
        let target: simd_quatf
        let targetPos: SIMD3<Float>
        if let provider = route2Provider, provider.isTracking6DoF,
           let pose6 = provider.samplePose(headphoneAttitude: headsetTracking ? reading : nil) {
            tracking = true
            anchor.updatePosition(pose6.position)
            target = pose6.orientation
            targetPos = pose6.position
        } else if headsetTracking, let reading {
            tracking = true
            let headYaw = WorldAnchor.horizontalYaw(reading)
            if !anchor.hasHeadOffset {
                if anchor.roomWorldYaw != nil && freshPhoneYaw(now: now) == nil && !phoneMotion.isDeviceMotionActive {
                    requestCompassWindow(seconds: 3)
                }
                anchor.seedIfNeeded(headYaw: headYaw, phoneWorldYaw: freshPhoneYaw(now: now))
            }
            target = anchor.orientation(head: reading)
            targetPos = .zero
        } else {
            tracking = false
            target = identity
            targetPos = .zero
        }
        orientation = simd_slerp(orientation, target, 0.14)
        let dt: Float = lastPhysicsAt > 0 ? Float(min(0.1, max(0.004, now - lastPhysicsAt))) : 0.016
        lastPhysicsAt = now
        let fwd = orientation.act(SIMD3<Float>(0, 0, -1))
        let horiz = SIMD3<Float>(fwd.x, 0, fwd.z)
        let moveDir = simd_length_squared(horiz) > 1e-4 ? simd_normalize(horiz) : SIMD3<Float>(0, 0, -1)
        let inLagWindow = isWalkingAway && (now - walkStartedAt <= 1.6 || followMode == .stay)
        if inLagWindow {
            let cap: Float = followMode == .stay ? 6.0 : 2.2
            let mag = min(cap, max(simd_length(anchorLagOffset) + 1.15 * dt, estimatedWalkDistanceM * 0.65))
            anchorLagOffset = moveDir * mag
            springVelocity = .zero
        } else if followMode == .chase {
            // Critically damped spring follow (~1-2 s smooth return with zero jump).
            let omega: Float = 3.2
            let accel = -omega * omega * anchorLagOffset - 2.0 * omega * springVelocity
            springVelocity += accel * dt
            anchorLagOffset += springVelocity * dt
            if simd_length_squared(anchorLagOffset) < 1e-5 && simd_length_squared(springVelocity) < 1e-5 {
                anchorLagOffset = .zero
                springVelocity = .zero
                if !isWalkingAway { estimatedWalkDistanceM = 0 }
            }
        }
        let desiredPos = targetPos + anchorLagOffset
        listenerPosition = simd_mix(listenerPosition, desiredPos, SIMD3<Float>(repeating: 0.22))
        node.listenerPosition = AVAudio3DPoint(x: listenerPosition.x, y: listenerPosition.y, z: listenerPosition.z)
        let forward = orientation.act(SIMD3<Float>(0, 0, -1))
        let up = orientation.act(SIMD3<Float>(0, 1, 0))
        node.listenerVectorOrientation = AVAudio3DVectorOrientation(
            forward: AVAudio3DVector(x: forward.x, y: forward.y, z: forward.z),
            up: AVAudio3DVector(x: up.x, y: up.y, z: up.z))
        if tracking, now - lastPoseEmitAt >= 0.05 {
            lastPoseEmitAt = now
            let yawDeg = Self.relativeYawDegrees(from: orientation)
            let pitchDeg = Float(asin(max(-1.0, min(1.0, Double(forward.y)))) * 180.0 / .pi)
            let right = orientation.act(SIMD3<Float>(1, 0, 0))
            let rollDeg = Float(asin(max(-1.0, min(1.0, Double(right.y)))) * 180.0 / .pi)
            onHeadPoseUpdate?(yawDeg, pitchDeg, rollDeg, Crypto.now())
        }
    }
}
