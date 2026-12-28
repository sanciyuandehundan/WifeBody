import Foundation
import simd

/// Spatial room listener pose in `AVAudioEnvironmentNode` right-handed coordinates (+X right, +Y up, -Z forward, meters).
/// - Route 1 (default): Bluetooth headphone gyro + iPhone magnetic heading, `position == .zero`, `is6DoF == false`,
///   zero camera wakeups, low power for bedtime use.
/// - Route 2 (extensible): ARKit 6DoF room world anchor (`ARWorldMap` / `ARAnchor`) fused with headphone orientation
///   for real room-scale distance attenuation and direction.
public struct RoomPose6DoF: Equatable, Sendable {
    public var position: SIMD3<Float>
    public var orientation: simd_quatf
    public var is6DoF: Bool

    public init(position: SIMD3<Float> = .zero,
                orientation: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
                is6DoF: Bool = false) {
        self.position = position
        self.orientation = orientation
        self.is6DoF = is6DoF
    }
}

/// Pluggable provider protocol for Route 2 (ARKit 6DoF room world anchor).
/// When no provider is mounted or ARKit stops in low light, `HeadPose` falls back seamlessly to Route 1.
public protocol SpatialWorldAnchorProvider: AnyObject {
    /// Whether stable room 6DoF tracking is currently active.
    var isTracking6DoF: Bool { get }
    /// Whether a room world anchor is persisted locally for the current scene (desk / bed).
    var hasPersistedRoomAnchor: Bool { get }
    /// Start a 6DoF room tracking session on demand (never force camera on in dark/bedtime or background).
    func startAnchorSession()
    /// Stop the 6DoF room tracking session to release camera and VIO power.
    func stopAnchorSession()
    /// Record and persist the current room position and forward heading as the room anchor origin.
    @discardableResult
    func captureRoomOrigin() -> Bool
    /// Relocate the active session back to the persisted room world anchor.
    @discardableResult
    func relocateToRoomOrigin() -> Bool
    /// Sample the latest 6DoF room pose and fuse headphone attitude when wearing motion-capable headphones.
    func samplePose(headphoneAttitude: simd_quatf?) -> RoomPose6DoF?
}

/// Combines headphone attitude (gravity-aligned, yaw-drifting) with iPhone magnetic north yaw (Route 1),
/// and supports ARKit 6DoF room anchor matrix conversion (Route 2).
public struct WorldAnchor {
    public private(set) var roomWorldYaw: Float?
    public private(set) var yawOffset: Float = 0
    public private(set) var hasHeadOffset = false
    public private(set) var listenerPosition: SIMD3<Float> = .zero

    public init(roomWorldYaw: Float? = nil) {
        self.roomWorldYaw = roomWorldYaw
    }

    public static func wrapAngle(_ angle: Float) -> Float {
        var wrapped = fmodf(angle + .pi, 2 * .pi)
        if wrapped < 0 { wrapped += 2 * .pi }
        return wrapped - .pi
    }

    /// Core Motion z-up quaternion -> AVAudioEnvironmentNode y-up quaternion.
    public static func audioQuaternion(x: Float, y: Float, z: Float, w: Float) -> simd_quatf {
        simd_quatf(ix: x, iy: z, iz: -y, r: w)
    }

    /// AVAudioEnvironmentNode y-up horizontal yaw (0 = -Z forward, +pi/2 = left / -X).
    public static func horizontalYaw(_ q: simd_quatf) -> Float {
        let forward = q.act(SIMD3<Float>(0, 0, -1))
        guard forward.x * forward.x + forward.z * forward.z > 1e-6 else { return 0 }
        return atan2f(-forward.x, -forward.z)
    }

    /// Core Motion xMagneticNorthZVertical horizontal heading (+Y top edge when flat, -Z rear camera when upright).
    public static func phoneWorldYaw(quaternion q: simd_quatf, gravityZ: Float) -> Float? {
        let pointer = abs(gravityZ) > 0.7 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(0, 0, -1)
        let world = q.act(pointer)
        guard world.x * world.x + world.y * world.y > 1e-5 else { return nil }
        return atan2f(world.y, world.x)
    }

    /// Route 2 geometry kernel: transforms an ARKit world-space camera 4x4 matrix into the room anchor local frame
    /// (right-handed y-up, isomorphic to AVAudioEnvironmentNode). When headphones are worn, headphone attitude supplies
    /// head pitch/roll and fused yaw relative to the room anchor.
    public static func roomPoseFromARKit(cameraTransform: simd_float4x4,
                                         anchorTransform: simd_float4x4,
                                         headphoneOrientation: simd_quatf? = nil) -> RoomPose6DoF {
        let relative = simd_mul(simd_inverse(anchorTransform), cameraTransform)
        let col3 = relative.columns.3
        let pos = SIMD3<Float>(col3.x, col3.y, col3.z)
        let rotMatrix = simd_float3x3(
            SIMD3<Float>(relative.columns.0.x, relative.columns.0.y, relative.columns.0.z),
            SIMD3<Float>(relative.columns.1.x, relative.columns.1.y, relative.columns.1.z),
            SIMD3<Float>(relative.columns.2.x, relative.columns.2.y, relative.columns.2.z)
        )
        let deviceQuat = simd_normalize(simd_quatf(rotMatrix))
        let finalOrientation = headphoneOrientation ?? deviceQuat
        return RoomPose6DoF(position: pos, orientation: finalOrientation, is6DoF: true)
    }

    /// Anchor the current heading as room forward (-Z).
    public mutating func anchorRoom(headYaw: Float, phoneWorldYaw: Float?) {
        if let phoneWorldYaw {
            roomWorldYaw = Self.wrapAngle(phoneWorldYaw)
        }
        yawOffset = Self.wrapAngle(-headYaw)
        listenerPosition = .zero
        hasHeadOffset = true
    }

    /// Re-align drifted or reconnected headphones to the anchored room heading using current phone magnetic yaw.
    @discardableResult
    public mutating func alignToRoom(headYaw: Float, phoneWorldYaw: Float) -> Bool {
        guard let roomWorldYaw else { return false }
        let desiredRoomYaw = Self.wrapAngle(phoneWorldYaw - roomWorldYaw)
        yawOffset = Self.wrapAngle(desiredRoomYaw - headYaw)
        hasHeadOffset = true
        return true
    }

    /// Automatically seed a sensible orientation on the first headphone sample.
    public mutating func seedIfNeeded(headYaw: Float, phoneWorldYaw: Float?) {
        guard !hasHeadOffset else { return }
        if let phoneWorldYaw, alignToRoom(headYaw: headYaw, phoneWorldYaw: phoneWorldYaw) {
            return
        }
        yawOffset = Self.wrapAngle(-headYaw)
        hasHeadOffset = true
    }

    public mutating func updatePosition(_ position: SIMD3<Float>) {
        listenerPosition = position
    }

    public mutating func resetHeadOffset() {
        hasHeadOffset = false
        yawOffset = 0
        listenerPosition = .zero
    }

    /// Rotate yaw around world +Y only, keeping gravity-aligned pitch and roll true to the physical room.
    public func orientation(head: simd_quatf) -> simd_quatf {
        simd_quatf(angle: yawOffset, axis: SIMD3<Float>(0, 1, 0)) * head
    }

    /// Emit unified room pose (Route 1 defaults position to zero; Route 2 carries 6DoF translation).
    public func pose(head: simd_quatf, position: SIMD3<Float>? = nil) -> RoomPose6DoF {
        let p = position ?? listenerPosition
        return RoomPose6DoF(position: p, orientation: orientation(head: head), is6DoF: p != .zero)
    }
}
