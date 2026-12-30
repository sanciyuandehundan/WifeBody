import Foundation
import simd

/// Combines headphone attitude (gravity-aligned, yaw-drifting) with iPhone magnetic north yaw
/// in `AVAudioEnvironmentNode` right-handed blank-space coordinates (+X right, +Y up, -Z forward).
public struct WorldAnchor {
    public private(set) var roomWorldYaw: Float?
    public private(set) var yawOffset: Float = 0
    public private(set) var hasHeadOffset = false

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

    /// Anchor the current heading as blank-space forward (-Z).
    public mutating func anchorRoom(headYaw: Float, phoneWorldYaw: Float?) {
        if let phoneWorldYaw {
            roomWorldYaw = Self.wrapAngle(phoneWorldYaw)
        }
        yawOffset = Self.wrapAngle(-headYaw)
        hasHeadOffset = true
    }

    /// Re-align drifted or reconnected headphones to the anchored heading using current phone magnetic yaw.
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

    public mutating func resetHeadOffset() {
        hasHeadOffset = false
        yawOffset = 0
    }

    /// Rotate yaw around world +Y only, keeping gravity-aligned pitch and roll true to physical gravity.
    public func orientation(head: simd_quatf) -> simd_quatf {
        simd_quatf(angle: yawOffset, axis: SIMD3<Float>(0, 1, 0)) * head
    }
}
