import Foundation
import simd

public struct RoomScript: Decodable {
    public let rate: Int
    public let start: Int
    let frames: Int
    public let voiceFrames: Int
    let moveFrames: Int
    let positions: [[Float]]
    let contact: [Int]?
    public let cup_ear: Bool

    private enum CodingKeys: String, CodingKey {
        case rate, start, frames, voiceFrames, moveFrames, positions, contact, cup_ear
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        rate = try c.decode(Int.self, forKey: .rate)
        start = try c.decode(Int.self, forKey: .start)
        frames = try c.decode(Int.self, forKey: .frames)
        voiceFrames = try c.decode(Int.self, forKey: .voiceFrames)
        moveFrames = try c.decode(Int.self, forKey: .moveFrames)
        let decodedPositions = try c.decode([[Float]].self, forKey: .positions)
        guard !decodedPositions.isEmpty,
              decodedPositions.allSatisfy({ $0.count == 3 && $0.allSatisfy(\.isFinite) }) else {
            throw DecodingError.dataCorruptedError(
                forKey: .positions,
                in: c,
                debugDescription: "RoomScript positions must be non-empty finite 3D vectors"
            )
        }
        positions = decodedPositions
        contact = try c.decodeIfPresent([Int].self, forKey: .contact)
        cup_ear = try c.decodeIfPresent(Bool.self, forKey: .cup_ear) ?? false
    }

    static func world(_ position: [Float]) -> SIMD3<Float> {
        precondition(position.count == 3, "RoomScript position must contain exactly 3 coordinates")
        return SIMD3(position[0], position[2], -position[1])
    }

    public func position(_ sample: Int, head: simd_quatf) -> SIMD3<Float> {
        let at = min(Float(positions.count - 1), Float(max(0, sample)) * Float(positions.count - 1) / Float(max(moveFrames, 1)))
        let i = Int(at), u = at - Float(i)
        let a = Self.world(positions[i])
        let b = positions.count == 1 ? a : Self.world(positions[min(i + 1, positions.count - 1)])
        let room = a + (b - a) * u
        guard let contact, contact.count == 2 else { return room }
        let ramp = Float(rate) * 0.08
        let follow = max(0, min(1, Float(sample - contact[0]) / ramp, Float(contact[1] - sample) / ramp))
        return room + (head.act(room) - room) * follow
    }

    public func palmGain(at sample: Int) -> Float {
        guard cup_ear, sample >= 0, sample < frames else { return 0 }
        let p = position(sample, head: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1))
        let distance = simd_length(SIMD3(abs(p.x) - 0.0875, p.y, p.z))
        return max(0, min(1, (0.30 - distance) / 0.16))
    }
}
