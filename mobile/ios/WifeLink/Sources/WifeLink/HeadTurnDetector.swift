import Foundation

/// Detected deliberate horizontal head-turn event relative to the forward room anchor.
public struct HeadTurnEvent: Equatable, Sendable {
    public enum Direction: String, Equatable, Sendable {
        case left
        case right
        case center
    }

    public let direction: Direction
    public let yawDeg: Int

    public init(direction: Direction, yawDeg: Int) {
        self.direction = direction
        self.yawDeg = yawDeg
    }
}

/// Deliberate horizontal head-turn trajectory detector (distinct from rapid head-shake gestures).
/// - Turn trigger: `|yawDeg| >= 18 deg` held `>= 0.30 s` with `|yawRate| <= 1.5 rad/s` emits `.right` or `.left`,
///   subject to a `2.5 s` same-direction cooldown.
/// - Center return: after a reported turn, `|yawDeg| <= 10 deg` held `>= 0.35 s` emits `.center` once.
/// - Shake rejection: rapid yaw rate (`|yawRate| > 1.5 rad/s`) or a recent `notifyShake(at:)` within `1.0 s`
///   suppresses pending turn/center candidates.
public struct HeadTurnDetector: Equatable, Sendable {
    public static let turnThresholdDeg: Float = 18.0
    public static let turnHoldSec: TimeInterval = 0.30
    public static let sameDirCooldownSec: TimeInterval = 2.5
    public static let centerThresholdDeg: Float = 10.0
    public static let centerHoldSec: TimeInterval = 0.35
    public static let shakeSuppressSec: TimeInterval = 1.0
    public static let maxYawRateRadPerSec: Double = 1.5

    private var turnCandidateDir: HeadTurnEvent.Direction?
    private var turnCandidateSince: TimeInterval?
    private var reportedTurnDir: HeadTurnEvent.Direction?
    private var lastTurnDir: HeadTurnEvent.Direction?
    private var lastTurnReportAt: TimeInterval?
    private var centerCandidateSince: TimeInterval?
    private var lastShakeSuppressAt: TimeInterval?

    public init() {}

    public mutating func reset() {
        turnCandidateDir = nil
        turnCandidateSince = nil
        reportedTurnDir = nil
        lastTurnDir = nil
        lastTurnReportAt = nil
        centerCandidateSince = nil
        lastShakeSuppressAt = nil
    }

    public mutating func notifyShake(at now: TimeInterval) {
        guard now.isFinite else { return }
        lastShakeSuppressAt = now
        turnCandidateDir = nil
        turnCandidateSince = nil
        centerCandidateSince = nil
    }

    @discardableResult
    public mutating func sample(yawDeg: Float, yawRate: Double, at now: TimeInterval) -> HeadTurnEvent? {
        guard yawDeg.isFinite, yawRate.isFinite, now.isFinite else {
            turnCandidateDir = nil
            turnCandidateSince = nil
            centerCandidateSince = nil
            return nil
        }

        if let lastShake = lastShakeSuppressAt, now - lastShake < Self.shakeSuppressSec {
            turnCandidateDir = nil
            turnCandidateSince = nil
            centerCandidateSince = nil
            return nil
        }
        if abs(yawRate) > Self.maxYawRateRadPerSec {
            turnCandidateDir = nil
            turnCandidateSince = nil
            centerCandidateSince = nil
            return nil
        }

        let absYaw = abs(yawDeg)
        if absYaw >= Self.turnThresholdDeg {
            centerCandidateSince = nil
            let dir: HeadTurnEvent.Direction = yawDeg > 0 ? .right : .left
            if turnCandidateDir != dir {
                turnCandidateDir = dir
                turnCandidateSince = now
                return nil
            }
            if let since = turnCandidateSince, now - since >= Self.turnHoldSec {
                let sameDirCooling: Bool
                if lastTurnDir == dir, let lastAt = lastTurnReportAt {
                    sameDirCooling = (now - lastAt) < Self.sameDirCooldownSec
                } else {
                    sameDirCooling = false
                }
                if !sameDirCooling && reportedTurnDir != dir {
                    reportedTurnDir = dir
                    lastTurnDir = dir
                    lastTurnReportAt = now
                    return HeadTurnEvent(direction: dir, yawDeg: Int(yawDeg.rounded()))
                }
            }
        } else if absYaw <= Self.centerThresholdDeg {
            turnCandidateDir = nil
            turnCandidateSince = nil
            guard reportedTurnDir != nil else {
                centerCandidateSince = nil
                return nil
            }
            if centerCandidateSince == nil {
                centerCandidateSince = now
            } else if let since = centerCandidateSince, now - since >= Self.centerHoldSec {
                reportedTurnDir = nil
                centerCandidateSince = nil
                return HeadTurnEvent(direction: .center, yawDeg: Int(yawDeg.rounded()))
            }
        } else {
            turnCandidateDir = nil
            turnCandidateSince = nil
            centerCandidateSince = nil
        }
        return nil
    }
}
