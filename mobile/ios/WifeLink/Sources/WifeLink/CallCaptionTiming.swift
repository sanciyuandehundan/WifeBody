/// Timing starts from the latest valid display. After clearing, the ended flag stays set so late translations linger at most two seconds.
public struct CallCaptionTiming {
    public private(set) var turn: Int64?
    public private(set) var speaking = false
    public private(set) var ended = false
    public private(set) var finalized = false
    public private(set) var hideAfter: Double?
    private var following = false

    public init() {}

    private mutating func select(_ id: Int64) -> Bool {
        if let current = turn, id < current { return false }
        if turn != id {
            self = Self()
            turn = id
        }
        return true
    }

    public mutating func speech(_ id: Int64, on: Bool) -> Bool {
        guard select(id), !ended else { return false }
        speaking = on
        ended = !on
        hideAfter = on ? nil : 2
        return true
    }

    public mutating func reply(_ id: Int64, voiced: Bool, follow: Bool, final: Bool) -> Bool {
        guard select(id), !finalized, !following || follow else { return false }
        following = follow
        finalized = final
        if ended {
            hideAfter = 2
        } else if final && !speaking {
            hideAfter = voiced ? 30 : 2
        } else {
            hideAfter = nil
        }
        return true
    }
}
