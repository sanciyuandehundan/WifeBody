import CoreFoundation
import Foundation

/// Dynamic user sleep schedule learned from HealthKit sleep records or synced from the PC host.
/// Contains zero hardcoded personal bedtime or wake hours.
final class SleepSchedule {
    static let shared = SleepSchedule()

    private static let bedtimeKey = "sleepSchedule.bedtimeMinute"
    private static let wakeKey = "sleepSchedule.wakeMinute"
    private static let hostControlledKey = "sleepSchedule.hostControlled"
    private static let minutesPerDay = 24 * 60

    private let lock = NSLock()
    private var bedtimeMinute: Int?
    private var wakeMinute: Int?
    private var hostControlled = false

    private init() {
        let defaults = UserDefaults.standard
        if let bed = defaults.object(forKey: Self.bedtimeKey) as? NSNumber,
           CFGetTypeID(bed) != CFBooleanGetTypeID(),
           let wake = defaults.object(forKey: Self.wakeKey) as? NSNumber,
           CFGetTypeID(wake) != CFBooleanGetTypeID() {
            let normBed = Self.normalizeMinute(bed.intValue)
            let normWake = Self.normalizeMinute(wake.intValue)
            if normBed != normWake {
                bedtimeMinute = normBed
                wakeMinute = normWake
            }
        }
        hostControlled = (bedtimeMinute != nil && wakeMinute != nil) && defaults.bool(forKey: Self.hostControlledKey)
    }

    var hasSchedule: Bool {
        lock.lock()
        defer { lock.unlock() }
        return bedtimeMinute != nil && wakeMinute != nil
    }

    /// Updates schedule from a synced PC host `sleep_schedule` payload (`bedtime_min`/`wake_min` or `bedtime_hour`/`wake_hour`).
    func updateFromHost(_ payload: [String: Any]) {
        let bed = Self.parseMinute(payload, minuteKey: "bedtime_min", hourKey: "bedtime_hour")
        let wake = Self.parseMinute(payload, minuteKey: "wake_min", hourKey: "wake_hour")
        guard let bed, let wake, bed != wake else { return }
        lock.lock()
        bedtimeMinute = bed
        wakeMinute = wake
        hostControlled = true
        lock.unlock()
        let defaults = UserDefaults.standard
        defaults.set(bed, forKey: Self.bedtimeKey)
        defaults.set(wake, forKey: Self.wakeKey)
        defaults.set(true, forKey: Self.hostControlledKey)
    }

    /// Blends an observed HealthKit sleep onset and wake time into the learned routine using circular-clock arithmetic.
    func recordObservedSleep(bedStart: Date, wakeDate: Date) {
        let bedMin = Self.minuteOfDay(bedStart)
        let wakeMin = Self.minuteOfDay(wakeDate)
        guard bedMin != wakeMin else { return }
        lock.lock()
        if hostControlled {
            lock.unlock()
            return
        }
        let nextBed = bedtimeMinute.map { Self.blendCircular(current: $0, sample: bedMin, weight: 0.30) } ?? bedMin
        let nextWake = wakeMinute.map { Self.blendCircular(current: $0, sample: wakeMin, weight: 0.30) } ?? wakeMin
        guard nextBed != nextWake else {
            lock.unlock()
            return
        }
        bedtimeMinute = nextBed
        wakeMinute = nextWake
        lock.unlock()
        let defaults = UserDefaults.standard
        defaults.set(nextBed, forKey: Self.bedtimeKey)
        defaults.set(nextWake, forKey: Self.wakeKey)
    }

    /// True if `date` falls inside `[bedtime, wake]`, or `nil` when no schedule is known yet.
    func isInSleepWindow(_ date: Date = Date()) -> Bool? {
        guard let (bed, wake) = currentBounds() else { return nil }
        return Self.isMinute(Self.minuteOfDay(date), insideStart: bed, end: wake)
    }

    /// True if `date` falls inside `[bedtime - 60m, wake]`, or `nil` when no schedule is known yet.
    func isInPreBedtimeWindow(_ date: Date = Date()) -> Bool? {
        guard let (bed, wake) = currentBounds() else { return nil }
        return Self.isMinute(Self.minuteOfDay(date), insideStart: Self.normalizeMinute(bed - 60), end: wake)
    }

    /// True if `date` falls inside `[bedtime + 60m, wake - 60m]`, or `nil` when no schedule is known yet.
    func isInDeepSleepWindow(_ date: Date = Date()) -> Bool? {
        guard let (bed, wake) = currentBounds() else { return nil }
        let span = Self.forwardSpan(from: bed, to: wake)
        guard span > 150 else {
            return Self.isMinute(Self.minuteOfDay(date), insideStart: bed, end: wake)
        }
        let deepStart = Self.normalizeMinute(bed + 60)
        let deepEnd = Self.normalizeMinute(wake - 60)
        return Self.isMinute(Self.minuteOfDay(date), insideStart: deepStart, end: deepEnd)
    }

    /// True if `date` falls inside `[wake - 90m, wake + 150m]`, or `nil` when no schedule is known yet.
    func isInWakeWindow(_ date: Date = Date()) -> Bool? {
        guard let (_, wake) = currentBounds() else { return nil }
        let start = Self.normalizeMinute(wake - 90)
        let end = Self.normalizeMinute(wake + 150)
        return Self.isMinute(Self.minuteOfDay(date), insideStart: start, end: end)
    }

    /// Generates recent candidate sleep windows (with a +/- 120m margin) around `now`, or empty when no schedule is known.
    func recentSleepWindows(around now: Date) -> [(Date, Date)] {
        guard let (bed, wake) = currentBounds() else { return [] }
        let spanMinutes = max(180, Self.forwardSpan(from: bed, to: wake))
        let marginSecs: TimeInterval = 120 * 60
        let cal = Calendar.current
        let today = cal.startOfDay(for: now)
        var windows: [(Date, Date)] = []
        for dayOffset in -2...0 {
            guard let baseDay = cal.date(byAdding: .day, value: dayOffset, to: today),
                  let nominalStart = cal.date(byAdding: .minute, value: bed, to: baseDay) else { continue }
            let start = nominalStart.addingTimeInterval(-marginSecs)
            let end = nominalStart.addingTimeInterval(TimeInterval(spanMinutes * 60) + marginSecs)
            windows.append((start, end))
        }
        return windows
    }

    private func currentBounds() -> (Int, Int)? {
        lock.lock()
        defer { lock.unlock() }
        guard let bed = bedtimeMinute, let wake = wakeMinute else { return nil }
        return (bed, wake)
    }

    private static func numericValue(_ raw: Any?) -> NSNumber? {
        guard let raw, !(raw is Bool), let num = raw as? NSNumber,
              CFGetTypeID(num) != CFBooleanGetTypeID() else { return nil }
        return num
    }

    private static func parseMinute(_ payload: [String: Any], minuteKey: String, hourKey: String) -> Int? {
        if let mins = numericValue(payload[minuteKey])?.intValue {
            return normalizeMinute(mins)
        }
        if let hours = numericValue(payload[hourKey])?.doubleValue, hours.isFinite {
            return normalizeMinute(Int((hours * 60.0).rounded()))
        }
        return nil
    }

    private static func minuteOfDay(_ date: Date) -> Int {
        let comps = Calendar.current.dateComponents([.hour, .minute], from: date)
        return normalizeMinute((comps.hour ?? 0) * 60 + (comps.minute ?? 0))
    }

    private static func normalizeMinute(_ raw: Int) -> Int {
        let mod = raw % minutesPerDay
        return mod >= 0 ? mod : mod + minutesPerDay
    }

    private static func forwardSpan(from start: Int, to end: Int) -> Int {
        let diff = normalizeMinute(end - start)
        return diff == 0 ? minutesPerDay : diff
    }

    private static func isMinute(_ minute: Int, insideStart start: Int, end: Int) -> Bool {
        if start <= end {
            return minute >= start && minute <= end
        }
        return minute >= start || minute <= end
    }

    private static func blendCircular(current: Int, sample: Int, weight: Double) -> Int {
        var delta = sample - current
        if delta > minutesPerDay / 2 { delta -= minutesPerDay }
        if delta < -minutesPerDay / 2 { delta += minutesPerDay }
        return normalizeMinute(current + Int((Double(delta) * weight).rounded()))
    }
}
