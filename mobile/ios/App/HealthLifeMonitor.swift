import CoreMotion
import Foundation
import HealthKit
import UIKit

/// Read-only life monitor for iPhone + connected headphones (sleep, steps/activity, workouts, headphone audio exposure).
/// Uses HealthKit when available and automatically falls back to CoreMotion (free Apple ID sideload friendly).
/// Strictly queries only while `UIApplication.shared.isProtectedDataAvailable` is true (unlocked).
final class HealthLifeMonitor {
    private static let sleepNightDefaultsKey = "healthLastSleepNightKey"
    private static let workoutUUIDsDefaultsKey = "healthReportedWorkoutUUIDs"

    private static let dbUnit = HKUnit.decibelAWeightedSoundPressureLevel()

    var onHealth: (([String: Any]) -> Void)?
    var onUnavailable: ((String) -> Void)?

    private let store = HKHealthStore()
    private let pedometer = CMPedometer()
    private let activityManager = CMMotionActivityManager()
    private let motionQueue: OperationQueue = {
        let q = OperationQueue()
        q.name = "wife.health.motion"
        q.maxConcurrentOperationCount = 1
        return q
    }()
    private var active = false
    private var authorized = false
    private var useCoreMotionFallback = false
    private var inFlight = false
    private var unlockObserver: NSObjectProtocol?
    private var timer: DispatchSourceTimer?

    private var lastSleepNightKey: String
    private var reportedWorkouts: [String]
    private var lastActivityDay = ""
    private var lastStepsSent = 0
    private var lastActivitySentAt: TimeInterval = -10_000
    private var lastAudioAlertAt: TimeInterval = -10_800
    private var lastAudioEventUUID: String?

    init() {
        lastSleepNightKey = UserDefaults.standard.string(forKey: Self.sleepNightDefaultsKey) ?? ""
        reportedWorkouts = UserDefaults.standard.stringArray(forKey: Self.workoutUUIDsDefaultsKey) ?? []
    }

    deinit { stop() }

    func setActive(_ on: Bool) {
        if on { start() } else { stop() }
    }

    func start() {
        guard !active else { return }
        active = true
        useCoreMotionFallback = false
        guard HKHealthStore.isHealthDataAvailable() else {
            startCoreMotionFallback()
            return
        }
        let readTypes = Self.readObjectTypes()
        guard !readTypes.isEmpty else {
            startCoreMotionFallback()
            return
        }
        store.requestAuthorization(toShare: nil, read: readTypes) { [weak self] granted, error in
            DispatchQueue.main.async {
                guard let self, self.active else { return }
                if granted && error == nil {
                    self.useCoreMotionFallback = false
                    self.authorized = true
                    self.installObserversAndTimer()
                    self.refreshNow()
                } else if error != nil {
                    self.startCoreMotionFallback()
                } else {
                    self.authorized = false
                }
            }
        }
    }

    private func startCoreMotionFallback() {
        guard active else { return }
        let status = CMPedometer.authorizationStatus()
        guard CMPedometer.isStepCountingAvailable(), status != .denied, status != .restricted else {
            stop()
            onUnavailable?(L("health.motion_denied"))
            return
        }
        useCoreMotionFallback = true
        authorized = true
        installObserversAndTimer()
        refreshNow()
    }

    private var pendingSleepNightKey: String?
    private var pendingSleepPayload: [String: Any]?

    func stop() {
        active = false
        authorized = false
        useCoreMotionFallback = false
        inFlight = false
        pendingSleepNightKey = nil
        pendingSleepPayload = nil
        timer?.cancel()
        timer = nil
        if let observer = unlockObserver {
            NotificationCenter.default.removeObserver(observer)
            unlockObserver = nil
        }
    }

    func acknowledgeSleep(nightKey: String) {
        guard !nightKey.isEmpty, nightKey == pendingSleepNightKey else { return }
        lastSleepNightKey = nightKey
        UserDefaults.standard.set(nightKey, forKey: Self.sleepNightDefaultsKey)
        if pendingSleepNightKey == nightKey {
            pendingSleepNightKey = nil
            pendingSleepPayload = nil
        }
    }

    func flushPendingSleepIfAuthorized() {
        DispatchQueue.main.async { [weak self] in
            guard let self, self.active, self.authorized,
                  let key = self.pendingSleepNightKey,
                  let payload = self.pendingSleepPayload else { return }
            if key == self.lastSleepNightKey {
                self.pendingSleepNightKey = nil
                self.pendingSleepPayload = nil
                return
            }
            if let sleep = payload["sleep"] as? [String: Any],
               let wakeTs = sleep["wake_ts"] as? TimeInterval,
               Date().timeIntervalSince1970 - wakeTs > 18 * 3600 {
                self.pendingSleepNightKey = nil
                self.pendingSleepPayload = nil
                return
            }
            self.onHealth?(payload)
        }
    }

    func refreshNow() {
        DispatchQueue.main.async { [weak self] in
            guard let self, self.active, self.authorized, !self.inFlight else { return }
            guard UIApplication.shared.isProtectedDataAvailable else { return }
            self.runQueries()
        }
    }

    private func installObserversAndTimer() {
        if unlockObserver == nil {
            unlockObserver = NotificationCenter.default.addObserver(
                forName: UIApplication.protectedDataDidBecomeAvailableNotification,
                object: nil,
                queue: .main
            ) { [weak self] _ in
                self?.refreshNow()
            }
        }
        if timer == nil {
            let t = DispatchSource.makeTimerSource(queue: .main)
            t.schedule(deadline: .now() + 1800, repeating: .seconds(1800))
            t.setEventHandler { [weak self] in self?.refreshNow() }
            t.resume()
            timer = t
        }
    }

    private static func readObjectTypes() -> Set<HKObjectType> {
        var types = Set<HKObjectType>()
        if let sleep = HKObjectType.categoryType(forIdentifier: .sleepAnalysis) { types.insert(sleep) }
        if let audioEv = HKObjectType.categoryType(forIdentifier: .headphoneAudioExposureEvent) { types.insert(audioEv) }
        var quantities: [HKQuantityTypeIdentifier] = [
            .stepCount,
            .distanceWalkingRunning,
            .activeEnergyBurned,
            .headphoneAudioExposure,
            .heartRateVariabilitySDNN,
            .restingHeartRate,
            .respiratoryRate,
        ]
        if #available(iOS 16.0, *) {
            quantities.append(.appleSleepingWristTemperature)
        }
        for id in quantities {
            if let q = HKObjectType.quantityType(forIdentifier: id) { types.insert(q) }
        }
        types.insert(HKObjectType.workoutType())
        return types
    }

    // MARK: - Aggregated Unlock-Safe Queries

    private func runQueries() {
        inFlight = true
        let group = DispatchGroup()
        let now = Date()
        let uptime = ProcessInfo.processInfo.systemUptime
        let knownSleepKey = lastSleepNightKey
        let knownWorkouts = Set(reportedWorkouts)
        let knownAudioEventUUID = lastAudioEventUUID

        var sleepBlock: [String: Any]?
        var activityBlock: [String: Any]?
        var activitySteps = 0
        var workoutBlock: [String: Any]?
        var workoutUUID: String?
        var audioBlock: [String: Any]?
        var audioEventUUID: String?
        var vitalsBlock: [String: Any]?

        if useCoreMotionFallback {
            group.enter()
            querySleepFallback(now: now, lastNightKey: knownSleepKey) { block in
                DispatchQueue.main.async {
                    sleepBlock = block
                    group.leave()
                }
            }

            group.enter()
            queryActivityFallback(now: now, uptime: uptime) { block, steps in
                DispatchQueue.main.async {
                    activityBlock = block
                    activitySteps = steps
                    group.leave()
                }
            }
        } else {
            group.enter()
            querySleep(now: now, lastNightKey: knownSleepKey) { block in
                DispatchQueue.main.async {
                    sleepBlock = block
                    group.leave()
                }
            }

            group.enter()
            queryActivity(now: now, uptime: uptime) { block, steps in
                DispatchQueue.main.async {
                    activityBlock = block
                    activitySteps = steps
                    group.leave()
                }
            }

            group.enter()
            queryRecentWorkout(now: now, reported: knownWorkouts) { block, uuid in
                DispatchQueue.main.async {
                    workoutBlock = block
                    workoutUUID = uuid
                    group.leave()
                }
            }

            if uptime - lastAudioAlertAt >= 10_800 {
                group.enter()
                queryAudioExposure(now: now, lastEventUUID: knownAudioEventUUID) { block, eventUUID in
                    DispatchQueue.main.async {
                        audioBlock = block
                        audioEventUUID = eventUUID
                        group.leave()
                    }
                }
            }

            group.enter()
            queryVitals(now: now) { block in
                DispatchQueue.main.async {
                    vitalsBlock = block
                    group.leave()
                }
            }
        }

        group.notify(queue: .main) { [weak self] in
            guard let self else { return }
            self.inFlight = false
            guard self.active, UIApplication.shared.isProtectedDataAvailable else { return }

            var payload: [String: Any] = [
                "type": "health",
                "ts": now.timeIntervalSince1970,
            ]
            if let sleepBlock, let key = sleepBlock["night_key"] as? String {
                payload["sleep"] = sleepBlock
                self.pendingSleepNightKey = key
                self.pendingSleepPayload = [
                    "type": "health",
                    "ts": now.timeIntervalSince1970,
                    "sleep": sleepBlock,
                ]
            }
            if let activityBlock {
                self.lastActivityDay = Self.dayKey(now)
                self.lastStepsSent = activitySteps
                self.lastActivitySentAt = uptime
                payload["activity"] = activityBlock
            }
            if let workoutBlock, let workoutUUID {
                self.rememberWorkout(workoutUUID)
                payload["workout"] = workoutBlock
            }
            if let audioBlock {
                self.lastAudioAlertAt = uptime
                if let audioEventUUID { self.lastAudioEventUUID = audioEventUUID }
                payload["audio_exposure"] = audioBlock
            }
            if let vitalsBlock, !vitalsBlock.isEmpty {
                payload["vitals"] = vitalsBlock
            }

            if payload.count > 2 {
                self.onHealth?(payload)
            }
        }
    }

    // MARK: - 1. Sleep (iPhone native inBed / asleepUnspecified)

    private func querySleep(now: Date, lastNightKey: String, completion: @escaping ([String: Any]?) -> Void) {
        guard let sleepType = HKObjectType.categoryType(forIdentifier: .sleepAnalysis) else {
            completion(nil)
            return
        }
        let start = now.addingTimeInterval(-24 * 3600)
        let predicate = HKQuery.predicateForSamples(withStart: start, end: now, options: [])
        let sort = NSSortDescriptor(key: HKSampleSortIdentifierStartDate, ascending: true)
        let query = HKSampleQuery(sampleType: sleepType, predicate: predicate, limit: HKObjectQueryNoLimit, sortDescriptors: [sort]) {
            _, samples, error in
            guard error == nil, let items = samples as? [HKCategorySample], !items.isEmpty else {
                completion(nil)
                return
            }
            let recent = items.filter { now.timeIntervalSince($0.endDate) <= 18 * 3600 }
            guard !recent.isEmpty else { completion(nil); return }

            var inBedSec = 0.0
            var asleepUnspecifiedSec = 0.0
            var coreSec = 0.0
            var deepSec = 0.0
            var remSec = 0.0
            var awakeSec = 0.0
            var earliest: Date?
            var latest: Date?

            for sample in recent {
                let dur = max(0, sample.endDate.timeIntervalSince(sample.startDate))
                guard dur > 0 else { continue }
                guard let val = HKCategoryValueSleepAnalysis(rawValue: sample.value) else { continue }
                switch val {
                case .inBed:
                    inBedSec += dur
                case .asleepUnspecified:
                    asleepUnspecifiedSec += dur
                case .asleepCore:
                    coreSec += dur
                case .asleepDeep:
                    deepSec += dur
                case .asleepREM:
                    remSec += dur
                case .awake:
                    awakeSec += dur
                @unknown default:
                    continue
                }
                if earliest == nil || sample.startDate < earliest! { earliest = sample.startDate }
                if latest == nil || sample.endDate > latest! { latest = sample.endDate }
            }

            let stagedAsleepSec = coreSec + deepSec + remSec
            let asleepSec = stagedAsleepSec > 0 ? stagedAsleepSec : asleepUnspecifiedSec
            let totalSec = max(inBedSec, asleepSec)
            guard totalSec >= 1800, let wakeDate = latest else {
                completion(nil)
                return
            }

            let nightKey = Self.dayKey(wakeDate)
            if nightKey == lastNightKey {
                completion(nil)
                return
            }

            var block: [String: Any] = [
                "night_key": nightKey,
                "wake_ts": wakeDate.timeIntervalSince1970,
            ]
            if let earliest {
                block["bed_start_ts"] = earliest.timeIntervalSince1970
                SleepSchedule.shared.recordObservedSleep(bedStart: earliest, wakeDate: wakeDate)
            }
            if inBedSec >= 60 { block["in_bed_min"] = Int((inBedSec / 60).rounded()) }
            if asleepSec >= 60 { block["asleep_min"] = Int((asleepSec / 60).rounded()) }
            if coreSec >= 60 { block["core_min"] = Int((coreSec / 60).rounded()) }
            if deepSec >= 60 { block["deep_min"] = Int((deepSec / 60).rounded()) }
            if remSec >= 60 { block["rem_min"] = Int((remSec / 60).rounded()) }
            if awakeSec >= 60 { block["awake_min"] = Int((awakeSec / 60).rounded()) }
            completion(block)
        }
        store.execute(query)
    }

    // MARK: - 2. Daily Activity (Steps >= +1000 & >= 20m throttle)

    private func queryActivity(now: Date, uptime: TimeInterval, completion: @escaping ([String: Any]?, Int) -> Void) {
        let today = Self.dayKey(now)
        let sameDay = today == lastActivityDay
        if sameDay && uptime - lastActivitySentAt < 1200 {
            completion(nil, lastStepsSent)
            return
        }
        guard let stepType = HKObjectType.quantityType(forIdentifier: .stepCount) else {
            completion(nil, 0)
            return
        }
        let dayStart = Calendar.current.startOfDay(for: now)
        let predicate = HKQuery.predicateForSamples(withStart: dayStart, end: now, options: .strictStartDate)

        let group = DispatchGroup()
        var steps = 0
        var distanceMeters: Double?
        var activeKcal: Double?

        group.enter()
        let stepQ = HKStatisticsQuery(quantityType: stepType, quantitySamplePredicate: predicate, options: .cumulativeSum) {
            _, stats, _ in
            if let sum = stats?.sumQuantity() {
                steps = Int(sum.doubleValue(for: .count()).rounded())
            }
            group.leave()
        }
        store.execute(stepQ)

        if let distType = HKObjectType.quantityType(forIdentifier: .distanceWalkingRunning) {
            group.enter()
            let distQ = HKStatisticsQuery(quantityType: distType, quantitySamplePredicate: predicate, options: .cumulativeSum) {
                _, stats, _ in
                if let sum = stats?.sumQuantity() {
                    let meters = sum.doubleValue(for: .meter())
                    if meters > 0 { distanceMeters = meters.rounded() }
                }
                group.leave()
            }
            store.execute(distQ)
        }

        if let energyType = HKObjectType.quantityType(forIdentifier: .activeEnergyBurned) {
            group.enter()
            let kcalQ = HKStatisticsQuery(quantityType: energyType, quantitySamplePredicate: predicate, options: .cumulativeSum) {
                _, stats, _ in
                if let sum = stats?.sumQuantity() {
                    let kcal = sum.doubleValue(for: .kilocalorie())
                    if kcal > 0 { activeKcal = kcal.rounded() }
                }
                group.leave()
            }
            store.execute(kcalQ)
        }

        group.notify(queue: .main) { [weak self] in
            guard let self else { completion(nil, 0); return }
            let baselineSteps = sameDay && steps >= self.lastStepsSent ? self.lastStepsSent : 0
            let delta = steps - baselineSteps
            let firstOfDay = !sameDay && steps >= 500
            guard firstOfDay || delta >= 1000 else {
                completion(nil, steps)
                return
            }
            var block: [String: Any] = ["steps": steps]
            if let distanceMeters { block["distance_m"] = Int(distanceMeters) }
            if let activeKcal { block["active_kcal"] = Int(activeKcal) }
            completion(block, steps)
        }
    }

    // MARK: - 3. Recent Workout (>=5m, ended <=30m, not self-app, UUID dedup)

    private func queryRecentWorkout(now: Date, reported: Set<String>, completion: @escaping ([String: Any]?, String?) -> Void) {
        let start = now.addingTimeInterval(-6 * 3600)
        let predicate = HKQuery.predicateForSamples(withStart: start, end: now, options: [])
        let sort = NSSortDescriptor(key: HKSampleSortIdentifierEndDate, ascending: false)
        let query = HKSampleQuery(sampleType: HKObjectType.workoutType(), predicate: predicate, limit: 8, sortDescriptors: [sort]) {
            _, samples, error in
            guard error == nil, let workouts = samples as? [HKWorkout] else {
                completion(nil, nil)
                return
            }
            let ownBundle = Bundle.main.bundleIdentifier
            for workout in workouts {
                let uuid = workout.uuid.uuidString
                if reported.contains(uuid) { continue }
                if workout.duration < 300 { continue }
                let endedAgo = now.timeIntervalSince(workout.endDate)
                if endedAgo < 0 || endedAgo > 1800 { continue }
                if let ownBundle, workout.sourceRevision.source.bundleIdentifier == ownBundle { continue }

                var block: [String: Any] = [
                    "uuid": uuid,
                    "kind": Self.workoutKindName(workout.workoutActivityType),
                    "duration_min": Int((workout.duration / 60).rounded()),
                    "end_ts": workout.endDate.timeIntervalSince1970,
                ]
                if let kcalType = HKObjectType.quantityType(forIdentifier: .activeEnergyBurned),
                   let kcal = workout.statistics(for: kcalType)?.sumQuantity()?.doubleValue(for: .kilocalorie()),
                   kcal > 0 {
                    block["active_kcal"] = Int(kcal.rounded())
                }
                completion(block, uuid)
                return
            }
            completion(nil, nil)
        }
        store.execute(query)
    }

    // MARK: - 3b. Vitals (HRV SDNN, Resting HR, Respiratory Rate, Sleeping Wrist Temperature)

    private func queryLatestQuantity(
        identifier: HKQuantityTypeIdentifier,
        unit: HKUnit,
        since: Date,
        now: Date,
        completion: @escaping (Double?) -> Void
    ) {
        guard let qType = HKObjectType.quantityType(forIdentifier: identifier) else {
            completion(nil)
            return
        }
        let predicate = HKQuery.predicateForSamples(withStart: since, end: now, options: [])
        let sort = NSSortDescriptor(key: HKSampleSortIdentifierEndDate, ascending: false)
        let q = HKSampleQuery(sampleType: qType, predicate: predicate, limit: 1, sortDescriptors: [sort]) { _, samples, error in
            guard error == nil, let sample = samples?.first as? HKQuantitySample else {
                completion(nil)
                return
            }
            let val = sample.quantity.doubleValue(for: unit)
            completion(val.isFinite ? val : nil)
        }
        store.execute(q)
    }

    private func queryVitals(now: Date, completion: @escaping ([String: Any]?) -> Void) {
        let since = now.addingTimeInterval(-24 * 3600)
        let group = DispatchGroup()
        var block: [String: Any] = [:]
        let bpmUnit = HKUnit.count().unitDivided(by: .minute())

        group.enter()
        queryLatestQuantity(identifier: .heartRateVariabilitySDNN, unit: .secondUnit(with: .milli), since: since, now: now) { val in
            DispatchQueue.main.async {
                if let val { block["hrv_sdnn_ms"] = (val * 10).rounded() / 10 }
                group.leave()
            }
        }

        group.enter()
        queryLatestQuantity(identifier: .restingHeartRate, unit: bpmUnit, since: since, now: now) { val in
            DispatchQueue.main.async {
                if let val { block["resting_hr_bpm"] = (val * 10).rounded() / 10 }
                group.leave()
            }
        }

        group.enter()
        queryLatestQuantity(identifier: .respiratoryRate, unit: bpmUnit, since: since, now: now) { val in
            DispatchQueue.main.async {
                if let val { block["respiratory_rate_bpm"] = (val * 10).rounded() / 10 }
                group.leave()
            }
        }

        if #available(iOS 16.0, *) {
            group.enter()
            queryLatestQuantity(identifier: .appleSleepingWristTemperature, unit: .degreeCelsius(), since: since, now: now) { val in
                DispatchQueue.main.async {
                    if let val { block["wrist_temp_c"] = (val * 100).rounded() / 100 }
                    group.leave()
                }
            }
        }

        group.notify(queue: .main) {
            completion(block.isEmpty ? nil : block)
        }
    }

    // MARK: - 4. Headphone Audio Exposure (>=85 dB over 15m or new exposure event, 3h cooldown)

    private func queryAudioExposure(now: Date, lastEventUUID: String?, completion: @escaping ([String: Any]?, String?) -> Void) {
        let start = now.addingTimeInterval(-15 * 60)
        let predicate = HKQuery.predicateForSamples(withStart: start, end: now, options: [])
        let group = DispatchGroup()
        var avgDb: Double?
        var newEvent: HKCategorySample?

        if let audioType = HKObjectType.quantityType(forIdentifier: .headphoneAudioExposure) {
            group.enter()
            let avgQ = HKStatisticsQuery(quantityType: audioType, quantitySamplePredicate: predicate, options: .discreteAverage) {
                _, stats, _ in
                let value = stats?.averageQuantity()?.doubleValue(for: Self.dbUnit)
                DispatchQueue.main.async {
                    if let avg = value, avg.isFinite {
                        avgDb = (avg * 10).rounded() / 10
                    }
                    group.leave()
                }
            }
            store.execute(avgQ)
        }

        if let eventType = HKObjectType.categoryType(forIdentifier: .headphoneAudioExposureEvent) {
            group.enter()
            let sort = NSSortDescriptor(key: HKSampleSortIdentifierEndDate, ascending: false)
            let evQ = HKSampleQuery(sampleType: eventType, predicate: predicate, limit: 1, sortDescriptors: [sort]) {
                _, samples, _ in
                let candidate = samples?.first as? HKCategorySample
                DispatchQueue.main.async {
                    if let sample = candidate, sample.uuid.uuidString != lastEventUUID {
                        newEvent = sample
                    }
                    group.leave()
                }
            }
            store.execute(evQ)
        }

        group.notify(queue: .main) {
            let loud = (avgDb ?? 0) >= 85.0
            guard loud || newEvent != nil else {
                completion(nil, nil)
                return
            }
            var block: [String: Any] = ["ts": now.timeIntervalSince1970]
            if let avgDb { block["avg_db_15m"] = avgDb }
            if let ev = newEvent {
                block["event"] = true
                if let level = ev.metadata?[HKMetadataKeyAudioExposureLevel] as? HKQuantity {
                    let db = level.doubleValue(for: Self.dbUnit)
                    if db.isFinite { block["event_db"] = (db * 10).rounded() / 10 }
                }
            }
            completion(block, newEvent?.uuid.uuidString)
        }
    }

    // MARK: - CoreMotion Fallback Queries (Free Apple ID / No HealthKit Entitlement)

    private func queryActivityFallback(now: Date, uptime: TimeInterval, completion: @escaping ([String: Any]?, Int) -> Void) {
        let today = Self.dayKey(now)
        let sameDay = today == lastActivityDay
        if sameDay && uptime - lastActivitySentAt < 1200 {
            completion(nil, lastStepsSent)
            return
        }
        let dayStart = Calendar.current.startOfDay(for: now)
        pedometer.queryPedometerData(from: dayStart, to: now) { [weak self] data, error in
            DispatchQueue.main.async {
                guard let self else { completion(nil, 0); return }
                if error != nil {
                    let st = CMPedometer.authorizationStatus()
                    if st == .denied || st == .restricted {
                        self.stop()
                        self.onUnavailable?(L("health.motion_denied"))
                    }
                    completion(nil, self.lastStepsSent)
                    return
                }
                guard let data else {
                    completion(nil, self.lastStepsSent)
                    return
                }
                let steps = data.numberOfSteps.intValue
                let baselineSteps = sameDay && steps >= self.lastStepsSent ? self.lastStepsSent : 0
                let delta = steps - baselineSteps
                let firstOfDay = !sameDay && steps >= 500
                guard firstOfDay || delta >= 1000 else {
                    completion(nil, steps)
                    return
                }
                var block: [String: Any] = ["steps": steps]
                if let dist = data.distance?.doubleValue, dist > 0 {
                    block["distance_m"] = Int(dist.rounded())
                }
                completion(block, steps)
            }
        }
    }

    private func querySleepFallback(now: Date, lastNightKey: String, completion: @escaping ([String: Any]?) -> Void) {
        guard CMMotionActivityManager.isActivityAvailable() else {
            completion(nil)
            return
        }
        let auth = CMMotionActivityManager.authorizationStatus()
        guard auth != .denied && auth != .restricted else {
            completion(nil)
            return
        }
        let queryStart = now.addingTimeInterval(-20 * 3600)
        activityManager.queryActivityStarting(from: queryStart, to: now, to: motionQueue) { activities, error in
            guard error == nil, let items = activities, !items.isEmpty else {
                completion(nil)
                return
            }
            let sorted = items.sorted { $0.startDate < $1.startDate }
            var stillRuns: [(Date, Date)] = []
            var runStart: Date?
            var runEnd: Date?

            for i in 0..<sorted.count {
                let item = sorted[i]
                let segStart = max(item.startDate, queryStart)
                let nextStart = i + 1 < sorted.count ? sorted[i + 1].startDate : now
                let segEnd = min(nextStart, now)
                guard segEnd > segStart else { continue }
                let isStill = item.stationary && !item.walking && !item.running && !item.automotive && !item.cycling
                if isStill {
                    if runStart == nil { runStart = segStart }
                    runEnd = segEnd
                } else if let s = runStart, let e = runEnd {
                    stillRuns.append((s, e))
                    runStart = nil
                    runEnd = nil
                }
            }
            if let s = runStart, let e = runEnd {
                stillRuns.append((s, e))
            }

            let windows = SleepSchedule.shared.recentSleepWindows(around: now)
            var bestStart: Date?
            var bestEnd: Date?
            var bestDuration: TimeInterval = 0

            if !windows.isEmpty {
                for (s, e) in stillRuns {
                    for (winStart, winEnd) in windows {
                        let cs = max(s, winStart)
                        let ce = min(e, winEnd)
                        let dur = ce.timeIntervalSince(cs)
                        if dur >= 3 * 3600 && now.timeIntervalSince(ce) <= 18 * 3600 && dur > bestDuration {
                            bestDuration = dur
                            bestStart = cs
                            bestEnd = ce
                        }
                    }
                }
            } else {
                // No synced or learned sleep schedule yet: accept the longest continuous stationary rest bout (>= 3h) ending within 18h.
                for (s, e) in stillRuns {
                    let dur = e.timeIntervalSince(s)
                    if dur >= 3 * 3600 && now.timeIntervalSince(e) <= 18 * 3600 && dur > bestDuration {
                        bestDuration = dur
                        bestStart = s
                        bestEnd = e
                    }
                }
            }

            guard let bedStart = bestStart, let wakeDate = bestEnd else {
                completion(nil)
                return
            }
            let nightKey = Self.dayKey(wakeDate)
            if nightKey == lastNightKey {
                completion(nil)
                return
            }
            let block: [String: Any] = [
                "night_key": nightKey,
                "bed_start_ts": bedStart.timeIntervalSince1970,
                "wake_ts": wakeDate.timeIntervalSince1970,
                "in_bed_min": Int((bestDuration / 60).rounded()),
            ]
            completion(block)
        }
    }

    // MARK: - Helpers

    private func rememberWorkout(_ uuid: String) {
        reportedWorkouts.append(uuid)
        if reportedWorkouts.count > 20 {
            reportedWorkouts.removeFirst(reportedWorkouts.count - 20)
        }
        UserDefaults.standard.set(reportedWorkouts, forKey: Self.workoutUUIDsDefaultsKey)
    }

    private static func dayKey(_ date: Date) -> String {
        let comps = Calendar.current.dateComponents([.year, .month, .day], from: date)
        return String(format: "%04d-%02d-%02d", comps.year ?? 0, comps.month ?? 0, comps.day ?? 0)
    }

    private static func workoutKindName(_ type: HKWorkoutActivityType) -> String {
        switch type {
        case .running: return "running"
        case .walking: return "walking"
        case .cycling: return "cycling"
        case .swimming: return "swimming"
        case .traditionalStrengthTraining, .functionalStrengthTraining: return "strength"
        case .yoga, .pilates: return "yoga"
        case .highIntensityIntervalTraining: return "hiit"
        case .hiking: return "hiking"
        case .badminton, .basketball, .tableTennis, .tennis, .soccer: return "ball_sport"
        default: return "workout"
        }
    }
}
