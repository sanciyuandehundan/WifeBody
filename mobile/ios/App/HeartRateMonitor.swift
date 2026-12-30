import AVFoundation
import Foundation
import HealthKit
import WifeLink

struct HeartRateReading {
    let source: String
    let bpm: Double
    let baselineBpm: Double
    let deltaBpm: Double
    let trend: String
    let quality: String
    let tsMs: Int64
}

/// HealthKit heart-rate monitor: starts an iOS 26+ .mindAndBody HKWorkoutSession only while
/// Bluetooth audio headphones are connected to wake optical sensors, ends and discards immediately on disconnect (zero ring pollution).
/// Fails closed on HealthKit unavailability, denial, or authorization error.
final class HeartRateMonitor {
    private static let bpmUnit = HKUnit.count().unitDivided(by: .minute())

    var onReading: ((HeartRateReading) -> Void)?
    var onUnavailable: ((String) -> Void)?

    private let store = HKHealthStore()
    private var active = false
    private var authorizedHRType: HKQuantityType?
    private var query: HKAnchoredObjectQuery?
    private var workoutDriver: AnyObject?
    private var routeObserver: NSObjectProtocol?

    private var baseline: Double?
    private var recent: [Double] = []
    private var lastSentAt: TimeInterval = -100
    private var lastSentBpm: Double?

    deinit { stop() }

    func setActive(_ on: Bool) {
        if on { start() } else { stop() }
    }

    func start() {
        guard !active else { return }
        active = true
        guard HKHealthStore.isHealthDataAvailable(),
              let hrType = HKQuantityType.quantityType(forIdentifier: .heartRate) else {
            stop()
            onUnavailable?(L("health.unavailable"))
            return
        }
        let read: Set<HKObjectType> = [hrType]
        let share: Set<HKSampleType> = [HKObjectType.workoutType()]
        store.requestAuthorization(toShare: share, read: read) { [weak self] granted, error in
            DispatchQueue.main.async {
                guard let self, self.active else { return }
                if granted && error == nil {
                    self.startHealthKit(hrType: hrType)
                } else {
                    self.stop()
                    self.onUnavailable?(L("health.unavailable"))
                }
            }
        }
    }

    func stop() {
        active = false
        authorizedHRType = nil
        if let routeObserver {
            NotificationCenter.default.removeObserver(routeObserver)
            self.routeObserver = nil
        }
        if let query {
            store.stop(query)
            self.query = nil
        }
        stopWorkoutDriver()
        baseline = nil
        recent.removeAll()
        lastSentAt = -100
        lastSentBpm = nil
    }

    // MARK: - HealthKit

    private func startHealthKit(hrType: HKQuantityType) {
        authorizedHRType = hrType
        let predicate = HKQuery.predicateForSamples(withStart: Date(), end: nil, options: .strictStartDate)
        let anchored = HKAnchoredObjectQuery(type: hrType, predicate: predicate, anchor: nil, limit: HKObjectQueryNoLimit) {
            [weak self] _, samples, _, _, _ in
            self?.consume(samples: samples)
        }
        anchored.updateHandler = { [weak self] _, samples, _, _, _ in
            self?.consume(samples: samples)
        }
        query = anchored
        store.execute(anchored)

        if routeObserver == nil {
            routeObserver = NotificationCenter.default.addObserver(
                forName: AVAudioSession.routeChangeNotification, object: nil, queue: .main
            ) { [weak self] _ in
                self?.syncWorkoutDriverWithHeadphones()
            }
        }
        syncWorkoutDriverWithHeadphones()
    }

    private func syncWorkoutDriverWithHeadphones() {
        guard active, let hrType = authorizedHRType else {
            stopWorkoutDriver()
            return
        }
        guard PhoneAudio.shared.hasBluetoothHeadphones else {
            stopWorkoutDriver()
            return
        }
        #if compiler(>=6.2)
        if #available(iOS 26.0, *), workoutDriver == nil {
            let driver = WorkoutDriver(store: store, hrType: hrType) { [weak self] bpm, tsMs in
                DispatchQueue.main.async {
                    guard let self, self.active else { return }
                    self.ingest(bpm: bpm, source: "bluetooth_audio_healthkit", quality: "good", tsMs: tsMs)
                }
            }
            driver.start()
            workoutDriver = driver
        }
        #endif
    }

    private func stopWorkoutDriver() {
        #if compiler(>=6.2)
        if #available(iOS 26.0, *), let driver = workoutDriver as? WorkoutDriver {
            driver.stop()
        }
        #endif
        workoutDriver = nil
    }

    private func consume(samples: [HKSample]?) {
        guard let quantities = samples as? [HKQuantitySample], let latest = quantities.last else { return }
        let bpm = latest.quantity.doubleValue(for: Self.bpmUnit)
        let isExternalDevice = latest.device != nil && latest.device != HKDevice.local()
        let tsMs = Int64(latest.endDate.timeIntervalSince1970 * 1000)
        DispatchQueue.main.async { [weak self] in
            guard let self, self.active else { return }
            let source: String
            if PhoneAudio.shared.hasBluetoothHeadphones && self.workoutDriver != nil {
                source = "bluetooth_audio_healthkit"
            } else if isExternalDevice {
                source = "wearable_healthkit"
            } else {
                source = "healthkit"
            }
            self.ingest(bpm: bpm, source: source, quality: "good", tsMs: tsMs)
        }
    }

    // MARK: - Baseline, trend, and throttle (15 s or |delta| >= 8 bpm)

    private func ingest(bpm raw: Double, source: String, quality: String, tsMs: Int64) {
        guard quality == "good", (30.0...240.0).contains(raw) else { return }
        let bpm = (raw * 10).rounded() / 10
        if let base = baseline {
            if abs(bpm - base) < 20 { baseline = base * 0.96 + bpm * 0.04 }
        } else {
            baseline = bpm
        }
        let base = ((baseline ?? bpm) * 10).rounded() / 10
        let delta = ((bpm - base) * 10).rounded() / 10

        let trend: String
        if recent.count >= 2 {
            let avg = recent.reduce(0, +) / Double(recent.count)
            trend = bpm - avg >= 3.0 ? "rising" : (bpm - avg <= -3.0 ? "falling" : "steady")
        } else {
            trend = "steady"
        }
        recent.append(bpm)
        if recent.count > 4 { recent.removeFirst() }

        let now = ProcessInfo.processInfo.systemUptime
        let shouldSend = lastSentBpm == nil
            || now - lastSentAt >= 15.0
            || abs(bpm - (lastSentBpm ?? bpm)) >= 8.0
        guard shouldSend else { return }
        lastSentAt = now
        lastSentBpm = bpm
        onReading?(HeartRateReading(
            source: source,
            bpm: bpm,
            baselineBpm: base,
            deltaBpm: delta,
            trend: trend,
            quality: quality,
            tsMs: tsMs
        ))
    }
}

#if compiler(>=6.2)
@available(iOS 26.0, *)
private final class WorkoutDriver: NSObject, HKWorkoutSessionDelegate, HKLiveWorkoutBuilderDelegate {
    private static let bpmUnit = HKUnit.count().unitDivided(by: .minute())

    private let store: HKHealthStore
    private let hrType: HKQuantityType
    private let onSample: (Double, Int64) -> Void
    private var session: HKWorkoutSession?
    private var builder: HKLiveWorkoutBuilder?

    init(store: HKHealthStore, hrType: HKQuantityType, onSample: @escaping (Double, Int64) -> Void) {
        self.store = store
        self.hrType = hrType
        self.onSample = onSample
        super.init()
    }

    func start() {
        let config = HKWorkoutConfiguration()
        config.activityType = .mindAndBody
        config.locationType = .indoor
        guard let session = try? HKWorkoutSession(healthStore: store, configuration: config) else { return }
        let builder = session.associatedWorkoutBuilder()
        builder.dataSource = HKLiveWorkoutDataSource(healthStore: store, workoutConfiguration: config)
        session.delegate = self
        builder.delegate = self
        let now = Date()
        session.startActivity(with: now)
        builder.beginCollection(withStart: now) { _, _ in }
        self.session = session
        self.builder = builder
    }

    func stop() {
        let activeSession = session
        let activeBuilder = builder
        builder?.delegate = nil
        session?.delegate = nil
        builder = nil
        session = nil
        activeSession?.end()
        if let activeBuilder {
            activeBuilder.endCollection(withEnd: Date()) { _, _ in
                activeBuilder.discardWorkout()
            }
        }
    }

    func workoutSession(_ workoutSession: HKWorkoutSession, didChangeTo toState: HKWorkoutSessionState,
                        from fromState: HKWorkoutSessionState, date: Date) {}

    func workoutSession(_ workoutSession: HKWorkoutSession, didFailWithError error: Error) {
        DispatchQueue.main.async { [weak self] in self?.stop() }
    }

    func workoutBuilder(_ workoutBuilder: HKLiveWorkoutBuilder, didCollectDataOf collectedTypes: Set<HKSampleType>) {
        guard collectedTypes.contains(hrType),
              let quantity = workoutBuilder.statistics(for: hrType)?.mostRecentQuantity() else { return }
        let bpm = quantity.doubleValue(for: Self.bpmUnit)
        onSample(bpm, Crypto.now())
    }

    func workoutBuilderDidCollectEvent(_ workoutBuilder: HKLiveWorkoutBuilder) {}
}
#endif
