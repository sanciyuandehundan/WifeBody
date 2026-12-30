import CoreLocation
import Foundation
import WifeLocale

/// Accuracy-aware location, visit, significant-change, and home-geofence monitor (CoreLocation + CLGeocoder).
/// - Respects dual-gate privacy: never requests permission, starts updates, or sends data while disabled.
/// - Supports optional Always authorization + `CLCircularRegion` home geofence + `startMonitoringVisits()` +
///   `startMonitoringSignificantLocationChanges()` for low-power background arrival/departure awareness.
final class LocationMonitor: NSObject, CLLocationManagerDelegate {
    private static let homeRegionIdentifier = "io.wife.mobile.home_geofence"

    var onLocation: (([String: Any]) -> Void)?
    var onUnavailable: ((String) -> Void)?

    /// Configurable gating thresholds scaled dynamically by `CLLocation.horizontalAccuracy`.
    var geocodeDistanceMeters: CLLocationDistance = 250.0
    var geocodeIntervalSecs: TimeInterval = 300.0
    var minDisplacementMeters: CLLocationDistance = 25.0
    var minEmitIntervalSecs: TimeInterval = 20.0
    var preferredLocale: Locale = LocaleResolver.locale(forHostUiLang: L10n.currentHostUiLang())
    var requestAlwaysForGeofence: Bool = true

    private let manager = CLLocationManager()
    private let geocoder = CLGeocoder()

    private var active = false
    private var updating = false
    private var monitoringBackground = false
    private var homeRegion: CLCircularRegion?
    private var generation = 0
    private var latestSample = Date.distantPast

    private var lastGeocodedLocation: CLLocation?
    private var lastGeocodedAt: Date?
    private var cachedCity = ""
    private var cachedDistrict = ""
    private var cachedAdminArea = ""
    private var cachedCountry = ""

    private var latestPayload: [String: Any]?
    private var lastEmittedLocation: CLLocation?
    private var lastEmittedCity = ""
    private var lastEmittedDistrict = ""
    private var lastEmittedAt: Date?

    override init() {
        super.init()
        manager.desiredAccuracy = kCLLocationAccuracyHundredMeters
        manager.distanceFilter = 200.0
        manager.pausesLocationUpdatesAutomatically = true
        manager.delegate = self
    }

    deinit {
        stop()
    }

    func setHostUiLang(_ raw: String?) {
        preferredLocale = LocaleResolver.locale(forHostUiLang: raw)
    }

    func configure(
        homeLat: Double?,
        homeLon: Double?,
        homeRadiusM: Double = 250.0,
        localeIdentifier: String? = nil,
        geocodeIntervalSecs: TimeInterval? = nil,
        minDisplacementMeters: CLLocationDistance? = nil,
        minEmitIntervalSecs: TimeInterval? = nil
    ) {
        if let localeIdentifier, !localeIdentifier.isEmpty {
            preferredLocale = LocaleResolver.locale(forHostUiLang: localeIdentifier)
        }
        if let geocodeIntervalSecs, geocodeIntervalSecs >= 30 {
            self.geocodeIntervalSecs = geocodeIntervalSecs
        }
        if let minDisplacementMeters, minDisplacementMeters >= 5 {
            self.minDisplacementMeters = minDisplacementMeters
        }
        if let minEmitIntervalSecs, minEmitIntervalSecs >= 5 {
            self.minEmitIntervalSecs = minEmitIntervalSecs
        }
        if let lat = homeLat, let lon = homeLon {
            setHomeGeofence(lat: lat, lon: lon, radiusM: homeRadiusM)
        }
    }

    func setHomeGeofence(lat: Double, lon: Double, radiusM: Double = 250.0) {
        let coord = CLLocationCoordinate2D(latitude: lat, longitude: lon)
        guard CLLocationCoordinate2DIsValid(coord) else { return }
        let clampedRadius = max(50.0, min(radiusM, manager.maximumRegionMonitoringDistance))
        let region = CLCircularRegion(center: coord, radius: clampedRadius, identifier: Self.homeRegionIdentifier)
        region.notifyOnEntry = true
        region.notifyOnExit = true
        if let prev = homeRegion {
            manager.stopMonitoring(for: prev)
        }
        homeRegion = region
        if active && (manager.authorizationStatus == .authorizedAlways || manager.authorizationStatus == .authorizedWhenInUse) {
            if CLLocationManager.isMonitoringAvailable(for: CLCircularRegion.self) {
                manager.startMonitoring(for: region)
                manager.requestState(for: region)
            }
        }
    }

    func setActive(_ on: Bool) {
        if on { start() } else { stop() }
    }

    func start() {
        guard !active else { return }
        active = true
        handleAuthorizationStatus(manager.authorizationStatus)
    }

    func stop() {
        active = false
        if updating {
            manager.stopUpdatingLocation()
            updating = false
        }
        if monitoringBackground {
            manager.stopMonitoringVisits()
            manager.stopMonitoringSignificantLocationChanges()
            monitoringBackground = false
        }
        if let prev = homeRegion {
            manager.stopMonitoring(for: prev)
        }
        generation += 1
        geocoder.cancelGeocode()
    }

    func clearLatest() {
        latestPayload = nil
        lastEmittedLocation = nil
        lastEmittedCity = ""
        lastEmittedDistrict = ""
        lastEmittedAt = nil
    }

    /// Re-emit the latest cached location immediately after connecting to the home PC or enabling the gate.
    func reportLatestIfAvailable() {
        guard active, let payload = latestPayload, let sample = payload["sampled_at"] as? Double,
              Date().timeIntervalSince1970 - sample < 86400 else { return }
        onLocation?(payload)
    }

    private func handleAuthorizationStatus(_ status: CLAuthorizationStatus) {
        guard active else { return }
        switch status {
        case .notDetermined:
            manager.requestWhenInUseAuthorization()
        case .authorizedWhenInUse:
            startLocationUpdates(allowBackground: false)
            if requestAlwaysForGeofence {
                manager.requestAlwaysAuthorization()
            }
        case .authorizedAlways:
            startLocationUpdates(allowBackground: true)
        case .denied, .restricted:
            stop()
            onUnavailable?(L("location.denied"))
        @unknown default:
            break
        }
    }

    private func startLocationUpdates(allowBackground: Bool) {
        if !updating {
            updating = true
            manager.requestLocation()
            manager.startUpdatingLocation()
        }
        if allowBackground && !monitoringBackground {
            monitoringBackground = true
            manager.allowsBackgroundLocationUpdates = true
            manager.startMonitoringVisits()
            if CLLocationManager.significantLocationChangeMonitoringAvailable() {
                manager.startMonitoringSignificantLocationChanges()
            }
        }
        if let region = homeRegion, CLLocationManager.isMonitoringAvailable(for: CLCircularRegion.self) {
            manager.startMonitoring(for: region)
            manager.requestState(for: region)
        }
    }

    // MARK: - CLLocationManagerDelegate

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        DispatchQueue.main.async { [weak self] in
            guard let self, self.active else { return }
            self.handleAuthorizationStatus(manager.authorizationStatus)
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard let loc = locations.last,
              loc.horizontalAccuracy >= 0,
              CLLocationCoordinate2DIsValid(loc.coordinate) else { return }
        DispatchQueue.main.async { [weak self] in
            self?.handleLocation(loc)
        }
    }

    func locationManager(_ manager: CLLocationManager, didEnterRegion region: CLRegion) {
        guard active, region.identifier == Self.homeRegionIdentifier else { return }
        DispatchQueue.main.async { [weak self] in
            self?.emitGeofenceEvent("arrived_home")
        }
    }

    func locationManager(_ manager: CLLocationManager, didExitRegion region: CLRegion) {
        guard active, region.identifier == Self.homeRegionIdentifier else { return }
        DispatchQueue.main.async { [weak self] in
            self?.emitGeofenceEvent("left_home")
        }
    }

    func locationManager(_ manager: CLLocationManager, didVisit visit: CLVisit) {
        guard active, CLLocationCoordinate2DIsValid(visit.coordinate) else { return }
        let loc = CLLocation(
            coordinate: visit.coordinate,
            altitude: 0,
            horizontalAccuracy: max(0, visit.horizontalAccuracy),
            verticalAccuracy: -1,
            timestamp: Date()
        )
        DispatchQueue.main.async { [weak self] in
            guard let self, self.active else { return }
            var payload = self.makePayload(for: loc)
            payload["event"] = visit.departureDate == Date.distantFuture ? "visit_arrived" : "visit_departed"
            self.onLocation?(payload)
        }
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        let code = (error as? CLError)?.code
        DispatchQueue.main.async { [weak self] in
            guard let self, self.active else { return }
            if code == .denied {
                self.stop()
                self.onUnavailable?(L("location.denied"))
            }
        }
    }

    private func emitGeofenceEvent(_ event: String) {
        let loc = manager.location ?? lastEmittedLocation
        var payload: [String: Any]
        if let loc {
            payload = makePayload(for: loc)
        } else if let homeRegion {
            payload = [
                "lat": (homeRegion.center.latitude * 10000.0).rounded() / 10000.0,
                "lon": (homeRegion.center.longitude * 10000.0).rounded() / 10000.0,
                "city": cachedCity,
                "district": cachedDistrict,
                "admin_area": cachedAdminArea,
                "country": cachedCountry,
                "source": "iphone_geofence",
                "sampled_at": Date().timeIntervalSince1970,
            ]
        } else {
            return
        }
        payload["event"] = event
        latestPayload = payload
        onLocation?(payload)
    }

    // MARK: - Accuracy-Driven Throttled Reverse Geocoding & Emit

    private func handleLocation(_ loc: CLLocation) {
        guard active else { return }
        let now = Date()
        guard loc.timestamp > latestSample, (-60.0...86400.0).contains(now.timeIntervalSince(loc.timestamp)) else { return }
        latestSample = loc.timestamp
        generation += 1
        let request = generation
        if geocoder.isGeocoding { geocoder.cancelGeocode() }
        let effectiveGeocodeDist = max(geocodeDistanceMeters, loc.horizontalAccuracy * 1.5)
        let movedFar: Bool
        if let prev = lastGeocodedLocation {
            movedFar = loc.distance(from: prev) >= effectiveGeocodeDist
        } else {
            movedFar = true
        }
        let expired: Bool
        if let lastAt = lastGeocodedAt {
            expired = now.timeIntervalSince(lastAt) >= geocodeIntervalSecs
        } else {
            expired = true
        }
        let needsGeocode = movedFar || expired || cachedCity.isEmpty

        if needsGeocode {
            geocoder.reverseGeocodeLocation(loc, preferredLocale: preferredLocale) { [weak self] placemarks, _ in
                DispatchQueue.main.async {
                    guard let self else { return }
                    guard self.generation == request, self.active else { return }
                    if let place = placemarks?.first {
                        let adminArea = (place.administrativeArea ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                        let rawCity = (place.locality ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                        self.cachedAdminArea = adminArea
                        self.cachedCity = rawCity.isEmpty ? adminArea : rawCity
                        self.cachedDistrict = (place.subLocality ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                        self.cachedCountry = (place.country ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                        self.lastGeocodedLocation = loc
                        self.lastGeocodedAt = Date()
                    }
                    self.publish(loc)
                }
            }
        } else {
            publish(loc)
        }
    }

    private func publish(_ loc: CLLocation) {
        let now = Date()
        let effectiveMinMove = max(minDisplacementMeters, loc.horizontalAccuracy * 0.75)
        if let prevLoc = lastEmittedLocation,
           let prevAt = lastEmittedAt,
           loc.distance(from: prevLoc) < effectiveMinMove,
           cachedCity == lastEmittedCity,
           cachedDistrict == lastEmittedDistrict,
           now.timeIntervalSince(prevAt) < minEmitIntervalSecs {
            return
        }
        let payload = makePayload(for: loc)
        latestPayload = payload
        lastEmittedLocation = loc
        lastEmittedCity = cachedCity
        lastEmittedDistrict = cachedDistrict
        lastEmittedAt = now
        onLocation?(payload)
    }

    private func makePayload(for loc: CLLocation) -> [String: Any] {
        let lat = (loc.coordinate.latitude * 10000.0).rounded() / 10000.0
        let lon = (loc.coordinate.longitude * 10000.0).rounded() / 10000.0
        let accuracy = (max(0.0, loc.horizontalAccuracy) * 10.0).rounded() / 10.0
        return [
            "lat": lat,
            "lon": lon,
            "city": cachedCity,
            "district": cachedDistrict,
            "admin_area": cachedAdminArea,
            "country": cachedCountry,
            "accuracy_m": accuracy,
            "source": "iphone_gps",
            "sampled_at": loc.timestamp.timeIntervalSince1970,
        ]
    }
}
