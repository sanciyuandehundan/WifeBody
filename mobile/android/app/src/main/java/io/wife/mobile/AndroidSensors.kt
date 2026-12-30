package io.wife.mobile

import android.Manifest
import android.annotation.SuppressLint
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.health.connect.HealthConnectManager
import android.health.connect.ReadRecordsRequestUsingFilters
import android.health.connect.TimeInstantRangeFilter
import android.health.connect.datatypes.HeartRateRecord
import android.health.connect.datatypes.HeartRateVariabilityRmssdRecord
import android.health.connect.datatypes.SleepSessionRecord
import android.location.Geocoder
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.media.AudioManager
import android.media.Spatializer
import android.media.session.MediaSession
import android.media.session.PlaybackState
import android.os.BatteryManager
import android.os.Build
import android.os.Looper
import android.os.PowerManager
import android.util.Log
import android.view.HapticFeedbackConstants
import android.view.View
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.round
import kotlin.math.sqrt

/**
 * Native Android sensor, OS-presence, Health Connect, spatial-audio, geofence, and headset
 * MediaSession collector hub. Strictly gated by user settings toggles and pushes real telemetry
 * to the paired PC host over the active encrypted session.
 */
class AndroidSensors(
    private val context: Context,
    private val scope: CoroutineScope,
    private val sendTelemetry: (JSONObject) -> Unit,
    private val onHeadsetToggleVoice: () -> Unit,
    private val onHeadsetWake: () -> Unit,
    private val onHeadsetMute: () -> Unit,
) : SensorEventListener {

    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
    private val locationManager = context.getSystemService(Context.LOCATION_SERVICE) as? LocationManager
    private val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
    private val notificationManager = context.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager
    private val powerManager = context.getSystemService(Context.POWER_SERVICE) as? PowerManager

    private var spatialEnabled = true
    private var hapticsEnabled = true
    private var sleepEnabled = false
    private var heartRateEnabled = false
    private var stepsEnabled = false
    private var deviceStateEnabled = false
    private var locationEnabled = false

    private var headTrackerActive = false
    private var stepCounterActive = false
    private var gravityActive = false
    private var deviceReceiverRegistered = false
    private var locationActive = false
    private var healthJob: Job? = null
    private var mediaSession: MediaSession? = null
    private var spatializerListener: Any? = null
    private var proximityPendingIntent: PendingIntent? = null

    private var lastHeadPoseEmitMs = 0L
    private var stepBaseline: Float? = null
    private var lastReportedSteps = 0
    private var lastStepEmitMs = 0L

    private var faceDown = false
    private var faceUp = false
    private var flatSinceMs = 0L
    private var screenOff = false
    private var charging = false
    private var batteryPct = -1
    private var dndActive = false
    private var spatializerAvailable = false
    private var spatializerHeadTrackerAvailable = false

    private var lastSleepNightKey = ""
    private var lastHrSampleEpochMs = 0L
    private var lastLocation: Location? = null
    private var lastLocationEmitMs = 0L
    @Volatile private var geocoderLocale: Locale = HostLocale.resolvedLocale(HostLocale.loadPersisted(context))
    private var homeGeofenceLat: Double? = null
    private var homeGeofenceLon: Double? = null
    private var homeGeofenceRadiusM: Float = 250f

    private val deviceReceiver = object : BroadcastReceiver() {
        override fun onReceive(ctx: Context, intent: Intent) {
            when (intent.action) {
                Intent.ACTION_SCREEN_OFF -> {
                    screenOff = true
                    emitDeviceState()
                }
                Intent.ACTION_SCREEN_ON, Intent.ACTION_USER_PRESENT -> {
                    screenOff = false
                    emitDeviceState()
                }
                Intent.ACTION_BATTERY_CHANGED -> {
                    val status = intent.getIntExtra(BatteryManager.EXTRA_STATUS, -1)
                    val nowCharging = status == BatteryManager.BATTERY_STATUS_CHARGING ||
                        status == BatteryManager.BATTERY_STATUS_FULL
                    val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
                    val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, 100).coerceAtLeast(1)
                    val pct = if (level >= 0) ((level * 100f) / scale).toInt().coerceIn(0, 100) else -1
                    val changed = nowCharging != charging || (pct >= 0 && abs(pct - batteryPct) >= 5)
                    charging = nowCharging
                    if (pct >= 0) batteryPct = pct
                    if (changed) emitDeviceState()
                }
                NotificationManager.ACTION_INTERRUPTION_FILTER_CHANGED -> {
                    val filter = notificationManager?.currentInterruptionFilter
                        ?: NotificationManager.INTERRUPTION_FILTER_ALL
                    val nowDnd = filter != NotificationManager.INTERRUPTION_FILTER_ALL &&
                        filter != NotificationManager.INTERRUPTION_FILTER_UNKNOWN
                    if (nowDnd != dndActive) {
                        dndActive = nowDnd
                        emitDeviceState()
                    }
                }
                ACTION_HOME_GEOFENCE -> {
                    val entering = intent.getBooleanExtra(LocationManager.KEY_PROXIMITY_ENTERING, false)
                    emitGeofenceEvent(if (entering) "arrived_home" else "left_home")
                }
            }
        }
    }

    private val locationListener = LocationListener { loc ->
        handleLocationUpdate(loc)
    }

    fun startMediaSession() {
        if (mediaSession != null) return
        val session = MediaSession(context, "WifeHeadsetControl").apply {
            setCallback(object : MediaSession.Callback() {
                override fun onPlay() {
                    onHeadsetWake()
                }

                override fun onPause() {
                    onHeadsetMute()
                }

                override fun onStop() {
                    onHeadsetMute()
                }

                override fun onMediaButtonEvent(mediaButtonIntent: Intent): Boolean {
                    onHeadsetToggleVoice()
                    return true
                }
            })
            val state = PlaybackState.Builder()
                .setActions(
                    PlaybackState.ACTION_PLAY or
                        PlaybackState.ACTION_PAUSE or
                        PlaybackState.ACTION_PLAY_PAUSE or
                        PlaybackState.ACTION_STOP,
                )
                .setState(PlaybackState.STATE_PAUSED, 0L, 1.0f)
                .build()
            setPlaybackState(state)
            isActive = true
        }
        mediaSession = session
    }

    data class SensorConfig(
        val spatialAudio: Boolean,
        val haptics: Boolean,
        val sleep: Boolean,
        val heartRate: Boolean,
        val steps: Boolean,
        val deviceState: Boolean,
        val location: Boolean,
    )

    fun configure(config: SensorConfig) {
        spatialEnabled = config.spatialAudio
        hapticsEnabled = config.haptics
        sleepEnabled = config.sleep
        heartRateEnabled = config.heartRate
        stepsEnabled = config.steps
        deviceStateEnabled = config.deviceState
        locationEnabled = config.location

        startMediaSession()
        syncSpatializerAndHeadTracker()
        syncStepCounter()
        syncGravityPosture()
        syncDeviceReceiver()
        syncLocation()
        syncHealthConnectLoop()
    }

    fun stopAll() {
        unregisterAllSensors()
        stopDeviceReceiver()
        stopLocation()
        healthJob?.cancel()
        healthJob = null
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S_V2) {
            val sp = audioManager?.spatializer
            val listener = spatializerListener as? Spatializer.OnSpatializerStateChangedListener
            if (sp != null && listener != null) {
                runCatching { sp.removeOnSpatializerStateChangedListener(listener) }
                    .onFailure { Log.w(TAG, "Failed to remove spatializer listener", it) }
            }
            spatializerListener = null
        }
        mediaSession?.isActive = false
        mediaSession?.release()
        mediaSession = null
    }

    fun playHaptic(strong: Boolean = false, view: View? = null) {
        if (!hapticsEnabled) return
        val flag = if (strong) {
            HapticFeedbackConstants.LONG_PRESS
        } else {
            HapticFeedbackConstants.KEYBOARD_TAP
        }
        view?.performHapticFeedback(flag)
    }

    fun setHostUiLang(raw: String?) {
        geocoderLocale = HostLocale.resolvedLocale(raw.orEmpty())
    }

    fun setHomeGeofence(lat: Double, lon: Double, radiusM: Float = 250f) {
        homeGeofenceLat = lat
        homeGeofenceLon = lon
        homeGeofenceRadiusM = radiusM.coerceIn(50f, 5000f)
        if (locationEnabled) {
            registerHomeProximityAlert()
        }
    }

    // --- Spatializer & API 33+ Head Tracker ---

    private fun syncSpatializerAndHeadTracker() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S_V2) {
            val sp = audioManager?.spatializer
            if (sp != null) {
                spatializerAvailable = sp.isAvailable && sp.isEnabled
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    spatializerHeadTrackerAvailable = sp.isHeadTrackerAvailable
                }
                if (spatialEnabled && spatializerListener == null) {
                    val listener = object : Spatializer.OnSpatializerStateChangedListener {
                        override fun onSpatializerEnabledChanged(s: Spatializer, enabled: Boolean) {
                            spatializerAvailable = s.isAvailable && enabled
                            if (spatialEnabled) {
                                emitSpatialState()
                            }
                        }

                        override fun onSpatializerAvailableChanged(s: Spatializer, available: Boolean) {
                            spatializerAvailable = available && s.isEnabled
                            if (spatialEnabled) {
                                emitSpatialState()
                            }
                        }
                    }
                    runCatching {
                        sp.addOnSpatializerStateChangedListener(context.mainExecutor, listener)
                        spatializerListener = listener
                    }.onFailure { Log.w(TAG, "Failed to add spatializer listener", it) }
                } else if (!spatialEnabled && spatializerListener != null) {
                    val listener = spatializerListener as? Spatializer.OnSpatializerStateChangedListener
                    if (listener != null) {
                        runCatching { sp.removeOnSpatializerStateChangedListener(listener) }
                            .onFailure { Log.w(TAG, "Failed to remove spatializer listener", it) }
                    }
                    spatializerListener = null
                }
            }
        }
        val wantHeadTracker = spatialEnabled && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU
        if (wantHeadTracker && !headTrackerActive) {
            val sensor = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                sensorManager?.getDefaultSensor(Sensor.TYPE_HEAD_TRACKER)
            } else {
                null
            }
            if (sensor != null && sensorManager != null) {
                headTrackerActive = sensorManager.registerListener(
                    this,
                    sensor,
                    SensorManager.SENSOR_DELAY_GAME,
                )
            }
        } else if (!wantHeadTracker && headTrackerActive) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                sensorManager?.getDefaultSensor(Sensor.TYPE_HEAD_TRACKER)?.let {
                    sensorManager.unregisterListener(this, it)
                }
            }
            headTrackerActive = false
        }
        if (spatialEnabled) {
            emitSpatialState()
        }
    }

    private fun emitSpatialState() {
        sendTelemetry(
            JSONObject()
                .put("type", "spatial_state")
                .put("enabled", spatialEnabled)
                .put("spatializer_available", spatializerAvailable)
                .put("head_tracker_available", spatializerHeadTrackerAvailable || headTrackerActive)
                .put("ts", System.currentTimeMillis() / 1000.0),
        )
    }

    // --- Step Counter & Bedtime Face-Down Posture ---

    private fun syncStepCounter() {
        val permOk = ContextCompat.checkSelfPermission(context, Manifest.permission.ACTIVITY_RECOGNITION) ==
            PackageManager.PERMISSION_GRANTED
        if (stepsEnabled && permOk && !stepCounterActive) {
            val sensor = sensorManager?.getDefaultSensor(Sensor.TYPE_STEP_COUNTER)
            if (sensor != null && sensorManager != null) {
                stepCounterActive = sensorManager.registerListener(
                    this,
                    sensor,
                    SensorManager.SENSOR_DELAY_NORMAL,
                )
            }
        } else if ((!stepsEnabled || !permOk) && stepCounterActive) {
            sensorManager?.getDefaultSensor(Sensor.TYPE_STEP_COUNTER)?.let {
                sensorManager.unregisterListener(this, it)
            }
            stepCounterActive = false
        }
    }

    private fun syncGravityPosture() {
        val want = deviceStateEnabled || sleepEnabled
        if (want && !gravityActive) {
            val sensor = sensorManager?.getDefaultSensor(Sensor.TYPE_GRAVITY)
                ?: sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
            if (sensor != null && sensorManager != null) {
                gravityActive = sensorManager.registerListener(
                    this,
                    sensor,
                    SensorManager.SENSOR_DELAY_NORMAL,
                )
            }
        } else if (!want && gravityActive) {
            sensorManager?.getDefaultSensor(Sensor.TYPE_GRAVITY)?.let {
                sensorManager.unregisterListener(this, it)
            }
            sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)?.let {
                sensorManager.unregisterListener(this, it)
            }
            gravityActive = false
        }
    }

    private fun unregisterAllSensors() {
        sensorManager?.unregisterListener(this)
        headTrackerActive = false
        stepCounterActive = false
        gravityActive = false
    }

    override fun onSensorChanged(event: SensorEvent) {
        val nowMs = System.currentTimeMillis()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            event.sensor.type == Sensor.TYPE_HEAD_TRACKER &&
            event.values.size >= 3
        ) {
            if (nowMs - lastHeadPoseEmitMs < 50L) return
            lastHeadPoseEmitMs = nowMs
            // Android TYPE_HEAD_TRACKER reports Euler rotation vector (rx, ry, rz) in radians.
            val rx = event.values[0].toDouble()
            val ry = event.values[1].toDouble()
            val rz = event.values[2].toDouble()
            val yawDeg = (rz * 180.0 / Math.PI).toFloat()
            val pitchDeg = (rx * 180.0 / Math.PI).toFloat()
            val rollDeg = (ry * 180.0 / Math.PI).toFloat()
            sendTelemetry(
                JSONObject()
                    .put("type", "head_pose")
                    .put("yaw_deg", round(yawDeg * 10f) / 10f)
                    .put("pitch_deg", round(pitchDeg * 10f) / 10f)
                    .put("roll_deg", round(rollDeg * 10f) / 10f)
                    .put("ts_ms", nowMs),
            )
            return
        }

        if (event.sensor.type == Sensor.TYPE_STEP_COUNTER && event.values.isNotEmpty()) {
            val total = event.values[0]
            if (stepBaseline == null || total < stepBaseline!!) {
                stepBaseline = total
            }
            val steps = max(0, (total - (stepBaseline ?: total)).toInt())
            if (steps - lastReportedSteps >= 250 || (steps > 0 && nowMs - lastStepEmitMs >= 900_000L)) {
                lastReportedSteps = steps
                lastStepEmitMs = nowMs
                sendTelemetry(
                    JSONObject()
                        .put("type", "health")
                        .put("ts", nowMs / 1000.0)
                        .put("activity", JSONObject().put("steps", steps)),
                )
            }
            return
        }

        if ((event.sensor.type == Sensor.TYPE_GRAVITY || event.sensor.type == Sensor.TYPE_ACCELEROMETER) &&
            event.values.size >= 3
        ) {
            val x = event.values[0]
            val y = event.values[1]
            val z = event.values[2]
            val norm = sqrt(x * x + y * y + z * z).coerceAtLeast(0.1f)
            val gz = z / norm
            val nowFaceDown = gz <= -0.88f
            val nowFaceUp = gz >= 0.88f
            if (nowFaceDown != faceDown || nowFaceUp != faceUp) {
                faceDown = nowFaceDown
                faceUp = nowFaceUp
                flatSinceMs = if (faceDown || faceUp) nowMs else 0L
                if (deviceStateEnabled) emitDeviceState()
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    // --- Battery / Screen / DND ---

    private fun syncDeviceReceiver() {
        if (deviceStateEnabled && !deviceReceiverRegistered) {
            val filter = IntentFilter().apply {
                addAction(Intent.ACTION_SCREEN_OFF)
                addAction(Intent.ACTION_SCREEN_ON)
                addAction(Intent.ACTION_USER_PRESENT)
                addAction(Intent.ACTION_BATTERY_CHANGED)
                addAction(NotificationManager.ACTION_INTERRUPTION_FILTER_CHANGED)
                addAction(ACTION_HOME_GEOFENCE)
            }
            ContextCompat.registerReceiver(context, deviceReceiver, filter, ContextCompat.RECEIVER_NOT_EXPORTED)
            deviceReceiverRegistered = true
            screenOff = powerManager?.isInteractive == false
            val filterState = notificationManager?.currentInterruptionFilter
                ?: NotificationManager.INTERRUPTION_FILTER_ALL
            dndActive = filterState != NotificationManager.INTERRUPTION_FILTER_ALL &&
                filterState != NotificationManager.INTERRUPTION_FILTER_UNKNOWN
            val bm = context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager
            if (bm != null) {
                val cap = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
                if (cap in 0..100) batteryPct = cap
                charging = bm.isCharging
            }
            emitDeviceState()
        } else if (!deviceStateEnabled && deviceReceiverRegistered) {
            stopDeviceReceiver()
        }
    }

    private fun stopDeviceReceiver() {
        if (deviceReceiverRegistered) {
            runCatching { context.unregisterReceiver(deviceReceiver) }
                .onFailure { Log.w(TAG, "Failed to unregister device receiver", it) }
            deviceReceiverRegistered = false
        }
    }

    private fun emitDeviceState() {
        if (!deviceStateEnabled) return
        val device = JSONObject()
            .put("charging", charging)
            .put("locked", screenOff)
            .put("face_down", faceDown)
            .put("face_up", faceUp)
            .put("focus_mode", dndActive)
            .put("low_battery", batteryPct in 0..14)
        if (batteryPct >= 0) device.put("battery_pct", batteryPct)
        if ((faceDown || faceUp) && flatSinceMs > 0L) {
            device.put("flat_still_secs", max(0L, (System.currentTimeMillis() - flatSinceMs) / 1000L))
        }
        sendTelemetry(
            JSONObject()
                .put("type", "life_state")
                .put("ts", System.currentTimeMillis() / 1000.0)
                .put("device", device),
        )
    }

    // --- Location & Geofencing ---

    @SuppressLint("MissingPermission")
    private fun syncLocation() {
        val fine = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) ==
            PackageManager.PERMISSION_GRANTED
        val coarse = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) ==
            PackageManager.PERMISSION_GRANTED
        val permitted = fine || coarse
        if (locationEnabled && permitted && !locationActive) {
            val lm = locationManager ?: return
            val provider = when {
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && lm.allProviders.contains(LocationManager.FUSED_PROVIDER) ->
                    LocationManager.FUSED_PROVIDER
                fine && lm.isProviderEnabled(LocationManager.GPS_PROVIDER) -> LocationManager.GPS_PROVIDER
                lm.isProviderEnabled(LocationManager.NETWORK_PROVIDER) -> LocationManager.NETWORK_PROVIDER
                else -> LocationManager.PASSIVE_PROVIDER
            }
            runCatching {
                lm.getLastKnownLocation(provider)?.let(::handleLocationUpdate)
                lm.requestLocationUpdates(provider, 120_000L, 150f, locationListener, Looper.getMainLooper())
                locationActive = true
                registerHomeProximityAlert()
            }.onFailure { Log.w(TAG, "Failed to start location updates", it) }
        } else if ((!locationEnabled || !permitted) && locationActive) {
            stopLocation()
        }
    }

    @SuppressLint("MissingPermission")
    private fun registerHomeProximityAlert() {
        val lat = homeGeofenceLat ?: return
        val lon = homeGeofenceLon ?: return
        val lm = locationManager ?: return
        val fine = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) ==
            PackageManager.PERMISSION_GRANTED
        if (!fine) return
        proximityPendingIntent?.let { pi ->
            runCatching { lm.removeProximityAlert(pi) }
                .onFailure { Log.w(TAG, "Failed to clear prior proximity alert", it) }
        }
        val flags = PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_MUTABLE
        val pi = PendingIntent.getBroadcast(context, 4102, Intent(ACTION_HOME_GEOFENCE).setPackage(context.packageName), flags)
        proximityPendingIntent = pi
        runCatching { lm.addProximityAlert(lat, lon, homeGeofenceRadiusM, -1L, pi) }
            .onFailure { Log.w(TAG, "Failed to add home proximity alert", it) }
    }

    private fun stopLocation() {
        if (locationActive) {
            runCatching { locationManager?.removeUpdates(locationListener) }
                .onFailure { Log.w(TAG, "Failed to remove location updates", it) }
            locationActive = false
        }
        proximityPendingIntent?.let { pi ->
            runCatching { locationManager?.removeProximityAlert(pi) }
                .onFailure { Log.w(TAG, "Failed to remove proximity alert", it) }
            proximityPendingIntent = null
        }
    }

    private fun handleLocationUpdate(loc: Location) {
        if (!locationEnabled) return
        val nowMs = System.currentTimeMillis()
        val prev = lastLocation
        val minMove = max(25f, loc.accuracy * 0.75f)
        if (prev != null && loc.distanceTo(prev) < minMove && nowMs - lastLocationEmitMs < 60_000L) {
            return
        }
        lastLocation = loc
        lastLocationEmitMs = nowMs
        scope.launch(Dispatchers.IO) {
            var city = ""
            var district = ""
            var adminArea = ""
            var country = ""
            if (Geocoder.isPresent()) {
                runCatching {
                    val geocoder = Geocoder(context, geocoderLocale)
                    @Suppress("DEPRECATION")
                    val list = geocoder.getFromLocation(loc.latitude, loc.longitude, 1)
                    val addr = list?.firstOrNull()
                    if (addr != null) {
                        city = (addr.locality ?: addr.subAdminArea ?: addr.adminArea ?: "").trim()
                        district = (addr.subLocality ?: "").trim()
                        adminArea = (addr.adminArea ?: "").trim()
                        country = (addr.countryName ?: "").trim()
                    }
                }.onFailure { Log.w(TAG, "Reverse geocoding failed", it) }
            }
            sendTelemetry(
                JSONObject()
                    .put("type", "location")
                    .put("lat", round(loc.latitude * 10000.0) / 10000.0)
                    .put("lon", round(loc.longitude * 10000.0) / 10000.0)
                    .put("city", city)
                    .put("district", district)
                    .put("admin_area", adminArea)
                    .put("country", country)
                    .put("accuracy_m", round(loc.accuracy * 10.0) / 10.0)
                    .put("source", "android_gps")
                    .put("sampled_at", loc.time / 1000.0),
            )
        }
    }

    private fun emitGeofenceEvent(event: String) {
        if (!locationEnabled) return
        val lat = lastLocation?.latitude ?: homeGeofenceLat ?: return
        val lon = lastLocation?.longitude ?: homeGeofenceLon ?: return
        sendTelemetry(
            JSONObject()
                .put("type", "location")
                .put("lat", round(lat * 10000.0) / 10000.0)
                .put("lon", round(lon * 10000.0) / 10000.0)
                .put("event", event)
                .put("source", "android_geofence")
                .put("sampled_at", System.currentTimeMillis() / 1000.0),
        )
    }

    // --- Android 14+ Native Platform Health Connect (HR / HRV / Sleep Stages) ---

    private fun syncHealthConnectLoop() {
        val want = sleepEnabled || heartRateEnabled
        if (!want) {
            healthJob?.cancel()
            healthJob = null
            return
        }
        if (healthJob?.isActive == true) return
        healthJob = scope.launch(Dispatchers.IO) {
            while (isActive) {
                pollHealthConnectOnce()
                delay(15 * 60_000L)
            }
        }
    }

    private fun pollHealthConnectOnce() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE) return
        val hc = context.getSystemService(HealthConnectManager::class.java) ?: return
        val now = Instant.now()

        if (heartRateEnabled) {
            val hrReq = ReadRecordsRequestUsingFilters.Builder(HeartRateRecord::class.java)
                .setTimeRangeFilter(
                    TimeInstantRangeFilter.Builder()
                        .setStartTime(now.minusSeconds(3600))
                        .setEndTime(now)
                        .build(),
                )
                .build()
            runCatching {
                hc.readRecords(hrReq, context.mainExecutor) { outcome ->
                    val latestSample = outcome.records
                        .flatMap { it.samples }
                        .maxByOrNull { it.time }
                    if (latestSample != null) {
                        val tsMs = latestSample.time.toEpochMilli()
                        if (tsMs > lastHrSampleEpochMs) {
                            lastHrSampleEpochMs = tsMs
                            sendTelemetry(
                                JSONObject()
                                    .put("type", "heart_rate")
                                    .put("source", "android_health_connect")
                                    .put("bpm", latestSample.beatsPerMinute.toDouble())
                                    .put("quality", "good")
                                    .put("ts_ms", tsMs),
                            )
                        }
                    }
                }
            }.onFailure { Log.w(TAG, "Health Connect heart rate query failed", it) }

            val hrvReq = ReadRecordsRequestUsingFilters.Builder(HeartRateVariabilityRmssdRecord::class.java)
                .setTimeRangeFilter(
                    TimeInstantRangeFilter.Builder()
                        .setStartTime(now.minusSeconds(24 * 3600))
                        .setEndTime(now)
                        .build(),
                )
                .build()
            runCatching {
                hc.readRecords(hrvReq, context.mainExecutor) { outcome ->
                    val latestHrv = outcome.records.maxByOrNull { it.time }
                    if (latestHrv != null) {
                        sendTelemetry(
                            JSONObject()
                                .put("type", "health")
                                .put("ts", now.epochSecond.toDouble())
                                .put(
                                    "vitals",
                                    JSONObject().put("hrv_rmssd_ms", round(latestHrv.heartRateVariabilityMillis * 10.0) / 10.0),
                                ),
                        )
                    }
                }
            }.onFailure { Log.w(TAG, "Health Connect HRV query failed", it) }
        }

        if (sleepEnabled) {
            val sleepReq = ReadRecordsRequestUsingFilters.Builder(SleepSessionRecord::class.java)
                .setTimeRangeFilter(
                    TimeInstantRangeFilter.Builder()
                        .setStartTime(now.minusSeconds(24 * 3600))
                        .setEndTime(now)
                        .build(),
                )
                .build()
            runCatching {
                hc.readRecords(sleepReq, context.mainExecutor) { outcome ->
                    val latest = outcome.records.maxByOrNull { it.endTime } ?: return@readRecords
                    val nightKey = DateTimeFormatter.ISO_LOCAL_DATE
                        .withZone(ZoneId.systemDefault())
                        .format(latest.endTime)
                    if (nightKey == lastSleepNightKey) return@readRecords
                    lastSleepNightKey = nightKey
                    var deepSec = 0L
                    var remSec = 0L
                    var lightSec = 0L
                    var awakeSec = 0L
                    var asleepSec = 0L
                    for (stage in latest.stages) {
                        val dur = (stage.endTime.epochSecond - stage.startTime.epochSecond).coerceAtLeast(0L)
                        when (stage.type) {
                            SleepSessionRecord.StageType.STAGE_TYPE_SLEEPING_DEEP -> {
                                deepSec += dur
                                asleepSec += dur
                            }
                            SleepSessionRecord.StageType.STAGE_TYPE_SLEEPING_REM -> {
                                remSec += dur
                                asleepSec += dur
                            }
                            SleepSessionRecord.StageType.STAGE_TYPE_SLEEPING_LIGHT -> {
                                lightSec += dur
                                asleepSec += dur
                            }
                            SleepSessionRecord.StageType.STAGE_TYPE_SLEEPING -> {
                                asleepSec += dur
                            }
                            SleepSessionRecord.StageType.STAGE_TYPE_AWAKE,
                            SleepSessionRecord.StageType.STAGE_TYPE_AWAKE_IN_BED,
                            SleepSessionRecord.StageType.STAGE_TYPE_AWAKE_OUT_OF_BED -> {
                                awakeSec += dur
                            }
                        }
                    }
                    val totalSec = (latest.endTime.epochSecond - latest.startTime.epochSecond).coerceAtLeast(0L)
                    if (asleepSec == 0L) asleepSec = totalSec
                    val sleepObj = JSONObject()
                        .put("night_key", nightKey)
                        .put("bed_start_ts", latest.startTime.epochSecond.toDouble())
                        .put("wake_ts", latest.endTime.epochSecond.toDouble())
                        .put("asleep_min", (asleepSec / 60L).toInt())
                    if (deepSec >= 60L) sleepObj.put("deep_min", (deepSec / 60L).toInt())
                    if (remSec >= 60L) sleepObj.put("rem_min", (remSec / 60L).toInt())
                    if (lightSec >= 60L) sleepObj.put("core_min", (lightSec / 60L).toInt())
                    if (awakeSec >= 60L) sleepObj.put("awake_min", (awakeSec / 60L).toInt())
                    sendTelemetry(
                        JSONObject()
                            .put("type", "health")
                            .put("ts", now.epochSecond.toDouble())
                            .put("sleep", sleepObj),
                    )
                }
            }.onFailure { Log.w(TAG, "Health Connect sleep query failed", it) }
        }
    }

    companion object {
        private const val TAG = "AndroidSensors"
        const val ACTION_HOME_GEOFENCE = "io.wife.mobile.ACTION_HOME_GEOFENCE"
    }
}
