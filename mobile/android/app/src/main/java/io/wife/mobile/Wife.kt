package io.wife.mobile

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.AudioManager
import android.media.ExifInterface
import androidx.core.content.ContextCompat
import io.wife.mobile.link.Crypto
import io.wife.mobile.link.Keep
import io.wife.mobile.link.Link
import io.wife.mobile.link.Session
import io.wife.mobile.link.Vault
import io.wife.mobile.voice.Player
import io.wife.mobile.voice.Voice
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File

data class Screen(
    val paired: Boolean = false,
    val computer: String = "",
    val hostUiLang: String = "",
    val her: String = "",
    val avatarId: String = "",
    val avatar: Bitmap? = null,
    val panProtected: Boolean? = null,
    val connected: Boolean = false,
    val connecting: Boolean = false,
    val awake: Boolean? = null,           // is she awake on the computer
    val away: Boolean = false,            // has he left the computer (WifeBody's presence)
    val chatKey: String = "",
    val sleepAvailable: Boolean = false,
    val sleeping: Boolean = false,
    val muted: Boolean = false,
    val items: List<Item> = emptyList(),
    val typing: String = "",              // her reply as she writes it
    val call: Boolean = false,
    val near: Boolean = true,
    val speaker: Boolean = true,
    val voiceReplies: Boolean = true,     // she answers what he types (and photos) with her voice too
    val note: String = "",
    // Thin-terminal v5 preferences
    val voiceMode: VoiceMode = VoiceMode.ALWAYS,
    val themeMode: ThemeMode = ThemeMode.SYSTEM,
    val outputDevice: OutputDevice = OutputDevice.HEADPHONES,
    val iconStyle: IconStyle = IconStyle.AUTO,
    val lanDirectEnabled: Boolean = true,
    val awayReconnectEnabled: Boolean = true,
    val spatialAudioEnabled: Boolean = true,
    val hapticsEnabled: Boolean = true,
    val overlayBubbleEnabled: Boolean = true,
    val qsTileEnabled: Boolean = true,
    val lockLiveNotificationEnabled: Boolean = true,
    val sleepSenseEnabled: Boolean = true,
    val heartRateSenseEnabled: Boolean = true,
    val stepsSenseEnabled: Boolean = true,
    val batteryScreenSenseEnabled: Boolean = true,
    val locationSenseEnabled: Boolean = false,
    val cameraSenseEnabled: Boolean = false,
    val hostSessionEpoch: Long = 0L,
    val hostPolicyVersion: Long = 0L,
    val hostHerLang: String = "",
    val hostSensoryGates: Map<String, Boolean> = emptyMap(),
    val seaBurstToken: Int = 0,
    val seaBurstAmount: Float = 0f,
) {
    val connectionStatus: Int get() = when {
        connected -> R.string.status_connected
        connecting -> R.string.status_connecting
        else -> R.string.status_disconnected
    }
    val cachedAvatarId: String get() = if (avatar == null) "" else avatarId
    val isStreamingReply: Boolean get() = typing.isNotEmpty()
    val latestHerLine: String get() = typing.ifEmpty { items.lastOrNull { !it.his && it.text.isNotEmpty() }?.text ?: "" }
    fun hostAllows(gate: String): Boolean =
        connected && awake == true && (hostSensoryGates[gate] == true)
    val enabledSensorCount: Int get() = listOf(
        sleepSenseEnabled && hostAllows("health_sleep"),
        heartRateSenseEnabled && hostAllows("heart_rate"),
        stepsSenseEnabled && hostAllows("health_sleep"),
        batteryScreenSenseEnabled && hostAllows("device_state"),
        locationSenseEnabled && hostAllows("location"),
        cameraSenseEnabled && hostAllows("camera"),
    ).count { it }
}

/** Live subtitles only advance to the next turn or beat; chat history still stores messages independently by ID. */
internal class ReplyOrder {
    private var turn: Long? = null
    private var follow = false
    private var finished = false

    fun accept(message: JSONObject, character: String): Boolean {
        val target = message.optString("character")
        if (target.isNotEmpty() && target != character) return false
        val id = (message.opt("turn") as? Number)?.toLong()
        val active = turn
        val terminal = message.optString("type") != "reply"
        // Late attachment resends or async cancels from older chats must not clear subtitles for another active turn.
        if (terminal && id != active) return false
        if (id == null) return active == null
        if (active != null && id < active) return false
        if (active != id) {
            turn = id
            follow = false
            finished = false
        }
        val second = message.optBoolean("follow_beat")
        if (finished || (!terminal && follow && !second)) return false
        follow = follow || second
        finished = terminal || message.optBoolean("final")
        return true
    }
}

/** The app's single state holder: PC link (kept by LinkService), encrypted conversation, and audio. */
object Wife {
    lateinit var keep: Keep
    lateinit var link: Link
    @Volatile lateinit var chat: Chat
        private set
    private lateinit var characters: File
    private var character = ""
    private var rawHerName = ""
    private var replyOrder = ReplyOrder()
    private var hasHostStateWatermark = false
    private lateinit var app: Context
    @Volatile private lateinit var localizedApp: Context
    val screen = MutableStateFlow(Screen())
    val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    @Volatile var session: Session? = null
    @Volatile var front = false
    @Volatile private var voice: Voice? = null
    @Volatile private var bedtime: Voice? = null
    @Volatile private var sensors: AndroidSensors? = null
    private val wake = Channel<Unit>(Channel.CONFLATED)
    @Volatile private var lastVoiceSent = 0L

    fun start(context: Context) {
        app = context.applicationContext
        localizedApp = app
        ContextCompat.registerReceiver(app, object : BroadcastReceiver() {
            override fun onReceive(context: Context, intent: Intent) {
                if (bedtime == null) return
                session?.message(JSONObject().put("type", "sleep").put("on", false))
                stopBedtime()
                note(str(R.string.note_headset_disconnected))
            }
        }, IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY), ContextCompat.RECEIVER_NOT_EXPORTED)
        keep = Vault(File(context.filesDir, "link.bin"))
        link = Link(keep).apply { onHere = { refresh() } }
        val chatRoot = File(context.filesDir, "chat")
        characters = File(chatRoot, "characters")
        chat = Chat(File(characters, "unassigned"))
        sensors = AndroidSensors(
            context = app,
            scope = scope,
            sendTelemetry = { payload -> session?.message(payload) },
            onHeadsetToggleVoice = { cycleVoiceQuick() },
            onHeadsetWake = { setVoiceMode(VoiceMode.ALWAYS) },
            onHeadsetMute = { setVoiceMode(VoiceMode.OFF) },
        )
        loadPreferences()
        refresh()
        syncSensors()
        shown()
    }

    fun hostAllows(gate: String): Boolean = screen.value.hostAllows(gate)

    private fun syncSensors() {
        val s = screen.value
        sensors?.configure(
            AndroidSensors.SensorConfig(
                spatialAudio = s.spatialAudioEnabled && s.hostAllows("motion_activity"),
                haptics = s.hapticsEnabled,
                sleep = s.sleepSenseEnabled && s.hostAllows("health_sleep"),
                heartRate = s.heartRateSenseEnabled && s.hostAllows("heart_rate"),
                steps = s.stepsSenseEnabled && s.hostAllows("health_sleep"),
                deviceState = s.batteryScreenSenseEnabled && s.hostAllows("device_state"),
                location = s.locationSenseEnabled && s.hostAllows("location"),
            ),
        )
    }

    fun playHaptic(strong: Boolean = false) {
        sensors?.playHaptic(strong)
    }

    private fun loadPreferences() {
        val prefs = settings()
        val hostUiLang = HostLocale.normalizeHostUiLang(prefs.getString(HostLocale.PREF_KEY, ""))
        localizedApp = HostLocale.applyToContext(app, hostUiLang)
        HostLocale.applyApplicationLocales(app, hostUiLang)
        sensors?.setHostUiLang(hostUiLang)
        val voiceMode = VoiceMode.fromKey(prefs.getString("voiceMode", VoiceMode.ALWAYS.key))
        val outputDevice = OutputDevice.fromKey(prefs.getString("outputDevice", OutputDevice.HEADPHONES.key))
        screen.update {
            it.copy(
                hostUiLang = hostUiLang,
                voiceReplies = prefs.getBoolean("voiceReplies", true),
                voiceMode = voiceMode,
                muted = voiceMode == VoiceMode.OFF,
                themeMode = ThemeMode.fromKey(prefs.getString("themeMode", ThemeMode.SYSTEM.key)),
                outputDevice = outputDevice,
                speaker = outputDevice == OutputDevice.SPEAKER,
                iconStyle = IconStyle.fromKey(prefs.getString("iconStyle", IconStyle.AUTO.key)),
                lanDirectEnabled = prefs.getBoolean("lanDirectEnabled", true),
                awayReconnectEnabled = prefs.getBoolean("awayReconnectEnabled", true),
                spatialAudioEnabled = prefs.getBoolean("spatialAudioEnabled", true),
                hapticsEnabled = prefs.getBoolean("hapticsEnabled", true),
                overlayBubbleEnabled = prefs.getBoolean("overlayBubbleEnabled", true),
                qsTileEnabled = prefs.getBoolean("qsTileEnabled", true),
                lockLiveNotificationEnabled = prefs.getBoolean("lockLiveNotificationEnabled", true),
                sleepSenseEnabled = prefs.getBoolean("sleepSenseEnabled", true),
                heartRateSenseEnabled = prefs.getBoolean("heartRateSenseEnabled", true),
                stepsSenseEnabled = prefs.getBoolean("stepsSenseEnabled", true),
                batteryScreenSenseEnabled = prefs.getBoolean("batteryScreenSenseEnabled", true),
                locationSenseEnabled = prefs.getBoolean("locationSenseEnabled", false),
                cameraSenseEnabled = prefs.getBoolean("cameraSenseEnabled", false),
            )
        }
    }

    @Synchronized
    fun refresh() {
        val saved = keep.load()
        val here = saved.optJSONObject("here") ?: JSONObject()
        showRole(saved.optString("her"), saved.optString("character"), saved.optString("avatar_id"))
        screen.update { it.copy(paired = saved.has("key"), computer = here.optString("name")) }
    }

    private fun avatarFile(id: String) = File(app.cacheDir, "wife-avatar-${Chat.characterKey(id) ?: "none"}.jpg")

    fun localizedContext(base: Context = app): Context =
        HostLocale.applyToContext(base, screen.value.hostUiLang)

    private fun str(resId: Int, vararg args: Any): String {
        if (!::app.isInitialized) return ""
        val ctx = if (::localizedApp.isInitialized) localizedApp else app
        return if (args.isEmpty()) ctx.getString(resId) else ctx.getString(resId, *args)
    }

    private fun applyHostUiLang(raw: String?) {
        val normalized = HostLocale.normalizeHostUiLang(raw)
        if (normalized == screen.value.hostUiLang) return
        val editor = settings().edit()
        if (normalized.isEmpty()) {
            editor.remove(HostLocale.PREF_KEY)
        } else {
            editor.putString(HostLocale.PREF_KEY, normalized)
        }
        editor.apply()
        localizedApp = HostLocale.applyToContext(app, normalized)
        HostLocale.applyApplicationLocales(app, normalized)
        sensors?.setHostUiLang(normalized)
        screen.update { cur ->
            cur.copy(
                hostUiLang = normalized,
                her = if (rawHerName.isEmpty()) str(R.string.default_her_name) else cur.her,
            )
        }
    }

    @Synchronized
    private fun showRole(name: String, character: String, avatarId: String) {
        this.character = character
        this.rawHerName = name
        val key = Chat.characterKey(character) ?: "unassigned"
        val changed = key != chat.key
        if (changed) {
            chat = Chat(File(characters, key))
            replyOrder = ReplyOrder()
            lastVoiceSent = 0L
            discardIncomingAudio()
            Player.stop()
        }
        val current = screen.value
        val avatar = when {
            avatarId.isEmpty() -> null
            avatarId == current.avatarId -> current.avatar
            else -> BitmapFactory.decodeFile(avatarFile(avatarId).path)
        }
        screen.update {
            it.copy(
                her = name.ifEmpty { str(R.string.default_her_name) },
                chatKey = key,
                avatarId = avatarId,
                avatar = avatar,
                items = chat.items,
                typing = if (changed) "" else it.typing,
            )
        }
    }

    private fun rememberRole(message: JSONObject) {
        val name = message.optString("name")
        val character = message.optString("character").trim()
        val avatarId = message.optString("avatar_id")
        Chat.characterKey(character) ?: return
        val saved = keep.load()
        if (saved.optString("her") != name || saved.optString("character") != character || saved.optString("avatar_id") != avatarId) {
            keep.update {
                it.put("her", name).put("character", character).put("avatar_id", avatarId)
            }
        }
        showRole(name, character, avatarId)
    }

    private fun chatStore(message: JSONObject): Chat? {
        val key = Chat.characterKey(message.optString("character")) ?: return null
        return if (key == chat.key) chat else Chat(File(characters, key))
    }

    fun note(text: String) = screen.update { it.copy(note = text) }

    fun triggerSeaBurst(amount: Float) {
        screen.update { it.copy(seaBurstToken = it.seaBurstToken + 1, seaBurstAmount = amount) }
    }

    private fun settings() = app.getSharedPreferences("wife", Context.MODE_PRIVATE)

    fun voiceReplies(on: Boolean) {
        settings().edit().putBoolean("voiceReplies", on).apply()
        screen.update { it.copy(voiceReplies = on) }
        session?.message(JSONObject().put("type", "prefs").put("voice_replies", on))
    }

    fun setVoiceMode(mode: VoiceMode, contextForCall: Context? = null, hasMicPermission: Boolean = false) {
        settings().edit().putString("voiceMode", mode.key).apply()
        val muted = mode == VoiceMode.OFF
        screen.update {
            it.copy(
                voiceMode = mode,
                muted = muted,
                seaBurstToken = it.seaBurstToken + 1,
                seaBurstAmount = when (mode) {
                    VoiceMode.ALWAYS -> 0.60f
                    VoiceMode.HOLD -> 0.48f
                    VoiceMode.OFF -> 0f
                },
            )
        }
        voice?.muted = muted
        bedtime?.muted = muted
        if (muted) {
            Player.stop()
            if (screen.value.call) stopCall(tell = true)
        } else if (mode == VoiceMode.HOLD) {
            if (screen.value.call) stopCall(tell = true)
        } else if (mode == VoiceMode.ALWAYS && contextForCall != null && hasMicPermission && session != null && !screen.value.call && !screen.value.sleeping) {
            call(contextForCall)
        }
    }

    fun cycleVoiceQuick() {
        val next = if (screen.value.voiceMode == VoiceMode.ALWAYS) VoiceMode.OFF else VoiceMode.ALWAYS
        setVoiceMode(next)
    }

    fun setThemeMode(mode: ThemeMode) {
        settings().edit().putString("themeMode", mode.key).apply()
        screen.update { it.copy(themeMode = mode) }
    }

    fun setOutputDevice(device: OutputDevice) {
        settings().edit().putString("outputDevice", device.key).apply()
        val useSpeaker = device == OutputDevice.SPEAKER
        screen.update { it.copy(outputDevice = device, speaker = useSpeaker) }
        voice?.speaker = useSpeaker
    }

    fun setIconStyle(style: IconStyle) {
        settings().edit().putString("iconStyle", style.key).apply()
        screen.update { it.copy(iconStyle = style) }
    }

    fun setLanDirectEnabled(on: Boolean) {
        settings().edit().putBoolean("lanDirectEnabled", on).apply()
        screen.update { it.copy(lanDirectEnabled = on) }
    }

    fun setAwayReconnectEnabled(on: Boolean) {
        settings().edit().putBoolean("awayReconnectEnabled", on).apply()
        screen.update { it.copy(awayReconnectEnabled = on) }
    }

    fun setSpatialAudioEnabled(on: Boolean) {
        settings().edit().putBoolean("spatialAudioEnabled", on).apply()
        screen.update { it.copy(spatialAudioEnabled = on) }
        syncSensors()
    }

    fun setHapticsEnabled(on: Boolean) {
        settings().edit().putBoolean("hapticsEnabled", on).apply()
        screen.update { it.copy(hapticsEnabled = on) }
        syncSensors()
        if (on) playHaptic(strong = false)
    }

    fun setOverlayBubbleEnabled(on: Boolean) {
        settings().edit().putBoolean("overlayBubbleEnabled", on).apply()
        screen.update { it.copy(overlayBubbleEnabled = on) }
    }

    fun setQsTileEnabled(on: Boolean) {
        settings().edit().putBoolean("qsTileEnabled", on).apply()
        screen.update { it.copy(qsTileEnabled = on) }
    }

    fun setLockLiveNotificationEnabled(on: Boolean) {
        settings().edit().putBoolean("lockLiveNotificationEnabled", on).apply()
        screen.update { it.copy(lockLiveNotificationEnabled = on) }
    }

    fun setSensorPreference(sensor: String, on: Boolean) {
        val editor = settings().edit()
        screen.update { cur ->
            when (sensor) {
                "sleep" -> {
                    editor.putBoolean("sleepSenseEnabled", on)
                    cur.copy(sleepSenseEnabled = on)
                }
                "heart_rate" -> {
                    editor.putBoolean("heartRateSenseEnabled", on)
                    cur.copy(heartRateSenseEnabled = on)
                }
                "steps" -> {
                    editor.putBoolean("stepsSenseEnabled", on)
                    cur.copy(stepsSenseEnabled = on)
                }
                "battery_screen" -> {
                    editor.putBoolean("batteryScreenSenseEnabled", on)
                    cur.copy(batteryScreenSenseEnabled = on)
                }
                "location" -> {
                    editor.putBoolean("locationSenseEnabled", on)
                    cur.copy(locationSenseEnabled = on)
                }
                "camera" -> {
                    editor.putBoolean("cameraSenseEnabled", on)
                    cur.copy(cameraSenseEnabled = on)
                }
                else -> cur
            }
        }
        editor.apply()
        syncSensors()
        val s = screen.value
        session?.message(
            JSONObject()
                .put("type", "prefs")
                .put("voice_replies", s.voiceReplies)
                .put("device_state", s.batteryScreenSenseEnabled)
                .put("health_sleep", s.sleepSenseEnabled)
                .put("heart_rate", s.heartRateSenseEnabled)
                .put("motion_activity", s.stepsSenseEnabled)
                .put("location_enabled", s.locationSenseEnabled)
                .put("camera", s.cameraSenseEnabled)
                .put("spatial_audio", s.spatialAudioEnabled),
        )
    }

    @Synchronized
    private fun resetHostStateWatermark() {
        hasHostStateWatermark = false
    }

    fun unpair() {
        if (screen.value.call) stopCall(tell = true)
        stopBedtime()
        session?.hangUp()
        session = null
        link.session = null
        resetHostStateWatermark()
        keep.update { saved ->
            for (k in saved.keys().asSequence().toList()) saved.remove(k)
        }
        applyHostUiLang("")
        refresh()
        screen.update {
            it.copy(
                paired = false,
                connected = false,
                connecting = false,
                awake = null,
                hostSessionEpoch = 0L,
                hostPolicyVersion = 0L,
                hostHerLang = "",
                hostSensoryGates = emptyMap(),
                computer = "",
                avatar = null,
                avatarId = "",
                note = str(R.string.note_unpaired),
            )
        }
        syncSensors()
    }

    private fun shown() = screen.update { it.copy(items = chat.items) }

    // -- the session, kept by LinkService --

    suspend fun keepConnected() {
        var wait = 2000L
        while (true) {
            if (!screen.value.paired) {
                withTimeoutOrNull(10_000) { wake.receive() }
                continue
            }
            screen.update { it.copy(connecting = true) }
            val made = link.dial(if (front || screen.value.call) 5 else 45) { session ->
                session.onMessage = ::heard
                session.onAudio = { seq, frame -> (voice ?: bedtime)?.heard(seq, frame) }
            }
            if (made == null) {
                screen.update {
                    it.copy(
                        connecting = false,
                        connected = false,
                        note = if (front) str(R.string.note_wait_her_return) else it.note,
                    )
                }
                withTimeoutOrNull(wait) { wake.receive() }
                wait = minOf(wait * 2, 60_000)
                continue
            }
            wait = 2000
            resetHostStateWatermark()
            session = made
            screen.update {
                it.copy(
                    connecting = false,
                    connected = true,
                    hostSessionEpoch = 0L,
                    hostPolicyVersion = 0L,
                    note = "",
                )
            }
            made.message(hello(front))
            syncSensors()
            while (!made.closed) {
                made.tick()
                delay(100)
            }
            session = null
            link.session = null
            resetHostStateWatermark()
            if (screen.value.call) stopCall(tell = false)
            stopBedtime()
            screen.update {
                it.copy(
                    connected = false,
                    awake = null,
                    hostSessionEpoch = 0L,
                    hostPolicyVersion = 0L,
                    hostHerLang = "",
                    hostSensoryGates = emptyMap(),
                    panProtected = null,
                    sleepAvailable = false,
                    typing = "",
                )
            }
            syncSensors()
        }
    }

    fun foreground(on: Boolean) {
        front = on
        session?.let { s ->
            s.pingEvery = if (on || screen.value.call) 5000 else 45000
            s.message(JSONObject().put("type", "pace").put("ping", s.pingEvery / 1000))
            s.message(hello(on))
        }
        if (on) {
            LinkService.quiet(app)
            scope.launch { link.where() }
            wake.trySend(Unit)
        }
    }

    fun connectNow() = wake.trySend(Unit)

    private fun hello(open: Boolean) =
        JSONObject()
            .put("type", "hello")
            .put("app", if (open) "open" else "standby")
            .put("sleep", true)
            .put("avatar_id", screen.value.cachedAvatarId)
            .put("voice_replies", screen.value.voiceReplies)
            .put("device_state", screen.value.batteryScreenSenseEnabled)

    fun setPanProtection(on: Boolean) {
        session?.message(JSONObject().put("type", "bt-pan").put("on", on))
    }

    // -- what the computer says --

    @Synchronized
    private fun heard(message: JSONObject) {
        when (message.optString("type")) {
            "state" -> {
                val hasEpoch = message.has("session_epoch")
                val hasPolVer = message.has("policy_version")
                val cur = screen.value
                val sessionEpoch = if (hasEpoch) {
                    message.optLong("session_epoch", cur.hostSessionEpoch)
                } else {
                    cur.hostSessionEpoch
                }
                val policyVersion = if (hasPolVer) {
                    message.optLong("policy_version", cur.hostPolicyVersion)
                } else {
                    cur.hostPolicyVersion
                }
                if (hasHostStateWatermark && (
                        sessionEpoch < cur.hostSessionEpoch ||
                            (sessionEpoch == cur.hostSessionEpoch && policyVersion < cur.hostPolicyVersion)
                        )
                ) {
                    return
                }
                if (hasEpoch || hasPolVer) {
                    hasHostStateWatermark = true
                }
                val syncedLang = HostLocale.normalizeHostUiLang(message.optString("ui_lang"))
                if (syncedLang.isNotEmpty()) {
                    applyHostUiLang(syncedLang)
                }
                val parsedGates = mutableMapOf<String, Boolean>()
                val gatesObj = message.optJSONObject("sensory_gates")
                if (gatesObj != null) {
                    val keys = gatesObj.keys()
                    while (keys.hasNext()) {
                        val k = keys.next()
                        parsedGates[k] = gatesObj.optBoolean(k, false)
                    }
                }
                val herLang = message.optString("her_lang", cur.hostHerLang)
                rememberRole(message)
                val isAwake = message.optBoolean("awake")
                if (screen.value.awake != true || !isAwake) replyOrder = ReplyOrder()
                screen.update {
                    it.copy(
                        awake = isAwake,
                        away = message.optBoolean("away"),
                        typing = if (isAwake) it.typing else "",
                        panProtected = message.opt("bt_pan_protected") as? Boolean,
                        sleepAvailable = message.optBoolean("sleep"),
                        hostSessionEpoch = sessionEpoch,
                        hostPolicyVersion = policyVersion,
                        hostHerLang = herLang,
                        hostSensoryGates = parsedGates,
                    )
                }
                if (screen.value.call && !hostAllows("mic")) {
                    stopCall(tell = true)
                }
                syncSensors()
                if (isAwake) resend()
            }
            "avatar" -> {
                val id = message.optString("id")
                if (id.isEmpty() || id != screen.value.avatarId || screen.value.avatar != null) return
                val jpeg = try { Crypto.unb64(message.optString("jpeg")) } catch (_: IllegalArgumentException) { return }
                val image = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size) ?: return
                screen.update { it.copy(avatar = image) }
                try { avatarFile(id).writeBytes(jpeg) } catch (_: java.io.IOException) { }
            }
            "sleep" -> {
                if (message.optBoolean("on")) startBedtime() else stopBedtime()
                if (message.has("note")) note(message.optString("note"))
            }
            "her" -> try {
                herSaid(message)
            } catch (_: java.io.IOException) {
                note(str(R.string.note_chat_io_failed))
            }
            "input_wait" -> {
                val store = chatStore(message) ?: return
                if (store !== chat) return
                val speech = str(R.string.input_wait_speech)
                val text = str(R.string.input_wait_text)
                if (message.optBoolean("waiting")) note(if (message.optString("reason") == "stt") speech else text)
                else if (screen.value.note == speech || screen.value.note == text) note("")
            }
            "input_error" -> {
                val store = chatStore(message) ?: return
                val id = message.optString("id").trim()
                if (id.isEmpty()) return
                val reason = message.optString("message").ifBlank { str(R.string.input_error_default) }
                store.update(id) { it.copy(pending = false, deliveryError = reason) }
                if (store === chat) { shown(); note(reason) }
            }
            "heard" -> {
                val store = chatStore(message) ?: return
                val id = message.optString("id").trim()
                if (id.isEmpty()) return
                store.update(id) {
                    it.copy(
                        text = message.optString("text"),
                        heard = message.optBoolean("ok", true),
                        deliveryError = if (message.optString("reason") == "empty") str(R.string.heard_empty_retry) else it.deliveryError,
                    )
                }
                if (store === chat) shown()
            }
            "got" -> {
                val ids = message.optJSONArray("ids") ?: JSONArray()
                val store = chatStore(message) ?: return
                for (i in 0 until ids.length()) store.update(ids.getString(i)) { it.copy(pending = false) }
                if (store === chat) shown()
            }
            "reply", "cancel" -> if (replyOrder.accept(message, character)) {
                val done = message.optString("type") == "cancel" || message.optBoolean("final")
                screen.update {
                    it.copy(
                        typing = if (done) "" else message.optString("text"),
                        seaBurstToken = if (!done) it.seaBurstToken + 1 else it.seaBurstToken,
                        seaBurstAmount = if (!done) 0.78f else it.seaBurstAmount,
                    )
                }
            }
            "here" -> link.remember(message)
            "home_geofence" -> {
                val lat = message.optDouble("lat", Double.NaN)
                val lon = message.optDouble("lon", Double.NaN)
                val radiusM = message.optDouble("radius_m", 250.0).toFloat()
                if (lat.isFinite() && lon.isFinite()) {
                    sensors?.setHomeGeofence(lat, lon, radiusM)
                }
            }
        }
    }

    private fun herSaid(message: JSONObject) {
        val id = message.optString("id").trim().ifEmpty { return }
        val text = message.optString("text")
        val voice = message.optString("opus").takeIf(String::isNotEmpty)?.let(Crypto::unb64)
        val store = chatStore(message) ?: return
        val new = !store.has(id)
        val newVoice = voice != null && (new || !voice.contentEquals(store.voice(id)))
        if (new) {
            store.add(
                Item(
                    id,
                    false,
                    message.optLong("t", System.currentTimeMillis()),
                    if (voice == null) "text" else "voice",
                    text,
                    message.optInt("ms"),
                    link = message.optString("link"),
                ),
                voice = voice,
            )
        } else if (newVoice) {
            store.update(id, voice) { it.copy(kind = "voice", ms = message.optInt("ms")) }
        }
        session?.message(
            JSONObject()
                .put("type", "got")
                .put(
                    "ids",
                    JSONArray().put(
                        JSONObject()
                            .put("id", id)
                            .put("rev", message.optInt("rev", if (voice == null) 1 else 2)),
                    ),
                ),
        )
        if (store !== chat) return
        if (replyOrder.accept(message, character)) screen.update { it.copy(typing = "") }
        shown()
        triggerSeaBurst(0.84f)
        if (!front && new) {
            LinkService.notify(
                localizedApp,
                screen.value.her.ifEmpty { str(R.string.default_her_name) },
                if (message.has("link")) str(R.string.notify_link_prefix, text) else text,
                screen.value.sleeping || screen.value.muted,
            )
        } else if (
            front && voice != null && newVoice && !screen.value.call && !screen.value.sleeping && !screen.value.muted &&
            (screen.value.voiceReplies || System.currentTimeMillis() - lastVoiceSent < 120_000)
        ) {
            Player.play(id, voice, 48000, 2)
        }
    }

    // -- what he sends --

    private fun newId() = Crypto.b64(Crypto.bytes(8))

    fun type(text: String, owner: Chat): Boolean {
        val words = text.trim().ifEmpty { return false }
        if (words.codePointCount(0, words.length) > 8000) {
            note(str(R.string.note_message_too_long))
            return false
        }
        triggerSeaBurst(0.70f)
        return post(Item(newId(), true, System.currentTimeMillis(), "text", words, pending = true), owner = owner)
    }

    @Synchronized
    fun sendVoice(recording: ByteArray, ms: Int, owner: Chat) {
        if (!hostAllows("mic")) return
        val sent = System.currentTimeMillis()
        if (post(Item(newId(), true, sent, "voice", "", ms, pending = true), voice = recording, owner = owner)) {
            lastVoiceSent = sent
            triggerSeaBurst(0.74f)
        }
    }

    fun sendPhoto(data: ByteArray, owner: Chat) {
        if (owner !== chat) return note(str(R.string.note_role_switched_photo))
        scope.launch(Dispatchers.IO) {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeByteArray(data, 0, data.size, bounds)
            var sample = 1
            while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= 1600) sample *= 2
            val decoded = BitmapFactory.decodeByteArray(data, 0, data.size, BitmapFactory.Options().apply { inSampleSize = sample })
                ?: return@launch note(str(R.string.note_photo_unreadable))
            val scale = minOf(1f, 1600f / maxOf(decoded.width, decoded.height))
            val turn = when (ExifInterface(ByteArrayInputStream(data)).getAttributeInt(ExifInterface.TAG_ORIENTATION, 1)) {
                ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                else -> 0f
            }
            val matrix = Matrix().apply { postScale(scale, scale); postRotate(turn) }
            val photo = Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, matrix, true)
            val jpeg = ByteArrayOutputStream().also { photo.compress(Bitmap.CompressFormat.JPEG, 80, it) }.toByteArray()
            triggerSeaBurst(0.72f)
            post(Item(newId(), true, System.currentTimeMillis(), "photo", "", pending = true), photo = jpeg, owner = owner)
        }
    }

    @Synchronized
    private fun post(item: Item, voice: ByteArray? = null, photo: ByteArray? = null, owner: Chat = chat): Boolean {
        if (owner !== chat) {
            note(str(R.string.note_role_switched_message))
            return false
        }
        if (chat.key == "unassigned") {
            note(str(R.string.note_connect_before_send))
            connectNow()
            return false
        }
        val appended = try { chat.add(item, voice, photo) } catch (_: java.io.IOException) {
            note(str(R.string.note_message_save_failed))
            return false
        }
        shown()
        val s = session
        when {
            s == null -> connectNow()
            screen.value.awake == true -> s.message(wire(appended))
            else -> s.message(JSONObject().put("type", "state").put("avatar_id", screen.value.cachedAvatarId))
        }
        return true
    }

    private fun wire(item: Item): JSONObject {
        val message = JSONObject()
            .put("id", item.id)
            .put("t", item.t)
            .put("her", screen.value.her.ifEmpty { str(R.string.default_her_name) })
            .put("character", character)
        if (screen.value.voiceReplies) message.put("voice", true)
        when (item.kind) {
            "voice" -> message.put("type", "voice").put("ms", item.ms).put("opus", Crypto.b64(chat.voice(item.id) ?: ByteArray(0)))
            "photo" -> message.put("type", "photo").put("jpeg", Crypto.b64(chat.photo(item.id) ?: ByteArray(0)))
            else -> message.put("type", "say").put("text", item.text)
        }
        return message
    }

    private fun resend() {
        val s = session ?: return
        for (item in chat.items) if (item.his && item.pending) s.message(wire(item))
    }

    fun play(item: Item) {
        if (Player.playing.value == item.id) return Player.stop()
        if (screen.value.sleeping || screen.value.muted) return
        chat.voice(item.id)?.let { Player.play(item.id, it, if (item.his) 16000 else 48000, if (item.his) 1 else 2) }
    }

    fun mute() {
        val nextMode = if (screen.value.muted) VoiceMode.ALWAYS else VoiceMode.OFF
        setVoiceMode(nextMode)
    }

    private fun discardIncomingAudio() {
        voice?.discardPlayback()
        bedtime?.discardPlayback()
    }

    private fun startBedtime() {
        val s = session ?: return
        if (screen.value.sleeping) return
        if (!screen.value.call) {
            Player.stop()
            val audio = Voice(app, s, playbackOnly = true).also { it.muted = screen.value.muted }
            bedtime = audio
            audio.start()
        }
        screen.update { it.copy(sleeping = true, note = "") }
    }

    private fun stopBedtime() {
        bedtime?.stop()
        bedtime = null
        screen.update { it.copy(sleeping = false) }
    }

    // -- live voice stream (mic permission granted) --

    fun call(context: Context) {
        if (screen.value.sleeping) return note(str(R.string.note_stop_sleep_before_call))
        if (!hostAllows("mic")) return
        val s = session ?: run {
            note(str(R.string.note_connect_before_call))
            connectNow()
            return
        }
        Player.stop()
        LinkService.calling(context, true)
        val v = Voice(context, s).also { it.speaker = screen.value.speaker; it.muted = screen.value.muted }
        voice = v
        v.start()
        s.pingEvery = 5000
        s.message(JSONObject().put("type", "call").put("on", true).put("near", screen.value.near))
        screen.update { it.copy(call = true, note = "") }
    }

    fun hangUp() = stopCall(tell = true)

    private fun stopCall(tell: Boolean) {
        if (tell) session?.message(JSONObject().put("type", "call").put("on", false))
        voice?.stop()
        voice = null
        LinkService.calling(app, false)
        screen.update { it.copy(call = false, sleeping = false) }
    }

    fun near(near: Boolean) {
        screen.update { it.copy(near = near) }
        if (screen.value.call) session?.message(JSONObject().put("type", "call").put("on", true).put("near", near))
    }

    fun speaker(on: Boolean) {
        screen.update { it.copy(speaker = on) }
        voice?.speaker = on
    }
}
