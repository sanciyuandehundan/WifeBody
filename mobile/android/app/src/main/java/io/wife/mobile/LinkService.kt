package io.wife.mobile

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch

/** Always connected to the PC host, delivering her words and live lock-screen companion notification cleanly. */
class LinkService : Service() {
    companion object {
        private const val TOGGLE_VOICE = "toggle_voice"
        private var shown = 100
        @Volatile private var running: LinkService? = null

        fun start(context: Context) = context.startForegroundService(Intent(context, LinkService::class.java))

        fun calling(context: Context, on: Boolean) {
            val service = running
            if (service != null) Handler(Looper.getMainLooper()).post { service.foreground(on) }
            else if (on) start(context)
        }

        fun notify(context: Context, her: String, text: String, quiet: Boolean) {
            if (quiet) return
            val manager = context.getSystemService(NotificationManager::class.java)
            manager.createNotificationChannel(
                NotificationChannel("her", context.getString(R.string.channel_her_messages), NotificationManager.IMPORTANCE_HIGH),
            )
            val open = PendingIntent.getActivity(
                context,
                0,
                Intent(context, MainActivity::class.java),
                PendingIntent.FLAG_IMMUTABLE,
            )
            manager.notify(
                ++shown,
                Notification.Builder(context, "her")
                    .setSmallIcon(android.R.drawable.stat_notify_chat)
                    .setContentTitle(her)
                    .setContentText(text)
                    .setStyle(Notification.BigTextStyle().bigText(text))
                    .setContentIntent(open)
                    .setAutoCancel(true)
                    .build(),
            )
        }

        fun quiet(context: Context) {
            val manager = context.getSystemService(NotificationManager::class.java)
            manager.activeNotifications.filter { it.id > 100 }.forEach { manager.cancel(it.id) }
        }
    }

    private var keeping: Job? = null
    private var showing: Job? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == TOGGLE_VOICE) {
            Wife.cycleVoiceQuick()
            return START_STICKY
        }
        running = this
        foreground(Wife.screen.value.call)
        if (keeping == null) keeping = Wife.scope.launch { Wife.keepConnected() }
        if (showing == null) {
            showing = Wife.scope.launch {
                Wife.screen
                    .map { s -> listOf(s.connected, s.call, s.sleeping, s.voiceMode, s.lockLiveNotificationEnabled, s.latestHerLine, s.hostUiLang) }
                    .distinctUntilChanged()
                    .collect { foreground(Wife.screen.value.call) }
            }
        }
        return START_STICKY
    }

    private fun foreground(inCall: Boolean) {
        val sleeping = Wife.screen.value.sleeping
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(
                1,
                notice(text(inCall)),
                ServiceInfo.FOREGROUND_SERVICE_TYPE_REMOTE_MESSAGING or
                    (if (inCall) ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE else 0) or
                    (if (sleeping) ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK else 0),
            )
        } else {
            startForeground(1, notice(text(inCall)))
        }
    }

    override fun onDestroy() {
        running = null
        keeping?.cancel()
        showing?.cancel()
        super.onDestroy()
    }

    private fun text(inCall: Boolean): String {
        val ctx = Wife.localizedContext(this)
        val screen = Wife.screen.value
        val her = screen.her.ifEmpty { ctx.getString(R.string.default_her_name) }
        if (screen.lockLiveNotificationEnabled && screen.latestHerLine.isNotEmpty() && screen.connected) {
            return screen.latestHerLine
        }
        return when {
            inCall -> ctx.getString(R.string.status_in_call, her)
            screen.sleeping -> ctx.getString(R.string.status_sleeping)
            screen.connected -> ctx.getString(R.string.status_connected_her, her)
            else -> ctx.getString(R.string.status_offline_retry)
        }
    }

    private fun notice(text: String): Notification {
        val ctx = Wife.localizedContext(this)
        val screen = Wife.screen.value
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(
            NotificationChannel("link", ctx.getString(R.string.channel_link_connected), NotificationManager.IMPORTANCE_LOW),
        )
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        val herTitle = screen.her.ifEmpty { ctx.getString(R.string.default_her_name) }
        val builder = Notification.Builder(this, "link")
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle(herTitle)
            .setContentText(text)
            .setContentIntent(open)
            .setVisibility(if (screen.lockLiveNotificationEnabled) Notification.VISIBILITY_PUBLIC else Notification.VISIBILITY_PRIVATE)
            .setOngoing(true)

        val toggleLabel = ctx.getString(
            if (screen.voiceMode == VoiceMode.OFF) R.string.voice_status_always else R.string.voice_status_off,
        )
        val toggle = PendingIntent.getService(
            this,
            1,
            Intent(this, LinkService::class.java).setAction(TOGGLE_VOICE),
            PendingIntent.FLAG_IMMUTABLE,
        )
        builder.addAction(Notification.Action.Builder(null, toggleLabel, toggle).build())
        return builder.build()
    }
}

class Boot : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (Wife.screen.value.paired) LinkService.start(context)
    }
}
