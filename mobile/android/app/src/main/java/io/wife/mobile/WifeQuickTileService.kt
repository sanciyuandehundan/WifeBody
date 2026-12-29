package io.wife.mobile

import android.os.Build
import android.service.quicksettings.Tile
import android.service.quicksettings.TileService

/** Android Quick Settings Tile toggling companion voice state between Always Listening and Off. */
class WifeQuickTileService : TileService() {
    override fun onStartListening() {
        super.onStartListening()
        syncTile()
    }

    override fun onClick() {
        super.onClick()
        Wife.cycleVoiceQuick()
        syncTile()
    }

    private fun syncTile() {
        val tile = qsTile ?: return
        val ctx = Wife.localizedContext(this)
        val mode = Wife.screen.value.voiceMode
        val active = mode != VoiceMode.OFF
        tile.label = ctx.getString(R.string.qs_tile_label)
        if (Build.VERSION.SDK_INT >= 29) {
            tile.subtitle = ctx.getString(
                when (mode) {
                    VoiceMode.ALWAYS -> R.string.voice_status_always
                    VoiceMode.HOLD -> R.string.voice_status_hold
                    VoiceMode.OFF -> R.string.voice_status_off
                }
            )
        }
        tile.state = if (active) Tile.STATE_ACTIVE else Tile.STATE_INACTIVE
        tile.updateTile()
    }
}
