package io.wife.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FluidSeaAndThemeTest {
    @Test
    fun stateCoupledCadenceMatchesV5Blueprint() {
        assertEquals(0.14f to 0.14f, FluidSeaField.targetCadence(VoiceMode.OFF, isHoldingVoice = false, isStreamingReply = false))
        assertEquals(0.22f to 0.22f, FluidSeaField.targetCadence(VoiceMode.HOLD, isHoldingVoice = false, isStreamingReply = false))
        assertEquals(0.30f to 0.28f, FluidSeaField.targetCadence(VoiceMode.ALWAYS, isHoldingVoice = false, isStreamingReply = false))
        assertEquals(0.88f to 0.56f, FluidSeaField.targetCadence(VoiceMode.HOLD, isHoldingVoice = true, isStreamingReply = false))
        assertEquals(0.94f to 0.68f, FluidSeaField.targetCadence(VoiceMode.ALWAYS, isHoldingVoice = false, isStreamingReply = true))
    }

    @Test
    fun fluidSeaRendersDistinctOpaqueDarkAndLightFields() {
        val darkField = FluidSeaField()
        darkField.step(0.016f, isLight = false, voiceMode = VoiceMode.ALWAYS, isHoldingVoice = false, isStreamingReply = false, reduceMotion = false)
        darkField.render()

        val lightField = FluidSeaField()
        lightField.step(0.016f, isLight = true, voiceMode = VoiceMode.ALWAYS, isHoldingVoice = false, isStreamingReply = false, reduceMotion = false)
        lightField.render()

        assertEquals(72 * 156, darkField.pixels.size)
        val darkCenter = darkField.pixels[(156 / 2) * 72 + (72 / 2)]
        val lightCenter = lightField.pixels[(156 / 2) * 72 + (72 / 2)]
        assertEquals(0xFF, (darkCenter ushr 24) and 0xFF)
        assertEquals(0xFF, (lightCenter ushr 24) and 0xFF)
        assertNotEquals(darkCenter, lightCenter)

        val darkLuma = ((darkCenter ushr 16) and 0xFF) + ((darkCenter ushr 8) and 0xFF) + (darkCenter and 0xFF)
        val lightLuma = ((lightCenter ushr 16) and 0xFF) + ((lightCenter ushr 8) and 0xFF) + (lightCenter and 0xFF)
        assertTrue(lightLuma > darkLuma)
    }

    @Test
    fun thinTerminalEnumsAndSensorSummaryAreDeterministic() {
        assertEquals(ThemeMode.SYSTEM, ThemeMode.fromKey("unknown"))
        assertEquals(ThemeMode.LIGHT, ThemeMode.fromKey("light"))
        assertEquals(ThemeMode.DARK, ThemeMode.fromKey("dark"))

        assertEquals(VoiceMode.ALWAYS, VoiceMode.fromKey(null))
        assertEquals(VoiceMode.HOLD, VoiceMode.fromKey("hold"))
        assertEquals(VoiceMode.OFF, VoiceMode.fromKey("off"))

        assertEquals(OutputDevice.HEADPHONES, OutputDevice.fromKey("invalid"))
        assertEquals(OutputDevice.EARPIECE, OutputDevice.fromKey("earpiece"))
        assertEquals(OutputDevice.SPEAKER, OutputDevice.fromKey("speaker"))

        assertEquals(IconStyle.AUTO, IconStyle.fromKey(null))
        assertEquals(IconStyle.DARK, IconStyle.fromKey("dark"))
        assertEquals(IconStyle.LIGHT, IconStyle.fromKey("light"))

        val defaultScreen = Screen()
        assertEquals(3, defaultScreen.enabledSensorCount)
        assertEquals(
            5,
            defaultScreen.copy(stepsSenseEnabled = true, locationSenseEnabled = true).enabledSensorCount,
        )
    }
}
