package io.wife.mobile

import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color

enum class ThemeMode(val key: String) {
    SYSTEM("system"),
    LIGHT("light"),
    DARK("dark");

    companion object {
        fun fromKey(key: String?): ThemeMode = entries.firstOrNull { it.key == key } ?: SYSTEM
    }
}

enum class VoiceMode(val key: String) {
    ALWAYS("always"),
    HOLD("hold"),
    OFF("off");

    companion object {
        fun fromKey(key: String?): VoiceMode = entries.firstOrNull { it.key == key } ?: ALWAYS
    }
}

enum class OutputDevice(val key: String) {
    HEADPHONES("headphones"),
    EARPIECE("earpiece"),
    SPEAKER("speaker");

    companion object {
        fun fromKey(key: String?): OutputDevice = entries.firstOrNull { it.key == key } ?: HEADPHONES
    }
}

enum class IconStyle(val key: String) {
    AUTO("auto"),
    DARK("dark"),
    LIGHT("light");

    companion object {
        fun fromKey(key: String?): IconStyle = entries.firstOrNull { it.key == key } ?: AUTO
    }
}

/** Harmonized Wife Warm Dusk-Rose theme tokens (1:1 v5 Dark Plum & Light Pearl-Blush). */
data class WifePalette(
    val isLight: Boolean,
    val seaBase: Color,
    val sheet: Color,
    val surface: Color,
    val surfaceHigh: Color,
    val glass: Color,
    val glassStrong: Color,
    val glassLiquid: Color,
    val glassSubtle: Color,
    val rimGlass: Color,
    val rimSpecular: Color,
    val rimSubtle: Color,
    val divider: Color,
    val herBubbleFill: Color,
    val herBubbleRim: Color,
    val hisPillFill: Color,
    val textSpoken: Color,
    val textPrimary: Color,
    val textHis: Color,
    val textSecondary: Color,
    val textTertiary: Color,
    val textDanger: Color,
    val accent: Color,
    val accentPeach: Color,
    val accentPlum: Color,
    val accentSoft: Color,
    val onAccent: Color,
    val statusOk: Color,
    val switchOff: Color,
    val outline: Color,
) {
    val accentGradient: Brush
        get() = Brush.linearGradient(listOf(accentPeach, accent, accentPlum))
}

val DarkWifePalette = WifePalette(
    isLight = false,
    seaBase = Color(0xFF160F1D),
    sheet = Color(0xFF201627),
    surface = Color(0xFF271C2F),
    surfaceHigh = Color(0xFF31233A),
    glass = Color(0x8F22162A),
    glassStrong = Color(0xCC22162A),
    glassLiquid = Color(0x85281A32),
    glassSubtle = Color(0x14FFDCD2),
    rimGlass = Color(0x3DFFD2C6),
    rimSpecular = Color(0x57FFF2EE),
    rimSubtle = Color(0x1CFFD6CC),
    divider = Color(0x1AFFD6CE),
    herBubbleFill = Color(0x4D180E22),
    herBubbleRim = Color(0x29FFDCD4),
    hisPillFill = Color(0x38180E22),
    textSpoken = Color(0xFFFFF9F7),
    textPrimary = Color(0xF5FFF7F5),
    textHis = Color(0xD1F8E2DE),
    textSecondary = Color(0xA8F7E0DC),
    textTertiary = Color(0x75F0D4D0),
    textDanger = Color(0xFFF28A9E),
    accent = Color(0xFFE86EA6),
    accentPeach = Color(0xFFF7A68C),
    accentPlum = Color(0xFFA56CE8),
    accentSoft = Color(0x38E86EA6),
    onAccent = Color(0xFFFFF9F7),
    statusOk = Color(0xFF8ED4B0),
    switchOff = Color(0x2EFFE0DA),
    outline = Color(0x38FFCEC6),
)

val LightWifePalette = WifePalette(
    isLight = true,
    seaBase = Color(0xFFFCF7F6),
    sheet = Color(0xFFF6ECEA),
    surface = Color(0xFFFFFBF9),
    surfaceHigh = Color(0xFFF1E3E2),
    glass = Color(0xADFFFBF9),
    glassStrong = Color(0xE6FFFBF9),
    glassLiquid = Color(0xA8FFFCFA),
    glassSubtle = Color(0x14A572D2),
    rimGlass = Color(0x3DE07C9C),
    rimSpecular = Color(0xF0FFFFFF),
    rimSubtle = Color(0x24A572D2),
    divider = Color(0x17291C26),
    herBubbleFill = Color(0x8FFFFCFA),
    herBubbleRim = Color(0x29D6698C),
    hisPillFill = Color(0x70FFFBF9),
    textSpoken = Color(0xFF241722),
    textPrimary = Color(0xF5241722),
    textHis = Color(0xC7422C3C),
    textSecondary = Color(0x9E3A2634),
    textTertiary = Color(0x703A2634),
    textDanger = Color(0xFFC95472),
    accent = Color(0xFFD6698C),
    accentPeach = Color(0xFFE8937E),
    accentPlum = Color(0xFF9A72CC),
    accentSoft = Color(0x29D6698C),
    onAccent = Color(0xFFFFF9F7),
    statusOk = Color(0xFF3B8E64),
    switchOff = Color(0x29291C26),
    outline = Color(0x29291C26),
)
