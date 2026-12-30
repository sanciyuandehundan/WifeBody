package io.wife.mobile

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.util.Locale

class HostLocaleTest {
    @Test
    fun normalizeHostUiLangMapsSupportedCodesAndDropsUnknown() {
        assertEquals("zh", HostLocale.normalizeHostUiLang("zh"))
        assertEquals("zh", HostLocale.normalizeHostUiLang("ZH-Hant-TW"))
        assertEquals("zh", HostLocale.normalizeHostUiLang("zh_CN"))
        assertEquals("ja", HostLocale.normalizeHostUiLang("ja"))
        assertEquals("ja", HostLocale.normalizeHostUiLang("ja-JP"))
        assertEquals("en", HostLocale.normalizeHostUiLang("en"))
        assertEquals("en", HostLocale.normalizeHostUiLang(" EN_US "))
        assertEquals("", HostLocale.normalizeHostUiLang(""))
        assertEquals("", HostLocale.normalizeHostUiLang("   "))
        assertEquals("", HostLocale.normalizeHostUiLang(null))
        assertEquals("", HostLocale.normalizeHostUiLang("fr-FR"))
    }

    @Test
    fun chineseAlwaysMapsToSimplifiedChineseNeverTraditional() {
        for (tag in listOf("zh", "zh-CN", "zh-Hans", "zh-TW", "zh-Hant", "zh-Hant-HK")) {
            assertEquals("zh-CN", HostLocale.toLanguageTag(tag))
            assertEquals(Locale.SIMPLIFIED_CHINESE, HostLocale.toLocale(tag))
        }
        assertEquals("ja", HostLocale.toLanguageTag("ja"))
        assertEquals(Locale.JAPANESE, HostLocale.toLocale("ja"))
        assertEquals("en", HostLocale.toLanguageTag("en"))
        assertEquals(Locale.ENGLISH, HostLocale.toLocale("en"))
        assertEquals("", HostLocale.toLanguageTag(""))
        assertNull(HostLocale.toLocale(""))
        assertEquals(Locale.SIMPLIFIED_CHINESE, HostLocale.resolvedLocale(""))
        assertEquals(Locale.JAPANESE, HostLocale.resolvedLocale("ja"))
        assertEquals(Locale.ENGLISH, HostLocale.resolvedLocale("en"))
        assertEquals("zh-CN", HostLocale.resolvedLanguageTag(""))
        assertEquals("zh-CN", HostLocale.resolvedLanguageTag("   "))
        assertEquals("zh-CN", HostLocale.resolvedLanguageTag("zh-Hant-TW"))
        assertEquals("ja", HostLocale.resolvedLanguageTag("ja"))
        assertEquals("en", HostLocale.resolvedLanguageTag("en"))
    }
}
