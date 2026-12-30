package io.wife.mobile

import android.app.LocaleManager
import android.content.Context
import android.content.res.Configuration
import android.os.Build
import android.os.LocaleList
import java.util.Locale

/**
 * Deterministic host UI language normalization and Android locale synchronization.
 * Any `zh*` host language always maps to Simplified Chinese (`zh-CN` / `values-zh`),
 * never Traditional Chinese.
 */
object HostLocale {
    const val PREF_KEY = "hostUiLang"

    fun normalizeHostUiLang(raw: String?): String {
        val trimmed = raw?.trim().orEmpty()
        if (trimmed.isEmpty()) return ""
        val primary = trimmed
            .lowercase(Locale.ROOT)
            .split('-', '_')
            .firstOrNull { it.isNotEmpty() }
            ?: return ""
        return when (primary) {
            "zh", "ja", "en" -> primary
            else -> ""
        }
    }

    fun toLanguageTag(hostUiLang: String): String = when (normalizeHostUiLang(hostUiLang)) {
        "zh" -> "zh-CN"
        "ja" -> "ja"
        "en" -> "en"
        else -> ""
    }

    fun toLocale(hostUiLang: String): Locale? = when (normalizeHostUiLang(hostUiLang)) {
        "zh" -> Locale.SIMPLIFIED_CHINESE
        "ja" -> Locale.JAPANESE
        "en" -> Locale.ENGLISH
        else -> null
    }

    fun resolvedLocale(hostUiLang: String): Locale = toLocale(hostUiLang) ?: Locale.SIMPLIFIED_CHINESE

    fun loadPersisted(context: Context): String {
        val raw = context.getSharedPreferences("wife", Context.MODE_PRIVATE).getString(PREF_KEY, "")
        return normalizeHostUiLang(raw)
    }

    fun applyToContext(base: Context, hostUiLang: String): Context {
        val locale = resolvedLocale(hostUiLang)
        val config = Configuration(base.resources.configuration)
        config.setLocale(locale)
        config.setLocales(LocaleList(locale))
        return base.createConfigurationContext(config)
    }

    fun applyApplicationLocales(context: Context, hostUiLang: String) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) return
        val manager = context.getSystemService(LocaleManager::class.java) ?: return
        val desiredTag = toLanguageTag(hostUiLang)
        val currentTags = manager.applicationLocales.toLanguageTags()
        if (currentTags == desiredTag) return
        manager.applicationLocales = if (desiredTag.isEmpty()) {
            LocaleList.getEmptyLocaleList()
        } else {
            LocaleList.forLanguageTags(desiredTag)
        }
    }
}
