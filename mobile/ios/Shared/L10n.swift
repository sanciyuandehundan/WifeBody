import Foundation
import WifeLocale

/// Thread-safe runtime localization manager shared between the main app and widget extension.
/// Persists the synced desktop UI language to both the App Group suite (for widgets) and
/// `UserDefaults.standard` (fallback for free signing profiles without App Group entitlements).
enum L10n {
    private static let appGroupId = "group.io.wife.mobile"
    private static let hostUiLangKey = "wife.host.ui_lang"
    private static let missingSentinel = "__WIFE_L10N_MISSING__"

    private struct CacheEntry {
        let hostUiLang: String
        let preferredLanguages: [String]
        let localization: String
        let bundle: Bundle
    }

    private static let lock = NSLock()
    private static var cache: CacheEntry?

    static func currentHostUiLang() -> String {
        if let groupValue = UserDefaults(suiteName: appGroupId)?.string(forKey: hostUiLangKey) {
            let normalized = LocaleResolver.normalizeHostUiLang(groupValue)
            if !normalized.isEmpty {
                return normalized
            }
        }
        let standardValue = UserDefaults.standard.string(forKey: hostUiLangKey)
        return LocaleResolver.normalizeHostUiLang(standardValue)
    }

    @discardableResult
    static func setHostUiLang(_ raw: String?) -> Bool {
        let normalized = LocaleResolver.normalizeHostUiLang(raw)
        lock.lock()
        defer { lock.unlock() }

        let previous = currentHostUiLang()
        let groupDefaults = UserDefaults(suiteName: appGroupId)
        if normalized.isEmpty {
            groupDefaults?.removeObject(forKey: hostUiLangKey)
            UserDefaults.standard.removeObject(forKey: hostUiLangKey)
        } else {
            groupDefaults?.set(normalized, forKey: hostUiLangKey)
            UserDefaults.standard.set(normalized, forKey: hostUiLangKey)
        }
        cache = nil
        return normalized != previous
    }

    static func activeLocalization() -> String {
        resolveEntry().localization
    }

    static func activeLocale() -> Locale {
        Locale(identifier: activeLocalization())
    }

    static func activeBundle() -> Bundle {
        resolveEntry().bundle
    }

    private static func resolveEntry() -> CacheEntry {
        let hostUiLang = currentHostUiLang()
        let preferred = Locale.preferredLanguages

        lock.lock()
        defer { lock.unlock() }

        if let existing = cache,
           existing.hostUiLang == hostUiLang,
           existing.preferredLanguages == preferred {
            return existing
        }

        let base = Bundle.main
        let localization = LocaleResolver.resolveLocalization(
            hostUiLang: hostUiLang.isEmpty ? nil : hostUiLang,
            preferredLanguages: preferred,
            availableLocalizations: base.localizations
        )
        let bundle: Bundle
        if let path = base.path(forResource: localization, ofType: "lproj"),
           let subBundle = Bundle(path: path) {
            bundle = subBundle
        } else if let hyphenPath = base.path(
            forResource: localization.replacingOccurrences(of: "_", with: "-"),
            ofType: "lproj"
        ), let subBundle = Bundle(path: hyphenPath) {
            bundle = subBundle
        } else {
            bundle = base
        }
        let entry = CacheEntry(
            hostUiLang: hostUiLang,
            preferredLanguages: preferred,
            localization: localization,
            bundle: bundle
        )
        cache = entry
        return entry
    }

    static func string(_ key: String) -> String {
        let localized = activeBundle().localizedString(
            forKey: key,
            value: missingSentinel,
            table: nil
        )
        if localized != missingSentinel {
            return localized
        }
        return Bundle.main.localizedString(forKey: key, value: key, table: nil)
    }
}

/// Loads a localized UI string from the dynamically resolved app or extension bundle
/// (`en`, `zh-Hans`, `ja`).
func L(_ key: String) -> String {
    L10n.string(key)
}

/// Formats a localized UI string with positional arguments from the active bundle and locale.
func LF(_ key: String, _ args: CVarArg...) -> String {
    let format = L(key)
    return String(format: format, locale: L10n.activeLocale(), arguments: args)
}
