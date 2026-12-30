import Foundation
import WifeLocale

/// Thread-safe runtime localization manager shared between the main app and widget extension.
/// Persists the PC-synced UI language strictly in the canonical App Group suite.
enum L10n {
    private static let appGroupId = "group.io.wife.mobile"
    private static let hostUiLangKey = "wife.host.ui_lang"

    private struct CacheEntry {
        let hostUiLang: String
        let localization: String
        let bundle: Bundle
    }

    private static let lock = NSLock()
    private static var cache: CacheEntry?

    static func currentHostUiLang() -> String {
        let groupValue = UserDefaults(suiteName: appGroupId)?.string(forKey: hostUiLangKey)
        return LocaleResolver.normalizeHostUiLang(groupValue)
    }

    @discardableResult
    static func setHostUiLang(_ raw: String?) -> Bool {
        let normalized = LocaleResolver.normalizeHostUiLang(raw)
        lock.lock()
        defer { lock.unlock() }

        let previous = currentHostUiLang()
        if let groupDefaults = UserDefaults(suiteName: appGroupId) {
            if normalized.isEmpty {
                groupDefaults.removeObject(forKey: hostUiLangKey)
            } else {
                groupDefaults.set(normalized, forKey: hostUiLangKey)
            }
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

        lock.lock()
        defer { lock.unlock() }

        if let existing = cache, existing.hostUiLang == hostUiLang {
            return existing
        }

        let base = Bundle.main
        let localization = LocaleResolver.resolveLocalization(
            hostUiLang: hostUiLang.isEmpty ? nil : hostUiLang,
            availableLocalizations: base.localizations
        )
        let bundle = base.path(forResource: localization, ofType: "lproj")
            .flatMap(Bundle.init(path:)) ?? base
        let entry = CacheEntry(
            hostUiLang: hostUiLang,
            localization: localization,
            bundle: bundle
        )
        cache = entry
        return entry
    }

    static func string(_ key: String) -> String {
        activeBundle().localizedString(forKey: key, value: key, table: nil)
    }
}

/// Loads a localized UI string from the dynamically resolved app or extension bundle
/// (`zh-Hans`, `ja`, `en`).
func L(_ key: String) -> String {
    L10n.string(key)
}

/// Formats a localized UI string with positional arguments from the active bundle and locale.
func LF(_ key: String, _ args: CVarArg...) -> String {
    let format = L(key)
    return String(format: format, locale: L10n.activeLocale(), arguments: args)
}
