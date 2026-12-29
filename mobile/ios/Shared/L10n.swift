import Foundation
import WifeLocale

private enum L10nBundle {
    static let missingSentinel = "__WIFE_L10N_MISSING__"
    static let active: Bundle = LocaleResolver.localizedBundle(
        baseBundle: .main,
        preferredLanguages: Locale.preferredLanguages
    )
}

/// Loads a localized UI string from the deterministically resolved app or extension bundle
/// (`en`, `zh-Hans`, `zh-Hant`, `ja`).
func L(_ key: String) -> String {
    let localized = L10nBundle.active.localizedString(
        forKey: key,
        value: L10nBundle.missingSentinel,
        table: nil
    )
    if localized != L10nBundle.missingSentinel {
        return localized
    }
    return Bundle.main.localizedString(forKey: key, value: key, table: nil)
}

/// Formats a localized UI string with positional arguments from the active bundle.
func LF(_ key: String, _ args: CVarArg...) -> String {
    let format = L(key)
    return String(format: format, locale: Locale.current, arguments: args)
}
