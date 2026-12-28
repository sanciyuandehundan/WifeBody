import Foundation

/// Loads a localized UI string from the active app or extension bundle (`en`, `zh-Hans`, `ja`).
func L(_ key: String) -> String {
    NSLocalizedString(key, tableName: nil, bundle: .main, value: key, comment: "")
}

/// Formats a localized UI string with positional arguments from the active bundle.
func LF(_ key: String, _ args: CVarArg...) -> String {
    let format = L(key)
    return String(format: format, locale: Locale.current, arguments: args)
}
