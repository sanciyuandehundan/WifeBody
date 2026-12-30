import Foundation

/// Deterministic localization identifier resolver for iOS app and widget extension bundles.
/// Syncs strictly from PC-synced `ui_lang` (`zh-Hans`, `ja`, `en`), never drifting to device
/// locale or silently falling back to `en` or Traditional Chinese.
public enum LocaleResolver {
    public static let defaultLocalization = "zh-Hans"

    /// Normalizes a desktop host UI language tag to a canonical code (`"zh"`, `"ja"`, `"en"`),
    /// or returns `""` when empty or unsupported.
    public static func normalizeHostUiLang(_ raw: String?) -> String {
        guard let raw else { return "" }
        let subtags = splitSubtags(raw)
        guard let primary = subtags.first else { return "" }
        switch primary {
        case "zh", "ja", "en":
            return primary
        default:
            return ""
        }
    }

    /// Maps PC-synced `ui_lang` to its canonical iOS localization identifier (`zh-Hans`, `ja`, `en`).
    public static func canonicalLocalization(for hostUiLang: String?) -> String {
        switch normalizeHostUiLang(hostUiLang) {
        case "zh":
            return "zh-Hans"
        case "ja":
            return "ja"
        case "en":
            return "en"
        default:
            return defaultLocalization
        }
    }

    /// Returns a `Locale` strictly matching PC-synced `ui_lang` (`zh-Hans`, `ja`, `en`).
    public static func locale(forHostUiLang raw: String?) -> Locale {
        Locale(identifier: canonicalLocalization(for: raw))
    }

    /// Resolves the canonical `.lproj` localization identifier inside `availableLocalizations`
    /// strictly from PC-synced `hostUiLang` (`zh-Hans`, `ja`, `en`).
    public static func resolveLocalization(
        hostUiLang: String?,
        availableLocalizations: [String]
    ) -> String {
        var canonicalMap: [String: String] = [:]
        for loc in availableLocalizations {
            let trimmed = loc.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let normalized = normalizeTag(trimmed)
            guard normalized != "base" else { continue }
            if canonicalMap[normalized] == nil {
                canonicalMap[normalized] = trimmed
            }
        }

        let target = canonicalLocalization(for: hostUiLang)
        if let matched = resolveCandidate(target, canonicalMap: canonicalMap) {
            return matched
        }
        return target
    }

    /// Resolves the single localized `.lproj` bundle inside `baseBundle` for PC-synced `hostUiLang`.
    public static func localizedBundle(
        baseBundle: Bundle,
        hostUiLang: String? = nil
    ) -> Bundle {
        let localization = resolveLocalization(
            hostUiLang: hostUiLang,
            availableLocalizations: baseBundle.localizations
        )
        return baseBundle.path(forResource: localization, ofType: "lproj")
            .flatMap(Bundle.init(path:)) ?? baseBundle
    }

    private static func resolveCandidate(
        _ raw: String,
        canonicalMap: [String: String]
    ) -> String? {
        let subtags = splitSubtags(raw)
        guard let primary = subtags.first else { return nil }

        if primary == "zh" {
            return canonicalMap["zh-hans"] ?? canonicalMap["zh"]
        }

        let joined = subtags.joined(separator: "-")
        return canonicalMap[joined] ?? canonicalMap[primary]
    }

    private static func splitSubtags(_ raw: String) -> [String] {
        raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .split(whereSeparator: { $0 == "-" || $0 == "_" })
            .map(String.init)
            .filter { !$0.isEmpty }
    }

    private static func normalizeTag(_ raw: String) -> String {
        splitSubtags(raw).joined(separator: "-")
    }
}
