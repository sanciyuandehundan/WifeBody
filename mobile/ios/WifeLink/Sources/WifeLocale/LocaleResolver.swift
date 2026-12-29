import Foundation

/// Deterministic localization identifier resolver for iOS app and widget extension bundles.
/// Supports desktop UI language synchronization (`zh`, `ja`, `en`) and always resolves any
/// `zh*` preference or host language to Simplified Chinese (`zh-Hans`), never Traditional
/// Chinese and never falling back to `en` when Simplified Chinese exists.
public enum LocaleResolver {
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

    /// Resolves the best matching localization identifier from `availableLocalizations`,
    /// prioritizing a synced desktop `hostUiLang` over device `preferredLanguages`.
    public static func resolveLocalization(
        hostUiLang: String?,
        preferredLanguages: [String],
        availableLocalizations: [String]
    ) -> String {
        var canonicalMap: [String: String] = [:]
        var nonBaseOrdered: [String] = []
        for loc in availableLocalizations {
            let trimmed = loc.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let normalized = normalizeTag(trimmed)
            guard normalized != "base" else { continue }
            if canonicalMap[normalized] == nil {
                canonicalMap[normalized] = trimmed
                nonBaseOrdered.append(trimmed)
            }
        }

        if let host = hostUiLang,
           let matched = resolveCandidate(host, canonicalMap: canonicalMap) {
            return matched
        }

        for preferred in preferredLanguages {
            if let matched = resolveCandidate(preferred, canonicalMap: canonicalMap) {
                return matched
            }
        }

        if let english = canonicalMap["en"] {
            return english
        }
        return nonBaseOrdered.first ?? "en"
    }

    /// Resolves the best matching localization identifier from `availableLocalizations`
    /// for the ordered `preferredLanguages` list when no host UI language override is set.
    public static func resolveLocalization(
        preferredLanguages: [String],
        availableLocalizations: [String]
    ) -> String {
        resolveLocalization(
            hostUiLang: nil,
            preferredLanguages: preferredLanguages,
            availableLocalizations: availableLocalizations
        )
    }

    /// Resolves the localized sub-bundle (`.lproj`) inside `baseBundle` for the optional
    /// synced desktop `hostUiLang` and device `preferredLanguages`.
    public static func localizedBundle(
        baseBundle: Bundle,
        hostUiLang: String? = nil,
        preferredLanguages: [String] = Locale.preferredLanguages
    ) -> Bundle {
        let localization = resolveLocalization(
            hostUiLang: hostUiLang,
            preferredLanguages: preferredLanguages,
            availableLocalizations: baseBundle.localizations
        )
        if let path = baseBundle.path(forResource: localization, ofType: "lproj"),
           let subBundle = Bundle(path: path) {
            return subBundle
        }
        return baseBundle
    }

    private static func resolveCandidate(
        _ raw: String,
        canonicalMap: [String: String]
    ) -> String? {
        let subtags = splitSubtags(raw)
        guard let primary = subtags.first else { return nil }

        if primary == "zh" {
            if let hans = canonicalMap["zh-hans"] { return hans }
            if let exactZh = canonicalMap["zh"] { return exactZh }
            return nil
        }

        let joined = subtags.joined(separator: "-")
        if let exact = canonicalMap[joined] {
            return exact
        }
        if let base = canonicalMap[primary] {
            return base
        }
        return nil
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
