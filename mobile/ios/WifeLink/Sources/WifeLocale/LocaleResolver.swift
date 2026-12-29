import Foundation

/// Deterministic localization identifier resolver for iOS app and widget extension bundles.
/// Ensures `zh-Hant*` / `zh-TW` / `zh-HK` / `zh-MO` resolve to `zh-Hant` (falling back to `zh-Hans`
/// if `zh-Hant` is absent) and that any `zh*` preference never falls back to `en` when Chinese exists.
public enum LocaleResolver {
    private static let traditionalRegions: Set<String> = ["tw", "hk", "mo"]

    /// Resolves the best matching localization identifier from `availableLocalizations`
    /// for the ordered `preferredLanguages` list.
    public static func resolveLocalization(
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

        for preferred in preferredLanguages {
            let subtags = splitSubtags(preferred)
            guard let primary = subtags.first else { continue }

            if primary == "zh" {
                let isTraditional: Bool
                if subtags.contains("hant") {
                    isTraditional = true
                } else if subtags.contains("hans") {
                    isTraditional = false
                } else {
                    isTraditional = subtags.dropFirst().contains(where: { traditionalRegions.contains($0) })
                }
                if isTraditional {
                    if let hant = canonicalMap["zh-hant"] { return hant }
                    if let hans = canonicalMap["zh-hans"] { return hans }
                } else {
                    if let hans = canonicalMap["zh-hans"] { return hans }
                    if let hant = canonicalMap["zh-hant"] { return hant }
                }
                if let exactZh = canonicalMap["zh"] { return exactZh }
                continue
            }

            let joined = subtags.joined(separator: "-")
            if let exact = canonicalMap[joined] {
                return exact
            }
            if let base = canonicalMap[primary] {
                return base
            }
        }

        if let english = canonicalMap["en"] {
            return english
        }
        return nonBaseOrdered.first ?? "en"
    }

    /// Resolves the localized sub-bundle (`.lproj`) inside `baseBundle` for `preferredLanguages`.
    public static func localizedBundle(
        baseBundle: Bundle,
        preferredLanguages: [String] = Locale.preferredLanguages
    ) -> Bundle {
        let localization = resolveLocalization(
            preferredLanguages: preferredLanguages,
            availableLocalizations: baseBundle.localizations
        )
        if let path = baseBundle.path(forResource: localization, ofType: "lproj"),
           let subBundle = Bundle(path: path) {
            return subBundle
        }
        return baseBundle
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
