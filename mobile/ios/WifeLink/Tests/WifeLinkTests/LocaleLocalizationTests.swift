import Foundation
import WifeLocale
import XCTest

final class LocaleLocalizationTests: XCTestCase {
    private let fullAvailable = ["Base", "en", "zh-Hans", "zh-Hant", "ja"]
    private let onlyZhAvailable = ["Base", "en", "zh", "ja"]

    func testHostUiLangResolvesStrictlyWithoutDeviceOrEnglishDrift() {
        for hostTag in [
            "zh-Hant-TW",
            "zh-Hant-HK",
            "zh-Hant-MO",
            "zh-Hant-CN",
            "zh-TW",
            "zh-HK",
            "zh-MO",
            "zh-Hans-CN",
            "zh-Hans-TW",
            "zh-Hans-HK",
            "zh-Hans-MO",
            "zh-CN",
            "zh-SG",
            "zh",
            "ZH",
        ] {
            XCTAssertEqual(
                LocaleResolver.resolveLocalization(
                    hostUiLang: hostTag,
                    availableLocalizations: fullAvailable
                ),
                "zh-Hans",
                "Expected \(hostTag) to map to zh-Hans"
            )
        }
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                hostUiLang: "zh-Hant-TW",
                availableLocalizations: onlyZhAvailable
            ),
            "zh"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                hostUiLang: "ja",
                availableLocalizations: fullAvailable
            ),
            "ja"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                hostUiLang: "en",
                availableLocalizations: fullAvailable
            ),
            "en"
        )
    }

    func testHostUiLangUnsetOrUnsupportedNeverDriftsToEnglish() {
        for raw in [nil, "", "   ", "fr-FR"] {
            XCTAssertEqual(
                LocaleResolver.resolveLocalization(
                    hostUiLang: raw,
                    availableLocalizations: fullAvailable
                ),
                "zh-Hans"
            )
            XCTAssertEqual(
                LocaleResolver.locale(forHostUiLang: raw).identifier,
                "zh-Hans"
            )
        }
        XCTAssertEqual(LocaleResolver.locale(forHostUiLang: "ja").identifier, "ja")
        XCTAssertEqual(LocaleResolver.locale(forHostUiLang: "en").identifier, "en")
    }

    func testNormalizeHostUiLang() {
        XCTAssertEqual(LocaleResolver.normalizeHostUiLang("zh"), "zh")
        XCTAssertEqual(LocaleResolver.normalizeHostUiLang("ZH-Hant-TW"), "zh")
        XCTAssertEqual(LocaleResolver.normalizeHostUiLang("zh_CN"), "zh")
        XCTAssertEqual(LocaleResolver.normalizeHostUiLang("ja-JP"), "ja")
        XCTAssertEqual(LocaleResolver.normalizeHostUiLang(" EN_us "), "en")
        XCTAssertEqual(LocaleResolver.normalizeHostUiLang(""), "")
        XCTAssertEqual(LocaleResolver.normalizeHostUiLang("   "), "")
        XCTAssertEqual(LocaleResolver.normalizeHostUiLang(nil), "")
        XCTAssertEqual(LocaleResolver.normalizeHostUiLang("fr-FR"), "")
    }

    func testAllFourLocalizableStringsAreKeyAlignedAndZhHantMatchesZhHans() throws {
        let iosRoot = Self.iosRootURL()
        let sharedDir = iosRoot.appendingPathComponent("Shared")
        try assertStringsAligned(
            directory: sharedDir,
            filename: "Localizable.strings",
            regions: ["en", "zh-Hans", "zh-Hant", "ja"]
        )
        let zhHans = try Data(
            contentsOf: sharedDir.appendingPathComponent("zh-Hans.lproj/Localizable.strings")
        )
        let zhHant = try Data(
            contentsOf: sharedDir.appendingPathComponent("zh-Hant.lproj/Localizable.strings")
        )
        XCTAssertEqual(
            zhHant,
            zhHans,
            "Shared/zh-Hant.lproj/Localizable.strings must be byte-identical to zh-Hans (Simplified Chinese only)"
        )
    }

    func testAllFourInfoPlistStringsAreKeyAlignedAndZhHantMatchesZhHans() throws {
        let iosRoot = Self.iosRootURL()
        let appDir = iosRoot.appendingPathComponent("App")
        try assertStringsAligned(
            directory: appDir,
            filename: "InfoPlist.strings",
            regions: ["en", "zh-Hans", "zh-Hant", "ja"]
        )
        let zhHans = try Data(
            contentsOf: appDir.appendingPathComponent("zh-Hans.lproj/InfoPlist.strings")
        )
        let zhHant = try Data(
            contentsOf: appDir.appendingPathComponent("zh-Hant.lproj/InfoPlist.strings")
        )
        XCTAssertEqual(
            zhHant,
            zhHans,
            "App/zh-Hant.lproj/InfoPlist.strings must be byte-identical to zh-Hans (Simplified Chinese only)"
        )
    }

    private static func iosRootURL() -> URL {
        var url = URL(fileURLWithPath: #filePath)
        // .../mobile/ios/WifeLink/Tests/WifeLinkTests/LocaleLocalizationTests.swift -> .../mobile/ios
        for _ in 0..<4 {
            url.deleteLastPathComponent()
        }
        return url
    }

    private func assertStringsAligned(
        directory: URL,
        filename: String,
        regions: [String]
    ) throws {
        var tables: [String: [String: String]] = [:]
        for region in regions {
            let fileURL = directory
                .appendingPathComponent("\(region).lproj")
                .appendingPathComponent(filename)
            XCTAssertTrue(
                FileManager.default.fileExists(atPath: fileURL.path),
                "Missing localization file: \(fileURL.path)"
            )
            let parsed = try Self.parseStringsFile(at: fileURL)
            XCTAssertFalse(parsed.isEmpty, "Localization file is empty: \(fileURL.path)")
            for (key, value) in parsed {
                XCTAssertFalse(
                    value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                    "Empty value for key '\(key)' in \(region).lproj/\(filename)"
                )
            }
            tables[region] = parsed
        }

        let referenceRegion = regions[0]
        let reference = try XCTUnwrap(tables[referenceRegion])
        let referenceKeys = Set(reference.keys)

        for region in regions.dropFirst() {
            let current = try XCTUnwrap(tables[region])
            let currentKeys = Set(current.keys)
            let missing = referenceKeys.subtracting(currentKeys).sorted()
            let extra = currentKeys.subtracting(referenceKeys).sorted()
            XCTAssertTrue(
                missing.isEmpty,
                "\(region).lproj/\(filename) is missing keys: \(missing)"
            )
            XCTAssertTrue(
                extra.isEmpty,
                "\(region).lproj/\(filename) has extra keys: \(extra)"
            )
            for key in referenceKeys.sorted() {
                if let refVal = reference[key], let curVal = current[key] {
                    XCTAssertEqual(
                        Self.extractFormatTokens(refVal),
                        Self.extractFormatTokens(curVal),
                        "Format specifiers mismatch for key '\(key)' in \(region).lproj/\(filename)"
                    )
                }
            }
        }
    }

    private static func parseStringsFile(at url: URL) throws -> [String: String] {
        let data = try Data(contentsOf: url)
        let text = try XCTUnwrap(String(data: data, encoding: .utf8), "Non-UTF-8 strings file: \(url.path)")
        var seenKeys = Set<String>()
        for (idx, rawLine) in text.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard line.hasPrefix("\"") else { continue }
            var keyChars: [Character] = []
            var escaped = false
            var closed = false
            for ch in line.dropFirst() {
                if escaped {
                    keyChars.append(ch)
                    escaped = false
                } else if ch == "\\" {
                    escaped = true
                } else if ch == "\"" {
                    closed = true
                    break
                } else {
                    keyChars.append(ch)
                }
            }
            XCTAssertTrue(closed, "Unterminated key at \(url.lastPathComponent):\(idx + 1)")
            let key = String(keyChars)
            XCTAssertTrue(
                seenKeys.insert(key).inserted,
                "Duplicate key '\(key)' at \(url.lastPathComponent):\(idx + 1)"
            )
        }
        let plist = try PropertyListSerialization.propertyList(from: data, options: [], format: nil)
        guard let dict = plist as? [String: String] else {
            throw NSError(
                domain: "LocaleLocalizationTests",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Failed to parse strings dictionary at \(url.path)"]
            )
        }
        XCTAssertEqual(dict.count, seenKeys.count, "Parsed key count mismatch in \(url.path)")
        return dict
    }

    private static func extractFormatTokens(_ text: String) -> [String] {
        let chars = Array(text)
        var tokens: [String] = []
        var i = 0
        while i < chars.count {
            if chars[i] == "%" {
                if i + 1 < chars.count && chars[i + 1] == "%" {
                    i += 2
                    continue
                }
                var j = i + 1
                while j < chars.count && (chars[j].isNumber || chars[j] == "." || chars[j] == "-" || chars[j] == "+") {
                    j += 1
                }
                if j < chars.count {
                    tokens.append(String(chars[i...j]))
                    i = j + 1
                    continue
                }
            }
            i += 1
        }
        return tokens
    }
}
