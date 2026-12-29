import Foundation
import WifeLocale
import XCTest

final class LocaleLocalizationTests: XCTestCase {
    private let fullAvailable = ["Base", "en", "zh-Hans", "zh-Hant", "ja"]
    private let missingHantAvailable = ["Base", "en", "zh-Hans", "ja"]
    private let missingHansAvailable = ["Base", "en", "zh-Hant", "ja"]

    func testPreferredLanguageMapping() {
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-Hant-TW", "en-TW"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hant"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-Hant-HK", "en-US"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hant"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-Hant-MO"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hant"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-TW", "en-US"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hant"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-HK"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hant"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-MO"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hant"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-Hans-CN", "en-US"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hans"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-Hans-TW", "en-TW"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hans"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-Hans-HK"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hans"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-Hans-MO"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hans"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-Hant-CN", "en-US"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hant"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-CN"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hans"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-SG"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hans"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hans"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["ja-JP", "en-US"],
                availableLocalizations: fullAvailable
            ),
            "ja"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["en-US"],
                availableLocalizations: fullAvailable
            ),
            "en"
        )
    }

    func testChineseNeverFallsBackToEnglishWhenAnyChineseBundleExists() {
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-Hant-TW", "en-TW"],
                availableLocalizations: missingHantAvailable
            ),
            "zh-Hans"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-TW", "en-US"],
                availableLocalizations: missingHantAvailable
            ),
            "zh-Hans"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["zh-Hans-CN", "en-US"],
                availableLocalizations: missingHansAvailable
            ),
            "zh-Hant"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["fr-FR", "zh-Hant-TW"],
                availableLocalizations: fullAvailable
            ),
            "zh-Hant"
        )
        XCTAssertEqual(
            LocaleResolver.resolveLocalization(
                preferredLanguages: ["fr-FR"],
                availableLocalizations: fullAvailable
            ),
            "en"
        )
    }

    func testAllFourLocalizableStringsAreKeyAlignedAndNonEmpty() throws {
        let iosRoot = Self.iosRootURL()
        try assertStringsAligned(
            directory: iosRoot.appendingPathComponent("Shared"),
            filename: "Localizable.strings",
            regions: ["en", "zh-Hans", "zh-Hant", "ja"]
        )
    }

    func testAllFourInfoPlistStringsAreKeyAlignedAndNonEmpty() throws {
        let iosRoot = Self.iosRootURL()
        try assertStringsAligned(
            directory: iosRoot.appendingPathComponent("App"),
            filename: "InfoPlist.strings",
            regions: ["en", "zh-Hans", "zh-Hant", "ja"]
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
