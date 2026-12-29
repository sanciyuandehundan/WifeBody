import Foundation
#if canImport(ActivityKit)
import ActivityKit
#endif
#if canImport(UIKit)
import UIKit
#endif

/// Voice capture and playback state for the 3-state bottom dock button.
enum WifeVoiceMode: String, CaseIterable, Codable, Sendable {
    case always
    case hold
    case off
}

/// Output routing preference for phone audio.
enum WifeOutputDevice: String, CaseIterable, Codable, Sendable {
    case headphones
    case earpiece
    case speaker
}

/// Harmonized 2D app icon selection.
enum WifeIconStyle: String, CaseIterable, Codable, Sendable {
    case auto
    case dark
    case light

    var alternateIconName: String? {
        switch self {
        case .auto: return nil
        case .dark: return "AppIconDark"
        case .light: return "AppIconLight"
        }
    }
}

/// Actions assignable to the iPhone Action Button and Lock Screen bottom quick controls.
enum WifeQuickActionKind: String, CaseIterable, Codable, Sendable {
    case wake
    case hold
    case type
    case photo
    case mute

    static var actionButtonCases: [WifeQuickActionKind] {
        [.wake, .type, .photo, .mute]
    }

    static var lockButtonCases: [WifeQuickActionKind] {
        [.wake, .hold, .type, .photo, .mute]
    }

    var systemImage: String {
        switch self {
        case .wake: return "waveform"
        case .hold: return "mic"
        case .type: return "keyboard"
        case .photo: return "camera"
        case .mute: return "mic.slash"
        }
    }

    var url: URL {
        URL(string: "wife://action/\(rawValue)")!
    }
}

#if canImport(ActivityKit)
@available(iOS 16.1, *)
struct WifeActivityAttributes: ActivityAttributes {
    public struct ContentState: Codable, Hashable {
        var herName: String
        var whisper: String
        var statusText: String
        var voiceMode: String
        var isSpeaking: Bool
        var isConnected: Bool
        var isBedtime: Bool
        var avatarKey: String
    }

    var companionId: String
}
#endif

/// AppGroup shared state between the main app and `WifeStandByWidget` (read-only on widget side).
struct WifeStandBySharedState: Codable, Equatable, Sendable {
    static let appGroupId = "group.io.wife.mobile"
    private static let storageKey = "wife.standby.shared.state.v1"

    var herName: String
    var whisper: String
    var isBedtime: Bool
    var isConnected: Bool
    var avatarJPEG: Data?
    var updatedAt: TimeInterval

    static func load() -> WifeStandBySharedState? {
        let defaults = UserDefaults(suiteName: appGroupId) ?? UserDefaults.standard
        guard let data = defaults.data(forKey: storageKey) else { return nil }
        return try? JSONDecoder().decode(WifeStandBySharedState.self, from: data)
    }

    func save() {
        let defaults = UserDefaults(suiteName: Self.appGroupId) ?? UserDefaults.standard
        if let data = try? JSONEncoder().encode(self) {
            defaults.set(data, forKey: Self.storageKey)
        }
    }

    static func clear() {
        let defaults = UserDefaults(suiteName: appGroupId) ?? UserDefaults.standard
        defaults.removeObject(forKey: storageKey)
    }
}

#if canImport(UIKit)
/// Shared App Group avatar thumbnail store for Lock Screen Live Activity, Dynamic Island, and StandBy.
/// Keeps a single downscaled 160x160 JPEG thumbnail strictly within WidgetKit/ActivityKit memory limits.
enum WifeSharedAvatarStore {
    static let appGroupId = WifeStandBySharedState.appGroupId
    private static let directoryName = "SharedAvatars"
    private static let fallbackKeyPref = "wife.shared.avatar.key.v1"
    private static let fallbackDataPref = "wife.shared.avatar.jpeg.v1"

    static func sanitizedKey(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }

        var allSafeAscii = true
        for scalar in trimmed.unicodeScalars {
            if !isSafeKeyScalar(scalar) {
                allSafeAscii = false
                break
            }
        }
        if allSafeAscii && trimmed.count <= 64 && !trimmed.hasPrefix("_") && !trimmed.hasSuffix("_") {
            return trimmed
        }

        var prefix = ""
        prefix.reserveCapacity(47)
        var prevUnderscore = false
        for scalar in trimmed.unicodeScalars {
            if isSafeKeyScalar(scalar) && scalar.value != 95 {
                prefix.unicodeScalars.append(scalar)
                prevUnderscore = false
            } else if !prefix.isEmpty && !prevUnderscore {
                prefix.append("_")
                prevUnderscore = true
            }
            if prefix.count >= 47 { break }
        }
        let cleanPrefix = prefix.trimmingCharacters(in: CharacterSet(charactersIn: "_"))
        let suffix = fnv1a64Hex(trimmed)
        return cleanPrefix.isEmpty ? suffix : "\(cleanPrefix)_\(suffix)"
    }

    private static func isSafeKeyScalar(_ scalar: UnicodeScalar) -> Bool {
        let v = scalar.value
        let isDigit = (v >= 48 && v <= 57)
        let isUpper = (v >= 65 && v <= 90)
        let isLower = (v >= 97 && v <= 122)
        return isDigit || isUpper || isLower || v == 45 || v == 95
    }

    private static func fnv1a64Hex(_ text: String) -> String {
        var hash: UInt64 = 0xcbf29ce484222325
        for byte in text.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x100000001b3
        }
        let hex = String(hash, radix: 16, uppercase: false)
        if hex.count < 16 {
            return String(repeating: "0", count: 16 - hex.count) + hex
        }
        return hex
    }

    static func thumbnailJPEG(from image: UIImage, maxDimension: CGFloat = 160, quality: CGFloat = 0.80) -> Data? {
        let w = image.size.width
        let h = image.size.height
        guard w > 0, h > 0 else { return nil }
        let targetSide = min(maxDimension, max(64, min(w, h)))
        let side = targetSide.rounded()
        let scale = max(side / w, side / h)
        let drawW = w * scale
        let drawH = h * scale
        let drawRect = CGRect(
            x: (side - drawW) * 0.5,
            y: (side - drawH) * 0.5,
            width: drawW,
            height: drawH
        )
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let rendered = UIGraphicsImageRenderer(size: CGSize(width: side, height: side), format: format).image { _ in
            image.draw(in: drawRect)
        }
        return rendered.jpegData(compressionQuality: quality)
    }

    @discardableResult
    static func save(image: UIImage?, key rawKey: String) -> (avatarKey: String, jpeg: Data?) {
        let cleanKey = sanitizedKey(rawKey)
        guard let image, !cleanKey.isEmpty, let jpeg = thumbnailJPEG(from: image) else {
            clear()
            return ("", nil)
        }

        if let dir = sharedDirectoryURL() {
            let fm = FileManager.default
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let targetName = "avatar_\(cleanKey).jpg"
            let targetURL = dir.appendingPathComponent(targetName)
            try? jpeg.write(to: targetURL, options: .atomic)
            if let existing = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) {
                for file in existing where file.lastPathComponent != targetName {
                    try? fm.removeItem(at: file)
                }
            }
        }

        if let defaults = UserDefaults(suiteName: appGroupId) {
            defaults.set(cleanKey, forKey: fallbackKeyPref)
            defaults.set(jpeg, forKey: fallbackDataPref)
        }
        return (cleanKey, jpeg)
    }

    static func loadImage(forKey rawKey: String) -> UIImage? {
        let cleanKey = sanitizedKey(rawKey)
        guard !cleanKey.isEmpty else { return nil }

        if let dir = sharedDirectoryURL() {
            let fileURL = dir.appendingPathComponent("avatar_\(cleanKey).jpg")
            if let image = UIImage(contentsOfFile: fileURL.path) {
                return image
            }
        }

        if let defaults = UserDefaults(suiteName: appGroupId),
           defaults.string(forKey: fallbackKeyPref) == cleanKey,
           let data = defaults.data(forKey: fallbackDataPref),
           let image = UIImage(data: data) {
            return image
        }

        if let standByData = WifeStandBySharedState.load()?.avatarJPEG,
           let image = UIImage(data: standByData) {
            return image
        }
        return nil
    }

    static func clear() {
        if let dir = sharedDirectoryURL() {
            let fm = FileManager.default
            if let existing = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) {
                for file in existing {
                    try? fm.removeItem(at: file)
                }
            }
        }
        if let defaults = UserDefaults(suiteName: appGroupId) {
            defaults.removeObject(forKey: fallbackKeyPref)
            defaults.removeObject(forKey: fallbackDataPref)
        }
    }

    private static func sharedDirectoryURL() -> URL? {
        FileManager.default
            .containerURL(forSecurityApplicationGroupIdentifier: appGroupId)?
            .appendingPathComponent(directoryName, isDirectory: true)
    }
}
#endif
