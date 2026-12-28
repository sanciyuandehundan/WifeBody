import Foundation
#if canImport(ActivityKit)
import ActivityKit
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
        var whisper: String
        var voiceMode: String
        var isSpeaking: Bool
    }

    var herName: String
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
