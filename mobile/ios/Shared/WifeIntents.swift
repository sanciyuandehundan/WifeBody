import AppIntents
import Foundation

struct WifeWakeIntent: AppIntent {
    static var title: LocalizedStringResource = "intent.wake.title"
    static var description = IntentDescription("intent.wake.description")
    static var openAppWhenRun: Bool = true

    @MainActor
    func perform() async throws -> some IntentResult {
        #if !WIFE_WIDGET_EXTENSION
        Wife.shared.applyQuickAction(.wake)
        #endif
        return .result()
    }
}

struct WifeHoldToTalkIntent: AppIntent {
    static var title: LocalizedStringResource = "intent.hold.title"
    static var description = IntentDescription("intent.hold.description")
    static var openAppWhenRun: Bool = true

    @MainActor
    func perform() async throws -> some IntentResult {
        #if !WIFE_WIDGET_EXTENSION
        Wife.shared.applyQuickAction(.hold)
        #endif
        return .result()
    }
}

struct WifeQuickTypeIntent: AppIntent {
    static var title: LocalizedStringResource = "intent.type.title"
    static var description = IntentDescription("intent.type.description")
    static var openAppWhenRun: Bool = true

    @MainActor
    func perform() async throws -> some IntentResult {
        #if !WIFE_WIDGET_EXTENSION
        Wife.shared.applyQuickAction(.type)
        #endif
        return .result()
    }
}

struct WifeQuickPhotoIntent: AppIntent {
    static var title: LocalizedStringResource = "intent.photo.title"
    static var description = IntentDescription("intent.photo.description")
    static var openAppWhenRun: Bool = true

    @MainActor
    func perform() async throws -> some IntentResult {
        #if !WIFE_WIDGET_EXTENSION
        Wife.shared.applyQuickAction(.photo)
        #endif
        return .result()
    }
}

struct WifeMuteIntent: AudioPlaybackIntent {
    static var title: LocalizedStringResource = "intent.mute.title"
    static var description = IntentDescription("intent.mute.description")
    static var openAppWhenRun: Bool = false

    @MainActor
    func perform() async throws -> some IntentResult {
        #if !WIFE_WIDGET_EXTENSION
        Wife.shared.applyQuickAction(.mute)
        #endif
        return .result()
    }
}

struct WifeToggleVoiceIntent: AudioPlaybackIntent {
    static var title: LocalizedStringResource = "intent.toggle_voice.title"
    static var description = IntentDescription("intent.toggle_voice.description")
    static var openAppWhenRun: Bool = false

    @MainActor
    func perform() async throws -> some IntentResult {
        #if !WIFE_WIDGET_EXTENSION
        Wife.shared.cycleVoiceQuick()
        #endif
        return .result()
    }
}

#if !WIFE_WIDGET_EXTENSION
struct WifeAppShortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(
            intent: WifeWakeIntent(),
            phrases: [
                "Wake \(.applicationName)",
                "Talk to \(.applicationName)"
            ],
            shortTitle: "intent.wake.short",
            systemImageName: "waveform"
        )
        AppShortcut(
            intent: WifeQuickTypeIntent(),
            phrases: [
                "Type to \(.applicationName)",
                "Message \(.applicationName)"
            ],
            shortTitle: "intent.type.short",
            systemImageName: "keyboard"
        )
        AppShortcut(
            intent: WifeQuickPhotoIntent(),
            phrases: [
                "Share photo with \(.applicationName)"
            ],
            shortTitle: "intent.photo.short",
            systemImageName: "camera"
        )
        AppShortcut(
            intent: WifeMuteIntent(),
            phrases: [
                "Mute \(.applicationName)"
            ],
            shortTitle: "intent.mute.short",
            systemImageName: "mic.slash"
        )
    }
}
#endif
