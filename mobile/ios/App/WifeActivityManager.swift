import Foundation
#if canImport(ActivityKit)
import ActivityKit
#endif

/// Manages the iOS Dynamic Island & Lock Screen Live Activity lifecycle cleanly.
final class WifeActivityManager {
    static let shared = WifeActivityManager()

    private init() {}

    func sync(
        enabled: Bool,
        herName: String,
        whisper: String,
        voiceMode: WifeVoiceMode,
        isSpeaking: Bool
    ) {
        #if canImport(ActivityKit)
        guard #available(iOS 16.1, *) else { return }
        if !enabled {
            endAll()
            return
        }
        guard ActivityAuthorizationInfo().areActivitiesEnabled else { return }
        let safeWhisper = whisper.isEmpty ? L("presence.with_you") : whisper
        let state = WifeActivityAttributes.ContentState(
            whisper: safeWhisper,
            voiceMode: voiceMode.rawValue,
            isSpeaking: isSpeaking
        )

        if let existing = Activity<WifeActivityAttributes>.activities.first {
            Task {
                if #available(iOS 16.2, *) {
                    await existing.update(ActivityContent(state: state, staleDate: nil))
                } else {
                    await existing.update(using: state)
                }
            }
        } else {
            let attrs = WifeActivityAttributes(herName: herName)
            do {
                if #available(iOS 16.2, *) {
                    _ = try Activity<WifeActivityAttributes>.request(
                        attributes: attrs,
                        content: ActivityContent(state: state, staleDate: nil),
                        pushType: nil
                    )
                } else {
                    _ = try Activity<WifeActivityAttributes>.request(
                        attributes: attrs,
                        contentState: state,
                        pushType: nil
                    )
                }
            } catch {
                // Ignore Live Activity launch rejection while backgrounded or restricted.
            }
        }
        #endif
    }

    func endAll() {
        #if canImport(ActivityKit)
        guard #available(iOS 16.1, *) else { return }
        for activity in Activity<WifeActivityAttributes>.activities {
            Task {
                if #available(iOS 16.2, *) {
                    await activity.end(nil, dismissalPolicy: .immediate)
                } else {
                    await activity.end(dismissalPolicy: .immediate)
                }
            }
        }
        #endif
    }
}
