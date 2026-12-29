import Foundation
#if canImport(ActivityKit)
import ActivityKit
#endif

/// Immutable snapshot describing the companion state rendered on Lock Screen & Dynamic Island.
struct WifeActivitySnapshot: Equatable {
    var enabled: Bool
    var companionId: String
    var herName: String
    var whisper: String
    var statusText: String
    var voiceMode: WifeVoiceMode
    var isSpeaking: Bool
    var isConnected: Bool
    var isBedtime: Bool
    var avatarKey: String
}

/// Manages the iOS Dynamic Island & Lock Screen Live Activity lifecycle cleanly.
final class WifeActivityManager {
    static let shared = WifeActivityManager()

    #if canImport(ActivityKit)
    private let stateLock = NSLock()
    private var generation: UInt64 = 0
    private var desiredEnabled = false
    private var pendingTask: Task<Void, Never>?
    #endif

    private init() {}

    func sync(_ snapshot: WifeActivitySnapshot) {
        if Thread.isMainThread {
            syncOnMain(snapshot)
        } else {
            DispatchQueue.main.async { [weak self] in
                self?.syncOnMain(snapshot)
            }
        }
    }

    func endAll() {
        if Thread.isMainThread {
            endAllOnMain()
        } else {
            DispatchQueue.main.async { [weak self] in
                self?.endAllOnMain()
            }
        }
    }

    #if canImport(ActivityKit)
    private func nextGeneration(enabled: Bool) -> UInt64 {
        stateLock.lock()
        defer { stateLock.unlock() }
        generation &+= 1
        desiredEnabled = enabled
        return generation
    }

    private func isCurrentSync(generation expected: UInt64) -> Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return desiredEnabled && generation == expected
    }

    private func isDesiredEnabled() -> Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return desiredEnabled
    }
    #endif

    private func syncOnMain(_ snapshot: WifeActivitySnapshot) {
        #if canImport(ActivityKit)
        guard #available(iOS 16.1, *) else { return }
        if !snapshot.enabled {
            endAllOnMain()
            return
        }
        guard ActivityAuthorizationInfo().areActivitiesEnabled else { return }

        let safeName = Self.clampSingleLine(snapshot.herName, maxLength: 32, fallback: L("her.default_name"))
        let safeWhisper = Self.clampSingleLine(snapshot.whisper, maxLength: 120, fallback: L("presence.with_you"))
        let safeStatus = Self.clampSingleLine(snapshot.statusText, maxLength: 32, fallback: L("presence.with_you"))
        let safeCompanionId = snapshot.companionId.isEmpty ? "default" : String(snapshot.companionId.prefix(48))

        let state = WifeActivityAttributes.ContentState(
            herName: safeName,
            whisper: safeWhisper,
            statusText: safeStatus,
            voiceMode: snapshot.voiceMode.rawValue,
            isSpeaking: snapshot.isSpeaking,
            isConnected: snapshot.isConnected,
            isBedtime: snapshot.isBedtime,
            avatarKey: snapshot.avatarKey
        )

        let myGen = nextGeneration(enabled: true)
        let previousTask = pendingTask
        pendingTask = Task { [weak self] in
            await previousTask?.value
            guard let self, self.isCurrentSync(generation: myGen) else { return }

            let existingAll = Activity<WifeActivityAttributes>.activities
            let liveActivities = existingAll.filter { $0.activityState == .active || $0.activityState == .stale }
            let staleActivities = existingAll.filter { $0.activityState != .active && $0.activityState != .stale }

            for defunct in staleActivities {
                await Self.endActivity(defunct)
            }
            if liveActivities.count > 1 {
                for extra in liveActivities.dropFirst() {
                    await Self.endActivity(extra)
                }
            }

            guard self.isCurrentSync(generation: myGen) else { return }

            if let primary = liveActivities.first {
                guard Self.currentState(of: primary) != state else { return }
                if #available(iOS 16.2, *) {
                    await primary.update(ActivityContent(state: state, staleDate: nil))
                } else {
                    await primary.update(using: state)
                }
            } else {
                let attrs = WifeActivityAttributes(companionId: safeCompanionId)
                do {
                    let created: Activity<WifeActivityAttributes>
                    if #available(iOS 16.2, *) {
                        created = try Activity<WifeActivityAttributes>.request(
                            attributes: attrs,
                            content: ActivityContent(state: state, staleDate: nil),
                            pushType: nil
                        )
                    } else {
                        created = try Activity<WifeActivityAttributes>.request(
                            attributes: attrs,
                            contentState: state,
                            pushType: nil
                        )
                    }
                    if !self.isDesiredEnabled() {
                        await Self.endActivity(created)
                    }
                } catch {
                    // Ignore Live Activity launch rejection while backgrounded or restricted.
                }
            }
        }
        #endif
    }

    private func endAllOnMain() {
        #if canImport(ActivityKit)
        guard #available(iOS 16.1, *) else { return }
        _ = nextGeneration(enabled: false)
        let previousTask = pendingTask
        pendingTask = Task { [weak self] in
            await previousTask?.value
            guard let self, !self.isDesiredEnabled() else { return }
            let activities = Activity<WifeActivityAttributes>.activities
            for activity in activities {
                await Self.endActivity(activity)
            }
        }
        #endif
    }

    #if canImport(ActivityKit)
    @available(iOS 16.1, *)
    private static func currentState(of activity: Activity<WifeActivityAttributes>) -> WifeActivityAttributes.ContentState {
        if #available(iOS 16.2, *) {
            return activity.content.state
        }
        return activity.contentState
    }

    @available(iOS 16.1, *)
    private static func endActivity(_ activity: Activity<WifeActivityAttributes>) async {
        if #available(iOS 16.2, *) {
            await activity.end(nil, dismissalPolicy: .immediate)
        } else {
            await activity.end(dismissalPolicy: .immediate)
        }
    }
    #endif

    /// Collapses line breaks and clamps payload length so ActivityKit's 4 KB limit is never exceeded.
    private static func clampSingleLine(_ raw: String, maxLength: Int, fallback: String) -> String {
        var collapsed = ""
        collapsed.reserveCapacity(min(raw.count, maxLength + 4))
        var prevSpace = true
        for ch in raw {
            if ch.isNewline || ch.isWhitespace {
                if !prevSpace {
                    collapsed.append(" ")
                    prevSpace = true
                }
            } else {
                collapsed.append(ch)
                prevSpace = false
            }
            if collapsed.count >= maxLength + 1 {
                break
            }
        }
        let cleaned = collapsed.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return fallback }
        if cleaned.count > maxLength {
            return String(cleaned.prefix(max(1, maxLength - 3))) + "..."
        }
        return cleaned
    }
}
