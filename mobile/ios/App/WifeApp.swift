import BackgroundTasks
import SwiftUI
import UIKit

@main
struct WifeApp: App {
    @StateObject private var wife = Wife.shared
    @Environment(\.scenePhase) private var phase

    init() {
        // iOS wakes the app periodically to fetch new messages from the home PC without a third-party push relay.
        BGTaskScheduler.shared.register(forTaskWithIdentifier: Wife.fetchTask, using: nil) { task in
            guard let refreshTask = task as? BGAppRefreshTask else {
                task.setTaskCompleted(success: false)
                return
            }
            Wife.shared.fetch(refreshTask)
        }
    }

    var body: some Scene {
        WindowGroup {
            Group {
                if wife.paired { ChatView() } else { PairingView() }
            }
            .id(wife.hostUiLang)
            .environment(\.locale, L10n.activeLocale())
            .environmentObject(wife)
            .preferredColorScheme(wife.appearance.scheme)
            .tint(T.accent)
            .onAppear {
                wife.foreground()
                wife.syncLiveActivity()
            }
            .onOpenURL { url in
                let s = url.absoluteString.trimmingCharacters(in: .whitespacesAndNewlines)
                if s.hasPrefix("wife://pair?") {
                    wife.pair(s)
                } else if s.hasPrefix("wife://here?") {
                    wife.applyHereURI(s)
                } else if s.hasPrefix("wife://action/") {
                    let actionRaw = String(s.dropFirst("wife://action/".count))
                    if let kind = WifeQuickActionKind(rawValue: actionRaw) {
                        wife.applyQuickAction(kind)
                    }
                }
            }
        }
        .onChange(of: phase) { now in
            if now == .active {
                wife.foreground()
                wife.syncLiveActivity()
            } else if now == .background {
                wife.background()
                wife.syncLiveActivity()
            }
        }
    }
}

enum AppearanceMode: String, CaseIterable {
    case system, light, dark

    var scheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .light: return .light
        case .dark: return .dark
        }
    }

    var title: String {
        switch self {
        case .system: return L("appearance.system")
        case .light: return L("appearance.light")
        case .dark: return L("appearance.dark")
        }
    }
}

/// First-launch pairing screen until the phone scans the PC host's one-time QR code.
struct PairingView: View {
    @EnvironmentObject var wife: Wife
    @Environment(\.colorScheme) private var colorScheme
    @State var scanning = false

    var body: some View {
        ZStack {
            FluidSeaBackdrop(
                voiceMode: .hold,
                isHoldingVoice: false,
                isStreamingReply: false,
                burstToken: wife.seaBurstToken,
                burstAmount: wife.seaBurstAmount
            )

            VStack(spacing: 24) {
                Spacer(minLength: 24)

                LivingCoreView(avatar: wife.avatar, isSpeaking: false) {
                    wife.triggerSeaBurst(0.72)
                    wife.playHaptic(.soft)
                }

                VStack(spacing: 10) {
                    Text(L("pair.welcome_title"))
                        .font(.system(size: 22, weight: .semibold))
                        .foregroundStyle(T.textSpoken)
                        .multilineTextAlignment(.center)
                    Text(L("pair.welcome_body"))
                        .font(.system(size: 15))
                        .foregroundStyle(T.textSecondary)
                        .multilineTextAlignment(.center)
                        .lineSpacing(4)
                }
                .padding(.horizontal, 24)

                VStack(spacing: 12) {
                    Button {
                        scanning = true
                    } label: {
                        Text(L("pair.scan_button"))
                            .font(.system(size: 16, weight: .semibold))
                            .foregroundStyle(T.onAccent)
                            .frame(maxWidth: .infinity, minHeight: 50)
                            .background(T.accentGradient(colorScheme), in: Capsule())
                    }
                    .buttonStyle(.plain)

                    Button {
                        let text = (UIPasteboard.general.string ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                        if text.hasPrefix("wife://pair?") {
                            wife.pair(text)
                        } else {
                            wife.note = L("pair.clipboard_missing")
                        }
                    } label: {
                        Text(L("pair.paste_button"))
                            .font(.system(size: 15, weight: .medium))
                            .foregroundStyle(T.textPrimary)
                            .frame(maxWidth: .infinity, minHeight: 46)
                            .liquidGlass(Capsule(), strong: false)
                    }
                    .buttonStyle(.plain)
                }
                .padding(.horizontal, 28)

                if !wife.note.isEmpty {
                    Text(wife.note)
                        .font(.system(size: 13))
                        .foregroundStyle(T.textSecondary)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 28)
                }

                Spacer()
            }
        }
        .sheet(isPresented: $scanning) { ScanSheet(done: { scanning = false }) }
    }
}

/// Camera QR scanner sheet (auto-distinguishes one-time pairing codes from address codes by URI prefix).
struct ScanSheet: View {
    @EnvironmentObject var wife: Wife
    let done: () -> Void
    var cancel: (() -> Void)? = nil

    var body: some View {
        Scanner(found: { qr in
            done()
            let trimmed = qr.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.hasPrefix("wife://pair?") {
                wife.pair(trimmed)
            } else if trimmed.hasPrefix("wife://here?") {
                wife.applyHereURI(trimmed)
            } else if !trimmed.isEmpty {
                wife.addressNote = L("pair.unrecognized_qr")
            }
        }, cancel: {
            (cancel ?? done)()
        })
        .ignoresSafeArea()
    }
}
