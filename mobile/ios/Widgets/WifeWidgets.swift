import ActivityKit
import AppIntents
import SwiftUI
import WidgetKit

@main
struct WifeWidgetBundle: WidgetBundle {
    var body: some Widget {
        WifeLiveActivityWidget()
        WifeStandByWidget()
        #if compiler(>=6.0)
        if #available(iOS 18.0, *) {
            WifeLockLeftControl()
            WifeLockRightControl()
            WifeVoiceControl()
        }
        #endif
    }
}

/// Borderless warm luminous core orb used across Dynamic Island, Lock Screen, and StandBy.
private struct WidgetCoreOrb: View {
    let size: CGFloat

    var body: some View {
        ZStack {
            Circle()
                .fill(
                    RadialGradient(
                        stops: [
                            .init(color: Color(red: 1.0, green: 0.84, blue: 0.75).opacity(0.96), location: 0.0),
                            .init(color: Color(red: 0.97, green: 0.65, blue: 0.55).opacity(0.78), location: 0.38),
                            .init(color: Color(red: 0.91, green: 0.43, blue: 0.65).opacity(0.42), location: 0.72),
                            .init(color: Color(red: 0.65, green: 0.42, blue: 0.91).opacity(0.0), location: 0.98)
                        ],
                        center: .center,
                        startRadius: 0,
                        endRadius: size * 0.5
                    )
                )
        }
        .frame(width: size, height: size)
    }
}

private struct WidgetWaveBars: View {
    let count: Int
    let active: Bool

    var body: some View {
        HStack(spacing: 2.5) {
            ForEach(0..<count, id: \.self) { idx in
                let heights: [CGFloat] = count == 3 ? [7, 13, 9] : [6, 12, 15, 10, 7]
                let h = active ? heights[idx % heights.count] : 5
                Capsule()
                    .fill(
                        LinearGradient(
                            colors: [
                                Color(red: 0.97, green: 0.65, blue: 0.55),
                                Color(red: 0.91, green: 0.43, blue: 0.65)
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
                    .frame(width: 2.8, height: h)
            }
        }
    }
}

/// Dynamic Island (strict Apple HIG bounds: compact 0 text, minimal 0 text, expanded <= 164pt)
/// and Lock Screen Live Activity (~88pt warm frosted banner).
@available(iOS 16.1, *)
struct WifeLiveActivityWidget: Widget {
    var body: some WidgetConfiguration {
        ActivityConfiguration(for: WifeActivityAttributes.self) { context in
            let isVoiceOn = context.state.voiceMode != WifeVoiceMode.off.rawValue
            HStack(spacing: 14) {
                WidgetCoreOrb(size: 42)
                Text(context.state.whisper)
                    .font(.system(size: 16, weight: .regular))
                    .foregroundStyle(Color(red: 1.0, green: 0.976, blue: 0.969))
                    .lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
                if #available(iOS 17.0, *) {
                    Button(intent: WifeToggleVoiceIntent()) {
                        Image(systemName: isVoiceOn ? "mic.fill" : "mic.slash")
                            .font(.system(size: 17, weight: .medium))
                            .foregroundStyle(isVoiceOn ? Color(red: 1.0, green: 0.976, blue: 0.969) : Color(red: 0.91, green: 0.43, blue: 0.65))
                            .frame(width: 44, height: 44)
                            .background(
                                Group {
                                    if isVoiceOn {
                                        LinearGradient(
                                            colors: [
                                                Color(red: 0.97, green: 0.65, blue: 0.55),
                                                Color(red: 0.91, green: 0.43, blue: 0.65),
                                                Color(red: 0.65, green: 0.42, blue: 0.91)
                                            ],
                                            startPoint: .topLeading,
                                            endPoint: .bottomTrailing
                                        )
                                    } else {
                                        Color(red: 0.91, green: 0.43, blue: 0.65).opacity(0.22)
                                    }
                                },
                                in: Circle()
                            )
                    }
                    .buttonStyle(.plain)
                } else {
                    Image(systemName: isVoiceOn ? "mic.fill" : "mic.slash")
                        .font(.system(size: 17, weight: .medium))
                        .foregroundStyle(Color(red: 0.91, green: 0.43, blue: 0.65))
                        .frame(width: 44, height: 44)
                        .background(Color(red: 0.91, green: 0.43, blue: 0.65).opacity(0.22), in: Circle())
                }
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 14)
            .frame(minHeight: 84, maxHeight: 96)
            .activityBackgroundTint(Color(red: 0.133, green: 0.086, blue: 0.165).opacity(0.86))
            .activitySystemActionForegroundColor(Color(red: 1.0, green: 0.969, blue: 0.961))
            .widgetURL(WifeQuickActionKind.wake.url)
        } dynamicIsland: { context in
            let isVoiceOn = context.state.voiceMode != WifeVoiceMode.off.rawValue
            let isAnimating = context.state.voiceMode == WifeVoiceMode.always.rawValue || context.state.isSpeaking
            return DynamicIsland {
                DynamicIslandExpandedRegion(.leading) {
                    HStack(spacing: 8) {
                        WidgetCoreOrb(size: 32)
                        Text(context.attributes.herName)
                            .font(.system(size: 15, weight: .semibold))
                            .foregroundStyle(Color(red: 1.0, green: 0.969, blue: 0.961))
                            .lineLimit(1)
                    }
                }
                DynamicIslandExpandedRegion(.trailing) {
                    WidgetWaveBars(count: 5, active: isAnimating)
                        .padding(.trailing, 4)
                }
                DynamicIslandExpandedRegion(.bottom) {
                    HStack(spacing: 12) {
                        Text(context.state.whisper)
                            .font(.system(size: 15))
                            .foregroundStyle(Color(red: 1.0, green: 0.969, blue: 0.961))
                            .lineLimit(2)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        HStack(spacing: 8) {
                            if #available(iOS 17.0, *) {
                                Button(intent: WifeToggleVoiceIntent()) {
                                    Image(systemName: isVoiceOn ? "mic.fill" : "mic.slash")
                                        .font(.system(size: 16, weight: .medium))
                                        .foregroundStyle(isVoiceOn ? Color(red: 0.086, green: 0.059, blue: 0.114) : Color.white)
                                        .frame(width: 40, height: 40)
                                        .background(
                                            isVoiceOn
                                                ? AnyShapeStyle(LinearGradient(colors: [Color(red: 0.97, green: 0.65, blue: 0.55), Color(red: 0.91, green: 0.43, blue: 0.65)], startPoint: .topLeading, endPoint: .bottomTrailing))
                                                : AnyShapeStyle(Color.white.opacity(0.14)),
                                            in: Circle()
                                        )
                                }
                                .buttonStyle(.plain)
                                Link(destination: WifeQuickActionKind.type.url) {
                                    Image(systemName: "keyboard")
                                        .font(.system(size: 16, weight: .medium))
                                        .foregroundStyle(Color.white)
                                        .frame(width: 40, height: 40)
                                        .background(Color.white.opacity(0.14), in: Circle())
                                }
                            } else {
                                Link(destination: WifeQuickActionKind.type.url) {
                                    Image(systemName: "keyboard")
                                        .font(.system(size: 16, weight: .medium))
                                        .foregroundStyle(Color.white)
                                        .frame(width: 40, height: 40)
                                        .background(Color.white.opacity(0.14), in: Circle())
                                }
                            }
                        }
                    }
                    .padding(.top, 4)
                }
            } compactLeading: {
                WidgetCoreOrb(size: 24)
            } compactTrailing: {
                WidgetWaveBars(count: 3, active: isAnimating)
                    .frame(width: 24, height: 16)
            } minimal: {
                WidgetCoreOrb(size: 24)
            }
            .widgetURL(WifeQuickActionKind.wake.url)
            .keylineTint(Color(red: 0.97, green: 0.65, blue: 0.55))
        }
    }
}

/// StandBy Nightstand companion widget (low-luminance warm core + AppGroup shared name, avatar, whisper & bedtime status).
struct WifeStandByEntry: TimelineEntry {
    let date: Date
    let shared: WifeStandBySharedState?
}

struct WifeStandByProvider: TimelineProvider {
    func placeholder(in context: Context) -> WifeStandByEntry {
        WifeStandByEntry(date: Date(), shared: nil)
    }
    func getSnapshot(in context: Context, completion: @escaping (WifeStandByEntry) -> Void) {
        completion(WifeStandByEntry(date: Date(), shared: WifeStandBySharedState.load()))
    }
    func getTimeline(in context: Context, completion: @escaping (Timeline<WifeStandByEntry>) -> Void) {
        let entry = WifeStandByEntry(date: Date(), shared: WifeStandBySharedState.load())
        let next = Calendar.current.date(byAdding: .minute, value: 15, to: entry.date) ?? entry.date.addingTimeInterval(900)
        completion(Timeline(entries: [entry], policy: .after(next)))
    }
}

struct WifeStandByWidget: Widget {
    let kind: String = "io.wife.mobile.standby"

    var body: some WidgetConfiguration {
        StaticConfiguration(kind: kind, provider: WifeStandByProvider()) { entry in
            let shared = entry.shared
            let avatarImage: UIImage? = shared?.avatarJPEG.flatMap { UIImage(data: $0) }
            let herName = (shared?.herName ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let whisper = (shared?.whisper ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let isBedtime = shared?.isBedtime ?? false

            let content = VStack(spacing: 8) {
                ZStack {
                    WidgetCoreOrb(size: 74)
                    if let avatarImage {
                        Image(uiImage: avatarImage)
                            .resizable()
                            .scaledToFill()
                            .frame(width: 56, height: 56)
                            .mask(
                                RadialGradient(
                                    stops: [
                                        .init(color: .white, location: 0.0),
                                        .init(color: .white, location: 0.68),
                                        .init(color: .clear, location: 1.0)
                                    ],
                                    center: .center,
                                    startRadius: 0,
                                    endRadius: 28
                                )
                            )
                    }
                }
                if !herName.isEmpty {
                    HStack(spacing: 4) {
                        if isBedtime {
                            Image(systemName: "moon.stars.fill")
                                .font(.system(size: 10, weight: .medium))
                                .foregroundStyle(Color(red: 0.96, green: 0.69, blue: 0.67).opacity(0.82))
                        }
                        Text(herName)
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(Color(red: 1.0, green: 0.969, blue: 0.961).opacity(0.92))
                            .lineLimit(1)
                    }
                }
                if !whisper.isEmpty {
                    Text(whisper)
                        .font(.system(size: 11, weight: .regular))
                        .foregroundStyle(Color(red: 0.96, green: 0.85, blue: 0.84).opacity(0.78))
                        .lineLimit(2)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 10)
                } else {
                    Image(systemName: isBedtime ? "moon.zzz" : "waveform")
                        .font(.system(size: 13, weight: .medium))
                        .foregroundStyle(Color(red: 0.96, green: 0.69, blue: 0.67).opacity(0.75))
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .widgetURL(WifeQuickActionKind.wake.url)

            if #available(iOS 17.0, *) {
                content
                    .containerBackground(Color(red: 0.027, green: 0.020, blue: 0.035), for: .widget)
            } else {
                content
                    .background(Color(red: 0.027, green: 0.020, blue: 0.035))
            }
        }
        .configurationDisplayName(L("widget.standby.title"))
        .description(L("widget.standby.description"))
        .supportedFamilies([.systemSmall, .accessoryCircular])
    }
}

#if compiler(>=6.0)
@available(iOS 18.0, *)
struct WifeLockLeftControl: ControlWidget {
    var body: some ControlWidgetConfiguration {
        StaticControlConfiguration(kind: "io.wife.mobile.control.lockLeft") {
            ControlWidgetButton(action: WifeGentleWakeIntent()) {
                Label(L("shortcut.action.wake"), systemImage: "waveform")
            }
        }
        .displayName(LocalizedStringResource("widget.lock_left.title"))
        .description(LocalizedStringResource("widget.lock_left.description"))
    }
}

@available(iOS 18.0, *)
struct WifeLockRightControl: ControlWidget {
    var body: some ControlWidgetConfiguration {
        StaticControlConfiguration(kind: "io.wife.mobile.control.lockRight") {
            ControlWidgetButton(action: WifeQuickPhotoIntent()) {
                Label(L("chat.take_photo"), systemImage: "camera")
            }
        }
        .displayName(LocalizedStringResource("widget.lock_right.title"))
        .description(LocalizedStringResource("widget.lock_right.description"))
    }
}

@available(iOS 18.0, *)
struct WifeVoiceControl: ControlWidget {
    var body: some ControlWidgetConfiguration {
        StaticControlConfiguration(kind: "io.wife.mobile.control.voice") {
            ControlWidgetButton(action: WifeQuickTypeIntent()) {
                Label(L("chat.quick.type"), systemImage: "keyboard")
            }
        }
        .displayName(LocalizedStringResource("widget.voice.title"))
        .description(LocalizedStringResource("widget.voice.description"))
    }
}
#endif
