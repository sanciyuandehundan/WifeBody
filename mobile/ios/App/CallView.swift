import SwiftUI

/// Optional minimal voice-session overlay aligned with the warm dusk-rose thin-terminal design
/// (zero manual living-state mode switchers).
struct CallView: View {
    @EnvironmentObject private var wife: Wife
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @State private var since = Date()

    var body: some View {
        ZStack {
            FluidSeaBackdrop(
                voiceMode: wife.voiceMode,
                isHoldingVoice: false,
                isStreamingReply: wife.isStreamingReply,
                burstToken: wife.seaBurstToken,
                burstAmount: wife.seaBurstAmount
            )

            VStack(spacing: 18) {
                Spacer(minLength: 16)
                LivingCoreView(avatar: wife.avatar, isSpeaking: wife.isStreamingReply) {
                    wife.triggerSeaBurst(0.76)
                }
                Text(wife.her)
                    .font(.title.bold())
                    .foregroundStyle(T.textPrimary)
                HStack(spacing: 8) {
                    Text(wife.presence)
                    Text(since, style: .timer).monospacedDigit().fixedSize()
                }
                .font(.subheadline)
                .foregroundStyle(T.textSecondary)

                Text(wife.caption)
                    .font(.title3)
                    .foregroundStyle(T.textSpoken)
                    .multilineTextAlignment(.center)
                    .lineSpacing(5)
                    .lineLimit(5)
                    .padding(.horizontal, 24)
                    .frame(minHeight: 84)

                Spacer(minLength: 0)
                if !wife.note.isEmpty {
                    Text(wife.note).font(.footnote).foregroundStyle(T.textSecondary)
                }

                HStack(spacing: 12) {
                    choice("desktopcomputer", L("call.near_pc"), wife.near) { wife.setNear(!wife.near) }
                    choice(wife.muted ? "speaker.slash.fill" : "speaker.fill", wife.muted ? L("call.unmute") : L("call.mute"), wife.muted) { wife.muted.toggle() }
                    choice("speaker.wave.2.fill", L("call.speaker"), wife.speaker) { wife.speaker.toggle() }
                }
                .padding(10)
                .liquidGlass(RoundedRectangle(cornerRadius: 36, style: .continuous), strong: false, opaque: reduceTransparency)

                Button(action: wife.hangUp) {
                    Image(systemName: "phone.down.fill")
                        .font(.title)
                        .foregroundStyle(.white)
                        .frame(width: 72, height: 72)
                        .background(T.textDanger, in: Circle())
                }
                .accessibilityLabel(L("call.hang_up"))
                .padding(.bottom, 10)
            }
            .padding(.horizontal, 16)
        }
    }

    private func choice(_ icon: String, _ title: String, _ on: Bool, _ flip: @escaping () -> Void) -> some View {
        Button(action: flip) {
            VStack(spacing: 6) {
                Image(systemName: icon)
                    .font(.title3)
                    .foregroundStyle(on ? T.onAccent : T.textPrimary)
                    .frame(width: 52, height: 52)
                    .background(on ? T.accent : T.group, in: Circle())
                    .overlay(Circle().stroke(T.rimGlass))
                Text(title)
                    .font(.caption)
                    .foregroundStyle(T.textPrimary)
                    .lineLimit(1)
                    .minimumScaleFactor(0.75)
            }
            .frame(maxWidth: .infinity)
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(on ? [.isSelected] : [])
    }
}
