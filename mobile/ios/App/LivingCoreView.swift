import SwiftUI
import UIKit

/// Elevated borderless living core (PC-synced read-only portrait with true radial closest-side
/// feather mask fading to alpha = 0 at 94%, or pure luminous breathing bloom when no photo is synced).
struct LivingCoreView: View {
    let avatar: UIImage?
    let isSpeaking: Bool
    let onTap: () -> Void

    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var phase = false

    private var hasPhoto: Bool { avatar != nil }

    var body: some View {
        Button(action: onTap) {
            ZStack {
                bloomLayerC
                bloomLayerB
                bloomLayerA

                if let avatar {
                    Image(uiImage: avatar)
                        .resizable()
                        .scaledToFill()
                        .frame(width: 118, height: 118)
                        .mask(
                            RadialGradient(
                                stops: [
                                    .init(color: Color.black.opacity(1.0), location: 0.0),
                                    .init(color: Color.black.opacity(0.92), location: 0.32),
                                    .init(color: Color.black.opacity(0.48), location: 0.56),
                                    .init(color: Color.black.opacity(0.12), location: 0.78),
                                    .init(color: Color.black.opacity(0.0), location: 0.94)
                                ],
                                center: .center,
                                startRadius: 0,
                                endRadius: 59
                            )
                        )
                        .allowsHitTesting(false)
                }
            }
            .frame(width: 124, height: 124)
            .scaleEffect(isSpeaking ? 1.10 : 1.0)
            .animation(reduceMotion ? nil : .spring(response: 0.5, dampingFraction: 0.76), value: isSpeaking)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(L("core.accessibility_label"))
        .onAppear {
            guard !reduceMotion else { return }
            phase = true
        }
    }

    private var bloomLayerA: some View {
        let isLight = colorScheme == .light
        let grad = RadialGradient(
            stops: isLight
                ? [
                    .init(color: Color(red: 1.0, green: 228 / 255, blue: 212 / 255).opacity(0.96), location: 0.0),
                    .init(color: Color(red: 249 / 255, green: 190 / 255, blue: 170 / 255).opacity(0.76), location: 0.36),
                    .init(color: Color(red: 242 / 255, green: 146 / 255, blue: 185 / 255).opacity(0.32), location: 0.70),
                    .init(color: Color(red: 242 / 255, green: 146 / 255, blue: 185 / 255).opacity(0.0), location: 0.96)
                ]
                : [
                    .init(color: Color(red: 1.0, green: 214 / 255, blue: 192 / 255).opacity(0.90), location: 0.0),
                    .init(color: Color(red: 247 / 255, green: 166 / 255, blue: 140 / 255).opacity(0.62), location: 0.34),
                    .init(color: Color(red: 232 / 255, green: 110 / 255, blue: 166 / 255).opacity(0.24), location: 0.68),
                    .init(color: Color(red: 232 / 255, green: 110 / 255, blue: 166 / 255).opacity(0.0), location: 0.96)
                ],
            center: .center,
            startRadius: 0,
            endRadius: 58
        )
        return Circle()
            .fill(grad)
            .frame(width: 116, height: 116)
            .blur(radius: 4)
            .blendMode(isLight ? .normal : .screen)
            .opacity(hasPhoto ? 0.42 : (phase ? 1.0 : 0.86))
            .scaleEffect(phase ? 1.08 : 0.92)
            .offset(x: phase ? 1 : 0, y: phase ? -3 : 0)
            .animation(
                reduceMotion ? nil : .easeInOut(duration: isSpeaking ? 2.6 : 5.6).repeatForever(autoreverses: true),
                value: phase
            )
            .allowsHitTesting(false)
    }

    private var bloomLayerB: some View {
        let isLight = colorScheme == .light
        let grad = RadialGradient(
            stops: isLight
                ? [
                    .init(color: Color(red: 242 / 255, green: 146 / 255, blue: 185 / 255).opacity(0.62), location: 0.0),
                    .init(color: Color(red: 249 / 255, green: 190 / 255, blue: 170 / 255).opacity(0.32), location: 0.48),
                    .init(color: Color(red: 242 / 255, green: 146 / 255, blue: 185 / 255).opacity(0.0), location: 0.96)
                ]
                : [
                    .init(color: Color(red: 232 / 255, green: 110 / 255, blue: 166 / 255).opacity(0.74), location: 0.0),
                    .init(color: Color(red: 247 / 255, green: 166 / 255, blue: 140 / 255).opacity(0.34), location: 0.42),
                    .init(color: Color(red: 154 / 255, green: 61 / 255, blue: 122 / 255).opacity(0.12), location: 0.72),
                    .init(color: Color(red: 154 / 255, green: 61 / 255, blue: 122 / 255).opacity(0.0), location: 0.96)
                ],
            center: .center,
            startRadius: 0,
            endRadius: 76
        )
        return Circle()
            .fill(grad)
            .frame(width: 152, height: 152)
            .blur(radius: 11)
            .blendMode(isLight ? .normal : .screen)
            .opacity(hasPhoto ? 0.62 : (phase ? 0.96 : 0.78))
            .scaleEffect(phase ? 1.09 : 0.96)
            .offset(x: phase ? 9 : -8, y: phase ? -6 : 4)
            .animation(
                reduceMotion ? nil : .easeInOut(duration: 7.2).repeatForever(autoreverses: true),
                value: phase
            )
            .allowsHitTesting(false)
    }

    private var bloomLayerC: some View {
        let isLight = colorScheme == .light
        let grad = RadialGradient(
            stops: isLight
                ? [
                    .init(color: Color(red: 196 / 255, green: 155 / 255, blue: 242 / 255).opacity(0.56), location: 0.0),
                    .init(color: Color(red: 196 / 255, green: 155 / 255, blue: 242 / 255).opacity(0.22), location: 0.50),
                    .init(color: Color(red: 196 / 255, green: 155 / 255, blue: 242 / 255).opacity(0.0), location: 0.96)
                ]
                : [
                    .init(color: Color(red: 165 / 255, green: 108 / 255, blue: 232 / 255).opacity(0.66), location: 0.0),
                    .init(color: Color(red: 165 / 255, green: 108 / 255, blue: 232 / 255).opacity(0.28), location: 0.46),
                    .init(color: Color(red: 154 / 255, green: 61 / 255, blue: 122 / 255).opacity(0.0), location: 0.94)
                ],
            center: .center,
            startRadius: 0,
            endRadius: 80
        )
        return Circle()
            .fill(grad)
            .frame(width: 160, height: 160)
            .blur(radius: 13)
            .blendMode(isLight ? .normal : .screen)
            .opacity(hasPhoto ? 0.56 : (phase ? 0.92 : 0.72))
            .scaleEffect(phase ? 0.92 : 1.04)
            .offset(x: phase ? -9 : 9, y: phase ? 7 : -4)
            .animation(
                reduceMotion ? nil : .easeInOut(duration: 8.8).repeatForever(autoreverses: true),
                value: phase
            )
            .allowsHitTesting(false)
    }
}

/// Miniature borderless feathered living core used in Pairing and secondary views.
struct MiniLivingCoreView: View {
    let avatar: UIImage?
    let size: CGFloat

    var body: some View {
        ZStack {
            Circle()
                .fill(
                    RadialGradient(
                        stops: [
                            .init(color: Color(red: 1.0, green: 214 / 255, blue: 192 / 255).opacity(0.96), location: 0.0),
                            .init(color: Color(red: 247 / 255, green: 166 / 255, blue: 140 / 255).opacity(0.78), location: 0.38),
                            .init(color: Color(red: 232 / 255, green: 110 / 255, blue: 166 / 255).opacity(0.42), location: 0.72),
                            .init(color: Color(red: 165 / 255, green: 108 / 255, blue: 232 / 255).opacity(0.0), location: 0.96)
                        ],
                        center: .center,
                        startRadius: 0,
                        endRadius: size * 0.5
                    )
                )
            if let avatar {
                Image(uiImage: avatar)
                    .resizable()
                    .scaledToFill()
                    .frame(width: size, height: size)
                    .mask(
                        RadialGradient(
                            stops: [
                                .init(color: Color.black.opacity(1.0), location: 0.0),
                                .init(color: Color.black.opacity(0.92), location: 0.32),
                                .init(color: Color.black.opacity(0.48), location: 0.56),
                                .init(color: Color.black.opacity(0.12), location: 0.78),
                                .init(color: Color.black.opacity(0.0), location: 0.94)
                            ],
                            center: .center,
                            startRadius: 0,
                            endRadius: size * 0.5
                        )
                    )
            }
        }
        .frame(width: size, height: size)
    }
}
