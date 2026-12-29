import SwiftUI
import UIKit

/// Harmonized Wife Warm Dusk-Rose design tokens (1:1 v5 Dark Plum & Light Pearl-Blush).
enum T {
    static let seaBase = dynamic(0xFCF7F6, 0x160F1D)
    static let sheet = dynamic(0xF6ECEA, 0x191220)
    static let group = dynamic(0xFFFBF9, 0x241A2C)
    static let groupHover = dynamic(0xFCF3F2, 0x2E2137)

    static let glass = dynamicRGBA(255, 251, 249, 0.68, 34, 22, 42, 0.56)
    static let glassStrong = dynamicRGBA(255, 251, 249, 0.88, 30, 19, 38, 0.76)
    static let glassLiquid = dynamicRGBA(255, 252, 250, 0.64, 38, 24, 48, 0.48)
    static let glassTint = dynamicRGBA(255, 250, 248, 0.30, 38, 24, 48, 0.34)
    static let glassStrongTint = dynamicRGBA(255, 250, 248, 0.46, 30, 19, 38, 0.48)
    static let glassSubtle = dynamicRGBA(165, 114, 210, 0.08, 255, 220, 210, 0.09)
    static let controlWell = dynamicRGBA(165, 114, 210, 0.09, 255, 228, 220, 0.10)
    static let sheetBackdrop = dynamicRGBA(246, 236, 234, 0.90, 22, 15, 29, 0.88)
    static let cameraOverlay = Color(red: 18 / 255, green: 12 / 255, blue: 24 / 255).opacity(0.46)

    static let rimGlass = dynamicRGBA(224, 124, 156, 0.24, 255, 210, 198, 0.24)
    static let rimSpecular = dynamicRGBA(255, 255, 255, 0.94, 255, 242, 238, 0.34)
    static let rimSubtle = dynamicRGBA(165, 114, 210, 0.14, 255, 214, 204, 0.11)
    static let divider = dynamicRGBA(41, 28, 38, 0.09, 255, 214, 206, 0.10)

    static let herBubbleFill = dynamicRGBA(255, 252, 250, 0.56, 24, 14, 34, 0.30)
    static let herBubbleRim = dynamicRGBA(214, 105, 140, 0.16, 255, 220, 212, 0.16)
    static let hisPillFill = dynamicRGBA(255, 251, 249, 0.44, 24, 14, 34, 0.22)

    static let textSpoken = dynamic(0x241722, 0xFFF9F7)
    static let textPrimary = dynamicRGBA(36, 23, 34, 0.96, 255, 247, 245, 0.96)
    static let textHis = dynamicRGBA(66, 44, 60, 0.78, 248, 226, 222, 0.82)
    static let textSecondary = dynamicRGBA(58, 38, 52, 0.62, 247, 224, 220, 0.66)
    static let textTertiary = dynamicRGBA(58, 38, 52, 0.44, 240, 212, 208, 0.46)
    static let textDanger = dynamic(0xC95472, 0xF28A9E)

    static let accent = dynamic(0xD6698C, 0xE86EA6)
    static let accentPeach = dynamic(0xE8937E, 0xF7A68C)
    static let accentPlum = dynamic(0x9A72CC, 0xA56CE8)
    static let accentApricot = dynamic(0xFFE1CE, 0xFFD0B8)
    static let accentSoft = dynamicRGBA(214, 105, 140, 0.16, 232, 110, 166, 0.22)
    static let onAccent = Color(red: 1.0, green: 0.976, blue: 0.969)
    static let statusOk = dynamic(0x3B8E64, 0x8ED4B0)

    static func accentGradient(_ scheme: ColorScheme) -> LinearGradient {
        if scheme == .light {
            return LinearGradient(
                colors: [
                    Color(red: 232 / 255, green: 147 / 255, blue: 126 / 255),
                    Color(red: 214 / 255, green: 105 / 255, blue: 140 / 255),
                    Color(red: 154 / 255, green: 114 / 255, blue: 204 / 255)
                ],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
        }
        return LinearGradient(
            colors: [
                Color(red: 247 / 255, green: 166 / 255, blue: 140 / 255),
                Color(red: 232 / 255, green: 110 / 255, blue: 166 / 255),
                Color(red: 165 / 255, green: 108 / 255, blue: 232 / 255)
            ],
            startPoint: .topLeading,
            endPoint: .bottomTrailing
        )
    }

    static func dynamic(_ lightHex: UInt32, _ darkHex: UInt32) -> Color {
        Color(UIColor { $0.userInterfaceStyle == .dark ? uiColor(darkHex) : uiColor(lightHex) })
    }

    static func dynamicRGBA(
        _ lr: CGFloat, _ lg: CGFloat, _ lb: CGFloat, _ la: CGFloat,
        _ dr: CGFloat, _ dg: CGFloat, _ db: CGFloat, _ da: CGFloat
    ) -> Color {
        Color(UIColor { trait in
            if trait.userInterfaceStyle == .dark {
                return UIColor(red: dr / 255, green: dg / 255, blue: db / 255, alpha: da)
            }
            return UIColor(red: lr / 255, green: lg / 255, blue: lb / 255, alpha: la)
        })
    }

    private static func uiColor(_ hex: UInt32) -> UIColor {
        UIColor(
            red: CGFloat((hex >> 16) & 0xFF) / 255,
            green: CGFloat((hex >> 8) & 0xFF) / 255,
            blue: CGFloat(hex & 0xFF) / 255,
            alpha: 1
        )
    }
}

/// Liquid-Glass floating surface with iOS 26 native glassEffect and soft warm specular fallback on iOS 16-18.
extension View {
    @ViewBuilder
    func liquidGlass<S: InsettableShape>(_ shape: S, strong: Bool = false, opaque: Bool = false) -> some View {
        #if compiler(>=6.2)
        if #available(iOS 26.0, *), !opaque {
            self
                .glassEffect(.regular.tint(strong ? T.glassStrongTint : T.glassTint), in: shape)
        } else {
            self
                .background(
                    ZStack {
                        if !opaque {
                            shape.fill(.ultraThinMaterial)
                        }
                        shape.fill(strong ? T.glassStrong : T.glassLiquid)
                    }
                )
                .overlay(
                    shape.strokeBorder(
                        LinearGradient(
                            colors: [T.rimSpecular.opacity(0.42), T.rimSubtle.opacity(0.65), .clear],
                            startPoint: .top,
                            endPoint: .bottom
                        ),
                        lineWidth: 0.5
                    )
                )
        }
        #else
        self
            .background(
                ZStack {
                    if !opaque {
                        shape.fill(.ultraThinMaterial)
                    }
                    shape.fill(strong ? T.glassStrong : T.glassLiquid)
                }
            )
            .overlay(
                shape.strokeBorder(
                    LinearGradient(
                        colors: [T.rimSpecular.opacity(0.42), T.rimSubtle.opacity(0.65), .clear],
                        startPoint: .top,
                        endPoint: .bottom
                    ),
                    lineWidth: 0.5
                )
            )
        #endif
    }
}

/// Crisp vector preview of the harmonized 2D Dark/Light app icon (embracing arcs + 5-bar waveform).
struct WifeIconPreview: View {
    let isDark: Bool
    let size: CGFloat

    var body: some View {
        Canvas { ctx, canvasSize in
            let s = min(canvasSize.width, canvasSize.height)
            let scale = s / 512.0
            let rect = CGRect(x: 0, y: 0, width: s, height: s)
            let rounded = Path(roundedRect: rect, cornerRadius: s * 0.22)

            let bgColors: [Color] = isDark
                ? [Color(red: 41 / 255, green: 26 / 255, blue: 50 / 255), Color(red: 29 / 255, green: 19 / 255, blue: 38 / 255), Color(red: 22 / 255, green: 15 / 255, blue: 29 / 255)]
                : [Color(red: 255 / 255, green: 251 / 255, blue: 249 / 255), Color(red: 252 / 255, green: 244 / 255, blue: 243 / 255), Color(red: 242 / 255, green: 228 / 255, blue: 230 / 255)]
            ctx.fill(rounded, with: .linearGradient(Gradient(colors: bgColors), startPoint: CGPoint(x: s * 0.16, y: s * 0.06), endPoint: CGPoint(x: s * 0.85, y: s * 0.95)))

            let markColors: [Color] = isDark
                ? [Color(red: 247 / 255, green: 166 / 255, blue: 140 / 255), Color(red: 232 / 255, green: 110 / 255, blue: 166 / 255), Color(red: 165 / 255, green: 108 / 255, blue: 232 / 255)]
                : [Color(red: 232 / 255, green: 147 / 255, blue: 126 / 255), Color(red: 214 / 255, green: 105 / 255, blue: 140 / 255), Color(red: 154 / 255, green: 114 / 255, blue: 204 / 255)]
            let markGrad = GraphicsContext.Shading.linearGradient(
                Gradient(colors: markColors),
                startPoint: CGPoint(x: s * 0.5, y: 92 * scale),
                endPoint: CGPoint(x: s * 0.5, y: 424 * scale)
            )

            let center = CGPoint(x: 256 * scale, y: 256 * scale)
            let radius = 166 * scale
            var leftArc = Path()
            leftArc.addArc(center: center, radius: radius, startAngle: .degrees(110), endAngle: .degrees(247), clockwise: false)
            ctx.stroke(leftArc, with: markGrad, style: StrokeStyle(lineWidth: 26 * scale, lineCap: .round))

            var rightArc = Path()
            rightArc.addArc(center: center, radius: radius, startAngle: .degrees(-67), endAngle: .degrees(70), clockwise: false)
            ctx.stroke(rightArc, with: markGrad, style: StrokeStyle(lineWidth: 26 * scale, lineCap: .round))

            let bars: [(CGFloat, CGFloat, CGFloat, CGFloat)] = [
                (156, 226, 24, 60),
                (199.5, 195, 25, 122),
                (243, 158, 26, 196),
                (287.5, 195, 25, 122),
                (332, 226, 24, 60)
            ]
            for (bx, by, bw, bh) in bars {
                let barRect = CGRect(x: bx * scale, y: by * scale, width: bw * scale, height: bh * scale)
                let barPath = Path(roundedRect: barRect, cornerRadius: (bw * 0.5) * scale)
                ctx.fill(barPath, with: markGrad)
            }
        }
        .frame(width: size, height: size)
        .clipShape(RoundedRectangle(cornerRadius: size * 0.24, style: .continuous))
    }
}
