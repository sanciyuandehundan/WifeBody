import CoreGraphics
import SwiftUI

/// Exact 1:1 port of the v5 restrained warm dusk-rose / sunlit peach / rose-magenta / twilight-orchid
/// 7-current + 2-trough living fluid backdrop (`seaEngine`), 100% state-driven with zero manual speed knobs.
struct FluidSeaBackdrop: View {
    let voiceMode: WifeVoiceMode
    let isHoldingVoice: Bool
    let isStreamingReply: Bool
    let burstToken: Int
    let burstAmount: Double

    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @StateObject private var engine = FluidSeaEngine()

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0)) { context in
            Canvas(rendersAsynchronously: false) { ctx, size in
                let isLight = colorScheme == .light
                engine.step(
                    now: context.date.timeIntervalSinceReferenceDate,
                    isLight: isLight,
                    voiceMode: voiceMode,
                    isHoldingVoice: isHoldingVoice,
                    isStreamingReply: isStreamingReply,
                    reduceMotion: reduceMotion
                )
                if let image = engine.renderImage() {
                    let drawRect = CGRect(x: -16, y: -16, width: size.width + 32, height: size.height + 32)
                    ctx.draw(Image(decorative: image, scale: 1.0), in: drawRect)
                }
            }
            .blur(radius: colorScheme == .light ? 8 : 7)
            .saturation(colorScheme == .light ? 1.08 : 1.12)
        }
        .background(T.seaBase)
        .ignoresSafeArea()
        .allowsHitTesting(false)
        .onChange(of: burstToken) { _ in
            engine.triggerBurst(Float(burstAmount))
        }
    }
}

private final class FluidSeaEngine: ObservableObject {
    private static let fw = 72
    private static let fh = 156

    private struct Current {
        let cx: Float, cy: Float
        let ax: Float, ay: Float
        let fx: Float, fy: Float
        let px: Float, py: Float
        let r: Float, br: Float, bf: Float
    }

    private struct Trough {
        let cx: Float, cy: Float
        let ax: Float, ay: Float
        let fx: Float, fy: Float
        let px: Float, py: Float
        let r2: Float
    }

    private struct Spec {
        let baseTop: (Float, Float, Float)
        let baseBot: (Float, Float, Float)
        let crest: (Float, Float, Float)
        let colors: [(Float, Float, Float)]
    }

    private let darkSpec = Spec(
        baseTop: (29, 19, 38),
        baseBot: (22, 15, 29),
        crest: (255, 208, 184),
        colors: [
            (247, 166, 140),
            (232, 110, 166),
            (165, 108, 232),
            (154, 61, 122),
            (255, 208, 184),
            (240, 134, 168),
            (146, 88, 218)
        ]
    )

    private let lightSpec = Spec(
        baseTop: (252, 247, 246),
        baseBot: (248, 238, 240),
        crest: (255, 225, 206),
        colors: [
            (249, 190, 170),
            (242, 146, 185),
            (196, 155, 242),
            (244, 158, 178),
            (255, 216, 192),
            (236, 138, 182),
            (188, 148, 238)
        ]
    )

    private let currents: [Current] = [
        Current(cx: 0.22, cy: 0.18, ax: 0.26, ay: 0.20, fx: 0.58, fy: 0.44, px: 0.4, py: 1.1, r: 0.30, br: 0.036, bf: 0.80),
        Current(cx: 0.80, cy: 0.24, ax: 0.24, ay: 0.22, fx: 0.49, fy: 0.62, px: 2.1, py: 0.3, r: 0.31, br: 0.038, bf: 0.70),
        Current(cx: 0.18, cy: 0.56, ax: 0.25, ay: 0.21, fx: 0.43, fy: 0.55, px: 3.8, py: 2.4, r: 0.32, br: 0.034, bf: 0.64),
        Current(cx: 0.78, cy: 0.68, ax: 0.26, ay: 0.20, fx: 0.38, fy: 0.48, px: 5.0, py: 1.7, r: 0.33, br: 0.036, bf: 0.56),
        Current(cx: 0.48, cy: 0.36, ax: 0.22, ay: 0.18, fx: 0.66, fy: 0.54, px: 1.2, py: 3.9, r: 0.27, br: 0.030, bf: 0.88),
        Current(cx: 0.32, cy: 0.84, ax: 0.25, ay: 0.19, fx: 0.52, fy: 0.40, px: 4.4, py: 0.8, r: 0.30, br: 0.034, bf: 0.76),
        Current(cx: 0.66, cy: 0.86, ax: 0.24, ay: 0.20, fx: 0.46, fy: 0.65, px: 2.9, py: 4.8, r: 0.29, br: 0.032, bf: 0.66)
    ]

    private let troughs: [Trough] = [
        Trough(cx: 0.30, cy: 0.34, ax: 0.28, ay: 0.24, fx: 0.50, fy: 0.39, px: 0.9, py: 2.6, r2: 0.048),
        Trough(cx: 0.70, cy: 0.66, ax: 0.28, ay: 0.22, fx: 0.41, fy: 0.53, px: 3.5, py: 0.6, r2: 0.046)
    ]

    private let uCoords: [Float]
    private let vCoords: [Float]
    private var bx = [Float](repeating: 0, count: 7)
    private var by = [Float](repeating: 0, count: 7)
    private var br2 = [Float](repeating: 0, count: 7)
    private var tx = [Float](repeating: 0, count: 2)
    private var ty = [Float](repeating: 0, count: 2)
    private var sinY1: [Float]
    private var sinY2: [Float]
    private var cosX1: [Float]
    private var sinX2: [Float]

    private var curBaseTop: (Float, Float, Float)
    private var curBaseBot: (Float, Float, Float)
    private var curCrest: (Float, Float, Float)
    private var curColors: [(Float, Float, Float)]
    private var lightBlend: Float = 0
    private var curEnergy: Float = 0.24
    private var curSpeed: Float = 0.24
    private var burstEnergy: Float = 0
    private var motionScale: Float = 1.0
    private var t: Float = 1.4
    private var lastNow: TimeInterval?

    private var pixels: [UInt8]
    private let colorSpace = CGColorSpaceCreateDeviceRGB()

    init() {
        let fw = Self.fw
        let fh = Self.fh
        uCoords = (0..<fw).map { Float($0) / Float(fw - 1) }
        vCoords = (0..<fh).map { Float($0) / Float(fh - 1) }
        sinY1 = [Float](repeating: 0, count: fh)
        sinY2 = [Float](repeating: 0, count: fh)
        cosX1 = [Float](repeating: 0, count: fw)
        sinX2 = [Float](repeating: 0, count: fw)
        curBaseTop = darkSpec.baseTop
        curBaseBot = darkSpec.baseBot
        curCrest = darkSpec.crest
        curColors = darkSpec.colors
        pixels = [UInt8](repeating: 255, count: fw * fh * 4)
    }

    func triggerBurst(_ amount: Float) {
        burstEnergy = min(1.0, max(burstEnergy, amount))
    }

    private func lerp(_ a: Float, _ b: Float, _ k: Float) -> Float {
        a + (b - a) * k
    }

    private func lerpRGB(_ a: (Float, Float, Float), _ b: (Float, Float, Float), _ k: Float) -> (Float, Float, Float) {
        (lerp(a.0, b.0, k), lerp(a.1, b.1, k), lerp(a.2, b.2, k))
    }

    func step(
        now: TimeInterval,
        isLight: Bool,
        voiceMode: WifeVoiceMode,
        isHoldingVoice: Bool,
        isStreamingReply: Bool,
        reduceMotion: Bool
    ) {
        let dtSec: Float
        if let prev = lastNow {
            dtSec = Float(min(0.05, max(0.008, now - prev)))
        } else {
            dtSec = 0.016
            let initial = isLight ? lightSpec : darkSpec
            curBaseTop = initial.baseTop
            curBaseBot = initial.baseBot
            curCrest = initial.crest
            curColors = initial.colors
            lightBlend = isLight ? 1.0 : 0.0
        }
        lastNow = now

        let tgtSpec = isLight ? lightSpec : darkSpec
        lightBlend = lerp(lightBlend, isLight ? 1.0 : 0.0, 0.08)

        burstEnergy *= 0.975
        let baseE: Float
        let baseS: Float
        if isStreamingReply {
            baseE = 0.94
            baseS = 0.68
        } else if isHoldingVoice {
            baseE = 0.88
            baseS = 0.56
        } else {
            switch voiceMode {
            case .always:
                baseE = 0.30
                baseS = 0.28
            case .hold:
                baseE = 0.22
                baseS = 0.22
            case .off:
                baseE = 0.14
                baseS = 0.14
            }
        }

        let tgtE = min(1.0, max(baseE, burstEnergy))
        curEnergy = lerp(curEnergy, tgtE, 0.045)

        let tgtS = max(baseS, 0.22 + burstEnergy * 0.42)
        curSpeed = lerp(curSpeed, tgtS, 0.045)

        motionScale = reduceMotion ? 0.45 : 1.0
        t += dtSec * curSpeed * motionScale

        curBaseTop = lerpRGB(curBaseTop, tgtSpec.baseTop, 0.08)
        curBaseBot = lerpRGB(curBaseBot, tgtSpec.baseBot, 0.08)
        curCrest = lerpRGB(curCrest, tgtSpec.crest, 0.08)
        for i in 0..<7 {
            curColors[i] = lerpRGB(curColors[i], tgtSpec.colors[i], 0.08)
        }
    }

    func renderImage() -> CGImage? {
        let fw = Self.fw
        let fh = Self.fh
        let swellAmp: Float = (0.056 + curEnergy * 0.036) * (0.65 + 0.35 * motionScale)
        let energyGain: Float = 0.72 + curEnergy * 0.34
        let mergeGain: Float = 0.12 + curEnergy * 0.18

        let ampScale: Float = 1.0 + curEnergy * 0.22
        for k in 0..<7 {
            let c = currents[k]
            bx[k] = c.cx + sin(t * c.fx + c.px) * c.ax * ampScale + cos(t * 0.29 + Float(k)) * 0.04
            by[k] = c.cy + cos(t * c.fy + c.py) * c.ay * ampScale + sin(t * 0.33 + Float(k) * 1.4) * 0.035
            let rad = c.r + sin(t * c.bf + Float(k) * 1.2) * c.br + curEnergy * 0.028
            br2[k] = rad * rad
        }

        for tk in 0..<2 {
            let tr = troughs[tk]
            tx[tk] = tr.cx + sin(t * tr.fx + tr.px) * tr.ax
            ty[tk] = tr.cy + cos(t * tr.fy + tr.py) * tr.ay
        }

        for y in 0..<fh {
            let v = vCoords[y]
            sinY1[y] = sin(v * 5.2 - t * 1.05)
            sinY2[y] = cos(v * 3.4 + t * 0.78)
        }
        for x in 0..<fw {
            let u = uCoords[x]
            cosX1[x] = cos(u * 4.6 + t * 0.92)
            sinX2[x] = sin(u * 3.1 - t * 0.74)
        }

        let bTopR = curBaseTop.0, bTopG = curBaseTop.1, bTopB = curBaseTop.2
        let bBotR = curBaseBot.0, bBotG = curBaseBot.1, bBotB = curBaseBot.2
        let crR = curCrest.0, crG = curCrest.1, crB = curCrest.2
        let c0 = curColors[0], c1 = curColors[1], c2 = curColors[2], c3 = curColors[3]
        let c4 = curColors[4], c5 = curColors[5], c6 = curColors[6]

        let bx0 = bx[0], bx1 = bx[1], bx2 = bx[2], bx3 = bx[3], bx4 = bx[4], bx5 = bx[5], bx6 = bx[6]
        let by0 = by[0], by1 = by[1], by2 = by[2], by3 = by[3], by4 = by[4], by5 = by[5], by6 = by[6]
        let r0 = br2[0], r1 = br2[1], r2 = br2[2], r3 = br2[3], r4 = br2[4], r5 = br2[5], r6 = br2[6]
        let tx0 = tx[0], ty0 = ty[0], tx1 = tx[1], ty1 = ty[1]
        let w4Boost: Float = 1.0 + curEnergy * 0.45
        let troughStrength: Float = 0.44 - lightBlend * 0.12
        let maxAlpha: Float = 0.50 - lightBlend * 0.06

        pixels.withUnsafeMutableBufferPointer { buf in
            var pIdx = 0
            for py in 0..<fh {
                let v0 = vCoords[py]
                let wyOff = sinY1[py] * swellAmp
                let wyOff2 = sinY2[py] * (swellAmp * 0.56)
                let baseR = bTopR + (bBotR - bTopR) * v0
                let baseG = bTopG + (bBotG - bTopG) * v0
                let baseB = bTopB + (bBotB - bTopB) * v0

                for px in 0..<fw {
                    let u0 = uCoords[px]
                    let wu = u0 + wyOff + cosX1[px] * (swellAmp * 0.36)
                    let wv = v0 + cosX1[px] * (swellAmp * 0.85) + wyOff2 + sinX2[px] * (swellAmp * 0.42)

                    var dx = (wu - bx0) * 0.78; var dy = wv - by0; var d2 = dx * dx + dy * dy
                    var w = r0 / (d2 + r0); let w0 = w * w

                    dx = (wu - bx1) * 0.78; dy = wv - by1; d2 = dx * dx + dy * dy
                    w = r1 / (d2 + r1); let w1 = w * w

                    dx = (wu - bx2) * 0.78; dy = wv - by2; d2 = dx * dx + dy * dy
                    w = r2 / (d2 + r2); let w2 = w * w

                    dx = (wu - bx3) * 0.78; dy = wv - by3; d2 = dx * dx + dy * dy
                    w = r3 / (d2 + r3); let w3 = w * w

                    dx = (wu - bx4) * 0.78; dy = wv - by4; d2 = dx * dx + dy * dy
                    w = r4 / (d2 + r4); let w4 = w * w * w4Boost

                    dx = (wu - bx5) * 0.78; dy = wv - by5; d2 = dx * dx + dy * dy
                    w = r5 / (d2 + r5); let w5 = w * w

                    dx = (wu - bx6) * 0.78; dy = wv - by6; d2 = dx * dx + dy * dy
                    w = r6 / (d2 + r6); let w6 = w * w

                    let sumW = w0 + w1 + w2 + w3 + w4 + w5 + w6
                    let invW: Float = 1.0 / (sumW + 0.0001)
                    var hueR = (w0 * c0.0 + w1 * c1.0 + w2 * c2.0 + w3 * c3.0 + w4 * c4.0 + w5 * c5.0 + w6 * c6.0) * invW
                    var hueG = (w0 * c0.1 + w1 * c1.1 + w2 * c2.1 + w3 * c3.1 + w4 * c4.1 + w5 * c5.1 + w6 * c6.1) * invW
                    var hueB = (w0 * c0.2 + w1 * c1.2 + w2 * c2.2 + w3 * c3.2 + w4 * c4.2 + w5 * c5.2 + w6 * c6.2) * invW

                    dx = (wu - tx0) * 0.78; dy = wv - ty0; d2 = dx * dx + dy * dy
                    let t0: Float = 0.048 / (d2 + 0.048)
                    dx = (wu - tx1) * 0.78; dy = wv - ty1; d2 = dx * dx + dy * dy
                    let t1: Float = 0.046 / (d2 + 0.046)
                    let troughVal = min(1.0, t0 * t0 + t1 * t1)
                    let troughCut: Float = 1.0 - troughVal * troughStrength

                    let field = sumW * troughCut * energyGain
                    let fieldShaped = field * field
                    let alpha = min(maxAlpha, fieldShaped / (0.82 + fieldShaped))

                    let merge = sumW * troughCut - 1.32
                    if merge > 0 {
                        let m = min(0.28, merge * mergeGain)
                        hueR += (crR - hueR) * m
                        hueG += (crG - hueG) * m
                        hueB += (crB - hueB) * m
                    }

                    let outR = baseR + (hueR - baseR) * alpha
                    let outG = baseG + (hueG - baseG) * alpha
                    let outB = baseB + (hueB - baseB) * alpha

                    buf[pIdx] = UInt8(max(0, min(255, Int(outR))))
                    buf[pIdx + 1] = UInt8(max(0, min(255, Int(outG))))
                    buf[pIdx + 2] = UInt8(max(0, min(255, Int(outB))))
                    buf[pIdx + 3] = 255
                    pIdx += 4
                }
            }
        }

        let data = Data(pixels)
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        return CGImage(
            width: fw,
            height: fh,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: fw * 4,
            space: colorSpace,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        )
    }
}
