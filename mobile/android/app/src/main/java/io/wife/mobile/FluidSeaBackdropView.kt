package io.wife.mobile

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RenderEffect
import android.graphics.Shader
import android.os.Build
import android.provider.Settings
import android.view.Choreographer
import android.view.View
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.viewinterop.AndroidView
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Pure JVM-testable 1:1 port of the v5 7-current + 2-trough warm dusk-rose living fluid engine (`seaEngine`).
 * Motion cadence is 100% state-coupled with zero manual speed controls.
 */
internal class FluidSeaField(
    val width: Int = 72,
    val height: Int = 156,
) {
    private data class Current(
        val cx: Float, val cy: Float,
        val ax: Float, val ay: Float,
        val fx: Float, val fy: Float,
        val px: Float, val py: Float,
        val r: Float, val br: Float, val bf: Float,
    )

    private data class Trough(
        val cx: Float, val cy: Float,
        val ax: Float, val ay: Float,
        val fx: Float, val fy: Float,
        val px: Float, val py: Float,
        val r2: Float,
    )

    private class Spec(
        val baseTop: FloatArray,
        val baseBot: FloatArray,
        val crest: FloatArray,
        val colors: Array<FloatArray>,
    )

    private val darkSpec = Spec(
        baseTop = floatArrayOf(29f, 19f, 38f),
        baseBot = floatArrayOf(22f, 15f, 29f),
        crest = floatArrayOf(255f, 208f, 184f),
        colors = arrayOf(
            floatArrayOf(247f, 166f, 140f),
            floatArrayOf(232f, 110f, 166f),
            floatArrayOf(165f, 108f, 232f),
            floatArrayOf(154f, 61f, 122f),
            floatArrayOf(255f, 208f, 184f),
            floatArrayOf(240f, 134f, 168f),
            floatArrayOf(146f, 88f, 218f),
        ),
    )

    private val lightSpec = Spec(
        baseTop = floatArrayOf(252f, 247f, 246f),
        baseBot = floatArrayOf(248f, 238f, 240f),
        crest = floatArrayOf(255f, 225f, 206f),
        colors = arrayOf(
            floatArrayOf(249f, 190f, 170f),
            floatArrayOf(242f, 146f, 185f),
            floatArrayOf(196f, 155f, 242f),
            floatArrayOf(244f, 158f, 178f),
            floatArrayOf(255f, 216f, 192f),
            floatArrayOf(236f, 138f, 182f),
            floatArrayOf(188f, 148f, 238f),
        ),
    )

    private val currents = arrayOf(
        Current(0.22f, 0.18f, 0.26f, 0.20f, 0.58f, 0.44f, 0.4f, 1.1f, 0.30f, 0.036f, 0.80f),
        Current(0.80f, 0.24f, 0.24f, 0.22f, 0.49f, 0.62f, 2.1f, 0.3f, 0.31f, 0.038f, 0.70f),
        Current(0.18f, 0.56f, 0.25f, 0.21f, 0.43f, 0.55f, 3.8f, 2.4f, 0.32f, 0.034f, 0.64f),
        Current(0.78f, 0.68f, 0.26f, 0.20f, 0.38f, 0.48f, 5.0f, 1.7f, 0.33f, 0.036f, 0.56f),
        Current(0.48f, 0.36f, 0.22f, 0.18f, 0.66f, 0.54f, 1.2f, 3.9f, 0.27f, 0.030f, 0.88f),
        Current(0.32f, 0.84f, 0.25f, 0.19f, 0.52f, 0.40f, 4.4f, 0.8f, 0.30f, 0.034f, 0.76f),
        Current(0.66f, 0.86f, 0.24f, 0.20f, 0.46f, 0.65f, 2.9f, 4.8f, 0.29f, 0.032f, 0.66f),
    )

    private val troughs = arrayOf(
        Trough(0.30f, 0.34f, 0.28f, 0.24f, 0.50f, 0.39f, 0.9f, 2.6f, 0.048f),
        Trough(0.70f, 0.66f, 0.28f, 0.22f, 0.41f, 0.53f, 3.5f, 0.6f, 0.046f),
    )

    private val uCoords = FloatArray(width) { it.toFloat() / (width - 1) }
    private val vCoords = FloatArray(height) { it.toFloat() / (height - 1) }
    private val bx = FloatArray(7)
    private val by = FloatArray(7)
    private val br2 = FloatArray(7)
    private val tx = FloatArray(2)
    private val ty = FloatArray(2)
    private val sinY1 = FloatArray(height)
    private val sinY2 = FloatArray(height)
    private val cosX1 = FloatArray(width)
    private val sinX2 = FloatArray(width)

    private val curBaseTop = darkSpec.baseTop.copyOf()
    private val curBaseBot = darkSpec.baseBot.copyOf()
    private val curCrest = darkSpec.crest.copyOf()
    private val curColors = Array(7) { darkSpec.colors[it].copyOf() }

    private var initializedTheme = false
    private var lightBlend = 0f
    var curEnergy = 0.24f
        private set
    var curSpeed = 0.24f
        private set
    private var burstEnergy = 0f
    private var motionScale = 1f
    private var t = 1.4f

    val pixels = IntArray(width * height)

    fun triggerBurst(amount: Float) {
        burstEnergy = min(1f, max(burstEnergy, amount))
    }

    private fun lerp(a: Float, b: Float, k: Float): Float = a + (b - a) * k

    private fun lerpRgb(dst: FloatArray, src: FloatArray, k: Float) {
        dst[0] = lerp(dst[0], src[0], k)
        dst[1] = lerp(dst[1], src[1], k)
        dst[2] = lerp(dst[2], src[2], k)
    }

    fun step(
        dtSec: Float,
        isLight: Boolean,
        voiceMode: VoiceMode,
        isHoldingVoice: Boolean,
        isStreamingReply: Boolean,
        reduceMotion: Boolean,
    ) {
        val clampedDt = dtSec.coerceIn(0.008f, 0.05f)
        val tgtSpec = if (isLight) lightSpec else darkSpec
        if (!initializedTheme) {
            initializedTheme = true
            lightBlend = if (isLight) 1f else 0f
            tgtSpec.baseTop.copyInto(curBaseTop)
            tgtSpec.baseBot.copyInto(curBaseBot)
            tgtSpec.crest.copyInto(curCrest)
            for (i in 0 until 7) tgtSpec.colors[i].copyInto(curColors[i])
        } else {
            lightBlend = lerp(lightBlend, if (isLight) 1f else 0f, 0.08f)
            lerpRgb(curBaseTop, tgtSpec.baseTop, 0.08f)
            lerpRgb(curBaseBot, tgtSpec.baseBot, 0.08f)
            lerpRgb(curCrest, tgtSpec.crest, 0.08f)
            for (i in 0 until 7) lerpRgb(curColors[i], tgtSpec.colors[i], 0.08f)
        }

        burstEnergy *= 0.975f
        val (baseE, baseS) = targetCadence(voiceMode, isHoldingVoice, isStreamingReply)
        val tgtE = min(1f, max(baseE, burstEnergy))
        curEnergy = lerp(curEnergy, tgtE, 0.045f)

        val tgtS = max(baseS, 0.22f + burstEnergy * 0.42f)
        curSpeed = lerp(curSpeed, tgtS, 0.045f)

        motionScale = if (reduceMotion) 0.45f else 1f
        t += clampedDt * curSpeed * motionScale
    }

    fun render() {
        val swellAmp = (0.056f + curEnergy * 0.036f) * (0.65f + 0.35f * motionScale)
        val energyGain = 0.72f + curEnergy * 0.34f
        val mergeGain = 0.12f + curEnergy * 0.18f

        val ampScale = 1f + curEnergy * 0.22f
        for (k in 0 until 7) {
            val c = currents[k]
            bx[k] = c.cx + sin((t * c.fx + c.px).toDouble()).toFloat() * c.ax * ampScale +
                cos((t * 0.29f + k).toDouble()).toFloat() * 0.04f
            by[k] = c.cy + cos((t * c.fy + c.py).toDouble()).toFloat() * c.ay * ampScale +
                sin((t * 0.33f + k * 1.4f).toDouble()).toFloat() * 0.035f
            val rad = c.r + sin((t * c.bf + k * 1.2f).toDouble()).toFloat() * c.br + curEnergy * 0.028f
            br2[k] = rad * rad
        }

        for (tk in 0 until 2) {
            val tr = troughs[tk]
            tx[tk] = tr.cx + sin((t * tr.fx + tr.px).toDouble()).toFloat() * tr.ax
            ty[tk] = tr.cy + cos((t * tr.fy + tr.py).toDouble()).toFloat() * tr.ay
        }

        for (y in 0 until height) {
            val v = vCoords[y]
            sinY1[y] = sin((v * 5.2f - t * 1.05f).toDouble()).toFloat()
            sinY2[y] = cos((v * 3.4f + t * 0.78f).toDouble()).toFloat()
        }
        for (x in 0 until width) {
            val u = uCoords[x]
            cosX1[x] = cos((u * 4.6f + t * 0.92f).toDouble()).toFloat()
            sinX2[x] = sin((u * 3.1f - t * 0.74f).toDouble()).toFloat()
        }

        val bTopR = curBaseTop[0]
        val bTopG = curBaseTop[1]
        val bTopB = curBaseTop[2]
        val bBotR = curBaseBot[0]
        val bBotG = curBaseBot[1]
        val bBotB = curBaseBot[2]
        val crR = curCrest[0]
        val crG = curCrest[1]
        val crB = curCrest[2]

        val c0 = curColors[0]
        val c1 = curColors[1]
        val c2 = curColors[2]
        val c3 = curColors[3]
        val c4 = curColors[4]
        val c5 = curColors[5]
        val c6 = curColors[6]

        val bx0 = bx[0]; val bx1 = bx[1]; val bx2 = bx[2]; val bx3 = bx[3]
        val bx4 = bx[4]; val bx5 = bx[5]; val bx6 = bx[6]
        val by0 = by[0]; val by1 = by[1]; val by2 = by[2]; val by3 = by[3]
        val by4 = by[4]; val by5 = by[5]; val by6 = by[6]
        val r0 = br2[0]; val r1 = br2[1]; val r2 = br2[2]; val r3 = br2[3]
        val r4 = br2[4]; val r5 = br2[5]; val r6 = br2[6]
        val tx0 = tx[0]; val ty0 = ty[0]; val tx1 = tx[1]; val ty1 = ty[1]

        val w4Boost = 1f + curEnergy * 0.45f
        val troughStrength = 0.44f - lightBlend * 0.12f
        val maxAlpha = 0.50f - lightBlend * 0.06f

        var pIdx = 0
        for (py in 0 until height) {
            val v0 = vCoords[py]
            val wyOff = sinY1[py] * swellAmp
            val wyOff2 = sinY2[py] * (swellAmp * 0.56f)
            val baseR = bTopR + (bBotR - bTopR) * v0
            val baseG = bTopG + (bBotG - bTopG) * v0
            val baseB = bTopB + (bBotB - bTopB) * v0

            for (px in 0 until width) {
                val u0 = uCoords[px]
                val wu = u0 + wyOff + cosX1[px] * (swellAmp * 0.36f)
                val wv = v0 + cosX1[px] * (swellAmp * 0.85f) + wyOff2 + sinX2[px] * (swellAmp * 0.42f)

                var dx = (wu - bx0) * 0.78f; var dy = wv - by0; var d2 = dx * dx + dy * dy
                var w = r0 / (d2 + r0); val w0 = w * w

                dx = (wu - bx1) * 0.78f; dy = wv - by1; d2 = dx * dx + dy * dy
                w = r1 / (d2 + r1); val w1 = w * w

                dx = (wu - bx2) * 0.78f; dy = wv - by2; d2 = dx * dx + dy * dy
                w = r2 / (d2 + r2); val w2 = w * w

                dx = (wu - bx3) * 0.78f; dy = wv - by3; d2 = dx * dx + dy * dy
                w = r3 / (d2 + r3); val w3 = w * w

                dx = (wu - bx4) * 0.78f; dy = wv - by4; d2 = dx * dx + dy * dy
                w = r4 / (d2 + r4); val w4 = w * w * w4Boost

                dx = (wu - bx5) * 0.78f; dy = wv - by5; d2 = dx * dx + dy * dy
                w = r5 / (d2 + r5); val w5 = w * w

                dx = (wu - bx6) * 0.78f; dy = wv - by6; d2 = dx * dx + dy * dy
                w = r6 / (d2 + r6); val w6 = w * w

                val sumW = w0 + w1 + w2 + w3 + w4 + w5 + w6
                val invW = 1f / (sumW + 0.0001f)
                var hueR = (w0 * c0[0] + w1 * c1[0] + w2 * c2[0] + w3 * c3[0] + w4 * c4[0] + w5 * c5[0] + w6 * c6[0]) * invW
                var hueG = (w0 * c0[1] + w1 * c1[1] + w2 * c2[1] + w3 * c3[1] + w4 * c4[1] + w5 * c5[1] + w6 * c6[1]) * invW
                var hueB = (w0 * c0[2] + w1 * c1[2] + w2 * c2[2] + w3 * c3[2] + w4 * c4[2] + w5 * c5[2] + w6 * c6[2]) * invW

                dx = (wu - tx0) * 0.78f; dy = wv - ty0; d2 = dx * dx + dy * dy
                val t0 = 0.048f / (d2 + 0.048f)
                dx = (wu - tx1) * 0.78f; dy = wv - ty1; d2 = dx * dx + dy * dy
                val t1 = 0.046f / (d2 + 0.046f)
                val troughVal = min(1f, t0 * t0 + t1 * t1)
                val troughCut = 1f - troughVal * troughStrength

                val field = sumW * troughCut * energyGain
                val fieldShaped = field * field
                val alpha = min(maxAlpha, fieldShaped / (0.82f + fieldShaped))

                val merge = sumW * troughCut - 1.32f
                if (merge > 0f) {
                    val m = min(0.28f, merge * mergeGain)
                    hueR += (crR - hueR) * m
                    hueG += (crG - hueG) * m
                    hueB += (crB - hueB) * m
                }

                val outR = (baseR + (hueR - baseR) * alpha).toInt().coerceIn(0, 255)
                val outG = (baseG + (hueG - baseG) * alpha).toInt().coerceIn(0, 255)
                val outB = (baseB + (hueB - baseB) * alpha).toInt().coerceIn(0, 255)
                pixels[pIdx++] = (0xFF shl 24) or (outR shl 16) or (outG shl 8) or outB
            }
        }
    }

    companion object {
        fun targetCadence(
            voiceMode: VoiceMode,
            isHoldingVoice: Boolean,
            isStreamingReply: Boolean,
        ): Pair<Float, Float> = when {
            isStreamingReply -> 0.94f to 0.68f
            isHoldingVoice -> 0.88f to 0.56f
            voiceMode == VoiceMode.ALWAYS -> 0.30f to 0.28f
            voiceMode == VoiceMode.HOLD -> 0.22f to 0.22f
            else -> 0.14f to 0.14f
        }
    }
}

/** GPU-accelerated Android View rendering the upscaled + softly blurred living fluid backdrop. */
class FluidSeaBackdropView(context: Context) : View(context), Choreographer.FrameCallback {
    private val field = FluidSeaField()
    private val bitmap = Bitmap.createBitmap(field.width, field.height, Bitmap.Config.ARGB_8888)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG)
    private val srcRect = Rect(0, 0, field.width, field.height)
    private val dstRect = Rect()

    private var isLightTheme = false
    private var voiceMode = VoiceMode.ALWAYS
    private var isHoldingVoice = false
    private var isStreamingReply = false
    private var lastBurstToken = 0
    private var lastFrameNanos = 0L
    private var running = false

    init {
        setLayerType(LAYER_TYPE_HARDWARE, null)
        applyBlurEffect(false)
    }

    fun updateState(
        isLight: Boolean,
        voiceMode: VoiceMode,
        isHoldingVoice: Boolean,
        isStreamingReply: Boolean,
        burstToken: Int,
        burstAmount: Float,
    ) {
        if (this.isLightTheme != isLight) {
            this.isLightTheme = isLight
            applyBlurEffect(isLight)
        }
        this.voiceMode = voiceMode
        this.isHoldingVoice = isHoldingVoice
        this.isStreamingReply = isStreamingReply
        if (burstToken != lastBurstToken) {
            lastBurstToken = burstToken
            field.triggerBurst(burstAmount)
        }
    }

    private fun applyBlurEffect(isLight: Boolean) {
        if (Build.VERSION.SDK_INT >= 31) {
            val radius = (if (isLight) 8f else 7f) * resources.displayMetrics.density
            setRenderEffect(RenderEffect.createBlurEffect(radius, radius, Shader.TileMode.CLAMP))
        }
    }

    private fun isReducedMotion(): Boolean {
        val scale = try {
            Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f)
        } catch (_: Exception) {
            1f
        }
        return scale == 0f
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        running = true
        lastFrameNanos = 0L
        Choreographer.getInstance().postFrameCallback(this)
    }

    override fun onDetachedFromWindow() {
        running = false
        Choreographer.getInstance().removeFrameCallback(this)
        super.onDetachedFromWindow()
    }

    override fun doFrame(frameTimeNanos: Long) {
        if (!running) return
        val dtSec = if (lastFrameNanos == 0L) 0.016f else (frameTimeNanos - lastFrameNanos) / 1_000_000_000f
        if (dtSec >= 0.030f || lastFrameNanos == 0L) {
            lastFrameNanos = frameTimeNanos
            field.step(
                dtSec = dtSec,
                isLight = isLightTheme,
                voiceMode = voiceMode,
                isHoldingVoice = isHoldingVoice,
                isStreamingReply = isStreamingReply,
                reduceMotion = isReducedMotion(),
            )
            field.render()
            bitmap.setPixels(field.pixels, 0, field.width, 0, 0, field.width, field.height)
            invalidate()
        }
        Choreographer.getInstance().postFrameCallback(this)
    }

    override fun onDraw(canvas: Canvas) {
        val bleed = (16f * resources.displayMetrics.density).toInt()
        dstRect.set(-bleed, -bleed, width + bleed, height + bleed)
        canvas.drawBitmap(bitmap, srcRect, dstRect, paint)
    }
}

@Composable
fun FluidSeaBackdrop(
    isLight: Boolean,
    voiceMode: VoiceMode,
    isHoldingVoice: Boolean,
    isStreamingReply: Boolean,
    burstToken: Int,
    burstAmount: Float,
    modifier: Modifier = Modifier,
) {
    AndroidView(
        factory = { ctx -> FluidSeaBackdropView(ctx) },
        update = { view ->
            view.updateState(
                isLight = isLight,
                voiceMode = voiceMode,
                isHoldingVoice = isHoldingVoice,
                isStreamingReply = isStreamingReply,
                burstToken = burstToken,
                burstAmount = burstAmount,
            )
        },
        modifier = modifier.fillMaxSize(),
    )
}
