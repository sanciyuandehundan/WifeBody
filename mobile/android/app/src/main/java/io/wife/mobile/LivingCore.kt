package io.wife.mobile

import android.graphics.Bitmap
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import kotlin.math.sin

/**
 * Elevated borderless living core (1:1 v5 blueprint):
 * - 3 layered warm peach / rose / orchid radial blooms
 * - PC-synced read-only portrait rendered with true radial closest-side feather mask fading to alpha=0 at 94%
 * - Zero square edges, zero circular ring/border, zero stock/AI-drawn face
 */
@Composable
fun LivingCore(
    avatar: Bitmap?,
    isLight: Boolean,
    isSpeaking: Boolean,
    onTap: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val hasPhoto = avatar != null
    val transition = rememberInfiniteTransition(label = "livingCore")
    val phaseA by transition.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = if (isSpeaking) 2600 else 5600, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "bloomA",
    )
    val phaseB by transition.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 7200, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "bloomB",
    )
    val phaseC by transition.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 8800, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "bloomC",
    )
    val speakScale by animateFloatAsState(
        targetValue = if (isSpeaking) 1.10f else 1.0f,
        animationSpec = tween(durationMillis = 480, easing = FastOutSlowInEasing),
        label = "speakScale",
    )
    val interactionSource = remember { MutableInteractionSource() }

    Box(
        modifier = modifier
            .size(124.dp)
            .graphicsLayer {
                scaleX = speakScale
                scaleY = speakScale
            }
            .clickable(interactionSource = interactionSource, indication = null, onClick = onTap),
        contentAlignment = Alignment.Center,
    ) {
        Canvas(modifier = Modifier.size(164.dp)) {
            val cx = size.width * 0.5f
            val cy = size.height * 0.5f
            val density = size.width / 164f

            // Layer C (Orchid)
            val cOffX = (9f - 18f * phaseC) * density
            val cOffY = (-4f + 11f * phaseC) * density
            val cScale = 1.04f - 0.12f * phaseC
            val cAlpha = if (hasPhoto) 0.56f else (0.72f + 0.20f * phaseC)
            val cBrush = if (isLight) {
                Brush.radialGradient(
                    0.0f to Color(0xFFC49BF2).copy(alpha = 0.56f * cAlpha),
                    0.50f to Color(0xFFC49BF2).copy(alpha = 0.22f * cAlpha),
                    0.96f to Color(0xFFC49BF2).copy(alpha = 0f),
                    center = Offset(cx + cOffX, cy + cOffY),
                    radius = 78f * density * cScale,
                )
            } else {
                Brush.radialGradient(
                    0.0f to Color(0xFFA56CE8).copy(alpha = 0.66f * cAlpha),
                    0.46f to Color(0xFFA56CE8).copy(alpha = 0.28f * cAlpha),
                    0.94f to Color(0xFF9A3D7A).copy(alpha = 0f),
                    center = Offset(cx + cOffX, cy + cOffY),
                    radius = 78f * density * cScale,
                )
            }
            drawCircle(brush = cBrush, radius = 78f * density * cScale, center = Offset(cx + cOffX, cy + cOffY))

            // Layer B (Rose-Magenta)
            val bOffX = (-8f + 17f * phaseB) * density
            val bOffY = (4f - 10f * phaseB) * density
            val bScale = 0.96f + 0.13f * phaseB
            val bAlpha = if (hasPhoto) 0.62f else (0.78f + 0.18f * phaseB)
            val bBrush = if (isLight) {
                Brush.radialGradient(
                    0.0f to Color(0xFFF292B9).copy(alpha = 0.62f * bAlpha),
                    0.48f to Color(0xFFF9BEAA).copy(alpha = 0.32f * bAlpha),
                    0.96f to Color(0xFFF292B9).copy(alpha = 0f),
                    center = Offset(cx + bOffX, cy + bOffY),
                    radius = 74f * density * bScale,
                )
            } else {
                Brush.radialGradient(
                    0.0f to Color(0xFFE86EA6).copy(alpha = 0.74f * bAlpha),
                    0.42f to Color(0xFFF7A68C).copy(alpha = 0.34f * bAlpha),
                    0.72f to Color(0xFF9A3D7A).copy(alpha = 0.12f * bAlpha),
                    0.96f to Color(0xFF9A3D7A).copy(alpha = 0f),
                    center = Offset(cx + bOffX, cy + bOffY),
                    radius = 74f * density * bScale,
                )
            }
            drawCircle(brush = bBrush, radius = 74f * density * bScale, center = Offset(cx + bOffX, cy + bOffY))

            // Layer A (Sunlit Peach Core)
            val aOffX = (1f * phaseA) * density
            val aOffY = (-3f * phaseA) * density
            val aScale = 0.92f + 0.16f * phaseA
            val aAlpha = if (hasPhoto) 0.42f else (0.86f + 0.14f * phaseA)
            val aBrush = if (isLight) {
                Brush.radialGradient(
                    0.0f to Color(0xFFFFE4D4).copy(alpha = 0.96f * aAlpha),
                    0.36f to Color(0xFFF9BEAA).copy(alpha = 0.76f * aAlpha),
                    0.70f to Color(0xFFF292B9).copy(alpha = 0.32f * aAlpha),
                    0.96f to Color(0xFFF292B9).copy(alpha = 0f),
                    center = Offset(cx + aOffX, cy + aOffY),
                    radius = 58f * density * aScale,
                )
            } else {
                Brush.radialGradient(
                    0.0f to Color(0xFFFFD6C0).copy(alpha = 0.90f * aAlpha),
                    0.34f to Color(0xFFF7A68C).copy(alpha = 0.62f * aAlpha),
                    0.68f to Color(0xFFE86EA6).copy(alpha = 0.24f * aAlpha),
                    0.96f to Color(0xFFE86EA6).copy(alpha = 0f),
                    center = Offset(cx + aOffX, cy + aOffY),
                    radius = 58f * density * aScale,
                )
            }
            drawCircle(brush = aBrush, radius = 58f * density * aScale, center = Offset(cx + aOffX, cy + aOffY))
        }

        if (avatar != null) {
            val imageBitmap = remember(avatar) { avatar.asImageBitmap() }
            Image(
                bitmap = imageBitmap,
                contentDescription = stringResource(R.string.cd_living_core),
                contentScale = ContentScale.Crop,
                modifier = Modifier
                    .size(118.dp)
                    .graphicsLayer(compositingStrategy = CompositingStrategy.Offscreen)
                    .drawWithContent {
                        drawContent()
                        val r = minOf(size.width, size.height) * 0.5f
                        drawRect(
                            brush = Brush.radialGradient(
                                0.0f to Color.Black.copy(alpha = 1.0f),
                                0.32f to Color.Black.copy(alpha = 0.92f),
                                0.56f to Color.Black.copy(alpha = 0.48f),
                                0.78f to Color.Black.copy(alpha = 0.12f),
                                0.94f to Color.Black.copy(alpha = 0.0f),
                                center = Offset(size.width * 0.5f, size.height * 0.5f),
                                radius = r,
                            ),
                            blendMode = BlendMode.DstIn,
                        )
                    },
            )
        }
    }
}

/** Animated micro waveform bars (3 bars in dock, 5 bars in hold-to-talk banner). */
@Composable
fun AnimatedWaveBars(
    count: Int,
    active: Boolean,
    color: Color,
    modifier: Modifier = Modifier,
) {
    val transition = rememberInfiniteTransition(label = "wave")
    val phase by transition.animateFloat(
        initialValue = 0f,
        targetValue = 6.2831855f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 900),
            repeatMode = RepeatMode.Restart,
        ),
        label = "wavePhase",
    )
    Row(
        modifier = modifier.height(15.dp),
        horizontalArrangement = Arrangement.spacedBy(2.5.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        for (i in 0 until count) {
            val wave = if (active) (0.5f + 0.5f * sin((phase + i * 1.15f).toDouble()).toFloat()) else 0.3f
            val h = 5f + wave * 9f
            Canvas(modifier = Modifier.width(2.8.dp).height(h.dp)) {
                drawRoundRect(
                    color = color,
                    cornerRadius = CornerRadius(size.width * 0.5f, size.width * 0.5f),
                )
            }
        }
    }
}

// -- Clean Pure-Vector Minimal Icons (Zero Emoji Glyphs) --

@Composable
fun SlidersIcon(color: Color, size: Dp = 20.dp) {
    Canvas(modifier = Modifier.size(size)) {
        val s = this.size.width / 24f
        val stroke = Stroke(width = 1.8f * s, cap = StrokeCap.Round)
        drawLine(color, Offset(4f * s, 7f * s), Offset(20f * s, 7f * s), strokeWidth = 1.8f * s, cap = StrokeCap.Round)
        drawCircle(color, radius = 2.4f * s, center = Offset(9f * s, 7f * s), style = stroke)
        drawLine(color, Offset(4f * s, 17f * s), Offset(20f * s, 17f * s), strokeWidth = 1.8f * s, cap = StrokeCap.Round)
        drawCircle(color, radius = 2.4f * s, center = Offset(15f * s, 17f * s), style = stroke)
    }
}

@Composable
fun MicIcon(color: Color, muted: Boolean = false, size: Dp = 20.dp) {
    Canvas(modifier = Modifier.size(size)) {
        val s = this.size.width / 24f
        val stroke = Stroke(width = 1.9f * s, cap = StrokeCap.Round, join = StrokeJoin.Round)
        drawRoundRect(
            color = color,
            topLeft = Offset(9f * s, 3f * s),
            size = Size(6f * s, 11f * s),
            cornerRadius = CornerRadius(3f * s, 3f * s),
            style = stroke,
        )
        val arc = Path().apply {
            moveTo(5f * s, 11f * s)
            cubicTo(5f * s, 15.8f * s, 19f * s, 15.8f * s, 19f * s, 11f * s)
        }
        drawPath(arc, color = color, style = stroke)
        drawLine(color, Offset(12f * s, 18f * s), Offset(12f * s, 21f * s), strokeWidth = 1.9f * s, cap = StrokeCap.Round)
        if (muted) {
            drawLine(color, Offset(3f * s, 3f * s), Offset(21f * s, 21f * s), strokeWidth = 2.0f * s, cap = StrokeCap.Round)
        }
    }
}

@Composable
fun KeyboardIcon(color: Color, size: Dp = 20.dp) {
    Canvas(modifier = Modifier.size(size)) {
        val s = this.size.width / 24f
        val stroke = Stroke(width = 1.75f * s, cap = StrokeCap.Round, join = StrokeJoin.Round)
        drawRoundRect(
            color = color,
            topLeft = Offset(3f * s, 5f * s),
            size = Size(18f * s, 14f * s),
            cornerRadius = CornerRadius(3f * s, 3f * s),
            style = stroke,
        )
        drawCircle(color, radius = 0.9f * s, center = Offset(7.5f * s, 10f * s))
        drawCircle(color, radius = 0.9f * s, center = Offset(12f * s, 10f * s))
        drawCircle(color, radius = 0.9f * s, center = Offset(16.5f * s, 10f * s))
        drawLine(color, Offset(8f * s, 15f * s), Offset(16f * s, 15f * s), strokeWidth = 1.75f * s, cap = StrokeCap.Round)
    }
}

@Composable
fun CameraIcon(color: Color, size: Dp = 20.dp) {
    Canvas(modifier = Modifier.size(size)) {
        val s = this.size.width / 24f
        val stroke = Stroke(width = 1.75f * s, cap = StrokeCap.Round, join = StrokeJoin.Round)
        val body = Path().apply {
            moveTo(4f * s, 8.5f * s)
            lineTo(6.5f * s, 6f * s)
            lineTo(8.2f * s, 6f * s)
            lineTo(9.5f * s, 4f * s)
            lineTo(14.5f * s, 4f * s)
            lineTo(15.8f * s, 6f * s)
            lineTo(17.5f * s, 6f * s)
            lineTo(20f * s, 8.5f * s)
            lineTo(20f * s, 17.5f * s)
            lineTo(17.5f * s, 20f * s)
            lineTo(6.5f * s, 20f * s)
            lineTo(4f * s, 17.5f * s)
            close()
        }
        drawPath(body, color = color, style = stroke)
        drawCircle(color, radius = 3.4f * s, center = Offset(12f * s, 13f * s), style = stroke)
    }
}

@Composable
fun ChevronDownIcon(color: Color, size: Dp = 20.dp) {
    Canvas(modifier = Modifier.size(size)) {
        val s = this.size.width / 24f
        val path = Path().apply {
            moveTo(6f * s, 9f * s)
            lineTo(12f * s, 15f * s)
            lineTo(18f * s, 9f * s)
        }
        drawPath(path, color = color, style = Stroke(width = 2f * s, cap = StrokeCap.Round, join = StrokeJoin.Round))
    }
}

@Composable
fun SendArrowIcon(color: Color, size: Dp = 20.dp) {
    Canvas(modifier = Modifier.size(size)) {
        val s = this.size.width / 24f
        val stroke = Stroke(width = 2.2f * s, cap = StrokeCap.Round, join = StrokeJoin.Round)
        drawLine(color, Offset(12f * s, 19f * s), Offset(12f * s, 5f * s), strokeWidth = 2.2f * s, cap = StrokeCap.Round)
        val head = Path().apply {
            moveTo(6f * s, 11f * s)
            lineTo(12f * s, 5f * s)
            lineTo(18f * s, 11f * s)
        }
        drawPath(head, color = color, style = stroke)
    }
}

@Composable
fun CloseXIcon(color: Color, size: Dp = 20.dp) {
    Canvas(modifier = Modifier.size(size)) {
        val s = this.size.width / 24f
        drawLine(color, Offset(6f * s, 6f * s), Offset(18f * s, 18f * s), strokeWidth = 2f * s, cap = StrokeCap.Round)
        drawLine(color, Offset(18f * s, 6f * s), Offset(6f * s, 18f * s), strokeWidth = 2f * s, cap = StrokeCap.Round)
    }
}

@Composable
fun BackArrowIcon(color: Color, size: Dp = 22.dp) {
    Canvas(modifier = Modifier.size(size)) {
        val s = this.size.width / 24f
        val stroke = Stroke(width = 2f * s, cap = StrokeCap.Round, join = StrokeJoin.Round)
        drawLine(color, Offset(19f * s, 12f * s), Offset(5f * s, 12f * s), strokeWidth = 2f * s, cap = StrokeCap.Round)
        val head = Path().apply {
            moveTo(12f * s, 19f * s)
            lineTo(5f * s, 12f * s)
            lineTo(12f * s, 5f * s)
        }
        drawPath(head, color = color, style = stroke)
    }
}

@Composable
fun ChevronRightIcon(color: Color, size: Dp = 16.dp) {
    Canvas(modifier = Modifier.size(size)) {
        val s = this.size.width / 24f
        val path = Path().apply {
            moveTo(9f * s, 6f * s)
            lineTo(15f * s, 12f * s)
            lineTo(9f * s, 18f * s)
        }
        drawPath(path, color = color, style = Stroke(width = 2f * s, cap = StrokeCap.Round, join = StrokeJoin.Round))
    }
}

@Composable
fun CheckIcon(color: Color, size: Dp = 18.dp) {
    Canvas(modifier = Modifier.size(size)) {
        val s = this.size.width / 24f
        val path = Path().apply {
            moveTo(4f * s, 12f * s)
            lineTo(9.5f * s, 17.5f * s)
            lineTo(20f * s, 6.5f * s)
        }
        drawPath(path, color = color, style = Stroke(width = 2.4f * s, cap = StrokeCap.Round, join = StrokeJoin.Round))
    }
}

/** Harmonized 2D icon preview rendered directly as vector canvas for Terminal Appearance. */
@Composable
fun WifeIconPreviewCanvas(isDark: Boolean, size: Dp = 60.dp) {
    Canvas(modifier = Modifier.size(size)) {
        val s = this.size.width
        val scale = s / 512f
        val bgBrush = if (isDark) {
            Brush.linearGradient(
                listOf(Color(0xFF291A32), Color(0xFF1D1326), Color(0xFF160F1D)),
                start = Offset(s * 0.16f, s * 0.06f),
                end = Offset(s * 0.85f, s * 0.95f),
            )
        } else {
            Brush.linearGradient(
                listOf(Color(0xFFFFFBF9), Color(0xFFFCF4F3), Color(0xFFF2E4E6)),
                start = Offset(s * 0.16f, s * 0.06f),
                end = Offset(s * 0.85f, s * 0.95f),
            )
        }
        drawRoundRect(brush = bgBrush, cornerRadius = CornerRadius(s * 0.24f, s * 0.24f))

        val markBrush = if (isDark) {
            Brush.verticalGradient(
                listOf(Color(0xFFF7A68C), Color(0xFFE86EA6), Color(0xFFA56CE8)),
                startY = 92f * scale,
                endY = 424f * scale,
            )
        } else {
            Brush.verticalGradient(
                listOf(Color(0xFFE8937E), Color(0xFFD6698C), Color(0xFF9A72CC)),
                startY = 92f * scale,
                endY = 424f * scale,
            )
        }
        val arcSize = Size(332f * scale, 332f * scale)
        val arcTopLeft = Offset(90f * scale, 90f * scale)
        val arcStroke = Stroke(width = 26f * scale, cap = StrokeCap.Round)
        drawArc(brush = markBrush, startAngle = 110f, sweepAngle = 137f, useCenter = false, topLeft = arcTopLeft, size = arcSize, style = arcStroke)
        drawArc(brush = markBrush, startAngle = -67f, sweepAngle = 137f, useCenter = false, topLeft = arcTopLeft, size = arcSize, style = arcStroke)

        val bars = listOf(
            floatArrayOf(156f, 226f, 24f, 60f),
            floatArrayOf(199.5f, 195f, 25f, 122f),
            floatArrayOf(243f, 158f, 26f, 196f),
            floatArrayOf(287.5f, 195f, 25f, 122f),
            floatArrayOf(332f, 226f, 24f, 60f),
        )
        for (b in bars) {
            drawRoundRect(
                brush = markBrush,
                topLeft = Offset(b[0] * scale, b[1] * scale),
                size = Size(b[2] * scale, b[3] * scale),
                cornerRadius = CornerRadius(b[2] * 0.5f * scale, b[2] * 0.5f * scale),
            )
        }
    }
}
