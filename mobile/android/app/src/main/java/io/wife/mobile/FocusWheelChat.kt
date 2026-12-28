package io.wife.mobile

import android.graphics.BitmapFactory
import android.os.Build
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.blur
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.pow

/**
 * Silky optical Focus-Wheel scrollable chat history (1:1 v5 blueprint):
 * - Center item (d = 0): scale = 1.0, opacity = 1.0, blur = 0dp
 * - Scrolling away smoothly scales down (1.0 -> 0.84), softly blurs (0 -> 4.5dp), and fades (1.0 -> 0.14)
 * - Soft top & bottom vertical fade mask; tap any older item to glide it smoothly to optical center
 */
@Composable
fun FocusWheelChat(
    screen: Screen,
    palette: WifePalette,
    listState: LazyListState,
    playingId: String?,
    onPlay: (Item) -> Unit,
    onLookPhoto: (String) -> Unit,
    onScrolledAwayChanged: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    val scope = rememberCoroutineScope()
    val density = LocalDensity.current

    val totalEntries = screen.items.size +
        (if (screen.items.isEmpty() && screen.typing.isEmpty()) 1 else 0) +
        (if (screen.typing.isNotEmpty()) 1 else 0) +
        (if (screen.note.isNotEmpty()) 1 else 0)

    val scrolledAway by remember(totalEntries) {
        derivedStateOf {
            val layout = listState.layoutInfo
            val lastVisible = layout.visibleItemsInfo.lastOrNull()?.index ?: 0
            totalEntries > 0 && lastVisible < totalEntries - 1
        }
    }

    LaunchedEffect(scrolledAway) {
        onScrolledAwayChanged(scrolledAway)
    }

    LaunchedEffect(screen.items.size, screen.typing) {
        if (totalEntries > 0) {
            listState.animateScrollToItem(totalEntries - 1)
        }
    }

    BoxWithConstraints(modifier = modifier.fillMaxWidth()) {
        val viewportPx = with(density) { maxHeight.toPx() }
        val focalY = viewportPx * 0.48f
        val falloffRadius = max(with(density) { 150.dp.toPx() }, viewportPx * 0.44f)
        val topPad = maxOf(120.dp, maxHeight * 0.34f)
        val bottomPad = maxOf(180.dp, maxHeight * 0.44f)

        LazyColumn(
            state = listState,
            contentPadding = PaddingValues(top = topPad, bottom = bottomPad, start = 22.dp, end = 22.dp),
            verticalArrangement = Arrangement.spacedBy(24.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            modifier = Modifier
                .fillMaxSize()
                .graphicsLayer(compositingStrategy = CompositingStrategy.Offscreen)
                .drawWithContent {
                    drawContent()
                    drawRect(
                        brush = Brush.verticalGradient(
                            0.00f to Color.Transparent,
                            0.14f to Color.Black.copy(alpha = 0.48f),
                            0.31f to Color.Black,
                            0.69f to Color.Black,
                            0.86f to Color.Black.copy(alpha = 0.48f),
                            1.00f to Color.Transparent,
                        ),
                        blendMode = BlendMode.DstIn,
                    )
                },
        ) {
            if (screen.items.isEmpty() && screen.typing.isEmpty()) {
                item(key = "welcome") {
                    FocusWheelItemSlot(0, listState, focalY, falloffRadius) {
                        HerWheelBubble(
                            text = stringResource(R.string.chat_welcome),
                            palette = palette,
                        )
                    }
                }
            }

            itemsIndexed(screen.items, key = { _, item -> item.id }) { idx, item ->
                val listIndex = idx + if (screen.items.isEmpty() && screen.typing.isEmpty()) 1 else 0
                val interactionSource = remember { MutableInteractionSource() }
                FocusWheelItemSlot(listIndex, listState, focalY, falloffRadius) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable(interactionSource = interactionSource, indication = null) {
                                scope.launch {
                                    listState.animateScrollToItem(listIndex, scrollOffset = -(focalY * 0.55f).toInt())
                                }
                            },
                        contentAlignment = Alignment.Center,
                    ) {
                        if (!item.his) {
                            HerWheelMessage(item, palette, playingId == item.id, onPlay)
                        } else {
                            HisWheelMessage(item, palette, playingId == item.id, onPlay, onLookPhoto)
                        }
                    }
                }
            }

            if (screen.typing.isNotEmpty()) {
                val typingIndex = screen.items.size
                item(key = "streaming-typing") {
                    FocusWheelItemSlot(typingIndex, listState, focalY, falloffRadius) {
                        HerWheelBubble(text = screen.typing, palette = palette)
                    }
                }
            }

            if (screen.note.isNotEmpty()) {
                item(key = "status-note") {
                    Text(
                        text = screen.note,
                        color = palette.textSecondary,
                        fontSize = 13.sp,
                        textAlign = TextAlign.Center,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 24.dp),
                    )
                }
            }
        }
    }
}

@Composable
private fun FocusWheelItemSlot(
    index: Int,
    listState: LazyListState,
    focalY: Float,
    falloffRadius: Float,
    content: @Composable () -> Unit,
) {
    val normD by remember(index, focalY, falloffRadius) {
        derivedStateOf {
            val info = listState.layoutInfo.visibleItemsInfo.firstOrNull { it.index == index }
            if (info == null || falloffRadius <= 1f) {
                0f
            } else {
                val centerInView = info.offset + info.size * 0.5f - listState.layoutInfo.viewportStartOffset
                (abs(centerInView - focalY) / falloffRadius).coerceIn(0f, 1f)
            }
        }
    }
    val scale = 1.0f - 0.16f * normD.pow(1.32f)
    val opacity = 1.0f - 0.86f * normD.pow(1.24f)
    val blurDp = 4.5f * normD.pow(1.55f)

    val blurMod = if (Build.VERSION.SDK_INT >= 31 && blurDp >= 0.12f) {
        Modifier.blur(blurDp.dp)
    } else {
        Modifier
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .then(blurMod)
            .graphicsLayer {
                scaleX = scale
                scaleY = scale
                alpha = opacity
            },
        contentAlignment = Alignment.Center,
    ) {
        content()
    }
}

@Composable
private fun HerWheelMessage(
    item: Item,
    palette: WifePalette,
    playing: Boolean,
    onPlay: (Item) -> Unit,
) {
    val uriHandler = LocalUriHandler.current
    val shape = RoundedCornerShape(24.dp)
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = Modifier
            .widthIn(max = 332.dp)
            .clip(shape)
            .background(palette.herBubbleFill)
            .border(0.75.dp, palette.herBubbleRim, shape)
            .padding(horizontal = 18.dp, vertical = 12.dp),
    ) {
        if (item.kind == "voice") {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .clickable { onPlay(item) }
                    .padding(bottom = 6.dp),
            ) {
                AnimatedWaveBars(count = 3, active = playing, color = palette.accent)
                Spacer(Modifier.width(8.dp))
                Text(
                    text = "${maxOf(1, item.ms / 1000)}${stringResource(R.string.glyph_seconds)}",
                    color = palette.accent,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Medium,
                )
            }
        }
        if (item.link.isNotEmpty()) {
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier.clickable { uriHandler.openUri(item.link) },
            ) {
                Text(
                    text = item.text,
                    color = palette.textSpoken,
                    fontSize = 16.sp,
                    lineHeight = 24.sp,
                    textAlign = TextAlign.Center,
                )
                Spacer(Modifier.height(4.dp))
                Text(
                    text = stringResource(R.string.open_link),
                    color = palette.accent,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Medium,
                )
            }
        } else {
            Text(
                text = item.text,
                color = palette.textSpoken,
                fontSize = 16.sp,
                lineHeight = 24.sp,
                textAlign = TextAlign.Center,
            )
        }
    }
}

@Composable
private fun HerWheelBubble(text: String, palette: WifePalette) {
    val shape = RoundedCornerShape(24.dp)
    Box(
        modifier = Modifier
            .widthIn(max = 332.dp)
            .clip(shape)
            .background(palette.herBubbleFill)
            .border(0.75.dp, palette.herBubbleRim, shape)
            .padding(horizontal = 18.dp, vertical = 12.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = text,
            color = palette.textSpoken,
            fontSize = 16.sp,
            lineHeight = 24.sp,
            textAlign = TextAlign.Center,
        )
    }
}

@Composable
private fun HisWheelMessage(
    item: Item,
    palette: WifePalette,
    playing: Boolean,
    onPlay: (Item) -> Unit,
    onLookPhoto: (String) -> Unit,
) {
    val pillShape = RoundedCornerShape(20.dp)
    Column(horizontalAlignment = Alignment.CenterHorizontally) {
        if (item.kind == "voice") {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .widthIn(max = 286.dp)
                    .clip(pillShape)
                    .background(palette.hisPillFill)
                    .border(0.6.dp, palette.rimSubtle, pillShape)
                    .clickable { onPlay(item) }
                    .padding(horizontal = 16.dp, vertical = 9.dp),
            ) {
                AnimatedWaveBars(count = 3, active = playing, color = palette.accent)
                Spacer(Modifier.width(8.dp))
                Text(
                    text = item.text.ifEmpty { "${maxOf(1, item.ms / 1000)}${stringResource(R.string.glyph_seconds)}" },
                    color = palette.textHis,
                    fontSize = 15.sp,
                    lineHeight = 21.sp,
                )
            }
        } else if (item.text.isNotEmpty()) {
            Box(
                modifier = Modifier
                    .widthIn(max = 286.dp)
                    .clip(pillShape)
                    .background(palette.hisPillFill)
                    .border(0.6.dp, palette.rimSubtle, pillShape)
                    .padding(horizontal = 16.dp, vertical = 9.dp),
            ) {
                Text(
                    text = item.text,
                    color = palette.textHis,
                    fontSize = 15.sp,
                    lineHeight = 21.sp,
                    textAlign = TextAlign.Center,
                )
            }
        }

        if (item.kind == "photo") {
            val bitmap = remember(item.id) {
                Wife.chat.photo(item.id)?.let { BitmapFactory.decodeByteArray(it, 0, it.size) }?.asImageBitmap()
            }
            if (bitmap != null) {
                Spacer(Modifier.height(8.dp))
                val frameShape = RoundedCornerShape(18.dp)
                Image(
                    bitmap = bitmap,
                    contentDescription = stringResource(R.string.cd_photo),
                    contentScale = ContentScale.Crop,
                    modifier = Modifier
                        .width(196.dp)
                        .heightIn(max = 146.dp)
                        .clip(frameShape)
                        .border(1.dp, palette.rimGlass, frameShape)
                        .clickable { onLookPhoto(item.id) },
                )
            }
        }

        if (item.deliveryError.isNotEmpty()) {
            Spacer(Modifier.height(4.dp))
            Text(text = item.deliveryError, color = palette.textDanger, fontSize = 12.sp)
        } else if (item.kind == "voice" && item.heard == false) {
            Spacer(Modifier.height(4.dp))
            Text(text = stringResource(R.string.voice_not_recognized), color = palette.textDanger, fontSize = 12.sp)
        }
    }
}
