package io.wife.mobile

import android.Manifest
import android.app.Application
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.provider.Settings
import android.util.Log
import android.view.HapticFeedbackConstants
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.journeyapps.barcodescanner.ScanContract
import com.journeyapps.barcodescanner.ScanOptions
import io.wife.mobile.voice.Player
import io.wife.mobile.voice.Recorder
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.io.File

class App : Application() {
    override fun onCreate() {
        super.onCreate()
        Wife.start(this)
    }
}

private class ActivityActions(
    val scan: () -> Unit,
    val photo: () -> Unit,
    val gallery: () -> Unit,
    val keepRunning: () -> Unit,
    val running: () -> Boolean,
    val autostart: () -> Unit,
    val overlaySettings: () -> Unit,
    val ensureMicrophone: (() -> Unit) -> Boolean,
    val hasMicrophone: () -> Boolean,
)

class MainActivity : ComponentActivity() {
    private var afterMicrophone: (() -> Unit)? = null
    private var shot: File? = null
    private var photoOwner: Chat? = null

    override fun attachBaseContext(newBase: Context) {
        val persisted = HostLocale.loadPersisted(newBase)
        super.attachBaseContext(HostLocale.applyToContext(newBase, persisted))
    }

    private fun localizedString(resId: Int): String =
        Wife.localizedContext(this).getString(resId)

    private val scan = registerForActivityResult(ScanContract()) { result ->
        val qr = result.contents ?: return@registerForActivityResult
        val address = qr.startsWith("wife://here?")
        Wife.note(localizedString(if (address) R.string.note_updating_address else R.string.note_pairing))
        Wife.scope.launch {
            val problem = if (address) {
                if (Wife.link.applyHereURI(qr)) null else localizedString(R.string.note_here_code_invalid)
            } else {
                Wife.link.pair(qr, Build.MODEL)?.let(::localizedString)
            }
            Wife.refresh()
            Wife.note(problem ?: "")
            if (problem == null) {
                Wife.session?.hangUp()
                LinkService.start(this@MainActivity)
                Wife.connectNow()
            }
        }
    }

    private val microphone = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) afterMicrophone?.invoke() else Wife.note(localizedString(R.string.note_mic_permission))
        afterMicrophone = null
    }

    private val camera = registerForActivityResult(ActivityResultContracts.TakePicture()) { taken ->
        val file = shot
        val owner = photoOwner
        photoOwner = null
        shot = null
        if (taken && file != null && owner != null) {
            runCatching { Wife.sendPhoto(file.readBytes(), owner) }
                .onFailure {
                    Log.w("MainActivity", "Failed to read captured photo", it)
                    Wife.note(localizedString(R.string.note_photo_unreadable))
                }
        }
        file?.delete()
    }

    private val cameraAllowed = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted && photoOwner != null) {
            takePhoto()
        } else {
            photoOwner = null
            Log.w("MainActivity", "Camera permission denied")
        }
    }

    private val gallery = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        val owner = photoOwner ?: return@registerForActivityResult
        photoOwner = null
        uri ?: return@registerForActivityResult
        contentResolver.openInputStream(uri)?.use { Wife.sendPhoto(it.readBytes(), owner) }
    }

    private fun granted(permission: String) =
        ContextCompat.checkSelfPermission(this, permission) == PackageManager.PERMISSION_GRANTED

    private fun ensureMicrophone(then: () -> Unit): Boolean {
        if (granted(Manifest.permission.RECORD_AUDIO)) {
            then()
            return true
        }
        afterMicrophone = then
        microphone.launch(Manifest.permission.RECORD_AUDIO)
        return false
    }

    private fun takePhoto() {
        if (!granted(Manifest.permission.CAMERA)) return cameraAllowed.launch(Manifest.permission.CAMERA)
        val file = File(File(cacheDir, "photos").apply { mkdirs() }, "shot.jpg")
        shot = file
        camera.launch(FileProvider.getUriForFile(this, "io.wife.mobile.photos", file))
    }

    private fun running() = getSystemService(PowerManager::class.java).isIgnoringBatteryOptimizations(packageName)

    private fun openAutostart() {
        startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:$packageName")))
    }

    private fun openOverlayPermission() {
        if (!Settings.canDrawOverlays(this)) {
            startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (Build.VERSION.SDK_INT >= 33 && !granted(Manifest.permission.POST_NOTIFICATIONS)) {
            registerForActivityResult(ActivityResultContracts.RequestPermission()) {}.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        if (Wife.screen.value.paired) LinkService.start(this)

        val actions = ActivityActions(
            scan = {
                scan.launch(
                    ScanOptions()
                        .setPrompt(localizedString(R.string.scan_prompt))
                        .setBeepEnabled(false)
                        .setOrientationLocked(false),
                )
            },
            photo = { photoOwner = Wife.chat; takePhoto() },
            gallery = {
                photoOwner = Wife.chat
                gallery.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
            },
            keepRunning = {
                startActivity(Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:$packageName")))
            },
            running = ::running,
            autostart = ::openAutostart,
            overlaySettings = ::openOverlayPermission,
            ensureMicrophone = ::ensureMicrophone,
            hasMicrophone = { granted(Manifest.permission.RECORD_AUDIO) },
        )

        setContent {
            val screen by Wife.screen.collectAsState()
            val systemDark = isSystemInDarkTheme()
            val isLight = when (screen.themeMode) {
                ThemeMode.LIGHT -> true
                ThemeMode.DARK -> false
                ThemeMode.SYSTEM -> !systemDark
            }
            val palette = if (isLight) LightWifePalette else DarkWifePalette

            LaunchedEffect(isLight) {
                val style = if (isLight) {
                    SystemBarStyle.light(android.graphics.Color.TRANSPARENT, android.graphics.Color.TRANSPARENT)
                } else {
                    SystemBarStyle.dark(android.graphics.Color.TRANSPARENT)
                }
                enableEdgeToEdge(statusBarStyle = style, navigationBarStyle = style)
            }

            val colorScheme = if (isLight) {
                lightColorScheme(primary = palette.accent, background = palette.seaBase, surface = palette.surface)
            } else {
                darkColorScheme(primary = palette.accent, background = palette.seaBase, surface = palette.surface)
            }

            val localizedContext = remember(screen.hostUiLang) {
                HostLocale.applyToContext(this@MainActivity, screen.hostUiLang)
            }
            CompositionLocalProvider(
                LocalContext provides localizedContext,
                LocalConfiguration provides localizedContext.resources.configuration,
            ) {
                MaterialTheme(colorScheme = colorScheme) {
                    WifeRootScreen(screen = screen, palette = palette, actions = actions)
                }
            }
        }
    }

    override fun onStart() {
        super.onStart()
        Wife.foreground(true)
    }

    override fun onStop() {
        Wife.foreground(false)
        super.onStop()
    }
}

@Composable
private fun WifeRootScreen(
    screen: Screen,
    palette: WifePalette,
    actions: ActivityActions,
) {
    var lookingPhotoId by remember { mutableStateOf<String?>(null) }

    Box(modifier = Modifier.fillMaxSize().background(palette.seaBase)) {
        if (!screen.paired) {
            PairingScreen(screen = screen, palette = palette, onScan = actions.scan)
        } else {
            CompanionScreen(
                screen = screen,
                palette = palette,
                actions = actions,
                onLookPhoto = { lookingPhotoId = it },
            )
        }
        lookingPhotoId?.let { id ->
            PhotoViewerOverlay(id = id, onClose = { lookingPhotoId = null })
        }
    }
}

@Composable
private fun CompanionScreen(
    screen: Screen,
    palette: WifePalette,
    actions: ActivityActions,
    onLookPhoto: (String) -> Unit,
) {
    val context = LocalContext.current
    val view = LocalView.current
    val scope = rememberCoroutineScope()
    val recorder = remember { Recorder() }
    val playingId by Player.playing.collectAsState()
    val listState = rememberLazyListState()
    val focusRequester = remember { FocusRequester() }

    var settingsOpen by remember { mutableStateOf(false) }
    var cameraSheetOpen by remember { mutableStateOf(false) }
    var typingOpen by remember { mutableStateOf(false) }
    var typed by remember(screen.chatKey) { mutableStateOf("") }
    var voicePopoverOpen by remember { mutableStateOf(false) }
    var isHoldingVoice by remember { mutableStateOf(false) }
    var holdCancelling by remember { mutableStateOf(false) }
    var scrolledAway by remember { mutableStateOf(false) }

    val herName = screen.her.ifEmpty { stringResource(R.string.default_her_name) }
    val isSpeakingVisual = screen.isStreamingReply || isHoldingVoice || screen.call

    if (settingsOpen) {
        BackHandler { settingsOpen = false }
    } else if (cameraSheetOpen) {
        BackHandler { cameraSheetOpen = false }
    } else if (typingOpen) {
        BackHandler { typingOpen = false }
    }

    LaunchedEffect(typingOpen) {
        if (typingOpen) {
            delay(120)
            runCatching { focusRequester.requestFocus() }
                .onFailure { Log.w("MainActivity", "Failed to focus text input", it) }
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
        // 1. Full-Screen Restrained Warm Dusk-Rose Living Fluid Backdrop (State-Driven Only)
        FluidSeaBackdrop(
            isLight = palette.isLight,
            voiceMode = screen.voiceMode,
            isHoldingVoice = isHoldingVoice,
            isStreamingReply = screen.isStreamingReply,
            burstToken = screen.seaBurstToken,
            burstAmount = screen.seaBurstAmount,
        )

        // 2. Main Vertical Companion Stage
        Column(
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .imePadding()
                .clickable(
                    interactionSource = remember { MutableInteractionSource() },
                    indication = null,
                ) {
                    if (voicePopoverOpen) voicePopoverOpen = false
                },
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            // Top Bar (Her Name + Minimal Liquid-Glass Settings Button)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(54.dp)
                    .padding(horizontal = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(
                    text = herName,
                    color = palette.textPrimary.copy(alpha = 0.90f),
                    fontSize = 17.sp,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier.padding(start = 6.dp),
                )
                Box(
                    modifier = Modifier
                        .size(48.dp)
                        .clip(CircleShape)
                        .background(palette.glassLiquid)
                        .border(1.dp, palette.rimGlass, CircleShape)
                        .clickable {
                            voicePopoverOpen = false
                            typingOpen = false
                            settingsOpen = true
                        },
                    contentAlignment = Alignment.Center,
                ) {
                    SlidersIcon(color = palette.textPrimary, size = 20.dp)
                }
            }

            // Elevated Borderless Living Core
            Box(
                modifier = Modifier.height(126.dp),
                contentAlignment = Alignment.Center,
            ) {
                LivingCore(
                    avatar = screen.avatar,
                    isLight = palette.isLight,
                    isSpeaking = isSpeakingVisual,
                    onTap = {
                        voicePopoverOpen = false
                        Wife.triggerSeaBurst(0.76f)
                        if (screen.hapticsEnabled) view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    },
                )
            }

            // Silky Optical Focus-Wheel Scrollable History
            FocusWheelChat(
                screen = screen,
                palette = palette,
                listState = listState,
                playingId = playingId,
                onPlay = Wife::play,
                onLookPhoto = onLookPhoto,
                onScrolledAwayChanged = { scrolledAway = it },
                modifier = Modifier
                    .weight(1f)
                    .padding(bottom = 84.dp),
            )
        }

        // 3. Bottom Floating Layer: Back-to-Latest Pill, Hold-Voice Banner, 3-Button Dock, Typing Bar
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .navigationBarsPadding()
                .imePadding()
                .padding(bottom = if (typingOpen) 10.dp else 18.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            AnimatedVisibility(visible = isHoldingVoice, enter = fadeIn() + scaleIn(), exit = fadeOut() + scaleOut()) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier
                        .clip(CircleShape)
                        .background(palette.glassStrong)
                        .border(1.dp, if (holdCancelling) palette.textDanger else palette.accent, CircleShape)
                        .padding(horizontal = 18.dp, vertical = 10.dp),
                ) {
                    AnimatedWaveBars(count = 5, active = !holdCancelling, color = if (holdCancelling) palette.textDanger else palette.accent)
                    Text(
                        text = stringResource(if (holdCancelling) R.string.hold_release_cancel else R.string.chat_hold_listening),
                        color = palette.textSpoken,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }

            AnimatedVisibility(
                visible = scrolledAway && !isHoldingVoice && !typingOpen,
                enter = fadeIn() + slideInVertically { it / 2 },
                exit = fadeOut() + slideOutVertically { it / 2 },
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    modifier = Modifier
                        .height(36.dp)
                        .clip(CircleShape)
                        .background(palette.glassStrong)
                        .border(1.dp, palette.rimGlass, CircleShape)
                        .clickable {
                            scope.launch {
                                val target = maxOf(0, screen.items.size - 1)
                                listState.animateScrollToItem(target)
                            }
                        }
                        .padding(horizontal = 16.dp),
                ) {
                    ChevronDownIcon(color = palette.textPrimary, size = 14.dp)
                    Text(
                        text = stringResource(R.string.chat_back_to_latest),
                        color = palette.textPrimary,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }

            if (typingOpen) {
                // Hidden-by-Default Floating Liquid-Glass Typing Bar (Restrained Downward Chevron Dismiss)
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 10.dp)
                        .clip(RoundedCornerShape(28.dp))
                        .background(palette.glassStrong)
                        .border(1.dp, palette.rimGlass, RoundedCornerShape(28.dp))
                        .padding(8.dp),
                ) {
                    Box(
                        modifier = Modifier
                            .size(48.dp)
                            .clip(CircleShape)
                            .clickable { typingOpen = false },
                        contentAlignment = Alignment.Center,
                    ) {
                        ChevronDownIcon(color = palette.textSecondary, size = 20.dp)
                    }

                    val submit = {
                        if (Wife.type(typed, Wife.chat)) {
                            typed = ""
                            typingOpen = false
                        }
                    }

                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .height(48.dp)
                            .clip(RoundedCornerShape(24.dp))
                            .background(palette.glassSubtle)
                            .border(1.dp, palette.rimGlass, RoundedCornerShape(24.dp))
                            .padding(horizontal = 16.dp),
                        contentAlignment = Alignment.CenterStart,
                    ) {
                        if (typed.isEmpty()) {
                            Text(
                                text = stringResource(R.string.input_placeholder),
                                color = palette.textTertiary,
                                fontSize = 16.sp,
                            )
                        }
                        BasicTextField(
                            value = typed,
                            onValueChange = { typed = it },
                            singleLine = true,
                            textStyle = TextStyle(color = palette.textPrimary, fontSize = 16.sp),
                            cursorBrush = SolidColor(palette.accent),
                            keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                            keyboardActions = KeyboardActions(onSend = { submit() }),
                            modifier = Modifier
                                .fillMaxWidth()
                                .focusRequester(focusRequester),
                        )
                    }

                    Box(
                        modifier = Modifier
                            .size(48.dp)
                            .clip(CircleShape)
                            .background(palette.accentGradient)
                            .clickable(onClick = submit),
                        contentAlignment = Alignment.Center,
                    ) {
                        SendArrowIcon(color = palette.onAccent, size = 20.dp)
                    }
                }
            } else {
                // Floating 3-State Voice Mode Popover
                AnimatedVisibility(
                    visible = voicePopoverOpen,
                    enter = fadeIn() + scaleIn(initialScale = 0.94f),
                    exit = fadeOut() + scaleOut(targetScale = 0.94f),
                ) {
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                        modifier = Modifier
                            .clip(CircleShape)
                            .background(palette.glassStrong)
                            .border(1.dp, palette.rimGlass, CircleShape)
                            .padding(5.dp),
                    ) {
                        VoicePopoverSegment(
                            label = stringResource(R.string.voice_mode_always),
                            selected = screen.voiceMode == VoiceMode.ALWAYS,
                            palette = palette,
                            onClick = {
                                voicePopoverOpen = false
                                Wife.setVoiceMode(VoiceMode.ALWAYS, contextForCall = context, hasMicPermission = actions.hasMicrophone())
                            },
                        )
                        VoicePopoverSegment(
                            label = stringResource(R.string.voice_mode_hold),
                            selected = screen.voiceMode == VoiceMode.HOLD,
                            palette = palette,
                            onClick = {
                                voicePopoverOpen = false
                                Wife.setVoiceMode(VoiceMode.HOLD)
                            },
                        )
                        VoicePopoverSegment(
                            label = stringResource(R.string.voice_mode_off),
                            selected = screen.voiceMode == VoiceMode.OFF,
                            palette = palette,
                            onClick = {
                                voicePopoverOpen = false
                                Wife.setVoiceMode(VoiceMode.OFF)
                            },
                        )
                    }
                }

                // Icon-Only 3-Button Floating Liquid-Glass Capsule (>= 48x48dp Targets)
                Row(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier
                        .width(228.dp)
                        .clip(RoundedCornerShape(32.dp))
                        .background(palette.glassLiquid)
                        .border(1.dp, palette.rimGlass, RoundedCornerShape(32.dp))
                        .padding(6.dp),
                ) {
                    // Button 1: Voice 3-State Icon Button
                    VoiceDockSlot(
                        voiceMode = screen.voiceMode,
                        isHolding = isHoldingVoice,
                        palette = palette,
                        recorder = recorder,
                        hapticsEnabled = screen.hapticsEnabled,
                        hasMicPermission = actions.hasMicrophone,
                        ensureMic = actions.ensureMicrophone,
                        onTogglePopover = { voicePopoverOpen = !voicePopoverOpen },
                        onHoldingChanged = { holding, cancelling ->
                            isHoldingVoice = holding
                            holdCancelling = cancelling
                            if (holding) {
                                voicePopoverOpen = false
                                Wife.triggerSeaBurst(0.98f)
                            }
                        },
                        onSendVoice = { bytes, ms -> Wife.sendVoice(bytes, ms, Wife.chat) },
                        modifier = Modifier.weight(1f),
                    )

                    // Button 2: Keyboard Icon Button
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .height(52.dp)
                            .clip(RoundedCornerShape(26.dp))
                            .clickable {
                                voicePopoverOpen = false
                                typingOpen = true
                            },
                        contentAlignment = Alignment.Center,
                    ) {
                        KeyboardIcon(color = palette.textPrimary, size = 20.dp)
                    }

                    // Button 3: Camera Icon Button
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .height(52.dp)
                            .clip(RoundedCornerShape(26.dp))
                            .clickable {
                                voicePopoverOpen = false
                                cameraSheetOpen = true
                            },
                        contentAlignment = Alignment.Center,
                    ) {
                        CameraIcon(color = palette.textPrimary, size = 20.dp)
                    }
                }
            }
        }

        // 4. Translucent Camera / Photo Sheet
        if (cameraSheetOpen) {
            CameraPhotoSheetOverlay(
                palette = palette,
                onTakePhoto = {
                    cameraSheetOpen = false
                    actions.photo()
                },
                onPickGallery = {
                    cameraSheetOpen = false
                    actions.gallery()
                },
                onClose = { cameraSheetOpen = false },
            )
        }

        // 5. Pure-Typography 5-Group Thin-Terminal Settings Sheet
        if (settingsOpen) {
            SettingsSheetOverlay(
                screen = screen,
                palette = palette,
                onScanQr = {
                    settingsOpen = false
                    actions.scan()
                },
                onOpenBatterySettings = actions.keepRunning,
                isBatteryUnrestricted = actions.running,
                onOpenAutostart = actions.autostart,
                onOpenOverlayPermission = actions.overlaySettings,
                onClose = { settingsOpen = false },
            )
        }
    }
}

@Composable
private fun VoicePopoverSegment(
    label: String,
    selected: Boolean,
    palette: WifePalette,
    onClick: () -> Unit,
) {
    Box(
        modifier = Modifier
            .widthIn(min = 70.dp)
            .height(44.dp)
            .clip(CircleShape)
            .then(
                if (selected) Modifier.background(palette.accentGradient)
                else Modifier,
            )
            .clickable(onClick = onClick)
            .padding(horizontal = 14.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = label,
            color = if (selected) palette.onAccent else palette.textSecondary,
            fontSize = 14.sp,
            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
        )
    }
}

@Composable
private fun VoiceDockSlot(
    voiceMode: VoiceMode,
    isHolding: Boolean,
    palette: WifePalette,
    recorder: Recorder,
    hapticsEnabled: Boolean,
    hasMicPermission: () -> Boolean,
    ensureMic: (() -> Unit) -> Boolean,
    onTogglePopover: () -> Unit,
    onHoldingChanged: (Boolean, Boolean) -> Unit,
    onSendVoice: (ByteArray, Int) -> Unit,
    modifier: Modifier = Modifier,
) {
    val view = LocalView.current
    val scope = rememberCoroutineScope()
    val modeState by rememberUpdatedState(voiceMode)
    val togglePopoverState by rememberUpdatedState(onTogglePopover)
    val holdingChangedState by rememberUpdatedState(onHoldingChanged)
    val sendVoiceState by rememberUpdatedState(onSendVoice)
    val shape = RoundedCornerShape(26.dp)

    val bgMod = when {
        voiceMode == VoiceMode.ALWAYS || isHolding -> Modifier.background(palette.accentGradient)
        voiceMode == VoiceMode.HOLD -> Modifier.background(palette.accentSoft).border(0.9.dp, palette.rimGlass, shape)
        else -> Modifier.background(palette.glassSubtle)
    }

    Box(
        modifier = modifier
            .height(52.dp)
            .clip(shape)
            .then(bgMod)
            .pointerInput(Unit) {
                awaitEachGesture {
                    val first = awaitFirstDown(requireUnconsumed = false)
                    val downTime = System.currentTimeMillis()
                    var startedRecording = false
                    var cancelling = false
                    val cancelLimit = 60.dp.toPx()

                    val holdJob = if (modeState == VoiceMode.HOLD) {
                        scope.launch {
                            delay(160)
                            if (hasMicPermission()) {
                                recorder.start()
                                startedRecording = true
                                if (hapticsEnabled) view.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                                holdingChangedState(true, false)
                            } else {
                                ensureMic {}
                            }
                        }
                    } else {
                        null
                    }

                    while (true) {
                        val event = awaitPointerEvent()
                        val change = event.changes.firstOrNull { it.id == first.id } ?: break
                        if (startedRecording) {
                            val nextCancel = first.position.y - change.position.y > cancelLimit
                            if (nextCancel != cancelling) {
                                cancelling = nextCancel
                                holdingChangedState(true, cancelling)
                            }
                        }
                        if (!change.pressed) break
                    }

                    holdJob?.cancel()
                    if (startedRecording) {
                        val (bytes, ms) = recorder.stop()
                        holdingChangedState(false, false)
                        if (!cancelling && ms >= 600) {
                            sendVoiceState(bytes, ms)
                        }
                    } else if (System.currentTimeMillis() - downTime < 450) {
                        if (hapticsEnabled) view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                        togglePopoverState()
                    }
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        when (voiceMode) {
            VoiceMode.ALWAYS -> AnimatedWaveBars(count = 3, active = true, color = palette.onAccent)
            VoiceMode.HOLD -> MicIcon(color = if (isHolding) palette.onAccent else palette.textSpoken, muted = false)
            VoiceMode.OFF -> MicIcon(color = palette.textSecondary, muted = true)
        }
    }
}

@Composable
private fun CameraPhotoSheetOverlay(
    palette: WifePalette,
    onTakePhoto: () -> Unit,
    onPickGallery: () -> Unit,
    onClose: () -> Unit,
) {
    Box(modifier = Modifier.fillMaxSize()) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(Color.Black.copy(alpha = 0.44f))
                .clickable(onClick = onClose),
        )
        Column(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .height(420.dp)
                .clip(RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp))
                .background(palette.glassStrong)
                .border(0.9.dp, palette.rimGlass, RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp))
                .navigationBarsPadding(),
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(22.dp)
                    .clickable(onClick = onClose),
                contentAlignment = Alignment.Center,
            ) {
                Box(Modifier.width(36.dp).height(4.dp).clip(CircleShape).background(palette.textTertiary))
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp)
                    .padding(horizontal = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = stringResource(R.string.action_cancel),
                    color = palette.accent,
                    fontSize = 16.sp,
                    modifier = Modifier.clickable(onClick = onClose).padding(8.dp),
                )
                Spacer(Modifier.weight(1f))
                Text(
                    text = stringResource(R.string.camera_sheet_title),
                    color = palette.textPrimary,
                    fontSize = 17.sp,
                    fontWeight = FontWeight.SemiBold,
                )
                Spacer(Modifier.weight(1f))
                Spacer(Modifier.width(48.dp))
            }

            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 10.dp)
                    .clip(RoundedCornerShape(24.dp))
                    .background(
                        Brush.radialGradient(
                            colors = listOf(palette.accentPeach.copy(alpha = 0.24f), palette.seaBase.copy(alpha = 0.85f)),
                        ),
                    )
                    .border(1.dp, palette.rimSubtle, RoundedCornerShape(24.dp)),
                contentAlignment = Alignment.Center,
            ) {
                Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    CameraIcon(color = palette.textSecondary, size = 34.dp)
                    Text(
                        text = stringResource(R.string.camera_sheet_hint),
                        color = palette.textSecondary,
                        fontSize = 14.sp,
                    )
                }
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 22.dp, vertical = 16.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Box(
                    modifier = Modifier
                        .widthIn(min = 98.dp)
                        .height(48.dp)
                        .clip(CircleShape)
                        .background(palette.glass)
                        .border(1.dp, palette.rimGlass, CircleShape)
                        .clickable(onClick = onPickGallery)
                        .padding(horizontal = 16.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = stringResource(R.string.camera_pick_album),
                        color = palette.textPrimary,
                        fontSize = 15.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }

                Box(
                    modifier = Modifier
                        .size(66.dp)
                        .clip(CircleShape)
                        .border(3.dp, palette.accent, CircleShape)
                        .padding(5.dp)
                        .clip(CircleShape)
                        .background(palette.accentGradient)
                        .clickable(onClick = onTakePhoto),
                )

                Spacer(Modifier.width(98.dp))
            }
        }
    }
}

@Composable
private fun PairingScreen(
    screen: Screen,
    palette: WifePalette,
    onScan: () -> Unit,
) {
    Box(modifier = Modifier.fillMaxSize()) {
        FluidSeaBackdrop(
            isLight = palette.isLight,
            voiceMode = VoiceMode.HOLD,
            isHoldingVoice = false,
            isStreamingReply = false,
            burstToken = screen.seaBurstToken,
            burstAmount = screen.seaBurstAmount,
        )

        Column(
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .navigationBarsPadding()
                .padding(horizontal = 26.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center,
        ) {
            LivingCore(
                avatar = screen.avatar,
                isLight = palette.isLight,
                isSpeaking = false,
                onTap = { Wife.triggerSeaBurst(0.72f) },
            )
            Spacer(Modifier.height(24.dp))
            Text(
                text = stringResource(R.string.pairing_title),
                color = palette.textSpoken,
                fontSize = 22.sp,
                fontWeight = FontWeight.SemiBold,
                textAlign = TextAlign.Center,
            )
            Spacer(Modifier.height(10.dp))
            Text(
                text = stringResource(R.string.pairing_desc),
                color = palette.textSecondary,
                fontSize = 15.sp,
                lineHeight = 22.sp,
                textAlign = TextAlign.Center,
            )
            Spacer(Modifier.height(28.dp))
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(52.dp)
                    .clip(CircleShape)
                    .background(palette.accentGradient)
                    .clickable(onClick = onScan),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = stringResource(R.string.pairing_scan_button),
                    color = palette.onAccent,
                    fontSize = 16.sp,
                    fontWeight = FontWeight.SemiBold,
                )
            }
            if (screen.note.isNotEmpty()) {
                Spacer(Modifier.height(14.dp))
                Text(
                    text = screen.note,
                    color = palette.textSecondary,
                    fontSize = 13.sp,
                    textAlign = TextAlign.Center,
                )
            }
        }
    }
}

@Composable
private fun PhotoViewerOverlay(id: String, onClose: () -> Unit) {
    BackHandler(onBack = onClose)
    val image = remember(id) {
        Wife.chat.photo(id)?.let { BitmapFactory.decodeByteArray(it, 0, it.size) }?.asImageBitmap()
    }
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
            .clickable(onClick = onClose),
        contentAlignment = Alignment.Center,
    ) {
        if (image != null) {
            Image(
                bitmap = image,
                contentDescription = stringResource(R.string.cd_photo),
                contentScale = ContentScale.Fit,
                modifier = Modifier.fillMaxWidth(),
            )
        }
    }
}
