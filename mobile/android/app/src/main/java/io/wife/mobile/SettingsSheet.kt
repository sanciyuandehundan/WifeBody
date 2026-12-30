package io.wife.mobile

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.delay

/**
 * Pure-Typography 5-Group Thin-Terminal M3 Settings Sheet (1:1 v5 blueprint):
 * - ZERO colored icon squares next to settings rows
 * - Persistent back navigation on every sub-page + restrained minimalist X close icon (NOT text "Done")
 * - Top read-only PC Sync Status Banner (her photo, name, and memories live on the PC)
 * - Strictly 5 Thin-Terminal Groups: PC Connection, Audio & Headphones, Quick Wake, Phone Sensor Sync, Terminal Appearance
 */
@Composable
fun SettingsSheetOverlay(
    screen: Screen,
    palette: WifePalette,
    onScanQr: () -> Unit,
    onOpenBatterySettings: () -> Unit,
    isBatteryUnrestricted: () -> Boolean,
    onOpenAutostart: () -> Unit,
    onOpenOverlayPermission: () -> Unit,
    onClose: () -> Unit,
) {
    var activeSub by remember { mutableStateOf("") }
    var confirmUnpair by remember { mutableStateOf(false) }

    Box(modifier = Modifier.fillMaxSize()) {
        // Dim scrim backdrop
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(Color.Black.copy(alpha = 0.46f))
                .clickable(onClick = onClose),
        )

        // M3 Bottom Sheet Container
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(top = 56.dp)
                .clip(RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp))
                .background(palette.sheet)
                .border(0.8.dp, palette.rimSubtle, RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp))
                .navigationBarsPadding(),
        ) {
            // Drag Handle
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(26.dp)
                    .clickable(onClick = onClose),
                contentAlignment = Alignment.Center,
            ) {
                Box(
                    modifier = Modifier
                        .width(34.dp)
                        .height(4.dp)
                        .clip(CircleShape)
                        .background(palette.textTertiary),
                )
            }

            // Sheet Top Bar (Back Arrow on Sub-Pages, Minimalist X Close Icon on Right)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(56.dp)
                    .padding(horizontal = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                if (activeSub.isNotEmpty()) {
                    Box(
                        modifier = Modifier
                            .size(48.dp)
                            .clip(CircleShape)
                            .clickable { activeSub = "" },
                        contentAlignment = Alignment.Center,
                    ) {
                        BackArrowIcon(color = palette.textPrimary)
                    }
                } else {
                    Spacer(Modifier.width(8.dp))
                }

                Text(
                    text = when (activeSub) {
                        "desktop" -> stringResource(R.string.settings_group_desktop)
                        "audio" -> stringResource(R.string.settings_group_audio)
                        "shortcuts" -> stringResource(R.string.settings_group_shortcuts)
                        "vitals" -> stringResource(R.string.settings_group_vitals)
                        "appearance" -> stringResource(R.string.settings_group_appearance)
                        else -> stringResource(R.string.settings_title)
                    },
                    color = palette.textPrimary,
                    fontSize = 20.sp,
                    fontWeight = FontWeight.Medium,
                    modifier = Modifier
                        .weight(1f)
                        .padding(start = 4.dp),
                )

                Box(
                    modifier = Modifier
                        .size(48.dp)
                        .clip(CircleShape)
                        .clickable(onClick = onClose),
                    contentAlignment = Alignment.Center,
                ) {
                    CloseXIcon(color = palette.textSecondary)
                }
            }

            Column(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 16.dp, vertical = 4.dp),
            ) {
                when (activeSub) {
                    "" -> SettingsRootBody(
                        screen = screen,
                        palette = palette,
                        onPush = { activeSub = it },
                    )
                    "desktop" -> DesktopSubBody(
                        screen = screen,
                        palette = palette,
                        onScanQr = onScanQr,
                        onOpenBatterySettings = onOpenBatterySettings,
                        isBatteryUnrestricted = isBatteryUnrestricted,
                        onOpenAutostart = onOpenAutostart,
                        onRequestUnpair = { confirmUnpair = true },
                    )
                    "audio" -> AudioSubBody(screen = screen, palette = palette)
                    "shortcuts" -> ShortcutsSubBody(
                        screen = screen,
                        palette = palette,
                        onOpenOverlayPermission = onOpenOverlayPermission,
                    )
                    "vitals" -> VitalsSubBody(screen = screen, palette = palette)
                    "appearance" -> AppearanceSubBody(screen = screen, palette = palette)
                }
                Spacer(Modifier.height(36.dp))
            }
        }
    }

    if (confirmUnpair) {
        AlertDialog(
            onDismissRequest = { confirmUnpair = false },
            containerColor = palette.surface,
            title = { Text(stringResource(R.string.settings_unpair_confirm_title), color = palette.textPrimary) },
            confirmButton = {
                TextButton(onClick = {
                    confirmUnpair = false
                    Wife.unpair()
                    onClose()
                }) {
                    Text(stringResource(R.string.settings_connection_unpair), color = palette.textDanger)
                }
            },
            dismissButton = {
                TextButton(onClick = { confirmUnpair = false }) {
                    Text(stringResource(R.string.action_cancel), color = palette.textSecondary)
                }
            },
        )
    }
}

@Composable
private fun SettingsRootBody(
    screen: Screen,
    palette: WifePalette,
    onPush: (String) -> Unit,
) {
    val connText = connectionModeLabel(screen)

    // Calm Read-Only PC Host Status Banner (Pure Typography)
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(20.dp))
            .background(palette.surface)
            .border(0.6.dp, palette.rimSubtle, RoundedCornerShape(20.dp))
            .padding(horizontal = 16.dp, vertical = 15.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(
                text = if (screen.paired) {
                    screen.computer.ifEmpty { stringResource(R.string.settings_banner_host_home) }
                } else {
                    stringResource(R.string.settings_banner_host_unpaired)
                },
                color = palette.textPrimary,
                fontSize = 16.sp,
                fontWeight = FontWeight.SemiBold,
            )
            Text(
                text = connText,
                color = if (screen.paired && screen.connected) palette.statusOk else if (screen.paired) palette.textSecondary else palette.textDanger,
                fontSize = 14.sp,
                fontWeight = FontWeight.Medium,
            )
        }
        Text(
            text = stringResource(R.string.settings_banner_pc_owner_note),
            color = palette.textSecondary,
            fontSize = 13.sp,
            lineHeight = 19.sp,
        )
    }

    Spacer(Modifier.height(16.dp))

    // Pure-Typography 5 Thin-Terminal Groups
    M3CardGroup(palette) {
        M3NavRow(
            label = stringResource(R.string.settings_group_desktop),
            value = connText,
            palette = palette,
            onClick = { onPush("desktop") },
        )
        M3Divider(palette)
        M3NavRow(
            label = stringResource(R.string.settings_group_audio),
            value = stringResource(
                R.string.settings_audio_summary_format,
                outputShortLabel(screen.outputDevice),
                voiceShortLabel(screen.voiceMode),
            ),
            palette = palette,
            onClick = { onPush("audio") },
        )
        M3Divider(palette)
        M3NavRow(
            label = stringResource(R.string.settings_group_shortcuts),
            value = "",
            palette = palette,
            onClick = { onPush("shortcuts") },
        )
    }

    Spacer(Modifier.height(16.dp))

    M3CardGroup(palette) {
        M3NavRow(
            label = stringResource(R.string.settings_group_vitals),
            value = stringResource(R.string.settings_vitals_count_summary, screen.enabledSensorCount),
            palette = palette,
            onClick = { onPush("vitals") },
        )
        M3Divider(palette)
        M3NavRow(
            label = stringResource(R.string.settings_group_appearance),
            value = themeModeLabel(screen.themeMode),
            palette = palette,
            onClick = { onPush("appearance") },
        )
    }
}

@Composable
private fun DesktopSubBody(
    screen: Screen,
    palette: WifePalette,
    onScanQr: () -> Unit,
    onOpenBatterySettings: () -> Unit,
    isBatteryUnrestricted: () -> Boolean,
    onOpenAutostart: () -> Unit,
    onRequestUnpair: () -> Unit,
) {
    var batteryOk by remember { mutableStateOf(isBatteryUnrestricted()) }
    LaunchedEffect(Unit) {
        while (true) {
            batteryOk = isBatteryUnrestricted()
            delay(1500)
        }
    }

    M3CardGroup(palette) {
        M3InfoRow(
            label = stringResource(R.string.settings_connection_status),
            value = connectionModeLabel(screen),
            valueColor = if (screen.paired && screen.connected) palette.statusOk else palette.textSecondary,
            palette = palette,
        )
        M3Divider(palette)
        M3InfoRow(
            label = stringResource(R.string.settings_paired_pc),
            value = if (screen.paired) screen.computer.ifEmpty { stringResource(R.string.settings_pc_default) } else stringResource(R.string.conn_unpaired),
            palette = palette,
        )
    }

    Spacer(Modifier.height(16.dp))

    M3CardGroup(palette) {
        M3SwitchRow(
            label = stringResource(R.string.settings_connection_lan_direct),
            checked = screen.lanDirectEnabled,
            palette = palette,
            onCheckedChange = Wife::setLanDirectEnabled,
        )
        M3Divider(palette)
        M3SwitchRow(
            label = stringResource(R.string.settings_connection_away_reconnect),
            checked = screen.awayReconnectEnabled,
            palette = palette,
            onCheckedChange = Wife::setAwayReconnectEnabled,
        )
        if (screen.panProtected != null) {
            M3Divider(palette)
            M3SwitchRow(
                label = stringResource(R.string.settings_pan_protect),
                checked = screen.panProtected,
                palette = palette,
                onCheckedChange = Wife::setPanProtection,
            )
        }
    }

    Spacer(Modifier.height(16.dp))

    M3CardGroup(palette) {
        if (!batteryOk) {
            M3NavRow(
                label = stringResource(R.string.settings_bg_allow),
                value = "",
                palette = palette,
                onClick = onOpenBatterySettings,
            )
            M3Divider(palette)
        }
        M3NavRow(
            label = stringResource(R.string.settings_bg_autostart),
            value = "",
            palette = palette,
            onClick = onOpenAutostart,
        )
    }

    Spacer(Modifier.height(16.dp))

    M3CardGroup(palette) {
        M3NavRow(
            label = stringResource(R.string.settings_connection_rescan_qr),
            value = if (screen.paired) stringResource(R.string.status_connected) else "",
            palette = palette,
            onClick = onScanQr,
        )
        M3Divider(palette)
        M3ActionRow(
            label = stringResource(R.string.settings_connection_unpair),
            color = palette.textDanger,
            onClick = onRequestUnpair,
        )
    }
}

@Composable
private fun AudioSubBody(screen: Screen, palette: WifePalette) {
    M3SectionLabel(stringResource(R.string.settings_audio_output_section), palette)
    M3CardGroup(palette) {
        M3ChoiceRow(
            label = stringResource(R.string.settings_audio_output_headphones),
            selected = screen.outputDevice == OutputDevice.HEADPHONES,
            palette = palette,
            onClick = { Wife.setOutputDevice(OutputDevice.HEADPHONES) },
        )
        M3Divider(palette)
        M3ChoiceRow(
            label = stringResource(R.string.settings_audio_output_earpiece),
            selected = screen.outputDevice == OutputDevice.EARPIECE,
            palette = palette,
            onClick = { Wife.setOutputDevice(OutputDevice.EARPIECE) },
        )
        M3Divider(palette)
        M3ChoiceRow(
            label = stringResource(R.string.settings_audio_output_speaker),
            selected = screen.outputDevice == OutputDevice.SPEAKER,
            palette = palette,
            onClick = { Wife.setOutputDevice(OutputDevice.SPEAKER) },
        )
    }

    Spacer(Modifier.height(16.dp))
    M3SectionLabel(stringResource(R.string.settings_audio_listening_section), palette)
    M3CardGroup(palette) {
        M3SwitchRow(
            label = stringResource(R.string.settings_audio_spatial),
            checked = screen.spatialAudioEnabled,
            palette = palette,
            onCheckedChange = Wife::setSpatialAudioEnabled,
        )
        M3Divider(palette)
        M3SwitchRow(
            label = stringResource(R.string.settings_audio_haptics),
            checked = screen.hapticsEnabled,
            palette = palette,
            onCheckedChange = Wife::setHapticsEnabled,
        )
        M3Divider(palette)
        M3SwitchRow(
            label = stringResource(R.string.settings_voice_replies),
            checked = screen.voiceReplies,
            palette = palette,
            onCheckedChange = Wife::voiceReplies,
        )
    }

    Spacer(Modifier.height(16.dp))
    M3SectionLabel(stringResource(R.string.settings_audio_default_voice_section), palette)
    M3CardGroup(palette) {
        M3ChoiceRow(
            label = stringResource(R.string.voice_mode_always),
            selected = screen.voiceMode == VoiceMode.ALWAYS,
            palette = palette,
            onClick = { Wife.setVoiceMode(VoiceMode.ALWAYS) },
        )
        M3Divider(palette)
        M3ChoiceRow(
            label = stringResource(R.string.voice_mode_hold),
            selected = screen.voiceMode == VoiceMode.HOLD,
            palette = palette,
            onClick = { Wife.setVoiceMode(VoiceMode.HOLD) },
        )
        M3Divider(palette)
        M3ChoiceRow(
            label = stringResource(R.string.voice_mode_off),
            selected = screen.voiceMode == VoiceMode.OFF,
            palette = palette,
            onClick = { Wife.setVoiceMode(VoiceMode.OFF) },
        )
    }
}

@Composable
private fun ShortcutsSubBody(
    screen: Screen,
    palette: WifePalette,
    onOpenOverlayPermission: () -> Unit,
) {
    M3CardGroup(palette) {
        M3SwitchRow(
            label = stringResource(R.string.settings_shortcuts_bubble),
            checked = screen.overlayBubbleEnabled,
            palette = palette,
            onCheckedChange = { enabled ->
                Wife.setOverlayBubbleEnabled(enabled)
                if (enabled) onOpenOverlayPermission()
            },
        )
        M3Divider(palette)
        M3SwitchRow(
            label = stringResource(R.string.settings_shortcuts_qs_tile),
            checked = screen.qsTileEnabled,
            palette = palette,
            onCheckedChange = Wife::setQsTileEnabled,
        )
        M3Divider(palette)
        M3SwitchRow(
            label = stringResource(R.string.settings_shortcuts_lock_notif),
            checked = screen.lockLiveNotificationEnabled,
            palette = palette,
            onCheckedChange = Wife::setLockLiveNotificationEnabled,
        )
    }
}

@Composable
private fun VitalsSubBody(screen: Screen, palette: WifePalette) {
    val hostAllows = { gate: String -> !screen.connected || screen.hostAllows(gate) }
    M3CardGroup(palette) {
        M3SwitchRow(
            label = stringResource(R.string.settings_vitals_sleep),
            checked = screen.sleepSenseEnabled,
            palette = palette,
            enabled = hostAllows("health_sleep"),
            onCheckedChange = { Wife.setSensorPreference("sleep", it) },
        )
        M3Divider(palette)
        M3SwitchRow(
            label = stringResource(R.string.settings_vitals_heart_rate),
            checked = screen.heartRateSenseEnabled,
            palette = palette,
            enabled = hostAllows("heart_rate"),
            onCheckedChange = { Wife.setSensorPreference("heart_rate", it) },
        )
        M3Divider(palette)
        M3SwitchRow(
            label = stringResource(R.string.settings_vitals_steps),
            checked = screen.stepsSenseEnabled,
            palette = palette,
            enabled = hostAllows("motion_activity"),
            onCheckedChange = { Wife.setSensorPreference("steps", it) },
        )
        M3Divider(palette)
        M3SwitchRow(
            label = stringResource(R.string.settings_vitals_battery_screen),
            checked = screen.batteryScreenSenseEnabled,
            palette = palette,
            enabled = hostAllows("device_state"),
            onCheckedChange = { Wife.setSensorPreference("battery_screen", it) },
        )
        M3Divider(palette)
        M3SwitchRow(
            label = stringResource(R.string.settings_vitals_location),
            checked = screen.locationSenseEnabled,
            palette = palette,
            enabled = hostAllows("location"),
            onCheckedChange = { Wife.setSensorPreference("location", it) },
        )
    }
    Spacer(Modifier.height(10.dp))
    Text(
        text = stringResource(R.string.settings_vitals_footer),
        color = palette.textSecondary,
        fontSize = 13.sp,
        lineHeight = 19.sp,
        modifier = Modifier.padding(horizontal = 12.dp),
    )
}

@Composable
private fun AppearanceSubBody(screen: Screen, palette: WifePalette) {
    M3SectionLabel(stringResource(R.string.settings_appearance_theme_section), palette)
    M3CardGroup(palette) {
        M3ChoiceRow(
            label = stringResource(R.string.appearance_system),
            selected = screen.themeMode == ThemeMode.SYSTEM,
            palette = palette,
            onClick = { Wife.setThemeMode(ThemeMode.SYSTEM) },
        )
        M3Divider(palette)
        M3ChoiceRow(
            label = stringResource(R.string.appearance_light),
            selected = screen.themeMode == ThemeMode.LIGHT,
            palette = palette,
            onClick = { Wife.setThemeMode(ThemeMode.LIGHT) },
        )
        M3Divider(palette)
        M3ChoiceRow(
            label = stringResource(R.string.appearance_dark),
            selected = screen.themeMode == ThemeMode.DARK,
            palette = palette,
            onClick = { Wife.setThemeMode(ThemeMode.DARK) },
        )
    }

    Spacer(Modifier.height(16.dp))
    M3SectionLabel(stringResource(R.string.settings_appearance_icon_section), palette)
    M3CardGroup(palette) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 16.dp),
            horizontalArrangement = Arrangement.SpaceEvenly,
        ) {
            IconOptionTile(
                label = stringResource(R.string.settings_appearance_icon_auto),
                isDark = !palette.isLight,
                selected = screen.iconStyle == IconStyle.AUTO,
                palette = palette,
                onClick = { Wife.setIconStyle(IconStyle.AUTO) },
            )
            IconOptionTile(
                label = stringResource(R.string.settings_appearance_icon_dark),
                isDark = true,
                selected = screen.iconStyle == IconStyle.DARK,
                palette = palette,
                onClick = { Wife.setIconStyle(IconStyle.DARK) },
            )
            IconOptionTile(
                label = stringResource(R.string.settings_appearance_icon_light),
                isDark = false,
                selected = screen.iconStyle == IconStyle.LIGHT,
                palette = palette,
                onClick = { Wife.setIconStyle(IconStyle.LIGHT) },
            )
        }
    }
}

@Composable
private fun IconOptionTile(
    label: String,
    isDark: Boolean,
    selected: Boolean,
    palette: WifePalette,
    onClick: () -> Unit,
) {
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = Modifier
            .clip(RoundedCornerShape(16.dp))
            .clickable(onClick = onClick)
            .padding(8.dp),
    ) {
        Box(
            modifier = Modifier
                .size(64.dp)
                .clip(RoundedCornerShape(16.dp))
                .border(
                    width = 2.dp,
                    color = if (selected) palette.accent else Color.Transparent,
                    shape = RoundedCornerShape(16.dp),
                )
                .padding(2.dp),
            contentAlignment = Alignment.Center,
        ) {
            WifeIconPreviewCanvas(isDark = isDark, size = 60.dp)
        }
        Spacer(Modifier.height(6.dp))
        Text(
            text = label,
            color = if (selected) palette.accent else palette.textSecondary,
            fontSize = 13.sp,
            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
        )
    }
}

// -- Pure-Typography M3 Settings Primitives --

@Composable
private fun M3SectionLabel(text: String, palette: WifePalette) {
    Text(
        text = text,
        color = palette.textSecondary,
        fontSize = 13.sp,
        fontWeight = FontWeight.Medium,
        modifier = Modifier.padding(start = 12.dp, bottom = 8.dp),
    )
}

@Composable
private fun M3CardGroup(palette: WifePalette, content: @Composable () -> Unit) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(20.dp))
            .background(palette.surface),
    ) {
        content()
    }
}

@Composable
private fun M3Divider(palette: WifePalette) {
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(0.8.dp)
            .background(palette.divider),
    )
}

@Composable
private fun M3NavRow(
    label: String,
    value: String,
    palette: WifePalette,
    onClick: () -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 56.dp)
            .clickable(onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(text = label, color = palette.textPrimary, fontSize = 16.sp, modifier = Modifier.weight(1f))
        if (value.isNotEmpty()) {
            Text(text = value, color = palette.textSecondary, fontSize = 14.sp)
            Spacer(Modifier.width(8.dp))
        }
        ChevronRightIcon(color = palette.textTertiary)
    }
}

@Composable
private fun M3InfoRow(
    label: String,
    value: String,
    palette: WifePalette,
    valueColor: Color = palette.textSecondary,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 56.dp)
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(text = label, color = palette.textPrimary, fontSize = 16.sp, modifier = Modifier.weight(1f))
        Text(text = value, color = valueColor, fontSize = 14.sp)
    }
}

@Composable
private fun M3SwitchRow(
    label: String,
    checked: Boolean,
    palette: WifePalette,
    enabled: Boolean = true,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 56.dp)
            .padding(horizontal = 16.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            text = label,
            color = if (enabled) palette.textPrimary else palette.textTertiary,
            fontSize = 16.sp,
            modifier = Modifier.weight(1f),
        )
        Switch(
            checked = checked && enabled,
            onCheckedChange = onCheckedChange,
            enabled = enabled,
            colors = SwitchDefaults.colors(
                checkedThumbColor = palette.onAccent,
                checkedTrackColor = palette.accent,
                uncheckedThumbColor = palette.textSecondary,
                uncheckedTrackColor = palette.surfaceHigh,
                uncheckedBorderColor = palette.outline,
                disabledCheckedThumbColor = palette.textTertiary,
                disabledCheckedTrackColor = palette.surfaceHigh,
                disabledUncheckedThumbColor = palette.textTertiary,
                disabledUncheckedTrackColor = palette.surfaceHigh,
                disabledUncheckedBorderColor = palette.divider,
            ),
        )
    }
}

@Composable
private fun M3ChoiceRow(
    label: String,
    selected: Boolean,
    palette: WifePalette,
    onClick: () -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 56.dp)
            .clickable(onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(text = label, color = palette.textPrimary, fontSize = 16.sp, modifier = Modifier.weight(1f))
        if (selected) {
            CheckIcon(color = palette.accent)
        }
    }
}

@Composable
private fun M3ActionRow(label: String, color: Color, onClick: () -> Unit) {
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 56.dp)
            .clickable(onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 12.dp),
        contentAlignment = Alignment.CenterStart,
    ) {
        Text(text = label, color = color, fontSize = 16.sp)
    }
}

@Composable
private fun connectionModeLabel(screen: Screen): String = when {
    !screen.paired -> stringResource(R.string.conn_unpaired)
    screen.connected && screen.lanDirectEnabled && !screen.away -> stringResource(R.string.conn_lan_direct)
    screen.connected -> stringResource(R.string.conn_away_reconnect)
    screen.connecting -> stringResource(R.string.status_connecting)
    screen.awayReconnectEnabled -> stringResource(R.string.conn_away_reconnect)
    else -> stringResource(R.string.conn_manual)
}

@Composable
private fun outputShortLabel(device: OutputDevice): String = when (device) {
    OutputDevice.HEADPHONES -> stringResource(R.string.settings_audio_short_headphones)
    OutputDevice.EARPIECE -> stringResource(R.string.settings_audio_short_earpiece)
    OutputDevice.SPEAKER -> stringResource(R.string.settings_audio_short_speaker)
}

@Composable
private fun voiceShortLabel(mode: VoiceMode): String = when (mode) {
    VoiceMode.ALWAYS -> stringResource(R.string.voice_mode_always)
    VoiceMode.HOLD -> stringResource(R.string.voice_mode_hold)
    VoiceMode.OFF -> stringResource(R.string.voice_mode_off)
}

@Composable
private fun themeModeLabel(mode: ThemeMode): String = when (mode) {
    ThemeMode.SYSTEM -> stringResource(R.string.appearance_system)
    ThemeMode.LIGHT -> stringResource(R.string.appearance_light)
    ThemeMode.DARK -> stringResource(R.string.appearance_dark)
}
