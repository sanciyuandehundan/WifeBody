import SwiftUI
import WifeLink

/// Pure-Typography 5-Group Thin-Terminal Settings Modal Sheet (1:1 v5 blueprint):
/// - ZERO colored icon squares next to settings rows
/// - Persistent `< Back` on every sub-page and restrained minimalist `X` close icon (NOT text "Done")
/// - Top read-only PC Sync Status Banner (her photo, name, and memories live on the PC)
/// - Strictly 5 Thin-Terminal Groups: PC Connection, Audio & Headphones, Quick Wake, Phone Sensor Sync, Terminal Appearance
struct SettingsView: View {
    @EnvironmentObject var wife: Wife
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ScrollView(showsIndicators: false) {
                VStack(alignment: .leading, spacing: 18) {
                    Text(L("settings.title"))
                        .font(.system(size: 34, weight: .bold))
                        .foregroundStyle(T.textPrimary)
                        .padding(.horizontal, 4)

                    pcSyncStatusBanner

                    settingsGroup {
                        NavigationLink {
                            PCConnectionSubView(closeAll: { dismiss() })
                        } label: {
                            typographyNavRow(
                                label: L("settings.group.desktop"),
                                value: wife.connectionModeLabel
                            )
                        }
                        .buttonStyle(.plain)

                        groupDivider

                        NavigationLink {
                            AudioHeadphonesSubView(closeAll: { dismiss() })
                        } label: {
                            typographyNavRow(
                                label: L("settings.group.audio"),
                                value: LF("settings.audio.summary_format", outputShortLabel(wife.outputDevice), voiceShortLabel(wife.voiceMode))
                            )
                        }
                        .buttonStyle(.plain)

                        groupDivider

                        NavigationLink {
                            QuickWakeSubView(closeAll: { dismiss() })
                        } label: {
                            typographyNavRow(
                                label: L("settings.group.shortcuts"),
                                value: quickActionLabel(wife.actionButtonAction)
                            )
                        }
                        .buttonStyle(.plain)
                    }

                    settingsGroup {
                        NavigationLink {
                            PhoneSensorSyncSubView(closeAll: { dismiss() })
                        } label: {
                            typographyNavRow(
                                label: L("settings.group.vitals"),
                                value: LF("settings.vitals.count_summary", wife.enabledSensorCount)
                            )
                        }
                        .buttonStyle(.plain)

                        groupDivider

                        NavigationLink {
                            TerminalAppearanceSubView(closeAll: { dismiss() })
                        } label: {
                            typographyNavRow(
                                label: L("settings.group.appearance"),
                                value: wife.appearance.title
                            )
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)
                .padding(.bottom, 40)
            }
            .background(T.sheet.ignoresSafeArea())
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    closeIconButton { dismiss() }
                }
            }
            .toolbarBackground(T.sheet, for: .navigationBar)
        }
        .preferredColorScheme(wife.appearance.scheme)
        .tint(T.accent)
    }

    private var pcSyncStatusBanner: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Text(wife.paired ? (wife.computer.isEmpty ? L("settings.banner.host_home") : wife.computer) : L("settings.banner.host_unpaired"))
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(T.textPrimary)
                Spacer()
                Text(wife.connectionModeLabel)
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(wife.paired && wife.connected ? T.statusOk : (wife.paired ? T.textSecondary : T.textDanger))
            }
            Text(L("settings.banner.pc_owner_note"))
                .font(.system(size: 13))
                .foregroundStyle(T.textSecondary)
                .lineSpacing(3)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 15)
        .background(T.group, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(T.rimSubtle, lineWidth: 0.6))
    }
}

// MARK: - Sub-Page 1: PC Connection

private struct PCConnectionSubView: View {
    @EnvironmentObject var wife: Wife
    @Environment(\.dismiss) private var pop
    let closeAll: () -> Void

    @State private var scanning = false
    @State private var confirmUnpair = false
    @State private var editingMail = false
    @State private var mailUser = ""
    @State private var mailPass = ""
    @State private var mailHost = ""
    @State private var mailPort = "993"

    private var inferredMail: (host: String, port: UInt16)? {
        MailConfig.inferHost(for: mailUser)
    }

    private var assembledMail: MailConfig? {
        let host = inferredMail?.host ?? mailHost
        let port = inferredMail.map { String($0.port) } ?? mailPort
        return MailConfig(fields: ["host": host, "port": port, "user": mailUser, "password": mailPass])
    }

    var body: some View {
        ScrollView(showsIndicators: false) {
            VStack(alignment: .leading, spacing: 18) {
                settingsGroup {
                    infoRow(label: L("settings.connection.status"), value: wife.connectionModeLabel, valueColor: wife.paired && wife.connected ? T.statusOk : T.textSecondary)
                    groupDivider
                    infoRow(label: L("settings.connection.paired_pc"), value: wife.paired ? (wife.computer.isEmpty ? L("settings.connection.pc_fallback") : wife.computer) : L("conn.unpaired"))
                    if let via = wife.connectionVia {
                        groupDivider
                        infoRow(label: L("settings.connection.via"), value: via)
                    }
                    if wife.connected, let rtt = wife.rttMs {
                        groupDivider
                        infoRow(label: L("settings.connection.latency"), value: LF("settings.connection.latency_ms", rtt))
                    }
                }

                settingsGroup {
                    switchRow(label: L("settings.connection.lan_direct"), isOn: $wife.lanDirectEnabled)
                    groupDivider
                    switchRow(label: L("settings.connection.away_reconnect"), isOn: $wife.stayConnected)
                    if wife.pcBtPanProtected != nil {
                        groupDivider
                        switchRow(
                            label: L("settings.hotspot.toggle"),
                            isOn: Binding(get: { wife.pcBtPanProtected == true }, set: wife.setPanProtection)
                        )
                    }
                }

                // Auto Address Recovery (encrypted email beacon synced from PC)
                sectionHeader(L("settings.mail.heading"))
                settingsGroup {
                    if let saved = wife.mailConfig, !editingMail {
                        infoRow(label: L("settings.mail.synced_label"), value: saved.user)
                        groupDivider
                        centerActionRow(label: wife.checkingMail ? L("settings.mail.checking") : L("settings.mail.check_now")) {
                            wife.checkMail()
                        }
                        .disabled(wife.checkingMail)
                        groupDivider
                        centerActionRow(label: L("settings.mail.edit")) {
                            mailUser = saved.user
                            mailPass = saved.password
                            mailHost = saved.host
                            mailPort = String(saved.port)
                            editingMail = true
                        }
                    } else {
                        VStack(spacing: 10) {
                            TextField(L("settings.mail.address_placeholder"), text: $mailUser)
                                .keyboardType(.emailAddress)
                                .textInputAutocapitalization(.never)
                                .autocorrectionDisabled()
                            SecureField(L("settings.mail.password_placeholder"), text: $mailPass)
                                .textInputAutocapitalization(.never)
                                .autocorrectionDisabled()
                            if inferredMail == nil && mailUser.contains("@") {
                                TextField(L("settings.mail.imap_host"), text: $mailHost)
                                    .textInputAutocapitalization(.never)
                                    .autocorrectionDisabled()
                                TextField(L("settings.mail.tls_port"), text: $mailPort)
                                    .keyboardType(.numberPad)
                            }
                            HStack {
                                Button(L("settings.mail.save")) {
                                    if let cfg = assembledMail {
                                        wife.saveMail(cfg)
                                        editingMail = false
                                    }
                                }
                                .disabled(assembledMail == nil)
                                .foregroundStyle(T.accent)
                                Spacer()
                                if wife.mailConfig != nil {
                                    Button(L("common.cancel")) { editingMail = false }
                                        .foregroundStyle(T.textSecondary)
                                }
                            }
                        }
                        .padding(.horizontal, 16)
                        .padding(.vertical, 12)
                    }
                }
                if !wife.addressNote.isEmpty {
                    sectionFooter(wife.addressNote)
                }

                settingsGroup {
                    centerActionRow(label: L("settings.connection.rescan_qr")) {
                        scanning = true
                    }
                    groupDivider
                    centerActionRow(label: L("pair.paste_button")) {
                        let text = (UIPasteboard.general.string ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                        if text.hasPrefix("wife://pair?") {
                            wife.pair(text)
                            closeAll()
                        } else if text.hasPrefix("wife://here?") {
                            wife.applyHereURI(text)
                        } else {
                            wife.note = L("pair.clipboard_missing")
                        }
                    }
                    groupDivider
                    centerActionRow(label: L("settings.connection.unpair"), destructive: true) {
                        confirmUnpair = true
                    }
                }
            }
            .padding(.horizontal, 16)
            .padding(.top, 12)
            .padding(.bottom, 40)
        }
        .background(T.sheet.ignoresSafeArea())
        .navigationTitle(L("settings.group.desktop"))
        .navigationBarTitleDisplayMode(.inline)
        .navigationBarBackButtonHidden(true)
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) { backButton { pop() } }
            ToolbarItem(placement: .navigationBarTrailing) { closeIconButton { closeAll() } }
        }
        .sheet(isPresented: $scanning) {
            ScanSheet(done: { scanning = false }, cancel: { scanning = false })
        }
        .confirmationDialog(L("settings.connection.unpair_confirm_title"), isPresented: $confirmUnpair, titleVisibility: .visible) {
            Button(L("settings.connection.unpair"), role: .destructive) {
                wife.unpair()
                closeAll()
            }
        }
    }
}

// MARK: - Sub-Page 2: Audio & Headphones

private struct AudioHeadphonesSubView: View {
    @EnvironmentObject var wife: Wife
    @ObservedObject private var relay = Wife.shared.computerAudio
    @Environment(\.dismiss) private var pop
    let closeAll: () -> Void

    var body: some View {
        ScrollView(showsIndicators: false) {
            VStack(alignment: .leading, spacing: 18) {
                sectionHeader(L("settings.audio.output_section"))
                settingsGroup {
                    choiceRow(label: L("settings.audio.output_headphones"), selected: wife.outputDevice == .headphones) {
                        wife.outputDevice = .headphones
                    }
                    groupDivider
                    choiceRow(label: L("settings.audio.output_earpiece"), selected: wife.outputDevice == .earpiece) {
                        wife.outputDevice = .earpiece
                    }
                    groupDivider
                    choiceRow(label: L("settings.audio.output_speaker"), selected: wife.outputDevice == .speaker) {
                        wife.outputDevice = .speaker
                    }
                }

                sectionHeader(L("settings.audio.listening_section"))
                settingsGroup {
                    switchRow(label: L("settings.audio.head_gestures"), isOn: $wife.headGesturesEnabled)
                    groupDivider
                    switchRow(label: L("settings.audio.spatial"), isOn: $wife.spatialAudioEnabled)
                    groupDivider
                    switchRow(label: L("settings.audio.haptics"), isOn: $wife.hapticsEnabled)
                    groupDivider
                    switchRow(label: L("settings.appearance.voice_replies"), isOn: $wife.voiceReplies)
                    if relay.relayAvailable || relay.enabled || wife.connected {
                        groupDivider
                        switchRow(
                            label: L("relay.toggle_usb"),
                            isOn: Binding(get: { relay.enabled }, set: wife.setComputerAudio)
                        )
                    }
                }

                sectionHeader(L("settings.audio.default_voice_section"))
                settingsGroup {
                    choiceRow(label: L("voice.mode.always"), selected: wife.voiceMode == .always) {
                        wife.setVoiceMode(.always, userInitiated: false)
                    }
                    groupDivider
                    choiceRow(label: L("voice.mode.hold"), selected: wife.voiceMode == .hold) {
                        wife.setVoiceMode(.hold, userInitiated: false)
                    }
                    groupDivider
                    choiceRow(label: L("voice.mode.off"), selected: wife.voiceMode == .off) {
                        wife.setVoiceMode(.off, userInitiated: false)
                    }
                }
            }
            .padding(.horizontal, 16)
            .padding(.top, 12)
            .padding(.bottom, 40)
        }
        .background(T.sheet.ignoresSafeArea())
        .navigationTitle(L("settings.group.audio"))
        .navigationBarTitleDisplayMode(.inline)
        .navigationBarBackButtonHidden(true)
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) { backButton { pop() } }
            ToolbarItem(placement: .navigationBarTrailing) { closeIconButton { closeAll() } }
        }
    }
}

// MARK: - Sub-Page 3: Quick Wake

private struct QuickWakeSubView: View {
    @EnvironmentObject var wife: Wife
    @Environment(\.dismiss) private var pop
    let closeAll: () -> Void

    var body: some View {
        ScrollView(showsIndicators: false) {
            VStack(alignment: .leading, spacing: 18) {
                sectionHeader(L("settings.shortcuts.action_button"))
                settingsGroup {
                    ForEach(Array(WifeQuickActionKind.actionButtonCases.enumerated()), id: \.element) { idx, kind in
                        if idx > 0 { groupDivider }
                        choiceRow(label: quickActionLabel(kind), selected: wife.actionButtonAction == kind) {
                            wife.actionButtonAction = kind
                            wife.playHaptic(.light)
                        }
                    }
                }

                sectionHeader(L("settings.shortcuts.lock_buttons"))
                settingsGroup {
                    Button {
                        cycleLockAction(isLeft: true)
                    } label: {
                        typographyNavRow(
                            label: L("settings.shortcuts.lock_left"),
                            value: quickActionLabel(wife.lockLeftAction)
                        )
                    }
                    .buttonStyle(.plain)

                    groupDivider

                    Button {
                        cycleLockAction(isLeft: false)
                    } label: {
                        typographyNavRow(
                            label: L("settings.shortcuts.lock_right"),
                            value: quickActionLabel(wife.lockRightAction)
                        )
                    }
                    .buttonStyle(.plain)
                }

                settingsGroup {
                    switchRow(label: L("settings.shortcuts.back_tap"), isOn: $wife.backTapEnabled)
                    groupDivider
                    switchRow(label: L("settings.shortcuts.dynamic_island"), isOn: $wife.dynamicIslandEnabled)
                    groupDivider
                    switchRow(label: L("settings.shortcuts.lock_live_activity"), isOn: $wife.lockLiveActivityEnabled)
                    groupDivider
                    switchRow(label: L("settings.shortcuts.standby"), isOn: $wife.standbyEnabled)
                }
            }
            .padding(.horizontal, 16)
            .padding(.top, 12)
            .padding(.bottom, 40)
        }
        .background(T.sheet.ignoresSafeArea())
        .navigationTitle(L("settings.group.shortcuts"))
        .navigationBarTitleDisplayMode(.inline)
        .navigationBarBackButtonHidden(true)
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) { backButton { pop() } }
            ToolbarItem(placement: .navigationBarTrailing) { closeIconButton { closeAll() } }
        }
    }

    private func cycleLockAction(isLeft: Bool) {
        let options = WifeQuickActionKind.lockButtonCases
        let current = isLeft ? wife.lockLeftAction : wife.lockRightAction
        let nextIdx = ((options.firstIndex(of: current) ?? 0) + 1) % options.count
        if isLeft {
            wife.lockLeftAction = options[nextIdx]
        } else {
            wife.lockRightAction = options[nextIdx]
        }
        wife.playHaptic(.light)
    }
}

// MARK: - Sub-Page 4: Phone Sensor Sync

private struct PhoneSensorSyncSubView: View {
    @EnvironmentObject var wife: Wife
    @Environment(\.dismiss) private var pop
    let closeAll: () -> Void

    var body: some View {
        ScrollView(showsIndicators: false) {
            VStack(alignment: .leading, spacing: 18) {
                settingsGroup {
                    sensorSwitchRow(label: L("settings.vitals.sleep"), gate: "health_sleep", isOn: $wife.healthSleepEnabled)
                    groupDivider
                    sensorSwitchRow(label: L("settings.vitals.heart_rate"), gate: "heart_rate", isOn: $wife.heartRateEnabled)
                    groupDivider
                    sensorSwitchRow(label: L("settings.vitals.steps"), gate: "motion_activity", isOn: $wife.motionActivityEnabled)
                    groupDivider
                    sensorSwitchRow(label: L("settings.vitals.battery_screen"), gate: "device_state", isOn: $wife.deviceStateEnabled)
                    groupDivider
                    sensorSwitchRow(label: L("settings.vitals.location"), gate: "location", isOn: $wife.locationEnabled)
                }

                if wife.locationEnabled && !wife.currentCitySummary.isEmpty {
                    sectionFooter(wife.currentCitySummary)
                }

                sectionFooter(L("settings.vitals.footer"))
            }
            .padding(.horizontal, 16)
            .padding(.top, 12)
            .padding(.bottom, 40)
        }
        .background(T.sheet.ignoresSafeArea())
        .navigationTitle(L("settings.group.vitals"))
        .navigationBarTitleDisplayMode(.inline)
        .navigationBarBackButtonHidden(true)
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) { backButton { pop() } }
            ToolbarItem(placement: .navigationBarTrailing) { closeIconButton { closeAll() } }
        }
    }

    private func sensorSwitchRow(label: String, gate: String, isOn: Binding<Bool>) -> some View {
        let hostAllowed = !wife.connected || wife.hostAllows(gate)
        return Toggle(isOn: isOn) {
            VStack(alignment: .leading, spacing: 2) {
                Text(label)
                    .font(.system(size: 17))
                    .foregroundStyle(T.textPrimary)
                if !hostAllowed {
                    Text(L("settings.host_disabled"))
                        .font(.system(size: 12))
                        .foregroundStyle(T.textSecondary)
                }
            }
        }
        .tint(T.accent)
        .padding(.horizontal, 16)
        .frame(minHeight: 52)
    }
}

// MARK: - Sub-Page 5: Terminal Appearance (Zero Manual Fluid Speed Switch!)

private struct TerminalAppearanceSubView: View {
    @EnvironmentObject var wife: Wife
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.dismiss) private var pop
    let closeAll: () -> Void

    var body: some View {
        ScrollView(showsIndicators: false) {
            VStack(alignment: .leading, spacing: 18) {
                sectionHeader(L("settings.appearance.theme_section"))
                settingsGroup {
                    ForEach(Array(AppearanceMode.allCases.enumerated()), id: \.element) { idx, mode in
                        if idx > 0 { groupDivider }
                        choiceRow(label: mode.title, selected: wife.appearance == mode) {
                            wife.appearance = mode
                        }
                    }
                }

                sectionHeader(L("settings.appearance.icon_section"))
                settingsGroup {
                    HStack(spacing: 12) {
                        iconChoice(.auto, label: L("settings.appearance.icon_auto"), isDark: colorScheme == .dark)
                        iconChoice(.dark, label: L("settings.appearance.icon_dark"), isDark: true)
                        iconChoice(.light, label: L("settings.appearance.icon_light"), isDark: false)
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 16)
                    .padding(.horizontal, 12)
                }
            }
            .padding(.horizontal, 16)
            .padding(.top, 12)
            .padding(.bottom, 40)
        }
        .background(T.sheet.ignoresSafeArea())
        .navigationTitle(L("settings.group.appearance"))
        .navigationBarTitleDisplayMode(.inline)
        .navigationBarBackButtonHidden(true)
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) { backButton { pop() } }
            ToolbarItem(placement: .navigationBarTrailing) { closeIconButton { closeAll() } }
        }
    }

    private func iconChoice(_ style: WifeIconStyle, label: String, isDark: Bool) -> some View {
        let selected = wife.iconStyle == style
        return Button {
            wife.iconStyle = style
            wife.playHaptic(.light)
        } label: {
            VStack(spacing: 8) {
                WifeIconPreview(isDark: isDark, size: 60)
                    .overlay(
                        RoundedRectangle(cornerRadius: 15, style: .continuous)
                            .strokeBorder(selected ? T.accent : .clear, lineWidth: 2)
                    )
                Text(label)
                    .font(.system(size: 13, weight: selected ? .semibold : .regular))
                    .foregroundStyle(selected ? T.accent : T.textSecondary)
            }
            .frame(maxWidth: .infinity, minHeight: 84)
        }
        .buttonStyle(.plain)
    }
}

// MARK: - Shared Pure-Typography Settings Primitives (Zero Icon Badges)

private func settingsGroup<Content: View>(@ViewBuilder content: () -> Content) -> some View {
    VStack(spacing: 0) {
        content()
    }
    .background(T.group, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(T.rimSubtle, lineWidth: 0.6))
}

private var groupDivider: some View {
    Rectangle()
        .fill(T.divider)
        .frame(height: 0.5)
        .padding(.leading, 16)
}

private func sectionHeader(_ text: String) -> some View {
    Text(text)
        .font(.system(size: 13, weight: .medium))
        .foregroundStyle(T.textSecondary)
        .padding(.horizontal, 16)
        .padding(.bottom, -10)
}

private func sectionFooter(_ text: String) -> some View {
    Text(text)
        .font(.system(size: 13))
        .foregroundStyle(T.textSecondary)
        .lineSpacing(3)
        .padding(.horizontal, 16)
        .padding(.top, -8)
}

private func typographyNavRow(label: String, value: String) -> some View {
    HStack(spacing: 12) {
        Text(label)
            .font(.system(size: 17))
            .foregroundStyle(T.textPrimary)
        Spacer()
        if !value.isEmpty {
            Text(value)
                .font(.system(size: 15))
                .foregroundStyle(T.textSecondary)
                .lineLimit(1)
        }
        Image(systemName: "chevron.right")
            .font(.system(size: 13, weight: .semibold))
            .foregroundStyle(T.textTertiary)
    }
    .padding(.horizontal, 16)
    .frame(minHeight: 52)
    .contentShape(Rectangle())
}

private func infoRow(label: String, value: String, valueColor: Color = T.textSecondary) -> some View {
    HStack(spacing: 12) {
        Text(label)
            .font(.system(size: 17))
            .foregroundStyle(T.textPrimary)
        Spacer()
        Text(value)
            .font(.system(size: 15))
            .foregroundStyle(valueColor)
            .lineLimit(1)
    }
    .padding(.horizontal, 16)
    .frame(minHeight: 52)
}

private func switchRow(label: String, isOn: Binding<Bool>) -> some View {
    Toggle(isOn: isOn) {
        Text(label)
            .font(.system(size: 17))
            .foregroundStyle(T.textPrimary)
    }
    .tint(T.accent)
    .padding(.horizontal, 16)
    .frame(minHeight: 52)
}

private func choiceRow(label: String, selected: Bool, action: @escaping () -> Void) -> some View {
    Button(action: action) {
        HStack {
            Text(label)
                .font(.system(size: 17))
                .foregroundStyle(T.textPrimary)
            Spacer()
            if selected {
                Image(systemName: "checkmark")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(T.accent)
            }
        }
        .padding(.horizontal, 16)
        .frame(minHeight: 52)
        .contentShape(Rectangle())
    }
    .buttonStyle(.plain)
}

private func centerActionRow(label: String, destructive: Bool = false, action: @escaping () -> Void) -> some View {
    Button(action: action) {
        Text(label)
            .font(.system(size: 17, weight: destructive ? .regular : .medium))
            .foregroundStyle(destructive ? T.textDanger : T.accent)
            .frame(maxWidth: .infinity, minHeight: 52)
            .contentShape(Rectangle())
    }
    .buttonStyle(.plain)
}

private func backButton(action: @escaping () -> Void) -> some View {
    Button(action: action) {
        HStack(spacing: 4) {
            Image(systemName: "chevron.left")
                .font(.system(size: 15, weight: .semibold))
            Text(L("common.back"))
                .font(.system(size: 17))
        }
        .foregroundStyle(T.accent)
        .frame(minWidth: 44, minHeight: 44, alignment: .leading)
    }
    .buttonStyle(.plain)
}

private func closeIconButton(action: @escaping () -> Void) -> some View {
    Button(action: action) {
        Image(systemName: "xmark")
            .font(.system(size: 16, weight: .medium))
            .foregroundStyle(T.textSecondary)
            .frame(width: 44, height: 44)
            .contentShape(Circle())
    }
    .buttonStyle(.plain)
    .accessibilityLabel(L("settings.close"))
}

private func outputShortLabel(_ device: WifeOutputDevice) -> String {
    switch device {
    case .headphones: return L("settings.audio.short_headphones")
    case .earpiece: return L("settings.audio.short_earpiece")
    case .speaker: return L("settings.audio.short_speaker")
    }
}

private func voiceShortLabel(_ mode: WifeVoiceMode) -> String {
    switch mode {
    case .always: return L("voice.mode.always")
    case .hold: return L("voice.mode.hold")
    case .off: return L("voice.mode.off")
    }
}

private func quickActionLabel(_ kind: WifeQuickActionKind) -> String {
    switch kind {
    case .wake: return L("shortcut.action.wake")
    case .hold: return L("shortcut.action.hold")
    case .type: return L("shortcut.action.type")
    case .photo: return L("shortcut.action.photo")
    case .mute: return L("shortcut.action.mute")
    }
}
