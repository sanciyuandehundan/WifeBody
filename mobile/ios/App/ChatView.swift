import AVFoundation
import PhotosUI
import SwiftUI

/// Primary companion canvas (1:1 v5 blueprint):
/// - Full-screen restrained dusk-rose living fluid backdrop (state-coupled)
/// - Elevated borderless living core (PC-synced read-only feathered photo or pure luminous bloom)
/// - Silky optical Focus-Wheel scrollable chat history with continuous scale/blur/opacity falloff
/// - Icon-only 3-button Liquid-Glass floating dock + 3-state Voice popover
/// - Hidden-by-default Liquid-Glass typing bar (dismiss chevron icon) & translucent Camera/Photo sheet
struct ChatView: View {
    @EnvironmentObject var wife: Wife
    @ObservedObject var player = Wife.shared.player
    @StateObject var recorder = Recorder()

    @State private var typed = ""
    @State private var draftOwner: String?
    @State private var typingOpen = false
    @FocusState private var typingFocused: Bool

    @State private var voicePopoverOpen = false
    @State private var isHoldingVoice = false
    @State private var holdCancelling = false
    @State private var holdTimer: DispatchWorkItem?
    @State private var holdPointerDownAt: Date?
    @State private var holdStartedFor: String?

    @State private var cameraSheetOpen = false
    @State private var systemCameraOpen = false
    @State private var galleryOpen = false
    @State private var photoOwner: String?
    @State private var picked: PhotosPickerItem?
    @State private var pendingPreviewImage: UIImage?

    @State private var settingsOpen = false
    @State private var looking: Item?
    @State private var showJumpLatest = false
    @State private var scrollToLatestTrigger = 0

    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency

    private var isSpeakingVisual: Bool {
        wife.isStreamingReply || isHoldingVoice || recorder.recording
    }

    var body: some View {
        ZStack {
            FluidSeaBackdrop(
                voiceMode: wife.voiceMode,
                isHoldingVoice: isHoldingVoice || recorder.recording,
                isStreamingReply: wife.isStreamingReply,
                burstToken: wife.seaBurstToken,
                burstAmount: wife.seaBurstAmount
            )

            VStack(spacing: 0) {
                topBar
                LivingCoreView(avatar: wife.avatar, isSpeaking: isSpeakingVisual) {
                    voicePopoverOpen = false
                    wife.triggerSeaBurst(0.76)
                    wife.playHaptic(.soft)
                }
                .frame(height: 126)

                focusWheelSection
            }
            .contentShape(Rectangle())
            .onTapGesture {
                if voicePopoverOpen {
                    withAnimation(.easeOut(duration: 0.2)) { voicePopoverOpen = false }
                }
            }

            // Bottom floating chrome: Back-to-latest pill, Hold-voice whisper banner, 3-Button Dock, Typing Sheet
            VStack(spacing: 10) {
                Spacer()

                if isHoldingVoice || recorder.recording {
                    holdVoiceBanner
                        .transition(.scale(scale: 0.94).combined(with: .opacity))
                } else if showJumpLatest && !typingOpen {
                    jumpLatestPill
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                }

                if typingOpen {
                    typingSheetBar
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                } else {
                    floatingDockAnchor
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                }
            }
            .padding(.bottom, typingOpen ? 10 : 18)
            .animation(reduceMotion ? nil : .spring(response: 0.34, dampingFraction: 0.84), value: typingOpen)
            .animation(reduceMotion ? nil : .easeOut(duration: 0.22), value: showJumpLatest)
            .animation(reduceMotion ? nil : .easeOut(duration: 0.2), value: isHoldingVoice)
        }
        .sheet(isPresented: $settingsOpen) {
            SettingsView()
                .environmentObject(wife)
                .presentationDragIndicator(.visible)
        }
        .sheet(isPresented: $cameraSheetOpen) {
            cameraPhotoSheet
                .presentationDetents([.medium, .large])
                .presentationDragIndicator(.visible)
        }
        .fullScreenCover(isPresented: $systemCameraOpen) {
            Camera { image in
                pendingPreviewImage = image
                cameraSheetOpen = true
            }
            .ignoresSafeArea()
        }
        .fullScreenCover(item: $looking) { item in
            PhotoView(image: wife.chat.picture(item.id))
        }
        .photosPicker(isPresented: $galleryOpen, selection: $picked, matching: .images)
        .onChange(of: recorder.recording) { wife.recordingBedtime($0) }
        .onChange(of: wife.chat.key) { _ in
            typed = ""
            draftOwner = nil
            photoOwner = nil
            picked = nil
            pendingPreviewImage = nil
            galleryOpen = false
            cameraSheetOpen = false
            systemCameraOpen = false
            looking = nil
            if recorder.recording { _ = recorder.stop() }
        }
        .onChange(of: picked) { item in
            guard let item else { return }
            Task {
                if let data = try? await item.loadTransferable(type: Data.self),
                   let image = UIImage(data: data) {
                    await MainActor.run {
                        pendingPreviewImage = image
                        cameraSheetOpen = true
                    }
                }
                await MainActor.run {
                    if picked == item { picked = nil }
                }
            }
        }
        .onChange(of: wife.pendingQuickAction) { action in
            guard let action else { return }
            wife.pendingQuickAction = nil
            handleQuickAction(action)
        }
        .onAppear {
            if let action = wife.pendingQuickAction {
                wife.pendingQuickAction = nil
                handleQuickAction(action)
            }
        }
    }

    private func handleQuickAction(_ action: WifeQuickActionKind) {
        settingsOpen = false
        voicePopoverOpen = false
        switch action {
        case .type:
            openTypingBar()
        case .photo:
            closeTypingBar()
            photoOwner = wife.chat.key
            cameraSheetOpen = true
        case .wake, .hold, .mute:
            closeTypingBar()
        }
    }

    // MARK: - Top Bar

    private var topBar: some View {
        HStack {
            Text(wife.her)
                .font(.system(size: 17, weight: .semibold))
                .foregroundStyle(T.textPrimary.opacity(0.90))
                .padding(.leading, 6)
                .lineLimit(1)
            Spacer()
            Button {
                voicePopoverOpen = false
                closeTypingBar()
                settingsOpen = true
            } label: {
                Image(systemName: "slider.horizontal.3")
                    .font(.system(size: 18, weight: .medium))
                    .foregroundStyle(T.textPrimary)
                    .frame(width: 44, height: 44)
                    .liquidGlass(Circle(), strong: false, opaque: reduceTransparency)
            }
            .buttonStyle(.plain)
            .accessibilityLabel(L("chat.shortcut.settings"))
        }
        .padding(.horizontal, 16)
        .padding(.top, 4)
        .frame(height: 46)
    }

    // MARK: - Silky Optical Focus-Wheel Scrollable History

    private var focusWheelSection: some View {
        GeometryReader { outer in
            let vh = max(outer.size.height, 260)
            let focalY = vh * 0.48
            let falloffRadius = max(150.0, vh * 0.44)
            let topPad = max(120.0, vh * 0.34)
            let bottomPad = max(180.0, vh * 0.44)

            ScrollViewReader { reader in
                ScrollView(.vertical, showsIndicators: false) {
                    LazyVStack(spacing: 24) {
                        if wife.items.isEmpty && wife.typing.isEmpty && !wife.waitingForVoice {
                            FocusWheelSlot(focalY: focalY, falloffRadius: falloffRadius, reduceMotion: reduceMotion) {
                                herBubbleView(text: L("chat.welcome"), item: nil)
                            }
                            .id("welcome")
                        }

                        ForEach(wife.items) { item in
                            FocusWheelSlot(focalY: focalY, falloffRadius: falloffRadius, reduceMotion: reduceMotion) {
                                messageView(for: item)
                            }
                            .id(item.id)
                            .onTapGesture {
                                withAnimation(reduceMotion ? nil : .spring(response: 0.42, dampingFraction: 0.86)) {
                                    reader.scrollTo(item.id, anchor: .center)
                                }
                            }
                        }

                        if wife.waitingForVoice && wife.typing.isEmpty {
                            FocusWheelSlot(focalY: focalY, falloffRadius: falloffRadius, reduceMotion: reduceMotion) {
                                herBubbleView(text: L("chat.composing_voice"), item: nil, muted: true)
                            }
                            .id("streaming-wait")
                        }

                        if !wife.typing.isEmpty {
                            FocusWheelSlot(focalY: focalY, falloffRadius: falloffRadius, reduceMotion: reduceMotion) {
                                herBubbleView(text: wife.typing, item: nil)
                            }
                            .id("streaming-text")
                        }

                        if !wife.note.isEmpty {
                            Text(wife.note)
                                .font(.system(size: 13))
                                .foregroundStyle(T.textSecondary)
                                .multilineTextAlignment(.center)
                                .padding(.horizontal, 24)
                        }

                        // Latest-position anchor used to track whether user scrolled up
                        Color.clear
                            .frame(height: 1)
                            .id("latest-anchor")
                            .background(
                                GeometryReader { anchorGeo in
                                    let anchorY = anchorGeo.frame(in: .named("focusWheel")).midY
                                    Color.clear
                                        .preference(key: LatestAnchorYKey.self, value: anchorY)
                                }
                            )
                    }
                    .padding(.top, topPad)
                    .padding(.bottom, bottomPad)
                    .padding(.horizontal, 22)
                }
                .coordinateSpace(name: "focusWheel")
                .scrollDismissesKeyboard(.interactively)
                .onPreferenceChange(LatestAnchorYKey.self) { anchorY in
                    let away = (anchorY - focalY) > 150
                    if away != showJumpLatest {
                        showJumpLatest = away
                    }
                }
                .onAppear {
                    scrollToLatest(reader: reader, animated: false)
                }
                .onChange(of: wife.items.count) { _ in
                    scrollToLatest(reader: reader, animated: !reduceMotion)
                }
                .onChange(of: wife.typing) { _ in
                    if !wife.typing.isEmpty {
                        scrollToLatest(reader: reader, animated: !reduceMotion)
                    }
                }
                .onChange(of: wife.waitingForVoice) { waiting in
                    if waiting {
                        scrollToLatest(reader: reader, animated: !reduceMotion)
                    }
                }
                .onChange(of: scrollToLatestTrigger) { _ in
                    scrollToLatest(reader: reader, animated: !reduceMotion)
                }
            }
            .mask(
                LinearGradient(
                    stops: [
                        .init(color: .clear, location: 0.0),
                        .init(color: .black.opacity(0.48), location: 0.14),
                        .init(color: .black, location: 0.31),
                        .init(color: .black, location: 0.69),
                        .init(color: .black.opacity(0.48), location: 0.86),
                        .init(color: .clear, location: 1.0)
                    ],
                    startPoint: .top,
                    endPoint: .bottom
                )
            )
        }
        .padding(.bottom, 76)
    }

    private func scrollToLatest(reader: ScrollViewProxy, animated: Bool) {
        let targetId: String
        if !wife.typing.isEmpty {
            targetId = "streaming-text"
        } else if wife.waitingForVoice {
            targetId = "streaming-wait"
        } else if let last = wife.items.last {
            targetId = last.id
        } else {
            targetId = "welcome"
        }
        if animated {
            withAnimation(.spring(response: 0.45, dampingFraction: 0.86)) {
                reader.scrollTo(targetId, anchor: .center)
            }
        } else {
            reader.scrollTo(targetId, anchor: .center)
        }
    }

    @ViewBuilder
    private func messageView(for item: Item) -> some View {
        if !item.his {
            herBubbleView(text: item.text, item: item)
        } else {
            hisMessageView(item: item)
        }
    }

    private func herBubbleView(text: String, item: Item?, muted: Bool = false) -> some View {
        VStack(spacing: 8) {
            if let item, item.kind == .voice {
                Button { wife.play(item) } label: {
                    HStack(spacing: 6) {
                        Image(systemName: player.playing == item.id ? "stop.fill" : "play.fill")
                            .font(.system(size: 12))
                        Image(systemName: "waveform")
                            .font(.system(size: 14))
                        Text("\(max(1, item.ms / 1000))\(L("glyph_seconds"))")
                            .font(.system(size: 13, weight: .medium))
                    }
                    .foregroundStyle(T.accent)
                }
                .buttonStyle(.plain)
            }

            if let item, let linkStr = item.link, let url = URL(string: linkStr) {
                Link(destination: url) {
                    VStack(spacing: 4) {
                        Text(text)
                            .font(.system(size: 17, weight: .regular))
                            .foregroundStyle(T.textSpoken)
                            .multilineTextAlignment(.center)
                            .lineSpacing(5)
                        Text(L("chat.bubble.open_link"))
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(T.accent)
                    }
                }
            } else {
                Text(text)
                    .font(.system(size: 17, weight: .regular))
                    .foregroundStyle(muted ? T.textSecondary : T.textSpoken)
                    .multilineTextAlignment(.center)
                    .lineSpacing(5)
                    .shadow(color: colorScheme == .dark ? Color(red: 16 / 255, green: 8 / 255, blue: 24 / 255).opacity(0.34) : .clear, radius: 5, y: 1)
            }
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 12)
        .frame(maxWidth: 332)
        .background(
            RoundedRectangle(cornerRadius: 24, style: .continuous)
                .fill(T.herBubbleFill)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 24, style: .continuous))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 24, style: .continuous)
                .strokeBorder(T.herBubbleRim, lineWidth: 0.6)
        )
        .shadow(
            color: colorScheme == .dark
                ? Color(red: 10 / 255, green: 4 / 255, blue: 18 / 255).opacity(0.16)
                : Color(red: 176 / 255, green: 114 / 255, blue: 134 / 255).opacity(0.10),
            radius: 14,
            y: 6
        )
    }

    private func hisMessageView(item: Item) -> some View {
        VStack(spacing: 8) {
            if item.kind == .voice {
                Button { wife.play(item) } label: {
                    HStack(spacing: 8) {
                        Image(systemName: player.playing == item.id ? "stop.fill" : "waveform")
                            .font(.system(size: 14))
                            .foregroundStyle(T.accent)
                        Text(item.text.isEmpty ? "\(max(1, item.ms / 1000))\(L("glyph_seconds"))" : item.text)
                            .font(.system(size: 15))
                            .foregroundStyle(T.textHis)
                            .multilineTextAlignment(.center)
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 9)
                    .background(T.hisPillFill, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 20, style: .continuous).strokeBorder(T.rimSubtle, lineWidth: 0.6))
                }
                .buttonStyle(.plain)
            } else if !item.text.isEmpty {
                Text(item.text)
                    .font(.system(size: 15))
                    .foregroundStyle(T.textHis)
                    .multilineTextAlignment(.center)
                    .lineSpacing(3)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 9)
                    .frame(maxWidth: 286)
                    .background(T.hisPillFill, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 20, style: .continuous).strokeBorder(T.rimSubtle, lineWidth: 0.6))
            }

            if item.kind == .photo, let image = wife.chat.picture(item.id) {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFill()
                    .frame(width: 196, height: 146)
                    .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(T.rimGlass, lineWidth: 1))
                    .shadow(color: .black.opacity(0.22), radius: 12, y: 6)
                    .onTapGesture { looking = item }
            }

            if let reason = item.deliveryError {
                Text(reason)
                    .font(.system(size: 12))
                    .foregroundStyle(T.textDanger)
            } else if item.kind == .voice && item.heard == false {
                Text(L("chat.bubble.unrecognized_voice"))
                    .font(.system(size: 12))
                    .foregroundStyle(T.textDanger)
            }
        }
    }

    // MARK: - Subtle Back-to-Latest Pill & Hold-to-Talk Banner

    private var jumpLatestPill: some View {
        Button {
            scrollToLatestTrigger &+= 1
        } label: {
            HStack(spacing: 6) {
                Image(systemName: "chevron.down")
                    .font(.system(size: 12, weight: .semibold))
                Text(L("chat.back_to_latest"))
                    .font(.system(size: 13, weight: .medium))
            }
            .foregroundStyle(T.textPrimary)
            .padding(.horizontal, 16)
            .frame(height: 36)
            .liquidGlass(Capsule(), strong: true, opaque: reduceTransparency)
        }
        .buttonStyle(.plain)
    }

    private var holdVoiceBanner: some View {
        HStack(spacing: 10) {
            AnimatedWaveBars(count: 5, active: !holdCancelling)
                .foregroundStyle(holdCancelling ? T.textDanger : T.accent)
            Text(holdCancelling ? L("chat.record.release_cancel") : L("chat.hold_listening"))
                .font(.system(size: 14, weight: .medium))
                .foregroundStyle(T.textSpoken)
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 10)
        .liquidGlass(Capsule(), strong: true, opaque: reduceTransparency)
        .overlay(Capsule().strokeBorder(holdCancelling ? T.textDanger : T.accent, lineWidth: 1))
        .shadow(color: T.accent.opacity(0.28), radius: 16, y: 6)
    }

    // MARK: - Icon-Only 3-Button Floating Liquid-Glass Capsule + 3-State Voice Popover

    private var floatingDockAnchor: some View {
        VStack(spacing: 10) {
            if voicePopoverOpen {
                voiceModePopover
                    .transition(.scale(scale: 0.94, anchor: .bottom).combined(with: .opacity))
            }

            HStack(spacing: 6) {
                voiceDockButton
                keyboardDockButton
                cameraDockButton
            }
            .padding(6)
            .frame(width: 224)
            .liquidGlass(Capsule(), strong: false, opaque: reduceTransparency)
            .shadow(
                color: colorScheme == .dark ? Color.black.opacity(0.28) : Color(red: 164 / 255, green: 102 / 255, blue: 124 / 255).opacity(0.16),
                radius: 20,
                y: 10
            )
        }
    }

    private var voiceModePopover: some View {
        HStack(spacing: 4) {
            voiceSegment(.always, title: L("voice.mode.always"))
            voiceSegment(.hold, title: L("voice.mode.hold"))
            voiceSegment(.off, title: L("voice.mode.off"))
        }
        .padding(5)
        .liquidGlass(Capsule(), strong: true, opaque: reduceTransparency)
        .shadow(color: .black.opacity(0.24), radius: 18, y: 8)
    }

    private func voiceSegment(_ mode: WifeVoiceMode, title: String) -> some View {
        let selected = wife.voiceMode == mode
        return Button {
            withAnimation(.easeOut(duration: 0.18)) {
                voicePopoverOpen = false
            }
            wife.setVoiceMode(mode, userInitiated: true)
        } label: {
            Text(title)
                .font(.system(size: 14, weight: selected ? .semibold : .medium))
                .foregroundStyle(selected ? T.onAccent : T.textSecondary)
                .lineLimit(1)
                .padding(.horizontal, 14)
                .frame(minWidth: 70, minHeight: 44)
                .background {
                    if selected {
                        Capsule().fill(T.accentGradient(colorScheme))
                    }
                }
        }
        .buttonStyle(.plain)
    }

    private var voiceDockButton: some View {
        let isHolding = isHoldingVoice || recorder.recording
        return ZStack {
            Group {
                switch wife.voiceMode {
                case .always:
                    AnimatedWaveBars(count: 3, active: true)
                        .foregroundStyle(T.onAccent)
                case .hold:
                    Image(systemName: "mic")
                        .font(.system(size: 19, weight: .medium))
                        .foregroundStyle(isHolding ? T.onAccent : T.textSpoken)
                case .off:
                    Image(systemName: "mic.slash")
                        .font(.system(size: 19, weight: .medium))
                        .foregroundStyle(T.textSecondary)
                }
            }
            .frame(maxWidth: .infinity)
            .frame(height: 50)
            .background {
                if wife.voiceMode == .always || isHolding {
                    Capsule().fill(T.accentGradient(colorScheme))
                } else if wife.voiceMode == .hold {
                    Capsule()
                        .fill(T.accentSoft)
                        .overlay(Capsule().strokeBorder(T.rimGlass, lineWidth: 0.9))
                } else {
                    Capsule().fill(T.glassSubtle)
                }
            }
            .scaleEffect(isHolding ? 0.96 : 1.0)
            .shadow(color: (wife.voiceMode == .always || isHolding) ? T.accent.opacity(0.38) : .clear, radius: 12, y: 4)
        }
        .contentShape(Capsule())
        .accessibilityLabel(voiceAccessibilityLabel)
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { value in
                    if holdPointerDownAt == nil {
                        holdPointerDownAt = Date()
                        if wife.voiceMode == .hold {
                            let work = DispatchWorkItem {
                                beginHoldVoice()
                            }
                            holdTimer = work
                            DispatchQueue.main.asyncAfter(deadline: .now() + 0.16, execute: work)
                        }
                    }
                    if isHoldingVoice || recorder.recording {
                        holdCancelling = value.translation.height < -60
                    }
                }
                .onEnded { _ in
                    holdTimer?.cancel()
                    holdTimer = nil
                    let downAt = holdPointerDownAt
                    holdPointerDownAt = nil

                    if isHoldingVoice || recorder.recording {
                        finishHoldVoice()
                    } else if let downAt, Date().timeIntervalSince(downAt) < 0.45 {
                        withAnimation(.spring(response: 0.28, dampingFraction: 0.82)) {
                            voicePopoverOpen.toggle()
                        }
                        wife.playHaptic(.light)
                    }
                }
        )
    }

    private var voiceAccessibilityLabel: String {
        switch wife.voiceMode {
        case .always: return L("voice.status.always")
        case .hold: return L("voice.status.hold")
        case .off: return L("voice.status.off")
        }
    }

    private func beginHoldVoice() {
        voicePopoverOpen = false
        holdStartedFor = wife.chat.key
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            do {
                try recorder.start()
                isHoldingVoice = true
                holdCancelling = false
                wife.triggerSeaBurst(0.98)
                wife.playHaptic(.medium)
            } catch {
                wife.note = L("chat.record.mic_failed")
            }
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .audio) { _ in }
        default:
            wife.note = L("chat.record.mic_denied")
        }
    }

    private func finishHoldVoice() {
        let cancel = holdCancelling
        holdCancelling = false
        isHoldingVoice = false
        guard recorder.recording else { return }
        let (recording, ms) = recorder.stop()
        guard holdStartedFor == wife.chat.key else { return }
        if !cancel {
            if ms >= 600 {
                wife.triggerSeaBurst(0.74)
                wife.sendVoice(recording, ms: ms)
            } else {
                wife.note = L("chat.record.too_short")
            }
        }
    }

    private var keyboardDockButton: some View {
        Button {
            openTypingBar()
        } label: {
            Image(systemName: "keyboard")
                .font(.system(size: 19, weight: .regular))
                .foregroundStyle(T.textPrimary)
                .frame(maxWidth: .infinity)
                .frame(height: 50)
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(L("chat.quick.type"))
    }

    private var cameraDockButton: some View {
        Button {
            voicePopoverOpen = false
            photoOwner = wife.chat.key
            cameraSheetOpen = true
        } label: {
            Image(systemName: "camera")
                .font(.system(size: 19, weight: .regular))
                .foregroundStyle(T.textPrimary)
                .frame(maxWidth: .infinity)
                .frame(height: 50)
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(L("chat.take_photo"))
    }

    // MARK: - Hidden-by-Default Floating Liquid-Glass Typing Bar

    private func openTypingBar() {
        voicePopoverOpen = false
        typingOpen = true
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.14) {
            typingFocused = true
        }
    }

    private func closeTypingBar() {
        typingFocused = false
        typingOpen = false
    }

    private var typingSheetBar: some View {
        VStack(spacing: 6) {
            Capsule()
                .fill(T.textTertiary)
                .frame(width: 36, height: 4)
                .padding(.top, 2)

            HStack(spacing: 6) {
                Button {
                    closeTypingBar()
                } label: {
                    Image(systemName: "chevron.down")
                        .font(.system(size: 18, weight: .medium))
                        .foregroundStyle(T.textSecondary)
                        .frame(width: 44, height: 44)
                        .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(L("chat.dismiss_keyboard"))

                TextField(
                    L("chat.input_placeholder"),
                    text: Binding(
                        get: { typed },
                        set: { value in
                            if typed.isEmpty { draftOwner = wife.chat.key }
                            typed = value
                        }
                    )
                )
                .focused($typingFocused)
                .font(.system(size: 17))
                .foregroundStyle(T.textPrimary)
                .padding(.horizontal, 16)
                .frame(height: 44)
                .background(T.glassSubtle, in: Capsule())
                .overlay(Capsule().strokeBorder(T.rimGlass, lineWidth: 0.8))
                .submitLabel(.send)
                .onSubmit(sendTyped)

                Button(action: sendTyped) {
                    Image(systemName: "arrow.up")
                        .font(.system(size: 17, weight: .bold))
                        .foregroundStyle(T.onAccent)
                        .frame(width: 44, height: 44)
                        .background(T.accentGradient(colorScheme), in: Circle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(L("chat.send"))
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .liquidGlass(RoundedRectangle(cornerRadius: 28, style: .continuous), strong: true, opaque: reduceTransparency)
        .padding(.horizontal, 10)
        .gesture(
            DragGesture(minimumDistance: 20)
                .onEnded { value in
                    if value.translation.height > 28 {
                        closeTypingBar()
                    }
                }
        )
    }

    private func sendTyped() {
        let owner = draftOwner ?? wife.chat.key
        guard owner == wife.chat.key else { return }
        if wife.type(typed) {
            typed = ""
            draftOwner = nil
            wife.triggerSeaBurst(0.70)
            closeTypingBar()
        }
    }

    // MARK: - Minimal Translucent Camera / Photo Sheet

    private var cameraPhotoSheet: some View {
        VStack(spacing: 0) {
            HStack {
                Button(L("common.cancel")) {
                    pendingPreviewImage = nil
                    cameraSheetOpen = false
                }
                .font(.system(size: 16))
                .foregroundStyle(T.accent)
                .lineLimit(1)
                .frame(minWidth: 44, minHeight: 44)

                Spacer()
                Text(L("camera.sheet_title"))
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(T.textPrimary)
                Spacer()
                Color.clear.frame(width: 44, height: 44)
            }
            .padding(.horizontal, 14)
            .padding(.top, 8)

            ZStack {
                RoundedRectangle(cornerRadius: 24, style: .continuous)
                    .fill(
                        RadialGradient(
                            colors: [T.accentPeach.opacity(0.24), T.seaBase.opacity(0.84)],
                            center: .init(x: 0.42, y: 0.34),
                            startRadius: 10,
                            endRadius: 220
                        )
                    )
                    .overlay(RoundedRectangle(cornerRadius: 24, style: .continuous).strokeBorder(T.rimSubtle, lineWidth: 1))

                if let preview = pendingPreviewImage {
                    Image(uiImage: preview)
                        .resizable()
                        .scaledToFill()
                        .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
                } else {
                    VStack(spacing: 10) {
                        Image(systemName: "camera")
                            .font(.system(size: 34, weight: .light))
                            .foregroundStyle(T.textSecondary)
                        Text(L("camera.sheet_hint"))
                            .font(.system(size: 14))
                            .foregroundStyle(T.textSecondary)
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .clipped()
            .padding(.horizontal, 16)
            .padding(.vertical, 12)

            HStack {
                Button {
                    cameraSheetOpen = false
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                        galleryOpen = true
                    }
                } label: {
                    Text(L("camera.pick_album"))
                        .font(.system(size: 15, weight: .medium))
                        .foregroundStyle(T.textPrimary)
                        .lineLimit(1)
                        .padding(.horizontal, 16)
                        .frame(minWidth: 98, minHeight: 44)
                        .liquidGlass(Capsule(), strong: false)
                }
                .buttonStyle(.plain)

                Spacer()

                Button {
                    if let preview = pendingPreviewImage {
                        let owner = photoOwner ?? wife.chat.key
                        pendingPreviewImage = nil
                        cameraSheetOpen = false
                        if owner == wife.chat.key {
                            wife.triggerSeaBurst(0.72)
                            wife.sendPhoto(preview)
                        }
                    } else if UIImagePickerController.isSourceTypeAvailable(.camera) {
                        cameraSheetOpen = false
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                            systemCameraOpen = true
                        }
                    } else {
                        cameraSheetOpen = false
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                            galleryOpen = true
                        }
                    }
                } label: {
                    ZStack {
                        Circle()
                            .strokeBorder(T.accent, lineWidth: 3)
                            .frame(width: 66, height: 66)
                        Circle()
                            .fill(T.accentGradient(colorScheme))
                            .frame(width: 54, height: 54)
                        if pendingPreviewImage != nil {
                            Image(systemName: "arrow.up")
                                .font(.system(size: 20, weight: .bold))
                                .foregroundStyle(T.onAccent)
                        }
                    }
                }
                .buttonStyle(.plain)
                .accessibilityLabel(pendingPreviewImage != nil ? L("chat.send") : L("camera.sheet_title"))

                Spacer()
                Color.clear.frame(width: 98, height: 44)
            }
            .padding(.horizontal, 22)
            .padding(.bottom, 26)
        }
        .background(T.sheet.ignoresSafeArea())
    }
}

// MARK: - Optical Focus-Wheel Per-Item Falloff Wrapper

private struct LatestAnchorYKey: PreferenceKey {
    static var defaultValue: CGFloat = 0
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = nextValue()
    }
}

private struct FocusWheelSlot<Content: View>: View {
    let focalY: CGFloat
    let falloffRadius: CGFloat
    let reduceMotion: Bool
    @ViewBuilder let content: Content

    var body: some View {
        if #available(iOS 17.0, *) {
            content
                .visualEffect { effect, proxy in
                    let frame = proxy.frame(in: .named("focusWheel"))
                    let centerY = frame.midY
                    let normD = min(1.0, abs(centerY - focalY) / max(1.0, falloffRadius))
                    let scale = reduceMotion ? 1.0 : (1.0 - 0.16 * pow(normD, 1.32))
                    let blur = reduceMotion ? 0.0 : (4.5 * pow(normD, 1.55))
                    let opacity = 1.0 - 0.86 * pow(normD, 1.24)
                    return effect
                        .scaleEffect(scale)
                        .blur(radius: blur < 0.08 ? 0 : blur)
                        .opacity(opacity)
                }
        } else {
            content
        }
    }
}

// MARK: - Animated Micro Waveform Bars

struct AnimatedWaveBars: View {
    let count: Int
    let active: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        TimelineView(.animation(minimumInterval: 0.05, paused: !active || reduceMotion)) { context in
            let phase = context.date.timeIntervalSinceReferenceDate * 6.5
            HStack(spacing: 2.5) {
                ForEach(0..<count, id: \.self) { idx in
                    let offset = Double(idx) * 1.15
                    let wave = (active && !reduceMotion) ? (0.5 + 0.5 * sin(phase + offset)) : 0.35
                    let height = 5.0 + wave * 9.0
                    Capsule()
                        .frame(width: 2.8, height: height)
                }
            }
            .frame(height: 15)
        }
    }
}

/// Full-screen photo viewer; safely dismisses when the backing image is missing.
struct PhotoView: View {
    let image: UIImage?
    @Environment(\.dismiss) var dismiss

    var body: some View {
        ZStack(alignment: .topTrailing) {
            (image != nil ? Color.black : T.seaBase).ignoresSafeArea()

            if let image {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFit()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                Image(systemName: "photo")
                    .font(.system(size: 36, weight: .light))
                    .foregroundStyle(T.textSecondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }

            Button {
                dismiss()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(image != nil ? Color.white : T.textPrimary)
                    .frame(width: 44, height: 44)
                    .background(Color.black.opacity(image != nil ? 0.45 : 0.12), in: Circle())
                    .contentShape(Circle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(L("common.cancel"))
            .padding(.top, 12)
            .padding(.trailing, 16)
        }
        .contentShape(Rectangle())
        .onTapGesture { dismiss() }
        .onAppear {
            if image == nil {
                dismiss()
            }
        }
    }
}

/// System camera sheet for capturing a photo to share with her.
struct Camera: UIViewControllerRepresentable {
    let taken: (UIImage) -> Void
    @Environment(\.dismiss) var dismiss

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.delegate = context.coordinator
        return picker
    }

    func updateUIViewController(_ picker: UIImagePickerController, context: Context) {}

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let parent: Camera

        init(_ parent: Camera) { self.parent = parent }

        func imagePickerController(
            _ picker: UIImagePickerController,
            didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]
        ) {
            if let image = info[.originalImage] as? UIImage { parent.taken(image) }
            parent.dismiss()
        }

        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) { parent.dismiss() }
    }
}
