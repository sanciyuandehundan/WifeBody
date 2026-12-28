(function () {
  "use strict";

  let I18N = {};
  let DATA = null;
  let hovered = false;
  let ctxOpen = false;
  let lastAvatarSig = "";
  let lastAvatarOpacity = -1;
  let lastReportedW = 0;
  let lastReportedH = 0;
  let lastReportedExpanded = false;
  let lastReportedCtxOpen = false;
  let lastReportedCtxW = 0;
  let lastReportedCtxH = 0;
  let measuredCtxW = 220;
  let measuredCtxH = 216;
  let typingIdleTimer = null;
  let typingComposing = false;
  let voiceConfirmComposing = false;
  let prevSpeaking = false;
  let prevListening = false;
  let prevHerLen = 0;
  let prevHisText = "";
  let prevHerText = "";
  let userStreamingOpen = false;
  let companionStreamingOpen = false;
  let lastCharacterSig = "";
  let localRecapOpen = false;
  let localRecentTurns = [];
  let recapIdleTimer = null;
  let lastRecapTouchMs = 0;
  let lastTokenPulseMs = 0;
  const RECAP_MAX_TURNS = 6;
  const RECAP_IDLE_MS = 12000;
  const RECAP_TOUCH_THROTTLE_MS = 2000;
  const TYPING_BLUR_IDLE_MS = 9000;
  const STREAM_PULSE_COOLDOWN_MS = 600;
  const BLOOM_HEIGHT_DELAY_MS = 90;
  const COLLAPSE_TEXT_FADE_MS = 140;
  const COLLAPSE_WIDTH_DELAY_MS = 120;
  const SHRINK_SETTLE_GRACE_MS = 60;

  function post(cmd) {
    if (window.ipc && typeof window.ipc.postMessage === "function") {
      window.ipc.postMessage(JSON.stringify(cmd));
    }
  }

  function t(key, vars) {
    let raw = I18N[key];
    if (typeof raw !== "string") return "";
    if (vars) {
      Object.keys(vars).forEach(function (k) {
        raw = raw.split("{" + k + "}").join(String(vars[k]));
      });
    }
    return raw;
  }

  function escapeHtml(str) {
    return String(str || "")
      .split("&").join("&amp;")
      .split("<").join("&lt;")
      .split(">").join("&gt;")
      .split('"').join("&quot;");
  }

  const elCanvas = document.getElementById("nebulaCanvas");
  const elAnchor = document.getElementById("ghostAnchor");
  const elCapsule = document.getElementById("ghostCapsule");
  const elAvatarWrap = document.getElementById("avatarWrap");
  const elAvatarFrame = document.getElementById("avatarFrame");
  const elGhostName = document.getElementById("ghostName");
  const elGhostStateTag = document.getElementById("ghostStateTag");
  const elLineHis = document.getElementById("lineHis");
  const elLineThought = document.getElementById("lineThought");
  const elLineHer = document.getElementById("lineHer");
  const elFailedRow = document.getElementById("failedRow");
  const elFailedNotice = document.getElementById("failedNotice");
  const elBtnResend = document.getElementById("btnResend");
  const elRepositionRow = document.getElementById("repositionRow");
  const elRepositionHint = document.getElementById("repositionHint");
  const elBtnLockPosition = document.getElementById("btnLockPosition");
  const elTypingRow = document.getElementById("typingRow");
  const elTypingInput = document.getElementById("typingInput");
  const elBtnSendText = document.getElementById("btnSendText");
  const elVoiceConfirmRow = document.getElementById("voiceConfirmRow");
  const elVoiceConfirmInput = document.getElementById("voiceConfirmInput");
  const elBtnVoiceSend = document.getElementById("btnVoiceConfirmSend");
  const elBtnVoiceCancel = document.getElementById("btnVoiceConfirmCancel");
  const elBtnStopSpeak = document.getElementById("btnStopSpeak");
  const elMirror = document.getElementById("measureMirror");
  const elCtx = document.getElementById("ctxMenu");
  const elGhostBody = document.getElementById("ghostBody");
  const elRecapDrawer = document.getElementById("recapDrawer");
  const elRecapScroll = document.getElementById("recapScroll");

  function pushLocalRecapTurn(speaker, text, replaceInProgress) {
    const clean = String(text || "").trim();
    if (!clean) return;
    const last = localRecentTurns.length ? localRecentTurns[localRecentTurns.length - 1] : null;
    if (replaceInProgress && last && last.speaker === speaker) {
      last.text = clean;
      return;
    }
    localRecentTurns.push({ speaker: speaker, text: clean });
    while (localRecentTurns.length > RECAP_MAX_TURNS) {
      localRecentTurns.shift();
    }
  }

  function resetLocalRecapForCharacter() {
    localRecentTurns = [];
    prevHisText = "";
    prevHerText = "";
    userStreamingOpen = false;
    companionStreamingOpen = false;
    localRecapOpen = false;
    clearRecapIdleTimer();
  }

  function hostRecapData() {
    if (!DATA) return null;
    if (DATA.recap && typeof DATA.recap === "object") return DATA.recap;
    if (DATA.live && typeof DATA.live.recap_open === "boolean") {
      return {
        open: DATA.live.recap_open,
        recent_turns: Array.isArray(DATA.live.recent_turns) ? DATA.live.recent_turns : null
      };
    }
    return null;
  }

  function isRecapOpen() {
    const hr = hostRecapData();
    if (hr && typeof hr.open === "boolean") return Boolean(hr.open);
    return localRecapOpen;
  }

  function activeRecapTurns() {
    const hr = hostRecapData();
    if (hr && Array.isArray(hr.recent_turns)) {
      return hr.recent_turns.slice(-RECAP_MAX_TURNS);
    }
    return localRecentTurns.slice(-RECAP_MAX_TURNS);
  }

  function clearRecapIdleTimer() {
    if (recapIdleTimer) {
      clearTimeout(recapIdleTimer);
      recapIdleTimer = null;
    }
  }

  function setRecapOpen(nextOpen) {
    const target = Boolean(nextOpen);
    const hr = hostRecapData();
    localRecapOpen = target;
    if (target) {
      resetRecapIdleTimer(true);
    } else {
      clearRecapIdleTimer();
    }
    if (hr && typeof hr.open === "boolean") {
      post({ type: "set_capsule_recap", open: target });
    }
    renderRecapDrawer();
    computeTargetGeometry();
    wake();
  }

  function resetRecapIdleTimer(forceArm) {
    clearRecapIdleTimer();
    if (!forceArm && !isRecapOpen()) return;
    recapIdleTimer = setTimeout(function () {
      if (isRecapOpen() || localRecapOpen) {
        setRecapOpen(false);
      }
    }, RECAP_IDLE_MS);
  }

  function onRecapUserActivity() {
    if (!isRecapOpen()) return;
    resetRecapIdleTimer(false);
    const hr = hostRecapData();
    if (hr && typeof hr.open === "boolean" && hr.open) {
      const nowMs = Date.now();
      if (nowMs - lastRecapTouchMs >= RECAP_TOUCH_THROTTLE_MS) {
        lastRecapTouchMs = nowMs;
        post({ type: "touch_capsule_recap" });
      }
    }
  }

  function renderRecapDrawer() {
    const open = isRecapOpen();
    const recapLbl = document.getElementById("ctxRecapLbl");
    if (recapLbl) {
      recapLbl.textContent = open ? t("spotlight.close_recap") : t("spotlight.open_recap");
    }
    elRecapDrawer.classList.toggle("open", open);
    if (!open) {
      elRecapScroll.innerHTML = "";
      return;
    }
    const turns = activeRecapTurns();
    const dispName = (DATA && DATA.character_name && DATA.character_name.trim())
      ? DATA.character_name.trim()
      : t("spotlight.her_fallback");
    const meLabel = t("main.me");
    let html = "";
    for (let i = 0; i < turns.length; i++) {
      const turn = turns[i];
      if (!turn || !turn.text) continue;
      const isUser = turn.speaker === "user";
      const spk = isUser ? meLabel : dispName;
      html += '<div class="recap-turn ' + (isUser ? "is-user" : "is-companion") + '">';
      if (spk) {
        html += '<div class="recap-speaker">' + escapeHtml(spk) + "</div>";
      }
      html += '<div class="recap-text">' + escapeHtml(turn.text) + "</div>";
      html += "</div>";
    }
    elRecapScroll.innerHTML = html;
    elRecapScroll.scrollTop = elRecapScroll.scrollHeight;
  }

  /* Analytical critically damped spring step, exact and unconditional for any dt. */
  function stepCritSpring(x, v, target, w, dt) {
    const e = Math.exp(-w * dt);
    const d = x - target;
    const vwd = v + w * d;
    return [
      target + (d + vwd * dt) * e,
      (v - w * vwd * dt) * e
    ];
  }

  const spring = {
    w: 70, vw: 0, tw: 70,
    h: 70, vh: 0, th: 70,
    r: 35, vr: 0, tr: 35,
    op: 0.46, vop: 0, top: 0.46,
    expand: 0.0, targetExpand: 0.0,
    repo: 0.0, targetRepo: 0.0,
    textReveal: 0.0,
    wasExpanded: false,
    bloomStartMs: 0,
    collapseStartMs: 0,
    collapsePendingShrinkAt: 0,
    expandedNeedsShrink: false,
    expandedShrinkAt: 0,
    bodyRevealed: false,
    domW: 70,
    domH: 70,
    textRect: [0, 0, 0, 0],
    lastTime: performance.now()
  };

  function measureTextBedRect() {
    if (!elGhostBody || !elCapsule.classList.contains("has-body")) {
      spring.textRect[0] = 0;
      spring.textRect[1] = 0;
      spring.textRect[2] = 0;
      spring.textRect[3] = 0;
      return;
    }
    const rect = elGhostBody.getBoundingClientRect();
    if (rect.width > 2 && rect.height > 2) {
      spring.textRect[0] = rect.left;
      spring.textRect[1] = rect.top;
      spring.textRect[2] = rect.right;
      spring.textRect[3] = rect.bottom;
    } else {
      spring.textRect[0] = 0;
      spring.textRect[1] = 0;
      spring.textRect[2] = 0;
      spring.textRect[3] = 0;
    }
  }

  function updateHerScrollFade() {
    if (!elLineHer) return;
    elLineHer.classList.toggle("has-top-fade", elLineHer.scrollTop > 0);
  }

  function updateSendPillState() {
    if (!elBtnSendText || !elTypingInput) return;
    elBtnSendText.classList.toggle("has-text", elTypingInput.value.trim().length > 0);
  }

  /* WebGL1 Fullscreen-Triangle Living-Core Fluid Shader Engine.
     1.0x CSS px backing store, zero CSS blur filter, linear-space light blending,
     exact Gaussian + mist envelope with outer 2 px window guard, caustic sheen,
     candlelight core warmth, no-avatar breathing heart, soft reading bed, IGN dither. */
  function createWebGlSeaEngine(targetCanvas) {
    let gl = null;
    let program = null;
    let vbo = null;
    let uLoc = null;
    let contextLost = false;
    let curW = 0;
    let curH = 0;

    const VS_SRC =
      "attribute vec2 aPos;" +
      "void main(){" +
      "  gl_Position = vec4(aPos, 0.0, 1.0);" +
      "}";

    const FS_SRC =
      "#ifdef GL_FRAGMENT_PRECISION_HIGH\n" +
      "precision highp float;\n" +
      "#else\n" +
      "precision mediump float;\n" +
      "#endif\n" +
      "uniform vec2 uRes;" +
      "uniform vec4 uBox;" +
      "uniform vec4 uCore;" +
      "uniform vec4 uTextRect;" +
      "uniform vec4 uState0;" +
      "uniform vec4 uState1;" +
      "uniform vec4 uState2;" +
      "uniform vec4 uState3;" +
      "uniform vec3 uBaseTop;" +
      "uniform vec3 uBaseBot;" +
      "uniform vec3 uCrest;" +
      "uniform vec3 uBlobs[7];" +
      "uniform vec3 uColors[7];" +
      "uniform vec2 uTroughs[2];" +
      "float sdRoundBox(vec2 p, vec2 b, float r){" +
      "  vec2 q = abs(p) - b + vec2(r);" +
      "  return length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - r;" +
      "}" +
      "void main(){" +
      "  vec2 p = vec2(gl_FragCoord.x, uRes.y - gl_FragCoord.y);" +
      "  float pad = uState0.w;" +
      "  float edgeDist = min(min(p.x, uRes.x - p.x), min(p.y, uRes.y - p.y));" +
      "  float winGuard = smoothstep(2.0, 0.34 * pad, edgeDist);" +
      "  if (winGuard <= 0.0001) { gl_FragColor = vec4(0.0); return; }" +
      "  float origX = uBox.x - 16.0;" +
      "  float origY = uBox.y - 16.0;" +
      "  float spanX = max(48.0, (uBox.z - uBox.x) + 32.0);" +
      "  float spanY = max(48.0, (uBox.w - uBox.y) + 32.0);" +
      "  float u0 = (p.x - origX) / spanX;" +
      "  float v0 = (p.y - origY) / spanY;" +
      "  float tVal = uState1.x;" +
      "  float swellAmp = uState1.z;" +
      "  float sinY1 = sin(v0 * 5.2 - tVal * 1.05);" +
      "  float sinY2 = cos(v0 * 3.4 + tVal * 0.78);" +
      "  float cosX1 = cos(u0 * 4.6 + tVal * 0.92);" +
      "  float sinX2 = sin(u0 * 3.1 - tVal * 0.74);" +
      "  float expand = uState0.x;" +
      "  float opacity = uState0.y;" +
      "  float blurNorm = uState0.z;" +
      "  float breathe = uState1.w;" +
      "  float repo = uState3.x;" +
      "  float repoWave = uState3.y;" +
      "  float heartBreathe = uState3.z;" +
      "  float breatheRadPx = uState3.w;" +
      "  vec2 boxCenter = 0.5 * (uBox.xy + uBox.zw);" +
      "  vec2 boxHalf = max(vec2(20.0), 0.5 * (uBox.zw - uBox.xy));" +
      "  vec2 innerHalf = boxHalf - vec2(3.0);" +
      "  float innerRad = max(12.0, min(uCore.w, min(boxHalf.x, boxHalf.y)) - 3.0);" +
      "  float orgScale = 0.65 + 0.35 * blurNorm;" +
      "  float wyOff = sinY1 * swellAmp;" +
      "  float organicShift = (wyOff * 30.0 + cosX1 * swellAmp * 24.0) * orgScale;" +
      "  float dBox = sdRoundBox(p - boxCenter, innerHalf, innerRad) + organicShift;" +
      "  float rc = length(p - uCore.xy);" +
      "  float coreRad = uCore.z + 4.0 + breatheRadPx;" +
      "  float dCore = rc - coreRad + organicShift * 0.85;" +
      "  float dUnion = min(dBox, dCore);" +
      "  float d = mix(dCore, dUnion, expand);" +
      "  float dp = max(d, 0.0);" +
      "  float dp2 = dp * dp;" +
      "  float sb = 6.5 + 3.0 * blurNorm;" +
      "  float sm = min(10.0 + 3.5 * blurNorm, pad / 3.0);" +
      "  float body = exp(-dp2 / (2.0 * sb * sb));" +
      "  float mistBase = 0.22 * exp(-dp2 / (2.0 * sm * sm));" +
      "  float mist = mistBase * (1.0 + 0.4 * repo * repoWave);" +
      "  float density = 0.88 + 0.08 * expand;" +
      "  float env = (body * density + mist * (1.0 - 0.72 * body)) * breathe * opacity;" +
      "  env *= 1.0 - smoothstep(0.50 * pad, 0.80 * pad, dp);" +
      "  env *= winGuard;" +
      "  float hasAvatar = uState2.z;" +
      "  float heartA = 0.0;" +
      "  if (hasAvatar < 0.5) {" +
      "    float hSig = max(6.0, uCore.z * 0.42 * heartBreathe);" +
      "    heartA = exp(-(rc * rc) / (2.0 * hSig * hSig));" +
      "  }" +
      "  if (max(env, 0.95 * heartA * opacity * winGuard) < 0.001953125) {" +
      "    gl_FragColor = vec4(0.0);" +
      "    return;" +
      "  }" +
      "  float wyOff2 = sinY2 * (swellAmp * 0.56);" +
      "  float wu = u0 + wyOff + cosX1 * (swellAmp * 0.36);" +
      "  float wv = v0 + cosX1 * (swellAmp * 0.85) + wyOff2 + sinX2 * (swellAmp * 0.42);" +
      "  float energy = uState1.y;" +
      "  float w4Boost = 1.0 + energy * 0.45;" +
      "  float sumW = 0.0;" +
      "  vec3 hueSum = vec3(0.0);" +
      "  for (int k = 0; k < 7; k++) {" +
      "    vec2 dd = vec2((wu - uBlobs[k].x) * 0.78, wv - uBlobs[k].y);" +
      "    float r2 = uBlobs[k].z;" +
      "    float w = r2 / (dot(dd, dd) + r2);" +
      "    float w2 = w * w;" +
      "    if (k == 4) { w2 *= w4Boost; }" +
      "    sumW += w2;" +
      "    hueSum += uColors[k] * w2;" +
      "  }" +
      "  vec3 hue = hueSum / (sumW + 0.0001);" +
      "  vec2 td0 = vec2((wu - uTroughs[0].x) * 0.78, wv - uTroughs[0].y);" +
      "  float t0 = 0.048 / (dot(td0, td0) + 0.048);" +
      "  vec2 td1 = vec2((wu - uTroughs[1].x) * 0.78, wv - uTroughs[1].y);" +
      "  float t1 = 0.046 / (dot(td1, td1) + 0.046);" +
      "  float troughVal = min(1.0, t0 * t0 + t1 * t1);" +
      "  float lightBlend = uState2.x;" +
      "  float troughWeight = mix(0.40, 0.30, lightBlend);" +
      "  float troughCut = 1.0 - troughVal * troughWeight;" +
      "  float darkMaxA = mix(0.58, 0.64, clamp(expand + energy * 0.3, 0.0, 1.0));" +
      "  float maxA = mix(darkMaxA, 0.46, lightBlend);" +
      "  float crestCap = mix(0.34, 0.26, lightBlend);" +
      "  float energyGain = 0.72 + energy * 0.34;" +
      "  float field = sumW * troughCut * energyGain;" +
      "  float field2 = field * field;" +
      "  float fluidA = min(maxA, field2 / (0.82 + field2));" +
      "  float fluidNorm = fluidA / max(0.001, maxA);" +
      "  float textReveal = uState2.w;" +
      "  float bed = 0.0;" +
      "  if (textReveal > 0.001 && uTextRect.z > uTextRect.x + 1.0 && uTextRect.w > uTextRect.y + 1.0) {" +
      "    vec2 tbCenter = 0.5 * (uTextRect.xy + uTextRect.zw);" +
      "    vec2 tbHalf = 0.5 * (uTextRect.zw - uTextRect.xy);" +
      "    float dText = sdRoundBox(p - tbCenter, tbHalf, 10.0);" +
      "    bed = (1.0 - smoothstep(0.0, 16.0, dText)) * textReveal;" +
      "  }" +
      "  float bedDamp = 1.0 - 0.7 * bed;" +
      "  float mergeGain = 0.12 + energy * 0.18;" +
      "  float merge = max(0.0, sumW * troughCut - 1.32);" +
      "  float m = min(crestCap, merge * mergeGain) * bedDamp;" +
      "  float repoCrest = 0.10 * repo * repoWave * bedDamp;" +
      "  hue = mix(hue, uCrest, clamp(m + repoCrest, 0.0, crestCap + 0.10));" +
      "  float yg = clamp(v0, 0.0, 1.0);" +
      "  vec3 baseCol = mix(uBaseTop, uBaseBot, yg);" +
      "  vec3 col = mix(baseCol, hue, fluidA);" +
      "  float cRaw = 1.0 - abs(sinY1 * cosX1 + 0.5 * sinX2 * sinY2);" +
      "  float cPow = pow(clamp(cRaw, 0.0, 1.0), 8.0) * fluidNorm * bedDamp;" +
      "  vec3 warmWhiteLin = vec3(1.0, 0.91558, 0.87111);" +
      "  float causticAmt = mix(0.06 + 0.04 * energy, 0.045, lightBlend) * cPow;" +
      "  vec3 causticCol = mix(uCrest, warmWhiteLin, lightBlend);" +
      "  col += causticCol * causticAmt;" +
      "  float listen = uState2.y;" +
      "  float glowSig = max(8.0, uCore.z * 0.95);" +
      "  float glow = exp(-(rc * rc) / (2.0 * glowSig * glowSig));" +
      "  float glowAmt = mix(0.16, 0.12, lightBlend) * (1.0 + 0.35 * listen) * glow;" +
      "  col += uCrest * glowAmt;" +
      "  float alphaOut = env * (0.78 + 0.22 * fluidNorm);" +
      "  vec3 pearlLin = vec3(0.97661, 0.93824, 0.93065);" +
      "  vec3 bedDarkCol = mix(col, baseCol * 0.85, 0.30 * bed);" +
      "  vec3 bedLightCol = mix(col, pearlLin, 0.38 * bed);" +
      "  col = mix(bedDarkCol, bedLightCol, lightBlend);" +
      "  float bedAlphaDark = max(alphaOut, 0.88 * bed * opacity * winGuard);" +
      "  float bedAlphaLight = max(alphaOut, 0.86 * bed * opacity * winGuard);" +
      "  alphaOut = mix(bedAlphaDark, bedAlphaLight, lightBlend);" +
      "  if (hasAvatar < 0.5 && heartA > 0.001) {" +
      "    vec3 peachLin = vec3(1.0, 0.66534, 0.52064);" +
      "    vec3 heartCol = mix(peachLin, warmWhiteLin, smoothstep(0.2, 0.9, heartA));" +
      "    float hMix = smoothstep(0.05, 0.85, heartA);" +
      "    col = mix(col, heartCol, hMix * 0.82);" +
      "    alphaOut = max(alphaOut, 0.95 * heartA * opacity * winGuard);" +
      "  }" +
      "  vec3 srgb = sqrt(max(col, vec3(0.0)));" +
      "  float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));" +
      "  srgb = clamp(srgb + (ign - 0.5) / 255.0, 0.0, 1.0);" +
      "  alphaOut = clamp(alphaOut, 0.0, 0.96);" +
      "  gl_FragColor = vec4(srgb * alphaOut, alphaOut);" +
      "}";

    /* Pre-squared linear palettes: c * c / 65025 */
    function toLinear(rgb) {
      return [
        (rgb[0] * rgb[0]) / 65025.0,
        (rgb[1] * rgb[1]) / 65025.0,
        (rgb[2] * rgb[2]) / 65025.0
      ];
    }

    const darkSpec = {
      baseTop: toLinear([29, 19, 38]),
      baseBot: toLinear([22, 15, 29]),
      crest:   toLinear([255, 208, 184]),
      colors: [
        toLinear([247, 166, 140]),
        toLinear([232, 110, 166]),
        toLinear([165, 108, 232]),
        toLinear([154, 61, 122]),
        toLinear([255, 208, 184]),
        toLinear([240, 134, 168]),
        toLinear([146, 88, 218])
      ]
    };

    const lightSpec = {
      baseTop: toLinear([252, 247, 246]),
      baseBot: toLinear([248, 238, 240]),
      crest:   toLinear([255, 225, 206]),
      colors: [
        toLinear([249, 190, 170]),
        toLinear([242, 146, 185]),
        toLinear([196, 155, 242]),
        toLinear([244, 158, 178]),
        toLinear([255, 216, 192]),
        toLinear([236, 138, 182]),
        toLinear([188, 148, 238])
      ]
    };

    const currents = [
      { cx: 0.22, cy: 0.18, ax: 0.26, ay: 0.20, fx: 0.58, fy: 0.44, px: 0.4, py: 1.1, r: 0.30, br: 0.036, bf: 0.80 },
      { cx: 0.80, cy: 0.24, ax: 0.24, ay: 0.22, fx: 0.49, fy: 0.62, px: 2.1, py: 0.3, r: 0.31, br: 0.038, bf: 0.70 },
      { cx: 0.18, cy: 0.56, ax: 0.25, ay: 0.21, fx: 0.43, fy: 0.55, px: 3.8, py: 2.4, r: 0.32, br: 0.034, bf: 0.64 },
      { cx: 0.78, cy: 0.68, ax: 0.26, ay: 0.20, fx: 0.38, fy: 0.48, px: 5.0, py: 1.7, r: 0.33, br: 0.036, bf: 0.56 },
      { cx: 0.48, cy: 0.36, ax: 0.22, ay: 0.18, fx: 0.66, fy: 0.54, px: 1.2, py: 3.9, r: 0.27, br: 0.030, bf: 0.88 },
      { cx: 0.32, cy: 0.84, ax: 0.25, ay: 0.19, fx: 0.52, fy: 0.40, px: 4.4, py: 0.8, r: 0.30, br: 0.034, bf: 0.76 },
      { cx: 0.66, cy: 0.86, ax: 0.24, ay: 0.20, fx: 0.46, fy: 0.65, px: 2.9, py: 4.8, r: 0.29, br: 0.032, bf: 0.66 }
    ];

    const troughs = [
      { cx: 0.30, cy: 0.34, ax: 0.28, ay: 0.24, fx: 0.50, fy: 0.39, px: 0.9, py: 2.6 },
      { cx: 0.70, cy: 0.66, ax: 0.28, ay: 0.22, fx: 0.41, fy: 0.53, px: 3.5, py: 0.6 }
    ];

    const blobUniform = new Float32Array(21);
    const colorUniform = new Float32Array(21);
    const troughUniform = new Float32Array(4);
    const baseTopUniform = new Float32Array(3);
    const baseBotUniform = new Float32Array(3);
    const crestUniform = new Float32Array(3);

    let lightBlend = 0.0;
    let targetLight = 0.0;
    let themeSnapped = false;
    let curEnergy = 0.24;
    let curSpeed = 0.24;
    let pulse = 0.0;
    let seaTime = 1.4;
    let breathPhase = 0.0;
    let repoPhase = 0.0;
    let heartPhase = 0.0;
    const TWO_PI = Math.PI * 2.0;

    function compileShader(type, src) {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        gl.deleteShader(sh);
        return null;
      }
      return sh;
    }

    function initGl() {
      gl = targetCanvas.getContext("webgl", {
        alpha: true,
        premultipliedAlpha: true,
        antialias: false,
        depth: false,
        stencil: false,
        preserveDrawingBuffer: false,
        powerPreference: "low-power"
      });
      if (!gl) return false;

      const vs = compileShader(gl.VERTEX_SHADER, VS_SRC);
      const fs = compileShader(gl.FRAGMENT_SHADER, FS_SRC);
      if (!vs || !fs) return false;

      const prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        gl.deleteProgram(prog);
        return false;
      }
      program = prog;
      gl.useProgram(program);

      vbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      const aPos = gl.getAttribLocation(program, "aPos");
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

      uLoc = {
        uRes: gl.getUniformLocation(program, "uRes"),
        uBox: gl.getUniformLocation(program, "uBox"),
        uCore: gl.getUniformLocation(program, "uCore"),
        uTextRect: gl.getUniformLocation(program, "uTextRect"),
        uState0: gl.getUniformLocation(program, "uState0"),
        uState1: gl.getUniformLocation(program, "uState1"),
        uState2: gl.getUniformLocation(program, "uState2"),
        uState3: gl.getUniformLocation(program, "uState3"),
        uBaseTop: gl.getUniformLocation(program, "uBaseTop"),
        uBaseBot: gl.getUniformLocation(program, "uBaseBot"),
        uCrest: gl.getUniformLocation(program, "uCrest"),
        uBlobs: gl.getUniformLocation(program, "uBlobs"),
        uColors: gl.getUniformLocation(program, "uColors"),
        uTroughs: gl.getUniformLocation(program, "uTroughs")
      };

      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      curW = 0;
      curH = 0;
      return true;
    }

    targetCanvas.addEventListener("webglcontextlost", function (e) {
      e.preventDefault();
      contextLost = true;
      program = null;
      uLoc = null;
    });

    targetCanvas.addEventListener("webglcontextrestored", function () {
      contextLost = false;
      initGl();
      wake();
    });

    initGl();

    function triggerPulse(amount) {
      pulse = Math.min(1.0, Math.max(pulse, amount));
    }

    function targetEnergy() {
      if (!DATA) return 0.24;
      const L = DATA.live;
      if (L.is_speaking) return 0.90;
      if (L.is_listening || L.pending_voice) return 0.84;
      if (!DATA.awake) return 0.14;
      if (L.typing_open || L.reposition_mode || isRecapOpen()) return 0.30;
      return 0.24;
    }

    function targetSpeed() {
      if (!DATA) return 0.24;
      const L = DATA.live;
      if (L.is_speaking) return 0.68;
      if (L.is_listening || L.pending_voice) return 0.56;
      if (!DATA.awake) return 0.14;
      if (L.typing_open || L.reposition_mode || isRecapOpen()) return 0.28;
      return 0.24;
    }

    function isTransitioning() {
      return pulse > 0.03 || Math.abs(lightBlend - targetLight) > 0.004;
    }

    function render(state) {
      if (contextLost) return;
      if (!gl || !program || !uLoc) {
        if (!initGl()) return;
      }

      /* 1.0x CSS px backing store independent of DPR */
      const cssW = Math.max(2, Math.round(window.innerWidth));
      const cssH = Math.max(2, Math.round(window.innerHeight));
      if (cssW !== curW || cssH !== curH) {
        curW = cssW;
        curH = cssH;
        targetCanvas.width = cssW;
        targetCanvas.height = cssH;
        gl.viewport(0, 0, cssW, cssH);
      }

      const dt = Math.min(0.12, Math.max(0.002, state.dtSec));

      /* Theme blend tau = 0.6 s */
      targetLight = state.dark ? 0.0 : 1.0;
      if (!themeSnapped && DATA) {
        themeSnapped = true;
        lightBlend = targetLight;
      } else {
        const themeK = 1.0 - Math.exp(-dt / 0.6);
        lightBlend += (targetLight - lightBlend) * themeK;
        if (Math.abs(lightBlend - targetLight) < 0.001) {
          lightBlend = targetLight;
        }
      }

      /* Pulse decay (tau = 0.45 s) */
      pulse *= Math.exp(-dt / 0.45);
      if (pulse < 0.001) pulse = 0.0;

      /* Asymmetric energy envelope: rise tau = 0.35 s, fall tau = 1.6 s */
      const tgtE = targetEnergy();
      const tauE = tgtE > curEnergy ? 0.35 : 1.6;
      curEnergy += (tgtE - curEnergy) * (1.0 - Math.exp(-dt / tauE));

      const tgtS = targetSpeed();
      const tauS = tgtS > curSpeed ? 0.35 : 1.4;
      curSpeed += (tgtS - curSpeed) * (1.0 - Math.exp(-dt / tauS));

      seaTime += dt * curSpeed;
      const tVal = seaTime;
      const swellAmp = 0.056 + curEnergy * 0.036;

      /* Breathing & periodic phases wrapped modulo 2*PI so long uptimes never lose precision */
      const resting = state.resting;
      const breathPeriod = resting ? 9.0 : 6.5;
      breathPhase = (breathPhase + dt * (TWO_PI / breathPeriod)) % TWO_PI;
      repoPhase = (repoPhase + dt * (TWO_PI / 1.2)) % TWO_PI;
      heartPhase = (heartPhase + dt * (TWO_PI / 6.4)) % TWO_PI;
      const breathSin = Math.sin(breathPhase);
      const repoWave = 0.5 + 0.5 * Math.sin(repoPhase);
      const heartBreathe = 1.0 + 0.06 * Math.sin(heartPhase);
      const breathAlphaAmp = resting ? 0.025 : 0.04;
      const breathe = 1.0 + breathAlphaAmp * breathSin;
      const breatheRadPx = (resting ? 1.2 : 2.0) * breathSin * (1.0 - state.expand * 0.85);

      /* Update 7 buoyant currents + gentle token breathing pulse (+0.12 radius) */
      const ampScale = 1.0 + curEnergy * 0.22;
      const pulseRad = pulse * 0.12;
      for (let k = 0; k < 7; k++) {
        const c = currents[k];
        const cx = c.cx + Math.sin(tVal * c.fx + c.px) * c.ax * ampScale + Math.cos(tVal * 0.29 + k) * 0.04;
        const cy = c.cy + Math.cos(tVal * c.fy + c.py) * c.ay * ampScale + Math.sin(tVal * 0.33 + k * 1.4) * 0.035;
        const rad = c.r + Math.sin(tVal * c.bf + k * 1.2) * c.br + curEnergy * 0.028 + pulseRad;
        blobUniform[k * 3] = cx;
        blobUniform[k * 3 + 1] = cy;
        blobUniform[k * 3 + 2] = rad * rad;

        const dc = darkSpec.colors[k];
        const lc = lightSpec.colors[k];
        colorUniform[k * 3] = dc[0] + (lc[0] - dc[0]) * lightBlend;
        colorUniform[k * 3 + 1] = dc[1] + (lc[1] - dc[1]) * lightBlend;
        colorUniform[k * 3 + 2] = dc[2] + (lc[2] - dc[2]) * lightBlend;
      }

      for (let tk = 0; tk < 2; tk++) {
        const tr = troughs[tk];
        troughUniform[tk * 2] = tr.cx + Math.sin(tVal * tr.fx + tr.px) * tr.ax;
        troughUniform[tk * 2 + 1] = tr.cy + Math.cos(tVal * tr.fy + tr.py) * tr.ay;
      }

      for (let ch = 0; ch < 3; ch++) {
        baseTopUniform[ch] = darkSpec.baseTop[ch] + (lightSpec.baseTop[ch] - darkSpec.baseTop[ch]) * lightBlend;
        baseBotUniform[ch] = darkSpec.baseBot[ch] + (lightSpec.baseBot[ch] - darkSpec.baseBot[ch]) * lightBlend;
        crestUniform[ch] = darkSpec.crest[ch] + (lightSpec.crest[ch] - darkSpec.crest[ch]) * lightBlend;
      }

      gl.useProgram(program);
      gl.uniform2f(uLoc.uRes, cssW, cssH);
      gl.uniform4f(uLoc.uBox, state.boxMinX, state.boxMinY, state.boxMaxX, state.boxMaxY);
      gl.uniform4f(uLoc.uCore, state.coreX, state.coreY, state.avRad, state.radius);
      gl.uniform4f(
        uLoc.uTextRect,
        state.textRect[0],
        state.textRect[1],
        state.textRect[2],
        state.textRect[3]
      );
      gl.uniform4f(uLoc.uState0, state.expand, state.opacity, state.blurNorm, state.shadowPad);
      gl.uniform4f(uLoc.uState1, tVal, curEnergy, swellAmp, breathe);
      gl.uniform4f(uLoc.uState2, lightBlend, state.listen, state.hasAvatar ? 1.0 : 0.0, state.textReveal);
      gl.uniform4f(uLoc.uState3, state.repo, repoWave, heartBreathe, breatheRadPx);
      gl.uniform3fv(uLoc.uBaseTop, baseTopUniform);
      gl.uniform3fv(uLoc.uBaseBot, baseBotUniform);
      gl.uniform3fv(uLoc.uCrest, crestUniform);
      gl.uniform3fv(uLoc.uBlobs, blobUniform);
      gl.uniform3fv(uLoc.uColors, colorUniform);
      gl.uniform2fv(uLoc.uTroughs, troughUniform);

      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    return {
      render: render,
      triggerPulse: triggerPulse,
      isTransitioning: isTransitioning
    };
  }

  const seaEngine = createWebGlSeaEngine(elCanvas);

  function isExpanded() {
    if (!DATA) return false;
    const L = DATA.live;
    const P = DATA.policy;
    return Boolean(
      L.typing_open ||
      L.reposition_mode ||
      isRecapOpen() ||
      L.pending_voice ||
      L.failed_notice ||
      L.is_listening ||
      L.is_speaking ||
      (P.voice_subtitles && L.his_text) ||
      (P.reply_subtitles && L.her_text) ||
      (L.show_thought && L.thought_text)
    );
  }

  const layout = {
    expandLeft: false,
    expandUp: false,
    coreX: 36,
    coreY: 36,
    coreSize: 70,
    capsuleX: 36,
    capsuleY: 36,
    capsuleW: 70,
    capsuleH: 70,
    ctxOpen: false,
    ctxX: 112,
    ctxY: 36,
    ctxW: 220,
    ctxH: 216
  };

  function currentIdleSide() {
    const av = (DATA && DATA.appearance && DATA.appearance.avatar_size) || 56;
    return av + 14;
  }

  function applyDirectionalDomLayout() {
    const idleSide = currentIdleSide();
    elCapsule.classList.toggle("expand-left", layout.expandLeft);
    elCapsule.classList.toggle("expand-up", layout.expandUp);
    elCtx.classList.toggle("ctx-left", layout.expandLeft);

    const hasBody = elCapsule.classList.contains("has-body");
    const boxW = hasBody ? spring.domW : idleSide;
    const boxH = hasBody ? spring.domH : idleSide;
    const anchorLeft = layout.expandLeft ? (layout.coreX + idleSide - boxW) : layout.coreX;
    const anchorTop = layout.expandUp ? (layout.coreY + idleSide - boxH) : layout.coreY;
    if (elAnchor) {
      elAnchor.style.left = Math.round(anchorLeft) + "px";
      elAnchor.style.top = Math.round(anchorTop) + "px";
    }
    if (ctxOpen) {
      elCtx.style.left = Math.round(layout.ctxX) + "px";
      elCtx.style.top = Math.round(layout.ctxY) + "px";
    }
  }

  function applyHostLayout(next) {
    if (!next || typeof next !== "object") return;
    layout.expandLeft = Boolean(next.expand_left);
    layout.expandUp = Boolean(next.expand_up);
    if (typeof next.core_x === "number" && isFinite(next.core_x)) layout.coreX = next.core_x;
    if (typeof next.core_y === "number" && isFinite(next.core_y)) layout.coreY = next.core_y;
    if (typeof next.core_size === "number" && isFinite(next.core_size)) layout.coreSize = next.core_size;
    if (typeof next.capsule_x === "number" && isFinite(next.capsule_x)) layout.capsuleX = next.capsule_x;
    if (typeof next.capsule_y === "number" && isFinite(next.capsule_y)) layout.capsuleY = next.capsule_y;
    if (typeof next.capsule_w === "number" && isFinite(next.capsule_w)) layout.capsuleW = next.capsule_w;
    if (typeof next.capsule_h === "number" && isFinite(next.capsule_h)) layout.capsuleH = next.capsule_h;
    layout.ctxOpen = Boolean(next.ctx_open);
    if (typeof next.ctx_x === "number" && isFinite(next.ctx_x)) layout.ctxX = next.ctx_x;
    if (typeof next.ctx_y === "number" && isFinite(next.ctx_y)) layout.ctxY = next.ctx_y;
    if (typeof next.ctx_w === "number" && isFinite(next.ctx_w)) layout.ctxW = next.ctx_w;
    if (typeof next.ctx_h === "number" && isFinite(next.ctx_h)) layout.ctxH = next.ctx_h;
    if (!isExpanded() && !elCapsule.classList.contains("has-body") && !ctxOpen && !next.ctx_open) {
      if (typeof next.capsule_w === "number" && isFinite(next.capsule_w)) {
        lastReportedW = Math.round(next.capsule_w);
      }
      if (typeof next.capsule_h === "number" && isFinite(next.capsule_h)) {
        lastReportedH = Math.round(next.capsule_h);
      }
    }
    applyDirectionalDomLayout();
    measureTextBedRect();
    wake();
  }

  function isGhostPassthrough() {
    return Boolean(DATA && DATA.live && DATA.live.effective_click_through);
  }

  function updateHoverOpacity() {
    if (!DATA || isExpanded()) return;
    const ap = DATA.appearance;
    const hoverBoost = hovered && !isGhostPassthrough();
    spring.top = hoverBoost ? Math.max(ap.idle_opacity, 0.90) : ap.idle_opacity;
    wake();
  }

  /* Native resize discipline: grow eagerly so the envelope is NEVER clipped,
     shrink lazily only when opts.forceShrink is true (after springs settle + 60 ms),
     and immediately sync expanded/ctx_open flags so OS hit-testing stays tight. */
  function requestNativeResize(targetCapW, targetCapH, opts) {
    const forceShrink = Boolean(opts && opts.forceShrink);
    const reqW = Math.ceil(targetCapW);
    const reqH = Math.ceil(targetCapH);
    const hitExpanded = (opts && typeof opts.hitExpanded === "boolean") ? opts.hitExpanded : isExpanded();
    const cW = ctxOpen ? measuredCtxW : 0;
    const cH = ctxOpen ? measuredCtxH : 0;
    const metaChanged =
      hitExpanded !== lastReportedExpanded ||
      ctxOpen !== lastReportedCtxOpen ||
      (ctxOpen && (Math.abs(cW - lastReportedCtxW) >= 2 || Math.abs(cH - lastReportedCtxH) >= 2));

    if (forceShrink) {
      const sizeChanged =
        Math.abs(reqW - lastReportedW) >= 2 ||
        Math.abs(reqH - lastReportedH) >= 2 ||
        lastReportedW === 0;
      if (sizeChanged || metaChanged) {
        lastReportedW = reqW;
        lastReportedH = reqH;
        lastReportedExpanded = hitExpanded;
        lastReportedCtxOpen = ctxOpen;
        lastReportedCtxW = cW;
        lastReportedCtxH = cH;
        post({
          type: "resize_capsule",
          width: reqW,
          height: reqH,
          expanded: hitExpanded,
          ctx_open: ctxOpen,
          ctx_w: cW,
          ctx_h: cH
        });
      }
      return;
    }

    const growW = Math.max(lastReportedW, reqW);
    const growH = Math.max(lastReportedH, reqH);
    const sizeGrew = growW - lastReportedW >= 2 || growH - lastReportedH >= 2 || lastReportedW === 0;
    if (sizeGrew || metaChanged) {
      lastReportedW = growW;
      lastReportedH = growH;
      lastReportedExpanded = hitExpanded;
      lastReportedCtxOpen = ctxOpen;
      lastReportedCtxW = cW;
      lastReportedCtxH = cH;
      post({
        type: "resize_capsule",
        width: growW,
        height: growH,
        expanded: hitExpanded,
        ctx_open: ctxOpen,
        ctx_w: cW,
        ctx_h: cH
      });
    }
  }

  function setCapsuleDomSizeOnce(w, h) {
    const rw = Math.round(w);
    const rh = Math.round(h);
    let changed = false;
    if (rw !== spring.domW || elCapsule.style.width !== rw + "px") {
      spring.domW = rw;
      elCapsule.style.width = rw + "px";
      changed = true;
    }
    if (rh !== spring.domH || elCapsule.style.height !== rh + "px") {
      spring.domH = rh;
      elCapsule.style.height = rh + "px";
      changed = true;
    }
    if (changed) {
      applyDirectionalDomLayout();
    }
  }

  function computeTargetGeometry() {
    if (!DATA) return;
    const now = performance.now();
    const ap = DATA.appearance;
    const av = ap.avatar_size || 56;
    const pad = 7;
    const expanded = isExpanded();
    const L = DATA.live;

    spring.targetRepo = L.reposition_mode ? 1.0 : 0.0;

    if (!expanded) {
      const idleSide = av + pad * 2;
      spring.tw = idleSide;
      spring.th = idleSide;
      spring.tr = idleSide * 0.5;
      spring.targetExpand = 0.0;
      const hoverBoost = hovered && !isGhostPassthrough();
      spring.top = hoverBoost ? Math.max(ap.idle_opacity, 0.90) : ap.idle_opacity;

      if (spring.wasExpanded) {
        /* Begin collapse choreography: drop interactive body hit-target immediately,
           fade text out (140 ms), then contract height, then width. */
        spring.wasExpanded = false;
        spring.collapseStartMs = now;
        spring.collapsePendingShrinkAt = 0;
        spring.expandedNeedsShrink = false;
        spring.expandedShrinkAt = 0;
        spring.bodyRevealed = false;
        elCapsule.classList.remove("is-revealed");
        elCapsule.classList.remove("is-active");
        requestNativeResize(lastReportedW || idleSide, lastReportedH || idleSide, { forceShrink: false, hitExpanded: false });
      } else if (!elCapsule.classList.contains("has-body")) {
        setCapsuleDomSizeOnce(idleSide, idleSide);
        applyDirectionalDomLayout();
        if (ctxOpen || lastReportedW === 0 || lastReportedH === 0) {
          requestNativeResize(idleSide, idleSide, { forceShrink: true, hitExpanded: false });
        } else if (idleSide > lastReportedW + 1 || idleSide > lastReportedH + 1) {
          spring.collapsePendingShrinkAt = 0;
          requestNativeResize(idleSide, idleSide, { forceShrink: true, hitExpanded: false });
        } else if (idleSide < lastReportedW - 1 || idleSide < lastReportedH - 1 || lastReportedCtxOpen || lastReportedExpanded) {
          if (spring.collapsePendingShrinkAt === 0) {
            spring.collapsePendingShrinkAt = now + SHRINK_SETTLE_GRACE_MS;
          }
        }
      }
      return;
    }

    /* Expanding or updating while expanded */
    if (!spring.wasExpanded) {
      spring.wasExpanded = true;
      spring.bloomStartMs = now;
      spring.collapseStartMs = 0;
      spring.collapsePendingShrinkAt = 0;
    } else {
      spring.collapsePendingShrinkAt = 0;
    }

    elCapsule.classList.add("has-body");
    elCapsule.classList.add("is-active");
    spring.top = ap.active_opacity;
    spring.targetExpand = 1.0;

    const P = DATA.policy;
    const showThought = L.show_thought && Boolean(L.thought_text);
    const showHis = P.voice_subtitles && Boolean(L.his_text);
    const showHer = P.reply_subtitles && Boolean(L.her_text);
    const maxW = 468;

    let html = '<div style="display:flex;align-items:flex-start;gap:14px;padding:' + pad + 'px 16px 10px ' + pad + 'px;max-width:' + maxW + 'px;width:max-content;">';
    html += '<div style="width:' + av + 'px;height:' + av + 'px;flex-shrink:0;"></div>';
    html += '<div style="display:flex;flex-direction:column;gap:5px;padding-top:2px;min-width:168px;max-width:' + (maxW - av - 40) + 'px;">';
    html += '<div style="display:flex;align-items:center;justify-content:space-between;gap:14px;min-height:18px;white-space:nowrap;">';
    html += '<span style="font-size:12.5px;font-weight:600;">' + escapeHtml(elGhostName.textContent) + '</span>';
    html += '<span style="font-size:11px;">' + escapeHtml(elGhostStateTag.textContent) + '</span>';
    if (!isGhostPassthrough() && !L.reposition_mode && elBtnStopSpeak.style.display !== "none") {
      html += '<span style="font-size:11px;padding-left:16px;">' + escapeHtml(elBtnStopSpeak.textContent) + '</span>';
    }
    html += '</div>';

    if (showHis) {
      html += '<div class="line-his">' + escapeHtml(t("spotlight.heard_you", { text: L.his_text })) + '</div>';
    }
    if (showThought) {
      html += '<div class="line-thought">' + escapeHtml(t("spotlight.thought_line", { text: L.thought_text })) + '</div>';
    }
    if (showHer) {
      html += '<div class="line-her" lang="ja">' + escapeHtml(L.her_text) + (L.is_speaking ? '<span class="stream-caret"></span>' : '') + '</div>';
    }
    if (isRecapOpen()) {
      const recapHtml = elRecapScroll.innerHTML || '<div style="height:24px;"></div>';
      html += '<div class="recap-drawer open" style="width:300px;opacity:1;"><div class="recap-scroll">' + recapHtml + '</div></div>';
    }
    if (L.failed_notice) {
      html += '<div style="height:22px;width:240px;"></div>';
    }
    if (L.reposition_mode) {
      html += '<div style="height:32px;width:256px;"></div>';
    }
    if (L.pending_voice) {
      html += '<div style="height:36px;width:316px;"></div>';
    }
    if (L.typing_open) {
      html += '<div style="height:40px;width:300px;"></div>';
    }
    html += '</div></div>';

    elMirror.innerHTML = html;
    const rect = elMirror.getBoundingClientRect();
    const minH = av + pad * 2;
    const maxH = isRecapOpen() ? 440 : 400;
    const targetW = Math.min(maxW, Math.max(av + 196, Math.ceil(rect.width) + 6));
    const targetH = Math.min(maxH, Math.max(minH, Math.ceil(rect.height) + 4));

    spring.tw = targetW;
    spring.th = targetH;
    spring.tr = targetH <= minH + 14 ? Math.round(targetH / 2) : 26;

    /* Set DOM width/height ONCE to target so text lays out immediately with zero mid-bloom jitter */
    setCapsuleDomSizeOnce(targetW, targetH);
    applyDirectionalDomLayout();
    /* Grow native window eagerly so the shader envelope never clips */
    requestNativeResize(targetW, targetH, { forceShrink: false, hitExpanded: true });
    if (targetW < lastReportedW - 1 || targetH < lastReportedH - 1) {
      spring.expandedNeedsShrink = true;
      spring.expandedShrinkAt = 0;
    } else {
      spring.expandedNeedsShrink = false;
      spring.expandedShrinkAt = 0;
    }
    /* Measure reading bed rect once on layout change */
    measureTextBedRect();
  }

  /* Adaptive Frame-Pacing State Machine (single scheduler, monotonic token guard,
     zero rAF-and-skip: uses setTimeout -> rAF for intervals > 17 ms). */
  let loopToken = 0;
  let pendingTimer = null;
  let pendingRaf = null;

  function springsUnsettled() {
    if (Math.abs(spring.w - spring.tw) > 0.3 || Math.abs(spring.vw) > 2.0) return true;
    if (Math.abs(spring.h - spring.th) > 0.3 || Math.abs(spring.vh) > 2.0) return true;
    if (Math.abs(spring.r - spring.tr) > 0.3 || Math.abs(spring.vr) > 2.0) return true;
    if (Math.abs(spring.op - spring.top) > 0.004 || Math.abs(spring.vop) > 0.05) return true;
    if (Math.abs(spring.expand - spring.targetExpand) > 0.004) return true;
    if (Math.abs(spring.repo - spring.targetRepo) > 0.004) return true;
    if (spring.collapseStartMs > 0 || spring.collapsePendingShrinkAt > 0 || spring.expandedNeedsShrink) return true;
    return false;
  }

  function currentFrameIntervalMs() {
    if (document.hidden) return 0;
    if (springsUnsettled() || seaEngine.isTransitioning()) {
      return 16.6; /* TRANSITION: 60 fps vsync rAF */
    }
    if (!DATA) return 66.7;
    const L = DATA.live;
    if (L.is_listening || L.is_speaking || L.pending_voice) {
      return 33.3; /* ACTIVE_STEADY: 30 fps */
    }
    if (DATA.awake) {
      return 66.7; /* IDLE_AWAKE (includes typing_open, reposition, recap): 15 fps */
    }
    return 100.0; /* RESTING (!awake): 10 fps */
  }

  function cancelScheduledFrame() {
    loopToken += 1;
    if (pendingTimer !== null) {
      clearTimeout(pendingTimer);
      pendingTimer = null;
    }
    if (pendingRaf !== null) {
      cancelAnimationFrame(pendingRaf);
      pendingRaf = null;
    }
  }

  function scheduleNextFrame(frameStartMs) {
    if (document.hidden) {
      cancelScheduledFrame();
      return;
    }
    const intervalMs = currentFrameIntervalMs();
    if (intervalMs <= 0) {
      cancelScheduledFrame();
      return;
    }
    const myToken = ++loopToken;
    if (intervalMs <= 17.0) {
      pendingRaf = requestAnimationFrame(function (ts) {
        if (myToken !== loopToken) return;
        pendingRaf = null;
        stepFrame(ts);
      });
    } else {
      const elapsed = performance.now() - frameStartMs;
      const remaining = Math.max(1, Math.round(intervalMs - elapsed));
      pendingTimer = setTimeout(function () {
        if (myToken !== loopToken) return;
        pendingTimer = null;
        pendingRaf = requestAnimationFrame(function (ts) {
          if (myToken !== loopToken) return;
          pendingRaf = null;
          stepFrame(ts);
        });
      }, remaining);
    }
  }

  function wake() {
    if (document.hidden) return;
    cancelScheduledFrame();
    const now = performance.now();
    if (now - spring.lastTime > 120) {
      spring.lastTime = now - 16;
    }
    const myToken = loopToken;
    pendingRaf = requestAnimationFrame(function (ts) {
      if (myToken !== loopToken) return;
      pendingRaf = null;
      stepFrame(ts);
    });
  }

  function stepFrame(now) {
    const frameStart = performance.now();
    const dt = Math.min(0.12, Math.max(0.004, (now - spring.lastTime) / 1000));
    spring.lastTime = now;

    /* Asymmetric bloom & collapse spring choreography */
    let activeTw = spring.tw;
    let activeTh = spring.th;
    let wFreq = 12.0;
    let hFreq = 10.0;

    if (spring.wasExpanded) {
      /* Bloom open: width w=12 immediately, height w=10 starting 90 ms later */
      wFreq = 12.0;
      hFreq = 10.0;
      if (now - spring.bloomStartMs < BLOOM_HEIGHT_DELAY_MS) {
        activeTh = spring.h;
      }
    } else if (spring.collapseStartMs > 0) {
      /* Collapse: text fades out 140 ms, then height w=7, then width w=7 after +120 ms */
      const elapsed = now - spring.collapseStartMs;
      wFreq = 7.0;
      hFreq = 7.0;
      if (elapsed < COLLAPSE_TEXT_FADE_MS) {
        activeTh = spring.h;
        activeTw = spring.w;
      } else if (elapsed < COLLAPSE_TEXT_FADE_MS + COLLAPSE_WIDTH_DELAY_MS) {
        activeTw = spring.w;
      }
    } else {
      wFreq = 7.0;
      hFreq = 7.0;
    }

    const resW = stepCritSpring(spring.w, spring.vw, activeTw, wFreq, dt);
    spring.w = Math.max(40, resW[0]);
    spring.vw = resW[1];

    const resH = stepCritSpring(spring.h, spring.vh, activeTh, hFreq, dt);
    spring.h = Math.max(40, resH[0]);
    spring.vh = resH[1];

    const rFreq = spring.wasExpanded ? 10.0 : 7.0;
    const resR = stepCritSpring(spring.r, spring.vr, spring.tr, rFreq, dt);
    spring.r = Math.max(18, resR[0]);
    spring.vr = resR[1];

    const resOp = stepCritSpring(spring.op, spring.vop, spring.top, 9.0, dt);
    spring.op = Math.min(1.0, Math.max(0.14, resOp[0]));
    spring.vop = resOp[1];

    /* Smooth expand & repo scalar progression */
    const expTarget = spring.wasExpanded
      ? 1.0
      : (spring.collapseStartMs > 0 && (now - spring.collapseStartMs) < COLLAPSE_TEXT_FADE_MS ? spring.expand : 0.0);
    const expTau = spring.wasExpanded ? 0.14 : 0.22;
    spring.expand += (expTarget - spring.expand) * (1.0 - Math.exp(-dt / expTau));
    if (Math.abs(spring.expand - expTarget) < 0.002) spring.expand = expTarget;

    spring.repo += (spring.targetRepo - spring.repo) * (1.0 - Math.exp(-dt / 0.18));
    if (Math.abs(spring.repo - spring.targetRepo) < 0.002) spring.repo = spring.targetRepo;

    /* Text reveal choreography: gate on actual spring bloom progress (wProg > 0.55 && hProg > 0.55)
       so .ghost-body text never fades in over empty transparent desktop while height is still growing. */
    const avForProg = (DATA && DATA.appearance && DATA.appearance.avatar_size) || 56;
    const idleSideForProg = avForProg + 14;
    const wSpan = spring.tw - idleSideForProg;
    const hSpan = spring.th - idleSideForProg;
    const wProg = wSpan > 1.0 ? Math.max(0.0, Math.min(1.0, (spring.w - idleSideForProg) / wSpan)) : 1.0;
    const hProg = hSpan > 1.0 ? Math.max(0.0, Math.min(1.0, (spring.h - idleSideForProg) / hSpan)) : 1.0;

    if (spring.wasExpanded && spring.expand > 0.55 && wProg > 0.55 && hProg > 0.55 && !spring.bodyRevealed) {
      spring.bodyRevealed = true;
      elCapsule.classList.add("is-revealed");
      measureTextBedRect();
    }
    const targetTextReveal = spring.bodyRevealed ? 1.0 : 0.0;
    const trTau = spring.bodyRevealed ? 0.09 : 0.055;
    spring.textReveal += (targetTextReveal - spring.textReveal) * (1.0 - Math.exp(-dt / trTau));
    if (Math.abs(spring.textReveal - targetTextReveal) < 0.002) {
      spring.textReveal = targetTextReveal;
    }

    /* Check collapse completion & lazy native shrink (+60 ms grace after settle) */
    if (!spring.wasExpanded && spring.collapseStartMs > 0) {
      const elapsed = now - spring.collapseStartMs;
      const settled =
        elapsed >= COLLAPSE_TEXT_FADE_MS + COLLAPSE_WIDTH_DELAY_MS &&
        Math.abs(spring.w - spring.tw) <= 1.5 &&
        Math.abs(spring.vw) <= 12.0 &&
        Math.abs(spring.h - spring.th) <= 1.5 &&
        Math.abs(spring.vh) <= 12.0 &&
        spring.textReveal <= 0.02;
      if (settled) {
        spring.w = spring.tw;
        spring.vw = 0;
        spring.h = spring.th;
        spring.vh = 0;
        spring.r = spring.tr;
        spring.vr = 0;
        spring.expand = 0;
        spring.collapseStartMs = 0;
        elCapsule.classList.remove("has-body");
        setCapsuleDomSizeOnce(spring.tw, spring.th);
        applyDirectionalDomLayout();
        measureTextBedRect();
        spring.collapsePendingShrinkAt = now + SHRINK_SETTLE_GRACE_MS;
      }
    }

    if (spring.wasExpanded && spring.expandedNeedsShrink) {
      const expSettled =
        Math.abs(spring.w - spring.tw) <= 1.5 &&
        Math.abs(spring.vw) <= 12.0 &&
        Math.abs(spring.h - spring.th) <= 1.5 &&
        Math.abs(spring.vh) <= 12.0;
      if (expSettled) {
        if (spring.expandedShrinkAt === 0) {
          spring.expandedShrinkAt = now + SHRINK_SETTLE_GRACE_MS;
        } else if (now >= spring.expandedShrinkAt) {
          spring.expandedNeedsShrink = false;
          spring.expandedShrinkAt = 0;
          requestNativeResize(spring.tw, spring.th, { forceShrink: true, hitExpanded: true });
        }
      } else {
        spring.expandedShrinkAt = 0;
      }
    }

    if (!spring.wasExpanded && spring.collapsePendingShrinkAt > 0 && now >= spring.collapsePendingShrinkAt) {
      spring.collapsePendingShrinkAt = 0;
      requestNativeResize(spring.tw, spring.th, { forceShrink: true, hitExpanded: false });
    }

    /* Update avatar opacity ONLY when delta > 0.004; resting portrait floor 0.55 */
    const resting = Boolean(DATA && !DATA.awake);
    const portraitFloor = resting ? 0.55 : 0.32;
    const coreMediaOp = Math.min(1.0, Math.max(portraitFloor, spring.op + (1.0 - spring.op) * 0.36));
    if (Math.abs(coreMediaOp - lastAvatarOpacity) > 0.004) {
      lastAvatarOpacity = coreMediaOp;
      elAvatarFrame.style.opacity = coreMediaOp.toFixed(3);
    }

    const shadowPad = (DATA && DATA.shadow_pad) || 36;
    const avSize = (DATA && DATA.appearance && DATA.appearance.avatar_size) || 56;
    const blurPx = (DATA && DATA.appearance && DATA.appearance.glass_blur) || 24;
    const blurNorm = Math.max(0, Math.min(1, (blurPx - 8) / 28));
    const capPad = 7;
    const idleSide = avSize + capPad * 2;
    const coreX0 = layout.coreX;
    const coreY0 = layout.coreY;
    const boxMinX = layout.expandLeft ? (coreX0 + idleSide - spring.w) : coreX0;
    const boxMaxX = layout.expandLeft ? (coreX0 + idleSide) : (coreX0 + spring.w);
    const boxMinY = layout.expandUp ? (coreY0 + idleSide - spring.h) : coreY0;
    const boxMaxY = layout.expandUp ? (coreY0 + idleSide) : (coreY0 + spring.h);
    const isListening = Boolean(DATA && DATA.live && (DATA.live.is_listening || DATA.live.pending_voice));

    seaEngine.render({
      dtSec: dt,
      coreX: coreX0 + capPad + avSize * 0.5,
      coreY: coreY0 + capPad + avSize * 0.5,
      boxMinX: boxMinX,
      boxMinY: boxMinY,
      boxMaxX: boxMaxX,
      boxMaxY: boxMaxY,
      radius: spring.r,
      avRad: avSize * 0.5,
      expand: spring.expand,
      opacity: spring.op,
      blurNorm: blurNorm,
      shadowPad: shadowPad,
      dark: !DATA || DATA.theme !== "light",
      repo: spring.repo,
      listen: isListening ? 1.0 : 0.0,
      hasAvatar: Boolean(DATA && DATA.avatar_url),
      textReveal: spring.textReveal,
      textRect: spring.textRect,
      resting: resting
    });

    scheduleNextFrame(frameStart);
  }

  function clearTypingIdleTimer() {
    if (typingIdleTimer) {
      clearTimeout(typingIdleTimer);
      typingIdleTimer = null;
    }
  }

  /* Arm 9 s collapse timer ONLY on blur with an empty input and no active IME composition. */
  function armTypingBlurTimer() {
    clearTypingIdleTimer();
    if (!DATA || !DATA.live || !DATA.live.typing_open) return;
    if (document.activeElement === elTypingInput) return;
    if (typingComposing) return;
    if (elTypingInput.value.trim().length > 0) return;

    typingIdleTimer = setTimeout(function () {
      typingIdleTimer = null;
      if (!DATA || !DATA.live || !DATA.live.typing_open) return;
      if (document.activeElement === elTypingInput) return;
      if (typingComposing) return;
      if (elTypingInput.value.trim().length > 0) return;
      post({ type: "set_capsule_typing", open: false });
    }, TYPING_BLUR_IDLE_MS);
  }

  function syncDom() {
    if (!DATA) return;
    document.body.setAttribute("data-theme", DATA.theme || "dark");
    const r = document.documentElement.style;
    const ap = DATA.appearance;
    const herTextOp = Math.max(0.92, Math.min(1.0, Number(ap.her_text_opacity != null ? ap.her_text_opacity : 1.0)));
    r.setProperty("--idle-opacity", String(ap.idle_opacity));
    r.setProperty("--active-opacity", String(ap.active_opacity));
    r.setProperty("--her-text-opacity", String(herTextOp));
    r.setProperty("--glass-blur", String(ap.glass_blur || 24) + "px");
    r.setProperty("--avatar-size", String(ap.avatar_size || 56) + "px");
    r.setProperty("--shadow-pad", String(DATA.shadow_pad || 36) + "px");

    const L = DATA.live;
    const P = DATA.policy;
    const dispName = (DATA.character_name && DATA.character_name.trim()) ? DATA.character_name.trim() : t("spotlight.her_fallback");

    const nowMs = performance.now();
    const nowSpeaking = Boolean(L.is_speaking);
    const nowListening = Boolean(L.is_listening);
    const nowHerLen = (L.her_text || "").length;

    /* Streaming token pulse: max 1 gentle breathing pulse per 600 ms (no max-energy churn) */
    if (!prevSpeaking && nowSpeaking) {
      lastTokenPulseMs = nowMs;
      seaEngine.triggerPulse(0.85);
    } else if (nowSpeaking && nowHerLen > prevHerLen && (nowMs - lastTokenPulseMs >= STREAM_PULSE_COOLDOWN_MS)) {
      lastTokenPulseMs = nowMs;
      seaEngine.triggerPulse(1.0);
    }
    if (!prevListening && nowListening) {
      seaEngine.triggerPulse(0.75);
    }

    const charSig = String(DATA.character_id || "") + "\x00" + String(DATA.character_name || "");
    if (lastCharacterSig && charSig !== lastCharacterSig) {
      resetLocalRecapForCharacter();
    }
    lastCharacterSig = charSig;

    prevSpeaking = nowSpeaking;
    prevListening = nowListening;
    prevHerLen = nowHerLen;

    const hisClean = String(L.his_text || "").trim();
    if (hisClean) {
      if (hisClean !== prevHisText) {
        pushLocalRecapTurn("user", hisClean, userStreamingOpen);
        prevHisText = hisClean;
        userStreamingOpen = true;
      }
    } else {
      prevHisText = "";
      userStreamingOpen = false;
    }
    const herClean = String(L.her_text || "").trim();
    if (herClean) {
      if (herClean !== prevHerText) {
        pushLocalRecapTurn("companion", herClean, companionStreamingOpen);
        prevHerText = herClean;
        companionStreamingOpen = true;
      }
    } else {
      prevHerText = "";
      companionStreamingOpen = false;
    }

    const hr = hostRecapData();
    if (hr && typeof hr.open === "boolean") {
      localRecapOpen = Boolean(hr.open);
      if (hr.open && !recapIdleTimer) {
        resetRecapIdleTimer(true);
      } else if (!hr.open) {
        clearRecapIdleTimer();
      }
    }

    /* When no avatar is uploaded, shader renders the breathing heart directly */
    const avSig = (DATA.avatar_url ? "img:" + DATA.avatar_rev : "core") + ":" + String(ap.avatar_size);
    if (avSig !== lastAvatarSig) {
      lastAvatarSig = avSig;
      if (DATA.avatar_url) {
        elAvatarFrame.innerHTML = '<img src="' + DATA.avatar_url + '" alt="">';
      } else {
        elAvatarFrame.innerHTML = "";
      }
    }

    elGhostName.textContent = dispName;
    elTypingInput.placeholder = dispName === t("spotlight.her_fallback")
      ? t("spotlight.type_hint_anon")
      : t("spotlight.input_hint", { name: dispName });

    let stateTag = DATA.awake ? t("spotlight.quiet_with_you") : t("spotlight.resting_now");
    if (L.reposition_mode) stateTag = t("settings.reposition_start");
    else if (L.is_listening) stateTag = t("spotlight.listening_now");
    else if (L.is_speaking) stateTag = t("spotlight.speaking");
    elGhostStateTag.textContent = stateTag;

    elCapsule.classList.toggle("is-speaking", Boolean(L.is_speaking));
    elCapsule.classList.toggle("is-listening", Boolean(L.is_listening));
    elCapsule.classList.toggle("is-resting", !DATA.awake);
    elCapsule.classList.toggle("is-ghost-passthrough", Boolean(L.effective_click_through));
    elCapsule.classList.toggle("is-repositioning", Boolean(L.reposition_mode));
    if (L.effective_click_through) {
      hovered = false;
      closeCtxMenu();
      if (localRecapOpen) {
        localRecapOpen = false;
        clearRecapIdleTimer();
      }
    }

    elBtnStopSpeak.textContent = t("spotlight.stop");
    elBtnStopSpeak.style.display = L.is_speaking ? "inline-flex" : "none";

    if (P.voice_subtitles && L.his_text) {
      elLineHis.style.display = "block";
      elLineHis.textContent = t("spotlight.heard_you", { text: L.his_text });
    } else {
      elLineHis.style.display = "none";
      elLineHis.textContent = "";
    }

    if (L.show_thought && L.thought_text) {
      elLineThought.style.display = "block";
      elLineThought.textContent = t("spotlight.thought_line", { text: L.thought_text });
    } else {
      elLineThought.style.display = "none";
      elLineThought.textContent = "";
    }

    if (P.reply_subtitles && L.her_text) {
      elLineHer.style.display = "block";
      elLineHer.innerHTML = escapeHtml(L.her_text) + (L.is_speaking ? '<span class="stream-caret"></span>' : "");
      if (L.is_speaking && elLineHer.scrollHeight > elLineHer.clientHeight) {
        elLineHer.scrollTo({ top: elLineHer.scrollHeight, behavior: "smooth" });
      }
      updateHerScrollFade();
    } else {
      elLineHer.style.display = "none";
      elLineHer.innerHTML = "";
      elLineHer.classList.remove("has-top-fade");
    }

    if (L.failed_notice) {
      elFailedRow.classList.add("open");
      elFailedNotice.textContent = L.failed_notice;
      elBtnResend.textContent = t("spotlight.resend");
    } else {
      elFailedRow.classList.remove("open");
    }

    if (L.reposition_mode) {
      elRepositionRow.classList.add("open");
      elRepositionHint.textContent = t("spotlight.reposition_hint");
      elBtnLockPosition.textContent = t("spotlight.reposition_done");
    } else {
      elRepositionRow.classList.remove("open");
    }

    if (L.pending_voice) {
      elVoiceConfirmRow.classList.add("open");
      if (document.activeElement !== elVoiceConfirmInput && !voiceConfirmComposing) {
        elVoiceConfirmInput.value = L.pending_voice.text || "";
      }
      elBtnVoiceSend.textContent = t("spotlight.send_to_her");
      elBtnVoiceCancel.textContent = t("common.cancel");
    } else {
      elVoiceConfirmRow.classList.remove("open");
    }

    elTypingRow.classList.toggle("open", Boolean(L.typing_open));
    if (!L.typing_open) {
      clearTypingIdleTimer();
    } else if (L.focus_input) {
      clearTypingIdleTimer();
      if (L.input_text && !elTypingInput.value) {
        elTypingInput.value = L.input_text;
      }
      setTimeout(function () {
        elTypingInput.focus();
      }, 25);
    }
    updateSendPillState();

    // Context menu labels (honest stateful toggles)
    document.getElementById("ctxTypeLbl").textContent = L.typing_open ? t("spotlight.close_typing") : t("spotlight.open_typing");
    const hkTypeRaw = typeof L.hotkey_type_focus === "string" ? L.hotkey_type_focus.trim() : "Alt+Space";
    const hkTypeBadge = document.getElementById("ctxHotkeyBadge");
    if (hkTypeBadge) {
      hkTypeBadge.textContent = hkTypeRaw.toUpperCase();
      hkTypeBadge.style.display = hkTypeRaw ? "" : "none";
    }
    const recapLbl = document.getElementById("ctxRecapLbl");
    if (recapLbl) recapLbl.textContent = isRecapOpen() ? t("spotlight.close_recap") : t("spotlight.open_recap");
    const hkRecapRaw = typeof L.hotkey_toggle_recap === "string" ? L.hotkey_toggle_recap.trim() : "Alt+R";
    const recapBadge = document.getElementById("ctxRecapBadge");
    if (recapBadge) {
      recapBadge.textContent = hkRecapRaw.toUpperCase();
      recapBadge.style.display = hkRecapRaw ? "" : "none";
    }
    document.getElementById("ctxThoughtLbl").textContent = L.show_thought ? t("spotlight.hide_thought") : t("spotlight.show_thought");
    document.getElementById("ctxWakeLbl").textContent = DATA.awake ? t("main.let_her_rest") : t("main.wake_her");
    document.getElementById("ctxSettingsLbl").textContent = t("modal.ctx_all_settings");

    renderRecapDrawer();
    computeTargetGeometry();
    wake();
  }

  function closeCtxMenu() {
    if (!ctxOpen) return;
    ctxOpen = false;
    elCtx.classList.remove("open");
    const expanded = isExpanded();
    requestNativeResize(spring.tw, spring.th, { forceShrink: !expanded, hitExpanded: expanded });
    wake();
  }

  function openCtxMenu() {
    if (isGhostPassthrough()) return;
    ctxOpen = true;
    elCtx.classList.toggle("ctx-left", layout.expandLeft);
    elCtx.style.visibility = "hidden";
    elCtx.classList.add("open");
    const rect = elCtx.getBoundingClientRect();
    measuredCtxW = Math.max(214, Math.ceil(rect.width || 220));
    measuredCtxH = Math.max(120, Math.ceil(rect.height || 216));
    elCtx.style.visibility = "";

    const idleSide = currentIdleSide();
    const gap = 6;
    layout.ctxX = layout.expandLeft ? (layout.coreX - gap - measuredCtxW) : (layout.coreX + idleSide + gap);
    layout.ctxY = layout.expandUp ? (layout.coreY + idleSide - measuredCtxH) : layout.coreY;
    applyDirectionalDomLayout();
    const expanded = isExpanded();
    requestNativeResize(spring.tw, spring.th, { forceShrink: !expanded, hitExpanded: expanded });
    wake();
  }

  // Native smooth OS drag vs click-to-type (disabled while mouse-invisible passthrough is active)
  let ptrDown = null;
  elCapsule.addEventListener("pointerdown", function (e) {
    if (e.button !== 0 || isGhostPassthrough()) return;
    if (e.target.closest("button, input, textarea")) return;
    closeCtxMenu();
    if (DATA && DATA.live && DATA.live.reposition_mode) {
      ptrDown = null;
      post({ type: "drag_capsule" });
      return;
    }
    const onCore = Boolean(elAvatarWrap && (e.target === elAvatarWrap || elAvatarWrap.contains(e.target)));
    const onTopRow = Boolean(e.target.closest(".ghost-top-row"));
    if (!onCore && !onTopRow) return;
    ptrDown = { x: e.clientX, y: e.clientY, dragged: false, onCore: onCore };
  });

  window.addEventListener("pointermove", function (e) {
    if (!ptrDown || ptrDown.dragged) return;
    const dx = e.clientX - ptrDown.x;
    const dy = e.clientY - ptrDown.y;
    if (Math.abs(dx) > 4 || Math.abs(dy) > 4) {
      ptrDown = null;
      post({ type: "drag_capsule" });
    }
  });

  window.addEventListener("pointerup", function (e) {
    if (!ptrDown) return;
    const state = ptrDown;
    ptrDown = null;
    if (!state.dragged && state.onCore && !e.target.closest("button, input, textarea") && !isGhostPassthrough()) {
      const nextOpen = !(DATA && DATA.live.typing_open);
      post({ type: "set_capsule_typing", open: nextOpen });
    }
  });

  window.addEventListener("pointercancel", function () {
    ptrDown = null;
  });

  elCapsule.addEventListener("mouseenter", function () {
    if (isGhostPassthrough()) return;
    hovered = true;
    updateHoverOpacity();
  });
  elCapsule.addEventListener("mouseleave", function () {
    hovered = false;
    updateHoverOpacity();
  });

  elCapsule.addEventListener("contextmenu", function (e) {
    e.preventDefault();
    if (isGhostPassthrough()) return;
    if (DATA && DATA.live && DATA.live.reposition_mode) {
      post({ type: "set_reposition_mode", active: false });
      return;
    }
    if (ctxOpen) closeCtxMenu();
    else openCtxMenu();
  });

  window.addEventListener("click", function (e) {
    if (ctxOpen && !e.target.closest("#ctxMenu") && !e.target.closest("#avatarWrap") && !e.target.closest("#ghostBody")) {
      closeCtxMenu();
    }
  });

  elCtx.addEventListener("click", function (e) {
    const btn = e.target.closest(".ctx-item");
    if (!btn) return;
    const act = btn.dataset.act;
    closeCtxMenu();
    if (act === "type") post({ type: "set_capsule_typing", open: !(DATA && DATA.live && DATA.live.typing_open) });
    else if (act === "recap") setRecapOpen(!isRecapOpen());
    else if (act === "thought") post({ type: "toggle_thought" });
    else if (act === "wake") post({ type: "toggle_wake" });
    else if (act === "settings") post({ type: "open_modal", mode: "settings", tab: "character" });
  });

  elBtnStopSpeak.addEventListener("click", function (e) {
    e.stopPropagation();
    post({ type: "interrupt_speaking" });
  });
  elBtnResend.addEventListener("click", function (e) {
    e.stopPropagation();
    if (DATA && DATA.live.failed_text) {
      post({ type: "submit_text", text: DATA.live.failed_text });
    }
  });
  elBtnLockPosition.addEventListener("click", function (e) {
    e.stopPropagation();
    post({ type: "set_reposition_mode", active: false });
  });

  function submitTyping() {
    const val = elTypingInput.value.trim();
    if (!val) return;
    clearTypingIdleTimer();
    elTypingInput.value = "";
    updateSendPillState();
    userStreamingOpen = false;
    pushLocalRecapTurn("user", val, false);
    seaEngine.triggerPulse(0.75);
    post({ type: "submit_text", text: val });
    wake();
  }

  /* Focus, input, and IME composition guards for #typingInput */
  elTypingInput.addEventListener("focus", function () {
    clearTypingIdleTimer();
  });
  elTypingInput.addEventListener("compositionstart", function () {
    typingComposing = true;
    clearTypingIdleTimer();
  });
  elTypingInput.addEventListener("compositionend", function () {
    typingComposing = false;
    updateSendPillState();
  });
  elTypingInput.addEventListener("input", function () {
    clearTypingIdleTimer();
    updateSendPillState();
  });
  elTypingInput.addEventListener("blur", function () {
    armTypingBlurTimer();
  });
  elTypingInput.addEventListener("keydown", function (e) {
    if (e.key === "Enter") {
      if (e.isComposing || typingComposing) return;
      e.preventDefault();
      submitTyping();
    } else if (e.key === "Escape") {
      e.preventDefault();
      clearTypingIdleTimer();
      post({ type: "set_capsule_typing", open: false });
    }
  });
  elBtnSendText.addEventListener("click", function (e) {
    e.stopPropagation();
    submitTyping();
  });

  /* Focus and IME composition guards for #voiceConfirmInput */
  elVoiceConfirmInput.addEventListener("compositionstart", function () {
    voiceConfirmComposing = true;
  });
  elVoiceConfirmInput.addEventListener("compositionend", function () {
    voiceConfirmComposing = false;
  });
  elBtnVoiceSend.addEventListener("click", function (e) {
    e.stopPropagation();
    seaEngine.triggerPulse(0.75);
    post({ type: "confirm_voice", text: elVoiceConfirmInput.value.trim() || null });
    wake();
  });
  elBtnVoiceCancel.addEventListener("click", function (e) {
    e.stopPropagation();
    post({ type: "cancel_voice" });
  });
  elVoiceConfirmInput.addEventListener("keydown", function (e) {
    if (e.key === "Enter") {
      if (e.isComposing || voiceConfirmComposing) return;
      e.preventDefault();
      elBtnVoiceSend.click();
    } else if (e.key === "Escape") {
      e.preventDefault();
      elBtnVoiceCancel.click();
    }
  });

  elLineHer.addEventListener("scroll", updateHerScrollFade);
  if (elGhostBody) {
    elGhostBody.addEventListener("transitionend", function (e) {
      if (e.target === elGhostBody && elCapsule.classList.contains("is-revealed")) {
        measureTextBedRect();
      }
    });
  }

  elRecapScroll.addEventListener("scroll", onRecapUserActivity);
  elRecapScroll.addEventListener("wheel", onRecapUserActivity);
  elRecapDrawer.addEventListener("pointermove", onRecapUserActivity);

  document.addEventListener("visibilitychange", function () {
    if (document.hidden) {
      cancelScheduledFrame();
    } else {
      wake();
    }
  });

  window.addEventListener("resize", function () {
    if (elCapsule.classList.contains("has-body")) {
      measureTextBedRect();
    }
    wake();
  });

  window.addEventListener("blur", function () {
    ptrDown = null;
    hovered = false;
    closeCtxMenu();
    if (isRecapOpen()) {
      setRecapOpen(false);
    }
  });

  window.addEventListener("keydown", function (e) {
    if (e.key === "Escape") {
      if (ctxOpen) {
        closeCtxMenu();
      } else if (isRecapOpen()) {
        setRecapOpen(false);
      } else if (DATA && DATA.live.reposition_mode) {
        post({ type: "set_reposition_mode", active: false });
      } else if (DATA && DATA.live.typing_open) {
        clearTypingIdleTimer();
        post({ type: "set_capsule_typing", open: false });
      }
    }
  });

  window.__wifeLayout = applyHostLayout;

  window.__wifePush = function (payload) {
    if (!payload) return;
    if (payload.i18n) I18N = payload.i18n;
    DATA = payload;
    if (payload.layout) {
      applyHostLayout(payload.layout);
    }
    syncDom();
  };

  wake();
  post({ type: "ready", view: "capsule" });
})();
