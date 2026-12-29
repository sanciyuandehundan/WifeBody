(function () {
  "use strict";

  let I18N = {};
  let DATA = null;
  let lastReportedW = 0;
  let lastReportedH = 0;

  const elCtx = document.getElementById("ctxMenu");
  const elTypeLbl = document.getElementById("ctxTypeLbl");
  const elHotkeyBadge = document.getElementById("ctxHotkeyBadge");
  const elRecapLbl = document.getElementById("ctxRecapLbl");
  const elRecapBadge = document.getElementById("ctxRecapBadge");
  const elThoughtLbl = document.getElementById("ctxThoughtLbl");
  const elWakeLbl = document.getElementById("ctxWakeLbl");
  const elSettingsLbl = document.getElementById("ctxSettingsLbl");

  function post(cmd) {
    if (window.ipc && typeof window.ipc.postMessage === "function") {
      window.ipc.postMessage(JSON.stringify(cmd));
    }
  }

  function t(key) {
    const raw = I18N[key];
    return typeof raw === "string" ? raw : "";
  }

  function reportMenuSize() {
    if (!elCtx) return;
    const rect = elCtx.getBoundingClientRect();
    const w = Math.max(214, Math.min(340, Math.ceil(rect.width || 232)));
    const h = Math.max(120, Math.min(380, Math.ceil(rect.height || 228)));
    if (Math.abs(w - lastReportedW) >= 2 || Math.abs(h - lastReportedH) >= 2) {
      lastReportedW = w;
      lastReportedH = h;
      post({ type: "resize_ctx_menu", width: w, height: h });
    }
  }

  function syncDom() {
    if (!DATA) return;
    document.body.setAttribute("data-theme", DATA.theme || "dark");
    if (typeof DATA.shadow_pad === "number" && isFinite(DATA.shadow_pad)) {
      document.documentElement.style.setProperty("--ctx-pad", String(DATA.shadow_pad) + "px");
    }

    const L = DATA.live || {};
    elTypeLbl.textContent = L.typing_open ? t("spotlight.close_typing") : t("spotlight.open_typing");
    const hkTypeRaw = typeof L.hotkey_type_focus === "string" ? L.hotkey_type_focus.trim() : "Alt+Space";
    elHotkeyBadge.textContent = hkTypeRaw.toUpperCase();
    elHotkeyBadge.style.display = hkTypeRaw ? "" : "none";

    elRecapLbl.textContent = L.recap_open ? t("spotlight.close_recap") : t("spotlight.open_recap");
    const hkRecapRaw = typeof L.hotkey_toggle_recap === "string" ? L.hotkey_toggle_recap.trim() : "Alt+R";
    elRecapBadge.textContent = hkRecapRaw.toUpperCase();
    elRecapBadge.style.display = hkRecapRaw ? "" : "none";

    elThoughtLbl.textContent = L.show_thought ? t("spotlight.hide_thought") : t("spotlight.show_thought");
    elWakeLbl.textContent = DATA.awake ? t("main.let_her_rest") : t("main.wake_her");
    elSettingsLbl.textContent = t("modal.ctx_all_settings");

    reportMenuSize();
    requestAnimationFrame(reportMenuSize);
  }

  document.addEventListener("visibilitychange", function () {
    if (!document.hidden) {
      reportMenuSize();
    }
  });

  elCtx.addEventListener("click", function (e) {
    const btn = e.target.closest(".ctx-item");
    if (!btn) return;
    const act = btn.dataset.act;
    post({ type: "close_ctx_menu" });
    if (act === "type") {
      post({ type: "set_capsule_typing", open: !(DATA && DATA.live && DATA.live.typing_open) });
    } else if (act === "recap") {
      post({ type: "set_capsule_recap", open: !(DATA && DATA.live && DATA.live.recap_open) });
    } else if (act === "thought") {
      post({ type: "toggle_thought" });
    } else if (act === "wake") {
      post({ type: "toggle_wake" });
    } else if (act === "settings") {
      post({ type: "open_modal", mode: "settings", tab: "character" });
    }
  });

  window.addEventListener("mousedown", function (e) {
    if (!e.target.closest("#ctxMenu")) {
      post({ type: "close_ctx_menu" });
    }
  });

  window.addEventListener("contextmenu", function (e) {
    e.preventDefault();
  });

  window.addEventListener("blur", function () {
    post({ type: "ctx_menu_blur" });
  });

  window.addEventListener("keydown", function (e) {
    if (e.key === "Escape") {
      e.preventDefault();
      post({ type: "close_ctx_menu" });
    }
  });

  window.__wifePush = function (payload) {
    if (!payload) return;
    if (payload.i18n) I18N = payload.i18n;
    DATA = payload;
    syncDom();
  };

  post({ type: "ready", view: "ctx_menu" });
})();
